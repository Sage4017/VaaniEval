"""Auto-Fix engine: extracts <=50 ranked saaras:v4 keyterms + Pareto routing table."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from vaanieval.schemas import AutoFixKeyterm, EvalResult, FailureBucket
from vaanieval.stats_utils import bayes_cost_threshold, three_state_ci_gate


def extract_keyterm_fixes(results: list[EvalResult], max_terms: int = 50) -> list[AutoFixKeyterm]:
    """Rank domain/code-switch/loanword terms weighted by failures & disagreement."""
    scores: Counter[str] = Counter()
    fail_hits: Counter[str] = Counter()
    meta: dict[str, tuple[str, str]] = {}

    for r in results:
        weight = 1.0
        if r.failure_bucket == FailureBucket.LINGUISTIC_DOMAIN_FAIL:
            weight = 3.5
        elif r.is_failure:
            weight = 2.0
        elif r.disagreement_score > 0.15:
            weight = 1.5 + r.disagreement_score * 2.0
        elif r.clip.cohort_tag == "hinglish_codemix":
            weight = 0.8

        candidates = list(dict.fromkeys([*r.clip.keyterms, *r.clip.english_words]))
        src = "english_codemix" if "mucs" in r.clip.source_dataset.lower() else "inline_loanword"
        for term in candidates:
            t = term.strip()
            if len(t) < 2 or len(t) > 32:
                continue
            key = t.lower()
            scores[key] += weight
            if r.is_failure:
                fail_hits[key] += 1
            if key not in meta:
                meta[key] = (src, r.clip.id)

    ranked = scores.most_common(min(50, max_terms))
    out: list[AutoFixKeyterm] = []
    for term_key, sc in ranked:
        src, ex_id = meta[term_key]
        out.append(
            AutoFixKeyterm(
                term=term_key,
                score=round(float(sc), 2),
                failure_hits=int(fail_hits[term_key]),
                source=src,
                example_clip_id=ex_id,
            )
        )
    return out


def compute_pareto_routing(
    results: list[EvalResult],
    risk_probs: list[float],
    cost_fn_values: tuple[float, ...] = (1.0, 2.0, 3.0, 5.0, 8.0),
    cost_fp: float = 1.0,
) -> list[dict[str, Any]]:
    """Compute cost/accuracy smart-routing curve across Bayes thresholds tau*."""
    n = len(results)
    if n == 0 or len(risk_probs) != n:
        return []
    rows = []
    for c_fn in cost_fn_values:
        tau = bayes_cost_threshold(c_fn=c_fn, c_fp=cost_fp)
        escalated = 0
        caught_risk = 0
        total_risk = 0
        for r, p in zip(results, risk_probs):
            bad = r.is_failure or (r.spectral is not None and r.spectral.snr_est_db < 10.0)
            if bad:
                total_risk += 1
            if p >= tau:
                escalated += 1
                if bad:
                    caught_risk += 1
        fast_pct = 1.0 - (escalated / n)
        recall = (caught_risk / total_risk) if total_risk > 0 else 1.0
        # Relative cost model: fast default = 1.0x, escalated keyterms/confirm = 1.45x
        est_cost_ratio = fast_pct * 1.0 + (1.0 - fast_pct) * 1.45
        savings_vs_always_escalate = (1.45 - est_cost_ratio) / 1.45
        rows.append(
            {
                "cost_ratio_label": f"{int(c_fn)}:{int(cost_fp)}",
                "c_fn": c_fn,
                "tau": round(tau, 3),
                "fast_path_pct": round(fast_pct * 100.0, 1),
                "escalated_pct": round((1.0 - fast_pct) * 100.0, 1),
                "risk_recall_pct": round(recall * 100.0, 1),
                "est_savings_pct": round(savings_vs_always_escalate * 100.0, 1),
            }
        )
    return rows


def compare_paired_runs(base_results: list[EvalResult], cand_results: list[EvalResult], min_practical_drop: float = 0.02) -> dict[str, Any]:
    """Compare two EvalResult lists matched by clip.id using 3-state statistical CI gate."""
    base_map = {r.clip.id: r for r in base_results}
    cand_map = {r.clip.id: r for r in cand_results}
    shared_ids = sorted(set(base_map) & set(cand_map))
    if not shared_ids:
        return {"status": "INCONCLUSIVE", "exit_code": 0, "reason": "No overlapping clip IDs.", "fixed": [], "regressed": []}

    base_pass = [not base_map[i].is_failure for i in shared_ids]
    cand_pass = [not cand_map[i].is_failure for i in shared_ids]
    groups = [base_map[i].clip.group_id for i in shared_ids]
    gate = three_state_ci_gate(base_pass, cand_pass, groups, min_practical_drop=min_practical_drop)

    fixed = [i for i in shared_ids if base_map[i].is_failure and not cand_map[i].is_failure]
    regressed = [i for i in shared_ids if not base_map[i].is_failure and cand_map[i].is_failure]
    gate["fixed"] = fixed
    gate["regressed"] = regressed
    gate["base_pass_rate"] = round(sum(base_pass) / len(base_pass), 4)
    gate["cand_pass_rate"] = round(sum(cand_pass) / len(cand_pass), 4)
    return gate
