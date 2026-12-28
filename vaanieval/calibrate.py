"""Meta-calibration gate: proves VaaniEval's scorer beats Vanilla WER on sneaky traps."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from sklearn.metrics import roc_auc_score, roc_curve

from vaanieval.schemas import CalibrationControl
from vaanieval.score import score_pair
from vaanieval.stats_utils import cohens_kappa, paired_bootstrap_delta_auc, wilson_ci


def load_controls(path: str | Path = "suites/calibration_controls.yaml") -> list[CalibrationControl]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return [CalibrationControl(**item) for item in (raw or [])]


def run_calibration(
    controls_path: str | Path = "suites/calibration_controls.yaml",
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    controls = load_controls(controls_path)
    y_true = np.asarray([1 if c.label_is_bad else 0 for c in controls], dtype=int)
    vanilla_scores: list[float] = []
    vaani_scores: list[float] = []
    details: list[dict[str, Any]] = []

    vaani_preds: list[int] = []
    vanilla_preds: list[int] = []

    for c in controls:
        res = score_pair(
            ref_text=c.reference_text,
            hyp_text=c.candidate_text,
            is_question_ref=c.is_question_ref,
            is_question_hyp=c.is_question_cand,
            error_type="SYSTEM_ERROR" if c.category == "silent_drop" else None,
        )
        v_wer = float(res["vanilla_wer"])
        f_wer = float(res["fair_wer"])
        # Continuous badness score for ROC curve comparison
        penalty = 0.0
        if res["negation_mismatch"]:
            penalty += 0.55
        if res["entity_mismatch"]:
            penalty += 0.55
        if res["question_mark_mismatch"] or res["acoustic_prosody_mismatch"]:
            penalty += 0.45
        vaani_badness = min(1.0, f_wer + penalty)

        vanilla_scores.append(v_wer)
        vaani_scores.append(vaani_badness)
        vaani_preds.append(1 if res["is_failure"] else 0)
        vanilla_preds.append(1 if v_wer > 0.25 else 0)

        details.append(
            {
                "id": c.id,
                "group": c.group,
                "category": c.category,
                "label_is_bad": c.label_is_bad,
                "reference_text": c.reference_text,
                "candidate_text": c.candidate_text,
                "vanilla_wer": v_wer,
                "fair_wer": f_wer,
                "vanilla_pred_bad": bool(v_wer > 0.25),
                "vaani_pred_bad": bool(res["is_failure"]),
                "bucket": res["failure_bucket"].value,
                "question_mark_mismatch": bool(res["question_mark_mismatch"]),
                "acoustic_prosody_mismatch": bool(res["acoustic_prosody_mismatch"]),
                "prosody_evidence_source": res["prosody_evidence_source"],
                "deceptive_pass": bool(res["deceptive_pass"]),
                "note": c.note,
            }
        )

    delta_auc = paired_bootstrap_delta_auc(y_true, vanilla_scores, vaani_scores, n_boot=2000)

    def _roc_pts(scores: list[float]) -> list[dict[str, float]]:
        fpr, tpr, _ = roc_curve(y_true, scores)
        return [{"fpr": round(float(a), 3), "tpr": round(float(b), 3)} for a, b in zip(fpr, tpr)]

    pass_idx = [i for i, c in enumerate(controls) if c.group == "PASS"]
    adv_idx = [i for i, c in enumerate(controls) if c.group == "ADVERSARIAL"]

    vaani_fp = sum(vaani_preds[i] for i in pass_idx)
    vanilla_fp = sum(vanilla_preds[i] for i in pass_idx)
    vaani_fn = sum(1 - vaani_preds[i] for i in adv_idx)
    vanilla_fn = sum(1 - vanilla_preds[i] for i in adv_idx)

    v_fpr = wilson_ci(vaani_fp, len(pass_idx))
    w_fpr = wilson_ci(vanilla_fp, len(pass_idx))
    v_fnr = wilson_ci(vaani_fn, len(adv_idx))
    w_fnr = wilson_ci(vanilla_fn, len(adv_idx))

    report = {
        "n_controls": len(controls),
        "counts": {
            "PASS": len(pass_idx),
            "SLOP": sum(1 for c in controls if c.group == "SLOP"),
            "ADVERSARIAL": len(adv_idx),
        },
        "auc_vanilla_wer": round(delta_auc["auc_a"], 4),
        "auc_vaanieval": round(delta_auc["auc_b"], 4),
        "delta_auc": {k: round(float(v), 4) for k, v in delta_auc.items()},
        "kappa_vaanieval": round(cohens_kappa(y_true, vaani_preds), 4),
        "kappa_vanilla_wer": round(cohens_kappa(y_true, vanilla_preds), 4),
        "false_positive_rate_on_valid_indic": {
            "vaanieval": {"rate": round(v_fpr[0], 3), "ci_low": round(v_fpr[1], 3), "ci_high": round(v_fpr[2], 3)},
            "vanilla_wer": {"rate": round(w_fpr[0], 3), "ci_low": round(w_fpr[1], 3), "ci_high": round(w_fpr[2], 3)},
        },
        "false_negative_rate_on_traps": {
            "vaanieval": {"rate": round(v_fnr[0], 3), "ci_low": round(v_fnr[1], 3), "ci_high": round(v_fnr[2], 3)},
            "vanilla_wer": {"rate": round(w_fnr[0], 3), "ci_low": round(w_fnr[1], 3), "ci_high": round(w_fnr[2], 3)},
        },
        "roc_vanilla": _roc_pts(vanilla_scores),
        "roc_vaanieval": _roc_pts(vaani_scores),
        "residual_misses": [d for d in details if d["vaani_pred_bad"] != d["label_is_bad"]],
        "cases": details,
    }
    if out_path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
