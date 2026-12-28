"""Statistical & probabilistic reliability helpers (zero naked averages).

Includes:
- Wilson score 95% CI + Rule of Three upper bound when k == 0
- Effective sample size (n_eff) adjusted for speaker/session clustering (ICC)
- Cluster (block) bootstrap CI resampling group_id, never individual clips
- Exact McNemar's test (exact binomial on discordant pairs)
- Paired Wilcoxon signed-rank + paired cluster-bootstrap delta CI
- Benjamini-Hochberg FDR adjustment across subgroup tests
- Empirical Bayes Beta-Binomial shrinkage for small cohorts
- 3-state CI regression gate (REGRESSION / INCONCLUSIVE / PASS)
- Brier Skill Score, Expected Calibration Error, Bayes cost threshold tau*
- Cohen's kappa + paired-bootstrap delta-AUC CI + Spearman rank correlation
"""

from __future__ import annotations

import math
from typing import Callable, Optional, Sequence

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """Return (point_estimate, low, high) using Wilson score interval."""
    if n <= 0:
        return (0.0, 0.0, 1.0)
    k = max(0, min(int(k), int(n)))
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    low = max(0.0, center - half)
    high = min(1.0, center + half)
    if k == 0:
        high = max(high, min(1.0, 3.0 / n))  # Rule of Three conservative ceiling
    return (float(p), float(low), float(high))


def rule_of_three_upper(n: int) -> float:
    """95% upper bound on failure probability when 0 events observed in n trials."""
    if n <= 0:
        return 1.0
    return float(min(1.0, 3.0 / n))


def estimate_icc(values: Sequence[float], groups: Sequence[str]) -> float:
    """One-way random-effects ICC(1) clipped to [0, 1] for speaker clustering."""
    vals = np.asarray(values, dtype=float)
    grp_arr = np.asarray(groups)
    unique = np.unique(grp_arr)
    if len(unique) < 2 or len(vals) <= len(unique):
        return 0.0

    grand_mean = float(np.mean(vals))
    sizes = []
    group_means = []
    ssw = 0.0
    ssb = 0.0
    for g in unique:
        g_vals = vals[grp_arr == g]
        m = len(g_vals)
        sizes.append(m)
        gm = float(np.mean(g_vals))
        group_means.append(gm)
        ssw += float(np.sum((g_vals - gm) ** 2))
        ssb += m * (gm - grand_mean) ** 2

    k = len(unique)
    n = len(vals)
    df_b = k - 1
    df_w = n - k
    if df_b <= 0 or df_w <= 0:
        return 0.0
    msb = ssb / df_b
    msw = ssw / df_w
    sizes_arr = np.asarray(sizes, dtype=float)
    m0 = (n - np.sum(sizes_arr ** 2) / n) / df_b
    denom = msb + (m0 - 1.0) * msw
    if denom <= 1e-12:
        return 0.0
    return float(np.clip((msb - msw) / denom, 0.0, 1.0))


def effective_sample_size(groups: Sequence[str], icc: float = 0.15) -> float:
    """Design-effect adjusted sample size n_eff = n / (1 + (m_bar - 1) * icc)."""
    n = len(groups)
    if n == 0:
        return 0.0
    unique, counts = np.unique(np.asarray(groups), return_counts=True)
    if len(unique) == 0:
        return float(n)
    m_bar = float(np.mean(counts))
    icc_c = float(np.clip(icc, 0.0, 1.0))
    design_effect = 1.0 + max(0.0, m_bar - 1.0) * icc_c
    return float(n / design_effect)


def cluster_bootstrap_ci(
    values: Sequence[float],
    groups: Sequence[str],
    stat_fn: Callable[[np.ndarray], float] = np.mean,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Percentile cluster-bootstrap CI resampling unique groups (not individual rows)."""
    vals = np.asarray(values, dtype=float)
    if len(vals) == 0:
        return (0.0, 0.0, 0.0)
    point = float(stat_fn(vals))
    grp_arr = np.asarray(groups)
    unique = np.unique(grp_arr)
    if len(unique) < 2:
        return (point, point, point)

    idx_by_group = [np.where(grp_arr == g)[0] for g in unique]
    rng = np.random.default_rng(seed)
    n_g = len(unique)
    boots = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        picked = rng.integers(0, n_g, size=n_g)
        sample_idx = np.concatenate([idx_by_group[i] for i in picked])
        boots[b] = float(stat_fn(vals[sample_idx]))

    low = float(np.quantile(boots, alpha / 2.0))
    high = float(np.quantile(boots, 1.0 - alpha / 2.0))
    return (point, low, high)


def exact_mcnemar_test(a_pass: Sequence[bool], b_pass: Sequence[bool]) -> dict[str, float | int]:
    """Exact two-sided McNemar test on paired binary outcomes."""
    a = np.asarray(a_pass, dtype=bool)
    b = np.asarray(b_pass, dtype=bool)
    if len(a) != len(b) or len(a) == 0:
        return {"n": 0, "b_a_only": 0, "c_b_only": 0, "p_value": 1.0, "delta": 0.0}

    b_only = int(np.sum(a & (~b)))  # A passed, B failed
    c_only = int(np.sum((~a) & b))  # A failed, B passed
    discordant = b_only + c_only
    if discordant == 0:
        p_val = 1.0
    else:
        p_val = float(stats.binomtest(c_only, discordant, p=0.5, alternative="two-sided").pvalue)
    return {
        "n": int(len(a)),
        "b_a_only": b_only,
        "c_b_only": c_only,
        "discordant": discordant,
        "p_value": p_val,
        "delta": float(np.mean(b) - np.mean(a)),
    }


def paired_wilcoxon(a: Sequence[float], b: Sequence[float]) -> float:
    """Two-sided Wilcoxon signed-rank p-value for paired continuous metrics."""
    diff = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    if len(diff) < 2 or np.allclose(diff, 0.0):
        return 1.0
    try:
        return float(stats.wilcoxon(diff, zero_method="wilcox", alternative="two-sided").pvalue)
    except ValueError:
        return 1.0


def benjamini_hochberg(p_values: Sequence[float]) -> list[float]:
    """Benjamini-Hochberg FDR adjusted p-values (monotonic, clipped to [0, 1])."""
    m = len(p_values)
    if m == 0:
        return []
    p_arr = np.asarray(p_values, dtype=float)
    order = np.argsort(p_arr)
    ranked = p_arr[order]
    adj = np.empty(m, dtype=float)
    prev = 1.0
    for i in range(m - 1, -1, -1):
        val = min(prev, ranked[i] * m / (i + 1))
        adj[i] = min(1.0, max(0.0, val))
        prev = adj[i]
    out = np.empty(m, dtype=float)
    out[order] = adj
    return [float(x) for x in out]


def beta_binomial_shrink(
    k: int, n: int, global_rate: float, strength: float = 10.0
) -> dict[str, float]:
    """Empirical Bayes Beta-Binomial posterior mean & 95% credible interval."""
    g = float(np.clip(global_rate, 1e-3, 1.0 - 1e-3))
    alpha0 = g * strength
    beta0 = (1.0 - g) * strength
    post_a = alpha0 + max(0, int(k))
    post_b = beta0 + max(0, int(n) - int(k))
    mean = post_a / (post_a + post_b)
    low, high = stats.beta.ppf([0.025, 0.975], post_a, post_b)
    return {
        "raw_rate": float(k / n) if n > 0 else 0.0,
        "shrunk_rate": float(mean),
        "ci_low": float(low),
        "ci_high": float(high),
        "n": float(n),
        "underpowered": float(n < 20),
    }


def three_state_ci_gate(
    base_pass: Sequence[bool],
    cand_pass: Sequence[bool],
    groups: Sequence[str],
    min_practical_drop: float = 0.02,
    alpha: float = 0.05,
    n_boot: int = 2000,
) -> dict[str, object]:
    """Return REGRESSION (exit 1), INCONCLUSIVE (exit 0 + warn), or PASS (exit 0)."""
    a = np.asarray(base_pass, dtype=float)
    b = np.asarray(cand_pass, dtype=float)
    if len(a) != len(b) or len(a) == 0:
        return {"status": "INCONCLUSIVE", "exit_code": 0, "reason": "No paired clips available."}

    delta_vals = b - a
    point, low, high = cluster_bootstrap_ci(delta_vals, groups, np.mean, n_boot=n_boot, alpha=alpha)
    mc = exact_mcnemar_test(base_pass, cand_pass)
    p_val = float(mc["p_value"])

    if high < 0.0 and p_val < alpha and point <= -min_practical_drop:
        status = "REGRESSION"
        exit_code = 1
        reason = f"Significant drop of {point*100:.1f} pp (95% CI [{low*100:.1f}, {high*100:.1f}], p={p_val:.4f})."
    elif low > 0.0 and p_val < alpha:
        status = "PASS"
        exit_code = 0
        reason = f"Significant lift of +{point*100:.1f} pp (95% CI [{low*100:.1f}, {high*100:.1f}], p={p_val:.4f})."
    elif low <= 0.0 <= high:
        # Rough paired sample size estimate to halve CI width
        half_w = max(1e-6, (high - low) / 2.0)
        est_needed = int(math.ceil(len(a) * (half_w / max(min_practical_drop, 0.02)) ** 2))
        est_needed = min(est_needed, 5000)
        status = "INCONCLUSIVE"
        exit_code = 0
        reason = (
            f"Delta {point*100:+.1f} pp spans zero (95% CI [{low*100:.1f}, {high*100:.1f}], p={p_val:.4f}). "
            f"Need ~{est_needed} paired clips to resolve +/-{min_practical_drop*100:.0f} pp."
        )
    else:
        status = "PASS"
        exit_code = 0
        reason = f"Non-inferior (delta {point*100:+.1f} pp, 95% CI [{low*100:.1f}, {high*100:.1f}])."

    est_icc = estimate_icc(delta_vals, groups)
    return {
        "status": status,
        "exit_code": exit_code,
        "delta": point,
        "ci_low": low,
        "ci_high": high,
        "mcnemar": mc,
        "n_pairs": len(a),
        "estimated_icc": round(est_icc, 4),
        "n_eff": effective_sample_size(groups, icc=max(est_icc, 0.05)),
        "reason": reason,
    }


def brier_skill_score(y_true: Sequence[int], y_prob: Sequence[float]) -> dict[str, float]:
    """Return Brier score, base-rate reference BS, and Brier Skill Score (BSS)."""
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    if len(y) == 0:
        return {"brier": 0.0, "brier_ref": 0.0, "bss": 0.0}
    bs = float(np.mean((p - y) ** 2))
    p_bar = float(np.mean(y))
    bs_ref = float(p_bar * (1.0 - p_bar))
    bss = 0.0 if bs_ref <= 1e-12 else float(1.0 - bs / bs_ref)
    return {"brier": bs, "brier_ref": bs_ref, "bss": bss}


def expected_calibration_error(
    y_true: Sequence[int], y_prob: Sequence[float], n_bins: int = 6
) -> tuple[float, list[dict[str, float]]]:
    """Compute ECE and reliability-diagram bins (quantile-safe)."""
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    if len(y) == 0:
        return (0.0, [])
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins = []
    for i in range(n_bins):
        mask = (p >= edges[i]) & (p < edges[i + 1] if i < n_bins - 1 else p <= edges[i + 1])
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        mean_p = float(np.mean(p[mask]))
        mean_y = float(np.mean(y[mask]))
        ece += (cnt / len(y)) * abs(mean_y - mean_p)
        bins.append({"bin_low": float(edges[i]), "bin_high": float(edges[i + 1]), "n": cnt, "pred": mean_p, "actual": mean_y})
    return (float(ece), bins)


def bayes_cost_threshold(c_fn: float = 5.0, c_fp: float = 1.0) -> float:
    """Exact Bayes-optimal probability cutoff tau* = C_FP / (C_FP + C_FN)."""
    if c_fn < 0 or c_fp < 0 or (c_fn + c_fp) <= 0:
        return 0.5
    return float(c_fp / (c_fp + c_fn))


def cohens_kappa(y_a: Sequence[int], y_b: Sequence[int]) -> float:
    """Chance-corrected inter-rater agreement Cohen's kappa."""
    a = np.asarray(y_a, dtype=int)
    b = np.asarray(y_b, dtype=int)
    if len(a) == 0 or len(a) != len(b):
        return 0.0
    po = float(np.mean(a == b))
    p_a1 = float(np.mean(a == 1))
    p_b1 = float(np.mean(b == 1))
    pe = p_a1 * p_b1 + (1.0 - p_a1) * (1.0 - p_b1)
    if abs(1.0 - pe) <= 1e-12:
        return 1.0 if po == 1.0 else 0.0
    return float((po - pe) / (1.0 - pe))


def paired_bootstrap_delta_auc(
    y_true: Sequence[int],
    score_a: Sequence[float],
    score_b: Sequence[float],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap CI for AUC(score_b) - AUC(score_a)."""
    y = np.asarray(y_true, dtype=int)
    sa = np.asarray(score_a, dtype=float)
    sb = np.asarray(score_b, dtype=float)
    if len(np.unique(y)) < 2:
        return {"auc_a": 0.5, "auc_b": 0.5, "delta": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_two_sided": 1.0}
    auc_a = float(roc_auc_score(y, sa))
    auc_b = float(roc_auc_score(y, sb))
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y[idx])) < 2:
            continue
        diffs.append(float(roc_auc_score(y[idx], sb[idx]) - roc_auc_score(y[idx], sa[idx])))
    if not diffs:
        return {"auc_a": auc_a, "auc_b": auc_b, "delta": auc_b - auc_a, "ci_low": 0.0, "ci_high": 0.0, "p_two_sided": 1.0}
    arr = np.asarray(diffs)
    low, high = np.quantile(arr, [0.025, 0.975])
    p_pos = float(np.mean(arr >= 0.0))
    p_neg = float(np.mean(arr <= 0.0))
    p_two = min(1.0, 2.0 * min(p_pos, p_neg))
    return {
        "auc_a": auc_a,
        "auc_b": auc_b,
        "delta": auc_b - auc_a,
        "ci_low": float(low),
        "ci_high": float(high),
        "p_two_sided": p_two,
    }


def spearman_with_ci(
    x: Sequence[float], y: Sequence[float], n_boot: int = 1000, seed: int = 42
) -> dict[str, float]:
    """Spearman rank correlation with bootstrap 95% CI."""
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    if len(xa) < 5 or np.std(xa) < 1e-12 or np.std(ya) < 1e-12:
        return {"rho": 0.0, "p_value": 1.0, "ci_low": 0.0, "ci_high": 0.0}
    res = stats.spearmanr(xa, ya)
    rho = float(0.0 if np.isnan(res.statistic) else res.statistic)
    pval = float(1.0 if np.isnan(res.pvalue) else res.pvalue)
    rng = np.random.default_rng(seed)
    n = len(xa)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if np.std(xa[idx]) < 1e-12 or np.std(ya[idx]) < 1e-12:
            continue
        r = stats.spearmanr(xa[idx], ya[idx]).statistic
        if not np.isnan(r):
            boots.append(float(r))
    if not boots:
        return {"rho": rho, "p_value": pval, "ci_low": rho, "ci_high": rho}
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {"rho": rho, "p_value": pval, "ci_low": float(lo), "ci_high": float(hi)}


def percentile_summary(values: Sequence[float]) -> dict[str, Optional[float]]:
    """Non-parametric tail summary; suppresses p99 when n < 300."""
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    if n == 0:
        return {"n": 0, "p50": None, "p90": None, "p95": None, "p99": None}
    return {
        "n": int(n),
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)) if n >= 300 else None,
    }
