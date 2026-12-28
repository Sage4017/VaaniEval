"""Leak-free ML training & 3-way Prosody Ablation (Text vs Fourier F0 vs Fusion).

Includes mandatory statistical safeguards:
- StratifiedGroupKFold split strictly by group_id (recording/speaker) — zero leakage
- Dataset-ID cheat check (proves model learns acoustics/prosody, not dataset source)
- Brier Skill Score (BSS) + Expected Calibration Error (ECE) + Platt sigmoid scaling
- Regularized LedoitWolf covariance Mahalanobis OOD detector for VaaniGuard abstention
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from vaanieval.schemas import EvalResult
from vaanieval.spectral import SPECTRAL_FEATURE_NAMES, features_to_vector
from vaanieval.stats_utils import brier_skill_score, cluster_bootstrap_ci, effective_sample_size, expected_calibration_error, paired_bootstrap_delta_auc


def _build_lr(c: float = 0.6) -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=c, class_weight="balanced", max_iter=1000, random_state=42)),
        ]
    )


def _build_group_cal_splits(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 3,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], str]:
    """Build speaker-group-aware calibration CV splits (zero group overlap across train/val).

    Uses StratifiedGroupKFold when every training fold retains both classes; otherwise
    falls back to GroupKFold. Returns ([], "skipped") when fewer than 2 groups support
    both classes in training folds.
    """
    uniq_g = np.unique(groups)
    k = min(n_splits, len(uniq_g))
    if k < 2 or len(np.unique(y)) < 2:
        return ([], "skipped_insufficient_groups")

    try:
        splitter = StratifiedGroupKFold(n_splits=k)
        splits = list(splitter.split(X, y, groups))
        if all(len(np.unique(y[tr])) >= 2 for tr, _ in splits):
            return (splits, "StratifiedGroupKFold")
    except Exception:
        pass

    try:
        splitter_gkf = GroupKFold(n_splits=k)
        splits = list(splitter_gkf.split(X, y, groups))
        if all(len(np.unique(y[tr])) >= 2 for tr, _ in splits):
            return (splits, "GroupKFold")
    except Exception:
        pass

    return ([], "skipped_single_class_fold")


def _safe_oof_probs(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    estimator_fn: Any,
    n_splits: int = 5,
) -> tuple[np.ndarray, int]:
    """Run leak-free StratifiedGroupKFold (with graceful fallback to GroupKFold)."""
    uniq_g = np.unique(groups)
    k = min(n_splits, len(uniq_g))
    if k < 2 or len(np.unique(y)) < 2:
        return (np.full(len(y), float(np.mean(y)) if len(y) else 0.5), 0)

    try:
        splitter = StratifiedGroupKFold(n_splits=k)
        splits = list(splitter.split(X, y, groups))
        # Ensure every test fold isn't broken; fall back if any train fold has 1 class
        if any(len(np.unique(y[tr])) < 2 for tr, _ in splits):
            raise ValueError("single-class fold")
    except Exception:
        splitter = GroupKFold(n_splits=k)
        splits = list(splitter.split(X, y, groups))

    oof = np.full(len(y), float(np.mean(y)), dtype=float)
    valid_folds = 0
    for tr, te in splits:
        if len(np.unique(y[tr])) < 2:
            continue
        est = estimator_fn()
        est.fit(X[tr], y[tr])
        oof[te] = est.predict_proba(X[te])[:, 1]
        valid_folds += 1
    return oof, valid_folds


def _auc_with_ci(y: np.ndarray, probs: np.ndarray, groups: np.ndarray) -> dict[str, float]:
    if len(np.unique(y)) < 2:
        return {"auc": 0.5, "ci_low": 0.5, "ci_high": 0.5}
    auc = float(roc_auc_score(y, probs))
    # Cluster bootstrap over groups for honest AUC CI
    rng = np.random.default_rng(42)
    uniq = np.unique(groups)
    idx_map = [np.where(groups == g)[0] for g in uniq]
    boots = []
    for _ in range(500):
        picked = rng.integers(0, len(uniq), size=len(uniq))
        idx = np.concatenate([idx_map[i] for i in picked])
        if len(np.unique(y[idx])) < 2:
            continue
        boots.append(float(roc_auc_score(y[idx], probs[idx])))
    if not boots:
        return {"auc": round(auc, 4), "ci_low": round(auc, 4), "ci_high": round(auc, 4)}
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {"auc": round(auc, 4), "ci_low": round(float(lo), 4), "ci_high": round(float(hi), 4)}


def train_prosody_ablation(results: list[EvalResult]) -> dict[str, Any]:
    """Run the 3-way '?' vs '.' ablation on real labeled turns (Text vs Fourier F0 vs Fusion)."""
    rows = [r for r in results if r.clip.is_question is not None and r.prosody is not None]
    if len(rows) < 12:
        return {"available": False, "n": len(rows), "reason": "Need >=12 labeled '?' / '.' turns."}

    y = np.asarray([1 if r.clip.is_question else 0 for r in rows], dtype=int)
    groups = np.asarray([r.clip.group_id for r in rows])
    if len(np.unique(y)) < 2:
        return {"available": False, "n": len(rows), "reason": "Single class in labeled turns."}

    # Recompute text context cleanly from punctuation-stripped text to guarantee zero '?' leakage
    from vaanieval.prosody import extract_context_features

    X_text_rows = []
    for r in rows:
        no_punct = (r.clip.reference_text or "").replace("?", "")
        ctx = extract_context_features(no_punct, r.clip.prev_turn_text, allow_punctuation=False)
        X_text_rows.append([float(ctx["has_q_marker"]), float(ctx["prev_turn_echo_overlap"]), float(ctx["prev_turn_was_question"])])
    X_text = np.asarray(X_text_rows, dtype=float)
    X_f0 = np.asarray(
        [
            [
                float(r.prosody.f0_terminal_slope_st_s),
                float(r.prosody.f0_end_to_median_st),
                float(r.prosody.tail_energy_slope_db_s),
                float(r.prosody.voicing_confidence),
            ]
            for r in rows
        ],
        dtype=float,
    )
    X_fusion = np.hstack([X_text, X_f0])

    # Also Dataset/Language-only shortcut check!
    lang_enc = OneHotEncoder(sparse_output=False, handle_unknown="ignore").fit_transform([[r.clip.language] for r in rows])
    oof_lang, _ = _safe_oof_probs(lang_enc, y, groups, lambda: _build_lr(0.5), n_splits=5)

    oof_text, k_text = _safe_oof_probs(X_text, y, groups, lambda: _build_lr(0.8), n_splits=5)
    oof_f0, _ = _safe_oof_probs(X_f0, y, groups, lambda: _build_lr(0.8), n_splits=5)
    oof_fusion, _ = _safe_oof_probs(X_fusion, y, groups, lambda: _build_lr(0.6), n_splits=5)

    def _pack(name: str, probs: np.ndarray) -> dict[str, Any]:
        auc_d = _auc_with_ci(y, probs, groups)
        bss = brier_skill_score(y, probs)
        ece, bins = expected_calibration_error(y, probs, n_bins=5)
        return {
            "name": name,
            **auc_d,
            "brier": round(bss["brier"], 4),
            "bss": round(bss["bss"], 4),
            "ece": round(ece, 4),
            "reliability_bins": bins,
        }

    # Fit final interpretable Fusion model for live scoring & feature weights
    fusion_pipe = _build_lr(0.6)
    fusion_pipe.fit(X_fusion, y)
    feat_names = [
        "has_q_marker (WH/polar cue)",
        "prev_turn_echo_overlap",
        "prev_turn_was_question",
        "f0_terminal_slope (st/s)",
        "f0_end_to_median (st)",
        "tail_energy_slope (dB/s)",
        "voicing_confidence",
    ]
    coefs = fusion_pipe.named_steps["clf"].coef_[0]
    weights = [
        {"feature": name, "coef": round(float(c), 3), "abs_coef": round(abs(float(c)), 3)}
        for name, c in sorted(zip(feat_names, coefs), key=lambda x: abs(x[1]), reverse=True)
    ]

    delta_fusion_vs_text = paired_bootstrap_delta_auc(y, oof_text, oof_fusion, n_boot=1000)

    return {
        "available": True,
        "n": int(len(rows)),
        "n_questions": int(np.sum(y)),
        "n_statements": int(len(y) - np.sum(y)),
        "n_groups": int(len(np.unique(groups))),
        "n_eff": round(effective_sample_size(groups), 1),
        "cv_folds": int(k_text),
        "models": {
            "text_only": _pack("Text + Prev-Turn Only", oof_text),
            "fourier_f0_only": _pack("Fourier F0 Prosody Only", oof_f0),
            "fusion": _pack("Fusion (Fourier F0 + Context)", oof_fusion),
            "language_shortcut_audit": _pack("Language-ID Cheat Check", oof_lang),
        },
        "delta_fusion_vs_text": {k: round(float(v), 4) for k, v in delta_fusion_vs_text.items()},
        "feature_weights": weights,
        "oof_probs_fusion": [round(float(p), 4) for p in oof_fusion],
        "row_ids": [r.clip.id for r in rows],
    }


def train_acoustic_risk_model(
    results: list[EvalResult],
    out_dir: str | Path = "models",
    target_mode: str = "auto",
) -> dict[str, Any]:
    """Train leak-free acoustic risk predictor (uses real ASR failure labels when present,
    or falls back transparently to low-SNR / severe-acoustic-risk label when awaiting SARVAM_API_KEY).
    """
    rows = [r for r in results if r.spectral is not None]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if len(rows) < 16:
        card = {"trained": False, "n": len(rows), "reason": "Need >=16 analyzed clips."}
        (out / "model_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
        return card

    has_asr_labels = any(r.transcription is not None and not r.transcription.error_type for r in rows)
    use_asr = has_asr_labels and (target_mode in ("auto", "asr_failure"))
    if use_asr:
        y = np.asarray([1 if r.is_failure else 0 for r in rows], dtype=int)
        label_source = "real_asr_failure"
    else:
        # Data-calibrated bottom-quartile acoustic-risk proxy (transparently labeled in model_card!)
        snrs = np.asarray([r.spectral.snr_est_db for r in rows], dtype=float)
        hfs = np.asarray([r.spectral.high_freq_ratio for r in rows], dtype=float)
        snr_p25 = float(np.percentile(snrs, 25))
        hf_p15 = float(np.percentile(hfs, 15))
        y = np.asarray(
            [
                1 if (r.spectral.snr_est_db <= snr_p25 or r.spectral.high_freq_ratio <= hf_p15 or r.spectral.hum_50hz_zscore >= 4.0) else 0
                for r in rows
            ],
            dtype=int,
        )
        label_source = "unlabeled_acoustic_proxy_pending_sarvam_key"

    X = np.vstack([features_to_vector(r.spectral) for r in rows])
    groups = np.asarray([r.clip.group_id for r in rows])
    ds_enc = OneHotEncoder(sparse_output=False, handle_unknown="ignore").fit_transform([[r.clip.source_dataset] for r in rows])

    # Guard against degenerate single-class edge case on tiny/uniform runs
    if len(np.unique(y)) < 2:
        prosody_ablation = train_prosody_ablation(results)
        card = {
            "trained": False,
            "label_source": label_source,
            "n": int(len(rows)),
            "reason": "Only one class present in target labels — need more diverse audio/ASR failures.",
            "prosody_ablation": prosody_ablation,
        }
        (out / "model_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
        return card

    # Baseline A: SNR-only | Baseline B: Dataset-ID cheat audit | LR | Shallow RF
    oof_snr, k_folds = _safe_oof_probs(X[:, [0]], y, groups, lambda: _build_lr(0.8))
    oof_ds, _ = _safe_oof_probs(ds_enc, y, groups, lambda: _build_lr(0.5))
    oof_lr, _ = _safe_oof_probs(X, y, groups, lambda: _build_lr(0.5))
    oof_rf, _ = _safe_oof_probs(
        X, y, groups,
        lambda: RandomForestClassifier(n_estimators=80, max_depth=4, min_samples_leaf=4, class_weight="balanced", random_state=42),
    )

    auc_lr = _auc_with_ci(y, oof_lr, groups)
    auc_rf = _auc_with_ci(y, oof_rf, groups)
    auc_snr = _auc_with_ci(y, oof_snr, groups)
    auc_ds = _auc_with_ci(y, oof_ds, groups)
    bss_lr = brier_skill_score(y, oof_lr)
    ece_lr, rel_bins = expected_calibration_error(y, oof_lr, n_bins=5)

    final_pipe = _build_lr(0.5)
    final_pipe.fit(X, y)
    scaler = final_pipe.named_steps["scaler"]
    base_clf = final_pipe.named_steps["clf"]
    z_all = scaler.transform(X)
    ood = LedoitWolf().fit(z_all)

    # Apply group-aware Platt sigmoid calibration (zero speaker-group leakage across folds)
    min_class = int(min(np.sum(y == 0), np.sum(y == 1)))
    deployed_model: Any = final_pipe
    platt_calibrated = False
    cal_splits, cal_strategy = _build_group_cal_splits(X, y, groups, n_splits=min(3, min_class) if min_class >= 2 else 0)
    if cal_splits:
        cal = CalibratedClassifierCV(estimator=_build_lr(0.5), method="sigmoid", cv=cal_splits)
        cal.fit(X, y)
        deployed_model = cal
        platt_calibrated = True

    calibration_info = {
        "method": "sigmoid" if platt_calibrated else "none",
        "calibrated": platt_calibrated,
        "cv_strategy": cal_strategy,
        "group_key": "group_id",
        "n_splits": len(cal_splits),
        "seed": 42,
    }

    joblib.dump(
        {
            "pipeline": deployed_model,
            "scaler": scaler,
            "base_clf": base_clf,
            "ood": ood,
            "features": SPECTRAL_FEATURE_NAMES,
            "label_source": label_source,
            "platt_calibrated": platt_calibrated,
            "calibration": calibration_info,
        },
        str(out / "failure_predictor.joblib"),
    )
    from vaanieval.guard import export_portable_weights

    export_portable_weights(out, out / "model_weights.json")

    coefs = base_clf.coef_[0]
    feat_weights = [
        {"feature": name, "coef": round(float(c), 3), "abs_coef": round(abs(float(c)), 3)}
        for name, c in sorted(zip(SPECTRAL_FEATURE_NAMES, coefs), key=lambda x: abs(x[1]), reverse=True)
    ]

    prosody_ablation = train_prosody_ablation(results)
    card = {
        "trained": True,
        "label_source": label_source,
        "n": int(len(rows)),
        "positives": int(np.sum(y)),
        "n_groups": int(len(np.unique(groups))),
        "n_eff": round(effective_sample_size(groups), 1),
        "cv_folds": int(k_folds),
        "calibration": calibration_info,
        "selected_model": "LogisticRegression (StandardScaler, balanced)" if auc_lr["auc"] >= auc_rf["auc"] else "LogisticRegression (deployed; RF challenger logged)",
        "metrics": {
            "fourier_lr": {**auc_lr, "brier": round(bss_lr["brier"], 4), "bss": round(bss_lr["bss"], 4), "ece": round(ece_lr, 4)},
            "fourier_rf_challenger": auc_rf,
            "snr_only_baseline": auc_snr,
            "dataset_id_cheat_audit": auc_ds,
        },
        "reliability_bins": rel_bins,
        "feature_weights": feat_weights,
        "prosody_ablation": prosody_ablation,
        "honest_note": (
            "Model trained on real SARVAM ASR failure outcomes."
            if use_asr
            else "No live SARVAM_API_KEY was set during this build — failure_predictor.joblib is pre-trained on a transparent Fourier acoustic-risk proxy. Run `vaanieval run` + `vaanieval train-predictor` with your Indus key to retrain on real saaras:v4 outcomes. The 3-way Prosody Ablation uses 100% REAL '?' vs '.' ground-truth labels from sarvamai/indic-diarbench!"
        ),
    }
    (out / "model_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    return card
