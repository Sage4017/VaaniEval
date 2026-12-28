# VaaniEval Architecture

VaaniEval separates **deterministic audio/statistical evaluation** from **LLM/API calls** so every metric is reproducible, auditable, and runnable offline once cached.

## Module Map (`vaanieval/`)

| Module | Responsibility |
| :--- | :--- |
| `spectral.py` | Analysis-only Fourier pipeline: 16 kHz mono load, STFT spectrogram PNG export, Welch PSD curve, vectorized P15-vs-P85 blind SNR, MAD z-score 50/100/150 Hz hum scan, and sub-band energy ratios. |
| `prosody.py` | Speaker-normalized FFT-autocorrelation `F0` contour extraction over the final ~1 s plus punctuation-leak-free `prev_turn` context cues (`allow_punctuation=False` by default). |
| `score.py` | Unicode-safe Indic text normalizer, `vanilla_wer` vs `fair_wer`, negation/entity/prosody flip checks, and explicit `SYSTEM_FAULT` handling. |
| `triage.py` | Zero-label & labeled priority scoring (`compute_triage_score`, `rank_calls_for_review`) placing `SYSTEM_FAULT` and deceptive passes ahead of clean audio. |
| `stats_utils.py` | Wilson 95% CIs, Rule of Three, speaker-clustered effective sample size (`n_eff`), cluster bootstrap, Exact McNemar, Wilcoxon signed-rank, Benjamini-Hochberg FDR, Beta-Binomial shrinkage, 3-state CI gate, BSS/ECE, Bayes `τ*`, Cohen's κ, and paired-bootstrap `ΔAUC`. |
| `autofix.py` | Ranked `saaras:v4` `keyterms` extractor (`≤50` cap) and paired 3-state A/B gate (`compare_paired_runs`). |
| `predict.py` | `StratifiedGroupKFold` acoustic risk & balanced `?`/`.` prosody ablation models, Dataset-ID and Language-ID cheat audits, and `LedoitWolf` OOD detector. |
| `calibrate.py` | Meta-calibration harness running `suites/calibration_controls.yaml` (`42` labeled traps) against Vanilla WER. |
| `guard.py` | Drop-in CPU `VaaniGuard` SDK (`PROCEED` / `CONFIRM` / `RETRY` / `ESCALATE`) with regional prompts and `check_parallel_with_stt`. |
| `cache.py` | SQLite SHA-256 response cache and pre-flight STT credit estimator (`estimate_run_credits`). |
| `adapters/` | Provider interfaces (`base.py`, `sarvam.py` with retry on `429` & hard stop on `402`, `whisper_local.py`, `webhook.py`). |
| `datasets_loader.py` | Pure `httpx` + `ffmpeg` streaming loader for ungated `CC-BY-4.0` Hugging Face slices (paginates offsets `0` and `15` to balance Hindi/Marathi `?` turns). |
| `server.py` | FastAPI live local server with `_safe_resolve_under` path-traversal guard, upload limits (`5 MB` / `30 s`), media allowlist, and static serving of `web/dist`. |
| `cli.py` | Unified `vaanieval` CLI (`fetch`, `run`, `triage`, `autofix`, `calibrate`, `compare`, `train`, `predict`, `serve`). |

## Statistical & Integrity Guarantees

1. **Zero synthetic noise:** Fourier features measure real microphone/room/codec artifacts only.
2. **No silent provider drops:** `suites/fault_cases.yaml` enforces `HTTP_429`, `402`, `500`, `503`, and `ReadTimeout` mapping to `SYSTEM_FAULT`.
3. **No target leakage:** `prosody.py` strips terminal `?` during ML evaluation; `predict.py` reports `dataset_id_cheat_audit` and `language_shortcut_audit` explicitly.
4. **3-state CI gate:** `vaanieval compare` returns `PASS`, `INCONCLUSIVE`, or `REGRESSED` using speaker-clustered CIs and Exact McNemar — preventing overclaiming small deltas like Arm C vs Arm B (`-0.23 pp`, `p = 1.0`).
5. **Secret isolation:** `SARVAM_API_KEY` stays strictly in local `.env` (gitignored); Vercel static builds require zero environment variables.

## Data Flow

```mermaid
sequenceDiagram
    participant U as Audio / Mic
    participant G as VaaniGuard (CPU ~21ms)
    participant S as Sarvam saaras:v4 (~265ms)
    participant T as Triage & Scorer
    participant B as bulbul:v4-flash

    par Parallel Execution (~0ms net overhead)
        U->>G: 16kHz PCM waveform
        G-->>G: STFT/PSD + blind SNR + hum + F0 + OOD
    and
        U->>S: Audio turn
        S-->>T: Transcript + punctuation + latency
    end
    G-->>T: Risk score + tau* decision
    alt action is RETRY or CONFIRM
        T->>B: Play regional recovery prompt
    else action is PROCEED
        T-->>U: Continue voice flow
    end
```
