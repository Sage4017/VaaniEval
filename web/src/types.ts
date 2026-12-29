export type FailureBucket =
  | "PASS"
  | "HARMLESS_DRIFT"
  | "ACOUSTIC_FAIL"
  | "LINGUISTIC_DOMAIN_FAIL"
  | "PROSODY_FLIP"
  | "SYSTEM_FAULT";

export type GuardAction = "PROCEED" | "CONFIRM" | "RETRY" | "ESCALATE";

export interface SpectralFeatures {
  duration_s: number;
  sample_rate: number;
  rms_db: number;
  snr_est_db: number;
  low_freq_ratio: number;
  phone_band_ratio: number;
  high_freq_ratio: number;
  spectral_centroid_hz: number;
  spectral_bandwidth_hz: number;
  spectral_flatness: number;
  hum_50hz_zscore: number;
  clipping_ratio: number;
  zero_crossing_rate: number;
}

export interface ProsodyFeatures {
  speaker_median_f0_hz: number;
  f0_terminal_slope_st_s: number;
  f0_end_to_median_st: number;
  tail_energy_slope_db_s: number;
  voicing_confidence: number;
  f0_contour_st: number[];
  f0_times_s: number[];
  has_q_marker: boolean;
  prev_turn_echo_overlap: number;
  prev_turn_was_question: boolean;
}

export interface ClipRecord {
  id: string;
  source_dataset: string;
  group_id: string;
  audio_path?: string;
  language: string;
  cohort_tag: string;
  reference_text: string;
  prev_turn_text: string;
  speaker_id?: string;
  is_question: boolean | null;
  code_mix_ratio: number;
  english_words: string[];
  keyterms: string[];
  dataset_type: string;
}

export interface TranscriptionResult {
  provider: string;
  model: string;
  text: string;
  latency_ms: number;
  http_status?: number | null;
  cached?: boolean;
  error_type?: string | null;
  error_message?: string | null;
}

export interface EvalResult {
  clip: ClipRecord;
  spectral: SpectralFeatures | null;
  prosody: ProsodyFeatures | null;
  transcription?: TranscriptionResult | null;
  vanilla_wer?: number | null;
  fair_wer?: number | null;
  negation_mismatch?: boolean;
  entity_mismatch?: boolean;
  entity_report?: {
    entity_mismatch?: boolean;
    ordered_numbers_ref?: string[];
    ordered_numbers_hyp?: string[];
    swapped_slots?: { field: string; expected: string; actual: string }[];
    missing_values?: { field: string; expected: string }[];
    extra_values?: { field: string; actual: string }[];
    mismatched_slots?: { field: string; expected: string; actual: string }[];
  };
  question_mark_mismatch?: boolean;
  acoustic_prosody_mismatch?: boolean;
  prosody_evidence_source?: "text_punctuation" | "acoustic_f0" | "both" | null;
  prosody_flip?: boolean;
  predicted_question: boolean | null;
  question_prob: number | null;
  failure_bucket: FailureBucket;
  is_failure: boolean;
  deceptive_pass: boolean;
  triage_score: number;
  guard_risk?: number | null;
  guard_action?: string | null;
  reasons: string[];
  recommended_fix: string;
  spectrogram_file?: string | null;
  audio_public_url?: string | null;
  psd_freqs_hz: number[];
  psd_db: number[];
}

export interface RunPayload {
  summary: {
    n: number;
    n_groups: number;
    n_eff: number;
    has_live_asr: boolean;
    bucket_counts: Record<string, number>;
    failure_rate: {
      rate: number;
      ci_low: number;
      ci_high: number;
      method?: string;
      resampling_unit?: string;
      n_boot?: number;
      n_clips?: number;
      n_groups?: number;
      n_eff?: number;
    };
    failure_rate_independent_wilson?: {
      rate: number;
      ci_low: number;
      ci_high: number;
      method: string;
    };
    acoustic_summary: {
      median_snr_db: number | null;
      median_hf_ratio: number | null;
      hum_detected_count: number;
    };
    latency_ms?: { n: number; p50: number | null; p90: number | null; p95: number | null };
  };
  top_triage_ids: string[];
  results: EvalResult[];
}

export interface ABCompareReport {
  status: string;
  exit_code: number;
  cohort?: string;
  delta: number;
  ci_low: number;
  ci_high: number;
  n_pairs: number;
  n_eff: number;
  reason: string;
  fixed: string[];
  regressed: string[];
  base_pass_rate: number;
  cand_pass_rate: number;
  base_vanilla_wer?: number;
  cand_vanilla_wer?: number;
  base_fair_wer?: number;
  cand_fair_wer?: number;
  base_lat_p50?: number | null;
  cand_lat_p50?: number | null;
  mcnemar?: { p_value: number; b_a_only: number; c_b_only: number; discordant: number };
}

export interface JudgeStabilityReport {
  n_pairs: number;
  flips: number;
  flip_rate: number;
}

export interface CalibrationCase {
  id: string;
  group: "PASS" | "SLOP" | "ADVERSARIAL";
  category: string;
  label_is_bad: boolean;
  reference_text: string;
  candidate_text: string;
  vanilla_wer: number;
  fair_wer: number;
  vanilla_pred_bad: boolean;
  vaani_pred_bad: boolean;
  bucket: string;
  deceptive_pass: boolean;
  note: string;
}

export interface CalibrationReport {
  n_controls: number;
  counts: { PASS: number; SLOP: number; ADVERSARIAL: number };
  auc_vanilla_wer: number;
  auc_vaanieval: number;
  delta_auc: { auc_a: number; auc_b: number; delta: number; ci_low: number; ci_high: number; p_two_sided: number };
  kappa_vaanieval: number;
  kappa_vanilla_wer: number;
  false_positive_rate_on_valid_indic: {
    vaanieval: { rate: number; ci_low: number; ci_high: number };
    vanilla_wer: { rate: number; ci_low: number; ci_high: number };
  };
  false_negative_rate_on_traps: {
    vaanieval: { rate: number; ci_low: number; ci_high: number };
    vanilla_wer: { rate: number; ci_low: number; ci_high: number };
  };
  roc_vanilla: { fpr: number; tpr: number }[];
  roc_vaanieval: { fpr: number; tpr: number }[];
  residual_misses: CalibrationCase[];
  cases: CalibrationCase[];
}

export interface AblationModelStats {
  name: string;
  auc: number;
  ci_low: number;
  ci_high: number;
  brier: number;
  bss: number;
  ece: number;
}

export interface ModelCard {
  trained: boolean;
  label_source: string;
  n: number;
  positives: number;
  n_groups: number;
  n_eff: number;
  cv_folds: number;
  metrics: {
    fourier_lr: AblationModelStats;
    fourier_rf_challenger: { auc: number; ci_low: number; ci_high: number };
    snr_only_baseline: { auc: number; ci_low: number; ci_high: number };
    dataset_id_cheat_audit: { auc: number; ci_low: number; ci_high: number };
  };
  feature_weights: { feature: string; coef: number; abs_coef: number }[];
  prosody_ablation: {
    available: boolean;
    n?: number;
    n_questions?: number;
    n_statements?: number;
    n_groups?: number;
    n_eff?: number;
    models?: {
      text_only: AblationModelStats;
      fourier_f0_only: AblationModelStats;
      fusion: AblationModelStats;
      language_shortcut_audit: AblationModelStats;
    };
    delta_fusion_vs_text?: { delta: number; ci_low: number; ci_high: number; p_two_sided: number };
    feature_weights?: { feature: string; coef: number; abs_coef: number }[];
  };
  honest_note: string;
}

export interface KeytermFix {
  term: string;
  score: number;
  failure_hits: number;
  source: string;
  example_clip_id: string;
}

export interface GuardBench {
  runs: number;
  p50_ms: number;
  p95_ms: number;
  max_ms: number;
}

export interface FieldTelephonyCatch {
  id: string;
  language: string;
  category: string;
  bucket: string;
  transcribe_excerpt: string;
  codemix_excerpt: string;
  impact: string;
}

export interface FieldTelephonyPayload {
  source: string;
  n_calls: number;
  n_turns: number;
  total_duration_s: number;
  languages: Record<string, number>;
  acoustics: {
    median_snr_db: number;
    median_hf_above_3400hz_pct: number;
    median_phone_band_300_3400hz_pct: number;
    wideband_hf_benchmark_pct: number;
    pstn_container_mismatch_detected: boolean;
  };
  guardrail_pstn_calibration: {
    before_wideband_model: Record<string, number>;
    after_pstn_calibrated: Record<string, number>;
    before_alert_pct: number;
    after_alert_pct: number;
    false_alert_drop_pp: number;
    cpu_p50_ms: number;
    cpu_p95_ms: number;
  };
  anonymized_catches: FieldTelephonyCatch[];
}

export interface TtsAuditItem {
  slug: string;
  language: string;
  action: GuardAction;
  model: string;
  speaker?: string;
  text: string;
  audio_url: string;
  spectral: SpectralFeatures;
}

export interface ThreeArmArm {
  key: string;
  label: string;
  vanilla_wer: number;
  fair_wer: number;
  pass_rate: number;
  lat_p50_ms: number;
}

export interface ThreeArmExample {
  id: string;
  ref: string;
  audio_file: string;
  spectrogram_file: string;
  arm_a_text: string;
  arm_a_wer: number;
  arm_b_text: string;
  arm_b_wer: number;
  arm_c_text: string;
  arm_c_wer: number;
  total_gain: number;
  kt_gain: number;
  has_audio?: boolean;
}

export interface ThreeArmAblation {
  cohort: string;
  arms: ThreeArmArm[];
  delta_mode_only_fair_wer: number;
  delta_keyterms_only_fair_wer: number;
  delta_total_fair_wer: number;
  gate_c_vs_a: { status: string; exit_code: number; delta: number; reason: string; mcnemar?: { p_value: number } };
  gate_c_vs_b: { status: string; exit_code: number; delta: number; reason: string; mcnemar?: { p_value: number } };
  top_examples: ThreeArmExample[];
}
