export type FindingState =
  | "active_acne"
  | "resolving_lesion"
  | "post_inflammatory_change"
  | "scar"
  | "mimic_or_nonacne"
  | "uncertain";

export type CaptureView =
  | "front"
  | "left_oblique"
  | "right_oblique"
  | "left_profile"
  | "right_profile"
  | "close_up"
  | "unspecified";

export interface ModelStatus {
  release_loaded: boolean;
  analysis_enabled: boolean;
  clinical_accuracy_established: boolean;
  physical_depth_supported: false;
  environment: string;
  release_id?: string;
  ontology_version?: string;
}

export interface ImageMetadata {
  encoded_sha256: string;
  encoded_bytes: number;
  detected_format: "jpeg" | "png" | "webp";
  detected_media_type: "image/jpeg" | "image/png" | "image/webp";
  original_width_px: number;
  original_height_px: number;
  oriented_width_px: number;
  oriented_height_px: number;
  exif_orientation_applied: boolean;
  metadata_retained_for_analysis: false;
}

export interface PreflightResponse {
  schema_version: "dermamap-image-preflight.1";
  accepted: true;
  image: ImageMetadata;
  resolution_band: "limited" | "standard" | "high";
  warnings: string[];
  diagnostic_result_produced: false;
  physical_depth_mm: null;
}

export type PreflightState =
  | { phase: "idle" }
  | { phase: "checking" }
  | { phase: "accepted"; response: PreflightResponse }
  | { phase: "error"; message: string };

export interface BoundingBox {
  x_min: number;
  y_min: number;
  x_max: number;
  y_max: number;
}

export interface EvidenceFinding {
  finding_id: string;
  state: FindingState;
  box: BoundingBox;
  model_score: number;
  active_type: string | null;
  post_inflammatory_type: string | null;
  scar_type: string | null;
  hard_negative_type: string | null;
  deep_lesion_suspicion: "yes" | "no" | "uncertain";
  uncertainty_reasons: string[];
  physical_depth_mm: null;
}

export interface SeverityAssessment {
  iga_grade:
    | "iga_0_clear"
    | "iga_1_almost_clear"
    | "iga_2_mild"
    | "iga_3_moderate"
    | "iga_4_severe";
  iga_grade_index: number;
  grade_model_score: number;
  pih_burden: "none" | "mild" | "moderate" | "severe";
  pih_burden_index: number;
  predominant_morphology:
    | "comedonal"
    | "papulopustular"
    | "nodulocystic"
    | "mixed";
  uncertainty_reasons: string[];
}

export interface RegionFinding {
  approximate_region:
    | "forehead"
    | "left_cheek"
    | "right_cheek"
    | "nose_perioral"
    | "chin";
  finding_count: number;
  active_acne_count: number;
  post_inflammatory_count: number;
}

export interface LesionTypeCount {
  lesion_class: string;
  display_name: string;
  count: number;
  small_count: number;
  medium_count: number;
  large_count: number;
}

export interface GradingBreakdown {
  iga_grade: number;
  iga_label: string;
  gags_score: number;
  gags_band: string;
  rationale: string;
  inflammatory_count: number;
  comedonal_count: number;
  nodule_count: number;
  derivation: "rule_based_from_counts";
}

export interface RegionInvolvement {
  region: string;
  display_name: string;
  assessable: boolean;
  assessable_fraction: number;
  affected_area_percent: number;
  erythema_index: number;
  erythema_band: "none" | "mild" | "moderate" | "marked";
}

export interface AnalysisResult {
  schema_version: "dermamap-visible-evidence-response.2";
  analysis_id: string;
  model_release_id: string;
  ontology_version: string;
  ontology_fingerprint: string;
  status: "complete" | "partial" | "abstained";
  image: ImageMetadata;
  findings: EvidenceFinding[];
  summary: {
    visible_candidate_count: number;
    active_acne_candidate_count: number;
    resolving_lesion_candidate_count: number;
    post_inflammatory_candidate_count: number;
    scar_candidate_count: number;
    mimic_or_nonacne_candidate_count: number;
    uncertain_candidate_count: number;
  };
  severity: SeverityAssessment | null;
  regions: RegionFinding[];
  lesion_types: LesionTypeCount[];
  region_involvement: RegionInvolvement[];
  grading: GradingBreakdown | null;
  detection_sensitivity: number;
  clinical_accuracy_established: boolean;
  treatment_recommendation_produced: false;
  physical_depth_mm: null;
  limitations: string[];
}

export interface ApiFailure {
  schema_version: "dermamap-api-error.1";
  code: string;
  message: string;
  retryable: boolean;
  findings: [];
  physical_depth_mm: null;
}

export type AnalysisState =
  | { phase: "idle" }
  | { phase: "ready" }
  | { phase: "submitting" }
  | { phase: "unavailable"; failure: ApiFailure }
  | { phase: "complete"; result: AnalysisResult }
  | { phase: "error"; message: string };

export interface UploadMetadata {
  file: File;
  objectUrl: string;
  width: number;
  height: number;
  captureView: CaptureView;
}

// ---------------------------------------------------------------- clinic ---

export type BiologicalSex = "female" | "male" | "intersex" | "not_stated";
export type FitzpatrickType = "i" | "ii" | "iii" | "iv" | "v" | "vi" | "not_assessed";
export type AcneOnset =
  | "adolescent"
  | "adult_onset"
  | "persistent_from_adolescence"
  | "not_stated";

export interface PatientIntake {
  display_name: string | null;
  age_years: number | null;
  sex: BiologicalSex;
  fitzpatrick_type: FitzpatrickType;
  childbearing_potential: boolean | null;
  contraception_in_use: boolean | null;
  marital_status: string | null;
  acne_onset: AcneOnset;
  duration_months: number | null;
  current_treatment: string | null;
  relevant_history: string | null;
  consent_given: boolean;
  consent_for_research: boolean;
}

export interface PatientRecord extends Omit<PatientIntake, "consent_given" | "consent_for_research"> {
  patient_id: string;
  consent_basis: string;
  consent_recorded_on: string | null;
}

export interface PatientCreated {
  patient: PatientRecord;
  teratogen_precaution_required: boolean;
}

export interface CadiAnswers {
  aggression_or_embarrassment: number;
  social_interference: number;
  public_avoidance: number;
  mood_about_skin: number;
  self_rated_severity: number;
}

export interface ClassChange {
  lesion_class: string;
  display_name: string;
  baseline_count: number;
  current_count: number;
  absolute_change: number;
  percent_change: number | null;
}

export interface ProgressReport {
  comparable: boolean;
  verdict?: "comparable" | "marginal" | "not_comparable";
  reasons?: string[];
  reason?: string;
  visit_count?: number;
  days_between?: number;
  summary?: string;
  iga_change?: number | null;
  cadi_change?: number | null;
  inflammatory_change?: number;
  comedonal_change?: number;
  class_changes?: ClassChange[];
}

export type FindingVerdict = "confirmed" | "wrong_class" | "not_a_lesion" | "uncertain";

export interface LearningStatus {
  review_count: number;
  complete_review_count?: number;
  reviewer_count?: number;
  ready_for_training: boolean;
  blockers: string[];
  observed_precision: number | null;
  observed_recall: number | null;
}
