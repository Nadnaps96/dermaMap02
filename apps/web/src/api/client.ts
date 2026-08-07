import type {
  CadiAnswers,
  FindingVerdict,
  LearningStatus,
  PatientCreated,
  PatientIntake,
  PatientRecord,
  ProgressReport,
  AnalysisResult,
  ApiFailure,
  BoundingBox,
  EvidenceFinding,
  FindingState,
  ModelStatus,
  PreflightResponse,
} from "@/types/api";

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL ?? "/api").replace(/\/$/, "");
const FINDING_STATES = new Set<FindingState>([
  "active_acne",
  "resolving_lesion",
  "post_inflammatory_change",
  "scar",
  "mimic_or_nonacne",
  "uncertain",
]);

export class ApiUnavailableError extends Error {
  constructor(readonly failure: ApiFailure) {
    super(failure.message);
    this.name = "ApiUnavailableError";
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isNormalizedBox(value: unknown): value is BoundingBox {
  if (!isRecord(value)) return false;
  const values = [value.x_min, value.y_min, value.x_max, value.y_max];
  if (!values.every((item) => typeof item === "number" && Number.isFinite(item))) {
    return false;
  }
  const { x_min, y_min, x_max, y_max } = value as Record<string, number>;
  return (
    x_min >= 0 &&
    y_min >= 0 &&
    x_max <= 1 &&
    y_max <= 1 &&
    x_max > x_min &&
    y_max > y_min
  );
}

function isFinding(value: unknown): value is EvidenceFinding {
  if (!isRecord(value)) return false;
  return (
    typeof value.finding_id === "string" &&
    FINDING_STATES.has(value.state as FindingState) &&
    isNormalizedBox(value.box) &&
    typeof value.model_score === "number" &&
    Number.isFinite(value.model_score) &&
    value.model_score >= 0 &&
    value.model_score <= 1 &&
    ["active_type", "post_inflammatory_type", "scar_type", "hard_negative_type"].every(
      (key) => value[key] === null || typeof value[key] === "string",
    ) &&
    (value.deep_lesion_suspicion === "yes" ||
      value.deep_lesion_suspicion === "no" ||
      value.deep_lesion_suspicion === "uncertain") &&
    Array.isArray(value.uncertainty_reasons) &&
    value.uncertainty_reasons.every((reason) => typeof reason === "string") &&
    value.physical_depth_mm === null
  );
}

function isSeverityAssessment(value: unknown): boolean {
  if (!isRecord(value)) {
    return false;
  }
  const grades = [
    "iga_0_clear",
    "iga_1_almost_clear",
    "iga_2_mild",
    "iga_3_moderate",
    "iga_4_severe",
  ];
  const burdens = ["none", "mild", "moderate", "severe"];
  const morphologies = ["comedonal", "papulopustular", "nodulocystic", "mixed"];
  return (
    grades.includes(value.iga_grade as string) &&
    typeof value.iga_grade_index === "number" &&
    value.iga_grade_index === grades.indexOf(value.iga_grade as string) &&
    typeof value.grade_model_score === "number" &&
    value.grade_model_score >= 0 &&
    value.grade_model_score <= 1 &&
    burdens.includes(value.pih_burden as string) &&
    typeof value.pih_burden_index === "number" &&
    value.pih_burden_index === burdens.indexOf(value.pih_burden as string) &&
    morphologies.includes(value.predominant_morphology as string) &&
    Array.isArray(value.uncertainty_reasons) &&
    value.uncertainty_reasons.every((reason) => typeof reason === "string")
  );
}

function parseAnalysisResult(value: unknown): AnalysisResult {
  if (
    !isRecord(value) ||
    value.schema_version !== "dermamap-visible-evidence-response.2" ||
    !(value.severity === null || isSeverityAssessment(value.severity)) ||
    !Array.isArray(value.regions) ||
    !Array.isArray(value.lesion_types) ||
    typeof value.analysis_id !== "string" ||
    typeof value.model_release_id !== "string" ||
    typeof value.ontology_version !== "string" ||
    typeof value.ontology_fingerprint !== "string" ||
    !["complete", "partial", "abstained"].includes(value.status as string) ||
    !isImageMetadata(value.image) ||
    !Array.isArray(value.findings) ||
    !value.findings.every(isFinding) ||
    !isRecord(value.summary) ||
    !summaryIsValid(value.summary, value.findings as EvidenceFinding[]) ||
    typeof value.clinical_accuracy_established !== "boolean" ||
    value.treatment_recommendation_produced !== false ||
    value.physical_depth_mm !== null ||
    !Array.isArray(value.limitations) ||
    !value.limitations.every((item) => typeof item === "string")
  ) {
    throw new Error("The API returned an unsupported analysis response.");
  }
  return value as unknown as AnalysisResult;
}

function isImageMetadata(value: unknown): boolean {
  return (
    isRecord(value) &&
    typeof value.encoded_sha256 === "string" &&
    /^[0-9a-f]{64}$/.test(value.encoded_sha256) &&
    typeof value.encoded_bytes === "number" &&
    value.encoded_bytes > 0 &&
    ["jpeg", "png", "webp"].includes(value.detected_format as string) &&
    ["image/jpeg", "image/png", "image/webp"].includes(value.detected_media_type as string) &&
    ["original_width_px", "original_height_px", "oriented_width_px", "oriented_height_px"].every(
      (key) => typeof value[key] === "number" && (value[key] as number) > 0,
    ) &&
    typeof value.exif_orientation_applied === "boolean" &&
    value.metadata_retained_for_analysis === false
  );
}

function summaryIsValid(
  value: Record<string, unknown>,
  findings: EvidenceFinding[],
): boolean {
  const expected = {
    visible_candidate_count: findings.length,
    active_acne_candidate_count: findings.filter((item) => item.state === "active_acne").length,
    resolving_lesion_candidate_count: findings.filter(
      (item) => item.state === "resolving_lesion",
    ).length,
    post_inflammatory_candidate_count: findings.filter(
      (item) => item.state === "post_inflammatory_change",
    ).length,
    scar_candidate_count: findings.filter((item) => item.state === "scar").length,
    mimic_or_nonacne_candidate_count: findings.filter(
      (item) => item.state === "mimic_or_nonacne",
    ).length,
    uncertain_candidate_count: findings.filter((item) => item.state === "uncertain").length,
  };
  return Object.entries(expected).every(([key, count]) => value[key] === count);
}

function parsePreflightResponse(value: unknown): PreflightResponse {
  if (
    !isRecord(value) ||
    value.schema_version !== "dermamap-image-preflight.1" ||
    value.accepted !== true ||
    !isImageMetadata(value.image) ||
    !["limited", "standard", "high"].includes(value.resolution_band as string) ||
    !Array.isArray(value.warnings) ||
    !value.warnings.every((warning) => typeof warning === "string") ||
    value.diagnostic_result_produced !== false ||
    value.physical_depth_mm !== null
  ) {
    throw new Error("The API returned an unsupported image preflight response.");
  }
  return value as unknown as PreflightResponse;
}

function unavailableFailure(value: unknown): ApiFailure | null {
  const detail = isRecord(value) && isRecord(value.detail) ? value.detail : value;
  if (
    !isRecord(detail) ||
    typeof detail.code !== "string" ||
    typeof detail.message !== "string"
  ) {
    return null;
  }
  return {
    schema_version: "dermamap-api-error.1",
    code: detail.code,
    message: detail.message,
    retryable: typeof detail.retryable === "boolean" ? detail.retryable : false,
    findings: [],
    physical_depth_mm: null,
  };
}

async function responseBody(response: Response): Promise<unknown> {
  try {
    return await response.json();
  } catch {
    return null;
  }
}

export async function getModelStatus(signal?: AbortSignal): Promise<ModelStatus> {
  const response = await fetch(`${API_BASE_URL}/v1/model`, {
    signal,
    headers: { Accept: "application/json" },
  });
  const body: unknown = await responseBody(response);
  if (!response.ok || !isRecord(body)) {
    throw new Error("Model status is currently unavailable.");
  }
  if (
    typeof body.release_loaded !== "boolean" ||
    typeof body.analysis_enabled !== "boolean" ||
    typeof body.clinical_accuracy_established !== "boolean" ||
    body.physical_depth_supported !== false ||
    typeof body.environment !== "string"
  ) {
    throw new Error("Model status response is not supported.");
  }
  return body as unknown as ModelStatus;
}

export async function analyzeImage(
  file: File,
  signal?: AbortSignal,
  sensitivity = 1.0,
): Promise<AnalysisResult> {
  const form = new FormData();
  form.append("image", file);
  form.append("sensitivity", String(sensitivity));

  const response = await fetch(`${API_BASE_URL}/v1/analyze`, {
    method: "POST",
    body: form,
    signal,
    headers: { Accept: "application/json" },
  });
  const body: unknown = await responseBody(response);
  if (!response.ok) {
    const failure = unavailableFailure(body);
    if (failure && (response.status === 409 || response.status === 423 || response.status === 503)) {
      throw new ApiUnavailableError(failure);
    }
    throw new Error(failure?.message ?? "Analysis could not be completed.");
  }
  return parseAnalysisResult(body);
}

export async function preflightImage(
  file: File,
  signal?: AbortSignal,
): Promise<PreflightResponse> {
  const form = new FormData();
  form.append("image", file);
  const response = await fetch(`${API_BASE_URL}/v1/preflight`, {
    method: "POST",
    body: form,
    signal,
    headers: { Accept: "application/json" },
  });
  const body: unknown = await responseBody(response);
  if (!response.ok) {
    const failure = unavailableFailure(body);
    throw new Error(failure?.message ?? "The server could not accept this image.");
  }
  return parsePreflightResponse(body);
}

// ---------------------------------------------------------------- clinic ---

/**
 * Clinic endpoints exist only when the deployment configures a patient store.
 * A 404 therefore means "this deployment is stateless", not "request failed",
 * so callers can degrade to the analysis-only view rather than showing an error.
 */
export class ClinicUnavailableError extends Error {}

async function clinicRequest<T>(
  path: string,
  init?: RequestInit,
): Promise<T> {
  const response = await fetch(`${API_BASE_URL}/v1/clinic${path}`, {
    headers: init?.body ? { "Content-Type": "application/json" } : undefined,
    ...init,
  });
  if (response.status === 404 && !init?.method) {
    throw new ClinicUnavailableError("clinic store is not configured");
  }
  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    try {
      const body = await response.json();
      const detail = body?.detail;
      if (typeof detail?.message === "string") message = detail.message;
      else if (typeof detail === "string") message = detail;
    } catch {
      // Keep the status-based message.
    }
    throw new Error(message);
  }
  return (await response.json()) as T;
}

export async function createPatient(
  intake: Partial<PatientIntake>,
): Promise<PatientCreated> {
  return clinicRequest<PatientCreated>("/patients", {
    method: "POST",
    body: JSON.stringify(intake),
  });
}

export async function listPatients(): Promise<{ patients: PatientRecord[] }> {
  return clinicRequest<{ patients: PatientRecord[] }>("/patients");
}

export async function createVisit(payload: {
  patient_id: string;
  analysis_id?: string | null;
  lesion_counts?: Record<string, number>;
  iga_grade?: number | null;
  gags_score?: number | null;
  cadi?: CadiAnswers | null;
  capture?: Record<string, number> | null;
  clinician_notes?: string | null;
}): Promise<unknown> {
  return clinicRequest("/visits", { method: "POST", body: JSON.stringify(payload) });
}

export async function getProgress(patientId: string): Promise<ProgressReport> {
  return clinicRequest<ProgressReport>(`/patients/${patientId}/progress`);
}

export async function submitReview(payload: {
  review_id: string;
  analysis_id: string;
  reviewer_id: string;
  image_sha256: string;
  model_release_id: string;
  finding_reviews: { finding_id: string; verdict: FindingVerdict; corrected_class?: string }[];
  missed_lesions: { x_normalised: number; y_normalised: number; lesion_class: string }[];
  review_complete: boolean;
}): Promise<{ pool: { review_count: number; ready_for_training: boolean; blockers: string[] } }> {
  return clinicRequest("/reviews", { method: "POST", body: JSON.stringify(payload) });
}

export async function getLearningStatus(): Promise<LearningStatus> {
  return clinicRequest<LearningStatus>("/learning");
}
