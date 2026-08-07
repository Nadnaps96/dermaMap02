import { useEffect, useRef, useState } from "react";

import {
  analyzeImage,
  ApiUnavailableError,
  ClinicUnavailableError,
  createPatient,
  createVisit,
  getModelStatus,
  getProgress,
  listPatients,
  preflightImage,
  submitReview,
} from "./api/client";
import { AnalysisPanel } from "./components/AnalysisPanel";
import { CaptureDetails } from "./components/CaptureDetails";
import { Header } from "./components/Header";
import { Icon } from "./components/Icons";
import { ClinicalIntake, EMPTY_INTAKE, type IntakeValue } from "./components/ClinicalIntake";
import { ClinicianReviewPanel, EMPTY_REVIEW, type ReviewState } from "./components/ClinicianReview";
import { ImageWorkspace } from "./components/ImageWorkspace";
import { ProgressPanel } from "./components/ProgressPanel";
import { ImageInputError, readUpload } from "./lib/image";
import type {
  AnalysisResult,
  AnalysisState,
  CadiAnswers,
  ProgressReport,
  CaptureView,
  ModelStatus,
  PreflightState,
  UploadMetadata,
} from "./types/api";

export function App() {
  const [upload, setUpload] = useState<UploadMetadata | null>(null);
  const [analysis, setAnalysis] = useState<AnalysisState>({ phase: "idle" });
  const [inputError, setInputError] = useState<string | null>(null);
  const [modelStatus, setModelStatus] = useState<ModelStatus | null>(null);
  const [preflight, setPreflight] = useState<PreflightState>({ phase: "idle" });
  const [statusFailed, setStatusFailed] = useState(false);
  const [sensitivity, setSensitivity] = useState(1.0);
  const [clinicEnabled, setClinicEnabled] = useState(false);
  const [intake, setIntake] = useState<IntakeValue>(EMPTY_INTAKE);
  const [cadi, setCadi] = useState<CadiAnswers | null>(null);
  const [patientId, setPatientId] = useState<string | null>(null);
  const [intakeError, setIntakeError] = useState<string | null>(null);
  const [savingPatient, setSavingPatient] = useState(false);
  const [review, setReview] = useState<ReviewState>(EMPTY_REVIEW);
  const [reviewReceipt, setReviewReceipt] = useState<
    { review_count: number; ready_for_training: boolean; blockers: string[] } | null
  >(null);
  const [submittingReview, setSubmittingReview] = useState(false);
  const [progress, setProgress] = useState<ProgressReport | null>(null);
  const requestController = useRef<AbortController | null>(null);
  const uploadRef = useRef<UploadMetadata | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    getModelStatus(controller.signal)
      .then((status) => {
        setModelStatus(status);
        setStatusFailed(false);
      })
      .catch(() => {
        if (!controller.signal.aborted) setStatusFailed(true);
      });
    return () => controller.abort();
  }, []);

  useEffect(() => {
    // A stateless deployment simply has no clinic routes; that is a
    // configuration, not an error, so the panels are hidden rather than broken.
    listPatients()
      .then(() => setClinicEnabled(true))
      .catch((error) => {
        if (!(error instanceof ClinicUnavailableError)) setClinicEnabled(true);
      });
  }, []);

  useEffect(() => {
    uploadRef.current = upload;
  }, [upload]);

  useEffect(
    () => () => {
      if (uploadRef.current) URL.revokeObjectURL(uploadRef.current.objectUrl);
      requestController.current?.abort();
    },
    [],
  );

  const chooseFile = async (file: File) => {
    setInputError(null);
    requestController.current?.abort();
    try {
      const next = await readUpload(file);
      if (upload) URL.revokeObjectURL(upload.objectUrl);
      setUpload(next);
      setAnalysis({ phase: "ready" });
      setPreflight({ phase: "checking" });
      const controller = new AbortController();
      requestController.current = controller;
      try {
        const response = await preflightImage(file, controller.signal);
        setPreflight({ phase: "accepted", response });
      } catch (error) {
        if (!controller.signal.aborted) {
          setPreflight({
            phase: "error",
            message:
              error instanceof Error
                ? error.message
                : "The server could not validate this image.",
          });
        }
      }
    } catch (error) {
      setInputError(
        error instanceof ImageInputError
          ? error.message
          : "The selected image could not be opened.",
      );
    }
  };

  const clear = () => {
    requestController.current?.abort();
    if (upload) URL.revokeObjectURL(upload.objectUrl);
    setUpload(null);
    setAnalysis({ phase: "idle" });
    setPreflight({ phase: "idle" });
    setInputError(null);
  };

  const setCaptureView = (captureView: CaptureView) => {
    setUpload((current) => (current ? { ...current, captureView } : null));
    setAnalysis({ phase: "ready" });
  };

  const analyze = async () => {
    if (!upload || analysis.phase === "submitting") return;
    requestController.current?.abort();
    const controller = new AbortController();
    requestController.current = controller;
    setAnalysis({ phase: "submitting" });
    try {
      const result = await analyzeImage(upload.file, controller.signal, sensitivity);
      setAnalysis({ phase: "complete", result });
    } catch (error) {
      if (controller.signal.aborted) return;
      if (error instanceof ApiUnavailableError) {
        setAnalysis({ phase: "unavailable", failure: error.failure });
        return;
      }
      setAnalysis({
        phase: "error",
        message: error instanceof Error ? error.message : "Analysis could not be completed.",
      });
    }
  };

  const savePatient = async () => {
    setSavingPatient(true);
    setIntakeError(null);
    try {
      const created = await createPatient({
        display_name: intake.display_name || null,
        age_years: intake.age_years ? Number.parseInt(intake.age_years, 10) : null,
        sex: intake.sex,
        fitzpatrick_type: intake.fitzpatrick_type,
        childbearing_potential:
          intake.childbearing_potential === "" ? null : intake.childbearing_potential === "yes",
        contraception_in_use:
          intake.contraception_in_use === "" ? null : intake.contraception_in_use === "yes",
        marital_status: intake.marital_status || null,
        acne_onset: intake.acne_onset,
        duration_months: intake.duration_months
          ? Number.parseInt(intake.duration_months, 10)
          : null,
        current_treatment: intake.current_treatment || null,
        relevant_history: intake.relevant_history || null,
        consent_given: intake.consent_given,
        consent_for_research: intake.consent_for_research,
      });
      setPatientId(created.patient.patient_id);
      setProgress(await getProgress(created.patient.patient_id).catch(() => null));
    } catch (error) {
      setIntakeError(error instanceof Error ? error.message : "Could not save the patient.");
    } finally {
      setSavingPatient(false);
    }
  };

  const recordVisit = async (analysisResult: AnalysisResult) => {
    if (!patientId) return;
    const counts: Record<string, number> = {};
    for (const type of analysisResult.lesion_types) counts[type.lesion_class] = type.count;
    try {
      await createVisit({
        patient_id: patientId,
        analysis_id: analysisResult.analysis_id,
        lesion_counts: counts,
        iga_grade: analysisResult.grading?.iga_grade ?? null,
        gags_score: analysisResult.grading?.gags_score ?? null,
        cadi,
      });
      setProgress(await getProgress(patientId));
    } catch {
      // A failed visit write must not discard the analysis on screen.
    }
  };

  const sendReview = async () => {
    if (!result) return;
    setSubmittingReview(true);
    try {
      const response = await submitReview({
        review_id: `rev-${result.analysis_id}`,
        analysis_id: result.analysis_id,
        reviewer_id: "clinician",
        image_sha256: result.image.encoded_sha256,
        model_release_id: result.model_release_id,
        finding_reviews: Object.entries(review.verdicts).map(([finding_id, entry]) => ({
          finding_id,
          verdict: entry.verdict,
          ...(entry.corrected_class ? { corrected_class: entry.corrected_class } : {}),
        })),
        missed_lesions: review.missed,
        review_complete: review.complete,
      });
      setReviewReceipt(response.pool);
    } catch {
      setReviewReceipt(null);
    } finally {
      setSubmittingReview(false);
    }
  };

  const result = analysis.phase === "complete" ? analysis.result : null;
  const submitting = analysis.phase === "submitting";

  return (
    <div className="app-shell">
      <Header status={modelStatus} statusFailed={statusFailed} />
      <main>
        <section className="hero-copy">
          <div>
            <span className="hero-kicker">
              <Icon name="spark" /> CLEAN-ROOM ANALYSIS
            </span>
            <h1>Map visible acne evidence.</h1>
          </div>
          <p>
            Upload a face image to localize supported visible findings. Every output is tied to
            a released model and may abstain when evidence is insufficient.
          </p>
        </section>

        {inputError ? (
          <div className="input-error" role="alert">
            <Icon name="warning" />
            <span>{inputError}</span>
            <button type="button" onClick={() => setInputError(null)} aria-label="Dismiss error">
              <Icon name="close" />
            </button>
          </div>
        ) : null}

        {clinicEnabled && !patientId && (
          <ClinicalIntake
            value={intake}
            onChange={setIntake}
            cadi={cadi}
            onCadiChange={setCadi}
            onSubmit={savePatient}
            submitting={savingPatient}
            error={intakeError}
          />
        )}

        <div className="work-grid">
          <div className="input-column">
            <ImageWorkspace
              upload={upload}
              result={result}
              onChoose={chooseFile}
              onClear={clear}
              disabled={submitting}
            />
            {upload ? (
              <CaptureDetails
                upload={upload}
                preflight={preflight}
                onViewChange={setCaptureView}
              />
            ) : null}
            <div className="sensitivity-control">
              <label htmlFor="sensitivity">
                <span>Detection sensitivity</span>
                <strong>{sensitivity.toFixed(1)}×</strong>
              </label>
              <input
                id="sensitivity"
                type="range"
                min={0.7}
                max={2.0}
                step={0.1}
                value={sensitivity}
                onChange={(event) => setSensitivity(Number(event.target.value))}
              />
              <p>
                Higher finds fainter lesions and more false positives on hair and clothing.
                Adjust it, then correct the findings below — your corrections are what
                establish the right setting.
              </p>
            </div>
            <button
              className="analyze-button"
              type="button"
              onClick={analyze}
              disabled={!upload || submitting || preflight.phase !== "accepted"}
            >
              <span>
                <Icon name={submitting ? "spark" : "layers"} />
                {submitting ? "Checking analysis release…" : "Run visible-evidence analysis"}
              </span>
              <Icon name="arrow" />
            </button>
            <div className="privacy-note">
              <Icon name="shield" />
              <span>
                <strong>Session privacy</strong>
                This preview is held in browser memory. Deployment storage policy is controlled
                by the clinic environment.
              </span>
            </div>
          </div>

          <div className="output-column">
            <AnalysisPanel state={analysis} modelStatus={modelStatus} />
            {clinicEnabled && result && progress && <ProgressPanel progress={progress} />}
            {clinicEnabled && result && result.findings.length > 0 && upload && (
              <ClinicianReviewPanel
                result={result}
                imageUrl={upload.objectUrl}
                state={review}
                onChange={setReview}
                onSubmit={sendReview}
                submitting={submittingReview}
                submitted={reviewReceipt}
              />
            )}
            <details className="safety-card">
              <summary>
                <span>
                  <Icon name="info" />
                  Safety and limitations
                </span>
                <Icon name="chevron" />
              </summary>
              <div>
                <p>
                  Outputs describe visible image evidence and do not establish a diagnosis,
                  cause, treatment, or physical lesion depth.
                </p>
                <ul>
                  <li>No cream, medicine, procedure, or treatment recommendation is generated.</li>
                  <li>Marks, scars, possible mimics, and active lesions remain separate states.</li>
                  <li>An unavailable or abstained result must not be interpreted as clear skin.</li>
                  <li>Clinical decisions require evaluation by a qualified dermatologist.</li>
                </ul>
              </div>
            </details>
          </div>
        </div>
      </main>
      <footer>
        <span>DermaMap · Indian acne evidence research platform</span>
        <span>Not a medical diagnosis</span>
      </footer>
    </div>
  );
}
