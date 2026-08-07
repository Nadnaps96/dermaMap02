import { useEffect, useMemo, useState } from "react";

import type { AnalysisState, EvidenceFinding, ModelStatus } from "@/types/api";
import { DoctorReport } from "./DoctorReport";
import { Icon } from "./Icons";

type ReviewVote = "agree" | "disagree" | "unsure";

const STATE_LABELS: Record<string, string> = {
  active_acne: "Active acne",
  resolving_lesion: "Resolving lesion",
  post_inflammatory_change: "Post-inflammatory change",
  scar: "Scar appearance",
  mimic_or_nonacne: "Mimic / non-acne",
  uncertain: "Uncertain",
};

function EmptyState() {
  return (
    <div className="result-placeholder">
      <span className="placeholder-icon">
        <Icon name="layers" />
      </span>
      <h3>No analysis yet</h3>
      <p>Add an image and request analysis. Results appear only when a released model responds.</p>
    </div>
  );
}

function UnavailableState({ message }: { message: string }) {
  return (
    <div className="notice-block unavailable-notice" role="status">
      <span className="notice-icon">
        <Icon name="lock" />
      </span>
      <div>
        <span className="notice-kicker">No model result</span>
        <h3>Analysis is not available</h3>
        <p>{message}</p>
        <p className="notice-guardrail">
          The image was not classified as clear skin. No lesion, type, or count was produced.
        </p>
      </div>
    </div>
  );
}

function ErrorState({ message }: { message: string }) {
  return (
    <div className="notice-block error-notice" role="alert">
      <span className="notice-icon">
        <Icon name="warning" />
      </span>
      <div>
        <span className="notice-kicker">Request could not complete</span>
        <h3>Nothing was inferred</h3>
        <p>{message}</p>
      </div>
    </div>
  );
}

function FindingRow({
  finding,
  index,
  vote,
  onVote,
}: {
  finding: EvidenceFinding;
  index: number;
  vote?: ReviewVote;
  onVote: (vote: ReviewVote) => void;
}) {
  const subtype =
    finding.active_type ??
    finding.post_inflammatory_type ??
    finding.scar_type ??
    finding.hard_negative_type;
  return (
    <details className="finding-row" open>
      <summary>
        <span className={`finding-index state-${finding.state}`}>{index + 1}</span>
        <span>
          <strong>{STATE_LABELS[finding.state]}</strong>
          <small>
            {subtype?.replaceAll("_", " ") ?? "Subtype not supported"}
          </small>
        </span>
        <span className="finding-confidence">
          Score {finding.model_score.toFixed(2)}
        </span>
        <Icon name="chevron" />
      </summary>
      <div className="finding-detail">
        <div>
          <span>Finding state</span>
          <strong>{STATE_LABELS[finding.state]}</strong>
        </div>
        <div>
          <span>Model score</span>
          <strong>{finding.model_score.toFixed(3)} · not a probability</strong>
        </div>
        <div>
          <span>Deep-lesion suspicion</span>
          <strong>{finding.deep_lesion_suspicion}</strong>
        </div>
        <div>
          <span>Physical depth</span>
          <strong>Not measurable from this image</strong>
        </div>
      </div>
      <div className="clinic-vote-row" role="group" aria-label={`Clinic review for finding ${index + 1}`}>
        {(
          [
            ["agree", "Agree"],
            ["disagree", "Disagree"],
            ["unsure", "Unsure"],
          ] as const
        ).map(([value, label]) => (
          <button
            key={value}
            type="button"
            className={`clinic-vote-button${vote === value ? ` is-${value}` : ""}`}
            aria-pressed={vote === value}
            onClick={() => onVote(value)}
          >
            {label}
          </button>
        ))}
      </div>
    </details>
  );
}

function CompleteState({ state }: { state: Extract<AnalysisState, { phase: "complete" }> }) {
  const { result } = state;
  const [votes, setVotes] = useState<Record<string, ReviewVote>>({});
  const [notes, setNotes] = useState("");

  useEffect(() => {
    setVotes({});
    setNotes("");
  }, [result.analysis_id, result.findings]);

  const summary = useMemo(() => {
    const values = Object.values(votes);
    return {
      agree: values.filter((value) => value === "agree").length,
      disagree: values.filter((value) => value === "disagree").length,
      unsure: values.filter((value) => value === "unsure").length,
      rated: values.length,
      total: result.findings.length,
    };
  }, [votes, result.findings.length]);

  if (result.status === "abstained") {
    return (
      <div className="notice-block limited-notice">
        <span className="notice-icon">
          <Icon name="info" />
        </span>
        <div>
          <span className="notice-kicker">Result withheld</span>
          <h3>Evidence was not assessable</h3>
          <p>{result.limitations.join(" · ") || "The model abstained on this capture."}</p>
        </div>
      </div>
    );
  }

  const exportFeedback = () => {
    const payload = {
      schema_version: "dermamap.clinic-review-feedback.v1",
      exported_at: new Date().toISOString(),
      analysis_id: result.analysis_id,
      model_release_id: result.model_release_id,
      research_pilot: true,
      clinical_accuracy_claim: false,
      notes,
      summary,
      findings: result.findings.map((finding) => ({
        finding_id: finding.finding_id,
        state: finding.state,
        model_score: finding.model_score,
        box: finding.box,
        vote: votes[finding.finding_id] ?? null,
      })),
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = `dermamap-clinic-review-${result.analysis_id}.json`;
    anchor.click();
    URL.revokeObjectURL(url);
  };

  return (
    <>
      <div className="notice-block success-notice">
        <span className="notice-icon">
          <Icon name="check" />
        </span>
        <div>
          <span className="notice-kicker">Visible evidence mapped</span>
          <h3>{result.findings.length} evidence locations returned</h3>
          <p>
            Release {result.model_release_id} · status {result.status} · research
            pilot only, not a clinical diagnosis
          </p>
        </div>
      </div>
      <DoctorReport result={result} />

      <div className="summary-grid">
        {Object.entries({
          active_acne: result.summary.active_acne_candidate_count,
          resolving_lesion: result.summary.resolving_lesion_candidate_count,
          post_inflammatory_change: result.summary.post_inflammatory_candidate_count,
          scar: result.summary.scar_candidate_count,
          mimic_or_nonacne: result.summary.mimic_or_nonacne_candidate_count,
          uncertain: result.summary.uncertain_candidate_count,
        }).map(([key, value]) => (
          <div key={key}>
            <span>{STATE_LABELS[key] ?? key.replaceAll("_", " ")}</span>
            <strong>{value}</strong>
          </div>
        ))}
      </div>

      <div className="clinic-review-card">
        <div className="clinic-review-head">
          <div>
            <p className="eyebrow">Clinic review</p>
            <h3>Rate each finding</h3>
          </div>
          <span className="panel-badge">
            {summary.rated}/{summary.total} rated · A{summary.agree} D
            {summary.disagree} U{summary.unsure}
          </span>
        </div>
        <p className="clinic-review-help">
          Qualitative clinician check for the research pilot only. Export JSON
          after review so agreement can be measured later.
        </p>
        <label className="clinic-notes-label" htmlFor="clinic-review-notes">
          Session notes
        </label>
        <textarea
          id="clinic-review-notes"
          className="clinic-notes"
          rows={2}
          value={notes}
          onChange={(event) => setNotes(event.target.value)}
          placeholder="Optional: lighting, makeup, disagreement themes…"
        />
        <button className="export-review-button" type="button" onClick={exportFeedback}>
          <Icon name="layers" />
          Export review JSON
        </button>
      </div>

      <div className="finding-list">
        <h3>Location evidence</h3>
        {result.findings.map((finding, index) => (
          <FindingRow
            key={finding.finding_id}
            finding={finding}
            index={index}
            vote={votes[finding.finding_id]}
            onVote={(vote) =>
              setVotes((current) => ({ ...current, [finding.finding_id]: vote }))
            }
          />
        ))}
      </div>
    </>
  );
}

export function AnalysisPanel({
  state,
  modelStatus,
}: {
  state: AnalysisState;
  modelStatus: ModelStatus | null;
}) {
  return (
    <section className="analysis-card" aria-live="polite">
      <div className="section-heading">
        <span className="section-number">02</span>
        <div>
          <span className="eyebrow">Evidence review</span>
          <h2>Analysis output</h2>
        </div>
        <span className="research-label">VISIBLE EVIDENCE ONLY</span>
      </div>

      {state.phase === "idle" || state.phase === "ready" ? <EmptyState /> : null}
      {state.phase === "submitting" ? (
        <div className="result-placeholder loading-result" role="status">
          <span className="loading-ring" />
          <h3>Checking the release and capture</h3>
          <p>No result is shown until the response passes its schema and safety checks.</p>
        </div>
      ) : null}
      {state.phase === "unavailable" ? (
        <UnavailableState message={state.failure.message} />
      ) : null}
      {state.phase === "error" ? <ErrorState message={state.message} /> : null}
      {state.phase === "complete" ? <CompleteState state={state} /> : null}

      <div className="readiness-strip">
        <div>
          <Icon name="shield" />
          <span>
            <small>Release gate</small>
            <strong>
              {modelStatus?.release_loaded && modelStatus.analysis_enabled
                ? "Approved model loaded"
                : "No approved release"}
            </strong>
          </span>
        </div>
        <div>
          <Icon name="eye" />
          <span>
            <small>Output scope</small>
            <strong>Visible attributes</strong>
          </span>
        </div>
        <div>
          <Icon name="layers" />
          <span>
            <small>Metric depth</small>
            <strong>Not supported</strong>
          </span>
        </div>
      </div>
    </section>
  );
}
