import { useMemo, useState } from "react";

import type { AnalysisResult, FindingVerdict } from "@/types/api";
import { Icon } from "./Icons";

const VERDICTS: { value: FindingVerdict; label: string; hint: string }[] = [
  { value: "confirmed", label: "Correct", hint: "Right lesion, right type" },
  { value: "wrong_class", label: "Wrong type", hint: "Real lesion, wrong class" },
  { value: "not_a_lesion", label: "Not a lesion", hint: "False detection" },
  { value: "uncertain", label: "Unsure", hint: "Cannot tell from this photo" },
];

const CLASS_OPTIONS = [
  "open_comedone",
  "closed_comedone",
  "papule",
  "pustule",
  "nodule",
  "post_inflammatory_hyperpigmentation",
  "post_inflammatory_erythema",
];

const CLASS_LABELS: Record<string, string> = {
  open_comedone: "Open comedone",
  closed_comedone: "Closed comedone",
  papule: "Papule",
  pustule: "Pustule",
  nodule: "Nodule",
  post_inflammatory_hyperpigmentation: "PIH",
  post_inflammatory_erythema: "PIE",
};

export interface ReviewState {
  verdicts: Record<string, { verdict: FindingVerdict; corrected_class?: string }>;
  missed: { x_normalised: number; y_normalised: number; lesion_class: string }[];
  complete: boolean;
}

export const EMPTY_REVIEW: ReviewState = { verdicts: {}, missed: [], complete: false };

/**
 * Clinician correction of machine detections.
 *
 * The missed-lesion control is the important half of this panel and the easy
 * half to skip. Correcting only what the detector proposed teaches it to refine
 * what it already finds and never to find what it misses, so recall can only
 * fall. The panel therefore refuses to mark a review "complete" until the
 * clinician has explicitly confirmed nothing was missed.
 */
export function ClinicianReviewPanel({
  result,
  imageUrl,
  state,
  onChange,
  onSubmit,
  submitting,
  submitted,
}: {
  result: AnalysisResult;
  imageUrl: string;
  state: ReviewState;
  onChange: (next: ReviewState) => void;
  onSubmit: () => void;
  submitting: boolean;
  submitted: { review_count: number; ready_for_training: boolean; blockers: string[] } | null;
}) {
  const [markingMissed, setMarkingMissed] = useState(false);
  const [missedClass, setMissedClass] = useState("papule");

  const reviewedCount = Object.keys(state.verdicts).length;
  const progress = result.findings.length
    ? Math.round((reviewedCount / result.findings.length) * 100)
    : 100;

  const tally = useMemo(() => {
    const values = Object.values(state.verdicts);
    return {
      confirmed: values.filter((item) => item.verdict === "confirmed").length,
      wrong: values.filter((item) => item.verdict === "wrong_class").length,
      rejected: values.filter((item) => item.verdict === "not_a_lesion").length,
    };
  }, [state.verdicts]);

  const setVerdict = (findingId: string, verdict: FindingVerdict) => {
    const next = { ...state.verdicts };
    if (verdict === "wrong_class") {
      next[findingId] = { verdict, corrected_class: next[findingId]?.corrected_class ?? "papule" };
    } else {
      next[findingId] = { verdict };
    }
    onChange({ ...state, verdicts: next });
  };

  const setCorrectedClass = (findingId: string, corrected: string) => {
    onChange({
      ...state,
      verdicts: { ...state.verdicts, [findingId]: { verdict: "wrong_class", corrected_class: corrected } },
    });
  };

  const addMissed = (event: React.MouseEvent<HTMLDivElement>) => {
    if (!markingMissed) return;
    const rect = event.currentTarget.getBoundingClientRect();
    const x = (event.clientX - rect.left) / rect.width;
    const y = (event.clientY - rect.top) / rect.height;
    onChange({
      ...state,
      missed: [...state.missed, { x_normalised: x, y_normalised: y, lesion_class: missedClass }],
    });
  };

  return (
    <section className="review-card" aria-label="Clinician review">
      <header className="review-head">
        <div>
          <p className="eyebrow">Teaching the model</p>
          <h3>Review these findings</h3>
        </div>
        <span className="review-progress">
          {reviewedCount}/{result.findings.length} reviewed
        </span>
      </header>

      <div className="review-bar" role="presentation">
        <div className="review-bar-fill" style={{ width: `${progress}%` }} />
      </div>

      <div className="review-canvas-wrap">
        <div
          className={`review-canvas${markingMissed ? " is-marking" : ""}`}
          onClick={addMissed}
          role="presentation"
        >
          <img src={imageUrl} alt="Capture under review" />
          {result.findings.map((finding, index) => {
            const verdict = state.verdicts[finding.finding_id]?.verdict;
            const left = finding.box.x_min * 100;
            const top = finding.box.y_min * 100;
            const width = (finding.box.x_max - finding.box.x_min) * 100;
            const height = (finding.box.y_max - finding.box.y_min) * 100;
            return (
              <span
                key={finding.finding_id}
                className={`review-marker${verdict ? ` is-${verdict}` : ""}`}
                style={{ left: `${left}%`, top: `${top}%`, width: `${width}%`, height: `${height}%` }}
                title={`${index + 1}`}
              />
            );
          })}
          {state.missed.map((missed, index) => (
            <span
              key={`missed-${index}`}
              className="review-missed"
              style={{ left: `${missed.x_normalised * 100}%`, top: `${missed.y_normalised * 100}%` }}
            />
          ))}
        </div>

        <div className="missed-controls">
          <button
            type="button"
            className={`missed-toggle${markingMissed ? " is-active" : ""}`}
            onClick={() => setMarkingMissed((on) => !on)}
          >
            <Icon name="layers" />
            {markingMissed ? "Click the photo to mark" : "Mark a missed lesion"}
          </button>
          <select value={missedClass} onChange={(event) => setMissedClass(event.target.value)}>
            {CLASS_OPTIONS.map((option) => (
              <option key={option} value={option}>
                {CLASS_LABELS[option]}
              </option>
            ))}
          </select>
          {state.missed.length > 0 && (
            <button
              type="button"
              className="missed-undo"
              onClick={() => onChange({ ...state, missed: state.missed.slice(0, -1) })}
            >
              Undo ({state.missed.length})
            </button>
          )}
        </div>
        <p className="missed-note">
          Lesions the detector missed matter more than the ones it found. Without them, recall
          cannot improve — the model only ever learns to refine what it already sees.
        </p>
      </div>

      <ol className="review-list">
        {result.findings.map((finding, index) => {
          const current = state.verdicts[finding.finding_id];
          const subtype =
            finding.active_type ?? finding.post_inflammatory_type ?? finding.scar_type ?? "finding";
          return (
            <li key={finding.finding_id} className={current ? "is-reviewed" : ""}>
              <div className="review-item-head">
                <span className="review-index">{index + 1}</span>
                <span className="review-item-label">
                  {CLASS_LABELS[subtype] ?? subtype.replaceAll("_", " ")}
                </span>
              </div>
              <div className="verdict-row">
                {VERDICTS.map((option) => (
                  <button
                    key={option.value}
                    type="button"
                    className={`verdict${current?.verdict === option.value ? ` is-${option.value}` : ""}`}
                    aria-pressed={current?.verdict === option.value}
                    title={option.hint}
                    onClick={() => setVerdict(finding.finding_id, option.value)}
                  >
                    {option.label}
                  </button>
                ))}
              </div>
              {current?.verdict === "wrong_class" && (
                <select
                  className="corrected-class"
                  value={current.corrected_class ?? "papule"}
                  onChange={(event) => setCorrectedClass(finding.finding_id, event.target.value)}
                >
                  {CLASS_OPTIONS.map((option) => (
                    <option key={option} value={option}>
                      {CLASS_LABELS[option]}
                    </option>
                  ))}
                </select>
              )}
            </li>
          );
        })}
      </ol>

      <div className="review-footer">
        <div className="review-tally">
          <span>{tally.confirmed} correct</span>
          <span>{tally.wrong} reclassified</span>
          <span>{tally.rejected} rejected</span>
          <span>{state.missed.length} missed</span>
        </div>
        <label className="checkbox">
          <input
            type="checkbox"
            checked={state.complete}
            onChange={(event) => onChange({ ...state, complete: event.target.checked })}
          />
          <span>
            <strong>I reviewed every finding and marked anything missed</strong>
            <small>
              Only a complete review can measure precision and recall. A partial review still
              teaches the model, but cannot score it.
            </small>
          </span>
        </label>
        <button
          type="button"
          className="primary-action"
          disabled={submitting || reviewedCount === 0}
          onClick={onSubmit}
        >
          {submitting ? "Submitting…" : "Submit review"}
        </button>
      </div>

      {submitted && (
        <div className="review-receipt">
          <strong>{submitted.review_count} reviews collected</strong>
          {submitted.ready_for_training ? (
            <p>Enough evidence has accumulated to justify a training run.</p>
          ) : (
            <ul>
              {submitted.blockers.map((blocker) => (
                <li key={blocker}>{blocker}</li>
              ))}
            </ul>
          )}
        </div>
      )}
    </section>
  );
}
