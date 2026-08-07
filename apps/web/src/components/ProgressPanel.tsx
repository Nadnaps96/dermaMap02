import type { ProgressReport } from "@/types/api";
import { Icon } from "./Icons";

function Delta({ value }: { value: number }) {
  if (value === 0) return <span className="delta-flat">no change</span>;
  const improving = value < 0;
  return (
    <span className={improving ? "delta-down" : "delta-up"}>
      {improving ? "−" : "+"}
      {Math.abs(value)}
    </span>
  );
}

/**
 * Follow-up comparison between the two most recent visits.
 *
 * When the captures are not photometrically comparable, both counts are still
 * shown but no change figure is: a "40% reduction" that is really a brighter
 * room is worse than no number, because a clinician will act on it.
 */
export function ProgressPanel({ progress }: { progress: ProgressReport }) {
  if (progress.visit_count !== undefined && progress.visit_count < 2) {
    return (
      <section className="progress-card" aria-label="Treatment progress">
        <header className="review-head">
          <div>
            <p className="eyebrow">Follow-up</p>
            <h3>Progress</h3>
          </div>
        </header>
        <p className="progress-summary">
          This is the baseline visit. Progress appears once a second visit is recorded.
        </p>
      </section>
    );
  }

  const changes = progress.class_changes ?? [];

  return (
    <section className="progress-card" aria-label="Treatment progress">
      <header className="review-head">
        <div>
          <p className="eyebrow">Follow-up</p>
          <h3>
            Progress over {progress.days_between ?? 0} day
            {progress.days_between === 1 ? "" : "s"}
          </h3>
        </div>
        {progress.iga_change !== null && progress.iga_change !== undefined && progress.comparable && (
          <span className={progress.iga_change < 0 ? "delta-down" : "delta-up"}>
            IGA {progress.iga_change < 0 ? "improved" : "worsened"} by{" "}
            {Math.abs(progress.iga_change)}
          </span>
        )}
      </header>

      {progress.comparable ? (
        <p className="progress-summary">{progress.summary}</p>
      ) : (
        <div className="progress-blocked">
          <strong>Change cannot be quantified between these two photographs.</strong>
          <ul>
            {(progress.reasons ?? []).map((reason) => (
              <li key={reason}>{reason}</li>
            ))}
          </ul>
          <p style={{ margin: ".5rem 0 0" }}>
            Counts from both visits are shown below. Re-photograph at a matched distance and
            lighting to compare them numerically.
          </p>
        </div>
      )}

      {changes.length > 0 && (
        <div style={{ overflowX: "auto" }}>
          <table className="report-table">
            <thead>
              <tr>
                <th>Type</th>
                <th>Baseline</th>
                <th>Current</th>
                <th>Change</th>
              </tr>
            </thead>
            <tbody>
              {changes.map((change) => (
                <tr key={change.lesion_class}>
                  <td>{change.display_name}</td>
                  <td>{change.baseline_count}</td>
                  <td>{change.current_count}</td>
                  <td>
                    {progress.comparable ? (
                      <Delta value={change.absolute_change} />
                    ) : (
                      <span className="delta-flat">—</span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {progress.cadi_change !== null && progress.cadi_change !== undefined && (
        <p className="report-note">
          <Icon name="info" /> Quality of life (CADI){" "}
          {progress.cadi_change === 0
            ? "unchanged"
            : progress.cadi_change < 0
              ? `improved by ${Math.abs(progress.cadi_change)} points`
              : `worsened by ${progress.cadi_change} points`}
          . Distress does not always track lesion count.
        </p>
      )}
    </section>
  );
}
