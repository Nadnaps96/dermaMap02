import type { AnalysisResult, EvidenceFinding, SeverityAssessment } from "@/types/api";
import { Icon } from "./Icons";

const IGA_LABELS: Record<SeverityAssessment["iga_grade"], string> = {
  iga_0_clear: "Clear",
  iga_1_almost_clear: "Almost clear",
  iga_2_mild: "Mild",
  iga_3_moderate: "Moderate",
  iga_4_severe: "Severe",
};

const PIH_LABELS: Record<SeverityAssessment["pih_burden"], string> = {
  none: "None",
  mild: "Mild",
  moderate: "Moderate",
  severe: "Severe",
};

const REGION_LABELS: Record<string, string> = {
  forehead: "Forehead",
  left_cheek: "Left cheek",
  right_cheek: "Right cheek",
  nose_perioral: "Nose / perioral",
  chin: "Chin",
};

const ACTIVE_TYPE_LABELS: Record<string, string> = {
  open_comedone: "Open comedones",
  closed_comedone: "Closed comedones",
  comedone_unspecified: "Comedones",
  papule: "Papules",
  pustule: "Pustules",
  deep_inflammatory_suspect: "Suspected nodules",
  confluent_deep_suspect: "Confluent deep lesions",
};

/**
 * A field the model cannot currently answer.
 *
 * Rendering the row and saying why is deliberate: a doctor who sees no
 * severity section cannot tell whether the model looked and found nothing, or
 * never looked at all. Those mean very different things clinically.
 */
function NotEstablished({ label, reason }: { label: string; reason: string }) {
  return (
    <div className="report-row report-row-absent">
      <span className="report-label">{label}</span>
      <span className="report-value report-value-absent">
        Not established
        <small>{reason}</small>
      </span>
    </div>
  );
}

function SeverityHeadline({ severity }: { severity: SeverityAssessment | null }) {
  if (!severity) {
    return (
      <div className="report-headline report-headline-absent">
        <span className="report-headline-kicker">Severity</span>
        <strong>Not established</strong>
        <p>
          This release has no clinician-graded severity model bound to it. No IGA
          grade, PIH burden, or predominant morphology is produced, and none is
          inferred from the lesion map.
        </p>
      </div>
    );
  }
  return (
    <div className="report-headline">
      <span className="report-headline-kicker">Severity</span>
      <strong>
        IGA {severity.iga_grade_index} · {IGA_LABELS[severity.iga_grade]}
      </strong>
      <p>
        Predominant morphology: {severity.predominant_morphology.replaceAll("_", " ")} ·
        PIH burden: {PIH_LABELS[severity.pih_burden]}
      </p>
    </div>
  );
}

function GradingHeadline({ result }: { result: AnalysisResult }) {
  const grading = result.grading;
  if (!grading) {
    return (
      <div className="report-headline report-headline-absent">
        <span className="report-headline-kicker">Severity</span>
        <strong>No lesions detected</strong>
        <p>No gradable lesion was found on assessable skin.</p>
      </div>
    );
  }
  return (
    <div className="report-headline">
      <span className="report-headline-kicker">Severity</span>
      <strong>
        IGA {grading.iga_grade} · {grading.iga_label.replaceAll("_", " ")}
      </strong>
      <p>
        GAGS {grading.gags_score}/44 ({grading.gags_band.replaceAll("_", " ")}) ·{" "}
        {grading.rationale}
      </p>
      <p className="report-note">
        Derived from lesion counts by published rule, not by a trained model.
      </p>
    </div>
  );
}

function LesionCounts({ result }: { result: AnalysisResult }) {
  if (result.lesion_types.length === 0) {
    return null;
  }
  return (
    <section className="report-section">
      <h4>Lesion counts by morphology</h4>
      <table className="report-table">
        <thead>
          <tr>
            <th>Type</th>
            <th>Count</th>
            <th>&lt;2 mm</th>
            <th>2–5 mm</th>
            <th>&gt;5 mm</th>
          </tr>
        </thead>
        <tbody>
          {result.lesion_types.map((type) => (
            <tr key={type.lesion_class}>
              <td>{type.display_name}</td>
              <td>
                <strong>{type.count}</strong>
              </td>
              <td>{type.small_count}</td>
              <td>{type.medium_count}</td>
              <td>{type.large_count}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="report-note">
        Size is estimated from an assumed adult facial width, so it scales with
        capture distance. Use it to separate a comedone from a nodule, not as a
        measurement.
      </p>
    </section>
  );
}

function RegionalBreakdown({ result }: { result: AnalysisResult }) {
  if (result.region_involvement.length === 0) {
    return null;
  }
  return (
    <section className="report-section">
      <h4>Regional involvement</h4>
      <div style={{ overflowX: "auto" }}>
        <table className="report-table">
          <thead>
            <tr>
              <th>Region</th>
              <th>Affected area</th>
              <th>Erythema</th>
              <th>Lesions</th>
            </tr>
          </thead>
          <tbody>
            {result.region_involvement.map((region) => {
              const counted = result.regions.find(
                (item) => item.approximate_region === region.region,
              );
              return (
                <tr key={region.region}>
                  <td>{region.display_name}</td>
                  <td>
                    {region.assessable ? (
                      `${region.affected_area_percent.toFixed(1)}%`
                    ) : (
                      <span className="delta-flat">not assessable</span>
                    )}
                  </td>
                  <td>
                    {region.assessable ? (
                      <span className={`erythema-${region.erythema_band}`}>
                        {region.erythema_band}
                      </span>
                    ) : (
                      <span className="delta-flat">—</span>
                    )}
                  </td>
                  <td>{counted?.finding_count ?? 0}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="report-note">
        Affected area is the proportion of visible skin carrying lesions, and erythema is
        measured as a field against the patient&rsquo;s own uninvolved skin. Both keep rising
        in confluent disease, where counting saturates. A region with too little skin visible
        is marked not assessable rather than reported as clear.
      </p>
    </section>
  );
}

function Abstentions({ result }: { result: AnalysisResult }) {
  const uncertain = result.findings.filter(
    (finding: EvidenceFinding) => finding.state === "uncertain",
  );
  if (uncertain.length === 0) {
    return null;
  }
  return (
    <section className="report-section">
      <h4>Not assessed</h4>
      <p className="report-note">
        {uncertain.length} region{uncertain.length === 1 ? "" : "s"} could not be
        assigned a state and {uncertain.length === 1 ? "is" : "are"} reported as
        uncertain rather than guessed.
      </p>
    </section>
  );
}

export function DoctorReport({ result }: { result: AnalysisResult }) {
  return (
    <article className="doctor-report" aria-label="Clinical evidence report">
      <header className="report-head">
        <div>
          <p className="eyebrow">Evidence report</p>
          <h3>Visible findings</h3>
        </div>
        <span className="report-release">Release {result.model_release_id}</span>
      </header>

      {result.severity ? (
        <SeverityHeadline severity={result.severity} />
      ) : (
        <GradingHeadline result={result} />
      )}
      <LesionCounts result={result} />

      <section className="report-section">
        <h4>Sequelae</h4>
        <div className="report-row">
          <span className="report-label">PIH burden</span>
          {result.severity ? (
            <span className="report-value">{PIH_LABELS[result.severity.pih_burden]}</span>
          ) : (
            <span className="report-value report-value-absent">
              Not established
              <small>requires a clinician-graded severity model</small>
            </span>
          )}
        </div>
        <NotEstablished
          label="Scarring"
          reason="scar grading requires reviewed scar labels; not in this release"
        />
      </section>

      <RegionalBreakdown result={result} />
      <Abstentions result={result} />

      <footer className="report-foot">
        <span className="report-foot-icon">
          <Icon name="lock" />
        </span>
        <p>
          Visible photographic evidence, pending clinical validation. Findings
          require clinician confirmation; no diagnosis, treatment, or lesion
          depth is produced.
        </p>
      </footer>
    </article>
  );
}
