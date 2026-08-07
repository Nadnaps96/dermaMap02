import { cleanup, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import { DoctorReport } from "@/components/DoctorReport";
import type { AnalysisResult, EvidenceFinding } from "@/types/api";

afterEach(cleanup);

function finding(
  id: string,
  state: EvidenceFinding["state"],
  activeType: string | null,
  box: [number, number, number, number],
): EvidenceFinding {
  return {
    finding_id: id,
    state,
    box: { x_min: box[0], y_min: box[1], x_max: box[2], y_max: box[3] },
    model_score: 0.7,
    active_type: activeType,
    post_inflammatory_type: null,
    scar_type: null,
    hard_negative_type: null,
    deep_lesion_suspicion: "uncertain",
    uncertainty_reasons: [],
    physical_depth_mm: null,
  };
}

function result(overrides: Partial<AnalysisResult> = {}): AnalysisResult {
  const findings = overrides.findings ?? [
    finding("f1", "active_acne", "papule", [0.1, 0.05, 0.15, 0.1]),
    finding("f2", "active_acne", "papule", [0.5, 0.5, 0.55, 0.55]),
    finding("f3", "active_acne", "pustule", [0.8, 0.5, 0.85, 0.55]),
    finding("f4", "post_inflammatory_change", null, [0.2, 0.85, 0.25, 0.9]),
  ];
  return {
    schema_version: "dermamap-visible-evidence-response.2",
    analysis_id: "analysis-test",
    model_release_id: "test-release",
    ontology_version: "dermamap-indian-acne-visible-evidence.1",
    ontology_fingerprint: "e".repeat(64),
    status: "complete",
    image: {
      encoded_sha256: "a".repeat(64),
      encoded_bytes: 10,
      detected_format: "jpeg",
      detected_media_type: "image/jpeg",
      original_width_px: 800,
      original_height_px: 1000,
      oriented_width_px: 800,
      oriented_height_px: 1000,
      exif_orientation_applied: false,
      metadata_retained_for_analysis: false,
    },
    findings,
    summary: {
      visible_candidate_count: findings.length,
      active_acne_candidate_count: findings.filter((f) => f.state === "active_acne").length,
      resolving_lesion_candidate_count: 0,
      post_inflammatory_candidate_count: findings.filter(
        (f) => f.state === "post_inflammatory_change",
      ).length,
      scar_candidate_count: 0,
      mimic_or_nonacne_candidate_count: 0,
      uncertain_candidate_count: 0,
    },
    severity: null,
    regions: [
      {
        approximate_region: "forehead",
        finding_count: 1,
        active_acne_count: 1,
        post_inflammatory_count: 0,
      },
      {
        approximate_region: "right_cheek",
        finding_count: 1,
        active_acne_count: 1,
        post_inflammatory_count: 0,
      },
    ],
    lesion_types: [
      {
        lesion_class: "papule",
        display_name: "Papules",
        count: 2,
        small_count: 2,
        medium_count: 0,
        large_count: 0,
      },
      {
        lesion_class: "open_comedone",
        display_name: "Open comedones (blackheads)",
        count: 3,
        small_count: 3,
        medium_count: 0,
        large_count: 0,
      },
    ],
    region_involvement: [
      {
        region: "forehead",
        display_name: "Forehead",
        assessable: true,
        assessable_fraction: 0.7,
        affected_area_percent: 2.4,
        erythema_index: 0.9,
        erythema_band: "mild",
      },
      {
        region: "right_cheek",
        display_name: "Right cheek",
        assessable: false,
        assessable_fraction: 0.05,
        affected_area_percent: 0,
        erythema_index: 0,
        erythema_band: "none",
      },
    ],
    grading: {
      iga_grade: 2,
      iga_label: "mild",
      gags_score: 8,
      gags_band: "mild",
      rationale: "3 inflammatory and 3 comedonal lesions",
      inflammatory_count: 3,
      comedonal_count: 3,
      nodule_count: 0,
      derivation: "rule_based_from_counts",
    },
    detection_sensitivity: 1.0,
    clinical_accuracy_established: false,
    treatment_recommendation_produced: false,
    physical_depth_mm: null,
    limitations: ["Visible photographic evidence only; not a diagnosis."],
    ...overrides,
  };
}

describe("DoctorReport", () => {
  it("counts lesions by morphology class with size bands", () => {
    render(<DoctorReport result={result()} />);
    // The count is the emphasised cell; size-band cells can hold the same digit.
    const papules = screen.getByText("Papules").closest("tr") as HTMLElement;
    expect(papules.querySelector("strong")).toHaveTextContent("2");
    const blackheads = screen
      .getByText("Open comedones (blackheads)")
      .closest("tr") as HTMLElement;
    expect(blackheads.querySelector("strong")).toHaveTextContent("3");
  });

  it("separates open and closed comedones rather than lumping them", () => {
    render(<DoctorReport result={result()} />);
    expect(screen.getByText("Open comedones (blackheads)")).toBeInTheDocument();
    expect(screen.queryByText(/^Comedones$/)).not.toBeInTheDocument();
  });

  it("shows the count-derived grade and says it is rule-based", () => {
    render(<DoctorReport result={result()} />);
    expect(screen.getByText(/IGA 2 · mild/)).toBeInTheDocument();
    expect(screen.getByText(/GAGS 8\/44/)).toBeInTheDocument();
    expect(
      screen.getByText(/published rule, not by a trained model/i),
    ).toBeInTheDocument();
  });

  it("reports no lesions honestly when nothing is found", () => {
    render(
      <DoctorReport
        result={result({
          findings: [],
          lesion_types: [],
          grading: null,
          summary: {
            visible_candidate_count: 0,
            active_acne_candidate_count: 0,
            resolving_lesion_candidate_count: 0,
            post_inflammatory_candidate_count: 0,
            scar_candidate_count: 0,
            mimic_or_nonacne_candidate_count: 0,
            uncertain_candidate_count: 0,
          },
        })}
      />,
    );
    expect(screen.getByText(/No lesions detected/i)).toBeInTheDocument();
  });

  it("renders the graded severity headline when a grading model is bound", () => {
    render(
      <DoctorReport
        result={result({
          severity: {
            iga_grade: "iga_3_moderate",
            iga_grade_index: 3,
            grade_model_score: 0.8,
            pih_burden: "moderate",
            pih_burden_index: 2,
            predominant_morphology: "papulopustular",
            uncertainty_reasons: [],
          },
        })}
      />,
    );
    expect(screen.getByText(/IGA 3 · Moderate/)).toBeInTheDocument();
    expect(screen.getByText(/papulopustular/)).toBeInTheDocument();
  });

  it("marks scarring as not established, never as absent", () => {
    render(<DoctorReport result={result()} />);
    const scarRow = screen.getByText("Scarring").closest(".report-row") as HTMLElement;
    expect(within(scarRow).getByText(/Not established/)).toBeInTheDocument();
    expect(within(scarRow).queryByText(/^None$/)).not.toBeInTheDocument();
  });

  it("reports affected area and erythema per region", () => {
    render(<DoctorReport result={result()} />);
    const forehead = screen.getByText("Forehead").closest("tr") as HTMLElement;
    expect(within(forehead).getByText("2.4%")).toBeInTheDocument();
    expect(within(forehead).getByText("mild")).toBeInTheDocument();
  });

  it("marks a barely-visible region not assessable rather than clear", () => {
    // A region hidden by hair or turned away must never read as "0% affected".
    render(<DoctorReport result={result()} />);
    const cheek = screen.getByText("Right cheek").closest("tr") as HTMLElement;
    expect(within(cheek).getByText("not assessable")).toBeInTheDocument();
    expect(within(cheek).queryByText("0.0%")).not.toBeInTheDocument();
  });

  it("always refuses depth, diagnosis and treatment", () => {
    render(<DoctorReport result={result()} />);
    expect(screen.getByText(/pending clinical validation/i)).toBeInTheDocument();
    expect(
      screen.getByText(/no diagnosis, treatment, or lesion\s+depth is produced/i),
    ).toBeInTheDocument();
  });

  it("reports uncertain findings as uncertain instead of dropping them", () => {
    const findings = [
      finding("f1", "active_acne", "papule", [0.5, 0.5, 0.55, 0.55]),
      finding("f2", "uncertain", null, [0.3, 0.3, 0.35, 0.35]),
    ];
    render(
      <DoctorReport
        result={result({
          findings,
          summary: {
            visible_candidate_count: 2,
            active_acne_candidate_count: 1,
            resolving_lesion_candidate_count: 0,
            post_inflammatory_candidate_count: 0,
            scar_candidate_count: 0,
            mimic_or_nonacne_candidate_count: 0,
            uncertain_candidate_count: 1,
          },
        })}
      />,
    );
    expect(screen.getByText(/uncertain rather than guessed/i)).toBeInTheDocument();
  });
});
