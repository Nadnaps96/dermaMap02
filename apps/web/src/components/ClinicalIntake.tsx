import { useState } from "react";

import type { AcneOnset, BiologicalSex, CadiAnswers, FitzpatrickType } from "@/types/api";
import { Icon } from "./Icons";

/**
 * The five CADI items, verbatim in clinical phrasing.
 *
 * A validated instrument is used rather than an invented "skin impact" slider,
 * so the score is comparable between visits and against published cohorts.
 * Rewording the items would break that comparability, so the text is fixed.
 */
const CADI_ITEMS: {
  key: keyof CadiAnswers;
  question: string;
  options: string[];
}[] = [
  {
    key: "aggression_or_embarrassment",
    question:
      "Over the last month, has your acne made you feel aggressive, frustrated or embarrassed?",
    options: ["Not at all", "A little", "A lot", "Very much"],
  },
  {
    key: "social_interference",
    question:
      "Has your acne interfered with your social life, relationships or dealings with others?",
    options: ["Not at all", "A little", "A lot", "Severely"],
  },
  {
    key: "public_avoidance",
    question:
      "Have you avoided public changing facilities or swimwear because of your acne?",
    options: ["Not at all", "Occasionally", "Often", "Always"],
  },
  {
    key: "mood_about_skin",
    question: "How would you describe your feelings about your skin over the last month?",
    options: ["Not at all a problem", "Mild concern", "Considerable concern", "Very distressed"],
  },
  {
    key: "self_rated_severity",
    question: "Please indicate how bad you think your acne is now.",
    options: ["No problem", "Mild", "Moderate", "Very bad"],
  },
];

const EMPTY_CADI: CadiAnswers = {
  aggression_or_embarrassment: 0,
  social_interference: 0,
  public_avoidance: 0,
  mood_about_skin: 0,
  self_rated_severity: 0,
};

export interface IntakeValue {
  display_name: string;
  age_years: string;
  sex: BiologicalSex;
  fitzpatrick_type: FitzpatrickType;
  childbearing_potential: "" | "yes" | "no";
  contraception_in_use: "" | "yes" | "no";
  marital_status: string;
  acne_onset: AcneOnset;
  duration_months: string;
  current_treatment: string;
  relevant_history: string;
  consent_given: boolean;
  consent_for_research: boolean;
}

export const EMPTY_INTAKE: IntakeValue = {
  display_name: "",
  age_years: "",
  sex: "not_stated",
  fitzpatrick_type: "not_assessed",
  childbearing_potential: "",
  contraception_in_use: "",
  marital_status: "",
  acne_onset: "not_stated",
  duration_months: "",
  current_treatment: "",
  relevant_history: "",
  consent_given: false,
  consent_for_research: false,
};

function cadiTotal(answers: CadiAnswers): number {
  return Object.values(answers).reduce<number>((sum, value) => sum + value, 0);
}

function cadiBand(total: number): { label: string; tone: string } {
  if (total <= 3) return { label: "Minimal impact", tone: "calm" };
  if (total <= 7) return { label: "Mild impact", tone: "calm" };
  if (total <= 11) return { label: "Moderate impact", tone: "warn" };
  return { label: "Severe impact", tone: "alert" };
}

/**
 * Whether a teratogenic prescription needs pregnancy precautions.
 *
 * Mirrors the server rule deliberately: an unrecorded answer counts as
 * "precaution required", because for isotretinoin an unknown must never read
 * as a negative. Marital status is not consulted — it is a poor proxy in both
 * directions and prescribing safety must not key off it.
 */
function needsTeratogenPrecaution(value: IntakeValue): boolean {
  if (value.sex === "male") return false;
  if (value.childbearing_potential === "no") return false;
  const age = Number.parseInt(value.age_years, 10);
  if (Number.isFinite(age) && (age < 9 || age > 55)) return false;
  return true;
}

export function ClinicalIntake({
  value,
  onChange,
  cadi,
  onCadiChange,
  onSubmit,
  submitting,
  error,
}: {
  value: IntakeValue;
  onChange: (next: IntakeValue) => void;
  cadi: CadiAnswers | null;
  onCadiChange: (next: CadiAnswers | null) => void;
  onSubmit: () => void;
  submitting: boolean;
  error: string | null;
}) {
  const [showQuestionnaire, setShowQuestionnaire] = useState(false);
  const set = <K extends keyof IntakeValue>(key: K, next: IntakeValue[K]) =>
    onChange({ ...value, [key]: next });

  const precaution = needsTeratogenPrecaution(value);
  const answers = cadi ?? EMPTY_CADI;
  const total = cadiTotal(answers);
  const band = cadiBand(total);

  return (
    <section className="intake-card" aria-label="Patient intake">
      <header className="intake-head">
        <div>
          <p className="eyebrow">Consultation</p>
          <h3>Patient details</h3>
        </div>
      </header>

      <div className="intake-grid">
        <label className="field">
          <span>Patient name</span>
          <input
            type="text"
            value={value.display_name}
            onChange={(event) => set("display_name", event.target.value)}
            placeholder="Full name"
            autoComplete="off"
          />
        </label>

        <label className="field field-narrow">
          <span>Age</span>
          <input
            type="number"
            min={0}
            max={120}
            value={value.age_years}
            onChange={(event) => set("age_years", event.target.value)}
            placeholder="Years"
          />
        </label>

        <label className="field field-narrow">
          <span>Sex</span>
          <select
            value={value.sex}
            onChange={(event) => set("sex", event.target.value as BiologicalSex)}
          >
            <option value="not_stated">Not stated</option>
            <option value="female">Female</option>
            <option value="male">Male</option>
            <option value="intersex">Intersex</option>
          </select>
        </label>

        <label className="field field-narrow">
          <span>Fitzpatrick</span>
          <select
            value={value.fitzpatrick_type}
            onChange={(event) => set("fitzpatrick_type", event.target.value as FitzpatrickType)}
          >
            <option value="not_assessed">Not assessed</option>
            <option value="i">I</option>
            <option value="ii">II</option>
            <option value="iii">III</option>
            <option value="iv">IV</option>
            <option value="v">V</option>
            <option value="vi">VI</option>
          </select>
        </label>

        <label className="field">
          <span>Acne onset</span>
          <select
            value={value.acne_onset}
            onChange={(event) => set("acne_onset", event.target.value as AcneOnset)}
          >
            <option value="not_stated">Not stated</option>
            <option value="adolescent">Adolescent</option>
            <option value="adult_onset">Adult onset</option>
            <option value="persistent_from_adolescence">Persistent from adolescence</option>
          </select>
        </label>

        <label className="field field-narrow">
          <span>Duration (months)</span>
          <input
            type="number"
            min={0}
            value={value.duration_months}
            onChange={(event) => set("duration_months", event.target.value)}
          />
        </label>

        <label className="field field-narrow">
          <span>Marital status</span>
          <input
            type="text"
            value={value.marital_status}
            onChange={(event) => set("marital_status", event.target.value)}
            placeholder="Optional"
          />
        </label>

        <label className="field field-wide">
          <span>Current treatment</span>
          <input
            type="text"
            value={value.current_treatment}
            onChange={(event) => set("current_treatment", event.target.value)}
            placeholder="Topicals, orals, procedures"
          />
        </label>

        <label className="field field-wide">
          <span>Relevant history</span>
          <textarea
            rows={2}
            value={value.relevant_history}
            onChange={(event) => set("relevant_history", event.target.value)}
            placeholder="PCOS, hormonal symptoms, prior isotretinoin, family history"
          />
        </label>
      </div>

      {value.sex !== "male" && (
        <div className={`precaution-block${precaution ? " is-active" : ""}`}>
          <span className="precaution-icon">
            <Icon name="warning" />
          </span>
          <div>
            <strong>
              {precaution
                ? "Pregnancy precautions required before a teratogen"
                : "Teratogen precautions not indicated"}
            </strong>
            <div className="precaution-fields">
              <label className="field field-narrow">
                <span>Childbearing potential</span>
                <select
                  value={value.childbearing_potential}
                  onChange={(event) =>
                    set("childbearing_potential", event.target.value as "" | "yes" | "no")
                  }
                >
                  <option value="">Not recorded</option>
                  <option value="yes">Yes</option>
                  <option value="no">No</option>
                </select>
              </label>
              <label className="field field-narrow">
                <span>Contraception in use</span>
                <select
                  value={value.contraception_in_use}
                  onChange={(event) =>
                    set("contraception_in_use", event.target.value as "" | "yes" | "no")
                  }
                >
                  <option value="">Not recorded</option>
                  <option value="yes">Yes</option>
                  <option value="no">No</option>
                </select>
              </label>
            </div>
            <p>
              An unrecorded answer is treated as requiring precautions. Isotretinoin and
              topical retinoids are teratogenic, so this is never inferred from marital status.
            </p>
          </div>
        </div>
      )}

      <div className="questionnaire">
        <button
          type="button"
          className="questionnaire-toggle"
          aria-expanded={showQuestionnaire}
          onClick={() => {
            setShowQuestionnaire((open) => !open);
            if (!cadi) onCadiChange(EMPTY_CADI);
          }}
        >
          <span>
            <strong>Quality of life questionnaire</strong>
            <small>Cardiff Acne Disability Index · 5 items</small>
          </span>
          <span className="questionnaire-score">
            {cadi ? `${total}/15 · ${band.label}` : "Not started"}
          </span>
        </button>

        {showQuestionnaire && (
          <div className="questionnaire-body">
            {CADI_ITEMS.map((item, index) => (
              <fieldset key={item.key} className="cadi-item">
                <legend>
                  <span className="cadi-number">{index + 1}</span>
                  {item.question}
                </legend>
                <div className="cadi-options">
                  {item.options.map((label, score) => (
                    <label key={label} className="cadi-option">
                      <input
                        type="radio"
                        name={item.key}
                        checked={answers[item.key] === score}
                        onChange={() => onCadiChange({ ...answers, [item.key]: score })}
                      />
                      <span>{label}</span>
                    </label>
                  ))}
                </div>
              </fieldset>
            ))}
            <div className={`cadi-total tone-${band.tone}`}>
              <span>CADI score</span>
              <strong>{total} / 15</strong>
              <span className="cadi-band">{band.label}</span>
            </div>
            {total >= 11 && (
              <p className="cadi-flag">
                Distress at this level matters regardless of how the skin looks. Quality-of-life
                impact correlates only loosely with lesion count.
              </p>
            )}
          </div>
        )}
      </div>

      <div className="consent-block">
        <label className="checkbox">
          <input
            type="checkbox"
            checked={value.consent_given}
            onChange={(event) => set("consent_given", event.target.checked)}
          />
          <span>
            <strong>Consent recorded for clinical care</strong>
            <small>Required. No record is created without it.</small>
          </span>
        </label>
        <label className="checkbox">
          <input
            type="checkbox"
            checked={value.consent_for_research}
            onChange={(event) => set("consent_for_research", event.target.checked)}
          />
          <span>
            <strong>Consent extends to model development</strong>
            <small>Optional. Separate from care; can be declined without affecting treatment.</small>
          </span>
        </label>
      </div>

      {error && <p className="intake-error">{error}</p>}

      <button
        type="button"
        className="primary-action"
        disabled={!value.consent_given || submitting}
        onClick={onSubmit}
      >
        {submitting ? "Saving…" : "Save patient and start visit"}
      </button>
    </section>
  );
}
