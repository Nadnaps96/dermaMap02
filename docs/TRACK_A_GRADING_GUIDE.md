# Track A — clinician severity grading guide

For the dermatologist or trained grader. One case takes about a minute; the
full assigned set is 189 cases (train + validation only — locked-test cases are
never shown).

This document is the rubric. It does more for final model accuracy than any
architectural decision, because it is what makes two graders agree.

---

## 1. What you are grading

One **case** = one patient = three photographs (frontal, and two obliques).
You assign **one grade per case**, not per photograph. Use the frontal view as
the primary basis and the obliques for confirmation — particularly for jawline
and lateral cheek lesions the frontal view foreshortens.

You are describing **what is visible in these photographs**. You are not making
a diagnosis, not assessing treatment response, and not inferring anything you
would normally establish by palpation or history.

---

## 2. Starting the console

```
python tools/grading_console.py \
  --archive-root  /path/to/governed/customer_archive_229 \
  --inventory     /path/to/governed/derived/cohort_inventory.v1.csv \
  --splits        governance/frozen_splits.v1.json \
  --output        /path/to/governed/derived/grades_<your_id>.csv \
  --grader-id     derm_a
```

Open `http://127.0.0.1:8765/`. It runs entirely on your machine; nothing is
uploaded. Progress saves after every case, so you can stop and resume freely.

Keys: `0`–`4` set the IGA grade, `Enter` saves and advances. Click any image to
zoom.

**Grade independently.** If a second grader is scoring overlapping cases, do
not discuss cases until both sets are complete — the inter-rater kappa is only
meaningful if the two readings are independent, and that number is the ceiling
on what the model can honestly claim.

---

## 3. IGA severity, 0–4 (required)

| Grade | Definition |
|---|---|
| **0** Clear | No inflammatory or non-inflammatory lesions. Residual pigmentation or scarring may be present — neither counts toward this scale. |
| **1** Almost clear | Rare non-inflammatory lesions; no more than one small inflammatory lesion. |
| **2** Mild | Some non-inflammatory lesions; a few inflammatory papules/pustules; **no nodules**. |
| **3** Moderate | Many non-inflammatory lesions; some inflammatory lesions; **at most one nodule**. |
| **4** Severe | Extensive non-inflammatory and inflammatory lesions; may have nodules. |

### Edge cases — decide these the same way every time

- **Residual marks only.** A face with extensive post-inflammatory
  hyperpigmentation but no active lesions is **IGA 0**, with PIH burden scored
  separately. Do not let pigmentation inflate the severity grade. This matters
  enormously in this cohort and is the single most likely source of
  disagreement between graders.
- **Scars only.** Same rule: scarring does not raise the IGA grade.
- **Between two grades.** Choose the lower grade and record why in the notes.
- **One region much worse than the rest.** Grade the face as a whole, not the
  worst 2 cm.
- **Nodule uncertain.** If you cannot tell a large papule from a nodule on a
  photograph, treat it as a papule and note the uncertainty. Photographs do not
  support palpation, and the model must not be trained to guess it.
- **Partial face / cropped.** If the assessable area is still representative,
  grade it and note the limitation. If not, mark not assessable.

### Not assessable

Choose *Not assessable* when the photographs cannot support a grade — severe
blur, extreme exposure, heavy occlusion, or a view that is not a face. **Notes
are required.** These cases are excluded from training rather than guessed at,
which is the correct outcome; do not force a grade to avoid an empty row.

The console shows an `assessability` flag from the automated image-quality
measurement. It is advisory. Your judgement overrides it in both directions.

---

## 4. PIH burden, 0–3 (required)

Post-inflammatory hyperpigmentation, scored on extent and intensity across the
assessable face.

| Score | Definition |
|---|---|
| **0** None | No post-inflammatory pigmentation. |
| **1** Mild | Few, faint macules; visible only on close inspection. |
| **2** Moderate | Readily visible macules over one or more regions. |
| **3** Severe | Extensive, confluent, or strongly contrasting pigmentation; the dominant visible finding. |

PIH is a **headline output** of this product, not a footnote. In much of Indian
dermatology practice it is the reason for the consultation. Score it with the
same care as the IGA grade.

Score pigmentation that is plausibly post-inflammatory. Do not score
constitutive pigmentation, melasma, freckles, or nevi. Where you cannot
separate PIH from melasma on a photograph, score conservatively and note it.

---

## 5. Predominant morphology (required)

Pick the one that best characterises the **active** disease.

- **Comedonal** — open/closed comedones dominate.
- **Papulopustular** — inflammatory papules and pustules dominate.
- **Nodulocystic** — nodules or cysts present and clinically dominant.
- **Mixed** — no single type dominates.

For an IGA 0 case, choose the morphology of whatever minimal activity is
present, or `mixed` if there is none.

---

## 6. Scarring (required)

Tick *Scars present* if atrophic or raised scarring is visible, and choose a
type if one clearly dominates:

- **icepick** — narrow, deep, sharply demarcated
- **boxcar** — round/oval with sharp vertical edges
- **rolling** — broad, shallow, undulating
- **atrophic_untyped** — atrophic but not classifiable from the photograph
- **hypertrophic / keloid / raised_untyped** — raised scarring

If scarring is present but no type dominates, leave the type unspecified.
Distinguishing scarring from PIH on a photograph is genuinely hard: PIH is flat
and pigmented, scars have contour. When contour is not resolvable, prefer PIH
and note the ambiguity.

---

## 7. Notes

Free text, one line. Always worth recording:

- why you chose the lower of two grades;
- any region you excluded and why;
- anything that made the case hard.

Notes are read during adjudication and are the main way disagreements get
resolved without re-grading everything.

---

## 8. Second grader and adjudication

Have a second grader independently score **at least 20 overlapping cases** so
quadratic-weighted Cohen's kappa can be computed. If kappa comes in below 0.6,
the fix is this document plus a joint review of the disagreements — not a
model change.

Where two graders disagree, a third adjudicated row (grader id `adjudicated`)
overrides both. Cases with unresolved disagreement are held out of the training
set rather than averaged into a fictional consensus; the pipeline reports them
by case id so they can be adjudicated deliberately.

---

## 9. What happens to your CSV

```
case_id,grader_id,iga,pih_burden,scar_present,scar_type,predominant_morphology,notes
1,derm_a,3,2,false,,papulopustular,
5,derm_a,NA,,,,,frontal view motion blurred
```

The file is validated on ingest — out-of-range grades, unknown vocabulary,
duplicate rows, and not-assessable rows carrying grades are all rejected rather
than silently coerced. It then trains the case-level grading model against the
frozen patient splits.

Your grades never reach the locked-test cases; the console does not serve them
and the trainer refuses a grade sheet that mentions one.
