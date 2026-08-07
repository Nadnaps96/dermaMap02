# Training and evaluation plan

## Current evidence

The clean-room scanner passes, 104 Python tests pass, and 4 web tests pass.
Type checking and the production web build also pass. These checks verify
boundaries, schemas, safe image intake, release receipts, tensor shapes,
state/subtype compatibility, masking, loss behaviour, API behavior, and safe UI
states. They do not measure lesion detection or clinical accuracy.

The previous outputs on the supplied images are not valid labels or accepted
performance evidence. No numerical acne-performance claim is carried into this
project.

## Ordered execution

| Phase | Work | Exit evidence |
|---|---|---|
| D0 | Admit exact dataset and model sources | Signed rights/provenance receipts and immutable file manifests |
| D1 | Group patients and remove duplicate leakage | Frozen patient-disjoint train, validation, locked-test, and protected identities |
| L0 | Freeze annotation manual and tool | Clinician-approved ontology, examples, ignore rules, and reviewer training |
| L1 | Create gold lesion evidence | Double review on audit strata, adjudication, and agreement report |
| A0 | Train a clean native-resolution localizer | Reproducible checkpoint and validation report |
| A1 | Add six-state and conditional subtype heads | Per-state and per-subtype error analysis on assessable labels |
| H1 | Admit and fuse a global foundation encoder | Measured gain over A1 under the same frozen split |
| H2 | Add marks, scar regions, uncertainty, and hard negatives | Lower false-positive rate and calibrated selective performance |
| C0 | Fit decoder, thresholds, calibration, and abstention on validation only | Frozen operating-policy receipt |
| E0 | Run one hidden locked-test evaluation | Patient-disjoint overall and subgroup metrics with confidence intervals |
| R0 | Package model and enable API | Signed release receipt and software/security validation |
| W0 | Build customer web workflow | Complete for upload, preflight, release state, future evidence overlay, uncertainty, and safe errors |

## Source roles

- Indian clinic images with trusted lesion annotations are the primary target
  domain.
- Public acne datasets may improve localization only after licence,
  provenance, identity, duplicate, and annotation audits.
- Broad dermatology datasets may support representation learning or hard
  negatives, but their missing acne annotations cannot be treated as clear
  skin.
- Synthetic images may be used only for controlled robustness augmentation or
  rare visual conditions, never as the locked test and never as proof of
  clinical accuracy.
- The 44 protected images never enter training or model selection.

## Baselines and novelty test

The novelty is a measurable composition, not the use of many model names:

1. a native-resolution lesion path for small findings;
2. an admitted global foundation path for context;
3. coordinate-aware cross-scale fusion;
4. explicit separation of active lesions, resolving lesions, marks, scars,
   mimics, and uncertainty;
5. source-aware masking for heterogeneous labels;
6. Indian-domain calibration and subgroup reporting; and
7. offline human-reviewed learning rather than live self-training.

Each addition must beat the immediately preceding baseline on the same frozen
validation protocol. If it does not, it is removed.

## Evaluation contract

Primary localization reporting should use FROC sensitivity at fixed
false-positive-per-image operating points. Secondary measures may include
matched precision and recall, lesion-count error, and duplicate rate.

Classification is reported only where the relevant attribute is assessable:

- macro and per-class F1 for finding state and subtype;
- confusion matrices separating active acne from marks, scars, and mimics;
- Dice or IoU for region annotations;
- Brier score, calibration error, risk-coverage, and abstention rate;
- patient-level bootstrap confidence intervals.

Indian-domain robustness slices should include, where lawfully collected and
sufficiently represented:

- clinically reviewed skin-tone bins;
- frontal, oblique, profile, and close-crop views;
- lighting, glare, blur, compression, and device groups;
- facial region, beard or hair occlusion, and makeup;
- active-lesion burden and sequela-dominant cases.

There is no meaningful generic "85% accuracy" target until the customer agrees
which endpoint, operating point, cohort, confidence interval, and failure cost
the number refers to. Acceptance thresholds must be frozen before hidden-test
access.

## Feedback learning

The deployed service never updates its weights from user uploads. Reviewed
errors enter an offline queue with consent, provenance, patient grouping,
versioned human labels, and hard-negative or correction reason. A candidate
model is retrained and must pass the complete locked evaluation before it can
replace the current release.
