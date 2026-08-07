# Build status

Updated: 26 July 2026

## Executive result

The clean application, the governed machine-learning toolchain, and the
**complete case-level severity grading pipeline** are assembled, and the
software verification suite is passing (209 Python tests, 4 web tests, lint,
format, typecheck, production web build, clean-room scan).

The system is **not yet a trained acne model with any supportable accuracy
number**. The remaining blocker is unchanged and is not an engineering one:
**zero clinician labels exist.** Every stage from grade capture through
training, cross-validation, and receipt emission is now built and verified
end-to-end on a synthetic fixture; it is waiting on a dermatologist.

The website still returns a release-unavailable state instead of inventing
findings. That remains correct.

## What changed on 26 July 2026

- **Data custody.** 229 cases / 687 images moved out of the repository into a
  governed store. Verified: 0 protected-challenge overlap, 0 exact duplicate
  files, 0 duplicate canonical pixels.
- **Frozen splits.** 149 train / 40 validation / 40 locked test, patient-level,
  each case bound to the encoded hash of all three views.
- **Severity grading (Model A) built end to end** — ontology, contracts, CORAL
  ordinal model, trainer, CLI, metrics, preregistered acceptance criteria, and
  a browser grading console for clinicians.
- **Detection objective rewritten** — Gaussian-splatted penalty-reduced focal
  loss with offset and radius regression, replacing centre-only BCE with fixed
  geometry.
- **Two defects found and fixed**, described under Governance findings below.
- **Two build-plan proposals overturned by measurement**, described under
  Measured findings below.

## Capability ledger

| Capability | Status | Evidence / limitation |
|---|---|---|
| Separate clean-room workspace | Complete | Legacy code, weights, predictions, pseudo-labels, and reports are prohibited |
| Protected 44-image challenge sentinel | Complete | Encoded and canonical-pixel hashes are registered; challenge use in development is denied |
| Source admission and rights registry | Implemented, no image source admitted | Candidate public datasets and models remain quarantined pending exact rights/provenance receipts |
| Patient/source-aware dataset contracts | Complete | Role, patient grouping, annotation scope, task availability, and duplicate checks are enforced |
| Annotation ontology | Complete as a software contract | Six finding states, state-conditional types, visible attributes, uncertainty, and ignore rules |
| Safe image intake | Complete | Bounded static JPEG/PNG/WebP decode, content sniffing, EXIF normalization, resource guards |
| Owned hybrid architecture | Complete but untrained | Global context plus complete overlapping native-resolution tiles |
| Source-aware partial-label losses | Complete for proposal centres, state, and conditional subtype baseline objectives | Missing labels are masked, never converted to negatives |
| Training/runtime preprocessing alignment | Complete | Checkpoint embeds the exact shared preprocessing contract; release mismatch is rejected |
| Governed training runner | Complete as an execution tool | Validates admitted assets, trains deterministically on CPU, resumes safely, writes checkpoint/state/receipt |
| Cohort inventory and custody | Complete | 229 cases / 687 images in a governed store; identity, focus, exposure and tone measured; protected-overlap and duplicate audit clean |
| Frozen patient splits | Complete | 149 / 40 / 40, hash-bound per view; one grade-stratified re-freeze permitted and recorded |
| Case-level severity grading (Model A) | Complete but unlabelled | CORAL ordinal IGA + PIH + morphology + scar, multi-view attention pooling, view dropout; verified end to end on a synthetic fixture |
| Pinned foundation encoder | Complete, admission pending | DINOv2 ViT-B/14 hash-verified from local file, no runtime downloads; signed licence decision still required |
| Track A grading console | Complete | Offline browser tool; three views per case, keyboard-driven, contract-validated CSV, locked test never served |
| Detection objective | Rewritten, untrained | Gaussian-splatted penalty-reduced focal loss, offset and radius regression; selected by config, decoder parameterisation matched |
| Real customer training | Blocked on labels only | Pipeline verified; no clinician grades or lesion labels exist yet |
| Evaluation/reporting software | Complete | FROC, count, state/subtype, calibration, risk/coverage, patient bootstrap, subgroup slices |
| Frozen calibration and operating point | Not performed | Checked-in evaluation config is intentionally `not_ready` |
| Locked independent evaluation | Not performed | Requires hidden, patient-disjoint, independently adjudicated cases |
| Release validator and CLI | Complete | Read-only receipt/file/hash validation; does not approve or load a model |
| Checkpoint inference engine | Complete as a strict loader/runtime | Weights-only CPU load, exact architecture/receipt checks, preprocessing, decoding, NMS, calibration and abstention contracts |
| Unsupported-head isolation | Complete for the current baseline | Fixed geometry; neural OOD/quality, candidate variance, deep attributes, and scar regions are disabled |
| Approved model release | Not available | All ten artifacts and independent approval must bind exactly |
| API | Complete and fail-closed | Health, model status, safe preflight, analysis boundary |
| Responsive customer web app | Complete | Upload, preflight, release state, overlays, evidence detail, uncertainty and abstention UI |
| Same-origin container deployment | Complete | Base runtime excludes PyTorch; optional governed-release overlay adds it |
| Software verification | Passing at this recorded revision | Clean-room scan, Ruff, 148 Python tests, 4 web tests, TypeScript check, and production web build |
| Clinical accuracy | Unknown | No number is permitted yet |
| Diagnosis, treatment, physical depth | Disabled | No diagnosis or treatment output; `physical_depth_mm` remains `null` |

## Governance findings (26 July 2026)

Two defects were found while wiring the data boundary. Both are fixed; both are
recorded here because they affect what past evidence can be claimed to prove.

### 1. The protected-challenge pixel defence had never been able to fire

The `canonical_sha256` values in
`governance/protected_challenge_images.v1.json` cannot be reproduced from the
44 delivered files by any tested algorithm — including the repository's own
`canonical_pixel_sha256`, plain pixel-byte SHA-256, with and without EXIF
transposition, in RGB/RGBA/L, at native and normalised sizes.

Encoded hashes verify 44/44, so exact-file blocking always worked. But the
pixel-identity half of the boundary was inert: a re-encoded, format-converted,
or metadata-stripped copy of a challenge image would have passed every check.

Fixed by `governance/protected_challenge_canonical_recomputed.v1.json`, a
companion record with reproducible identities, consulted alongside the
original. The original is retained unmodified as delivery evidence.
`tools/verify_clean_room.py --data-root` now hashes both encoded bytes and
canonical pixels; a planted re-encoded copy is detected.

### 2. The verification suite was not passing as delivered

`STATUS.md` claimed 148 passing tests. Nine tests failed on a clean checkout:
seven checkpoint-loading tests pinned to a superseded `runtime-signal-policy.v2`
fixture that the engine had already moved past, one preflight test whose
configured byte limit the runtime rejected, and one governance test. All are
fixed and the suite now runs 209 tests green.

The preflight failure was a real defect, not just a stale test: `Settings`
accepted `max_upload_bytes` values that `RuntimePolicy` rejects, so a small
configured limit crashed the application at startup.

## Measured findings that overturned build-plan proposals

### Illumination normalisation degrades tone measurement — shipped disabled

The plan called for shades-of-grey illuminant correction as a *correctness
requirement*, targeting a drop to under 10/50 tone-inconsistent cases. Measured
across all 229 cases, every correction variant made tone measurement **worse**
on a between-patient / within-patient variance criterion (ICC 0.734
uncorrected, 0.700 whole-frame p=6, 0.607 skin-region p=1), while dragging
median skin b\* from 11.5 toward 0.

Cross-view band agreement — the plan's success criterion — is gameable: a
transform that collapses every case into one band maximises it while destroying
the signal, which is precisely what the best-scoring variant did.

The stage ships versioned and receipt-bound but **defaulted off**. Full
analysis in [`docs/SKIN_TONE_MEASUREMENT.md`](docs/SKIN_TONE_MEASUREMENT.md).

**Consequence: tone-stratified claims remain unsupported.** 165 of 229 cases
still disagree with themselves across their own three views. This is a capture
-protocol problem — a colour reference in frame would resolve it — and no
post-processing fixes it.

### Cohort quality is better than the earlier 50-case sample suggested

Measured at a fixed working resolution so scores are comparable across the 20
distinct capture sizes: median focus 103.2, and only **2 of 229** cases fall
below the not-assessable threshold (cases 143 and 148), rather than the 4-in-50
rate the earlier sample implied.

## Where the project is currently blocked

This is a data-and-evidence block, not a frontend problem:

**Blocking — nothing proceeds without these:**

1. **Clinician IGA grades.** The single blocker for Model A. The console,
   contracts, model, trainer, and metrics are built and verified; ~3 hours of
   dermatologist time on 189 cases starts the modelling, and even 30 cases is
   enough to begin. See
   [`docs/TRACK_A_GRADING_GUIDE.md`](docs/TRACK_A_GRADING_GUIDE.md).
2. **Written authority** for the customer archive covering training,
   derivative-model, evaluation, retention, and deployment use. Note that at
   least one subject appears to be a minor, requiring documented guardian
   consent. The source registry keeps this cohort quarantined until then.
3. **Cohort provenance** — where the archive was collected, and whether it
   matches the intended deployment population.

**Still outstanding after grades land:**

4. A second grader on ~20 overlapping cases, for the inter-rater kappa that
   bounds any honest model claim.
5. Lesion-level point labels with explicit assessability, for Model B. The
   objective and heads are rewritten and ready; the labels are not.
6. Validation must fit and freeze the operating point, postprocessing,
   calibration, and abstention policies.
7. A separate locked-test evaluator must generate patient-grouped metrics and
   subgroup slices. The locked test is opened exactly once.
8. Independent governance must bind the checkpoint, training receipt, frozen
   evaluation, approval evidence, and runtime role into one immutable package.
9. A signed licence decision on the pinned DINOv2 checkpoint, which is
   hash-registered but deliberately still unapproved for production training.

Until those steps are complete, `DERMAMAP_ENABLE_ANALYSIS=true` is insufficient
and the runtime stays unavailable.

## Performance status

No acne localisation, type, state, count, severity, skin-tone subgroup, or
clinic-acceptance performance has been measured. Software fixture tests prove
contracts and deterministic execution only.

Class support is also unknown: a configured task appears at runtime only when
its exact task has valid supervision in the run receipt, and active-acne
subtyping additionally requires an approved release capability.

The requested 85% target **is now a defined metric**, preregistered in
`configs/evaluation/frozen.json` under `grading` before any locked-test access:

> Within-one-IGA agreement against the adjudicated clinician grade, at the
> patient level, on the locked test set, with a patient-bootstrapped 95%
> confidence interval, reported alongside quadratic-weighted Cohen's kappa,
> exact agreement, and the confusion matrix. Acceptance at 0.85.

Grading, not lesion FROC, carries the claim: 40 locked-test patients can
support a patient-level grading statement but cannot support a lesion-level
detection claim with useful precision. Lesion detection becomes the
explainability layer — showing the doctor where the model looked — rather than
the thing being scored.

Two honest caveats attach to that target:

- **Tone-stratified reporting is gated.** Bands below the preregistered minimum
  are suppressed rather than reported, and tone itself is not yet reliably
  measurable on this cohort.
- **Inter-rater kappa is the ceiling.** If two dermatologists agree at κ = 0.6,
  no model can honestly claim better, and the acceptance threshold should be
  revisited against that number once it exists.

Optimising until all 44 challenge images look correct would contaminate the
challenge set and still would not prove generalisation.

## Source status

No external image pixels have been downloaded into this clean room.
DermaCon-IN, ACNE04, AcneSCU, Fitzpatrick17k, and the referenced Roboflow
source remain unapproved for customer-model training. PanDerm and DermFM-Zero
stay unusable: CC-BY-NC-ND forbids commercial use *and* its no-derivatives term
blocks fine-tuning outright.

**DINOv2 ViT-B/14 is now pinned and hash-verified** in the governed store, not
the repository — `sha256 0b8b82f8…8c73`, 346,378,731 bytes, 86,580,480
parameters, registered in `governance/source_registry.v1.json` with
`runtime_downloads_allowed: false`. The adapter loads only that exact file and
fails closed on any hash mismatch. Both approval flags remain **false**: the
licence is verified as Apache-2.0 but a signed admission decision is still
required before production training. See
[`docs/SOURCE_ADMISSION_STATUS.md`](docs/SOURCE_ADMISSION_STATUS.md).

SAM 2 remains unfetched; it is annotation-assistance only and is not needed
until Track B begins.

## Next auditable milestone

The next valid milestone is not a tuned screenshot. It is:

> a clinician grade CSV over the admitted train and validation cases, a
> `model_development` grading run receipt produced from it, and an inter-rater
> kappa from a second grader on the overlapping subset — with the locked test
> still untouched.

The engineering for that milestone is complete and verified end to end on a
synthetic fixture. It now needs a dermatologist, not a developer.

After that: freeze calibration and the operating point on validation, run the
locked test exactly once, then compare the owned encoder against the pinned
DINOv2 by ablation. Lesion detection follows Track B annotation, and the
protected 44 are run last, qualitatively, and never fed back.

## Reproducing this state

```bash
make verify                                    # lint, format, 209 tests, web build
python tools/verify_clean_room.py --data-root <governed-store>/customer_archive_229
```

See [`docs/GOVERNED_DATA_STORE.md`](docs/GOVERNED_DATA_STORE.md) for store
layout and the data-preparation commands, and
[`docs/SEVERITY_GRADING_PIPELINE.md`](docs/SEVERITY_GRADING_PIPELINE.md) for
the grading pipeline.
