# Developer handoff

Written for whoever picks this up next. `DEPLOYMENT.md` covers how to stand it
up; this covers what state it is actually in, what is known to be wrong, and
which constraints exist for reasons that are not obvious from the code.

## What this is, precisely

A clinician uploads a face photograph and gets back mapped lesion locations,
counts by morphological type, per-region involvement, and IGA/GAGS grades.

**There is no trained clinical model.** Every clinical judgement comes from a
deterministic computer-vision detector in `src/dermamap_acnefusion/analysis/`.
The training, evaluation and release machinery elsewhere in the repository is
real and tested, but no model has been trained or approved, and nothing in the
serving path uses it.

One auxiliary model is used and it makes no clinical judgement: a face detector
that works out which pixels are the patient. See "Face detector" below.

## Run it

```bash
python -m venv .venv && .venv/bin/pip install -e ".[model,dev]"
npm --prefix apps/web install && npm --prefix apps/web run build

export DERMAMAP_ENABLE_IMAGE_ANALYSIS=true
export DERMAMAP_WEB_ROOT=$PWD/apps/web/dist
export DERMAMAP_FACE_DETECTOR_PATH=/path/to/face_detection_yunet_2023mar.onnx
.venv/bin/uvicorn dermamap_acnefusion.api:app --port 8000
```

`make verify` runs lint, format, the Python and web tests, typecheck, the
frontend build, and a clean-room scan. It must exit 0 before anything ships.

## Face detector

`face_detection_yunet_2023mar.onnx`, 232 KB, Apache-2.0, SHA-256
`8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`. Registered
as `opencv_zoo_yunet_2023mar` in `governance/source_registry.v1.json`.
`deploy/allinone.Dockerfile` fetches it at build time with a checksum.

It is **not in this repository** because the clean-room policy forbids weight
files, and `tools/verify_clean_room.py` enforces that. Do not "fix" this by
committing the file — fetch it at build time or mount it.

If it is missing or fails its hash check, face localisation is disabled and
segmentation falls back to a geometric prior. Analysis still works; it is just
much worse at rejecting skin-coloured backgrounds. Absence is degraded, not
broken. The hash check is not advisory: a mismatched file is refused.

Why a detector at all — chrominance skin segmentation cannot distinguish a
cheek from a pink wall, a cardboard carton, or a pink lace collar. All pass
every Cr/Cb skin test and touch the face at the jaw, so no connected-component
or erosion step separates them. Measured on the clinic archive, one brick wall
inside the mask produced roughly eighty false "comedones" along its mortar
lines. Four model-free alternatives were tried and each fixed some captures
while breaking others; the best located the face in three of eight problem
captures, against 85/85 for the detector.

## Current measured state

Across 85 images of the clinic archive (locked-test cases excluded), as
successive fixes landed:

| stage | findings | comedone share | comedone-dominated images | runtime median |
|---|---|---|---|---|
| original | 2643 | 31% | 8 | 41 s |
| + face detector | 2029 | 29% | 7 | 4.8 s |
| + landmark exclusion | 1861 | 30% | 5 | 4.3 s |
| + fitted geometry | 1521 | 21% | 2 | 4.2 s |

"Comedone-dominated" means an image where comedones are ≥60% of ≥15 findings,
which in this cohort is the signature of counting eyebrow hairs and stubble
rather than lesions.

## Known problems, in the order they matter

**1. Recall is unmeasured and visibly imperfect.** No dermatologist has marked
any image in this cohort, so there is no ground truth and no accuracy figure
may be quoted. By eye, post-inflammatory hyperpigmentation is under-detected:
one cheek carries 50+ visible brown macules and about 25 are marked. Raising
`_peaks_to_lesions`'s pigmented threshold would catch more and also produce
more false positives — without ground truth that is a different guess, not an
improvement. **Getting ~30 images marked by the clinician is the highest-value
task available and it unblocks everything else.** The review UI already
collects exactly this.

**2. The clinician review loop has no consumer.** `ClinicianReview` and
`ReviewLabelPool` are collected, stored, and surfaced in the UI, and
`GET /v1/clinic/learning` reports readiness against gates (≥30 complete
reviews, ≥2 reviewers, recorded misses). Nothing reads a satisfied pool and
turns it into a training run. The gate opens onto nothing. This is the largest
gap between what the system appears to do and what it does.

**3. Only one view is analysed.** The capture protocol is three photographs per
case (frontal plus two obliques) and `CaseGradingModel` in `models/grading.py`
already implements multi-view attention pooling — but it consumes pre-computed
embeddings from a trained encoder, and the deterministic detector has no view
concept at all. Jawline and lateral cheek disease is simply not seen. This is
days of work: API changes to accept three images, cross-view lesion
de-duplication, contract and UI changes. Half-built it would double-count
lesions, which is worse than the current state.

**4. Ears are still inside the mask** on some oblique captures and generate
false findings. Ears are not scored by IGA or GAGS, so excluding them is
clinically correct; doing it robustly needs more than the five landmarks
available.

**5. `EvaluationReport` carries no grading metrics.** `evaluation/metrics.py`
implements quadratic weighted kappa, `grade_agreement`, and
`stratified_grade_agreement`, but `evaluation/reporting.py` never calls them,
so the preregistered grading endpoint is unimplemented.

**6. `froc_at_fixed_fp_per_image` is quadratic.** It re-runs the full match at
every distinct score threshold. It works; it is just slow. Rewrite as a single
sorted sweep if it becomes a problem. Not urgent.

**7. `global_encoder_id` is a single-valued `Literal`.** The build plan's
headline experiment — owned encoder versus pinned DINOv2 — cannot run until
that is threaded through `training/config.py` and `_build_model`.

**8. No augmentation in training.** At n=149 with a randomly initialised
detector this is likely the largest accuracy lever, whenever training resumes.

## Things that look wrong and are not

**The `/api` prefix normalisation** in `api/app.py` looks like dead code. It is
what lets one frontend build work in dev (Vite proxy strips the prefix), behind
nginx, and in the single container (no proxy, so the API accepts both). Remove
it and every browser call 404s in the container deployment.

**`proxy_read_timeout 180s`** in `deploy/web.nginx.conf` looks excessive.
Analysis is one long request, not a stream. It used to be 60 s and
full-resolution captures exceeded it, returning 504s that read to the clinician
as "the app is broken". Current runtime is ~5 s median, so this is headroom.

**`_binary_dilate` uses two 1-D passes**, not one square kernel. A square
structuring element is separable under max, so this is exactly equivalent and
35–56× faster at the radii used. It took the detector from 71 s to 8 s on the
worst image. `tests/analysis/test_morphology_ops.py` asserts bit-equality
against the naive version — keep that test.

**The dark-structure removal dilates by 8 px** and looks over-aggressive.
Exempting lesion-sized dark specks was tried, on the theory that a blackhead is
exactly such a speck; it made things worse, because the specks that survived
were overwhelmingly hair, and findings rose on every bearded capture.

**The sensitivity slider** makes two reports non-comparable, which is a real
objection. It exists because there is no ground truth, so *any* fixed operating
point is equally arbitrary — fixing it silently would not make it correct. It
is recorded per analysis as `detection_sensitivity`. Retire it once ground
truth exists and the operating point can be chosen from data.

## Constraints that are not negotiable without a decision

- **No patient images, weights, or arrays in the repository.**
  `tools/verify_clean_room.py` fails the build on `.jpg`, `.png`, `.onnx`,
  `.pt`, `.pth` and friends. Patient data lives in a governed store outside the
  tree.
- **Locked-test and protected-challenge cases must not be used for tuning.**
  `governance/frozen_splits.v1.json` assigns every case a role;
  `governance/protected_challenge_images.v1.json` pins 44 images that are never
  trainable. Any measurement script must exclude them by reading the manifest,
  not by convention.
- **No accuracy or confidence figure in the UI.** None has been measured. Any
  number displayed would be invented.
- **`DERMAMAP_CLINIC_STORE_PATH` turns a stateless analyser into a system
  holding patient names.** That brings DPDP Act 2023 obligations: lawful basis,
  retention limits, deletion on request, breach notification. Leave it unset
  for demos. `DELETE /v1/clinic/patients/{id}` is the erasure cascade — do not
  remove it.

## Reproducing the measurements

The sweep scripts are not in the repository (they read patient images). To
rebuild one: iterate the governed archive, skip every case whose role in
`frozen_splits.v1.json` is `locked_test`, call `detect_lesions`, and record
counts, `mask_frac`, `face_width_px`, `focus_laplacian_variance` and timing.
Render overlays and look at them — every real defect found in this codebase was
found by looking at overlays, not by reading numbers.

## Suggested order of work

1. Get ~30 images marked by the clinician. Everything else is guesswork first.
2. Compute precision and recall against those marks. That number decides
   whether the rest of this roadmap points the right way.
3. Wire the review pool to an actual training run (problem 2).
4. Multi-view fusion (problem 3).
5. Then the training-side items (7, 8) if the numbers justify a trained model.
