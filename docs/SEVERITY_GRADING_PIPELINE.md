# Model A — case-level severity grading

The first shippable model. Grading is a five-class ordinal problem over whole
faces; ~150 training patients with a pretrained backbone is a workable regime,
whereas lesion detection on 40 locked-test patients would produce confidence
intervals too wide to mean anything.

## Pipeline

```bash
# 1. Extract frozen encoder embeddings for admitted cases (train + validation).
#    Locked test is refused outright.
python -m dermamap_acnefusion.training.grading_cli embed \
  --archive-root <governed-store>/customer_archive_229 \
  --inventory    <governed-store>/derived/cohort_inventory.v1.csv \
  --splits       governance/frozen_splits.v1.json \
  --output       <governed-store>/derived/grading_embeddings.dinov2.pt \
  --encoder dinov2_vitb14_pinned \
  --encoder-checkpoint        <governed-store>/model_sources/dinov2/dinov2_vitb14_pretrain.pth \
  --encoder-checkpoint-sha256 0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73

# 2. Train the ordinal grading model against clinician grades.
python -m dermamap_acnefusion.training.grading_cli train \
  --embeddings <governed-store>/derived/grading_embeddings.dinov2.pt \
  --inventory  <governed-store>/derived/cohort_inventory.v1.csv \
  --splits     governance/frozen_splits.v1.json \
  --grades     <governed-store>/derived/grades_derm_a.csv \
  --output-dir <governed-store>/derived/grading_runs \
  --run-id     iga-v1 --purpose model_development
```

Separating the two stages matters: embedding 567 images is the expensive step
and only needs redoing when the encoder or preprocessing changes, while
training runs in seconds and gets iterated on.

## Architecture

**Encoder.** DINOv2 ViT-B/14, Apache 2.0, loaded from a local file whose
SHA-256 must match the pinned registration in
`governance/source_registry.v1.json`. The adapter performs no downloads; a hash
mismatch fails closed. An owned randomly-initialised conv encoder is available
under the same interface for ablation.

Note the expected domain gap: DINOv2 is pretrained on general web imagery, not
arm's-length phone selfies of faces with fifty lesions. Verified on this
cohort, its features still separate patients cleanly (same-case view similarity
0.88 vs different-case 0.66), but pretrained features do not arrive knowing
acne morphology at this working distance. Ablate against the owned encoder
before assuming the foundation model helps.

**Multi-view pooling.** Three fixed role slots (frontal, oblique_a, oblique_b)
with a presence mask. Learned attention over role-keyed embeddings pools them
into one case embedding; absent views receive exactly zero attention. Training
applies view dropout to the obliques (never the frontal), so the model degrades
gracefully when only a frontal photograph is supplied.

**Ordinal heads.** CORAL cumulative-link, not softmax. One shared score plus
`K-1` ordered threshold biases models `P(grade > k)`, which is rank-consistent
by construction. Prediction counts crossed thresholds rather than taking an
argmax, and the loss is cumulative binary cross-entropy — so predicting 0 when
the truth is 4 costs strictly more than predicting 3. That property is the
entire reason not to use a plain classifier here.

**Multi-task.** IGA (5-way ordinal), PIH burden (4-way ordinal), predominant
morphology (4-way softmax), scar presence (binary). At this sample size the
auxiliary heads act as a strong regulariser, and PIH burden is a headline
clinical output in its own right.

## Model selection

Five-fold patient-grouped cross-validation over the training split. The
validation split is deliberately **not** used for selection — it is reserved
for calibration and operating-point freezing.

Cross-validation numbers land in the run receipt under `cross_validation`,
alongside an explicit statement that they exist for model selection only and
are not a clinical accuracy claim. Only the frozen locked-test evaluation can
support a claim.

## Refusals

The trainer fails closed rather than producing a quietly-wrong model:

- a grade sheet naming any locked-test case is rejected before training;
- existing run artifacts are never overwritten;
- cases where graders disagree without adjudication are excluded and reported
  by case id, never averaged into a fictional consensus;
- not-assessable cases never become training grades;
- a non-finite loss aborts the run.

## Evaluation

Preregistered in `configs/evaluation/frozen.json` under `grading`, before the
locked test is opened:

> **Primary measure** — within-one-IGA agreement against the adjudicated
> clinician grade, at the patient level, on the locked test set, with a
> patient-bootstrapped 95% confidence interval, reported alongside
> quadratic-weighted Cohen's kappa, exact agreement, and the confusion matrix.

Acceptance threshold: 0.85 on the point estimate.

Per-tone-band results are reported with minimum-n suppression: a band with
fewer than the preregistered minimum number of cases reports *suppressed*
rather than a meaningless number. Inter-rater kappa on the double-graded
subset is reported as the ceiling — no model can honestly claim to beat the
agreement between two dermatologists.

### Caveat on tone-stratified reporting

Skin tone is not yet reliably measurable on this cohort. See
`docs/SKIN_TONE_MEASUREMENT.md`. Until capture conditions improve, tone-band
slices should be gated on the per-case `tone_confidence` flag, and any claim of
validation across Fitzpatrick IV–VI remains unsupported.
