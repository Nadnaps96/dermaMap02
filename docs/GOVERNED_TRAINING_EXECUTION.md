# Governed training execution

This layer turns the untrained owned hybrid architecture into a reproducible
training candidate without weakening the data boundary. It does not admit any
of the customer challenge images, download a model, or establish acne
performance.

## Execution boundary

```text
admitted training manifest
  ├─ SHA-256 → canonical asset index → relative image paths only
  ├─ SHA-256 → canonical annotation JSONL
  ├─ SHA-256 → rights decision
  ├─ SHA-256 → admission decision
  └─ ontology + annotation schema identity
                │
                ▼
protected-identity deny check
patient-role and duplicate check
per-read encoded and canonical-pixel check
source-aware supervision masks
                │
                ▼
shared `prepare_hybrid_input` preprocessing
global letterbox + deterministic overlapping native tiles
source-to-tile coordinate transform
                │
                ▼
HybridAcneFusion + owned_conv_random_init
deterministic CPU optimizer
                │
                ├─ weights-only-loadable trained checkpoint
                ├─ resumable training state
                └─ canonical immutable run receipt
```

Images cannot be supplied directly to the trainer. Every image path must be a
canonical relative path in the exact asset index bound by an
`AdmittedTrainingManifest`. The annotation record must bind the same asset
hashes, source revision, rights decision, patient group, and asset-index hash.
The loader rehashes encoded bytes during admission and again on every sample
read. It also hashes oriented RGB8 pixels with the documented
`dermamap.canonical-rgb8.v1` domain.

Train, validation, and other roles are checked before image decoding.
Patient-group identities cannot cross roles. Exact encoded or canonical-pixel
identities cannot occur in more than one configured dataset. Known protected
challenge hashes are denied independently of what a source manifest claims.

## Source-aware labels

The admitted manifest declares which of these tasks a source genuinely
provides:

- `assessable_skin_roi`
- `trusted_lesion_locations`
- `finding_state`
- `active_type`
- `post_inflammatory_type`
- `scar_type`
- `hard_negative_type`

Unavailable tasks are masked. They never become class zero. Exhaustive
annotations supervise eligible background; partial annotations supervise only
explicit locations; not-assessable annotations produce no clinical target.
State-specific subtype losses are valid only for matching labelled states.
The checkpoint declares a task runtime-supervised only when the run observed at
least one valid target for it. `trusted_lesion_locations` additionally requires
at least one positive proposal target, not merely eligible background.
`assessable_skin_roi` is never inferred from the mere presence of a mask: it
must be declared by the admitted source. Its dedicated stride-4 target samples
the source mask at feature-cell centres through the exact shared tile
transforms. Exhaustive ROI records supervise inside-mask positives and
outside-mask negatives; partial records supervise only inside-mask positives,
leaving outside cells unobserved. A checkpoint can declare the ROI runtime
signal only after the run records at least one valid positive and one valid
negative ROI cell.

When a labelled lesion falls inside overlapping tiles, it is a positive target
in every tile that contains it. This prevents the same lesion from becoming a
positive in one tile and eligible background in another.

## Training-serving contract

Training calls the same `prepare_hybrid_input` implementation used by
checkpoint inference. The exact preprocessing contract is embedded in
checkpoint metadata and the training receipt. Release loading fails closed
when the release preprocessing differs from the training-time contract.
Regression tests cover portrait, landscape and smaller-than-tile inputs,
including source-to-tile coordinate round trips.

Only outputs with demonstrated supervision are consumed at runtime. The
current checkpoint policy is deliberately bounded:

- proposal heatmaps are used, but each proposal is decoded at the fixed feature
  cell centre with the configured minimum radius;
- a dedicated learned assessable-skin ROI head gates proposal maxima before
  per-tile truncation and NMS; it is not the PI/scar region head;
- learned offsets, radii and rotation are ignored because this runner does not
  train them;
- finding-state and subtype heads are used only when the exact task had valid
  training targets; active-acne subtype output also requires the corresponding
  release capability;
- neural image OOD and quality heads are ignored; deterministic intake and
  minimum-resolution checks remain active;
- candidate variance, deep visible-lesion attributes and scar-region mapping
  are disabled.

Release loading rejects a checkpoint without observed location, state, and
positive-and-negative ROI supervision. The ROI score threshold is a required
checksum-bound `dermamap.hybrid-postprocessing.v2` field. It also rejects
capabilities for visible-attribute estimation or scar-region mapping, which
this runner does not supervise.

## Safe executable proof

The repository contains no fixture raster or weight file. The command below
generates an abstract 32 × 32 non-human image in a temporary directory, creates
a fully hash-bound fixture manifest and annotation, performs one optimizer
step, and writes all artifacts outside the repository:

```bash
.venv/bin/python -m dermamap_acnefusion.training.cli fixture \
  --output /tmp/dermamap-acnefusion-software-fixture \
  --protected-registry governance/protected_challenge_images.v1.json \
  --execute
```

For a previously issued admitted config:

```bash
.venv/bin/python -m dermamap_acnefusion.training.cli validate \
  --config /secure/configs/run.json

.venv/bin/python -m dermamap_acnefusion.training.cli train \
  --config /secure/configs/run.json
```

`validate` resolves and decodes every indexed image and verifies every join. It
does not train. `train` fails if any output already exists.

## Deterministic resume

`epochs` is the target total epoch count. To resume, issue a new config with:

- the same `run_id`, seed, datasets, protected registry, model, tasks, losses,
  optimizer settings, and image geometry;
- a larger `epochs` value;
- `resume_state` set to the prior training-state artifact;
- `resume_state_sha256` copied from its prior run receipt; and
- three new output paths.

Then run the same `train` command. The loader uses `torch.load` with
`weights_only=True`, verifies the run-compatibility, data and ontology
fingerprints, restores model and optimizer tensors plus Torch and sample-order
generator states, and continues from the next epoch. Tests require resumed and
uninterrupted CPU runs to produce bit-identical model tensors.

## Outputs

Each successful run writes three new artifacts:

1. `checkpoint_output`: a `torch.load(..., weights_only=True)`-loadable object
   containing exactly `metadata` and `state_dict`. `metadata` validates against
   `CheckpointMetadata`, attests `training_status: trained`, records parameter
   count, pins architecture `dermamap.hybrid-conv-global-roi.v2`, embeds the exact
   preprocessing contract, and records the fail-closed runtime signal policy.
2. `training_state_output`: a safe-loadable resumable state containing model
   and optimizer tensors, completed epoch, counters and RNG states.
3. `receipt_output`: canonical JSON containing config, ontology, annotation,
   data, protected-registry, model-state and training-state fingerprints; RNG
   provenance; supervision counts; and explicit non-release status.

The checkpoint file hash is intentionally not inside the training receipt:
the checkpoint metadata contains the receipt hash, so placing the checkpoint
hash back in that receipt would create an impossible circular digest. The
receipt instead binds the canonical state-dictionary hash, architecture,
parameter count, config, ontology and exact admitted source lineage. The
checkpoint artifact hash is returned by the CLI and is independently bound by
the release artifact receipt and frozen-evaluation binding.

The canonical receipt bytes are prepared first, their SHA-256 is embedded as
`training_run_receipt_sha256` in checkpoint metadata, and the receipt is
written last with read-only file permissions. At release packaging time,
`source_lineage.training_run_receipt_sha256` must be the SHA-256 of those exact
receipt bytes and must equal both checkpoint metadata and frozen-evaluation
bindings. The inference engine fails closed if the three values differ.

All three paths must be distinct and pre-existing artifacts are never
overwritten. A training receipt always says `release_eligible: false` and
`clinical_accuracy_established: false`; release requires the separate frozen
evaluation and signed release workflow.

## Exact current architecture

The only executable encoder is the owned randomly initialized convolutional
baseline. The training config identifies its initializer as
`owned_conv_random_init`; the deployable checkpoint uses the registered
runtime architecture identity:

`dermamap.hybrid-conv-global-roi.v2`

Receipts record `foundation_checkpoint: null` and
`runtime_downloads_used: false`. There is no DINOv2, dermatology foundation
model, VLM or downloaded checkpoint in this runner. A future offline foundation
adapter needs its own pinned architecture identifier, checkpoint receipt,
licence decision and tests before it can be selected.

Global-output, native-pyramid, fusion and candidate-hidden channels are
restricted to at least 8 so every emitted config is accepted by the registered
inference architecture. The uncertainty embedding follows the runtime
checkpoint contract (`>=1`).

## Current limitations

- No real dataset in the current source registry has an issued approved
  training manifest, so this layer currently proves software execution only.
- Training is deterministic CPU-only and processes one governed image at a
  time; distributed and GPU determinism are not claimed.
- The first executable objectives cover the assessable-skin search ROI,
  proposal centres, six finding states, and conditional subtype heads.
  Proposal localization is currently a centre-only binary cross-entropy
  objective; focal/Gaussian target shaping, learned geometry, OOD/quality,
  calibrated candidate uncertainty, region and visible-attribute objectives
  remain to be implemented.
- ROI supervision counts establish only that both classes reached the loss.
  Release threshold selection still requires validation-only ROI Dice/IoU,
  ground-truth lesion-centre retention (the primary safety recall), emitted
  proposals outside gold ROI, all-zero/all-one collapse checks, and subgroup
  and capture-view breakdowns. Those metrics are not implemented or established
  by the software fixture.
- The ROI gate narrows the search area. It does not solve the separate
  train/serve gap between candidate classifiers trained at annotated centres
  and classifiers served at predicted proposal maxima.
- The runtime therefore uses fixed proposal geometry and deterministic
  resolution checks, and suppresses every unsupported neural signal rather than
  exposing randomly initialized output.
- Observing one valid target makes a task structurally usable; it does not
  establish adequate per-class support, clinical performance or calibration.
- There is no stochastic augmentation in this baseline.
- Exact protected hashes do not detect arbitrary crops or transformed copies;
  admission still requires the documented similarity audit.
- A successful fixture loss is not lesion-detection accuracy, dermatologist
  agreement, calibration, robustness, or evidence for customer acceptance.
