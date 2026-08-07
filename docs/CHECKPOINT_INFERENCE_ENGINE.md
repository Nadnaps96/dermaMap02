# Receipt-bound checkpoint inference

The local checkpoint engine is implemented in
`dermamap_acnefusion.inference.checkpoint_engine`. It is not constructed from a
model name or a remote registry. It can be constructed only from a
`ValidatedRelease`, and every artifact it consumes is re-hashed at point of
use.

The normal API remains importable without PyTorch. The engine import is lazy
and is attempted only after the package, approval role, and operator
`analysis_requested` gate have passed. A deployment that mounts an approved
model package must install the model extra:

```bash
python -m pip install -e '.[model]'
```

No runtime download path exists. The only registered architecture is
`dermamap.hybrid-conv-global-roi.v2`, whose complete state dictionary must be
present in the receipt-bound `model_weights` artifact.

## Required executable artifacts

All ten artifacts in `ReleaseReceipt` remain mandatory. The inference engine
parses the following eight artifacts using strict, extra-forbidden contracts.
The remaining source and dependency artifacts are still checksum-bound by the
release validator.

| Artifact | Required schema | Purpose |
|---|---|---|
| `ontology` | `dermamap.acne-ontology.v2` | Runtime ontology version and fingerprint |
| `source_lineage` | `dermamap.training-lineage-binding.v1` | Completed training-run identity and challenge-exclusion attestation |
| `preprocessing` | `dermamap.hybrid-preprocessing.v1` | Global resize, complete tiling, and resource envelope |
| `model_weights` | `dermamap.hybrid-checkpoint.v1` metadata plus `state_dict` | Trained architecture identity and strict tensors |
| `postprocessing` | `dermamap.hybrid-postprocessing.v2` | Supervised ROI threshold, proposal threshold, local maxima, radii, NMS, state thresholds, and emitted states |
| `calibration` | `dermamap.hybrid-calibration.v1` | Validation-fitted temperatures and bias vectors |
| `abstention_policy` | `dermamap.hybrid-abstention.v1` | Resolution, OOD, quality, and candidate-variance thresholds |
| `frozen_evaluation` | `dermamap.frozen-evaluation-binding.v1` | Exact weights hash, frozen operating point, and approval evidence reference |

### Ontology

The ontology object has exactly:

- `schema_version`;
- `ontology_version`; and
- `ontology_fingerprint`.

Both identities must match the installed public evidence contract.

### Source lineage

The lineage object has exactly:

- `schema_version`;
- `training_status`, which must be `completed`;
- `training_run_id`;
- `training_run_receipt_sha256`; and
- `protected_challenge_used_for_training`, which must be `false`.

The run ID and receipt digest must match the checkpoint metadata. This is an
operational attestation; governance must still verify its signer and upstream
data receipts.

### Preprocessing

The preprocessing object has exactly:

- fixed sRGB, zero-to-one scaling, and EXIF-orientation semantics;
- `global_side_px`, divisible by 16, for a bilinear letterboxed global view;
- `tile_side_px`, divisible by 16;
- `tile_overlap_px`, smaller than the tile side; and
- `max_tiles`.

The engine calls the same bounded `decode_image_bytes` function used by API
preflight. It then uniformly upsamples only when an image is smaller than one
tile, covers the entire working image with overlapping tiles, and records every
source-normalized tile box. Original source dimensions remain available to the
independent abstention policy; upsampling never changes the observed-resolution
claim.

### Checkpoint

The weights artifact is loaded with the PyTorch weights-only loader on CPU. Its
top-level object must contain exactly `metadata` and `state_dict`.

Metadata has exactly:

- `schema_version`;
- `model_contract`;
- ontology version and fingerprint;
- `training_status`, which must be `trained`;
- training-run ID and receipt digest;
- exact parameter count; and
- an architecture object.

The architecture object fixes the registered architecture ID, declares that
runtime downloads are false, and specifies global, native, fusion, candidate,
and uncertainty channel counts. The engine constructs that architecture
locally, verifies the parameter count, rejects non-finite or non-dense tensors,
and loads with `strict=True`. Missing, extra, or shape-incompatible state
entries keep the runtime disabled.

### Postprocessing and calibration

The postprocessing object fixes:

- the assessable-skin ROI score threshold;
- calibrated proposal threshold;
- odd local-maximum kernel;
- minimum and maximum feature-space radii;
- per-tile and pre-NMS candidate limits;
- source-space IoU threshold;
- maximum findings;
- minimum state, subtype, and combined finding scores; and
- the explicit set of states allowed in the evidence response.

Calibration fixes proposal, state, subtype, visible deep-suspicion, OOD, and
quality temperatures, plus the state and quality bias vectors. Vector lengths
must match the compiled ontology order.

The ROI is a separate stride-4 learned head. Runtime signal policy v2 binds its
cell-centre-nearest target geometry, masked BCE loss, and observed positive and
negative supervision counts. Engine construction fails if the explicit
`assessable_skin_roi` task or either supervision class is absent. During
inference, sigmoid ROI scores are compared with the frozen postprocessing
threshold; disallowed cells are removed before local-max pooling, per-tile
proposal limits, decoding, and NMS. No face-landmark or frontal-view heuristic
is used.

### Abstention

The abstention object fixes:

- minimum original short side;
- maximum calibrated image OOD score;
- one quality threshold for every uncertainty reason;
- maximum selected-state candidate log variance; and
- `abstain_when_no_candidates`, which is locked to `true`.

An image-level quality failure produces zero findings and stable reason codes.
A high candidate variance changes that candidate to `uncertain`; it does not
invent a subtype.

### Frozen evaluation

The frozen-evaluation binding has exactly:

- `schema_version`;
- `model_weights_sha256`;
- `training_run_receipt_sha256`;
- `operating_point_status`, which must be `frozen`;
- `release_recommendation`, which must be
  `approved_for_visible_evidence_evaluation`;
- `evidence_reference`; and
- `clinical_accuracy_established`, which remains `false`.

The weights hash must match the artifact receipt. The training receipt must
match both checkpoint and lineage, and the evidence reference must match the
release approval. This prevents an architecture-only, partially loaded, or
different checkpoint from becoming ready through an environment flag.

## Inference sequence

1. Validate the package, approval, requested role, and operator policy.
2. Re-verify and parse all executable artifacts.
3. Construct the registered architecture and strictly load the complete state.
4. Decode with the shared safe image intake.
5. Build the global view and complete overlapping tile set.
6. Run the ROI and proposal heads in a proposal-only pass.
7. Gate proposal cells with the frozen supervised-ROI threshold, then decode
   calibrated local maxima and apply deterministic source-space NMS.
8. Run the state, conditional subtype, visible-attribute, and uncertainty heads
   at the retained sites.
9. Apply state-to-subtype gating, candidate uncertainty, and whole-image
   abstention.
10. Validate JSON-safe evidence inside the exact release envelope and then
    against the public finding schema.

Boxes use normalized source-image coordinates. Scores are bounded model scores,
not clinical probabilities. The engine has no treatment output and no physical
depth output.

The gate is not release evidence by itself. A releasable threshold still needs
validation-only ROI Dice/IoU, ground-truth lesion-centre retention, emitted
proposals outside gold ROI, all-zero/all-one collapse checks, and subgroup/view
breakdowns. Candidate classification at predicted maxima remains a separate
scientific validation requirement.
