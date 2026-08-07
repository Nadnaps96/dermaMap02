# DermaMap India-AcneFusion Clean Room

DermaMap is a clean-room, fail-closed platform for localising and describing
visible acne evidence in ordinary face photographs. The repository now contains
the governed data contracts, an owned hybrid PyTorch architecture, deterministic
training and evaluation tooling, a receipt-bound checkpoint engine, a FastAPI
service, a responsive React application, and container deployment files.

It does **not** yet contain a trained customer model, an approved release
package, or evidence supporting an accuracy claim. The customer website can
safely inspect uploads, but analysis remains unavailable until an independently
evaluated release passes every runtime gate. Random weights, heuristics, and
language-model guesses are never presented as findings.


> **Picking this up as a developer?** Start with [HANDOFF.md](HANDOFF.md) for the real state of the system, the known defects, and the constraints that are not obvious from the code. [DEPLOYMENT.md](DEPLOYMENT.md) covers standing it up.

## Honest readiness snapshot

| Area | What is implemented | What is still required |
|---|---|---|
| Image intake | Bounded JPEG, PNG, and WebP decoding; content sniffing; EXIF orientation; static-image, byte, dimension, and pixel guards | Clinic capture validation on the intended devices |
| Data governance | Immutable manifests, patient-role rules, source-aware label availability, duplicate/protected-identity checks | Legally admitted, patient-grouped, lesion-annotated training, validation, and locked-test data |
| Model | Executable global-context plus native-tile fusion architecture and strict tensor contracts | Current safe baseline uses fixed proposal geometry and disables untrained attribute/uncertainty/region signals; performance ablations remain |
| Training | Deterministic governed runner, shared runtime preprocessing, partial-label masking, safe resume, checkpoint and run receipts | Approved real training manifests and reviewed lesion-level labels |
| Evaluation | FROC, count, state/subtype, calibration, selective-risk, bootstrap, and subgroup report software | Frozen operating point and independent evaluation on adjudicated patient-disjoint data |
| Release/runtime | Ten-artifact checksum validation, approval/role gates, strict weights-only checkpoint loading, preprocessing, decoding, NMS, calibration, and abstention contracts | A complete approved package whose weights, receipts, policies, and evaluation binding agree |
| API and web | Preflight, model status, fail-closed analysis, strict public evidence schema, responsive overlays and evidence details | Customer-visible findings are intentionally off until the release above exists |
| Clinical claims | None | Prospective clinic validation and the applicable medical-device, privacy, and security work |

Software completion is not clinical validation.

## Protected challenge boundary

The 44 customer-supplied WhatsApp images are a protected challenge cohort.
Only their identity hashes are registered here. Their pixels, previous
predictions, and manually inferred pseudo-labels are excluded from:

- training, self-supervision, distillation, and hard-negative mining;
- architecture, prompt, augmentation, epoch, or threshold selection;
- calibration and model selection; and
- quantitative scoring without independent adjudicated truth.

The only supplied cohort-level fact is that the images contain acne. That does
not provide lesion boxes, types, active-versus-resolving state, count, scars,
post-inflammatory change, severity, or depth labels.

## Output boundary

The public evidence taxonomy separates:

1. active acne;
2. resolving lesions;
3. post-inflammatory change;
4. scars;
5. mimic or non-acne candidates; and
6. uncertain candidates.

Subtype and visible-attribute evidence is conditional on the parent finding
state. Scores are model evidence scores, not diagnoses or automatically
calibrated clinical probabilities.

An ordinary monocular RGB photograph cannot measure physical lesion depth.
`physical_depth_mm` is therefore always `null`. The platform does not prescribe
medicines, creams, procedures, or treatment plans.

The current checkpoint contract permits only signals supported by its training
receipt. It uses learned proposal centres, finding state, and explicitly
supervised conditional subtypes. Proposal geometry is a fixed feature-cell
centre with minimum radius; learned offsets/radii/rotation, neural OOD/quality,
candidate variance, deep-lesion attributes, and scar-region mapping are
disabled. This is a safe baseline restriction, not a performance claim.

## Repository map

```text
apps/api/                         API operating notes
apps/web/                         React/Vite customer application
configs/                          non-ready training/evaluation/runtime templates
deploy/                           API/web images, nginx, release compose overlay
docs/                             architecture, governance, training, evaluation
governance/                       protected identities and source decisions
src/dermamap_acnefusion/
  api/                            FastAPI routes and settings
  contracts/                      visible-evidence annotation ontology
  data/                           admitted manifest and dataset loading
  models/                         owned hybrid model and tensor contracts
  training/                       governed training runner
  evaluation/                     frozen evaluation/reporting tools
  inference/                      intake, preprocessing, decoding, checkpoint engine
  releases/                       release schema, validator, CLI, runtime gate
tests/                            software and policy tests using synthetic fixtures
tools/                            clean-room contamination scanner
```

The exact component and artifact flow is in
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md). Current completion and blockers
are in [`STATUS.md`](STATUS.md).

## Local development

Python 3.12 is required.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,model]"
npm --prefix apps/web install
make verify
```

Run the API and web app in separate terminals:

```bash
make api
make web
```

Open:

- web app: `http://127.0.0.1:5173`
- API docs: `http://127.0.0.1:8000/docs`
- runtime status: `http://127.0.0.1:8000/v1/model`

The expected default result is `release_not_configured`, not an acne
prediction.

## Safe executable workflows

Run the synthetic non-human training proof outside the repository:

```bash
make training-fixture \
  FIXTURE_OUTPUT=/tmp/dermamap-acnefusion-fixture-001
```

Validate the checked-in, intentionally non-ready evaluation template:

```bash
make evaluation-config
```

Validate the integrity of an immutable release package without loading tensors:

```bash
make release-validate RELEASE_DIR=/absolute/path/to/release-package
```

These commands establish software behavior only. A fixture checkpoint and a
checksum-valid package are not approved models.

## Containers

The default deployment runs the same-origin website with analysis disabled:

```bash
docker compose build
docker compose up -d
```

Open `http://127.0.0.1:8080`.

Only for a complete governed release, build the optional PyTorch runtime and
mount the package read-only:

```bash
export DERMAMAP_RELEASE_HOST_PATH=/absolute/path/to/release-package
docker compose \
  -f compose.yaml \
  -f deploy/compose.model-release.example.yaml \
  up --build -d
```

The overlay requests analysis but cannot bypass receipt hashes, approval,
permitted role, frozen-evaluation, capability, or engine-binding checks.

## Read next

- [`docs/END_TO_END_RUNBOOK.md`](docs/END_TO_END_RUNBOOK.md) — concrete commands
  from source admission through deployment
- [`docs/GOVERNED_TRAINING_EXECUTION.md`](docs/GOVERNED_TRAINING_EXECUTION.md) —
  training inputs, masks, resume, and receipts
- [`docs/EVALUATION_AND_CALIBRATION.md`](docs/EVALUATION_AND_CALIBRATION.md) —
  evaluation roles and metric contract
- [`docs/CHECKPOINT_INFERENCE_ENGINE.md`](docs/CHECKPOINT_INFERENCE_ENGINE.md) —
  exact model-loading and inference gates
- [`docs/RUNTIME_RELEASE.md`](docs/RUNTIME_RELEASE.md) — package validation and
  activation boundary
- [`docs/SOURCE_ADMISSION_STATUS.md`](docs/SOURCE_ADMISSION_STATUS.md) — why no
  external dataset or foundation checkpoint is currently admitted
