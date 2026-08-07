# End-to-end runbook

This runbook separates commands that are safe today from the governed actions
that require admitted data or an independently approved release.

## 1. Current expected outcome

| Layer | Available now | Expected default result |
|---|---|---|
| Browser | Upload, local preview, capture details | Works |
| `POST /v1/preflight` | Safe decode and non-diagnostic metadata | Works for accepted static images |
| `GET /v1/model` | Runtime/release status | `release_not_configured` |
| `POST /v1/analyze` | Fail-closed evidence boundary | Structured `503`; zero findings |
| Training fixture | One non-human deterministic software proof | Writes non-release artifacts outside the repository |
| Real model training | Governed CLI | Refuses without an issued admitted manifest |
| Evaluation template | Config validation | Reports `not_ready`; report generation remains off |
| Release validation | Read-only CLI | Available for a supplied package; does not approve it |

There is no trained model or supported accuracy claim in this repository.

## 2. Prerequisites

- Python 3.12
- Node.js/npm compatible with `apps/web/package-lock.json`
- Docker with Compose v2 for the container workflow
- enough local space for the optional pinned PyTorch model extra

Install:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev,model]"
npm --prefix apps/web install
```

The base API can be installed without PyTorch:

```bash
pip install -e ".[dev]"
```

The model extra is required only to execute the checkpoint engine.

## 3. Verify the repository

```bash
make verify
```

This runs:

1. the clean-room contamination scan;
2. Ruff lint and format checks;
3. the full Python software suite;
4. web type checking;
5. web component tests; and
6. a production web build.

Tests use synthetic/in-memory fixtures. Passing them is not clinical
performance evidence.

## 4. Run locally

Terminal one:

```bash
make api
```

Terminal two:

```bash
make web
```

Open:

- `http://127.0.0.1:5173`
- `http://127.0.0.1:8000/docs`
- `http://127.0.0.1:8000/v1/model`

Safe API checks:

```bash
curl --fail http://127.0.0.1:8000/health
curl --fail http://127.0.0.1:8000/v1/model
curl -F image=@/absolute/path/to/static-image.jpg \
  http://127.0.0.1:8000/v1/preflight
```

Do not treat preflight acceptance as acne detection. It only proves the file
passed the intake envelope.

## 5. Run the default containers

Validate and start the fail-closed stack:

```bash
docker compose config --quiet
docker compose build
docker compose up -d
```

Open `http://127.0.0.1:8080`.

Checks:

```bash
curl --fail http://127.0.0.1:8080/healthz
curl --fail http://127.0.0.1:8080/api/v1/model
```

The base API image installs no model runtime. Both services use read-only root
filesystems and bounded temporary storage. Nginx keeps uploads same-origin and
forwards `/api/` to the internal API.

Stop the stack:

```bash
docker compose down
```

## 6. Prove the training software without patient data

Generate a unique destination outside the repository:

```bash
make training-fixture \
  FIXTURE_OUTPUT=/tmp/dermamap-acnefusion-fixture-001
```

Equivalent direct command:

```bash
.venv/bin/python -m dermamap_acnefusion.training.cli fixture \
  --output /tmp/dermamap-acnefusion-fixture-001 \
  --protected-registry governance/protected_challenge_images.v1.json \
  --execute
```

The fixture is an abstract non-human raster. It proves admission checks,
forward/backward execution, deterministic artifact writing, and receipt
binding. It says nothing about acne accuracy.

The command refuses to overwrite existing output. Use a new destination for a
new proof.

## 7. Admit real data before training

Do not copy a dataset into `data/` and call the trainer. Follow
`docs/DATA_ADMISSION_WORKFLOW.md`:

1. quarantine the source read-only;
2. record rights, privacy, consent, provenance, and permitted-use decisions;
3. inventory exact files and canonical identities;
4. group by patient/source identity;
5. audit exact, near, screenshot, crop, and transformed duplicates;
6. block all protected challenge identities and likely transformed copies;
7. freeze patient-disjoint train, validation, and locked-test roles;
8. annotate under the versioned ontology with assessability and scope;
9. audit/adjudicate the labels; and
10. issue immutable admitted manifests for only the permitted operations.

At present, no candidate source in `governance/source_registry.v1.json` is
approved for production training.

## 8. Validate and train an admitted run

`configs/training/a0_localizer.json` is a non-ready planning sentinel, not an
executable `TrainingRunConfig`. A governed operator must issue a full run JSON
that binds admitted manifests and new output paths.

Validate every asset and join without training:

```bash
dermamap-train validate --config /secure/configs/run.json
```

Train:

```bash
dermamap-train train --config /secure/configs/run.json
```

Equivalent module commands use:

```bash
.venv/bin/python -m dermamap_acnefusion.training.cli ...
```

The outputs are:

1. weights-only-loadable candidate checkpoint;
2. deterministic resumable training state; and
3. immutable canonical training receipt.

All output paths must be new and distinct. The receipt declares
`release_eligible: false` and `clinical_accuracy_established: false`.

For deterministic resume, issue a new compatible config with a larger target
epoch, the previous training-state path, its receipt-bound SHA-256, and three
new output paths. See `docs/GOVERNED_TRAINING_EXECUTION.md`.

## 9. Enforce the training/runtime capability boundary

Before evaluation, inventory every tensor that influences public evidence:

- proposal centres and any decoded geometry;
- finding state and state-conditional subtype;
- region or visible-attribute output;
- image quality and OOD evidence;
- candidate variance/uncertainty; and
- any parent/foundation representation.

For each enabled signal, retain its source task, supervision mask, loss,
validation metric, calibration transform, and release capability receipt.
Anything lacking legitimate supervision and independent evaluation must be
frozen out or disabled. A random, merely executable, or machine-pseudo-labelled
head cannot affect customer results.

The current baseline enforces this rule as follows:

- training and runtime preprocessing share the checkpoint-bound
  `PreprocessingConfig`;
- proposal centres are learned, but geometry uses a fixed feature-cell centre
  and minimum radius;
- learned offsets, radii, rotation, neural image OOD/quality, candidate
  variance, deep-lesion attributes, and scar-region mapping are disabled;
- subtype evidence is emitted only when its exact task has valid training
  supervision, and active subtype also requires the release capability; and
- engine loading rejects missing lesion-location/state supervision, mismatched
  preprocessing, and unsupported visible-attribute or scar-region
  capabilities.

This policy prevents random heads from leaking into the UI. It does not solve
the remaining modelling work: the current proposal loss is centre-only BCE
without Gaussian/focal target balancing, geometry is fixed, learned
OOD/quality/uncertainty is absent, and class coverage/performance is unknown.

## 10. Validate evaluation policy

```bash
make evaluation-config
```

Equivalent direct command:

```bash
.venv/bin/python -m dermamap_acnefusion.evaluation.cli validate-config \
  --config configs/evaluation/frozen.json
```

The checked-in config intentionally reports `not_ready`.

Authorise calibration access before opening case records:

```bash
.venv/bin/python -m dermamap_acnefusion.evaluation.cli \
  authorize-calibration \
  --dataset-manifest /governed/input/validation-manifest.json
```

Only a production-approved, patient-grouped validation manifest that permits
calibration is accepted.

## 11. Generate a frozen quantitative report

After weights, preprocessing, postprocessing, thresholds, calibration,
abstention, ontology, and source-manifest receipts are frozen:

```bash
.venv/bin/python -m dermamap_acnefusion.evaluation.cli report \
  --config /governed/frozen-evaluation.json \
  --role locked-test \
  --dataset-manifest /governed/input/locked-test-manifest.json \
  --cases-jsonl /governed/input/evaluation-cases.jsonl \
  --model-release-id candidate-release-id \
  --run-id locked-run-id \
  --generated-at-utc 2026-07-24T00:00:00Z \
  --output-dir /governed/output/locked-run-id
```

Use `--role validation` only with the validation-role manifest. Challenge,
train, quarantine, and research roles are rejected. Manifest authorisation
occurs before case records are opened.

The report software calculates localisation, count, state/subtype,
calibration, risk/coverage, patient-bootstrap, and configured subgroup
evidence. It does not approve the model. Independent review must issue the
separate frozen-evaluation binding.

## 12. Validate a candidate release

```bash
make release-validate RELEASE_DIR=/absolute/path/to/release-package
```

Equivalent:

```bash
dermamap-validate-release /absolute/path/to/release-package
```

Exit status:

| Code | Meaning |
|---|---|
| `0` | Receipt schema, declared files, lengths, and hashes are internally valid |
| `2` | Expected package validation refusal |
| `3` | Unexpected validator failure, reported without internal details |

Read the emitted `approval_decision` and `permitted_roles`. Status `0` does not
mean approved, accurate, or deployable. The CLI does not deserialize tensors,
execute inference, assemble a package, or grant approval.

## 13. Start a governed model runtime

Only after a complete package is independently approved:

```bash
export DERMAMAP_RELEASE_HOST_PATH=/absolute/path/to/release-package

docker compose \
  -f compose.yaml \
  -f deploy/compose.model-release.example.yaml \
  config --quiet

docker compose \
  -f compose.yaml \
  -f deploy/compose.model-release.example.yaml \
  up --build -d
```

The overlay:

- builds the API with `DERMAMAP_INSTALL_MODEL_RUNTIME=true`;
- mounts the host release at `/run/dermamap-release` read-only;
- sets `DERMAMAP_APPROVED_MODEL_PACKAGE` to that path; and
- requests analysis.

It does **not** bypass:

- release receipt and artifact checks;
- approval decision and permitted runtime role;
- exact model/checkpoint architecture and parameter checks;
- weights, training-receipt, lineage, and frozen-evaluation cross-binding;
- calibration, postprocessing, and abstention contracts; or
- exact engine-to-receipt identity.

Check readiness:

```bash
curl --fail http://127.0.0.1:8080/api/v1/model
```

Only `status_code: ready` with `analysis_enabled: true` means the runtime will
accept analysis. A release can be checksum-valid yet rejected, wrong-role,
disabled, or engine-incompatible.

## 14. Analysis state machine

```text
image selected
  -> local preview
  -> server preflight
     -> intake rejected: show capture/file error, no findings
     -> accepted: check release
        -> release unavailable: structured unavailable, no findings
        -> release ready: safe decode + release preprocessing
           -> image policy abstains: abstained, no findings
           -> inference evidence: strict public-schema validation
              -> invalid evidence: reject, no findings
              -> valid evidence: render normalised locations and details
```

No candidates is not automatically clear skin. The frozen abstention policy
must define the behavior.

## 15. Troubleshooting

| Status / symptom | Meaning | Action |
|---|---|---|
| `release_not_configured` | Default safe state | Mount a complete package only when approved |
| `analysis_disabled_by_policy` | Valid package may exist, operator has not requested analysis | Confirm the intended environment and approval scope |
| `release_rejected` / `role_not_approved` | Governance gate | Do not bypass; obtain a new independent decision |
| package digest/size/path error | Immutable package changed or is malformed | Rebuild through the governed release process |
| `engine_load_failed` | Executable artifact/checkpoint contract failed | Inspect safe logs and compare exact receipts; never loosen strict load |
| `engine_receipt_mismatch` | Engine was constructed from another receipt | Reconstruct from the validated mounted package |
| preflight works, analyze is `503` | Expected without a ready release | This is not a frontend defect |
| overlay absent after abstention | Expected | Do not convert abstention to “no acne” |
| low-quality input accepted by preflight | Preflight is an intake check, not a release quality decision | The frozen runtime policy may still abstain |

## 16. Clinic-release checklist

Before calling the product ready for a clinic trial, confirm:

- [ ] documented authority for every image and derivative-model use;
- [ ] patient-disjoint roles and duplicate audit;
- [ ] reviewed lesion locations, finding states, types, and assessability;
- [ ] emitted-capability supervision and ablation audit;
- [ ] calibration and operating point frozen on validation only;
- [ ] independent locked-test report with confidence intervals and Indian
      subgroup results;
- [ ] immutable approved package and organisation-controlled signature;
- [ ] privacy, retention, access control, monitoring, rollback, and incident
      procedures;
- [ ] prospective dermatologist workflow protocol;
- [ ] no diagnosis, prescription, or physical-depth claim in API or UI.

Only after all model-development choices are frozen may the protected 44-image
cohort be used in the separately controlled qualitative challenge. Its results
must not feed back into the release.
