# Evaluation and calibration software contract

This layer implements the metric plumbing for visible acne evidence. It does
not contain images, labels from the customer challenge set, model weights, or a
performance claim. Its report-generation test uses small synthetic records
constructed in memory.

## What is implemented

| Endpoint | Frozen behavior |
|---|---|
| Localization matching | Per-image greedy one-to-one matching in descending model-score order, with deterministic IoU and identifier tie breaks |
| Primary localization | Empirical FROC sensitivity at fixed false-positive-per-image caps; the best observed point under each cap is selected without interpolation |
| Duplicate proposals | An unmatched proposal overlapping an already matched reference above the IoU threshold is counted as a duplicate and a false positive |
| Count error | Signed distance to an adjudicated count interval; predictions inside the interval receive zero error |
| Finding state | Fixed-ontology confusion matrix, per-class precision/recall/F1, and macro F1 on assessable matched findings |
| Conditional subtype | Per-state confusion/F1 only when the reference subtype is assessable and the predicted state selected the same conditional head |
| Calibration | Fixed-bin reliability table, Brier score, expected calibration error, and maximum calibration error |
| Selective prediction | Risk at frozen coverage points, abstention rate, and risk on non-abstained assessable cases |
| Confidence intervals | Seeded percentile bootstrap that resamples complete patient groups rather than individual images |
| Artifacts | Deterministic JSON, Markdown, and SHA-256 digest manifest generated in memory |

Three score channels remain separate:

- `model_score` is evaluated against localization match outcome;
- `state_score` is evaluated against state correctness on matched,
  state-assessable findings; and
- `subtype_score` is evaluated only when the matched reference subtype is
  assessable and the predicted parent state selected that conditional head.

They are never averaged into a generic confidence number.

## Assessability rules

- Only exhaustively annotated images contribute to FROC, false-positive
  scoring, and lesion-count error.
- Partially annotated images may contribute a label only after a model proposal
  is matched to an assessable reference. Unmatched proposals on partial images
  are not silently treated as false positives.
- Not-assessable images contribute only to abstention accounting.
- Predictions removed by the frozen ignore-mask policy do not enter metrics.
- State and subtype labels have separate assessability gates.
- State and subtype results are explicitly conditional on successful
  localization; they are not end-to-end lesion recall.

## Frozen configuration boundary

`configs/evaluation/frozen.json` is a schema-valid template with status
`not_ready`. Report generation fails closed in this state. Moving it to
`frozen` requires:

1. an explicit operating score threshold;
2. one SHA-256 receipt for weights, preprocessing, postprocessing, thresholds,
   calibration, prompts, ontology, and source manifests;
3. exact ontology version and fingerprint binding;
4. fixed IoU, FROC caps, calibration bins, risk-coverage points, and
   patient-bootstrap seed and resample count.

The configuration fingerprint is derived from canonical JSON and is embedded
in every report.

`subgroup_fields` freezes the slice dimensions. Each evaluation case carries a
sorted tuple of governed non-identifying attributes. For values meeting
`minimum_subgroup_images`, the report repeats localization, FROC, matched
state/subtype classification, state/subtype calibration, and abstention
metrics. Missing attributes are reported as `__missing__` instead of silently
dropped.

## Safe command-line workflow

The concrete entry point is:

```bash
.venv/bin/python -m dermamap_acnefusion.evaluation.cli validate-config \
  --config configs/evaluation/frozen.json
```

The checked-in config returns `not_ready`; this is expected and report
generation stays disabled.

Calibration access can be checked without opening case records:

```bash
.venv/bin/python -m dermamap_acnefusion.evaluation.cli authorize-calibration \
  --dataset-manifest /governed/input/dataset-manifest.json
```

This accepts only a production-approved, patient-grouped `validation` manifest
that explicitly permits the calibration operation.

After all receipts and the operating point are frozen, a quantitative report
uses:

```bash
.venv/bin/python -m dermamap_acnefusion.evaluation.cli report \
  --config /governed/frozen-evaluation.json \
  --role locked-test \
  --dataset-manifest /governed/input/dataset-manifest.json \
  --cases-jsonl /governed/input/evaluation-cases.jsonl \
  --model-release-id release-id \
  --run-id locked-run-id \
  --generated-at-utc 2026-07-24T00:00:00Z \
  --output-dir /governed/output/locked-run-id
```

For a validation report, `--role validation` requires a validation-role
manifest. For a locked report, `--role locked-test` requires a locked-test
manifest and a fully frozen config. Train, research, quarantine, and challenge
roles are rejected. Manifest authorization is completed before the JSONL case
file is opened, so a challenge-role request cannot expose challenge case data
through this quantitative command.

The admitted dataset's `file_manifest_sha256` must also equal the frozen
`source_manifests` dependency receipt. Observed case annotation scopes must be
declared by that dataset manifest.

The JSONL contract contains only identifiers, normalised boxes, visible
evidence labels, scores, assessability, and subgroup attributes. It rejects
pixels and physical depth. Input files are bounded regular files and symlinks
are refused. Output files are created without overwrite.

Software verification:

```bash
.venv/bin/ruff check src/dermamap_acnefusion/evaluation tests/evaluation
.venv/bin/pytest -q tests/evaluation
.venv/bin/python tools/verify_clean_room.py
```

All report-generation tests use synthetic contracts. They do not read a
customer image or establish accuracy.

## Release artifact separation

`dermamap.evaluation-report.v1` and its digest manifest are metric evidence.
They do not self-approve a checkpoint. After independent review, release
governance may use their digests to issue the separately signed
`dermamap.frozen-evaluation-binding.v1` required by the checkpoint inference
engine. The report must never be substituted for that binding.

The independent review step must:

1. verify the admitted cohort, patient grouping, frozen config fingerprint,
   metric report, artifact digests, and reviewer decision;
2. bind `model_weights_sha256` to the exact release artifact receipt;
3. bind `training_run_receipt_sha256` to both checkpoint metadata and source
   lineage;
4. set `operating_point_status` to `frozen` only after thresholds,
   postprocessing, calibration, and abstention are immutable;
5. set `release_recommendation` to
   `approved_for_visible_evidence_evaluation` only when the independent release
   decision permits it;
6. copy the independently controlled `evidence_reference` that will also
   appear in the release approval; and
7. keep `clinical_accuracy_established` false.

The checkpoint engine re-hashes the weights and requires all three identities
to agree. Neither the CLI nor `build_evaluation_report` creates this approval
binding; both outputs state `approval_artifact=false` and
`release_authorization_produced=false`.

## Interpretation constraints

The model score in the public evidence contract is not automatically a
probability. Calibration metrics are meaningful only when the evaluated score
is the exact release-bound score after the frozen calibration stage.

The software can calculate a number correctly while the underlying labels,
split, or cohort are invalid. Therefore a report is acceptance evidence only
after governed source admission, patient-disjoint splitting, clinician
annotation, release binding, and locked-test custody are independently
verified.

Ordinary RGB photographs cannot establish physical lesion depth. Every
evaluation input and report keeps `physical_depth_mm` null. No metric in this
module is a diagnosis, treatment recommendation, or established clinical
accuracy.
