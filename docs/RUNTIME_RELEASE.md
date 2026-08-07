# Runtime release boundary

## Current outcome

The repository now has a release-package and inference-runtime contract, but it
does not have a model release. No weights, calibration files, evaluation
results, or patient data are included. The default policy in
`configs/runtime/fail_closed.json` keeps analysis disabled.

This boundary prevents an untrained checkpoint, an incomplete experiment, or
an operator environment flag from becoming customer-visible output.

## Package contents

One release is a read-only directory containing exactly one
`release_receipt.v1.json` and the files named by that receipt. The receipt binds
the byte length and SHA-256 digest of all ten required artifacts:

| Artifact | Purpose |
|---|---|
| `source_code` | Exact inference source snapshot |
| `dependency_lock` | Reproducible runtime dependencies |
| `source_lineage` | Training and parent-checkpoint provenance |
| `ontology` | Finding-state and subtype definitions |
| `preprocessing` | Decode, colour, resize, mask, and tiling policy |
| `model_weights` | Frozen trained parameters |
| `postprocessing` | Candidate decode and duplicate-suppression policy |
| `calibration` | Frozen score calibration |
| `abstention_policy` | Quality, uncertainty, and out-of-distribution gates |
| `frozen_evaluation` | Evaluation receipt and permitted claims |

The package rejects missing artifacts, checksum or byte-length mismatches,
undeclared files, absolute or parent-traversing paths, symlinks, non-regular
files, duplicate case-folded paths, malformed receipts, and excessive size.
Artifact bytes are reverified when a future loader reads them.

Engineers can perform the same read-only package check before configuring the
API:

```bash
dermamap-validate-release /absolute/path/to/release-package
```

Success writes one JSON object containing the release ID, receipt digest,
approval decision, permitted roles, and declared capabilities. Exit status `0`
means only that the receipt schema and package integrity checks passed. A
checksum-valid package can still report `"approval_decision":"rejected"`.
Expected package failures return status `2` with a stable JSON error on
standard error; an unexpected validator failure returns status `3` and no
exception details.

The command hashes model weights as opaque artifact bytes. It never imports a
model runtime, deserializes tensors, executes inference, assembles a package,
changes a receipt, or grants approval. Approval remains an external governed
decision.

Receipt checksums establish package integrity, not approver identity. A
production deployment should add an organization-controlled KMS or Sigstore
signature over the receipt digest and verify that signature before mounting
the package. This repository does not fabricate such a signature.

## Fail-closed state machine

```mermaid
flowchart TD
    A[No configured package] --> X[Analysis disabled]
    B[Receipt or artifact invalid] --> X
    C[Checksum-valid package] --> D{Approval decision}
    D -->|Rejected| X
    D -->|Approved| E{Requested role permitted}
    E -->|No| X
    E -->|Yes| F{Operator requested analysis}
    F -->|No| X
    F -->|Yes| G{Engine bound to exact receipt digest}
    G -->|Missing or mismatch| X
    G -->|Exact match| H[Research evidence runtime ready]
```

`ReleaseRuntimeStatus` is the stable JSON object for backend health endpoints
and frontend capability display. It provides the state, status code, release
ID, receipt digest, requested role, declared evidence capabilities, and safe
booleans. It never reports clinical accuracy, physical depth, treatment
recommendation, or clinical diagnosis support.

## Inference response boundary

A future engine adapter must expose the exact release-receipt digest used to
construct it. The runtime refuses a different digest even if every package
file is individually valid.

Accepted engine output is restricted to:

- evidence findings;
- whether the model abstained; and
- machine-readable abstention reasons.

The runtime authors the outer response with release lineage and fixed safety
fields. Physical depth, clinical diagnosis, and treatment recommendation stay
null. Nested engine findings are checked so those fields cannot be smuggled
inside an otherwise valid response.

## Integration contract

The backend should construct `InferenceRuntime` once per mounted release and
expose `runtime.status.model_dump(mode="json")` from its model-status endpoint.
The upload endpoint must call `runtime.analyze` and translate
`RuntimeUnavailableError.status` into a service-unavailable response. It must
not bypass the runtime based on an environment variable.

Replacing a release means constructing a new runtime, validating the complete
new package, binding a new engine to its receipt digest, and then atomically
swapping the ready instance. In-place mutation of a loaded package is not a
supported deployment workflow.
