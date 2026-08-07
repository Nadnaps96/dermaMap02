# DermaMap API

The executable FastAPI package is
`src/dermamap_acnefusion/api`. The `apps/api` directory contains operating
notes only; application source is not duplicated here.

## Routes

| Route | Behavior |
|---|---|
| `GET /health` | Process health plus safe runtime status code |
| `GET /v1/model` | Release, role, capability, and analysis-enabled state |
| `POST /v1/preflight` | Bounded static-image decode and capture metadata |
| `POST /v1/analyze` | Exact release-gated visible-evidence analysis |

The default analysis result is a structured `503` such as
`release_not_configured`. Environment configuration alone cannot activate a
model.

## Model dependency boundary

The API imports the PyTorch checkpoint engine lazily only after a checksum-valid
package, approval role, and operator analysis gate pass. The base container
therefore installs the API without the `model` extra.

For an independently approved package, use
`deploy/compose.model-release.example.yaml`; it builds the API with the pinned
model extra and mounts the package read-only. Even then, the engine must match
the exact receipt and frozen evaluation binding.

Training, annotation-assistance, and VLM dependencies do not belong in the
runtime image.

## Safety contract

- Preflight is not acne analysis.
- Missing, rejected, wrong-role, or mismatched releases return no findings.
- Engine output is revalidated against the public evidence schema.
- The API emits visible-image evidence only, never treatment or diagnosis.
- `physical_depth_mm` remains `null`.
