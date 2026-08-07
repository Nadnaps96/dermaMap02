# End-to-end architecture

## 1. System boundary

DermaMap is designed as a visible-evidence research system for Indian acne
photographs, not as a diagnosis or prescribing engine. The architecture keeps
four concerns separate:

1. data rights, cohort custody, and annotation truth;
2. model development and independent evaluation;
3. immutable release approval; and
4. customer upload and evidence presentation.

The repository implements the software paths for all four. It does not contain
the admitted real data, trained release, frozen performance evidence, or
clinical approval needed to turn analysis on.

## 2. Full lifecycle

```mermaid
flowchart LR
    S[Candidate image/model source] --> Q[Read-only quarantine]
    Q --> R[Rights, privacy, provenance review]
    R --> I[Immutable source + asset manifest]
    I --> D[Patient grouping + duplicate audit]
    D --> F[Freeze train / validation / locked-test roles]
    F --> A[Human lesion annotation + adjudication]
    A --> T[Governed training runner]
    T --> C[Candidate checkpoint + run receipt]
    C --> V[Validation metrics + calibration / operating point]
    V --> Z[Freeze weights + preprocessing + postprocessing + abstention]
    Z --> E[Independent locked-test evaluation]
    E --> P[Independent approval + ten-artifact release package]
    P --> G[Fail-closed API runtime]
    G --> W[Customer web evidence review]

    H[Protected 44-image challenge] -. identity deny list .-> I
    H -. only after all choices freeze .-> X[Separate qualitative challenge run]
    X -. never feeds back .-> E
```

The challenge arrow is deliberately one-way. Looking at challenge performance
and changing the model, thresholds, prompts, or postprocessing would turn those
images into development data.

## 3. Runtime request path

```mermaid
flowchart TD
    B[Browser selects image] --> LP[Local preview only]
    B --> N[Nginx same-origin /api proxy or Vite proxy]
    N --> API[FastAPI]
    API --> IN[Bounded byte read + media sniff]
    IN --> DC[Static decode + EXIF orientation + RGB normalisation]
    DC --> PF[Non-diagnostic preflight metadata]
    DC --> RG{Release runtime gate}
    RG -->|missing / invalid / rejected / wrong role / disabled| U[503 unavailable; zero findings]
    RG -->|approved package + requested role| EL[Lazy receipt-bound engine load]
    EL -->|weights or artifact mismatch| U
    EL --> PP[Release-bound preprocessing]
    PP --> HM[Hybrid model]
    HM --> PD[Calibration + proposal decode + source-space NMS]
    PD --> AB[Quality / OOD / candidate uncertainty policy]
    AB -->|abstain| AS[Abstained response; zero findings]
    AB -->|evidence available| SC[Strict public schema validation]
    SC --> UI[Overlay + counts + evidence details]
```

The browser never generates boxes, types, or counts. A malformed response,
missing release, or abstention is not displayed as clear skin.

## 4. Model architecture

```mermaid
flowchart LR
    RGB[Oriented sRGB image] --> GV[Letterboxed global view]
    RGB --> NT[Complete overlapping native-resolution tiles]
    GV --> GE[Injectable global encoder]
    NT --> NE[Native encoder at strides 4 / 8 / 16]
    GE --> XF[Coordinate-aware cross-scale fusion]
    NE --> XF
    XF --> ROIH[Assessable-skin search ROI logits]
    XF --> PH[Centre / geometry proposal maps]
    XF --> RH[PI-change / scar / confluent region maps]
    XF --> CH[Candidate sampling]
    CH --> SH[Six-state head]
    CH --> TH[State-conditional subtype heads]
    CH --> VH[Visible-attribute head]
    GE --> UH[Image OOD / capture-quality evidence]
    CH --> UH
    ROIH --> RG[Thresholded search gate]
    PH --> RG
    RG --> DE[Calibrated deterministic decoder]
    SH --> DE
    TH --> DE
    VH --> DE
    UH --> AP[Abstention and uncertainty policy]
    DE --> AP
```

The global branch supplies whole-face and contextual evidence. The native tile
branch retains small lesions and texture that disappear during whole-image
resizing. Every tile carries a source-normalised box so decoded findings can be
mapped back to the original image and deduplicated across overlaps.

The currently registered downloadable-free runtime architecture is:

```text
dermamap.hybrid-conv-global-roi.v2
```

Its owned convolutional global encoder is a software baseline. No DINOv2,
dermatology VLM, SAM 2, or external checkpoint is embedded in the current
runner. A future foundation encoder needs a separate exact artifact receipt,
licence decision, adapter, and ablation.

### Current safe baseline signal policy

The raw architecture contains more heads than the current trainer can
legitimately support. The checkpoint embeds a strict runtime-signal policy so
unused random heads cannot influence evidence:

| Signal | Current executable policy |
|---|---|
| Preprocessing | Training and runtime use the same `PreprocessingConfig`; checkpoint/package mismatch rejects engine loading |
| Search ROI | Dedicated learned stride-4 logits; requires explicit source task plus observed positive and negative supervision; frozen threshold gates cells before local maxima/NMS |
| Proposal | Learned centre score only |
| Geometry | Fixed feature-cell centre and minimum radius; learned offsets, radii, and rotation are ignored |
| Finding state | Requires valid `finding_state` supervision in the training receipt |
| Conditional subtype | Emitted only for its exact supervised task; active subtype also requires the release capability |
| Image OOD / quality | Neural heads ignored; only deterministic intake and minimum-resolution rules are used |
| Candidate variance | Disabled |
| Deep-lesion attribute | Disabled |
| Scar-region mapping | Disabled |
| Other visible attributes / regions | Release capability rejected by this baseline engine |

Engine loading requires valid ROI, lesion-location and finding-state
supervision and refuses capabilities that exceed this policy. Residual
scientific limitations include centre-only BCE class imbalance, no
Gaussian/focal proposal target, fixed geometry, the classifier train/serve
site gap, no learned capture/OOD/uncertainty evidence, and no established class
support or performance.

## 5. Evidence ontology

Each candidate first receives one mutually exclusive state:

| State | Meaning |
|---|---|
| `active_acne` | Visible evidence consistent with a currently active acne lesion |
| `resolving_lesion` | Visible lesion appears to be resolving; it is not counted as active |
| `post_inflammatory_change` | Residual colour change, not an active lesion |
| `scar` | Visible scar evidence, not active acne |
| `mimic_or_nonacne` | Pore, hair, glare, jewellery, text/UI, normal structure, or possible mimic |
| `uncertain` | Insufficient evidence for a more specific state |

Only compatible subtype heads may be used. For example, papule/pustule belongs
to active acne, while ice-pick/boxcar/rolling belongs to scar evidence. This
state-first design targets a major failure mode in Indian skin: confusing
post-inflammatory pigmentation, scars, texture, glare, facial hair, or normal
pores with active lesions.

The model contract includes visible morphology such as relative inflammation,
colour, surface elevation, visibility, occlusion, and deep-lesion suspicion.
These are photographic attributes. They are not histology, palpation, or
measured depth.

`physical_depth_mm` has no neural head and is always `null`.

## 6. Governed data and supervision

Training never accepts a folder of images directly. It accepts a
cryptographically bound admitted manifest plus:

- canonical relative asset index;
- per-image encoded and canonical-pixel identities;
- patient/source group;
- frozen dataset role;
- source revision, rights decision, and admission decision;
- annotation JSONL and annotation scope;
- ontology and annotation fingerprints; and
- explicit task availability.

Every image is rehashed when read. Protected identities are checked separately
from source claims. Patient groups and exact identities may not cross roles.

Missing labels are masked from the loss:

```text
unavailable task        -> no target, no loss
partial annotation      -> supervise explicit reviewed locations only
exhaustive annotation   -> eligible reviewed background may be supervised
not assessable          -> no clinical target
```

This prevents an acne-presence image or a partially boxed image from silently
teaching that every unlabelled pixel is healthy skin.

The governed runner lives in:

- `src/dermamap_acnefusion/training/`
- CLI: `dermamap-train`
- execution contract: `docs/GOVERNED_TRAINING_EXECUTION.md`

It produces a candidate checkpoint, resumable training state, and immutable run
receipt. Those outputs explicitly remain non-release.

## 7. Evaluation and calibration

The evaluation layer is:

- `src/dermamap_acnefusion/evaluation/`
- CLI module:
  `python -m dermamap_acnefusion.evaluation.cli`
- contract: `docs/EVALUATION_AND_CALIBRATION.md`

It implements:

- one-to-one localisation matching and FROC at frozen FP/image caps;
- duplicate-proposal accounting and adjudicated count-interval error;
- matched state and conditional subtype metrics;
- separate score-channel reliability, Brier, ECE, and MCE reports;
- selective risk at frozen coverage points and abstention;
- patient-group bootstrap confidence intervals; and
- governed subgroup slices.

Quantitative evaluation accepts only authorised validation or locked-test
manifests. Partial images do not create false-positive truth. The checked-in
configuration is `not_ready`, so report generation is intentionally disabled
until all dependency receipts and the operating point are frozen.

Evaluation software does not fit truth into existence and does not self-approve
a model. An independent review must create the separate frozen-evaluation
binding used by the release.

## 8. Checkpoint and release integration

The strict model engine is:

- `src/dermamap_acnefusion/inference/checkpoint_engine.py`
- contract: `docs/CHECKPOINT_INFERENCE_ENGINE.md`

It can be constructed only from a `ValidatedRelease`. It:

1. re-verifies executable artifacts;
2. builds the registered architecture locally;
3. loads a complete `state_dict` with the PyTorch weights-only CPU loader;
4. checks architecture, ontology, parameter count, training receipt, lineage,
   weights hash, frozen-evaluation reference, and release approval identities;
5. applies release-bound preprocessing, decoding, calibration, duplicate
   suppression, and abstention; and
6. returns JSON-safe non-clinical evidence.

The immutable release package contains receipts for ten artifact roles:

| Artifact role | Bound purpose |
|---|---|
| `source_code` | Exact inference implementation |
| `dependency_lock` | Runtime dependency identity |
| `source_lineage` | Training and parent-checkpoint provenance |
| `ontology` | State/type contract |
| `preprocessing` | Decode, global-view, tiling, and resource policy |
| `model_weights` | Frozen trained parameters and metadata |
| `postprocessing` | Candidate decode and duplicate suppression |
| `calibration` | Frozen score transforms |
| `abstention_policy` | Resolution, quality, OOD, and uncertainty gates |
| `frozen_evaluation` | Independent evidence and permitted-claim binding |

`dermamap-validate-release` is read-only. It proves receipt schema and package
integrity, not approver identity, clinical validity, or runtime readiness.

## 9. API and web layers

The API lives in `src/dermamap_acnefusion/api/` and exposes:

| Route | Purpose |
|---|---|
| `GET /health` | Process and safe runtime-status health |
| `GET /v1/model` | Release state and declared capabilities |
| `POST /v1/preflight` | Safe decode and non-diagnostic capture metadata |
| `POST /v1/analyze` | Release-gated evidence analysis |

The React/Vite app in `apps/web/` provides drag/drop or device upload, local
preview, server preflight, capture details, release state, normalised overlays,
state counts, subtype/evidence details, and explicit unavailable/abstained
states.

The production nginx container serves the SPA and proxies only `/api/` to the
internal service. The base API image omits PyTorch. The optional release compose
overlay installs the model extra and mounts one release directory read-only.

## 10. Implemented novelty versus future work

The defensible technical differentiation is the composition, not an
unsupported claim that one generic model “understands Indian skin”:

| Differentiator | Current state |
|---|---|
| Indian-domain source governance and patient-disjoint subgroup evaluation | Contracts implemented; real admitted cohort pending |
| Global context plus native-resolution tiles | Architecture, shared training/runtime preprocessing, and strict runtime path implemented |
| Active/resolving/PI/scar/mimic/uncertain decomposition | Ontology, heads, public schema, and UI implemented |
| Source-aware partial-label learning | Manifest and masked-loss behavior implemented |
| Optional foundation model plus owned local evidence model | Adapter/receipt framework defined; no external checkpoint admitted |
| Receipt-bound calibration, deterministic minimum-resolution abstention, and fail-closed deployment | Runtime contracts and gates implemented; learned quality/OOD and real fitted artifacts pending |
| Multi-view clinic association and longitudinal change | Target design only; not implemented |
| Continual improvement | Offline reviewed retraining only; no live RL or online learning |

## 11. Failure and safety behavior

| Failure | System behavior |
|---|---|
| Bad media declaration, malformed image, animation, excess bytes/pixels | Reject before inference |
| Low resolution or unreliable capture under a frozen release policy | Abstain or report a limitation; never upsample into fake certainty |
| No package, checksum mismatch, rejected release, wrong role | Analysis unavailable |
| Engine/checkpoint/receipt mismatch | Engine load fails closed |
| Invalid model evidence or too many findings | Reject response; display no findings |
| No candidates under the frozen policy | Abstain, not “clear skin” |
| Unsupported signal without valid supervision/evaluation | Must be disabled before release |
| User requests diagnosis, prescription, or depth in millimetres | Outside this system's output contract |

## 12. What proves readiness

A customer-visible release requires all of the following, together:

- admitted rights-cleared patient-grouped data;
- independently reviewed lesion-level labels;
- reproducible training receipt;
- validation-fitted and frozen operating policy;
- hidden locked-test metrics with uncertainty and subgroup reporting;
- independent approval of the permitted visible-evidence role;
- exact ten-artifact release package; and
- prospective clinic workflow validation.

A visually convincing screenshot, synthetic fixture, passing software test,
checksum-valid package, or correct answer on the protected 44 images is not a
substitute.
