# Governed data store

Patient images never enter this repository. `SECURITY.md` forbids it and
`tools/verify_clean_room.py` fails the build if any raster file appears under
the source tree. All pixels live in a separate governed store, referenced by
absolute path.

## Layout

```
<governed-store>/
  customer_archive_229/
    images/<case_id>/{1,2,3}.jpg      229 cases, 687 images
    df.csv                            original delivery index
  protected_challenge/
    whatsapp44-challenge-20260715.zip 44 protected images — never trainable
  model_sources/
    dinov2/dinov2_vitb14_pretrain.pth pinned, hash-verified foundation weights
  derived/
    cohort_inventory.v1.csv           measurements; hashes and scalars only
    cohort_inventory.v1.summary.json
    grading_embeddings.dinov2.pt      encoder embeddings, train+validation only
    grades_<grader>.csv               clinician Track A grades
    grading_runs/                     checkpoints and receipts
```

Nothing under `derived/` contains pixels: the inventory holds hashes and
scalar measurements, and embeddings are pooled feature vectors, not images.

The default location used by the tooling in this repository is
`~/dermamap-governed-data`. Move it anywhere you like; every tool takes the
path as an explicit argument and none of them have a hard-coded default that
points inside the repository.

## Establishing the store

```bash
# 1. Measure the cohort (identity, quality, tone) and audit against the
#    protected registry. Writes derived/cohort_inventory.v1.csv.
python tools/build_cohort_inventory.py \
  --archive-root <governed-store>/customer_archive_229 \
  --output-dir   <governed-store>/derived

# 2. Freeze patient-level splits. Refuses to overwrite an existing file.
python tools/freeze_patient_splits.py \
  --archive-root <governed-store>/customer_archive_229

# 3. Verify no protected challenge identity is present anywhere in a
#    training or validation root. Hashes encoded bytes AND canonical pixels,
#    so a re-encoded copy is caught.
python tools/verify_clean_room.py \
  --data-root <governed-store>/customer_archive_229
```

Run step 3 in CI against every data root before any training run.

## Protected challenge boundary

The 44 WhatsApp images verify 44/44 against `encoded_sha256` in
`governance/protected_challenge_images.v1.json`. They are excluded from
training, validation, self-supervision, distillation, hard-negative mining,
augmentation design, threshold and operating-point selection, calibration,
model selection, and prompt design.

### Known defect in the original sentinel

The `canonical_sha256` values in that record **cannot be reproduced** from the
delivered files. Checked against the repository's own `canonical_pixel_sha256`,
plain pixel-byte SHA-256, with and without EXIF transposition, in RGB/RGBA/L,
at native and normalised sizes — nothing matches.

The consequence was that the pixel-identity half of the protected boundary
could never fire. Exact-file blocking worked; a re-encoded, format-converted,
or metadata-stripped copy of a challenge image would have passed every check.

`governance/protected_challenge_canonical_recomputed.v1.json` fixes this. It
recomputes the canonical identities with the documented algorithm and is
consulted alongside the original. The original record is retained unmodified
as delivery evidence — its encoded hashes are still authoritative for
exact-file identity, and the discrepancy is itself a governance fact worth
preserving.

Regenerate it with:

```bash
python tools/recompute_protected_canonical.py \
  --challenge-archive <governed-store>/protected_challenge/whatsapp44-challenge-20260715.zip
```

Verified: planting a re-encoded PNG copy of a protected image under a data
root is now detected as `protected_challenge_pixels`.

## Frozen splits

`governance/frozen_splits.v1.json` assigns every case to exactly one role —
149 train, 40 validation, 40 locked test — and binds each case to the encoded
SHA-256 of all three of its views, so a later archive change cannot silently
move a patient across the boundary.

All three views of a patient share one role. No exceptions.

Stratification is currently random because no grades exist. **One**
grade-stratified re-freeze is permitted before the first training run that
consumes clinician grades; it must be recorded in the file's
`revision_history` with its reason. After that the assignment is permanent.

The locked-test cases are opened exactly once, by the frozen evaluation stage,
after the operating point and calibration are frozen on validation. The
embedding tool refuses to produce locked-test embeddings and the grading
trainer refuses a grade sheet that mentions a locked-test case.
