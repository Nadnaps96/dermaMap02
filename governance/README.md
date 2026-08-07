# Governance records

This directory is the fail-closed control plane for the clean-room repository.
It contains no clinical pixels, annotations, embeddings, logits, predictions,
or model weights.

## Active records

| Record | Purpose |
|---|---|
| `clean_room_policy.v1.json` | Repository, challenge-set, claim, and release rules |
| `protected_challenge_images.v1.json` | Exact encoded and canonical hashes for the 44 protected images |
| `prohibited_legacy_artifacts.v1.json` | Filename-independent hashes of old weights and derivatives |
| `seed_import_allowlist.v1.json` | The only reviewed specification bytes from the old workspace |
| `source_registry.v1.json` | Default-deny decisions for every currently considered dataset or foundation |

Changing a record is a governed policy revision, not an ordinary configuration
edit. A revision must explain who approved it, why it changed, and which model
or dataset releases could be affected.

## Enforcement boundary

`python tools/verify_clean_room.py` validates these records and scans the source
tree. It rejects:

- clinical raster files and embedded raster payloads;
- weights, tensor arrays, checkpoints, and known legacy artifact hashes;
- symbolic links;
- parent-directory escapes and references to the old workspace;
- imports from historical runtime or training packages;
- the known invalid historical ledger and split references; and
- any non-documentation file under repository `data` or `artifacts` folders.

Exact hashes do not detect arbitrary crops, resizes, screenshots, colour edits,
or other transformed images. A governed ingestion service must add similarity
review, and uncertain matches must be quarantined for human resolution.

