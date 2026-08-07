# Data and model-source admission workflow

Every source starts quarantined. Availability on the internet, a repository
licence, or a customer upload is not sufficient approval.

## Dataset admission

1. Record the official source, revision, retrieval date, and original hashes.
2. Record copyright, permitted use, privacy, consent, personality rights,
   biometric-processing basis, retention, and deletion decisions.
3. Decode safely and create exact encoded and canonical-pixel manifests.
4. Group images by patient or source identity before creating any split.
5. Detect exact duplicates across all train, validation, locked-test, and
   protected cohorts.
6. Run similarity review for probable crops, resizes, screenshots, and
   near-duplicates; quarantine uncertain matches.
7. Map which labels the source genuinely provides. Missing labels are masked
   from loss, never converted into negatives.
8. Audit a representative annotation sample and document disagreement.
9. Assign an explicit permitted role: train, validation, locked test, challenge,
   annotation assistance, or prohibited.
10. Issue a signed admission receipt before a data loader can resolve the
    source.

## Foundation-model admission

1. Select an exact architecture and checkpoint.
2. Retrieve it from the official publisher, not from the old workspace cache.
3. Pin URL, revision, file size, SHA-256, code licence, weight terms, and
   dependencies.
4. Document its allowed role and whether derivatives may be shipped.
5. Test deserialization in an isolated environment.
6. Bind the receipt to every resulting model release.

## Books and clinical references

Books and clinical references may inform a human-authored ontology, annotation
manual, reviewer training, and error taxonomy. They do not create pixel labels.
Textbook figures, screenshots, OCR corpora, or copied text are not admitted to
training without explicit rights and provenance.

## Current state

Every source in the registry is currently unapproved for both research and
production training. Therefore no model training run can yet make a valid
clinical-performance claim.

