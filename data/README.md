# Data boundary

No image, annotation, crop, embedding, logit, prediction, or patient metadata is
stored in this repository.

Admitted datasets will live in a separate governed store and will be addressed
only through immutable receipts. A receipt must include:

- source and revision;
- encoded and canonical hashes;
- rights, privacy, consent, retention, and permitted-use decisions;
- patient or source identity group;
- train, validation, locked-test, or challenge role;
- annotation scope and provenance; and
- duplicate and protected-cohort checks.

The repository verifier rejects every other file under this directory.

