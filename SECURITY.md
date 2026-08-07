# Security and clinical-safety boundary

Report suspected protected-data leakage, unapproved model loading, provenance
loss, patient-identity leakage, or unsupported clinical output before using the
affected build.

The service must fail closed when any of the following is absent or mismatched:

- approved model-package receipt;
- model and calibration hashes;
- ontology and annotation-schema fingerprints;
- dataset lineage;
- release-policy version; or
- declared runtime capabilities.

The runtime must not download weights, invoke an annotation VLM, prescribe
treatment, report physical lesion depth, or expose raw research scores as
clinical probabilities.

Do not place patient images, annotations, model weights, credentials, or
customer exports in this repository.
