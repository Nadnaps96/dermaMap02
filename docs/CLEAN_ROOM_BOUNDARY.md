# Clean-room boundary

## Outcome

This repository starts with specifications and newly authored software only.
It does not inherit an acne detector, accuracy result, lesion labels, thresholds,
calibration, synthetic corpus, or customer-facing analyzer.

The historical 33-image fit interpretation and 11-image selection interpretation
are revoked. The 44 supplied images form one protected challenge cohort. The
only currently trusted label is image-level acne presence across that cohort.
There is no trusted lesion location, type, count, severity, scar, post-
inflammatory change, or physical-depth truth.

## What was admitted

Seven exact, reviewed seed files were eligible:

- the finding-state and visible-morphology ontology;
- the strict annotation contract;
- the canonical image-decoding contract;
- one focused test file for each contract; and
- the draft human annotation manual.

Their source hashes are pinned in the seed allowlist. They contain specifications
and tests, not learned parameters or clinical truth. New clean-room modules may
reimplement those specifications. The annotation manual still requires clinical
review and version freeze before gold labeling starts.

## What was denied

No legacy image, annotation, pseudo-label, synthetic image, embedding, logit,
prediction, report, metric, threshold, calibration file, checkpoint, model
package, delivery package, web implementation, API implementation, trainer, or
evaluation script is admitted.

Even apparently official foundation weights cached in the old workspace are
denied. Selected foundations must be downloaded again from an official source
with a fresh URL, exact version, SHA-256, licence decision, and dependency
receipt.

The known 687-image customer archive is not copied into this repository. If the
customer grants the required authority, it will be freshly ingested into a
separate read-only quarantine store, inventoried, grouped by patient, checked
for duplicates and protected-cohort overlap, and split before annotation.

## Challenge isolation

The source repository holds hash pairs only. Challenge pixels belong in a
separate evaluation vault whose credentials are unavailable to training jobs.
The protected set cannot affect:

- supervised, self-supervised, pseudo-label, or distillation training;
- hard-negative or synthetic-reference mining;
- architecture, model, prompt, augmentation, epoch, or threshold selection;
- calibration or early stopping.

After the model and operating policy are frozen, a separate evaluator may run
label-free qualitative inference. Quantitative scoring requires hidden,
independently adjudicated clinician truth. Opening those labels for development
retires the cohort as a test and requires a new untouched test cohort.

## What the verifier proves

The verifier proves that the scanned repository tree:

- contains no supported raster or weight file type;
- contains no exact encoded challenge image;
- contains no exact known legacy artifact;
- contains no symbolic links or prohibited path references; and
- has structurally valid, default-deny governance records.

It does not prove that an unrecognised binary is harmless, identify every
possible transformed image, establish data rights, validate labels, or establish
clinical performance. Those require separate ingestion, review, and evaluation
controls.

