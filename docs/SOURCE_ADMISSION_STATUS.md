# Dataset and foundation-source status

Reviewed: 24 July 2026

This is a technical admission record, not legal advice. A source is usable by
the training code only after its exact files, rights decision, privacy basis,
patient grouping, duplicate audit, annotation scope, and assigned data role
are bound in an admitted manifest.

## Image datasets

| Source | What it can contribute | Public terms found | Commercial model decision |
|---|---|---|---|
| Customer archive (229 reported cases) | Highest-value Indian-domain images after a fresh inventory | Customer authority and subject-processing basis are not yet documented in this clean room | Quarantined. Request written training, derivative-model, evaluation, retention, and deployment authority; then split by patient before annotation |
| Protected WhatsApp 44 | Final qualitative challenge only | Challenge use only | Permanently excluded from training, model selection, calibration, and prompt/threshold tuning |
| DermaCon-IN | Strong Indian clinical context, concepts, body location, and multi-disease negatives | The official NeurIPS paper states CC BY-NC-SA 4.0 and discourages use beyond aligned academic or clinical research | Do not use for a customer/commercial model without separate written permission |
| ACNE04 | Acne location and grade supervision; useful for localization research | The official repository says academic use is free and directs other uses to the author | Do not use for a customer/commercial model without separate written permission |
| AcneSCU | Fine-grained, high-resolution lesion annotations and scar/mimic examples | The official repository says non-commercial use only and prohibits commercial use without permission | Do not use for a customer/commercial model without separate written permission |
| Fitzpatrick17k | Skin-tone and broad-condition audit support; not dense acne localization truth | CC BY-NC-SA 3.0; images originate from third-party atlases | Do not use for commercial training without separate rights clearance; never reinterpret disease labels as acne boxes |
| Roboflow Indian Skin Issue Detection | Possible Indian-domain diversity | Exact source ownership, patient consent, and commercial terms remain unverified | Quarantined |

Official references are recorded in
`governance/source_registry.v1.json`. No external pixels have been downloaded
or admitted by this review.

## Foundation models

| Source | Intended role | Public terms found | Admission work still required |
|---|---|---|---|
| Standard DINOv2 | Global context encoder initialized from a general visual foundation model | Official code and standard model weights are Apache 2.0 | Select one exact standard checkpoint, pin revision/URL/size/SHA-256, review dependencies, and implement an explicit adapter and ablation |
| SAM 2 | Offline annotation assistant for reviewer-approved masks or regions | Official model checkpoints and code are Apache 2.0 | Select and hash an exact checkpoint; keep suggestions separate from truth and store a machine-assistance receipt |
| Dermatology VLM | Optional offline teacher/disagreement signal | No model or provider selected | Provider terms, image-processing/retention decision, exact version receipt, and human verification are mandatory |

Foundation-model outputs do not become labels. A machine suggestion may enter
an annotation only after a human reviewer accepts or corrects it, and the
annotation retains the suggestion receipt.

## Fastest defensible route to a trained release

1. Obtain written authority for the non-challenge customer archive.
2. Re-inventory it from the original delivery, block all protected challenge
   identities, and group by patient or source identity.
3. Freeze train, validation, and locked-test roles before any reviewer opens
   the images.
4. Annotate visible active lesions, resolving lesions, post-inflammatory
   change, scars, mimics, uncertainty, and ignore regions under the versioned
   contract.
5. Use SAM 2 only to accelerate geometry review; use a pinned DINOv2 encoder
   only as an ablated initialization.
6. Train the clean baseline first, then the hybrid, calibrate on validation,
   freeze the release, and evaluate the hidden locked test.
7. Only after all operating choices are frozen may the protected 44-image
   challenge be run qualitatively by the separate evaluation path.

