# Skin tone measurement — what this cohort can and cannot support

Measured on all 229 cases / 687 images, July 2026.

## The finding

**Apparent skin tone in this cohort is dominated by ambient illumination, not
pigment.** 165 of 229 cases produce a different ITA tone band across their own
three views — same patient, same session, three answers.

Per-case cross-view agreement of the tone band:

| Agreement | Cases |
|---|---|
| All three views agree (`high`) | 64 |
| Two bands across three views (`medium`) | 121 |
| Three distinct bands (`low`) | 44 |

## What we tried, and why it did not work

The build plan proposed shades-of-grey illuminant estimation with Minkowski
norm p≈6, expecting inconsistent cases to drop below 10/50. We implemented it,
measured it, and it does not deliver that.

The trap is that **cross-view band agreement is a gameable criterion**: any
transform that collapses every case toward a single band trivially maximises
agreement while destroying the tone signal. Skin-region grey-world scored best
on that metric (raising agreement to 139/229) precisely because it was
flattening everything into `very_light` — 115 of 229 cases landed in one band,
and 103 of 687 images ended up with a non-physical negative skin b\*.

So we measured the thing that actually matters: how much of the ITA variance is
between patients (real signal) versus within a patient's own three views
(lighting noise), as an ICC-style ratio.

| Stage | Within-case var | Between-case var | ICC | Median skin b\* |
|---|---|---|---|---|
| **No correction** | **282.8** | **780.2** | **0.734** | **11.53** |
| Whole-frame p=6 (the plan's proposal) | 415.8 | 968.1 | 0.700 | 7.72 |
| Whole-frame p=1 | 827.4 | 1371.4 | 0.624 | 3.60 |
| Skin-region p=1 (grey-world) | 1047.5 | 1616.4 | 0.607 | 1.43 |

**Every correction makes it worse**, and each one drags skin b\* toward zero.

The cause is structural, not a tuning problem. A grey-world-family estimator
assumes the average of the sampled region is neutral. Here the sampled region
is almost entirely skin, so the estimator interprets skin's own intrinsic
yellowness as an illuminant cast and removes it — deleting the pigment signal
that ITA is supposed to measure. Restricting the sample to skin, which sounds
like an improvement, makes the assumption *more* wrong, which is exactly what
the table shows.

## What we did about it

1. **Illumination normalisation defaults to `none`.** The stage remains
   implemented, versioned, and receipt-bound so a better estimator can be
   ablated against it on equal terms, but nothing that degrades the measurement
   ships enabled.
2. **Tone is aggregated before binning.** The case-level band comes from the
   median ITA across the three views, which is materially more stable than any
   single view.
3. **Every case carries a `tone_confidence` flag** derived from cross-view
   agreement. Only `high` cases should ever back a tone-stratified claim.
4. **Subgroup reporting suppresses under-powered bands** rather than printing a
   meaningless number (`stratified_grade_agreement`, with a preregistered
   minimum in `configs/evaluation/frozen.json`).

## What this means for claims

**Any statement that this system is "validated on Fitzpatrick IV–VI" is
unsupported today**, and will remain so until capture conditions change. This
is a data-collection problem, not a modelling one, and no amount of
post-processing fixes it.

Two things would fix it properly:

- **A colour reference in frame.** A grey card or a calibrated sticker in the
  photograph turns illuminant estimation from an assumption into a
  measurement. This is the single highest-value change to the capture protocol.
- **Controlled capture.** Fixed lighting in the clinic, or a phone app that
  locks white balance and exposure across all three views of a session, so the
  three views at least share one illuminant.

Until then, report tone-stratified performance only over `high`-confidence
cases, state the sample size, and suppress bands below the minimum.

## Provenance caveat

Measured tone in this cohort skews lighter than an Indian clinic population
would: median raw ITA 35.97°, and the corrected distribution is not usable for
this purpose for the reasons above. Some of this is the lighting artefact
described here, but not necessarily all of it.

Confirm with whoever supplied the archive that its provenance matches the
intended deployment population. If it does not, the model will be weakest
exactly where the need is greatest — a model that learns "acne = red" from
lighter-skinned training data systematically under-detects inflammatory lesions
on Fitzpatrick IV–VI, which is the population this product exists to serve.
