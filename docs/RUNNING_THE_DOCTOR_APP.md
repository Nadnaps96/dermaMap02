# Running the doctor-facing app

Two processes: the fail-closed API, and the web app that talks to it.

```bash
# Terminal 1 — API
export DERMAMAP_APPROVED_MODEL_PACKAGE=/path/to/release-package
export DERMAMAP_ENABLE_ANALYSIS=true
.venv/bin/uvicorn dermamap_acnefusion.api:app --host 127.0.0.1 --port 8013

# Terminal 2 — web app
DERMAMAP_API_PROXY_TARGET=http://127.0.0.1:8013 npm --prefix apps/web run dev
```

Open `http://127.0.0.1:5173/`. The doctor drops in a photograph, the app runs a
safe preflight, then requests analysis and renders the evidence report.

## What the doctor sees

The report follows the clinical reading order:

1. **Severity headline** — IGA grade and predominant morphology, or an explicit
   *Not established* block naming what is missing.
2. **Lesion counts by type** — comedones, papules, pustules, suspected nodules.
3. **Sequelae** — PIH burden and scarring.
4. **Regional distribution** — forehead, cheeks, nose/perioral, chin.
5. **Stated limitations** — including any findings reported as uncertain.
6. **A permanent footer** — no diagnosis, no treatment, no depth in millimetres.

Below the report sit the existing overlay, per-finding detail, and the clinic
review controls for rating each finding and exporting feedback.

## Why fields say "Not established"

A doctor who sees no severity section cannot tell whether the model looked and
found nothing, or never looked at all. Those mean very different things at the
bedside, so the report always renders the row and names the gap.

With no release bound at all, the app shows the release-unavailable state and
produces no findings whatsoever. That is the correct behaviour and is what a
fresh checkout does — the runtime refuses to serve until an approved release is
present, and `DERMAMAP_ENABLE_ANALYSIS=true` alone is not sufficient.

## Getting a release to point at

There is **no clinically valid release yet**, because no clinician has graded
any images. What exists is a research pilot that trains on heuristic weak
labels. Its output is research-only and carries no clinical meaning:

```bash
python -m dermamap_acnefusion.research_pilot.cli all \
  --archive-root <governed-store>/customer_archive_229 \
  --workspace    <governed-store>/derived/research_pilot \
  --max-images 40 --epochs 3

export DERMAMAP_RESEARCH_PILOT_TRUST=true   # research trust root, never production
export DERMAMAP_APPROVED_MODEL_PACKAGE=<governed-store>/derived/research_pilot/release-package
```

`DERMAMAP_RESEARCH_PILOT_TRUST` exists so a pilot release can be exercised
without an external approval verifier. It must never be set for anything
presented as a clinical result.

Expect frequent abstentions from the pilot model: it is trained for a handful
of epochs on weak labels, and it abstains rather than guessing. That is the
intended failure mode.

## What the runtime refuses to serve

While wiring this up, the engine rejected three successive pilot releases, each
time correctly:

- **`checkpoint_supervision_mismatch`** — the assessable-skin ROI head had
  positive cells but no negatives, because the pilot declared the whole frame
  as assessable skin. Fixed by using an elliptical face mask, so the corners of
  a selfie are no longer claimed to be skin.
- **`checkpoint_class_support_mismatch`** — the release advertised active-acne
  subtyping and post-inflammatory subtyping, but the weak detector only ever
  produces one subtype in each family. A release cannot expose a class that had
  zero positive training rows. Fixed by narrowing the declared capability to
  what the labels actually support.
- **Annotation contract violations** — post-inflammatory findings recorded as
  raised rather than flat, and lesions overhanging the assessable mask.

None of these were worked around. In each case the declaration was corrected to
match reality, which is the entire point of the receipt chain: the model cannot
claim a capability its training run did not earn.
