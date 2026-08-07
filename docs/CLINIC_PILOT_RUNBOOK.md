# Clinic research pilot runbook

**Status:** research pilot only  
**Not a clinical diagnosis. Not a clinical accuracy claim.**

This path lets a clinic upload face photographs, inspect model evidence boxes,
and record Agree / Disagree / Unsure feedback. The current training path uses
**weak machine labels** on the customer archive, so qualitative clinician review
is required before any business claim about accuracy.

## What the clinic gets

1. Local web UI to upload a face photo
2. API that returns visible acne-like evidence locations (when a research package is loaded)
3. Per-finding Agree / Disagree / Unsure controls
4. Exportable review JSON for offline scoring

## Honest limitations

- Customer archive photos are **unlabeled**
- Pilot training uses **heuristic weak labels**, not dermatologist gold labels
- Operating point is **not locked** against a clinician-adjudicated test set
- Do **not** tell clinicians or customers that the system is clinically accurate
- Use this pilot only to answer: “Does this look useful enough to continue labeling?”

## Build a research package (laptop / workstation)

```bash
cd /path/to/dermamap-acne-fusion
source .venv/bin/activate

# Small smoke (minutes)
python -m dermamap_acnefusion.research_pilot.cli all \
  --workspace /tmp/dm-clinic-pilot \
  --archive-root data/archive \
  --max-images 24 \
  --epochs 2 \
  --global-side-px 128 \
  --tile-side-px 64 \
  --max-tiles 16 \
  --release-id research-pilot-customer-archive-v1 \
  --package-root /tmp/dm-clinic-pilot/release-package

# Full archive (longer): omit --max-images and raise epochs carefully
```

## Run API + website locally

```bash
export DERMAMAP_APPROVED_MODEL_PACKAGE=/tmp/dm-clinic-pilot/release-package
export DERMAMAP_ENABLE_ANALYSIS=true
export DERMAMAP_RESEARCH_PILOT_TRUST=true   # research pilot trust root only
export DERMAMAP_INSTALL_MODEL_RUNTIME=true

# API
python -m uvicorn dermamap_acnefusion.api.app:app --host 127.0.0.1 --port 8000

# Web (second terminal)
cd apps/web
npm install
npm run dev -- --host 127.0.0.1 --port 5173
```

Open:

**http://127.0.0.1:5173**

Check model readiness:

```bash
curl -s http://127.0.0.1:8000/v1/model/status | python -m json.tool
```

`analysis_enabled` must be `true` before clinic testing.

## Clinic test protocol (30–60 min)

1. Capture / select 20–40 face photos (front + left + right if available)
2. Upload each photo in the web UI
3. For every shown box, clinician marks **Agree / Disagree / Unsure**
4. Add short session notes (lighting, makeup, skin tone issues)
5. Click **Export review JSON** and save the file
6. Optionally repeat with hard cases (scars, PIH, beard, glasses, low light)

## What success looks like for this pilot

- UI is usable by clinic staff without engineering help
- Model returns some boxes on typical acne photos (not always empty / not random noise everywhere)
- Clinician agreement is directionally positive enough to justify a **labeled** follow-on set
- No one confuses the pilot with a cleared medical device or diagnosis product

## What to collect next (to protect the deal)

1. Written use authority for the customer archive
2. Dermatologist boxes/labels on a held-out patient group
3. Frozen evaluation package with real metrics (precision/recall by class)
4. Only then discuss quantitative accuracy claims

## Security / privacy

- Prefer offline / clinic-local deployment
- Do not upload identifiable patient photos to public cloud without agreements
- Treat exported review JSON as sensitive
