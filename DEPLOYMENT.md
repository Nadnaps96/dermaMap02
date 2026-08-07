# Deployment handoff

For the developer standing this up on a URL.

## What this is

A face-photograph analysis app: a FastAPI backend and a React frontend. A
clinician uploads a photo and gets back mapped lesion locations, counts by
type, and a regional breakdown.

**There is no trained clinical model in this package.** Every clinical
judgement — what is a lesion, what type it is, what grade the case gets — comes
from a deterministic computer-vision detector with no learned weights.

One auxiliary model is used, and it makes no clinical judgement: a face
detector, used only to work out which part of the photograph is the patient so
that walls and clothing are not measured as skin. It is 232 KB, Apache-2.0,
pinned by hash, fetched once at container build, and optional — see "Face
localisation" below. No model file lives in the repository.

## Read this before you deploy

**Patients' faces will be uploaded to whatever you deploy.** That changes the
requirements from "put a demo online":

1. **Put it behind access control.** HTTP basic auth at the reverse proxy is
   the minimum. A public URL that accepts face photographs is a data-protection
   problem, and the images here are identifiable patients.
2. **Serve it over HTTPS only.** No plain HTTP.
3. **Do not add server-side image storage.** The API holds an upload in memory
   for the duration of the request and writes nothing to disk. Keep it that
   way unless a retention policy exists in writing.
4. **Turn off access logging of request bodies**, and confirm your host does
   not archive uploads.

If the intent is only to show one doctor, the lowest-risk option is to run it
on a laptop over the local network during the meeting rather than to publish
it. That needs no hosting at all — see "Run locally" below.

## Run locally (no deployment)

Requires Python 3.12 and Node 20+.

```bash
python -m venv .venv && .venv/bin/pip install -e ".[model,dev]"
npm --prefix apps/web install

# Face localisation weights: see "Face localisation" below. Optional, but the
# detector is materially better at rejecting skin-coloured backgrounds with it.
export DERMAMAP_FACE_DETECTOR_PATH=/path/to/face_detection_yunet_2023mar.onnx

# terminal 1 — API
DERMAMAP_ENABLE_IMAGE_ANALYSIS=true \
  .venv/bin/uvicorn dermamap_acnefusion.api:app --host 127.0.0.1 --port 8013

# terminal 2 — web
DERMAMAP_API_PROXY_TARGET=http://127.0.0.1:8013 npm --prefix apps/web run dev
```

Open `http://127.0.0.1:5173/`.

## Containers

```bash
DERMAMAP_INSTALL_MODEL_RUNTIME=true \
DERMAMAP_ENABLE_IMAGE_ANALYSIS=true \
docker compose up --build -d
```

`DERMAMAP_INSTALL_MODEL_RUNTIME=true` is **required**. The detector uses
PyTorch for its image filtering, and the base image excludes PyTorch to stay
small. Without it the API starts but analysis is unavailable.

The web container is nginx serving the built SPA; see `deploy/web.nginx.conf`
for the `/api` proxy. Add your auth and TLS at that layer.

## CORS and middleware

**No CORS configuration is needed.** nginx serves the frontend and proxies
`/api/` to the API on the same origin, and the frontend calls a relative
`/api` path, so the browser never makes a cross-origin request. The CSP in
`deploy/web.nginx.conf` pins `connect-src 'self'`, which enforces that.

Do not split the frontend and backend across different domains. That would
require adding CORS headers *and* loosening the CSP, for no benefit.

Security middleware is already in the nginx layer: CSP, `X-Content-Type-Options`,
`Referrer-Policy`, `Permissions-Policy`, and `client_max_body_size 20m`. Keep
that body limit in sync with `DERMAMAP_MAX_UPLOAD_BYTES`; if you raise one,
raise the other or uploads fail confusingly at the proxy.

## Access control — required before any public URL

Add basic auth to the nginx server block. Everything except the health check
sits behind it:

```nginx
location = /healthz {
    access_log off;
    default_type text/plain;
    return 200 "ok\n";
}

location /api/ {
    auth_basic "DermaMap";
    auth_basic_user_file /etc/nginx/.htpasswd;
    proxy_pass http://api:8000/;
    # ... existing proxy_set_header lines unchanged ...
}

location / {
    auth_basic "DermaMap";
    auth_basic_user_file /etc/nginx/.htpasswd;
    try_files $uri /index.html;
}
```

Generate the password file and mount it into the web container:

```bash
htpasswd -c ./deploy/.htpasswd doctor      # prompts for a password
# compose: mount it read-only into the web service
#   volumes:
#     - ./deploy/.htpasswd:/etc/nginx/.htpasswd:ro
```

Never commit `.htpasswd`. Send the doctor the URL and password over separate
channels.

## Deploying a URL the doctor opens on his own machine

The app needs PyTorch, so **Vercel, Netlify, Cloudflare Pages and Lambda cannot
run it** — they are static or serverless only. Don't start there.

Use `deploy/allinone.Dockerfile`. It builds the frontend and serves it from the
API, so one container answers both the UI and the API on one port and one
origin. That is what removes the need for CORS.

### Recommended: Fly.io

`fly.toml` in the repository root is ready to use. It pins the Mumbai region
(`bom`), because the uploads are Indian patient photographs.

```bash
fly launch --no-deploy --copy-config --name <your-app-name>
fly deploy
```

That yields `https://<your-app-name>.fly.dev`, with TLS terminated by Fly. The
machine suspends when idle and wakes on the first request, so a demo costs
close to nothing.

**Add access control before sending the link.** The simplest route is Cloudflare
Access in front of the Fly app, restricted to the doctor's email address. If you
would rather keep it self-contained, put the nginx basic-auth block above in
front using `deploy/web.Dockerfile` and `deploy/api.Dockerfile` as two services
instead of the all-in-one image.

### Alternatives

**A small VPS with Docker** — Hetzner, DigitalOcean, or an Indian provider such
as E2E Networks if the data must stay in-country. €4–6/month. Run the all-in-one
image behind Caddy for automatic TLS, plus the basic auth above.

**Render or Railway** — both take a Dockerfile directly and are quicker than a
VPS. Check the memory allowance: PyTorch on a full-resolution photograph needs
about 2 GB, and a 512 MB instance is killed mid-request.

**Cloudflare Tunnel** — worth knowing about even though it needs your machine
running. `cloudflared tunnel --url http://localhost:8000` publishes an HTTPS
link the doctor opens from anywhere, while the photographs are processed on your
laptop and never reach a third-party server. That is the strongest
data-residency position available, and it is the right choice for a one-off
meeting. It is not suitable if the doctor needs access at arbitrary times.

### Wherever it lands

Confirm the host does not archive request bodies, and keep the API's
in-memory-only handling — it currently writes no uploaded image to disk. Set a
memory limit of at least 2 GB.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `DERMAMAP_ENABLE_IMAGE_ANALYSIS` | `false` | Turns on the deterministic detector. Set `true`. |
| `DERMAMAP_FACE_DETECTOR_PATH` | empty | Path to the face-localisation weights. Set automatically by the all-in-one image. See "Face localisation" below. |
| `DERMAMAP_CLINIC_STORE_PATH` | empty | Directory for patient, visit, and review records. See "Clinic store" below. |
| `DERMAMAP_WEB_ROOT` | empty | Path to the built frontend. Set automatically by the all-in-one image. |
| `DERMAMAP_MAX_UPLOAD_BYTES` | `20971520` | Upload ceiling. Minimum 1024. |
| `DERMAMAP_ENV` | `development` | Reported in `/v1/model`. |
| `DERMAMAP_ENABLE_ANALYSIS` | `false` | Separate path for an approved trained release. Leave `false`. |
| `DERMAMAP_APPROVED_MODEL_PACKAGE` | empty | Path to a signed release package. Leave empty. |

The last two belong to the governed release pipeline, which has no approved
release yet. With both unset the app runs the deterministic detector, which is
what you want.

## Clinic store — read before enabling

Setting `DERMAMAP_CLINIC_STORE_PATH` turns a stateless analyser into a system
that holds patient names alongside clinical findings. That brings obligations
the stateless version did not have: lawful basis, retention limits, deletion on
request, and breach notification under India's DPDP Act 2023.

If you enable it:

- **Encrypt the disk.** Records are plaintext JSONL, which is fine on a laptop
  and not fine on a shared host.
- **Back it up somewhere equally protected**, or accept losing it.
- The store holds counts, measurements, and image hashes. **It never stores
  photographs.** Keep it that way — a breach then leaks a lesion count and a
  name rather than a face.
- `DELETE /v1/clinic/patients/{id}` erases the patient, their visits, and their
  reviews together. That endpoint is how an erasure request gets honoured, so
  do not remove it.

With the variable unset, the clinic routes do not exist and the app is the
stateless analyser. That is the right configuration for a demo.

## Face localisation

Skin segmentation is anchored on a located face. Without it, a chrominance skin
test cannot tell a cheek from a pink wall, a cardboard carton or a pink lace
collar — all of which pass every such test and touch the face at the jaw, so no
amount of shape filtering separates them. On the clinic archive one brick wall
inside the mask produced about eighty false "comedones" along its mortar lines.

The weights are `face_detection_yunet_2023mar.onnx` (YuNet, Apache-2.0, 232 KB),
registered as `opencv_zoo_yunet_2023mar` in `governance/source_registry.v1.json`
and pinned by SHA-256. They are **not** in the repository, because the
clean-room policy forbids weight files there. `deploy/allinone.Dockerfile`
fetches them at build time with a checksum, so the running container never
downloads anything.

To run outside that image, fetch the file once and point the variable at it:

```bash
curl -L -o yunet.onnx \
  https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
shasum -a 256 yunet.onnx   # must be 8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4
export DERMAMAP_FACE_DETECTOR_PATH=$PWD/yunet.onnx
```

**Absence is safe, not fatal.** If the file is missing, unreadable, or fails its
hash check, face localisation is disabled and segmentation falls back to a
geometric prior. Analysis still runs; it is just measurably worse at rejecting
skin-coloured backgrounds. The hash check is not advisory — a file that does not
match is refused rather than used.

## Request timeouts

Analysis is one long request, not a stream. `deploy/web.nginx.conf` allows 180 s;
do not lower it to the old 60 s. Full-resolution captures used to exceed that and
came back to the clinician as a 504 — which reads as "the app is broken" rather
than "the photograph was large". Current runtime is about 5 s median and under
9 s worst case on the clinic archive, so 180 s is headroom, not an expectation.

## The `/api` prefix

The frontend calls `/api/...`. The Vite dev server proxies that and strips the
prefix; when the API serves the built frontend itself there is no proxy, so the
API also accepts every route under `/api`. One build of the frontend therefore
works in dev, behind nginx, and in the single container. Do not "fix" this by
removing the normalisation — it is what makes the container deployment work.

## Endpoints

- `GET /health` — liveness
- `GET /v1/model` — runtime state
- `POST /v1/preflight` — validates an image without analysing it
- `POST /v1/analyze` — returns the evidence report

With a clinic store configured, additionally:

- `POST /v1/clinic/patients` — intake; refuses without recorded consent
- `GET /v1/clinic/patients/{id}` — record plus visit history
- `DELETE /v1/clinic/patients/{id}` — cascading erasure
- `POST /v1/clinic/visits` — record a visit against an analysis
- `GET /v1/clinic/patients/{id}/progress` — visit comparison, gated on capture comparability
- `POST /v1/clinic/reviews` — clinician corrections that become training labels
- `GET /v1/clinic/learning` — how close the review pool is to supporting a training run

## Verify before shipping

```bash
make verify   # lint, format, Python tests, web tests, typecheck, build, clean-room scan
```

`make verify` includes a clean-room scan that fails if any image file has been
added to the repository. Keep that passing: patient images belong in a separate
governed store, never in source control.

## What not to change

The report deliberately states that findings are pending clinical validation and
require clinician confirmation. The detector has known false positives on facial
hair and on skin-toned backgrounds, and has never been measured against
dermatologist marking. Removing that line would present an unvalidated tool as a
validated one to the clinician using it.

Equally, do not add a confidence percentage or accuracy figure to the UI. None
has been measured, and any number shown would be invented.
