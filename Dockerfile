# Single-container deployment: the API serves both the analysis endpoints and
# the built frontend on one port and one origin.
#
# One origin is the point. It means no CORS configuration, no second service to
# deploy, and no chance of the browser being told to talk to a host the CSP
# forbids. Use deploy/api.Dockerfile plus deploy/web.Dockerfile instead if you
# want them scaled separately behind your own proxy.
#
#   docker build -t dermamap .
#   docker run -p 8000:8000 dermamap

FROM node:22-slim AS web
WORKDIR /build
COPY apps/web/package.json apps/web/package-lock.json ./
RUN npm ci
COPY apps/web/ ./
RUN npm run build


FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /srv/dermamap

COPY pyproject.toml README.md ./
COPY src ./src

# CPU-only PyTorch. Default PyPI resolves the CUDA build and drags in sixteen
# NVIDIA packages that cannot be used here — inference is CPU-only by design.
RUN pip install --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cpu \
        --extra-index-url https://pypi.org/simple \
        ".[model]" \
    && addgroup --system dermamap \
    && adduser --system --ingroup dermamap --home /nonexistent dermamap

COPY --from=web /build/dist ./web

# Face localisation weights (YuNet, Apache-2.0, ~230 KB), registered as
# opencv_zoo_yunet_2023mar in governance/source_registry.v1.json.
#
# Fetched here rather than committed because the clean-room policy forbids
# weight files in the repository, and verified by hash because a model that
# arrives over the network unverified is exactly what that policy exists to
# prevent. The build fails closed on a mismatch.
#
# Without this the API still runs: segmentation falls back to a geometric
# prior, which is measurably worse at rejecting skin-coloured backgrounds but
# is not a failure.
RUN mkdir -p /srv/dermamap/models \
    && python -c "\
import urllib.request, hashlib, sys; \
url='https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx'; \
path='/srv/dermamap/models/face_detection_yunet_2023mar.onnx'; \
urllib.request.urlretrieve(url, path); \
digest=hashlib.sha256(open(path,'rb').read()).hexdigest(); \
expected='8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4'; \
sys.exit(0) if digest==expected else (print(f'SHA256 mismatch: {digest}'),sys.exit(1))"

ENV DERMAMAP_ENV=production \
    DERMAMAP_ENABLE_IMAGE_ANALYSIS=true \
    DERMAMAP_WEB_ROOT=/srv/dermamap/web \
    DERMAMAP_FACE_DETECTOR_PATH=/srv/dermamap/models/face_detection_yunet_2023mar.onnx \
    PORT=8080

USER dermamap
EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s \
    CMD python -c "import urllib.request,os;urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",8080)}/health').read()"

CMD uvicorn dermamap_acnefusion.api:app --host 0.0.0.0 --port $PORT
