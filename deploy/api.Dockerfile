FROM python:3.12-slim

ARG DERMAMAP_INSTALL_MODEL_RUNTIME=false

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /srv/dermamap

COPY pyproject.toml README.md ./
COPY src ./src

# The model extra is installed from PyTorch's CPU wheel index. Default PyPI
# resolves the CUDA build and pulls roughly 2 GB of GPU libraries that can
# never be used here: inference is CPU-only by design. The CPU wheels cut the
# image to a size that deploys on an ordinary small instance.
RUN if [ "$DERMAMAP_INSTALL_MODEL_RUNTIME" = "true" ]; then \
        pip install --no-cache-dir \
            --index-url https://download.pytorch.org/whl/cpu \
            --extra-index-url https://pypi.org/simple \
            ".[model]"; \
    else \
        pip install --no-cache-dir .; \
    fi \
    && addgroup --system dermamap \
    && adduser --system --ingroup dermamap --home /nonexistent dermamap

USER dermamap

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"]

CMD ["uvicorn", "dermamap_acnefusion.api:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
