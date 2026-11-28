# End-to-end run: download -> preprocess -> surveillance models -> tests (CPU only)
# Override with --build-arg BASE_IMAGE=... to use a registry mirror.
ARG BASE_IMAGE=python:3.13-slim
FROM ${BASE_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY src/ src/
COPY tests/ tests/
COPY reports/data_manifest.json reports/data_manifest.json
COPY README.md .

# Keep outputs by mounting the reports directory (it must contain data_manifest.json,
# as the repository's reports/ does):
#   docker run --rm -v "$PWD/reports:/app/reports" nigeria-epidemic-surveillance-ml
CMD ["sh", "-c", "set -e; \
python src/download_data.py && \
python src/preprocess.py && \
python src/surveillance_model.py && \
python -m pytest -v"]
