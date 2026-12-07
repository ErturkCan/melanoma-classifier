# CPU-only image for batch inference with predict.py.
#
#   docker build -t melanoma-classifier .
#   docker run --rm -v "$PWD/models:/models:ro" -v "$PWD/images:/images:ro" \
#       melanoma-classifier --folder /images --onnx /models/fold1.onnx
#
# Checkpoints and images are mounted at run time, never baked into the image.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    NO_ALBUMENTATIONS_UPDATE=1 \
    HF_HUB_OFFLINE=1

WORKDIR /app

COPY requirements.txt requirements-dev.txt ./
RUN pip install -r requirements.txt "$(grep '^onnxruntime==' requirements-dev.txt)" \
        --extra-index-url https://download.pytorch.org/whl/cpu

COPY configs/ configs/
COPY data/ data/
COPY models/ models/
COPY utils/ utils/
COPY predict.py train.py ./

RUN useradd --create-home --uid 10001 app
USER app

ENTRYPOINT ["python", "predict.py"]
CMD ["--help"]
