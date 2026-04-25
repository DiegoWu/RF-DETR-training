# Docker image for fine-tuning RF-DETR on CHTC (or any HTCondor cluster).
#
# Build & push:
#   docker build -t <dockerhub-user>/rfdetr-train:latest -f docker/Dockerfile .
#   docker push    <dockerhub-user>/rfdetr-train:latest
#
# The image contains only dependencies — your code is transferred in at job
# submit time via transfer_input_files. This keeps the image small and lets
# you iterate on code without rebuilding.

# CUDA is x86-only. Apple Silicon Macs must cross-build for amd64.
# Build with:  docker buildx build --platform linux/amd64 ...
FROM --platform=linux/amd64 pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Libraries rfdetr / supervision / opencv need at import time.
RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
        wget \
        ca-certificates \
        libgl1 \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/requirements.txt
RUN pip install --upgrade pip \
 && pip install -r /tmp/requirements.txt \
 && pip install "rfdetr[train,loggers,metrics,onnxexport]"

WORKDIR /workspace
