# 1Cat-vLLM 1.6.1 for NVIDIA Volta GPUs (V100, V100S; SM70).
#
# 1Cat-vLLM is a fork of vLLM for Volta, Apache-2.0, by 1CatAI. Its project publishes the wheel but no image;
# this file builds one that can be rebuilt bit for bit in what it installs:
#   - the base image, by digest;
#   - Ubuntu packages, at fixed versions, from a dated snapshot of the archive;
#   - the 1Cat-vLLM wheel and every Python package, with their SHA-256 (requirements.txt), without resolving anything.
# The versions are those of an image built from the upstream Dockerfile on 2026-12-09 and validated on V100S GPUs.
#
# Differences from the upstream Dockerfile (1cat-vllm-1.6.1-docker.tar.gz): official mirrors, everything pinned,
# `vllm serve` as entrypoint instead of serve.sh (pass every option yourself), no VOLUME, no HEALTHCHECK
# (the compose file defines its own), and usage statistics off.
#
# Targets:
#   default  with the CUDA 12.8 compiler (cuda-nvcc), which some kernels use when they are first compiled;
#   runtime  the same without it (see README.md before using it).

# ubuntu:24.04 (24.04.5)
FROM ubuntu@sha256:168a88cc61bdd95c8f871e3903d4e0a525e340c2b28a70dadd6d1503ecc7c391 AS runtime

ARG ONECAT_VERSION=1.6.1
ARG ONECAT_SHA256=ce17a40c620246912aabbce92dd018ce70fb99dbfb408ac8c7f8acc3260bac5e
# The Ubuntu archive as it was when the validated image was built. The snapshot service is HTTPS only, so
# ca-certificates comes first from the base image's own sources, and is then pinned like the rest.
ARG UBUNTU_SNAPSHOT=20261209T150000Z

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONUNBUFFERED=1 \
    NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=1

# gcc and g++: torch.compile and Triton compile host code at the first start. curl: health checks.
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates \
 && sed -i "s|http://archive.ubuntu.com/ubuntu|https://snapshot.ubuntu.com/ubuntu/${UBUNTU_SNAPSHOT}|; \
            s|http://security.ubuntu.com/ubuntu|https://snapshot.ubuntu.com/ubuntu/${UBUNTU_SNAPSHOT}|" \
        /etc/apt/sources.list.d/ubuntu.sources \
 && apt-get update \
 && apt-get install -y --no-install-recommends --allow-downgrades \
      python3.12=3.12.3-1ubuntu0.18 python3.12-venv=3.12.3-1ubuntu0.18 python3.12-dev=3.12.3-1ubuntu0.18 \
      gcc=4:13.2.0-7ubuntu1 g++=4:13.2.0-7ubuntu1 curl=8.5.0-2ubuntu10.16 \
      ca-certificates=20261130ubuntu0.24.04.1 libgl1=1.7.0-1build1 libglib2.0-0t64=2.80.0-6ubuntu3.10 \
 && rm -rf /var/lib/apt/lists/*

RUN python3.12 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH

COPY requirements.txt /tmp/requirements.txt
RUN wheel="1cat_vllm-${ONECAT_VERSION}+cu128-cp312-cp312-linux_x86_64.whl" \
 && curl -fsSL -o "/tmp/$wheel" \
      "https://github.com/1CatAI/1CatRT/releases/download/v${ONECAT_VERSION}/$(echo "$wheel" | sed 's/+/%2B/')" \
 && echo "${ONECAT_SHA256}  /tmp/$wheel" | sha256sum -c - \
 && pip install --require-hashes --no-deps -r /tmp/requirements.txt \
 && pip install --no-deps "/tmp/$wheel" \
 && pip check \
 && rm "/tmp/$wheel" /tmp/requirements.txt

# No GPU at build time: check the install without importing CUDA modules.
RUN python -c "import importlib.metadata as m; assert m.version('1cat-vllm') == '${ONECAT_VERSION}+cu128'" \
 && command -v vllm

LABEL org.opencontainers.image.title="vllm-volta" \
      org.opencontainers.image.description="1Cat-vLLM ${ONECAT_VERSION} for NVIDIA Volta GPUs (SM70)" \
      org.opencontainers.image.version="${ONECAT_VERSION}" \
      org.opencontainers.image.licenses="Apache-2.0"
EXPOSE 8000
ENTRYPOINT ["vllm", "serve"]

FROM runtime AS default
# The CUDA 12.8 compiler and runtime headers, the toolkit of the wheel: TileLang kernels (FlashQLA GDN prefill)
# compile with nvcc at their first use, and pip's nvidia-cuda-nvcc-cu12 ships only ptxas.
RUN curl -fsSL -o /tmp/cuda-keyring.deb \
      https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb \
 && echo "d2a6b11c096396d868758b86dab1823b25e14d70333f1dfa74da5ddaf6a06dba  /tmp/cuda-keyring.deb" | sha256sum -c - \
 && dpkg -i /tmp/cuda-keyring.deb && rm /tmp/cuda-keyring.deb \
 && apt-get update \
 && apt-get install -y --no-install-recommends cuda-nvcc-12-8=12.8.93-1 cuda-cudart-dev-12-8=12.8.90-1 \
 && rm -rf /var/lib/apt/lists/*
ENV CUDA_HOME=/usr/local/cuda-12.8
ENV PATH=$CUDA_HOME/bin:$PATH
