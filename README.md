# vllm-volta

A ready-made container image of [1Cat-vLLM](https://github.com/1CatAI/1CatRT) **1.6.1** for NVIDIA **Volta** GPUs
(V100 and V100S, compute capability 7.0), which the official images of vLLM no longer support.

1Cat-vLLM is a fork of vLLM for Volta by 1CatAI, under the Apache License 2.0. Its project publishes the wheel and a
Dockerfile, but no image. This repository only builds and tests that image: it does not change the code of the engine.

```
docker pull queveai/vllm-volta:1.6.1
```

<!-- DIGEST: filled in after the validated build -->

## Why 1.6.1, and not 2.x

From 2.0.0 (December 2026), the upstream repository holds a different engine, 1CatRT, under a licence that is not open
source (`MITNC-1.0`, which excludes some companies). 1.6.1 (tag `v1.6.1`, commit `2e4c0605`) is the last
Apache-2.0 release. A copy of its wheel, its Docker files and its source code, with the full git history, is kept in
the release [`upstream-1.6.1`](../../releases/tag/upstream-1.6.1) of this repository, in case the originals disappear.

## What is pinned

Rebuilding gives the same software, not a newer one:

- the base image (`ubuntu:24.04`), by digest;
- the Ubuntu packages, at fixed versions, from a dated snapshot of the archive (`snapshot.ubuntu.com`);
- the 1Cat-vLLM wheel and every Python package, with their SHA-256 (`requirements.txt`, installed with
  `--require-hashes --no-deps`).

The versions are those of an image built from the upstream Dockerfile on 2026-12-09, which had already been
tested on V100S GPUs. Main pieces: Python 3.12, PyTorch 2.10.0 for CUDA 12.8, Triton 3.6.0, Transformers 5.27.0.

Differences from the upstream Dockerfile: official mirrors instead of mirrors in China; `vllm serve` as the
entrypoint instead of its `serve.sh` (pass every option yourself); no `VOLUME` (it left an anonymous volume at
every start) and no `HEALTHCHECK` (define yours); usage statistics off (`VLLM_NO_USAGE_STATS=1`); and no CUDA
compiler (below).

## Use

Requirements: an NVIDIA driver for CUDA 12.8 or later and the NVIDIA Container Toolkit.

```bash
docker run -d --gpus '"device=0,1"' --ipc=host --ulimit memlock=-1 --shm-size 8g \
  -p 127.0.0.1:8000:8000 -e VLLM_API_KEY \
  -v ~/.cache/huggingface:/root/.cache/huggingface -v vllm-compiled:/root/.cache/vllm \
  queveai/vllm-volta:1.6.1 \
  --model RadixArk/Qwen4-35B-A3B-NVFP4 -tp 2 --dtype half --trust-remote-code \
  --max-model-len 262144 --gpu-memory-utilization 0.90 --max-num-seqs 16 --max-num-batched-tokens 4096 \
  --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --speculative-config '{"method":"mtp","num_speculative_tokens":4}' \
  --default-chat-template-kwargs '{"enable_thinking":true}'
```

- **`--ulimit memlock=-1` is required** by 1.6.1: without it, some models keep part of their weights on disk instead of
  in pinned memory, and the first long request is several times slower.
- Keep `/root/.cache/vllm` in a volume: the first start compiles kernels for some minutes; later starts reuse them.

### With queve-nano

In [queve-nano](https://github.com/queve-ai/queve-nano), pass the image with `--image queveai/vllm-volta:1.6.1`
(by digest, better) and the options of the model with `--args`. The tested commands for each model are in its
[language models](https://github.com/queve-ai/queve-nano/blob/main/docs/product/administrators/language-models.md)
("V100S, 32 GB").

### Known problems of the engine, and how to avoid them

They are avoided with options; the code is not changed.

| Problem | What to do |
|---|---|
| Without `--max-num-seqs`, Qwen4 serves only 8 requests at once | Always set `--max-num-seqs` |
| It turns reasoning off by default for some models, without saying so | `--default-chat-template-kwargs '{"enable_thinking":true}'` |
| On two GPUs, it sometimes fails to start with `CUDA error: invalid argument` | Start it again (a restart policy does it) |
| Qwen3.5 9B hangs | `-e VLLM_1CAT_DISABLE_SM70_MTP_DEFAULTS=1` |
| No LoRA adapters on MoE models | Merge the adapter into the weights |

## Build

```bash
docker build -t vllm-volta:1.6.1 .
```

The workflow [`image`](.github/workflows/image.yml) builds it on GitHub Actions and pushes it to Docker Hub.

## What was tested

On V100S GPUs (32 GB), with the image built from this Dockerfile, started as queve-nano starts it (`vllm serve`,
`--scheduling-policy priority`, no capabilities, `no-new-privileges`, unlimited memlock, 8 GB of shared memory),
with the two models that its guide recommends: Qwen3.6 35B NVFP4 on one GPU and Qwen4 35B NVFP4 on two, with MTP.

| Check | Qwen3.6, 1 GPU | Qwen4, 2 GPUs |
|---|---|---|
| Chat, tool calls, reasoning (asked for and by default), a fact at the start of 18,000 tokens | Pass | Pass |
| Images | — (started text-only, as in the guide) | Pass |
| Priority: urgent requests (priority 0) in front of 32 queued normal ones (priority 10) | First token 0.24–0.25 s instead of 2.03 s | 9.6–11.5 s instead of 44–47 s |
| 22 requests of 45,000 tokens, normal and urgent: errors, incomplete answers, fact found | 0, 0, 22 of 22 | 0, 0, 22 of 22 |
| Reading speed (prefill), one request, 6,000 / 24,000 / 72,000 tokens | 2,750 / 971 / 358 tokens/s | 4,780 / 5,030 / 4,970 tokens/s |
| Writing speed, one request | 122 tokens/s | 118 tokens/s |
| Start until healthy (first start, compiling) | 190–280 s | 370–600 s |

<!-- LONG TEST: 8 hours with chat and agents, filled in after it -->

### Without the CUDA compiler

Unlike the upstream Dockerfile, the image does not install the CUDA compiler (`cuda-nvcc`, a developer tool that the
CUDA licence does not list as redistributable). On Volta, the engine can compile its TileLang kernels with NVRTC,
from the Python packages, instead: the image sets `VLLM_SM70_FLASHQLA_ORIGINAL_PREFILL=1` for that. Without the
variable and without `nvcc`, the engine falls back to a prebuilt kernel for the prefill of the GDN layers, and Qwen4
reads 16–18 % slower. With it, the speeds are those of an image with `nvcc` (with `nvcc`: Qwen4 4,750 / 5,040 /
4,965 tokens/s; Qwen3.6 2,750 / 971 / 358).

## Licences

This repository is under the Apache License 2.0, like 1Cat-vLLM. The image also contains software under other
licences, among them NVIDIA libraries and tools under the NVIDIA CUDA Toolkit End User License Agreement and other
NVIDIA licences (their texts are in the image, in `/usr/share/doc/` and in the `*.dist-info` folders of the Python
packages). By using the image you accept them.
