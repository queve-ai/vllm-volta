# vLLM for NVIDIA Volta GPUs

An image of [1Cat-vLLM](https://github.com/1CatAI/1Cat-vLLM) 1.6.1, an engine made from [vLLM](https://vllm.ai) for the GPUs of the Volta
generation, such as the V100. The official images of vLLM do not support them.

> [!WARNING]
> **Work in progress**: there is no image yet.

## Which version, and why

It is always 1.6.1, which is the last one with the license Apache 2.0. From the 2.0 on, it is another engine, 1CatRT, whose license is not open
source.

This is not a fork: the code of the engine is not changed. The release [`upstream-1.6.1`](https://github.com/queve-ai/vllm-volta/releases/tag/upstream-1.6.1)
has a copy of its code and of its package, in case they are no longer published.

## License

[Apache License 2.0](LICENSE), as 1Cat-vLLM 1.6.1. The components of the image have their own ones.
