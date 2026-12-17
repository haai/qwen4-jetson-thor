# Qwen4-35B-A3B on NVIDIA Jetson AGX Thor

Scripts and recipes for running **Qwen4-35B-A3B** — a 35B-parameter multimodal
MoE with a ~40 GB per-layer-embedding (PLE) table — on a single **128 GB unified
memory** Jetson AGX Thor (Blackwell `sm_110`) under vLLM.

Self-quantize to mixed NVFP4/FP8, then stream the giant PLE table from NVMe so the
whole thing fits with room to spare — at ~45 tok/s and no measurable latency jitter.

> Full write-up / the story behind this: **[blog post](https://www.staffa.cloud/posts/qwen4-on-jetson-thor)**
> Quantized weights: **[Hugging Face](https://huggingface.co/cstaffa/Qwen4-35B-A3B-NVFP4)**

## What's here

```
scripts/
  quantize-qwen4-nvfp4.sh   self-quantize official BF16 -> mixed NVFP4/FP8 (modelopt)
  reshard-ple.py            split the PLE table for engram disk_offload (BF16 re-layout)
recipes/
  qwen4-mixed-vllm.yaml      the modelopt mixed-precision recipe
docs/
  serving.md                vLLM serve commands, engram offload, KV sizing
```

## Why self-quantize?

A community quant is untrusted code and data. Pickle weights run arbitrary code at
load, `trust_remote_code` runs the repo's Python as you, and weights can be
poisoned undetectably. These scripts trust **only the official Qwen weights** and
build the NVFP4 checkpoint locally — and they're public so you can reproduce the
result bit-for-bit and verify what you run.

## Quickstart

```bash
# 0. one-time: isolated quant venv (inherits the Jetson's CUDA torch)
scripts/quantize-qwen4-nvfp4.sh --bootstrap
. ~/.venv-quant/bin/activate

# 1. self-quantize (needs the GPU; add NVMe swap first — see the script's notes)
scripts/quantize-qwen4-nvfp4.sh Qwen/Qwen4-35B-A3B ./qwen4-35b-a3b-nvfp4

# 2. (unified memory only) re-shard the PLE so engram disk_offload can stream it
python3 scripts/reshard-ple.py ./qwen4-35b-a3b-nvfp4 ./qwen4-35b-a3b-nvfp4-ple512

# 3. serve — see docs/serving.md
vllm serve ./qwen4-35b-a3b-nvfp4-ple512 \
  --trust-remote-code --kv-cache-dtype fp8 \
  --engram-config '{"disk_offload":true}' ...
```

## The three gotchas this repo solves

1. **Plain `--qformat nvfp4` won't load.** Qwen4 MoE needs a mixed recipe (NVFP4
   experts, FP8 attention, BF16 for the QSA indexer / hyper-connections / PLE), or
   vLLM's `qwen4_exp` loader rejects it. → `recipes/qwen4-mixed-vllm.yaml`.
2. **`cpu_offload` is a no-op on unified memory.** The PLE's default offload moves
   40 GB into "host RAM" — which *is* GPU RAM on a Jetson. Use `disk_offload`
   (NVMe) instead. → `docs/serving.md`.
3. **`disk_offload` needs a pre-sharded PLE.** A standard export is unsharded and
   crashes disk_offload with a 0-row tensor error. Re-shard once (BF16 re-layout,
   not a re-quant); the result loads in every mode. → `scripts/reshard-ple.py`.

## Hardware / software

- NVIDIA Jetson AGX Thor, 128 GB unified LPDDR5X, Blackwell `sm_110`, JetPack 7
- vLLM with Qwen4 (`qwen4_exp`) support
- NVIDIA TensorRT Model Optimizer (`modelopt`) 0.49.0
- transformers from source (Qwen4 `qwen4_moe` is newer than any release)

Nothing here is Jetson-exclusive — the recipe and serve config work on any recent
Blackwell box; the PLE re-shard + `disk_offload` specifically address unified
memory, where you can't trade VRAM for host RAM.

## License

Apache-2.0 for the scripts in this repo (see `LICENSE`). The **Qwen4 model** is a
separate work by the Qwen team (Alibaba), also Apache-2.0 — comply with its license
and `NOTICE` when redistributing weights. See the Hugging Face model card.
