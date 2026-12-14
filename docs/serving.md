# Serving Qwen4-35B-A3B NVFP4 with vLLM

## Baseline (discrete GPU / ample memory)

```bash
VLLM_USE_FLASHINFER_MOE_FP4=1 \
vllm serve ./qwen4-35b-a3b-nvfp4 \
  --trust-remote-code \
  --max-model-len 262144 \
  --kv-cache-dtype fp8 \
  --kv-cache-memory-bytes 17179869184 \
  --max-num-seqs 64 \
  --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4
```

Key points:

- **`--quantization` stays OFF.** The checkpoint declares `quant_method=modelopt` /
  `quant_algo=MIXED_PRECISION`; vLLM auto-detects it. Forcing a value can mislabel
  a mixed checkpoint.
- **`--trust-remote-code` is required** for the native `Qwen4Tokenizer` (chat /
  tool / reasoning encoding). The model arch runs no remote code; the tokenizer
  does. Audit the tokenizer `.py` before serving.
- **`VLLM_USE_FLASHINFER_MOE_FP4=1`** — the MoE NVFP4 experts compile FlashInfer
  FP4 kernels (needs `ninja` + `nvcc`).
- **`--kv-cache-dtype fp8`** matches the checkpoint's FP8-cast KV.
- **Size `--kv-cache-memory-bytes` to hold one full `--max-model-len` sequence.**
  ~16 GiB (FP8) covers 256k. Too small fails at boot:
  `… KV cache is needed … estimated maximum model length N`. Explicit bytes skip
  profiling so co-resident models don't double-count.

## Unified memory (Jetson): the engram/PLE trick

Qwen4 carries a ~**40 GB BF16 PLE n-gram table** (one `160,003,584 × 128` tensor).
Resident, it pushes usage to ~103 GiB and fills a 128 GB box on its own.

vLLM's `engram` has three modes:

| Mode | PLE lives in | On unified memory |
|---|---|---|
| `cpu_offload` (default) | host RAM, via UVA | **no-op** — host RAM *is* GPU RAM |
| `disk_offload` | checkpoint on NVMe, streamed per step | **frees ~40 GB** ✅ |
| resident | device pool | fills the box |

Use `disk_offload`:

```bash
vllm serve ./qwen4-35b-a3b-nvfp4-ple512 ... \
  --engram-config '{"disk_offload":true}'
```

**Prerequisite — re-shard the PLE first.** `disk_offload` only loads a checkpoint
whose PLE is pre-split into `ngram_embedding.shard_<i>.weight` shards (count ==
`split_ngram_parts`, default 512). A standard export is unsharded and crashes:

```
RuntimeError: The size of tensor a (0) must match the size of tensor b (160003584)
```

Fix once (BF16 re-layout, not a re-quant — loads in *every* engram mode after):

```bash
python3 scripts/reshard-ple.py ./qwen4-35b-a3b-nvfp4 ./qwen4-35b-a3b-nvfp4-ple512
```

### Quoting the flag under systemd

If you launch vLLM from a systemd unit with an unbraced `$EXTRA_ARGS`, systemd
word-splits on whitespace and strips *unquoted* double-quotes. The engram JSON must
be single-quoted with **no interior space** to survive:

```
--engram-config '{"disk_offload":true}'
```

## Memory budget when co-residing another model

With `disk_offload`, qwen4's resident footprint drops to ~57–63 GiB, leaving room
for a second model. `--gpu-memory-utilization` is both the fraction reserved **and**
the free memory demanded at startup (`gmu × total`):

- With the PLE on disk, qwen4 needs only ~45 GiB on-device → **`--gpu-memory-utilization 0.45`** is enough.
- The old resident-PLE sizing (~0.60) demands more free memory than exists once a
  second model is up, and refuses to boot:
  `Free memory 64.03 … less than desired 0.6, 73.64 GiB`.
- Watch the boot log's reserved/used; nudge up if graph capture OOMs, down if lots
  stays free.

## Benchmark (reference)

Single-stream `vllm bench serve` (2048-in / 512-out) on Jetson AGX Thor,
`disk_offload` on, 256k context:

| Metric | Value |
|---|---|
| Mean / P99 time-per-output-token | 20.43 / 20.70 ms (flat, 1.3% tail) |
| Decode throughput | ~45 tok/s |
| Mean / P99 time-to-first-token | 858 / 947 ms |

Streaming the PLE from NVMe adds no measurable tail latency — lookups are tiny and
sparse, hot rows cache in the OS page cache.

Benchmark invocation (the tokenizer is custom, so point `--tokenizer` at the local
dir and pass `--trust-remote-code`):

```bash
vllm bench serve --backend openai --base-url http://127.0.0.1:8000 \
  --model qwen4-35b-a3b-nvfp4 --tokenizer ./qwen4-35b-a3b-nvfp4-ple512 \
  --trust-remote-code --max-concurrency 1 \
  --dataset-name random --num-prompts 20 --random-input-len 2048 --random-output-len 512
```
