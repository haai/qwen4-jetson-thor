#!/usr/bin/env python3
# reshard-ple.py - split the Qwen4Exp PLE n-gram table(s) into the per-shard
# layout vLLM's engram loader requires, WITHOUT re-quantizing anything.
#
# Why: vLLM loads the PLE one of three ways (resident / cpu_offload /
# disk_offload). The disk_offload path creates a 0-row device param and streams
# rows from the checkpoint, so it ONLY accepts the table pre-split as
#   ...ple_embedding.ngram_embedding.shard_<i>.weight
# shards. A standard export writes ONE unsharded
#   ...ple_embedding.ngram_embedding.weight
# which loads fine resident/cpu_offload but makes disk_offload crash with
#   "size of tensor a (0) must match ... b (160003584)".
#
# The shard COUNT must equal the model's split_ngram_parts (config, default 512),
# which vLLM reads identically in every mode - so a 512-way sharded checkpoint
# loads under resident, cpu_offload AND disk_offload, bit-identical output in the
# resident case. That is what makes engram offload a pure runtime flag switch with
# no second checkpoint.
#
# This is a BF16-only re-layout. It does NOT change quant and does NOT quantize
# the PLE. Run in an env with torch + safetensors. Writes a NEW dir; never
# mutates the source.
#
#   python3 reshard-ple.py SRC_MODEL_DIR DST_MODEL_DIR [--parts N] [--dry-run]
#
# Then point your serve `--model` at DST (or replace SRC) - it is now the
# canonical checkpoint for every engram mode.

import argparse
import json
import os
import shutil
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

PLE_SUFFIX = "ple_embedding.ngram_embedding.weight"
FILE_BYTES_BUDGET = 4 * 1024**3  # ~4 GiB per emitted shard file -> bounded RAM
ST_METADATA = {"format": "pt"}


def find_split_ngram_parts(cfg, default=512):
    """vLLM does int(getattr(config, 'split_ngram_parts', 512)); the key can sit
    in a nested sub-config, so search the whole config.json for it."""
    hits = []

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k == "split_ngram_parts":
                    hits.append(v)
                else:
                    walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    walk(cfg)
    if not hits:
        return default, False
    if len({int(h) for h in hits}) > 1:
        sys.exit(f"ERROR: conflicting split_ngram_parts in config.json: {hits}")
    return int(hits[0]), True


def load_index(src):
    idx_path = os.path.join(src, "model.safetensors.index.json")
    if os.path.exists(idx_path):
        with open(idx_path) as fh:
            idx = json.load(fh)
        return idx["weight_map"], True
    # single-file checkpoint: synthesize a weight_map
    files = [f for f in os.listdir(src) if f.endswith(".safetensors")]
    if len(files) != 1:
        sys.exit(f"ERROR: no index.json and {len(files)} .safetensors files in {src}")
    wmap = {}
    with safe_open(os.path.join(src, files[0]), framework="pt") as f:
        for k in f.keys():
            wmap[k] = files[0]
    return wmap, False


def shard_plan(org_rows, parts):
    """Reproduce vLLM's math EXACTLY."""
    shard_size = (org_rows + parts - 1) // parts
    shards = []
    for i in range(parts):
        start = i * shard_size
        rows = max(0, min(shard_size, org_rows - start))
        if rows > 0:
            shards.append((i, start, rows))
    covered = sum(r for _, _, r in shards)
    if covered != org_rows:
        sys.exit(f"ERROR: shard plan covers {covered} of {org_rows} rows")
    return shard_size, shards


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--parts", type=int, default=None,
                    help="override split_ngram_parts (default: read from config.json, else 512)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    src, dst = os.path.abspath(args.src), os.path.abspath(args.dst)
    if os.path.realpath(src) == os.path.realpath(dst):
        sys.exit("ERROR: dst must differ from src (this never mutates src)")
    with open(os.path.join(src, "config.json")) as fh:
        cfg = json.load(fh)
    cfg_parts, cfg_had = find_split_ngram_parts(cfg)
    parts = args.parts if args.parts is not None else cfg_parts
    print(f"split_ngram_parts = {parts}"
          f" ({'config.json' if (cfg_had and args.parts is None) else 'default 512' if args.parts is None else 'override'})")

    weight_map, had_index = load_index(src)
    ple_keys = sorted(k for k in weight_map if k.endswith(PLE_SUFFIX))
    if not ple_keys:
        sys.exit(f"ERROR: no '*{PLE_SUFFIX}' tensor in {src} - nothing to reshard")
    ple_files = {weight_map[k] for k in ple_keys}
    print(f"PLE tensors to reshard: {len(ple_keys)}")

    # Inspect each PLE tensor's shape/dtype up front and build the plan.
    plans = {}
    for key in ple_keys:
        with safe_open(os.path.join(src, weight_map[key]), framework="pt") as f:
            sl = f.get_slice(key)
            shape = tuple(sl.get_shape())
            dtype = sl.get_dtype()
        if len(shape) != 2:
            sys.exit(f"ERROR: {key} is not 2-D: {shape}")
        ssz, shards = shard_plan(shape[0], parts)
        plans[key] = (shape, dtype, ssz, shards)
        print(f"  {key}\n    shape={shape} dtype={dtype} shard_size={ssz} "
              f"-> {len(shards)} non-empty shards")

    if args.dry_run:
        print("\n--dry-run: no files written.")
        return

    os.makedirs(dst, exist_ok=True)
    new_wmap = {}
    total_bytes = 0

    # 1) Copy every file that holds NO PLE tensor, byte-for-byte (fast, exact).
    for fn in sorted(set(weight_map.values()) - ple_files):
        shutil.copy2(os.path.join(src, fn), os.path.join(dst, fn))
    for k, fn in weight_map.items():
        if fn not in ple_files:
            new_wmap[k] = fn

    # 2) For each PLE-bearing file, re-emit its NON-PLE tensors (small) to a
    #    sibling file, dropping the unsharded PLE key.
    for fn in sorted(ple_files):
        extras = {}
        with safe_open(os.path.join(src, fn), framework="pt") as f:
            for k in f.keys():
                if k.endswith(PLE_SUFFIX):
                    continue
                extras[k] = f.get_tensor(k)
        if extras:
            out = fn  # keep the original filename for the leftovers
            save_file(extras, os.path.join(dst, out), metadata=ST_METADATA)
            for k, t in extras.items():
                new_wmap[k] = out
                total_bytes += t.numel() * t.element_size()
            print(f"  re-emitted {len(extras)} non-PLE tensors from {fn} -> {out}")

    # 3) Emit the PLE shards, grouped into ~4 GiB files to bound RAM.
    buf, buf_bytes, file_ix = {}, 0, 0

    def flush():
        nonlocal buf, buf_bytes, file_ix, total_bytes
        if not buf:
            return
        out = f"model-ple-{file_ix:05d}.safetensors"
        save_file(buf, os.path.join(dst, out), metadata=ST_METADATA)
        for k, t in buf.items():
            new_wmap[k] = out
            total_bytes += t.numel() * t.element_size()
        print(f"  wrote {out} ({len(buf)} shards, ~{buf_bytes/1024**3:.2f} GiB)")
        buf, buf_bytes, file_ix = {}, 0, file_ix + 1

    for key in ple_keys:
        prefix = key[: -len("weight")]  # "...ngram_embedding."
        shape, dtype, ssz, shards = plans[key]
        with safe_open(os.path.join(src, weight_map[key]), framework="pt") as f:
            sl = f.get_slice(key)
            for i, start, rows in shards:
                chunk = sl[start:start + rows, :]  # (rows,128), streamed, dtype kept
                if tuple(chunk.shape) != (rows, shape[1]):
                    sys.exit(f"ERROR: {key} shard {i} got {tuple(chunk.shape)}, "
                             f"expected {(rows, shape[1])}")
                nbytes = chunk.numel() * chunk.element_size()
                if buf_bytes + nbytes > FILE_BYTES_BUDGET and buf:
                    flush()
                buf[f"{prefix}shard_{i}.weight"] = chunk.contiguous()
                buf_bytes += nbytes
    flush()

    # 4) Copy everything else verbatim - plain files AND subdirectories
    #    (tokenizer-compat/, custom tokenizer .py, chat templates, etc.). Only the
    #    safetensors shards and the index are regenerated above. Subdirs matter:
    #    e.g. Qwen4 ships a tokenizer-compat/ dir; omitting it can break fallbacks.
    skip = set(weight_map.values()) | {"model.safetensors.index.json"}
    for fn in os.listdir(src):
        if fn in skip:
            continue
        s = os.path.join(src, fn)
        d = os.path.join(dst, fn)
        if os.path.isdir(s):
            shutil.copytree(s, d, dirs_exist_ok=True)
        elif os.path.isfile(s):
            shutil.copy2(s, d)

    # 5) Write the rebuilt index (always emit one, even if src was single-file).
    with open(os.path.join(dst, "model.safetensors.index.json"), "w") as fh:
        json.dump({"metadata": {"total_size": total_bytes},
                   "weight_map": dict(sorted(new_wmap.items()))}, fh, indent=2)

    # 6) Validate: every PLE table's shards cover exactly org_vocab_size, and no
    #    shard index >= parts (the two checks vLLM enforces at load).
    for key in ple_keys:
        prefix = key[: -len("weight")]
        shape, _, _, shards = plans[key]
        idxs = [i for i, _, _ in shards]
        assert all(f"{prefix}shard_{i}.weight" in new_wmap for i in idxs)
        assert max(idxs) < parts, f"shard index {max(idxs)} >= parts {parts}"
    print(f"\nOK: re-sharded {len(ple_keys)} PLE table(s) into <={parts} shards each.")
    print(f"total_size = {total_bytes/1024**3:.2f} GiB  ->  {dst}")
    print("Point your serve --model at this dir; engram offload is now a flag switch.")


if __name__ == "__main__":
    main()
