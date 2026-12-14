#!/bin/sh
# quantize-qwen4-nvfp4.sh - self-quantize OFFICIAL Qwen4-35B-A3B weights to a
# mixed NVFP4/FP8/BF16 checkpoint vLLM can load, using NVIDIA Model Optimizer.
#
# WHY SELF-QUANTIZE: a community quant is untrusted code + data. .bin/.pth are
# Python pickle (arbitrary code at load), trust_remote_code runs the repo's .py
# as you, and weights can be poisoned undetectably. This trusts ONLY the official
# vendor weights and builds the NVFP4 checkpoint yourself - safetensors only,
# trust_remote_code off during quantization.
#
#   quantize-qwen4-nvfp4.sh <official-hf-repo-id> <output-dir>
# e.g.
#   quantize-qwen4-nvfp4.sh Qwen/Qwen4-35B-A3B ./qwen4-35b-a3b-nvfp4
#
# Env overrides:
#   CALIB=<hf dataset>   calibration set (default: cnn_dailymail)
#   RECIPE_FILE=<path>   mixed recipe YAML (default: recipes/qwen4-mixed-vllm.yaml
#                        next to this repo)
#   MODELOPT_DIR=<path>  checkout of NVIDIA/Model-Optimizer (default ~/src/Model-Optimizer)
#   DL_DIR=<path>        where official weights download (default <output-dir>.src)
#   GPU_MAX_GB/CPU_MAX_GB  unified-memory budget (defaults 96/24; see below)
#
# Run on the Blackwell box (needs the GPU + CUDA). FIRST TIME, build the isolated
# quant venv (keeps a serving env clean):
#   quantize-qwen4-nvfp4.sh --bootstrap
#   . ~/.venv-quant/bin/activate
#   quantize-qwen4-nvfp4.sh Qwen/Qwen4-35B-A3B ./qwen4-35b-a3b-nvfp4
set -eu

HERE="$(cd "$(dirname "$0")" && pwd)"

# --- bootstrap: build the isolated quant venv, then exit ---------------------
# Jetson/JetPack torch is a special aarch64+CUDA build you must NOT replace with a
# pip wheel, so the venv uses --system-site-packages to INHERIT it. transformers
# from source because Qwen4 (qwen4_moe) is newer than any release; modelopt[hf]
# caps transformers below what Qwen4 needs, so we override that cap.
if [ "${1:-}" = "--bootstrap" ]; then
  VENV="${VENV_QUANT:-$HOME/.venv-quant}"
  echo "== bootstrapping quant venv at $VENV (inherits system torch) =="
  MODELOPT_PIN="${MODELOPT_PIN:-nvidia-modelopt[torch,hf]==0.49.0}"
  DEPS="huggingface_hub[hf_xet] datasets $MODELOPT_PIN"
  TFM='git+https://github.com/huggingface/transformers.git'
  if command -v uv >/dev/null 2>&1; then
    uv venv --system-site-packages "$VENV"
    OVR="$VENV/.transformers-override.txt"
    printf 'transformers @ %s\n' "$TFM" > "$OVR"
    # shellcheck disable=SC2086
    uv pip install --python "$VENV/bin/python" -U --override "$OVR" $DEPS "transformers @ $TFM"
    uv pip install --python "$VENV/bin/python" -U "fla-core>=0.5.2" \
      || echo "!! fla-core not installed (optional; linear-attn falls back to a slower path)"
  else
    python3 -m venv --system-site-packages "$VENV"
    "$VENV/bin/pip" install -U pip
    # shellcheck disable=SC2086
    "$VENV/bin/pip" install -U $DEPS
    "$VENV/bin/pip" install -U "$TFM"
    "$VENV/bin/pip" install -U "fla-core>=0.5.2" \
      || echo "!! fla-core not installed (optional; linear-attn falls back to a slower path)"
  fi
  echo "Done. Now:  . $VENV/bin/activate  &&  $0 <repo-id> <output-dir>"
  exit 0
fi

REPO="${1:?usage: quantize-qwen4-nvfp4.sh <official-hf-repo-id> <output-dir>  |  --bootstrap}"
OUT="${2:?need an output dir}"
CALIB="${CALIB:-cnn_dailymail}"
MODELOPT_DIR="${MODELOPT_DIR:-$HOME/src/Model-Optimizer}"
DL_DIR="${DL_DIR:-${OUT}.src}"
RECIPE_FILE="${RECIPE_FILE:-$HERE/../recipes/qwen4-mixed-vllm.yaml}"
[ -f "$RECIPE_FILE" ] || { echo "ERROR: recipe not found: $RECIPE_FILE"; exit 1; }

echo "== self-quantize $REPO -> mixed recipe ($RECIPE_FILE) -> $OUT =="

# --- 0. preflight deps -------------------------------------------------------
missing=""
need() { python3 -c "import $1" 2>/dev/null || missing="$missing $2"; }
need huggingface_hub "huggingface_hub[hf_xet]"
need modelopt.torch  "nvidia-modelopt[torch,hf]==0.49.0"
need transformers    "git+https://github.com/huggingface/transformers.git (Qwen4 needs source)"
need datasets        "datasets"
need torch           "torch (Jetson: inherit via --system-site-packages, do NOT pip-install)"
if [ -n "$missing" ]; then
  echo "Missing Python deps:$missing"
  echo "Set up the quant venv:  $0 --bootstrap  &&  . ${VENV_QUANT:-$HOME/.venv-quant}/bin/activate"
  exit 1
fi
python3 -c 'import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)' 2>/dev/null \
  || echo "!! WARNING: torch.cuda.is_available() is False - quantization needs the GPU."
if command -v hf >/dev/null 2>&1; then HF="hf"
elif command -v huggingface-cli >/dev/null 2>&1; then HF="huggingface-cli"
else echo "huggingface_hub CLI not on PATH (export the venv's bin)"; exit 1; fi

# --- 1. fetch OFFICIAL weights, SAFETENSORS ONLY (no pickle) ------------------
mkdir -p "$DL_DIR"
echo "-- downloading official weights to $DL_DIR"
"$HF" download "$REPO" --local-dir "$DL_DIR"
echo "-- pruning any pickle-format weights (never loaded; removed pre-quantize)"
find "$DL_DIR" -type f \( -name '*.bin' -o -name '*.pt' -o -name '*.pth' \
  -o -name '*.ckpt' -o -name '*.msgpack' -o -name '*.h5' \) -print -delete
if ! find "$DL_DIR" -name '*.safetensors' -print -quit | grep -q .; then
  echo "ERROR: no *.safetensors under $DL_DIR (gated repo? run 'hf auth login'; or"
  echo "       repo ships only pickle weights, which we refuse)."
  exit 2
fi

# --- 1b. confirm this really is a Qwen4 MoE ----------------------------------
if [ -f "$DL_DIR/config.json" ] && ! grep -q '"qwen4_moe"' "$DL_DIR/config.json" 2>/dev/null; then
  echo "!! WARNING: $REPO config.json is not model_type qwen4_moe. This recipe is"
  echo "!! Qwen4-specific; results on another arch are undefined."
fi

# --- 2. fetch the ModelOpt PTQ example, pinned to the installed version ------
if [ ! -d "$MODELOPT_DIR/.git" ]; then
  echo "-- cloning NVIDIA/Model-Optimizer to $MODELOPT_DIR"
  git clone --depth 1 https://github.com/NVIDIA/Model-Optimizer "$MODELOPT_DIR"
fi
want="$(python3 -c 'import modelopt,sys; sys.stdout.write(getattr(modelopt,"__version__",""))' 2>/dev/null || true)"
if [ -n "$want" ]; then
  for ref in "$want" "v$want"; do
    if git -C "$MODELOPT_DIR" fetch -q --depth 1 origin "refs/tags/$ref" 2>/dev/null; then
      git -C "$MODELOPT_DIR" -c advice.detachedHead=false checkout -q -f FETCH_HEAD \
        && { echo "-- examples pinned to modelopt $ref"; break; }
    fi
  done
fi
PTQ="$(find "$MODELOPT_DIR" -type f -name hf_ptq.py 2>/dev/null | head -n1)"
[ -n "$PTQ" ] || { echo "ERROR: hf_ptq.py not found under $MODELOPT_DIR"; exit 3; }
PTQ_DIR="$(dirname "$PTQ")"
echo "-- using PTQ script: $PTQ"
if [ -e "$PTQ_DIR/configs/ptq" ] || [ -e "$PTQ_DIR/configs/numerics" ]; then
  echo "!! WARNING: $PTQ_DIR/configs may shadow builtin recipe imports; move it aside."
fi

# --- 3. memory placement on unified memory -----------------------------------
# On a Jetson (unified LPDDR5X, single "GPU"), nvml reports GPU memory as "Not
# Supported", so device_map="auto" sees ~0 free GPU memory and offloads to DISK.
# The fix is an EXPLICIT GiB budget. CRITICAL: GPU+CPU budget MUST cover the full
# BF16 model (~106 GiB) - a below-model budget spills to disk offload, which
# calibrates at ~16 s/it AND then OOM-kills the HF export ("Killed"), discarding
# the run. On unified memory both budgets draw from the SAME pool, so their SUM
# is what matters. Even covering, the export peak can exceed the pool - back it
# with NVMe swap first:
#   sudo fallocate -l 96G /var/swap-quant && sudo chmod 600 /var/swap-quant \
#     && sudo mkswap /var/swap-quant && sudo swapon /var/swap-quant
#   # ...run...   then: sudo swapoff /var/swap-quant && sudo rm -f /var/swap-quant
GPU_MAX_GB="${GPU_MAX_GB:-96}"
CPU_MAX_GB="${CPU_MAX_GB:-24}"
OFFLOAD_DIR="${OFFLOAD_DIR:-$OUT/.offload}"
mkdir -p "$OUT" "$OFFLOAD_DIR"
BUDGET_GIB=$(( GPU_MAX_GB + CPU_MAX_GB ))
MODEL_GIB="$(du -sBG "$DL_DIR" 2>/dev/null | awk '{gsub(/[^0-9]/,"",$1); print $1+0}')"
echo "-- placement: explicit budget GPU=${GPU_MAX_GB}GiB CPU=${CPU_MAX_GB}GiB (sum ${BUDGET_GIB}GiB)"
echo "   model on disk: ${MODEL_GIB:-?}GiB; both budgets draw from the same unified pool"
if [ -n "$MODEL_GIB" ] && [ "$MODEL_GIB" -gt 0 ] && [ "$BUDGET_GIB" -le "$MODEL_GIB" ]; then
  echo "ERROR: budget sum ${BUDGET_GIB}GiB does not exceed the ${MODEL_GIB}GiB model."
  echo "       Raise GPU_MAX_GB/CPU_MAX_GB (same pool) after freeing RAM, and add swap."
  exit 1
fi
if ! swapon --show 2>/dev/null | grep -q .; then
  echo "!! no swap active. The export step can spike past the pool and get OOM-killed."
  echo "!! Add an NVMe swapfile first (see the SWAP note in this script's placement comment)."
fi

# --- 4. quantize -> unified HF checkpoint ------------------------------------
echo "-- quantizing (uses the GPU; takes a while)"
# shellcheck disable=SC2086
( cd "$PTQ_DIR" && python3 hf_ptq.py \
  --pyt_ckpt_path "$DL_DIR" \
  --recipe "$RECIPE_FILE" \
  --export_fmt hf \
  --export_path "$OUT" \
  --dataset "$CALIB" \
  --batch_size "${BATCH:-1}" \
  --offload_folder "$OFFLOAD_DIR" \
  --max_gpu_memory_gb "$GPU_MAX_GB" \
  --max_cpu_memory_gb "$CPU_MAX_GB" )
# Flags are for modelopt 0.49.0 (--recipe replaces --qformat; --dataset not
# --calib_dataset; --export_fmt hf gives a vLLM-loadable checkpoint). --batch_size
# 1 pins calibration to one sample (default 0 auto-probes and spikes memory).
# Re-check these against your installed modelopt if you bump the version.

# --- 5. verify + how to load -------------------------------------------------
echo "== done. output in $OUT =="
[ -f "$OUT/hf_quant_config.json" ] && echo "-- hf_quant_config.json present (vLLM auto-detects)." \
  || echo "!! hf_quant_config.json missing - check the export."
python3 -c "import json;q=json.load(open('$OUT/config.json'))['quantization_config'];\
print('algo=',q.get('quant_algo'));\
ig=q.get('ignore',q.get('exclude_modules',[]));\
print('indexer kept BF16:', any('indexer' in x for x in ig));\
print('HC kept BF16:', any('hyper_connection' in x for x in ig))" 2>/dev/null || true
cat <<EOF

Serve in vLLM (leave --quantization OFF; mixed config auto-detects):
  vllm serve $OUT --trust-remote-code --kv-cache-dtype fp8 ...
For unified memory, re-shard the PLE and add --engram-config '{"disk_offload":true}'
  python3 $HERE/reshard-ple.py $OUT ${OUT}-ple512
See docs/serving.md. Record the source commit of $REPO for provenance; then you
can delete $DL_DIR to reclaim space.
EOF
