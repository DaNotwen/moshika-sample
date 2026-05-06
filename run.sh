#!/usr/bin/env bash
# Run the Moshi Test App
# Usage: ./run.sh [--q8] [--context N] [--port 8998] [--device cuda] [--hf-repo <repo>]
#        ./run.sh --dry-run [--random] [--context N]
#
# Default model: kyutai/moshika-pytorch-bf16 (BF16, recommended on sm_87 / Jetson AGX Orin)
#
# --q8          Switch to kyutai/moshika-pytorch-q8 (INT8). Not recommended on this device —
#               bitsandbytes INT8 kernels run ~3× slower than BF16 on sm_87.
#
# --context N   KV-cache context window in tokens (default 1024 ≈ 82 s at 80 ms/frame).
#               Reducing from the model default of 3000 saves ~11 ms/step on Jetson AGX
#               Orin by cutting attention KV reads from 1.57 GB → 0.13 GB per step.
#
# --dry-run     Latency measurement with Helium-1-2B temporal transformer.
#               Downloads kyutai/helium-1-preview-2b (~4.4 GB, cached after first run).
#               --random: skip download, use random weights (same timing, instant startup).

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
VENV="$PROJECT_ROOT/venv"

if [[ ! -d "$VENV" ]]; then
  echo "[ERROR] venv not found at $VENV"
  exit 1
fi

source "$VENV/bin/activate"

# ── --dry-run mode: latency benchmark with Helium-1-2B temporal transformer ──
for arg in "$@"; do
  if [[ "$arg" == "--dry-run" ]]; then
    # Pass remaining args (e.g. --random, --context N) but strip --dry-run itself.
    remaining=()
    for a in "$@"; do [[ "$a" != "--dry-run" ]] && remaining+=("$a"); done
    echo "==================================="
    echo "  MOSHI DRY-RUN LATENCY BENCHMARK"
    echo "  Helium-1-preview-2b Temporal Transformer"
    echo "==================================="
    echo ""
    exec python "$SCRIPT_DIR/latency_dry_run.py" "${remaining[@]}"
  fi
done

# Detect flags in args for the banner (server.py handles the actual flags)
MODEL_LABEL="kyutai/moshika-pytorch-bf16  (BF16 — default)"
CONTEXT_LABEL="1024 (default)"
for arg in "$@"; do
  [[ "$arg" == "--q8" ]] && MODEL_LABEL="kyutai/moshika-pytorch-q8  (INT8 — not recommended)"
done
# Walk args to find --context value
args=("$@")
for i in "${!args[@]}"; do
  if [[ "${args[$i]}" == "--context" ]]; then
    next=$((i + 1)); CONTEXT_LABEL="${args[$next]}"
  fi
done

echo "==================================="
echo "  MOSHI TEST APP"
echo "==================================="
echo "  Model:   $MODEL_LABEL"
echo "  Context: $CONTEXT_LABEL tokens"
echo "  Server:  http://localhost:8998"
echo "==================================="
echo ""

# All args forwarded to server.py, so you can override any default from here.
python "$SCRIPT_DIR/server.py" \
  --host localhost \
  --port 8998 \
  "$@"
