#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python}"
PYTHON_RESOLVED="$(command -v "$PYTHON_BIN" || printf '%s' "$PYTHON_BIN")"
RUN_NAME="${RUN_NAME:-omnigaia120_batch1_w1_$(date +%Y%m%d_%H%M%S)}"

mkdir -p logs results/omnigaia

export HTTP_PROXY="${HTTP_PROXY:-}"
export HTTPS_PROXY="${HTTPS_PROXY:-}"
export ALL_PROXY="${ALL_PROXY:-}"
export http_proxy="${http_proxy:-$HTTP_PROXY}"
export https_proxy="${https_proxy:-$HTTPS_PROXY}"
export all_proxy="${all_proxy:-$ALL_PROXY}"
export OWL_PROXY="${OWL_PROXY:-$HTTP_PROXY}"
export OWL_ENABLE_BROWSER_TOOLKIT=0

"$PYTHON_RESOLVED" -u tools/run_omnigaia_parallel.py \
  --python "$PYTHON_RESOLVED" \
  --eval_config config_base/omnigaia120.json \
  --api_config config_base/model_api_config.local.json \
  --mcp_config config_base/mcp_servers.omnigaia.json \
  --batch_id 1 --batch_size 30 --workers 1 \
  --name "${RUN_NAME}" \
  --output_root results/omnigaia --log_dir logs \
  --poll_seconds 60 --verifier_mode llm --eval_max_tokens 16384 \
  --max_replanning_tries 2 --result_detail_mode compact \
  --enable_tool_cache --enable_evidence_memory --evidence_topk 30 \
  --emit_skill_observability --skip_web_preflight --force
