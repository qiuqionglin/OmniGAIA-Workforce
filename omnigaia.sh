#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${ROOT:-$SCRIPT_DIR}"
PYTHON_BIN="${PYTHON_BIN:-python}"
NAME="${NAME:-dev12_$(date +%Y%m%d_%H%M%S)}"
OUT="${OUT:-$ROOT/results/omnigaia/${NAME}}"
LOG="${LOG:-$ROOT/logs/${NAME}.log}"
PIDFILE="${PIDFILE:-$ROOT/logs/${NAME}.pid}"

mkdir -p "$ROOT/logs" "$OUT"

(
  export HTTP_PROXY="${HTTP_PROXY:-}"
  export HTTPS_PROXY="${HTTPS_PROXY:-}"
  export http_proxy="${http_proxy:-$HTTP_PROXY}"
  export https_proxy="${https_proxy:-$HTTPS_PROXY}"
  export NO_PROXY="${NO_PROXY:-localhost,127.0.0.1}"
  export no_proxy="${no_proxy:-$NO_PROXY}"
  export OWL_PROXY="${OWL_PROXY:-$HTTP_PROXY}"

  cd "$ROOT" || exit 1

  {
    echo "[wrapper] start $(date -Is)"
    echo "[wrapper] name=$NAME"
    echo "[wrapper] python=$(command -v python)"
    echo "[wrapper] node=$(command -v node)"
    echo "[wrapper] npm=$(command -v npm)"
    echo "[wrapper] npx=$(command -v npx)"

    "$PYTHON_BIN" -u "$ROOT/run_omnigaia_workforce.py" \
      --idx 0,1,3,5,6,8,9,10,11,2,4,7 \
      --api_config config_base/model_api_config.local.json \
      --skills_dir skills \
      --mcp_config config_base/mcp_servers.omnigaia.json \
      --output_path "$OUT" \
      --clear_tmp \
      --enable_answer_verifier \
      --verifier_mode llm \
      --eval_max_tokens 4096 \
      --enable_budget_router \
      --budget_mode heuristic \
      --emit_skill_observability \
      --result_detail_mode full

    code=$?
    echo "[wrapper] exit $code $(date -Is)"
    exit "$code"
  } >> "$LOG" 2>&1
) </dev/null &

WRAPPER_PID=$!
echo "$WRAPPER_PID" > "$PIDFILE"

ln -sfn "${NAME}.log" "$ROOT/logs/optimized_dev12_localproxy_latest.log"
ln -sfn "${NAME}.pid" "$ROOT/logs/optimized_dev12_localproxy_latest.pid"

printf 'NAME=%s\nPID=%s\nLOG=%s\nOUT=%s\n' \
  "$NAME" "$WRAPPER_PID" "$LOG" "$OUT"
