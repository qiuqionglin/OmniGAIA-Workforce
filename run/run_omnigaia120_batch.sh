#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  run/run_omnigaia120_batch.sh <batch_id> [--name RUN_NAME] [--session SESSION] [--force] [--dry-run]

Manual 120-sample OmniGAIA batches:
  batch 1: omnigaia120.json [0:30]
  batch 2: omnigaia120.json [30:60]
  batch 3: omnigaia120.json [60:90]
  batch 4: omnigaia120.json [90:120]

Examples:
  run/run_omnigaia120_batch.sh 1
  run/run_omnigaia120_batch.sh 2
  run/run_omnigaia120_batch.sh 3
  run/run_omnigaia120_batch.sh 4

Fixed runner settings:
  --batch_size 30
  --workers 6
EOF
}

OWL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
POLL_SECONDS="${POLL_SECONDS:-60}"

BATCH_ID=""
RUN_NAME=""
SESSION_NAME=""
FORCE=0
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --batch_id|--batch-id)
      BATCH_ID="${2:-}"
      shift 2
      ;;
    --name)
      RUN_NAME="${2:-}"
      shift 2
      ;;
    --session)
      SESSION_NAME="${2:-}"
      shift 2
      ;;
    --force)
      FORCE=1
      shift
      ;;
    --dry-run|--dry_run)
      DRY_RUN=1
      shift
      ;;
    1|2|3|4)
      if [[ -n "$BATCH_ID" ]]; then
        echo "ERROR: batch_id was provided more than once." >&2
        exit 2
      fi
      BATCH_ID="$1"
      shift
      ;;
    *)
      echo "ERROR: unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ ! "$BATCH_ID" =~ ^[1-4]$ ]]; then
  echo "ERROR: batch_id must be one of 1, 2, 3, 4." >&2
  usage >&2
  exit 2
fi

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1 && [[ ! -x "$PYTHON_BIN" ]]; then
  echo "ERROR: Python executable not found: $PYTHON_BIN" >&2
  exit 2
fi

TS="$(date +%Y%m%d_%H%M%S)"
if [[ -z "$RUN_NAME" ]]; then
  RUN_NAME="omnigaia120_batch${BATCH_ID}_w6_${TS}"
fi
if [[ -z "$SESSION_NAME" ]]; then
  SESSION_NAME="owl_omnigaia120_b${BATCH_ID}_${TS}"
fi

LOG_DIR="$OWL_ROOT/logs"
OUT_ROOT="$OWL_ROOT/results/omnigaia"
RUNNER_LOG="$LOG_DIR/${RUN_NAME}.runner.log"
PYTHON_RESOLVED="$(command -v "$PYTHON_BIN" || printf '%s' "$PYTHON_BIN")"
PYTHON_DIR="$(dirname "$PYTHON_RESOLVED")"
HTTP_PROXY_VALUE="${HTTP_PROXY:-}"
HTTPS_PROXY_VALUE="${HTTPS_PROXY:-}"
NO_PROXY_VALUE="${NO_PROXY:-localhost,127.0.0.1}"

mkdir -p "$LOG_DIR" "$OUT_ROOT"

cmd=(
  "$PYTHON_RESOLVED"
  -u
  tools/run_omnigaia_parallel.py
  --eval_config
  config_base/omnigaia120.json
  --api_config
  config_base/model_api_config.local.json
  --mcp_config
  config_base/mcp_servers.omnigaia.json
  --batch_id
  "$BATCH_ID"
  --batch_size
  30
  --workers
  6
  --name
  "$RUN_NAME"
  --output_root
  "$OUT_ROOT"
  --log_dir
  "$LOG_DIR"
  --poll_seconds
  "$POLL_SECONDS"
)

if [[ "$FORCE" == "1" ]]; then
  cmd+=(--force)
fi
if [[ "$DRY_RUN" == "1" ]]; then
  cmd+=(--dry_run)
fi

RUNNER_CMD="$(printf '%q ' "${cmd[@]}")"
SHELL_CMD="$(cat <<EOF
set -euo pipefail
cd $(printf '%q' "$OWL_ROOT")
mkdir -p $(printf '%q' "$LOG_DIR") $(printf '%q' "$OUT_ROOT")
exec > >(tee -a $(printf '%q' "$RUNNER_LOG")) 2>&1
export PATH=$(printf '%q' "$PYTHON_DIR"):\$PATH
export HTTP_PROXY=$(printf '%q' "$HTTP_PROXY_VALUE")
export HTTPS_PROXY=$(printf '%q' "$HTTPS_PROXY_VALUE")
export NO_PROXY=$(printf '%q' "$NO_PROXY_VALUE")
echo "[wrapper] start \$(date -Is)"
echo "[wrapper] owl_root=$OWL_ROOT"
echo "[wrapper] python=\$(command -v python)"
echo "[wrapper] batch_id=$BATCH_ID batch_size=30 workers=6"
echo "[wrapper] run_name=$RUN_NAME"
echo "[wrapper] command: $RUNNER_CMD"
$RUNNER_CMD
EOF
)"

if command -v tmux >/dev/null 2>&1; then
  if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
    echo "ERROR: tmux session already exists: $SESSION_NAME" >&2
    exit 2
  fi
  tmux new-session -d -s "$SESSION_NAME" "bash -lc $(printf '%q' "$SHELL_CMD")"
  echo "Started batch $BATCH_ID in tmux session: $SESSION_NAME"
  echo "Attach: tmux attach -t $SESSION_NAME"
else
  setsid bash -lc "$SHELL_CMD" >/dev/null 2>&1 &
  echo "$!" > "$LOG_DIR/${RUN_NAME}.pid"
  echo "Started batch $BATCH_ID with setsid PID: $!"
  echo "PID file: $LOG_DIR/${RUN_NAME}.pid"
fi

ln -sfn "$RUNNER_LOG" "$LOG_DIR/latest_omnigaia120_batch${BATCH_ID}.log"
echo "Runner log: $RUNNER_LOG"
echo "Output dir: $OUT_ROOT/$RUN_NAME"
