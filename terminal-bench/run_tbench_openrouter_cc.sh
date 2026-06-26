#!/usr/bin/env bash
# OpenRouter Auto benchmarked through the REAL Claude Code harness over a set of
# terminal-bench tasks (default: the 45-task "original-tasks" set in $TB_DATASET_PATH).
#
# Chain:  tb (claude-code agent, runs `claude -p` INSIDE each task container)
#           -> ANTHROPIC_BASE_URL=host.docker.internal:PORT
#           -> openrouter_proxy (host) -> openrouter/auto (Auto picks the model per call)
#
# This is the Claude-Code-harness equivalent of run_tbench.sh (which uses terminus). Cost is
# OpenRouter's OWN per-request accounting, summed from the proxy's JSONL log (apples-to-apples
# provider cost, no markup). terminal-bench reports 0 tokens for installed agents, so the
# proxy log is the source of truth for spend.
#
# PREREQ (NOT committed):  export OPENROUTER_API_KEY=sk-or-...
# Run:  bash terminal-bench/run_tbench_openrouter_cc.sh   (from the repo root)
set -uo pipefail
# Run from this script's dir (terminal-bench/) so openrouter_proxy.py + the agent import
# path resolve. adapters/ lives at the repo root (the parent), so add it to PYTHONPATH.
cd "$(dirname "$0")"
export PYTHONPATH="$(cd .. && pwd):${PYTHONPATH:-}"

if [ -z "${OPENROUTER_API_KEY:-}" ]; then
  echo "ERROR: set OPENROUTER_API_KEY first  (export OPENROUTER_API_KEY=sk-or-...)" >&2
  exit 1
fi

PORT="${OPENROUTER_PORT:-8011}"
OUT="${OUT:-runs/tb-openrouter-cc}"
NCC="${NCC:-4}"
DATASET_PATH="${TB_DATASET_PATH:-/tmp/tb45}"
# Path to the terminal-bench `tb` CLI. Override TB to point at your install/venv.
TB="${TB:-tb}"
AGENT_IMPORT="tb_claude_code_proxy:ProxiedClaudeCodeAgent"

mkdir -p "$OUT"
export OPENROUTER_PORT="$PORT"
export OPENROUTER_HOST="0.0.0.0"          # reachable from task containers
export OPENROUTER_LOG="${OUT}/openrouter_log.jsonl"
export OPENROUTER_MODEL="${OPENROUTER_MODEL:-openrouter/auto}"
: > "$OPENROUTER_LOG"

# The proxied agent reads these:
export PROXY_BASE_URL="http://host.docker.internal:${PORT}"
export ANTHROPIC_API_KEY="proxy-placeholder"   # proxy ignores it; uses OPENROUTER_API_KEY

echo "[tb-or-cc] starting proxy on 0.0.0.0:${PORT} (model=${OPENROUTER_MODEL})"
python openrouter_proxy.py > "${OUT}/proxy.log" 2>&1 &
PROXY_PID=$!
trap 'kill $PROXY_PID 2>/dev/null || true' EXIT
for _ in $(seq 1 30); do
  if curl -s --max-time 2 -o /dev/null "http://127.0.0.1:${PORT}/v1/messages" -X POST \
       -H "content-type: application/json" -d '{}' 2>/dev/null; then break; fi
  sleep 1
done
echo "[tb-or-cc] proxy up"

# Task list: all dirs under the dataset path unless TASK_IDS is set.
TFLAGS=()
if [ -n "${TASK_IDS:-}" ]; then
  for t in $TASK_IDS; do TFLAGS+=(--task-id "$t"); done
fi

# Cap per-task agent wall time so no single task can blow the run budget. OpenRouter Auto
# routes to slow reasoning models; without a cap, hard tasks burn 15-20 min each.
CAP_FLAGS=()
if [ -n "${GLOBAL_AGENT_TIMEOUT:-}" ]; then
  CAP_FLAGS+=(--global-agent-timeout-sec "$GLOBAL_AGENT_TIMEOUT")
fi

date -u +%Y-%m-%dT%H:%M:%SZ > "${OUT}.start"
$TB run --agent-import-path "$AGENT_IMPORT" \
   --model anthropic/claude-sonnet-4-6 \
   --dataset-path "$DATASET_PATH" ${TFLAGS[@]+"${TFLAGS[@]}"} \
   ${CAP_FLAGS[@]+"${CAP_FLAGS[@]}"} \
   --n-concurrent "$NCC" --output-path "$OUT" --cleanup > "${OUT}.log" 2>&1
date -u +%Y-%m-%dT%H:%M:%SZ > "${OUT}.end"

echo "[tb-or-cc] done. results: ${OUT}  | cost log: ${OPENROUTER_LOG}"
python - "$OPENROUTER_LOG" <<'PY'
import json, sys, collections
total = 0.0; picks = collections.Counter()
try:
    with open(sys.argv[1]) as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            total += float(r.get("cost_usd", 0) or 0)
            picks[r.get("model", "?")] += 1
except FileNotFoundError:
    pass
print(f"[tb-or-cc] OpenRouter total cost = ${total:.4f}  ({sum(picks.values())} requests)")
for m, n in picks.most_common():
    print(f"    {m}: {n} requests")
PY
