#!/usr/bin/env bash
# FAST OpenRouter-Auto agent test: terminus (terminal-bench's native, host-side agent) over
# the 45-task original-tasks set, driven through our fixed Anthropic->OpenRouter proxy.
#
# Why terminus (not the claude-code agent): terminus runs on the HOST and makes LLM calls
# directly — NO per-task in-container Claude Code reinstall (~3-4 min each), which is what made
# the claude-code path slow and forced the 5-min cap that cut tasks off. Bounded by turns
# (max_episodes), not a wall-clock agent timeout. Same harness our own router's terminal-bench
# numbers used, so it's apples-to-apples.
#
# Chain: tb (terminus, host) -> ANTHROPIC_API_BASE=proxy(127.0.0.1) -> openrouter/auto.
# Cost = OpenRouter's own per-request accounting (proxy JSONL log).
#
# PREREQ (NOT committed):  export OPENROUTER_API_KEY=sk-or-...
set -uo pipefail
# Run from this script's dir (terminal-bench/) so openrouter_proxy.py resolves; add the
# repo root (parent) to PYTHONPATH so the proxy can `from adapters import ...`.
cd "$(dirname "$0")"
export PYTHONPATH="$(cd .. && pwd):${PYTHONPATH:-}"

if [ -z "${OPENROUTER_API_KEY:-}" ]; then
  echo "ERROR: set OPENROUTER_API_KEY first" >&2; exit 1
fi

PORT="${OPENROUTER_PORT:-8011}"
OUT="${OUT:-runs/tb-or-terminus}"
NCC="${NCC:-7}"
EPISODES="${EPISODES:-30}"          # turn budget per task (not a wall clock)
DATASET_PATH="${TB_DATASET_PATH:-/tmp/tb45}"
# Path to the terminal-bench `tb` CLI. Override TB to point at your install/venv.
TB="${TB:-tb}"

mkdir -p "$OUT"
export OPENROUTER_PORT="$PORT"
export OPENROUTER_HOST="127.0.0.1"   # terminus is host-side; no container reachability needed
export OPENROUTER_LOG="${OUT}/openrouter_log.jsonl"
export OPENROUTER_MODEL="${OPENROUTER_MODEL:-openrouter/auto}"
: > "$OPENROUTER_LOG"

echo "[tb-or-terminus] starting proxy on 127.0.0.1:${PORT} (model=${OPENROUTER_MODEL})"
python openrouter_proxy.py > "${OUT}/proxy.log" 2>&1 &
PROXY_PID=$!
trap 'kill $PROXY_PID 2>/dev/null || true' EXIT
for _ in $(seq 1 30); do
  curl -s --max-time 2 -o /dev/null "http://127.0.0.1:${PORT}/v1/messages" -X POST \
       -H "content-type: application/json" -d '{}' 2>/dev/null && break
  sleep 1
done
echo "[tb-or-terminus] proxy up"

# Point terminus at the proxy (it speaks Anthropic; proxy overrides model -> openrouter/auto).
export ANTHROPIC_API_BASE="http://127.0.0.1:${PORT}"
export ANTHROPIC_BASE_URL="http://127.0.0.1:${PORT}"
export ANTHROPIC_API_KEY="proxy-placeholder"

CAP_FLAGS=()
if [ -n "${GLOBAL_AGENT_TIMEOUT:-}" ]; then
  CAP_FLAGS+=(--global-agent-timeout-sec "$GLOBAL_AGENT_TIMEOUT")
fi

date -u +%Y-%m-%dT%H:%M:%SZ > "${OUT}.start"
$TB run --agent terminus --model anthropic/claude-sonnet-4-6 \
   --dataset-path "$DATASET_PATH" \
   -k "max_episodes=${EPISODES}" \
   ${CAP_FLAGS[@]+"${CAP_FLAGS[@]}"} \
   --n-concurrent "$NCC" --output-path "$OUT" --cleanup > "${OUT}.log" 2>&1
date -u +%Y-%m-%dT%H:%M:%SZ > "${OUT}.end"

echo "[tb-or-terminus] done. results: ${OUT}"
python - "$OPENROUTER_LOG" <<'PY'
import json, sys, collections
tot=0.0; pk=collections.Counter()
try:
    for l in open(sys.argv[1]):
        if l.strip():
            r=json.loads(l); tot+=float(r.get("cost_usd",0) or 0); pk[r.get("model","?")]+=1
except FileNotFoundError: pass
print(f"[tb-or-terminus] OpenRouter total = ${tot:.4f}  ({sum(pk.values())} reqs)")
for m,n in pk.most_common(): print(f"  {m}: {n}")
PY
