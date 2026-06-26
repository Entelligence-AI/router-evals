#!/bin/bash
# Self-contained 45-task OpenRouter-Auto run for the EC2 box. Claude Code harness, pre-baked,
# tagged proxy (exact per-task cost), no cap, high concurrency on a big uncontended host.
#
# Expected layout on the box ($HOME/eval): copy the contents of this repo's terminal-bench/
# dir (openrouter_proxy.py, tb_claude_code_proxy.py, prebake_claude_code.sh, cc-install-skip.sh.j2)
# AND the repo's adapters/ package into $HOME/eval, so PYTHONPATH=$HOME/eval lets the proxy
# do `from adapters import openai_translate`. $HOME/tbenv = a venv with terminal-bench + requests.
set -uo pipefail
cd "$HOME/eval"
export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="$HOME/eval"
TB="$HOME/tbenv/bin/tb"
PY="$HOME/tbenv/bin/python"
NCC="${NCC:-24}"

if [ -z "${OPENROUTER_API_KEY:-}" ]; then echo "set OPENROUTER_API_KEY"; exit 1; fi

# 1) assemble the 45-task dataset from terminal-bench original-tasks
SRC=/tmp/tb-src/original-tasks
rm -rf /tmp/tb45; mkdir -p /tmp/tb45
TASKS="aimo-airline-departures fibonacci-server heterogeneous-dates csv-to-parquet count-dataset-tokens assign-seats attention-mil hello-world analyze-access-logs blind-maze-explorer-5x5 chess-best-move countdown-game crack-7z-hash fix-pandas-version gomoku-planner grid-pattern-transform ilp-solver classifier-debug cancel-async-tasks cron-broken-network adaptive-rejection-sampler ancient-puzzle bank-trans-filter break-filter-js-from-html chem-property-targeting constraints-scheduling cpp-compatibility cprofiling-python db-wal-recovery deterministic-tarball distribution-search dna-assembly enemy-grid-escape extract-elf feal-differential-cryptanalysis filter-js-from-html find-restaurant fix-git flood-monitoring-basic form-filling gcode-to-text huarong-dao-solver hydra-debug-slurm-mode broken-python count-call-stack"
n=0; for t in $TASKS; do [ -d "$SRC/$t" ] && cp -R "$SRC/$t" /tmp/tb45/$t && n=$((n+1)); done
echo "[aws] assembled $n/45 tasks"

# 2) Linux: task containers reach the host proxy via host.docker.internal -> host-gateway.
#    (Docker Desktop maps this automatically; on Linux EC2 we must add it per compose.)
for cf in /tmp/tb45/*/docker-compose.yaml; do
  grep -q "host-gateway" "$cf" || $PY - "$cf" <<'PYEOF'
import sys,re
p=sys.argv[1]; s=open(p).read()
# add extra_hosts under the client service's build/image block
s=re.sub(r'(\n  client:\n)', r'\1    extra_hosts:\n      - "host.docker.internal:host-gateway"\n', s, count=1)
open(p,"w").write(s)
PYEOF
done
echo "[aws] patched compose files for host.docker.internal"

# 3) pre-bake Claude Code into the base images (skip-install fast path)
TB_DATASET_PATH=/tmp/tb45 bash prebake_claude_code.sh

# 4) start the tagged proxy (0.0.0.0 so containers reach it)
export OPENROUTER_HOST=0.0.0.0 OPENROUTER_PORT=8011 OPENROUTER_MODEL=openrouter/auto
export OPENROUTER_LOG="$HOME/eval/openrouter_log.jsonl"
: > "$OPENROUTER_LOG"
nohup $PY openrouter_proxy.py > "$HOME/eval/proxy.log" 2>&1 &
echo $! > "$HOME/eval/proxy.pid"
sleep 5
echo "[aws] proxy up (pid $(cat $HOME/eval/proxy.pid))"

# 5) proxied Claude Code agent env
export PROXY_BASE_URL="http://host.docker.internal:8011"
export ANTHROPIC_API_KEY="proxy-placeholder"
export CC_API_TIMEOUT_MS=600000

date -u +%Y-%m-%dT%H:%M:%SZ > "$HOME/eval/run.start"
$TB run --agent-import-path tb_claude_code_proxy:ProxiedClaudeCodeAgent \
   --model anthropic/claude-sonnet-4-6 --dataset-path /tmp/tb45 \
   --n-concurrent "$NCC" --output-path "$HOME/eval/out" --cleanup \
   > "$HOME/eval/tb.log" 2>&1
date -u +%Y-%m-%dT%H:%M:%SZ > "$HOME/eval/run.end"
echo "[aws] RUN COMPLETE"
