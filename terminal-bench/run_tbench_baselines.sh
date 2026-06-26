#!/usr/bin/env bash
# Bare Claude Code (terminus) baselines on Bedrock — Sonnet + Opus — over the SAME 10
# terminal-bench tasks as the router legs. NO gateway/router: terminus -> Bedrock direct via
# LiteLLM. Cost is computed from terminal-bench's reported token counts at Bedrock rates
# (truly bare = no router caching/compression).
set -uo pipefail
mkdir -p runs

export AWS_REGION=us-west-2 AWS_DEFAULT_REGION=us-west-2
unset ANTHROPIC_API_BASE ANTHROPIC_BASE_URL ANTHROPIC_API_KEY   # ensure NO gateway

# Path to the terminal-bench `tb` CLI. Override TB to point at your install/venv.
TB="${TB:-tb}"
DS="terminal-bench-core==0.1.1"
NCC="${NCC:-4}"
# Baseline model ids are read from the environment so no specific model is baked into the
# repo — set them to whatever you have access to. Sonnet defaults to a public id; supply the
# Opus (ceiling) baseline yourself.
SONNET_MODEL="${BASELINE_SONNET_MODEL:-us.anthropic.claude-sonnet-4-6}"
OPUS_MODEL="${BASELINE_OPUS_MODEL:?set BASELINE_OPUS_MODEL to the Opus baseline model id}"
TASKS=(hello-world fix-permissions chess-best-move csv-to-parquet fix-git \
       openssl-selfsigned-cert organization-json-generator heterogeneous-dates \
       sqlite-db-truncate create-bucket)
TFLAGS=(); for t in "${TASKS[@]}"; do TFLAGS+=(--task-id "$t"); done

run_leg () {  # $1=leg name  $2=bedrock model id
  echo "[baseline] === $1 ($2) ==="
  $TB run --agent terminus --model "bedrock/$2" \
     --dataset "$DS" "${TFLAGS[@]}" --n-concurrent "$NCC" \
     --output-path "runs/tb-$1" --cleanup > "runs/tb-$1.log" 2>&1
  echo "[baseline] $1 done"
}

run_leg sonnet-bare "$SONNET_MODEL"
run_leg opus-bare   "$OPUS_MODEL"
echo "[baseline] ALL DONE"
