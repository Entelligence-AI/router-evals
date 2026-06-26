#!/usr/bin/env bash
# Terminal-Bench eval through a router: Eco + Balanced legs over the SAME 10 tasks,
# concurrent. terminus (host agent) -> ANTHROPIC_API_BASE=router gateway -> router. The tier
# is switched per leg via an operator-supplied command; cost comes from your gateway's own
# accounting (export it separately — see the per-task `tb` results + your gateway logs).
#
# This leg targets a router gateway, so unlike the OpenRouter scripts it is NOT self-contained
# — point it at a running gateway. Required env (no secrets are committed; export them in your
# shell or source a gitignored env file):
#   ROUTER_EVAL_TOKEN    the gateway auth token for the router leg
#   ROUTER_GATEWAY_URL   gateway base URL (default http://127.0.0.1:8009)
#   ROUTER_SET_TIER_CMD  command to switch the server-side tier, with a {tier} placeholder,
#                        e.g. 'my-router-admin set-tier --tier {tier}'. Optional: if unset,
#                        the tier is NOT switched and both legs run the currently-active tier.
#   TB                   path to the terminal-bench `tb` CLI (default: tb on PATH)
set -uo pipefail

: "${ROUTER_EVAL_TOKEN:?set ROUTER_EVAL_TOKEN (gateway auth token)}"

GATEWAY="${ROUTER_GATEWAY_URL:-http://127.0.0.1:8009}"
export ANTHROPIC_API_BASE="$GATEWAY"
export ANTHROPIC_BASE_URL="$GATEWAY"
export ANTHROPIC_API_KEY="$ROUTER_EVAL_TOKEN"

TB="${TB:-tb}"
DS="terminal-bench-core==0.1.1"
NCC="${NCC:-4}"
mkdir -p runs
# 10 fast, self-contained tasks (no kernel/qemu builds, no big network pulls).
TASKS=(hello-world fix-permissions chess-best-move csv-to-parquet fix-git \
       openssl-selfsigned-cert organization-json-generator heterogeneous-dates \
       sqlite-db-truncate create-bucket)
TFLAGS=(); for t in "${TASKS[@]}"; do TFLAGS+=(--task-id "$t"); done

# Switch the router's server-side tier via the operator-supplied command (deployment-specific,
# intentionally not hardcoded). No-op with a warning if ROUTER_SET_TIER_CMD is unset.
set_tier () {
  if [ -z "${ROUTER_SET_TIER_CMD:-}" ]; then
    echo "[tbench] ROUTER_SET_TIER_CMD unset — not switching tier (leg runs the active tier)" >&2
    return 0
  fi
  ${ROUTER_SET_TIER_CMD//\{tier\}/$1}
}

run_leg () {  # $1=leg name  $2=tier
  echo "[tbench] === $1 (tier=$2) ==="
  set_tier "$2"
  date -u +%Y-%m-%dT%H:%M:%SZ > "runs/tb-$1.start"
  $TB run --agent terminus --model anthropic/claude-sonnet-4-6 \
     --dataset "$DS" "${TFLAGS[@]}" --n-concurrent "$NCC" \
     --output-path "runs/tb-$1" --cleanup > "runs/tb-$1.log" 2>&1
  date -u +%Y-%m-%dT%H:%M:%SZ > "runs/tb-$1.end"
  echo "[tbench] $1 done"
}

run_leg eco cheap-first
run_leg balanced balanced
[ -n "${ROUTER_RESTORE_TIER:-}" ] && set_tier "$ROUTER_RESTORE_TIER"   # restore (optional)
echo "[tbench] ALL DONE"
