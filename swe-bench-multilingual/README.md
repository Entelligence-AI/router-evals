# SWE-bench Multilingual — router eval

[SWE-bench Multilingual](https://huggingface.co/datasets/SWE-bench/SWE-bench_Multilingual) is
300 human-validated real GitHub issues spanning **9 languages** (C, C++, Go, Java, JavaScript,
PHP, Ruby, Rust, TypeScript). Each instance carries a repo, a base commit, the issue text, and
hidden tests. The agent gets the issue, edits the repo, and its patch is graded by whether the
hidden `FAIL_TO_PASS` / `PASS_TO_PASS` tests pass — the official `swebench` Docker grader is the
source of truth. The metric is **resolution rate (pass@1)**, plus per-language accuracy + cost.

The point of the *multilingual* variant (vs Python-only SWE-bench Verified) is to check the
router **across languages** — accuracy *and* cost — not just in Python.

## How the runner works

- **`multilingual.py`** — loads the dataset and returns a deterministic, **language-stratified**
  subset: it round-robins across languages (each language's instances id-sorted) so a 10-task
  budget covers one task per language before ever taking two from one language. Language is
  derived from the repo via a static `REPO_LANGUAGE` map (the dataset has no language column).
- **`run_agent.py`** — runs Claude Code headless per instance: clone the repo at `base_commit`,
  run `claude -p <issue> --permission-mode acceptEdits --max-turns 40`, capture the git diff as
  the candidate patch, and parse the stream-json for per-task metrics (turns, tool calls,
  tokens, cost, model distribution). Writes `predictions/<leg>.jsonl` + `metrics/<leg>.jsonl`.
- **`configs.py`** — the run legs (endpoint/model/auth/cost-source): `sonnet`/`opus` (Bedrock
  direct), `router` (router gateway, cost from a gateway cost-export), `openrouter` (Auto via
  the proxy, cost from the proxy log).
- **`grade.py`** — shells out to `python -m swebench.harness.run_evaluation` and reads back the
  resolved instance_ids. On Apple Silicon use `namespace="none"` (builds images locally).
- **`report.py`** — pure aggregation + markdown rendering (resolution rate vs cost, savings vs
  the Opus baseline, model distribution). Unit-tested offline.
- **`run_multilingual.py`** — orchestrates a run + grading + the per-language breakdown.
- **`run_smoke.py`** — a quick multi-leg smoke (Sonnet baseline + router Eco + router Balanced,
  and optionally OpenRouter) over the same stratified tasks, switching the router tier per leg
  via an operator-supplied command (`ROUTER_SET_TIER_CMD`).
- **`dataset.py`** — the Python-only SWE-bench Verified loader (shared `Instance` type / grader
  dataset id; the multilingual loader is duck-compatible with it).

## Run

These scripts need the `datasets`/`swebench` packages (and the `claude` CLI). The router/smoke
legs also need a running router gateway and, to switch tiers, a `ROUTER_SET_TIER_CMD`. Sibling
modules import by plain name, so run from inside this folder (or add it to `PYTHONPATH`).

```bash
# Plan only — loads the stratified subset + prints the configs it WOULD run. No agent calls,
# no Docker, no credits, no secrets read. Great first check.
python run_multilingual.py --limit 10 --dry-run

# Real run — router leg only (the system under test); grades with the multilingual grader.
ROUTER_EVAL_TOKEN=... ROUTER_GATEWAY_URL=http://127.0.0.1:8009 \
  python run_multilingual.py --limit 10 --out runs/ml-$(date +%F)

# 3-way (expensive): add the Bedrock-direct baselines.
python run_multilingual.py --out runs/ml --configs sonnet opus router

# Smoke: Sonnet baseline + router Eco + router Balanced over N tasks. Set ROUTER_SET_TIER_CMD
# (with a {tier} placeholder) to switch the router's tier between the Eco and Balanced legs.
ROUTER_EVAL_TOKEN=... ROUTER_GATEWAY_URL=http://127.0.0.1:8009 \
  ROUTER_SET_TIER_CMD='my-router-admin set-tier --tier {tier}' \
  python run_smoke.py --tasks 3 --out runs/smoke
```

The subset is deterministic (same tasks every run), so re-runs and baseline legs evaluate
identical instances.

## Grading

Resolution is decided by the official `swebench` harness: it applies the candidate patch in the
repo's Docker image and runs the hidden tests; an instance is **resolved** only when all
required tests pass. A grader failure (Docker down, build crash) degrades that leg to "0
resolved" rather than aborting the pipeline. On x86 you can pass `namespace="swebench"` to pull
prebuilt images; on arm64/Apple Silicon use `namespace="none"` to build locally.

## Cost accounting

- **`sonnet`/`opus`** legs: cost = Claude Code's own `total_cost_usd` (real Bedrock price).
- **`router`** leg: Claude Code can't know the gateway's actual cost accounting, so its
  estimate is wrong. The TRUE cost comes from a **gateway cost-export** you produce out-of-band
  from your gateway's own accounting: `run_smoke.py` reads a per-leg summary at
  `gateway_costs/<leg>.jsonl`; `run_multilingual.py` joins a per-instance export keyed by
  `instance_id`. Each row is `{"paid_usd": ..., "baseline_usd": ..., "model": ...}`. Without it,
  the report falls back to the (visibly-labeled) agent estimate rather than silently reporting $0.
- **`openrouter`** leg: cost = OpenRouter's own per-request figures from the proxy log.

## Secrets

No token or identifier is committed. The router/smoke legs require `ROUTER_EVAL_TOKEN` and
`ROUTER_GATEWAY_URL` in the environment (and `ROUTER_SET_TIER_CMD` to switch tiers in the
smoke); `--dry-run` reads none of them.
