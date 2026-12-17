# Terminal-Bench — OpenRouter Auto & our router

[Terminal-Bench](https://www.tbench.ai/) is a Docker-per-task agentic benchmark: each task
ships a container + a setup script + a verifier. An agent is dropped into the container, works
the task, and the task's own tests grade it pass/fail.

## Choose an agent

| Script | Agent | Task selection |
|---|---|---|
| [run_tbench.sh](run_tbench.sh) | Terminus | Ten pinned core tasks, router tiers |
| [run_tbench_baselines.sh](run_tbench_baselines.sh) | Terminus | Same ten core tasks, Bedrock baselines |
| [run_tbench_or_terminus.sh](run_tbench_or_terminus.sh) | Terminus | Local dataset, OpenRouter Auto |
| [run_tbench_openrouter_cc.sh](run_tbench_openrouter_cc.sh) | Claude Code | Local dataset, OpenRouter Auto |
| [run_on_aws.sh](run_on_aws.sh) | Claude Code | Selects up to 45 tasks from an existing checkout |

For the two local OpenRouter scripts, set `TB_DATASET_PATH` to an existing task
directory. The default `/tmp/tb45` is outside this repo. Installing the Python
packages does not create it. Check the actual task IDs in each run before comparing
scores. The AWS script skips missing task directories.

## Task sets

| Set | Source | # tasks |
|---|---|---|
| `terminal-bench-core==0.1.1` | the published `tb` dataset (`--dataset`) | 10 (we pin a fast, self-contained subset) |
| `original-tasks` | the broader terminal-bench task corpus (`--dataset-path`) | Up to 45 (selected by `run_on_aws.sh`) |

## Design — proxy, agent, prebake

- **`openrouter_proxy.py`** — a threaded Anthropic-compatible HTTP proxy in front of
  `openrouter/auto`. Claude Code speaks the Anthropic Messages API; the proxy translates each
  request to OpenAI format (via `adapters.openai_translate`), forwards it to OpenRouter, and
  streams the response back as Anthropic SSE. Notable behavior:
  - **Per-task cost attribution.** Every request is tagged with a `task_key` (a hash of the
    task's first user message, which is constant across a task's turns) and OpenRouter's own
    reported `cost_usd`, appended to a JSONL log. Group the log by `task_key` to get per-task
    spend even with many tasks running concurrently through one proxy.
  - **429/5xx retry with exponential backoff + jitter**, so no call is dropped under load.
  - **SSE `ping` heartbeat** during idle gaps — OpenRouter Auto often routes to reasoning
    models that think 60–120s before the first token, long enough to trip Claude Code's request
    timeout; the heartbeat keeps the connection alive.
- **`tb_claude_code_proxy.py`** — a terminal-bench agent (`ProxiedClaudeCodeAgent`) that
  subclasses the stock Claude Code agent and injects `ANTHROPIC_BASE_URL` into the in-container
  env so the container's `claude` CLI calls the host proxy (via `host.docker.internal`) instead
  of `api.anthropic.com`. Also raises the CLI request timeout and skips onboarding/telemetry.
- **`prebake_claude_code.sh`** + **`cc-install-skip.sh.j2`** — the stock agent reinstalls Claude
  Code inside every task container (~2–3 min each). `prebake` builds a `claude`-baked variant of
  each unique base image once and repoints the task Dockerfiles at it; the `.j2` install script
  then no-ops when `claude` is already present. Falls back to a full install if a base wasn't
  baked, so un-baked images still work.

## Run — local

The two OpenRouter scripts read `OPENROUTER_API_KEY` from the environment (`export OPENROUTER_API_KEY=sk-or-...`).
Run the local scripts **from the repo root**. The OpenRouter scripts change into this
folder and set `PYTHONPATH` so the proxy can import `adapters`. Override `TB` if
the `tb` CLI isn't on your `PATH`.

```bash
export OPENROUTER_API_KEY=sk-or-...

# OpenRouter Auto via the REAL Claude Code harness (in-container agent → host proxy).
# Needs a dataset path (default /tmp/tb45); starts the proxy on 0.0.0.0 so containers reach it.
bash terminal-bench/run_tbench_openrouter_cc.sh

# OpenRouter Auto via terminus (terminal-bench's host-side agent — no per-task CC reinstall,
# so it's faster; bounded by turns, not wall-clock). Proxy on 127.0.0.1.
bash terminal-bench/run_tbench_or_terminus.sh
```

Our-router and bare-baseline legs (over the same 10-task core set):

```bash
# Bare Sonnet + Opus on Bedrock (no router) — the cost floor / quality ceiling. Needs AWS creds
# and BASELINE_OPUS_MODEL (the Opus baseline model id; no model is hardcoded).
BASELINE_OPUS_MODEL=... bash terminal-bench/run_tbench_baselines.sh

# Router: Eco (cheap-first) + Balanced legs. NOT self-contained — point it at a running router
# gateway. Switches the tier per leg via ROUTER_SET_TIER_CMD (a command with a {tier}
# placeholder); cost comes from your gateway's own accounting. See the header of run_tbench.sh.
# Needs: ROUTER_EVAL_TOKEN, ROUTER_GATEWAY_URL, ROUTER_SET_TIER_CMD.
ROUTER_EVAL_TOKEN=... ROUTER_SET_TIER_CMD='my-router-admin set-tier --tier {tier}' \
  bash terminal-bench/run_tbench.sh
```

## AWS run prerequisites

`run_on_aws.sh` expects a Linux host with the evaluation environment in
`$HOME/tbenv`, the contents of this folder and the repo's `adapters/` in
`$HOME/eval`, and the task source in `/tmp/tb-src/original-tasks`. It runs
concurrently without a per-task cap. It replaces the contents of `/tmp/tb45`.

The script performs these steps.

1. copies the available tasks from its list of 45 into `/tmp/tb45`,
2. patches each task's `docker-compose.yaml` so containers reach the host via
   `host.docker.internal:host-gateway` (Docker Desktop maps this automatically; bare Linux
   needs the explicit `extra_hosts`),
3. prebakes Claude Code into the base images,
4. starts the tagged proxy on `0.0.0.0:8011`,
5. runs `tb` with the proxied Claude Code agent at `--n-concurrent ${NCC:-24}`.

```bash
export OPENROUTER_API_KEY=sk-or-...
NCC=24 bash run_on_aws.sh        # from within $HOME/eval
```

## Outputs

- **terminal-bench results** under `--output-path` (e.g. `runs/tb-openrouter-cc/`): per-task
  `results.json` and transcripts. terminal-bench reports **0 tokens** for installed agents, so
  it is **not** the cost source for the OpenRouter legs.
- **`openrouter_log.jsonl`** (written by the proxy) is the source of truth for OpenRouter spend:
  one line per request `{ts, task_key, task_hint, model, cost_usd, prompt_tokens,
  completion_tokens}`. Sum `cost_usd` for total spend; group by `task_key` for per-task cost;
  count `model` for Auto's model distribution. The runner scripts print this summary at the end.
