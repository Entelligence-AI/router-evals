# router-evals

How much does each solved coding task cost? This repo compares model routing choices
on Terminal-Bench and SWE-bench Multilingual. Count provider spend on failed attempts
too, and report the number of tasks solved alongside the cost per solve.

**Match the agent and task IDs before comparing endpoints.** The Terminal-Bench
router and Bedrock baseline scripts both use Terminus on the same ten tasks.
The OpenRouter scripts let you choose Terminus or Claude Code on a local dataset.
A different agent or task set can change the result even when the model stays the same.

## Start with an offline check

From the repository root, run the translation tests with Python 3.12. They use the
standard library and need no API keys, Docker or model calls.

```bash
python -m unittest adapters.test_openai_translate
```

After installing the Python dependencies below, run `tb run --help` in the
same environment. This checks that the Terminal-Bench CLI loads without starting
an evaluation. On macOS with `terminal-bench==0.2.18`, this check passed on
Python 3.12.13. On Python 3.14.5 the install succeeded but the CLI raised
`TypeError: 'function' object is not subscriptable`. If you hit that error,
create a fresh Python 3.12 environment and reinstall the requirements there.

For a task preview, follow the
[SWE-bench Multilingual dry run](swe-bench-multilingual/README.md#run). It downloads
the dataset on first use and prints the planned tasks without calling an agent.

## Datasets / eval suites

| Eval | What it measures | Tasks | Folder |
|---|---|---|---|
| **Terminal-Bench** | Agentic terminal/coding ability — each task runs in its own Docker container; graded pass/fail by the task's own tests | `terminal-bench-core==0.1.1` = 10 tasks; the broader `original-tasks` set = 45 | [`terminal-bench/`](terminal-bench/) |
| **SWE-bench Multilingual** | Real-GitHub-issue resolution across 9 languages (C, C++, Go, Java, JS, PHP, Ruby, Rust, TS) — resolution rate + per-language cost | language-stratified subset (default 10; full set 300) | [`swe-bench-multilingual/`](swe-bench-multilingual/) |

(A Python-only SWE-bench **Verified** 3-way also exists in the source repo; this export carries
the multilingual variant, which shares the same agent runner / grader / report code.)

## Claude Code request flow

```
Claude Code harness (claude -p, headless)
        │  speaks the Anthropic Messages API
        ▼
   one of:
   ├─ Bedrock / Anthropic direct        (bare Sonnet / Opus baselines)
   ├─ openrouter_proxy.py  ──►  OpenRouter Auto   (Anthropic → OpenAI translate → openrouter/auto)
   └─ our router gateway   ──►  cheap/mid/Claude tiers   (router picks the model per turn)
```

`openrouter_proxy.py` is a small Anthropic-compatible HTTP proxy: Claude Code thinks it's
talking to Anthropic, but each call is translated to OpenAI format and routed to
`openrouter/auto`, which picks a model per request. The proxy tags every call with a per-task
key and logs OpenRouter's own reported cost, so per-task spend is recoverable post-hoc. The
translation layer lives in [`adapters/`](adapters/) (pure stdlib).

## Prerequisites

- **Docker** + the Compose v2 plugin (`docker compose`) — terminal-bench runs one container
  per task; the SWE-bench grader builds/runs per-instance test images.
- **Python 3.12** (recommended via [`uv`](https://github.com/astral-sh/uv)).
- **Python deps:** `pip install -r requirements.txt` (or `uv pip install -r requirements.txt`)
  — installs `terminal-bench` (the `tb` CLI), `requests`, `datasets`, and `swebench`. The
  `adapters/` translation layer and its tests are pure stdlib and need none of these.
- SWE-bench Multilingual runs the `claude` CLI on the host. The Terminal-Bench
  Claude Code agent runs it inside each task container. See the
  [Terminal-Bench script guide](terminal-bench/README.md#choose-an-agent).
- **`OPENROUTER_API_KEY`** for the OpenRouter Auto runs.
- For the Bedrock baselines, check `BASELINE_SONNET_MODEL` and set `BASELINE_OPUS_MODEL`.
  The Sonnet default uses the Bedrock inference profile `us.anthropic.claude-sonnet-4-6`.
  Model IDs vary by provider. Check the format before changing endpoints.
- For **router** legs only: a running router gateway + its auth token (`ROUTER_EVAL_TOKEN`), and
  (to switch tiers) a `ROUTER_SET_TIER_CMD`. These legs are not self-contained — see the
  per-folder READMEs.

## Secrets

**No keys, tokens, or org identifiers are committed.** Everything sensitive is read from the
environment at run time:

| Env var | Used by | Meaning |
|---|---|---|
| `OPENROUTER_API_KEY` | terminal-bench OpenRouter legs | your OpenRouter key (`sk-or-...`) |
| `ROUTER_EVAL_TOKEN` | router legs | router gateway auth token |
| `ROUTER_GATEWAY_URL` | router legs | router gateway base URL |
| `ROUTER_SET_TIER_CMD` | router smoke/tier legs | command to switch tier, with a `{tier}` placeholder |
| `BASELINE_SONNET_MODEL` | baseline legs | Sonnet baseline model id (defaults to a public id) |
| `BASELINE_OPUS_MODEL` | baseline legs | Opus (ceiling) baseline model id — supply your own |

Do not add `.env*` files to the repo (they're gitignored). Put local secrets in a gitignored
env file and `set -a; source <file>; set +a`, or just `export` them in your shell.

## Layout & PYTHONPATH

```
router-evals/
├── adapters/                # Anthropic↔OpenAI translation (pure stdlib) + its tests
├── terminal-bench/          # the main agentic eval (Docker-per-task)
└── swe-bench-multilingual/  # SWE-bench Multilingual eval
```

`adapters/` lives at the **repo root** so both eval folders can `from adapters import
openai_translate`. Add the repo root to `PYTHONPATH` when running anything that needs it (the
terminal-bench proxy does — its runner scripts set this for you). E.g.:

```bash
export PYTHONPATH="$(pwd)"   # from the repo root
```
