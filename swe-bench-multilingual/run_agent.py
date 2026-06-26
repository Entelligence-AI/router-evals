"""Run Claude Code headless over SWE-bench instances for one config.

Per instance:
  1. clone the repo at ``base_commit`` into a scratch dir,
  2. run Claude Code non-interactively (``claude -p ... --output-format stream-json``)
     against the config's endpoint with the issue text as the task,
  3. capture the resulting git diff as the candidate patch,
  4. parse the stream for per-task agent metrics (turns, tool calls, tokens, cost).

Outputs two files under ``out_dir``:
  predictions/<config>.jsonl  — SWE-bench grader input ({instance_id, model_name_or_path, model_patch})
  metrics/<config>.jsonl      — per-task agent metrics for the comparison report

The patch and the metrics are produced by the SAME run, so resolution and cost/tool
numbers always line up per instance.

Prereqs (env-specific, not vendored): the ``claude`` CLI on PATH, ``git``, network access
to GitHub and the config's endpoint, and the config's auth env var set (see configs.py).
"""

import concurrent.futures
import json
import logging
import os
import subprocess
import tempfile
import threading
from pathlib import Path

from configs import RunConfig
from dataset import Instance

logger = logging.getLogger(__name__)

# Hard cap so a stuck agent can't run forever / burn unbounded tokens on one instance.
# 40 (was 60): tasks that grind past ~30 turns essentially never converge (measured across
# Sonnet/Balanced/Eco), so the extra turns are pure cost — bound the grind.
_MAX_TURNS = 40
_AGENT_TIMEOUT_S = 1800


def _clone_at_commit(repo: str, base_commit: str, dest: Path) -> None:
    """Clone ``repo`` and hard-reset to ``base_commit`` (the pre-fix repo state)."""
    url = f"https://github.com/{repo}.git"
    subprocess.run(["git", "clone", "--quiet", url, str(dest)], check=True)
    subprocess.run(
        ["git", "-C", str(dest), "checkout", "--quiet", base_commit], check=True
    )


def _run_claude_code(task: str, cwd: Path, config: RunConfig) -> list[dict]:
    """Run Claude Code headless and return the parsed stream-json events.

    Uses ``acceptEdits`` permission mode so the agent can edit files without prompting,
    and stream-json so we get every tool_use and the final result/usage event.

    Returns:
        List of event dicts (one per stream-json line). Empty on a hard failure.
    """
    env = {**os.environ, **config.env()}
    cmd = [
        "claude",
        "-p",
        task,
        "--output-format",
        "stream-json",
        "--verbose",
        "--permission-mode",
        "acceptEdits",
        "--max-turns",
        str(_MAX_TURNS),
    ]
    # A grinding agent can exceed the wall-clock budget; capture whatever it streamed so
    # far (TimeoutExpired carries the partial stdout) rather than losing the run. The
    # agent's on-disk edits are still captured separately by _diff(), so a timed-out run
    # yields a partial patch + partial metrics instead of nothing.
    # Pre-bind so a non-timeout subprocess failure (e.g. FileNotFoundError when `claude`
    # isn't on PATH) still honors the "empty on hard failure" contract instead of raising
    # UnboundLocalError downstream.
    stdout, stderr, rc = "", "", None
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
            timeout=_AGENT_TIMEOUT_S,
        )
        stdout, stderr, rc = proc.stdout, proc.stderr, proc.returncode
    except subprocess.TimeoutExpired as exc:
        logger.warning(
            "[SWE-eval] claude timed out after %ss — capturing partial work",
            _AGENT_TIMEOUT_S,
        )
        stdout = (
            exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        )
        stderr, rc = "timeout", None

    events = []
    for line in (stdout or "").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    if not events:
        logger.warning(
            "[SWE-eval] no events from claude (rc=%s): %s", rc, (stderr or "")[:300]
        )
    return events


def _diff(cwd: Path) -> str:
    """Return the staged+unstaged diff the agent produced (the candidate patch)."""
    subprocess.run(["git", "-C", str(cwd), "add", "-A"], check=True)
    out = subprocess.run(
        ["git", "-C", str(cwd), "diff", "--cached"],
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout


def _metrics_from_events(events: list[dict]) -> dict:
    """Extract per-task agent metrics from the stream-json events.

    Counts tool_use blocks across assistant messages and reads the final ``result`` event
    for turns / token usage / Claude Code's own cost estimate.

    Returns:
        Dict with num_turns, num_tool_calls, input/output/cache tokens, agent_cost_usd,
        and models_used (model id -> count, for the router leg's model distribution).
    """
    tool_calls = 0
    models_used: dict[str, int] = {}
    for ev in events:
        msg = ev.get("message") if isinstance(ev.get("message"), dict) else None
        if ev.get("type") == "assistant" and msg:
            model = msg.get("model")
            if model:
                models_used[model] = models_used.get(model, 0) + 1
            for block in msg.get("content") or []:
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    tool_calls += 1
    result = next((e for e in reversed(events) if e.get("type") == "result"), {})
    usage = result.get("usage") or {}
    return {
        "num_turns": result.get("num_turns", 0),
        "num_tool_calls": tool_calls,
        "input_tokens": usage.get("input_tokens", 0),
        "output_tokens": usage.get("output_tokens", 0),
        "cache_read_tokens": usage.get("cache_read_input_tokens", 0),
        "cache_write_tokens": usage.get("cache_creation_input_tokens", 0),
        "agent_cost_usd": result.get("total_cost_usd", 0.0),
        "models_used": models_used,
    }


def _process_one(
    config: RunConfig, inst: Instance, trans_dir: Path
) -> tuple[dict, dict]:
    """Run ONE instance through Claude Code; return its (prediction, metrics) rows.

    Isolated in its own scratch clone, so this is safe to call concurrently for different
    instances. A failure records an empty patch (counts as unresolved) — never raises — so
    one bad repo never aborts a parallel batch.

    Returns:
        ``(prediction_row, metrics_row)`` ready to serialize to the jsonl outputs.
    """
    patch, metrics = "", {}
    try:
        with tempfile.TemporaryDirectory() as tmp:
            repo_dir = Path(tmp) / "repo"
            _clone_at_commit(inst.repo, inst.base_commit, repo_dir)
            task = (
                f"{inst.problem_statement}\n\n"
                "Resolve this issue by editing the code in this repository. "
                "Make the minimal change that fixes the problem."
            )
            events = _run_claude_code(task, repo_dir, config)
            patch = _diff(repo_dir)
            metrics = _metrics_from_events(events)
            (trans_dir / f"{config.name}.{inst.instance_id}.jsonl").write_text(
                "\n".join(json.dumps(e) for e in events)
            )
    except Exception:  # noqa: BLE001 — one instance must never abort the whole leg
        logger.exception("[SWE-eval] instance failed: %s", inst.instance_id)
    pred = {
        "instance_id": inst.instance_id,
        "model_name_or_path": config.name,
        "model_patch": patch,
    }
    met = {"instance_id": inst.instance_id, "config": config.name, **metrics}
    return pred, met


def run_config(
    config: RunConfig, instances: list[Instance], out_dir: Path, workers: int = 1
) -> None:
    """Run every instance through Claude Code for one config; write predictions + metrics.

    Each instance is isolated in its own scratch clone, so the leg's tasks are independent
    and can run concurrently. ``workers`` controls how many ``claude`` agents run at once:
    1 = sequential (default), N = up to N in parallel via a thread pool (each task is mostly
    subprocess I/O, so threads parallelize well). A failure on one instance records an empty
    patch and continues — one bad repo never aborts the run.

    Args:
        config: The leg to run (sonnet/opus/router).
        instances: Tasks to evaluate (identical across configs).
        out_dir: Root output dir; predictions/ and metrics/ are created under it.
        workers: Max concurrent agents. Bound it to provider rate limits + host CPU/RAM.
    """
    pred_path = out_dir / "predictions" / f"{config.name}.jsonl"
    met_path = out_dir / "metrics" / f"{config.name}.jsonl"
    trans_dir = out_dir / "transcripts"
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    met_path.parent.mkdir(parents=True, exist_ok=True)
    trans_dir.mkdir(parents=True, exist_ok=True)

    # Validate the env (token resolution) ONCE up front. config.env() raises on a missing
    # token; doing it here fails the whole run fast — inside the per-instance work its
    # RuntimeError would be swallowed and silently turn every instance into an empty patch.
    config.env()

    # Baseline (Bedrock) legs need a model id; it's read from the environment so no specific
    # model is baked into the repo. Fail loudly here rather than running an empty model and
    # producing a misleading 0% — e.g. the Opus leg needs BASELINE_OPUS_MODEL set.
    if config.env_overrides.get("CLAUDE_CODE_USE_BEDROCK") == "1" and not config.env_overrides.get(
        "ANTHROPIC_MODEL"
    ):
        raise RuntimeError(
            f"{config.name}: no baseline model id set — export the model id you want to "
            "benchmark (BASELINE_OPUS_MODEL / BASELINE_SONNET_MODEL)."
        )

    n = len(instances)
    done = [0]
    write_lock = threading.Lock()
    with pred_path.open("w") as pf, met_path.open("w") as mf:

        def handle(inst: Instance) -> None:
            pred, met = _process_one(config, inst, trans_dir)
            # Results may finish out of order under parallelism; the rows are keyed by
            # instance_id so ordering doesn't matter. Serialize writes under a lock.
            with write_lock:
                done[0] += 1
                logger.info(
                    "[SWE-eval] %s %d/%d done %s",
                    config.name,
                    done[0],
                    n,
                    inst.instance_id,
                )
                pf.write(json.dumps(pred) + "\n")
                mf.write(json.dumps(met) + "\n")
                pf.flush()
                mf.flush()

        if workers <= 1:
            for inst in instances:
                handle(inst)
        else:
            logger.info(
                "[SWE-eval] %s running %d tasks, %d concurrent", config.name, n, workers
            )
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                list(ex.map(handle, instances))
    logger.info("[SWE-eval] %s done -> %s", config.name, pred_path)
