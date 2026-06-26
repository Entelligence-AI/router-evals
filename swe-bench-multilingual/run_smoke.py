"""Smoke run: router Eco + Balanced + a plain-Sonnet baseline over N multilingual tasks.

Drives several legs over the SAME language-stratified SWE-bench Multilingual tasks:

    sonnet           — Claude Code -> Bedrock, pinned to Sonnet (the baseline / cost floor)
    router-balanced  — Claude Code -> router gateway, tier = "balanced"
    router-eco       — Claude Code -> router gateway, tier = "cheap-first" (Eco)
    openrouter       — Claude Code -> OpenRouter Auto via the proxy (an external baseline)

The two router legs are the SAME endpoint; the tier is server-side, so each router leg first
runs an operator-supplied command (``ROUTER_SET_TIER_CMD``) to switch the tier. Cost for the
router legs is the gateway's TRUE cost — Claude Code's own estimate is wrong through a router
— which you supply as a small cost-export file per leg (see ``_gateway_cost``); the Sonnet
leg uses Claude Code's own ``total_cost_usd`` (real Bedrock price) and the OpenRouter leg
uses the proxy's per-request log.

Prereqs (all verified before a real run): the router gateway running with its provider keys
sourced, ``ROUTER_GATEWAY_URL`` pointing at it, ``ROUTER_EVAL_TOKEN`` set (gateway auth), the
``claude`` CLI on PATH, AWS creds (Sonnet leg), and Docker (grading). To switch tiers per
leg, also set ``ROUTER_SET_TIER_CMD`` (see ``_set_tier``).

    ROUTER_GATEWAY_URL=http://127.0.0.1:8009 ROUTER_EVAL_TOKEN=... \
    python run_smoke.py --tasks 1 --out runs/smoke
"""

import argparse
import json
import logging
import os
import subprocess
from dataclasses import replace
from pathlib import Path

from configs import CONFIGS
from grade import grade
from multilingual import DATASET_NAME, load_multilingual_subset
from report import _pct, _usd, aggregate
from run_agent import run_config

logger = logging.getLogger(__name__)

# leg name -> (base config in CONFIGS, router tier to switch to | None for the baselines).
LEGS: dict[str, tuple[str, str | None]] = {
    "sonnet": ("sonnet", None),
    "router-balanced": ("router", "balanced"),
    "router-eco": ("router", "cheap-first"),
    # OpenRouter Auto baseline — no tier (doesn't touch the router gateway); cost comes from
    # the proxy log. Requires the openrouter_proxy.py running (the launcher starts it).
    "openrouter": ("openrouter", None),
}


def _set_tier(tier: str | None) -> None:
    """Switch the router's server-side tier by running an operator-supplied command.

    The tier lives server-side, so switching it is deployment-specific and intentionally NOT
    hardcoded here. Supply the command via ``ROUTER_SET_TIER_CMD`` with a ``{tier}``
    placeholder, e.g.::

        export ROUTER_SET_TIER_CMD='my-router-admin set-tier --tier {tier}'

    A ``None`` tier (the baseline legs) is a no-op. If ``ROUTER_SET_TIER_CMD`` is unset, tier
    switching is skipped with a warning and every router leg runs against whatever tier is
    currently active — so set it yourself between legs, or run a single router leg.

    Args:
        tier: Tier to switch to, or ``None`` to skip (baseline legs).

    Raises:
        subprocess.CalledProcessError: if the supplied command exits non-zero.
    """
    if tier is None:
        return
    cmd = os.environ.get("ROUTER_SET_TIER_CMD")
    if not cmd:
        logger.warning(
            "[Smoke] ROUTER_SET_TIER_CMD unset — not switching tier; router legs will "
            "share the currently-active tier"
        )
        return
    subprocess.run(cmd.format(tier=tier), shell=True, check=True)
    logger.info("[Smoke] tier -> %s", tier)


def _read_jsonl(path: Path) -> list[dict]:
    """Read a JSONL file into a list of dicts (empty list if absent)."""
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _gateway_cost(export_path: Path) -> dict:
    """Sum a per-leg gateway cost-export -> the router leg's TRUE cost + model mix.

    Claude Code can't know the gateway's actual cost accounting, so a router leg's real cost
    comes from a cost-export you produce out-of-band (from your gateway's own accounting) and
    drop at ``<out>/gateway_costs/<leg>.jsonl`` — one JSON object per turn (or per instance)::

        {"paid_usd": <float>, "baseline_usd": <float, optional>, "model": <str, optional>}

    Args:
        export_path: Path to the leg's cost-export jsonl.

    Returns:
        ``{paid_usd, baseline_usd, models}`` summed over the file (``models`` counts how often
        each model id appears). An absent/empty file yields zeros — the report then falls back
        to the visibly-labeled agent estimate rather than silently reporting $0.
    """
    paid = baseline = 0.0
    models: dict[str, int] = {}
    for r in _read_jsonl(export_path):
        paid += float(r.get("paid_usd") or 0.0)
        baseline += float(r.get("baseline_usd") or 0.0)
        m = r.get("model")
        if m:
            models[m] = models.get(m, 0) + 1
    return {"paid_usd": paid, "baseline_usd": baseline, "models": models}


def _openrouter_cost(log_path: Path) -> dict:
    """Sum the OpenRouter proxy's per-request log -> the leg's TRUE cost + model mix.

    The proxy writes one ``{model, cost_usd, ...}`` line per request (cost is OpenRouter's
    own reported figure). The launcher points the proxy at a per-run log, so the whole file
    is this leg's spend. ``models`` counts how often Auto picked each model.
    """
    paid = 0.0
    models: dict[str, int] = {}
    for r in _read_jsonl(log_path):
        paid += float(r.get("cost_usd") or 0.0)
        m = r.get("model")
        if m:
            models[m] = models.get(m, 0) + 1
    return {"paid_usd": paid, "models": models}


def main() -> None:
    """CLI entrypoint — see module docstring for usage."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    ap = argparse.ArgumentParser(
        description="Smoke run: router Eco/Balanced + Sonnet baseline over multilingual tasks"
    )
    ap.add_argument(
        "--tasks", type=int, default=1, help="tasks to evaluate (default 1)"
    )
    ap.add_argument("--out", type=Path, required=True, help="output dir for this run")
    ap.add_argument(
        "--legs",
        nargs="+",
        default=list(LEGS),
        choices=list(LEGS),
        help="legs to run (default: all)",
    )
    ap.add_argument(
        "--no-grade",
        action="store_true",
        help="skip Docker grading (cost + model distribution only)",
    )
    ap.add_argument("--max-workers", type=int, default=4, help="grader Docker workers")
    ap.add_argument(
        "--parallel",
        type=int,
        default=1,
        help="concurrent agents per leg (1=sequential; the leg's tasks are independent)",
    )
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    instances = load_multilingual_subset(args.tasks)
    logger.info(
        "[Smoke] %d task(s): %s",
        len(instances),
        ", ".join(f"{i.language}:{i.instance_id}" for i in instances),
    )

    summaries: list[dict] = []
    try:
        for leg in args.legs:
            base_name, tier = LEGS[leg]
            _set_tier(tier)

            # A per-leg RunConfig: same env as the base config, but a distinct name so its
            # predictions/metrics land in their own files.
            config = replace(CONFIGS[base_name], name=leg)
            run_config(config, instances, args.out, workers=args.parallel)

            pred_path = args.out / "predictions" / f"{leg}.jsonl"
            if args.no_grade or not pred_path.exists():
                resolved: set[str] = set()
            else:
                resolved = grade(
                    pred_path,
                    run_id=f"{args.out.name}-{leg}",
                    max_workers=args.max_workers,
                    dataset_name=DATASET_NAME,
                )

            rows = _read_jsonl(args.out / "metrics" / f"{leg}.jsonl")
            summary = aggregate(leg, rows, resolved, config.cost_source)

            # Router legs: override cost + model distribution with the gateway cost-export.
            if config.cost_source == "gateway":
                w = _gateway_cost(args.out / "gateway_costs" / f"{leg}.jsonl")
                n = summary["n"] or 1
                if w["paid_usd"]:
                    summary["total_cost_usd"] = w["paid_usd"]
                    summary["mean_cost_usd"] = w["paid_usd"] / n
                    summary["cost_per_resolved_usd"] = (
                        w["paid_usd"] / summary["resolved"]
                        if summary["resolved"]
                        else float("inf")
                    )
                    summary["baseline_usd"] = w["baseline_usd"]
                    summary["models_used"] = w["models"]
                else:
                    logger.warning(
                        "[Smoke] %s: no gateway cost-export at gateway_costs/%s.jsonl — "
                        "reporting the (agent-estimated) cost instead",
                        leg,
                        leg,
                    )
            # OpenRouter leg: true cost + Auto's model distribution from the proxy log.
            elif config.cost_source == "openrouter":
                w = _openrouter_cost(args.out / "openrouter_log.jsonl")
                n = summary["n"] or 1
                summary["total_cost_usd"] = w["paid_usd"]
                summary["mean_cost_usd"] = w["paid_usd"] / n
                summary["cost_per_resolved_usd"] = (
                    w["paid_usd"] / summary["resolved"]
                    if summary["resolved"]
                    else float("inf")
                )
                summary["models_used"] = w["models"]
            summaries.append(summary)
            # Persist each leg's summary as it completes, so a leg run in a SEPARATE
            # invocation (e.g. the Eco leg re-run in parallel) still contributes to a
            # combined report, and a killed/partial run never loses finished legs.
            sdir = args.out / "summaries"
            sdir.mkdir(parents=True, exist_ok=True)
            (sdir / f"{leg}.json").write_text(json.dumps(summary))
    finally:
        # Restore the tier if the operator told us what to restore to (best-effort) — a smoke
        # run shouldn't leave the router reconfigured.
        restore = os.environ.get("ROUTER_RESTORE_TIER")
        if restore:
            _set_tier(restore)
            logger.info("[Smoke] restored tier -> %s", restore)

    # Render from ALL persisted leg summaries (this run's + any prior run's into the same
    # out dir), in canonical leg order, so the report is always the full comparison.
    ordered = [s for leg in LEGS for s in [_load_summary(args.out, leg)] if s]
    report = _render(ordered or summaries, args.tasks)
    (args.out / "report.md").write_text(report)
    print("\n" + report)
    logger.info("[Smoke] report -> %s", args.out / "report.md")


def _load_summary(out: Path, leg: str) -> dict | None:
    """Load a previously-persisted leg summary, or None if that leg hasn't run."""
    p = out / "summaries" / f"{leg}.json"
    return json.loads(p.read_text()) if p.exists() else None


def _render(summaries: list[dict], n_tasks: int) -> str:
    """Render the smoke comparison as markdown (accuracy + cost + model mix per leg)."""
    lines = [
        f"# Router smoke — {n_tasks} task(s), multilingual",
        "",
        "| leg | resolved | rate | total cost | $/task | mean turns | mean tools |",
        "|---|---|---|---|---|---|---|",
    ]
    for s in summaries:
        lines.append(
            f"| {s['config']} | {s['resolved']}/{s['n']} | {_pct(s['resolution_rate'])} "
            f"| {_usd(s['total_cost_usd'])} | {_usd(s['mean_cost_usd'])} "
            f"| {s['mean_turns']:.1f} | {s['mean_tool_calls']:.1f} |"
        )

    # Router savings vs the Opus-priced baseline carried in the cost-export.
    saved_lines = []
    for s in summaries:
        base = s.get("baseline_usd")
        if base:
            saved = base - s["total_cost_usd"]
            pct = saved / base if base else 0.0
            saved_lines.append(
                f"- **{s['config']}**: paid {_usd(s['total_cost_usd'])} vs "
                f"{_usd(base)} Opus-baseline → saved {_pct(pct)}"
            )
    if saved_lines:
        lines += ["", "## Savings vs Opus baseline (router legs)", "", *saved_lines]

    # The model distribution the router actually chose (from the gateway cost-export).
    for s in summaries:
        if s.get("models_used"):
            total = sum(s["models_used"].values()) or 1
            lines += ["", f"## Models used — {s['config']} (turns)", ""]
            for m, c in sorted(s["models_used"].items(), key=lambda kv: -kv[1]):
                lines.append(f"- `{m}`: {c} ({_pct(c / total)})")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
