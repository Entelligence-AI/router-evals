"""Evaluate the router over a language-stratified SWE-bench Multilingual subset.

Same Claude Code harness / grader / report code as the Python-only SWE-bench Verified
suite, but the instances span 9 languages (C/C++/Go/Java/JS/PHP/Ruby/Rust/TS), so it
answers "how does the router do — accuracy AND cost — across LANGUAGES", and reports a
per-language breakdown.

    # See the plan without spending anything (loads the 10 tasks, prints the config it
    # WOULD run). No agent calls, no Docker, no token required.
    python run_multilingual.py --limit 10 --dry-run

    # Real run: router leg only (default), then grade with the multilingual grader.
    python run_multilingual.py --limit 10 --out runs/ml-2026-06-22

    # Add the baselines for a 3-way (expensive).
    python run_multilingual.py --out runs/ml --configs sonnet opus router

Defaults to the ``router`` leg only (the system under test); add ``sonnet``/``opus`` for
the cost/quality floor/ceiling. For cost accounting and the gateway-cost join see the
README: the router leg's TRUE cost is the gateway cost-export, not Claude Code's own
estimate.
"""

import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path

import run_agent
from configs import BASELINE_CONFIG, CONFIGS
from grade import grade
from multilingual import DATASET_NAME, MLInstance, load_multilingual_subset
from report import _pct, _usd, aggregate, pick_cost, render_report

logger = logging.getLogger(__name__)


def _read_jsonl(path: Path) -> list[dict]:
    """Read a JSONL file into a list of dicts (empty list if absent)."""
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _join_gateway_costs(rows: list[dict], gateway_export: Path) -> None:
    """Attach per-instance router cost from a gateway cost-export, in place.

    See the README for how to produce the export (tag each gateway request with its
    instance_id, sum your gateway's cost rows per instance). Rows without a match keep their
    (visibly-labeled) agent-side cost.
    """
    costs = {
        r["instance_id"]: r for r in _read_jsonl(gateway_export) if "instance_id" in r
    }
    for row in rows:
        gw = costs.get(row["instance_id"])
        if gw:
            row["gateway_paid_usd"] = gw.get("gateway_paid_usd")
            row["gateway_baseline_usd"] = gw.get("gateway_baseline_usd")


def _print_dry_run(instances: list[MLInstance], config_names: list[str]) -> None:
    """Print the plan (selected tasks + the config that would run) without executing.

    Validates the two things a dry run can verify offline: (1) the dataset loads and the
    language-stratified subset is what we expect, and (2) the run configs resolve. It does
    NOT resolve secret env (token) or call the agent/Docker — so it's free and safe to run
    on a machine that isn't yet set up for a real run.
    """
    by_lang: dict[str, list[MLInstance]] = defaultdict(list)
    for inst in instances:
        by_lang[inst.language].append(inst)

    print(
        f"\n=== DRY RUN — {len(instances)} tasks across "
        f"{len(by_lang)} languages (dataset: {DATASET_NAME}) ===\n"
    )
    print(f"{'#':>2}  {'language':<11} {'repo':<26} instance_id")
    print(f"{'-' * 2}  {'-' * 11} {'-' * 26} {'-' * 24}")
    for i, inst in enumerate(instances, 1):
        print(f"{i:>2}  {inst.language:<11} {inst.repo:<26} {inst.instance_id}")

    print(
        "\nLanguage spread:",
        ", ".join(f"{lang}={len(v)}" for lang, v in sorted(by_lang.items())),
    )

    print("\n=== Configs that WOULD run (env not resolved; no secrets read) ===")
    for name in config_names:
        cfg = CONFIGS[name]
        print(f"\n[{name}]  cost_source={cfg.cost_source}")
        for k, v in cfg.env_overrides.items():
            # A "$VAR" value is a required env var resolved at real-run time; show the var
            # name + whether it's set, but never its value.
            if isinstance(v, str) and v.startswith("$"):
                import os

                present = "set" if os.environ.get(v[1:]) else "MISSING"
                print(f"    {k} = <env:{v[1:]}> [{present}]")
            else:
                print(f"    {k} = {v}")
    print(
        f"\nPer instance the agent would run: claude -p <task> "
        f"--permission-mode acceptEdits --max-turns {run_agent._MAX_TURNS} "
        f"(timeout {run_agent._AGENT_TIMEOUT_S}s)"
    )
    print(
        "\nNo agent calls, no Docker, no credits spent. "
        "Drop --dry-run (and set the leg's token / AWS creds / gateway) to run for real.\n"
    )


def _render_language_breakdown(
    rows: list[dict],
    resolved_ids: set[str],
    instances: list[MLInstance],
    cost_source: str,
) -> str:
    """Render a per-language accuracy + cost table for one leg (the multilingual angle).

    Args:
        rows: Per-instance metric dicts for the leg.
        resolved_ids: instance_ids the grader marked resolved.
        instances: The evaluated subset (supplies each instance_id's language).
        cost_source: "agent" | "gateway" (which cost field to sum).

    Returns:
        Markdown table: one row per language with resolved/n and total cost.
    """
    lang_of = {i.instance_id: i.language for i in instances}
    agg: dict[str, dict] = defaultdict(lambda: {"n": 0, "resolved": 0, "cost": 0.0})
    for r in rows:
        lang = lang_of.get(r["instance_id"], "unknown")
        a = agg[lang]
        a["n"] += 1
        a["resolved"] += 1 if r["instance_id"] in resolved_ids else 0
        a["cost"] += pick_cost(r, cost_source)

    lines = [
        "",
        "## Per-language breakdown (router)",
        "",
        "| language | resolved | rate | total cost |",
        "|---|---|---|---|",
    ]
    for lang in sorted(agg):
        a = agg[lang]
        rate = a["resolved"] / a["n"] if a["n"] else 0.0
        lines.append(
            f"| {lang} | {a['resolved']}/{a['n']} | {_pct(rate)} | {_usd(a['cost'])} |"
        )
    return "\n".join(lines)


def main() -> None:
    """CLI entrypoint — see module docstring for usage."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    ap = argparse.ArgumentParser(
        description="Router eval over SWE-bench Multilingual (accuracy + cost, per language)"
    )
    ap.add_argument("--limit", type=int, default=10, help="instances to evaluate")
    ap.add_argument("--out", type=Path, help="output dir (required unless --dry-run)")
    ap.add_argument(
        "--configs",
        nargs="+",
        default=["router"],
        choices=list(CONFIGS),
        help="legs to run (default: router only; add sonnet/opus for a 3-way)",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="load the subset + print the plan; run nothing, spend nothing",
    )
    ap.add_argument(
        "--report-only",
        action="store_true",
        help="skip running/grading; just rebuild the report from existing files",
    )
    ap.add_argument("--max-workers", type=int, default=4, help="grader Docker workers")
    args = ap.parse_args()

    instances = load_multilingual_subset(args.limit)

    if args.dry_run:
        _print_dry_run(instances, args.configs)
        return

    if args.out is None:
        ap.error("--out is required for a real run (only --dry-run may omit it)")
    args.out.mkdir(parents=True, exist_ok=True)

    summaries = []
    for name in args.configs:
        config = CONFIGS[name]
        pred_path = args.out / "predictions" / f"{name}.jsonl"
        met_path = args.out / "metrics" / f"{name}.jsonl"

        if not args.report_only:
            run_agent.run_config(config, instances, args.out)

        if not args.report_only and pred_path.exists():
            resolved = grade(
                pred_path,
                run_id=f"{args.out.name}-{name}",
                max_workers=args.max_workers,
                dataset_name=DATASET_NAME,
            )
        else:
            if not args.report_only:
                logger.warning(
                    "[SWE-eval] %s: no predictions at %s — using STALE cached resolved set",
                    name,
                    pred_path,
                )
            resolved = _read_resolved_cache(args.out, name)
        _write_resolved_cache(args.out, name, resolved)

        rows = _read_jsonl(met_path)
        if config.cost_source == "gateway":
            _join_gateway_costs(rows, args.out / "gateway_costs" / f"{name}.jsonl")
        summaries.append(aggregate(name, rows, resolved, config.cost_source))

    report_md = render_report(summaries, baseline_name=BASELINE_CONFIG)

    # Append the per-language breakdown for the router leg (the multilingual headline).
    if "router" in args.configs:
        rows = _read_jsonl(args.out / "metrics" / "router.jsonl")
        resolved = _read_resolved_cache(args.out, "router")
        report_md += (
            "\n"
            + _render_language_breakdown(
                rows, resolved, instances, CONFIGS["router"].cost_source
            )
            + "\n"
        )

    report_path = args.out / "report.md"
    report_path.write_text(report_md)
    logger.info("[SWE-eval] report -> %s", report_path)


def _resolved_cache_path(out: Path, name: str) -> Path:
    return out / "resolved" / f"{name}.json"


def _write_resolved_cache(out: Path, name: str, resolved: set[str]) -> None:
    """Persist a leg's resolved ids so --report-only can rebuild without re-grading."""
    p = _resolved_cache_path(out, name)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(sorted(resolved)))


def _read_resolved_cache(out: Path, name: str) -> set[str]:
    """Load a leg's previously-graded resolved ids (for --report-only / breakdown)."""
    p = _resolved_cache_path(out, name)
    return set(json.loads(p.read_text())) if p.exists() else set()


if __name__ == "__main__":
    main()
