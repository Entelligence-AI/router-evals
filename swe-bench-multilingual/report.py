"""Aggregate per-instance results into the 3-way comparison report.

Pure functions (no IO) so the aggregation is unit-tested: given per-config rows and the
grader's resolved-id sets, produce one summary per config and render the markdown table.
IO (reading the jsonl files, joining the gateway-cost export) lives in the orchestrators
(``run_multilingual.py`` / ``run_smoke.py``).

The headline the report is built around: **resolution rate vs cost**. The router wins if
it matches Opus's resolution rate at materially lower cost — i.e. it lands up-and-left of
the Sonnet->Opus line on a cost-vs-quality plot.
"""

from collections.abc import Iterable


def pick_cost(row: dict, cost_source: str) -> float:
    """Per-task cost for a row, from the config's cost source.

    "gateway" rows (the router leg) must use the gateway cost-export — Claude Code can't
    know the gateway's actual cost accounting. We fall back to the agent's own estimate
    only if a gateway cost wasn't joined in, so a missing export degrades visibly
    (agent-priced) rather than silently reporting $0.
    """
    if cost_source == "gateway":
        gw = row.get("gateway_paid_usd")
        if gw is not None:
            return float(gw)
    return float(row.get("agent_cost_usd") or 0.0)


def aggregate(
    config_name: str, rows: Iterable[dict], resolved_ids: set[str], cost_source: str
) -> dict:
    """Summarize one config's rows against the grader's resolved set.

    Args:
        config_name: "sonnet" | "opus" | "router".
        rows: Per-instance metric dicts for this config.
        resolved_ids: instance_ids the grader marked resolved.
        cost_source: "agent" | "gateway" (selects which cost field to sum).

    Returns:
        Summary dict with counts, resolution_rate, cost totals/means, token totals,
        mean tool-calls/turns, cost_per_resolved, and merged models_used.
    """
    rows = list(rows)
    n = len(rows)
    resolved = sum(1 for r in rows if r["instance_id"] in resolved_ids)
    total_cost = sum(pick_cost(r, cost_source) for r in rows)
    models_used: dict[str, int] = {}
    for r in rows:
        for m, c in (r.get("models_used") or {}).items():
            models_used[m] = models_used.get(m, 0) + c

    def _sum(field: str) -> int:
        return sum(int(r.get(field) or 0) for r in rows)

    return {
        "config": config_name,
        "n": n,
        "resolved": resolved,
        "resolution_rate": resolved / n if n else 0.0,
        "total_cost_usd": total_cost,
        "mean_cost_usd": total_cost / n if n else 0.0,
        "cost_per_resolved_usd": total_cost / resolved if resolved else float("inf"),
        "mean_tool_calls": _sum("num_tool_calls") / n if n else 0.0,
        "mean_turns": _sum("num_turns") / n if n else 0.0,
        "input_tokens": _sum("input_tokens"),
        "output_tokens": _sum("output_tokens"),
        "cache_read_tokens": _sum("cache_read_tokens"),
        "cache_write_tokens": _sum("cache_write_tokens"),
        "models_used": models_used,
    }


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def _usd(x: float) -> str:
    return "n/a" if x == float("inf") else f"${x:,.3f}"


def render_report(summaries: list[dict], baseline_name: str = "opus") -> str:
    """Render the comparison as markdown: a per-config table + savings-vs-baseline lines.

    Args:
        summaries: One aggregate() result per config.
        baseline_name: The quality/cost ceiling to measure savings against (Opus).

    Returns:
        Markdown string ready to write to a file / paste into a doc.
    """
    by_name = {s["config"]: s for s in summaries}
    base = by_name.get(baseline_name)
    order = [s for s in ("sonnet", "opus", "router") if s in by_name] + [
        c for c in by_name if c not in ("sonnet", "opus", "router")
    ]

    lines = ["# Router vs Sonnet vs Opus — SWE-bench Verified", ""]
    header = "| metric | " + " | ".join(order) + " |\n|---|" + "---|" * len(order)
    lines.append(header)

    def row(label: str, fmt) -> str:
        return "| " + label + " | " + " | ".join(fmt(by_name[c]) for c in order) + " |"

    lines += [
        row("instances", lambda s: str(s["n"])),
        row("resolved", lambda s: f"{s['resolved']}/{s['n']}"),
        row("**resolution rate**", lambda s: f"**{_pct(s['resolution_rate'])}**"),
        row("total cost", lambda s: _usd(s["total_cost_usd"])),
        row("mean $/task", lambda s: _usd(s["mean_cost_usd"])),
        row("**$/resolved task**", lambda s: f"**{_usd(s['cost_per_resolved_usd'])}**"),
        row("mean tool calls", lambda s: f"{s['mean_tool_calls']:.1f}"),
        row("mean turns", lambda s: f"{s['mean_turns']:.1f}"),
        row("input tokens", lambda s: f"{s['input_tokens']:,}"),
        row("output tokens", lambda s: f"{s['output_tokens']:,}"),
        row("cache read tokens", lambda s: f"{s['cache_read_tokens']:,}"),
    ]

    if base and base["total_cost_usd"]:
        lines += ["", f"## Savings & quality vs {baseline_name} (the ceiling)", ""]
        for c in order:
            s = by_name[c]
            saved = base["total_cost_usd"] - s["total_cost_usd"]
            saved_pct = saved / base["total_cost_usd"]
            quality_delta = s["resolution_rate"] - base["resolution_rate"]
            lines.append(
                f"- **{c}**: {_pct(s['resolution_rate'])} resolved "
                f"({'+' if quality_delta >= 0 else ''}{_pct(quality_delta)} vs {baseline_name}), "
                f"{_usd(s['total_cost_usd'])} total "
                f"({'saved ' + _pct(saved_pct) if saved >= 0 else 'cost ' + _pct(-saved_pct) + ' more'})"
            )

    # Router model distribution: shows what the router actually picked across the run.
    router = by_name.get("router")
    if router and router["models_used"]:
        lines += ["", "## Router model distribution (assistant turns)", ""]
        total = sum(router["models_used"].values()) or 1
        for m, c in sorted(router["models_used"].items(), key=lambda kv: -kv[1]):
            lines.append(f"- `{m}`: {c} ({_pct(c / total)})")

    return "\n".join(lines) + "\n"
