"""Run configurations for the 3-way SWE-bench comparison.

The SAME Claude Code harness runs over the SAME instances; only the endpoint/model change:

    sonnet  — Claude Code -> Bedrock direct, pinned to Sonnet (cost floor)
    opus    — Claude Code -> Bedrock direct, pinned to Opus (quality ceiling)
    router  — Claude Code -> our local gateway (the router decides per turn, Bedrock-served)

The two Bedrock-direct baselines use Claude Code's native Bedrock mode
(``CLAUDE_CODE_USE_BEDROCK=1`` + the ``us.anthropic.*`` inference-profile ids), authing
off the local AWS chain — no Anthropic key. The router leg points at the local gateway with
the eval org's token; the gateway serves every tier (cheap Qwen/Kimi included) via the same
Bedrock account, so all three legs ultimately run on the same infra and are comparable.
"""

import os
from dataclasses import dataclass, field


@dataclass(frozen=True)
class RunConfig:
    """One leg of the comparison.

    Attributes:
        name: Stable id used in filenames/report ("sonnet" | "opus" | "router").
        env_overrides: Process-env overrides for the Claude Code subprocess.
        cost_source: "agent" = Claude Code's own total_cost_usd (the Bedrock-direct legs);
            "gateway" = a gateway cost-export (the only correct cost for the router leg).
    """

    name: str
    env_overrides: dict
    cost_source: str  # "agent" | "gateway"
    extra: dict = field(default_factory=dict)

    def env(self) -> dict:
        """Resolve the subprocess env overrides (filling token values from this machine)."""
        out = dict(self.env_overrides)
        for k, v in list(out.items()):
            if isinstance(v, str) and v.startswith("$"):
                resolved = os.environ.get(v[1:])
                if not resolved:
                    # Fail fast: an empty token silently auths every router instance with ""
                    # and burns a full run producing 0 patches / a misleading 0% resolved.
                    raise RuntimeError(
                        f"required env var {v[1:]!r} is not set — cannot build RunConfig env"
                    )
                out[k] = resolved
        return out


_REGION = os.environ.get("AWS_BEDROCK_REGION", "us-west-2")
_GATEWAY = os.environ.get("ROUTER_GATEWAY_URL", "http://127.0.0.1:8009")
# The eval org's token (minted into the local DB). Set ROUTER_EVAL_TOKEN in the shell.
_ROUTER_TOKEN_ENV = "ROUTER_EVAL_TOKEN"
# OpenRouter Auto baseline: Claude Code -> our Anthropic->OpenRouter proxy -> openrouter/auto.
_OPENROUTER_PROXY = os.environ.get("OPENROUTER_PROXY_URL", "http://127.0.0.1:8011")

# Baseline model ids are read from the environment so the eval runs against whatever
# provider/models you have access to — set them to any Bedrock inference-profile id (or any
# provider's model id via a Claude-Code-compatible endpoint). Only the model id changes; the
# harness is identical. Sonnet keeps a public default; supply the Opus (ceiling) baseline
# yourself via BASELINE_OPUS_MODEL — no model id is baked into the repo.
_SONNET_MODEL = os.environ.get("BASELINE_SONNET_MODEL", "us.anthropic.claude-sonnet-4-6")
_OPUS_MODEL = os.environ.get("BASELINE_OPUS_MODEL", "")
# Small fast model for the baseline legs' background turns; override for your provider.
_SMALL_FAST_MODEL = os.environ.get(
    "BASELINE_SMALL_FAST_MODEL", "us.anthropic.claude-haiku-4-5-20251001-v1:0"
)


def _bedrock_leg(name: str, bedrock_model_id: str) -> RunConfig:
    """A baseline leg: Claude Code in native Bedrock mode pinned to one model."""
    return RunConfig(
        name,
        {
            "CLAUDE_CODE_USE_BEDROCK": "1",
            "AWS_REGION": _REGION,
            "ANTHROPIC_MODEL": bedrock_model_id,
            # Pin the small fast model too, so background turns don't silently hit a
            # different price point and skew the leg's cost.
            "ANTHROPIC_SMALL_FAST_MODEL": _SMALL_FAST_MODEL,
        },
        cost_source="agent",
    )


CONFIGS: dict[str, RunConfig] = {
    "sonnet": _bedrock_leg("sonnet", _SONNET_MODEL),
    "opus": _bedrock_leg("opus", _OPUS_MODEL),
    "router": RunConfig(
        "router",
        {
            "ANTHROPIC_BASE_URL": _GATEWAY,
            "ANTHROPIC_AUTH_TOKEN": f"${_ROUTER_TOKEN_ENV}",
            "ANTHROPIC_API_KEY": f"${_ROUTER_TOKEN_ENV}",
            "ANTHROPIC_MODEL": "claude-sonnet-4-6",  # nominal; the router overrides per turn
            # Don't let Claude Code's Bedrock mode leak in from the shell for this leg.
            "CLAUDE_CODE_USE_BEDROCK": "0",
        },
        cost_source="gateway",
    ),
    # OpenRouter Auto baseline — Claude Code -> local Anthropic->OpenRouter proxy ->
    # openrouter/auto. The proxy (openrouter_proxy.py) holds the OpenRouter key, so the
    # client auth here is a placeholder the proxy ignores. Cost comes from the proxy's
    # per-request log (cost_source="openrouter"), not Claude Code's estimate.
    "openrouter": RunConfig(
        "openrouter",
        {
            "ANTHROPIC_BASE_URL": _OPENROUTER_PROXY,
            "ANTHROPIC_AUTH_TOKEN": "x",
            "ANTHROPIC_API_KEY": "x",
            "ANTHROPIC_MODEL": "openrouter/auto",  # nominal; proxy forces openrouter/auto
            "CLAUDE_CODE_USE_BEDROCK": "0",
        },
        cost_source="openrouter",
    ),
}

# The model whose direct cost is the savings BASELINE (matches the gateway's own Opus baseline).
BASELINE_CONFIG = "opus"
