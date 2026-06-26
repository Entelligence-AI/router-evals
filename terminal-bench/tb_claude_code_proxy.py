"""terminal-bench Claude Code agent that routes through an external Anthropic-compatible
proxy (our OpenRouter Auto shim) instead of the real Anthropic API.

The stock ``claude-code`` agent runs ``claude -p`` *inside* the task container but only
forwards ``ANTHROPIC_API_KEY``/``ANTHROPIC_MODEL`` — not the base URL — so it always hits
api.anthropic.com. This subclass adds ``ANTHROPIC_BASE_URL`` (and the auth-token alias) to
the in-container env, pointing at the host proxy via ``host.docker.internal`` (Docker
Desktop maps that to the host). With that, the real Claude Code harness drives the task but
every LLM call is served by ``openrouter/auto`` — a true Claude-Code-harness benchmark of
OpenRouter's router, apples-to-apples with how we drive our own router.

Usage (run from the terminal-bench/ dir so the import path resolves):
    tb run --agent-import-path \\
        tb_claude_code_proxy:ProxiedClaudeCodeAgent ...

Env (host side, read at construction):
    PROXY_BASE_URL   base URL the container should call (default
                     http://host.docker.internal:8011). Must be reachable from the
                     container, so NOT 127.0.0.1.
    ANTHROPIC_API_KEY  any placeholder — the proxy ignores it and uses OPENROUTER_API_KEY.
"""

import os
from pathlib import Path

from terminal_bench.agents.installed_agents.claude_code.claude_code_agent import (
    ClaudeCodeAgent,
)
from terminal_bench.utils.template_utils import render_setup_script

_DEFAULT_BASE_URL = "http://host.docker.internal:8011"


class ProxiedClaudeCodeAgent(ClaudeCodeAgent):
    """Claude Code agent whose in-container env points Anthropic calls at the proxy."""

    @property
    def _env(self) -> dict[str, str]:
        """Base Claude Code env plus the proxy base URL so calls leave the container.

        Returns:
            The parent env (API key + optional model) with ``ANTHROPIC_BASE_URL`` and
            ``ANTHROPIC_AUTH_TOKEN`` added so the in-container ``claude`` CLI talks to the
            host proxy rather than api.anthropic.com.
        """
        env = dict(super()._env)
        base_url = os.environ.get("PROXY_BASE_URL", _DEFAULT_BASE_URL)
        env["ANTHROPIC_BASE_URL"] = base_url
        # Some Claude Code versions read the auth token from this alias; mirror the key.
        env["ANTHROPIC_AUTH_TOKEN"] = env.get("ANTHROPIC_API_KEY", "proxy-placeholder")
        # Skip the CLI's first-run onboarding / telemetry prompts in headless runs.
        env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
        env["DISABLE_TELEMETRY"] = "1"
        # OpenRouter Auto routes to reasoning models (gpt-5.x) that stall 60-120s before the
        # first token; raise the CLI's request timeout so it doesn't abort mid-call. The proxy
        # also emits SSE pings, but this is a belt-and-suspenders ceiling.
        env["API_TIMEOUT_MS"] = os.environ.get("CC_API_TIMEOUT_MS", "600000")
        return env

    @property
    def _install_agent_script_path(self) -> Path:
        """Render the skip-if-present install script (fast path for pre-baked base images).

        When the base image was pre-baked (prebake_claude_code.sh installs claude at build
        time), this script no-ops in seconds instead of the ~2-3 min nvm + npm install the
        stock agent runs per task. Falls back to the full install if claude is absent, so
        un-baked bases still work. The template lives next to this file.

        Returns:
            Path to the rendered, executable install script (a temp file).
        """
        import os as _os
        import tempfile

        template_path = Path(__file__).parent / "cc-install-skip.sh.j2"
        script_content = render_setup_script(
            template_path, self._get_template_variables()
        )
        temp_file = tempfile.NamedTemporaryFile(mode="w", suffix=".sh", delete=False)
        temp_file.write(script_content)
        temp_file.close()
        _os.chmod(temp_file.name, 0o755)
        return Path(temp_file.name)
