#!/usr/bin/env bash
# Pre-bake Claude Code into each task base image ONCE so the claude-code agent skips its slow
# per-task in-container reinstall (apt + node + npm install -g claude-code, ~2-3 min EACH).
#
# The 45 tasks share only ~7 base images, so we build a "<base> + claude-code" variant per base
# (Docker-cached) and repoint every task Dockerfile's FROM at it. After this, the agent's
# install step finds `claude` already on PATH and exits immediately -> container starts the
# agent in seconds instead of minutes.
#
# Idempotent + bash-3.2 (macOS) compatible.
set -uo pipefail
DATASET="${TB_DATASET_PATH:-/tmp/tb45}"
CC_VERSION="${CC_VERSION:-latest}"

sanitize() { echo "$1" | sed 's#[/:]#-#g'; }

# 1) Collect unique base images that are NOT already our baked variants (no mapfile on bash 3.2).
BASES=()
while IFS= read -r line; do
  [ -n "$line" ] && BASES+=("$line")
done < <(grep -rhiE '^[[:space:]]*FROM ' "$DATASET"/*/Dockerfile \
  | sed -E 's/^[[:space:]]*[Ff][Rr][Oo][Mm][[:space:]]+//' | awk '{print $1}' \
  | grep -v '^tbcc-' | sort -u)

echo "[prebake] ${#BASES[@]} unique base image(s) to bake:"
printf '  %s\n' "${BASES[@]}"

# 2) Build a claude-code variant per base (parallel; Docker layer-caches the install).
pids=""
for base in "${BASES[@]}"; do
  tag="tbcc-$(sanitize "$base")"
  tmpd=$(mktemp -d)
  cat > "$tmpd/Dockerfile" <<DOCKER
FROM $base
RUN (command -v apt-get >/dev/null 2>&1) && \\
    apt-get update && apt-get install -y --no-install-recommends curl ca-certificates && \\
    curl -fsSL https://deb.nodesource.com/setup_22.x | bash - && \\
    apt-get install -y --no-install-recommends nodejs && \\
    npm install -g @anthropic-ai/claude-code@${CC_VERSION} && \\
    npm cache clean --force && rm -rf /var/lib/apt/lists/* || true
RUN command -v claude >/dev/null 2>&1 && echo "claude OK" || echo "WARN claude missing"
DOCKER
  ( docker build -t "$tag" "$tmpd" > "/tmp/prebake-$tag.log" 2>&1 \
      && echo "[prebake] built $tag" \
      || echo "[prebake] FAILED $tag (see /tmp/prebake-$tag.log)"; rm -rf "$tmpd" ) &
  pids="$pids $!"
done
for p in $pids; do wait "$p"; done

# 3) Repoint every task Dockerfile FROM at its baked variant (Python = portable, no BSD sed pain).
DATASET="$DATASET" python3 - <<'PY'
import os, re, subprocess, glob
ds = os.environ["DATASET"]
def sanitize(s): return re.sub(r"[/:]", "-", s)
def have_image(tag):
    return subprocess.run(["docker","image","inspect",tag],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
n = 0
for df in glob.glob(os.path.join(ds, "*", "Dockerfile")):
    lines = open(df).read().splitlines()
    out, changed = [], False
    for ln in lines:
        m = re.match(r"^(\s*FROM\s+)(\S+)(.*)$", ln, re.I)
        if m and not m.group(2).startswith("tbcc-"):
            tag = "tbcc-" + sanitize(m.group(2))
            if have_image(tag):
                ln = m.group(1) + tag + m.group(3); changed = True
        out.append(ln)
    if changed:
        open(df, "w").write("\n".join(out) + "\n"); n += 1
print(f"[prebake] repointed {n} task Dockerfile(s) to baked images")
PY
echo "[prebake] done."
