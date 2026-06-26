"""Load a language-stratified subset of SWE-bench Multilingual.

SWE-bench Verified (``dataset.py``) is Python-only, so it can't answer "how does the
router do ACROSS languages". This module loads ``SWE-bench/SWE-bench_Multilingual`` —
300 human-validated real GitHub issues spanning 9 languages (C, C++, Go, Java,
JavaScript, PHP, Ruby, Rust, TypeScript) — and returns a small subset spread as evenly
as possible across those languages, so a 10-task run exercises one task per language
rather than 10 tasks in one repo.

The dataset carries the same task fields as Verified (repo, base_commit,
problem_statement, FAIL_TO_PASS/PASS_TO_PASS) but **no language column**, so we derive
the language from the repo via ``REPO_LANGUAGE`` below — the dataset's repo set is fixed
(41 repos), so a static map is exact and needs no network. An unmapped repo (a future
dataset addition) falls into the ``"unknown"`` bucket and is logged, never dropped.

The returned ``MLInstance`` is duck-compatible with ``run_agent.run_config`` (same four
attributes it reads) plus a ``language`` tag used only for stratification + reporting.
"""

import logging
from collections import defaultdict
from dataclasses import dataclass

logger = logging.getLogger(__name__)

DATASET_NAME = "SWE-bench/SWE-bench_Multilingual"

# Repo -> primary language. The dataset's 41 repos are a closed set, so this static map is
# exact (verified against the loaded `test` split). Language = the repo's primary
# implementation language, which is also the language of the patch/tests the grader runs
# (e.g. micropython is C-with-Python-stdlib; SWE-bench Multilingual classes it as C).
REPO_LANGUAGE: dict[str, str] = {
    # C
    "jqlang/jq": "C",
    "redis/redis": "C",
    "valkey-io/valkey": "C",
    "micropython/micropython": "C",
    # C++
    "fmtlib/fmt": "C++",
    "nlohmann/json": "C++",
    # Go
    "caddyserver/caddy": "Go",
    "gin-gonic/gin": "Go",
    "gohugoio/hugo": "Go",
    "hashicorp/terraform": "Go",
    "prometheus/prometheus": "Go",
    # Java
    "apache/druid": "Java",
    "apache/lucene": "Java",
    "google/gson": "Java",
    "javaparser/javaparser": "Java",
    "projectlombok/lombok": "Java",
    "reactivex/rxjava": "Java",
    # JavaScript
    "axios/axios": "JavaScript",
    "babel/babel": "JavaScript",
    "mrdoob/three.js": "JavaScript",
    "preactjs/preact": "JavaScript",
    # PHP
    "briannesbitt/carbon": "PHP",
    "laravel/framework": "PHP",
    "php-cs-fixer/php-cs-fixer": "PHP",
    "phpoffice/phpspreadsheet": "PHP",
    # Ruby
    "faker-ruby/faker": "Ruby",
    "fastlane/fastlane": "Ruby",
    "fluent/fluentd": "Ruby",
    "jekyll/jekyll": "Ruby",
    "jordansissel/fpm": "Ruby",
    "rubocop/rubocop": "Ruby",
    # Rust
    "astral-sh/ruff": "Rust",
    "burntsushi/ripgrep": "Rust",
    "nushell/nushell": "Rust",
    "sharkdp/bat": "Rust",
    "tokio-rs/axum": "Rust",
    "tokio-rs/tokio": "Rust",
    "uutils/coreutils": "Rust",
    # TypeScript
    "facebook/docusaurus": "TypeScript",
    "immutable-js/immutable-js": "TypeScript",
    "vuejs/core": "TypeScript",
}


@dataclass(frozen=True)
class MLInstance:
    """One SWE-bench Multilingual task (Verified-compatible + a language tag).

    Attributes:
        instance_id: Unique id (e.g. "apache__druid-13704"); the join key everywhere.
        repo: "owner/name" GitHub slug.
        base_commit: Commit the agent starts from (repo state before the fix).
        problem_statement: The issue text handed to the agent as the task.
        language: Primary language, derived from ``repo`` via ``REPO_LANGUAGE``
            ("unknown" if the repo isn't mapped). Used for stratification + reporting,
            never sent to the agent.
    """

    instance_id: str
    repo: str
    base_commit: str
    problem_statement: str
    language: str


def language_for_repo(repo: str) -> str:
    """Return the primary language for a repo slug, or ``"unknown"`` if unmapped."""
    return REPO_LANGUAGE.get(repo, "unknown")


def load_multilingual_subset(limit: int = 10) -> list[MLInstance]:
    """Return a deterministic, language-stratified subset of SWE-bench Multilingual.

    Picking the first N by id would cluster in one repo/language; instead we round-robin
    across LANGUAGES (each language's instances sorted by instance_id): lang0[0],
    lang1[0], ..., lang0[1], ... — so a 10-task budget covers as many of the 9 languages
    as possible (one each, then a second pass) before ever taking two from one language.
    Fully deterministic (no RNG): the same subset every run, so re-runs and any baseline
    legs evaluate identical tasks.

    Args:
        limit: Number of instances to evaluate (subset size).

    Returns:
        Stratified list of MLInstance, length <= limit, ordered language-round-robin.

    Raises:
        RuntimeError: If the ``datasets`` dependency is missing (with the install hint).
    """
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "SWE-bench Multilingual eval needs the 'datasets' package: "
            "`uv add datasets` (or pip install datasets)."
        ) from exc

    rows = load_dataset(DATASET_NAME, split="test")
    by_lang: dict[str, list[MLInstance]] = defaultdict(list)
    unmapped: set[str] = set()
    for r in rows:
        lang = language_for_repo(r["repo"])
        if lang == "unknown":
            unmapped.add(r["repo"])
        by_lang[lang].append(
            MLInstance(
                r["instance_id"],
                r["repo"],
                r["base_commit"],
                r["problem_statement"],
                lang,
            )
        )
    if unmapped:
        # A repo the static map doesn't know — the dataset grew. Surface it (the task is
        # still included, bucketed as "unknown") so the map can be updated, rather than
        # silently skewing the language spread.
        logger.warning(
            "[SWE-eval] %d unmapped repo(s) -> 'unknown' language: %s",
            len(unmapped),
            sorted(unmapped),
        )
    all_instances = [inst for lst in by_lang.values() for inst in lst]
    subset = stratify_by_language(all_instances, limit)
    n_langs = len({i.language for i in subset})
    logger.info(
        "[SWE-eval] loaded %d multilingual instances across %d languages",
        len(subset),
        n_langs,
    )
    return subset


def stratify_by_language(
    instances: "list[MLInstance]", limit: int
) -> "list[MLInstance]":
    """Round-robin across languages for the widest language spread under a budget.

    Picking the first N by id would cluster in one repo/language; instead we round-robin
    across LANGUAGES (each language's instances sorted by instance_id): lang0[0],
    lang1[0], ..., lang0[1], ... — so a small budget covers as many languages as possible
    (one each, then a second pass) before taking two from any one language. Deterministic
    (no RNG), so the same subset every run. Pure (no IO) so it's unit-tested offline.

    Args:
        instances: All candidate MLInstance (any order).
        limit: Maximum number to return.

    Returns:
        Stratified list, length <= limit, ordered language-round-robin.
    """
    by_lang: dict[str, list[MLInstance]] = defaultdict(list)
    for inst in instances:
        by_lang[inst.language].append(inst)
    for lst in by_lang.values():
        lst.sort(key=lambda i: i.instance_id)
    languages = sorted(by_lang)  # deterministic language order
    subset: list[MLInstance] = []
    rank = 0
    while len(subset) < limit and any(rank < len(by_lang[lang]) for lang in languages):
        for lang in languages:
            if rank < len(by_lang[lang]):
                subset.append(by_lang[lang][rank])
                if len(subset) >= limit:
                    break
        rank += 1
    return subset
