"""Offline unit tests for the multilingual subset loader (no network / no datasets).

Covers the two pure pieces a dry run depends on: the repo->language mapping and the
language-stratification round-robin. The dataset load itself (load_multilingual_subset)
needs HuggingFace and is exercised by the --dry-run command, not here.
"""

from multilingual import (
    MLInstance,
    REPO_LANGUAGE,
    language_for_repo,
    stratify_by_language,
)


def _inst(instance_id: str, language: str) -> MLInstance:
    """A minimal MLInstance for stratification tests (only id + language matter here)."""
    return MLInstance(instance_id, "owner/repo", "deadbeef", "fix it", language)


def test_language_for_repo_known_and_unknown():
    assert language_for_repo("redis/redis") == "C"
    assert language_for_repo("tokio-rs/tokio") == "Rust"
    assert language_for_repo("vuejs/core") == "TypeScript"
    # An unmapped repo falls back to "unknown" rather than raising.
    assert language_for_repo("some/new-repo") == "unknown"


def test_repo_language_covers_nine_languages():
    """The map should span the 9 SWE-bench Multilingual languages."""
    assert set(REPO_LANGUAGE.values()) == {
        "C",
        "C++",
        "Go",
        "Java",
        "JavaScript",
        "PHP",
        "Ruby",
        "Rust",
        "TypeScript",
    }


def test_stratify_one_per_language_first():
    """With >= one instance per language, a budget of N<=#languages takes N distinct ones."""
    instances = [
        _inst(f"{lang}-{i}", lang)
        for lang in ("C", "Go", "Rust", "Java", "PHP")
        for i in range(3)
    ]
    picked = stratify_by_language(instances, limit=5)
    assert len(picked) == 5
    assert len({i.language for i in picked}) == 5  # one per language, no clustering


def test_stratify_second_pass_after_each_language_once():
    """Past #languages, it takes a SECOND from a language (round-robin), not 10 from one."""
    instances = [_inst(f"{lang}-{i}", lang) for lang in ("C", "Go") for i in range(5)]
    picked = stratify_by_language(instances, limit=3)
    langs = [i.language for i in picked]
    # First two cover both languages; the third repeats the first language (sorted order).
    assert langs == ["C", "Go", "C"]


def test_stratify_is_deterministic_and_sorted_within_language():
    """Same input -> same output; within a language, instances are taken in id order."""
    instances = [_inst(i, "Rust") for i in ("ruff-9", "ruff-1", "ruff-5")]
    a = stratify_by_language(instances, limit=2)
    b = stratify_by_language(instances, limit=2)
    assert [i.instance_id for i in a] == [i.instance_id for i in b]
    assert [i.instance_id for i in a] == ["ruff-1", "ruff-5"]  # id-sorted


def test_stratify_limit_larger_than_pool_returns_all():
    instances = [_inst("a", "Go"), _inst("b", "C")]
    assert len(stratify_by_language(instances, limit=99)) == 2
