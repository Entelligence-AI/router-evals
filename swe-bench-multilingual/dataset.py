"""Load a SWE-bench Verified subset to evaluate against.

SWE-bench Verified is 500 human-validated real GitHub issues; each instance carries the
repo, the base commit to start from, the issue text (``problem_statement``), and the
hidden tests the grader runs. We evaluate a deterministic SUBSET (default 50) so a 3-way
run stays affordable — full 500 x 3 (Opus especially) is expensive.

The subset is the first N instances after sorting by ``instance_id``, so every config and
every re-run sees the SAME instances (no sampling drift between legs).
"""

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)

DATASET_NAME = "princeton-nlp/SWE-bench_Verified"


@dataclass(frozen=True)
class Instance:
    """One SWE-bench task.

    Attributes:
        instance_id: Unique id (e.g. "django__django-12345"); the join key everywhere.
        repo: "owner/name" GitHub slug.
        base_commit: Commit the agent starts from (repo state before the fix).
        problem_statement: The issue text handed to the agent as the task.
    """

    instance_id: str
    repo: str
    base_commit: str
    problem_statement: str


def load_subset(limit: int = 50) -> list[Instance]:
    """Return a deterministic, repo-stratified subset of SWE-bench Verified.

    Naive "first N by id" is pathological — instance_ids sort alphabetically, so the
    first 10 are ALL astropy. Instead we round-robin across repos (each sorted by id):
    repo0[0], repo1[0], ..., repo0[1], repo1[1], ... — giving the widest repo coverage for
    a given budget while staying fully deterministic (no RNG; same subset every run, so all
    three legs evaluate identical tasks).

    Args:
        limit: Number of instances to evaluate (subset size).

    Returns:
        Stratified list of Instance, length <= limit.

    Raises:
        RuntimeError: If the ``datasets`` dependency is missing (with the install hint).
    """
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "SWE-bench eval needs the 'datasets' package: `uv add datasets` (or pip install datasets)."
        ) from exc

    rows = load_dataset(DATASET_NAME, split="test")
    by_repo: dict[str, list[Instance]] = {}
    for r in rows:
        inst = Instance(
            r["instance_id"], r["repo"], r["base_commit"], r["problem_statement"]
        )
        by_repo.setdefault(inst.repo, []).append(inst)
    for lst in by_repo.values():
        lst.sort(key=lambda i: i.instance_id)

    # Round-robin across repos (repos ordered by name for determinism).
    repos = sorted(by_repo)
    subset: list[Instance] = []
    rank = 0
    while len(subset) < limit and any(rank < len(by_repo[r]) for r in repos):
        for r in repos:
            if rank < len(by_repo[r]):
                subset.append(by_repo[r][rank])
                if len(subset) >= limit:
                    break
        rank += 1
    n_repos = len({i.repo for i in subset})
    logger.info("[SWE-eval] loaded %d instances across %d repos", len(subset), n_repos)
    return subset
