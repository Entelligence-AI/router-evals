"""Grade candidate patches with the official SWE-bench harness.

The grader (the ``swebench`` package) is the source of truth for resolution: per instance
it applies the predicted patch in the repo's Docker image and runs the hidden FAIL_TO_PASS
+ PASS_TO_PASS tests. An instance is "resolved" only when all required tests pass.

We shell out to ``python -m swebench.harness.run_evaluation`` rather than re-implementing
grading, then read back the set of resolved instance_ids. Requires Docker + the ``swebench``
package installed in the environment running this.
"""

import json
import logging
import subprocess
import sys
from pathlib import Path

from dataset import DATASET_NAME

logger = logging.getLogger(__name__)


def grade(
    predictions_path: Path,
    run_id: str,
    max_workers: int = 4,
    namespace: str = "none",
    dataset_name: str = DATASET_NAME,
) -> set[str]:
    """Run the SWE-bench grader on a predictions file and return resolved instance_ids.

    Args:
        predictions_path: JSONL of {instance_id, model_name_or_path, model_patch}.
        run_id: Unique tag for this grading run (namespaces the harness output files).
        max_workers: Parallel Docker workers (bounded by host CPU/RAM).
        namespace: Docker image namespace. "none" makes the harness BUILD images locally
            for the host arch — required on Apple Silicon / arm64, where the prebuilt
            ``swebench`` namespace images are x86-only. Use "swebench" on x86 to pull
            prebuilt images (much faster).
        dataset_name: HF dataset the grader resolves instances against. Defaults to
            SWE-bench Verified (Python); the multilingual runner passes the multilingual
            dataset so the grader builds the per-language test images. The same
            ``run_evaluation`` entrypoint handles both — only the dataset id changes.

    Returns:
        Set of instance_ids the harness marked resolved. Empty set if the report can't
        be located (logged), so a grading hiccup degrades to "nothing resolved" rather
        than crashing the pipeline.
    """
    cmd = [
        sys.executable,
        "-m",
        "swebench.harness.run_evaluation",
        "--dataset_name",
        dataset_name,
        "--predictions_path",
        str(predictions_path),
        "--max_workers",
        str(max_workers),
        "--run_id",
        run_id,
        "--namespace",
        namespace,
    ]
    logger.info("[SWE-eval] grading: %s", " ".join(cmd))
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as exc:
        # Honor the graceful-degradation contract: a grader failure (Docker down, container
        # crash) degrades this config to "0 resolved" instead of aborting the whole pipeline.
        logger.error(
            "[SWE-eval] grader exited %s — treating as 0 resolved", exc.returncode
        )
        return set()

    # The harness writes <model>.<run_id>.json in the cwd; model = model_name_or_path.
    model = _model_name(predictions_path)
    report = Path(f"{model}.{run_id}.json")
    if not report.exists():
        logger.error("[SWE-eval] grader report not found: %s", report)
        return set()
    data = json.loads(report.read_text())
    resolved = set(data.get("resolved_ids", []))
    logger.info(
        "[SWE-eval] %s resolved %d/%d",
        model,
        len(resolved),
        data.get("total_instances", 0),
    )
    return resolved


def _model_name(predictions_path: Path) -> str:
    """Read the model_name_or_path from the first prediction (names the report file).

    Raises a descriptive ValueError (not a bare KeyError) when the field is missing, so a
    malformed predictions file fails legibly rather than after the expensive harness run.
    """
    with predictions_path.open() as fh:
        line = fh.readline()
    if not line.strip():
        raise ValueError(
            f"predictions file {predictions_path} is empty (no instances run)"
        )
    name = json.loads(line).get("model_name_or_path")
    if not name:
        raise ValueError(
            f"first prediction in {predictions_path} is missing 'model_name_or_path'"
        )
    return name
