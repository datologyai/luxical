"""CLI to prepare/baseline/upload one or more paired document matching instances."""

from __future__ import annotations

import argparse
import logging
import os

from evaluations.paired_document_matching.configs import all_configs
from evaluations.paired_document_matching.prepare import main_for_config

logger = logging.getLogger(__name__)


def _finish_process(code: int) -> None:
    """Leave without PyArrow's exit-time thread-pool deadlock.

    Streaming Parquet parks Arrow workers. Their destructor then waits forever
    inside ``__cxa_finalize`` after preparation and upload have already finished.
    """
    logging.shutdown()
    os._exit(code)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task-id",
        action="append",
        dest="task_ids",
        help="Task id to run (repeatable). Default: all.",
    )
    parser.add_argument("--upload", action="store_true")
    parser.add_argument("--run-baseline", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    selected = all_configs()
    if args.task_ids:
        wanted = set(args.task_ids)
        selected = [c for c in selected if c.task_id in wanted]
        missing = wanted - {c.task_id for c in selected}
        if missing:
            raise SystemExit(f"Unknown task ids: {sorted(missing)}")

    flags: list[str] = []
    if args.upload:
        flags.append("--upload")
    if args.run_baseline:
        flags.append("--run-baseline")
    if args.force:
        flags.append("--force")

    for config in selected:
        logger.info("=== %s ===", config.task_id)
        main_for_config(config, flags)


if __name__ == "__main__":
    try:
        main()
    except SystemExit as exc:
        status = exc.code
        if status is None:
            status = 0
        elif not isinstance(status, int):
            logger.error("%s", status)
            status = 1
        _finish_process(status)
    except Exception:
        logger.exception("paired document matching run failed")
        _finish_process(1)
    else:
        _finish_process(0)
