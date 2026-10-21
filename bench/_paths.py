"""Shared locations for the benchmark scripts.

JEVBENCH: a clone of https://github.com/fstandhartinger/jevbench (default bench/jevbench).
RUNS:     one directory per run label with results.jsonl, summary.json, manifest.json (default bench/runs).
Both are gitignored.
"""

import os
import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parent
JEVBENCH = Path(os.environ.get("JEVBENCH", BENCH / "jevbench")).resolve()
RUNS = Path(os.environ.get("JEVBENCH_RUNS", BENCH / "runs")).resolve()
TASKS = JEVBENCH / "datasets" / "public"
TASK_FILES = [TASKS / f"{split}.jsonl" for split in ("easy", "original", "hard")]


def use_jevbench() -> None:
    """Make `import jevbench` work; on Windows also supply the no-op fcntl stub."""
    if not JEVBENCH.exists():
        sys.exit(f"jevbench not found at {JEVBENCH}; clone it there or set JEVBENCH")
    sys.path.insert(0, str(JEVBENCH))
    if os.name == "nt":
        sys.path.insert(0, str(BENCH / "winshim"))
