"""tests/mock_server.py that also knows our long tasks (data/long_tasks.jsonl), for MOCK=1 runs.

  python3 quant/tests/mock_server_extra.py --bfcl-root <path> --port 8100
"""

import runpy
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from harness import bfcl_env  # noqa: E402
from harness.run import load_extra_tasks  # noqa: E402

original_load_tasks = bfcl_env.BFCL.load_tasks


def load_tasks_with_extra(self):
    tasks = original_load_tasks(self)
    tasks.update(load_extra_tasks(str(REPO / "data" / "long_tasks.jsonl")))
    return tasks


bfcl_env.BFCL.load_tasks = load_tasks_with_extra
runpy.run_path(str(REPO / "tests" / "mock_server.py"), run_name = "__main__")
