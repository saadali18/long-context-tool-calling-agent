"""tests/mock_server.py that also knows our long tasks (data/long_tasks.jsonl), for MOCK=1 runs.

  python3 quant/tests/mock_server_extra.py --bfcl-root <path> --port 8100
"""

import os
import runpy
import sys
import threading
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

# QUANT_MOCK_DIE_ONCE=<marker file>: the first server on port 8101 exits on its 3rd request,
# as the Kaggle servers did mid-session (tests the harness retry)
die_marker = os.environ.get("QUANT_MOCK_DIE_ONCE")
if die_marker and "8101" in sys.argv and not Path(die_marker).exists():
    import http.server
    requests_seen = [0]
    original_finish = http.server.ThreadingHTTPServer.finish_request

    def finish_request_then_maybe_die(self, request, client_address):
        requests_seen[0] = requests_seen[0] + 1
        if requests_seen[0] == 3:
            Path(die_marker).write_text("died")
            os._exit(1)
        return original_finish(self, request, client_address)

    http.server.ThreadingHTTPServer.finish_request = finish_request_then_maybe_die

runpy.run_path(str(REPO / "tests" / "mock_server.py"), run_name = "__main__")
