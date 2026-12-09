"""Checks for harness/compare_runs.py on tiny fake run folders.  python -m unittest tests/test_compare_runs.py"""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def fake_run(folder: Path, task: str, passed: int, wall_ms: float, raw: int, shown=None):
    folder.mkdir(parents=True)
    s = {"task": task, "turns_passed": passed, "n_turns_run": 2, "session_success": passed == 2,
         "session_wall_ms": wall_ms, "max_context_tokens": 1000, "total_reprocessed_tokens": 900,
         "total_decode_tokens": 100}
    (folder / "sessions.jsonl").write_text(json.dumps(s) + "\n")
    call = {"result_chars": raw}
    if shown is not None:
        call["shown_chars"] = shown
    (folder / "requests.jsonl").write_text(json.dumps({"task": task, "calls": [call]}) + "\n")


class CompareRuns(unittest.TestCase):
    def test_speedup_accuracy_and_tool_chars(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            fake_run(d / "a", "t1", 1, 600000, 8000)            # before: 10 min, model saw 8000 chars
            fake_run(d / "b", "t1", 2, 300000, 8000, shown=500)  # after: 5 min, model saw 500
            out = subprocess.run([sys.executable, "-m", "harness.compare_runs", "--before", str(d / "a"),
                                  "--after", str(d / "b"), "--json", str(d / "o.json")],
                                 cwd=ROOT, capture_output=True, text=True, check=True).stdout
            self.assertIn("2.00x", out)
            j = json.loads((d / "o.json").read_text())
            self.assertEqual(j["tasks"]["t1"]["before"]["tool_shown"], 8000)
            self.assertEqual(j["tasks"]["t1"]["after"]["tool_shown"], 500)
            self.assertAlmostEqual(j["summary"]["before"]["harness_per_turn"][0], 0.5)
            self.assertAlmostEqual(j["summary"]["after"]["harness_per_turn"][0], 1.0)


if __name__ == "__main__":
    unittest.main()
