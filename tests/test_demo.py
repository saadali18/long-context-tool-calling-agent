"""End-to-end check of the Task 8 demo (harness/demo.py) against the fake llama-server.

The fake server streams its replies (thinking, then tool calls split into pieces), so this
also checks the streaming parser. Needs a BFCL copy (BFCL_ROOT or third_party/...); skipped otherwise.

  BFCL_ROOT=<.../berkeley-function-call-leaderboard> python -m pytest tests/test_demo.py
"""

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BFCL_ROOT = Path(os.environ.get("BFCL_ROOT", ROOT / "third_party/gorilla/berkeley-function-call-leaderboard"))
pytestmark = pytest.mark.skipif(not (BFCL_ROOT / "bfcl_eval").is_dir(), reason="no BFCL copy")


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def run_demo(mode, tmp_path):
    port = free_port()
    mock = subprocess.Popen([sys.executable, "tests/mock_server.py", "--bfcl-root", str(BFCL_ROOT),
                             "--port", str(port), "--mode", mode], cwd=ROOT,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        time.sleep(2)
        save = tmp_path / "t.txt"
        out = subprocess.run([sys.executable, "-m", "harness.demo", "--bfcl-root", str(BFCL_ROOT),
                              "--task", "multi_turn_long_context_104", "--replay", "--auto",
                              "--server-url", f"http://127.0.0.1:{port}", "--save", str(save)],
                             cwd=ROOT, capture_output=True, text=True, timeout=300,
                             env={**os.environ, "A1_LOG_LEVEL": "WARNING"})
        assert out.returncode == 0, out.stderr[-2000:]
        return save.read_text()
    finally:
        mock.terminate()


def test_correct_calls_pass_and_filter_applies(tmp_path):
    text = run_demo("gt", tmp_path)
    assert "→ get_stock_info(symbol='QUAS')" in text        # streamed tool call put back together
    assert "chars → " in text and "shown]" in text           # Task 7 filter shortened the output
    assert "PASS turn 1" in text and "PASS turn 2" in text
    assert "turns passed 2/2" in text


def test_wrong_calls_fail(tmp_path):
    text = run_demo("wrong", tmp_path)
    assert "FAIL turn 2" in text
    assert "turns passed 1/2" in text
