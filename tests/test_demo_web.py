"""End-to-end check of the web dashboard (harness/demo_web.py) against the fake, streaming llama-server.

Starts the mock server and the dashboard on free ports, listens to /events, runs the 3 scripted turns of
the demo task a1_demo_1 with POST /next, and checks tool calls, timings and PASS for each turn; then a free
request with POST /send. Needs a BFCL copy (BFCL_ROOT); skipped otherwise.
"""
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BFCL_ROOT = Path(os.environ.get("BFCL_ROOT", ROOT / "third_party/gorilla/berkeley-function-call-leaderboard"))
pytestmark = pytest.mark.skipif(not (BFCL_ROOT / "bfcl_eval").is_dir(), reason="no BFCL copy")


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def get(url, timeout=10):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


def post(url, body=None):
    req = urllib.request.Request(url, data=json.dumps(body or {}).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


@pytest.fixture()
def dashboard():
    mp, wp = free_port(), free_port()
    env = {**os.environ, "A1_LOG_LEVEL": "WARNING"}
    mock = subprocess.Popen([sys.executable, "tests/mock_server.py", "--bfcl-root", str(BFCL_ROOT), "--port", str(mp),
                             "--mode", "gt", "--extra-tasks", "data/long_tasks.jsonl", "data/demo_tasks.jsonl"],
                            cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    web = subprocess.Popen([sys.executable, "-m", "harness.demo_web", "--bfcl-root", str(BFCL_ROOT),
                            "--server-url", f"http://127.0.0.1:{mp}", "--port", str(wp), "--host", "127.0.0.1"],
                           cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    base = f"http://127.0.0.1:{wp}"
    try:
        for _ in range(100):
            try:
                if get(base + "/status")["status"] == "ready":
                    break
            except Exception:
                pass
            time.sleep(0.2)
        else:
            raise AssertionError("dashboard never became ready")
        yield base
    finally:
        web.terminate()
        mock.terminate()


def listen(base, events, stop):
    with urllib.request.urlopen(base + "/events", timeout=60) as r:
        for raw in r:
            line = raw.decode().strip()
            if line.startswith("data:"):
                events.append(json.loads(line[5:]))
            if stop.is_set():
                return


def wait_ready(base):
    for _ in range(200):
        if get(base + "/status")["status"] == "ready":
            return
        time.sleep(0.1)
    raise AssertionError("turn did not finish")


def test_three_scripted_turns_pass_and_free_request(dashboard):
    base = dashboard
    events, stop = [], threading.Event()
    threading.Thread(target=listen, args=(base, events, stop), daemon=True).start()
    time.sleep(0.5)
    assert events and events[0]["type"] == "hello" and events[0]["task"] == "a1_demo_1"
    for _ in range(3):
        code, _ = post(base + "/next")
        assert code == 202
        time.sleep(0.2)
        wait_ready(base)
    time.sleep(0.5)
    calls = [e["name"] for e in events if e["type"] == "tool_call"]
    assert calls == ["get_stock_info", "add_to_watchlist", "place_order", "send_message"]
    assert any(e["type"] == "reasoning" for e in events)                 # thinking streamed
    done = [e for e in events if e["type"] == "request_done"]
    assert done and all(e["prompt"] > 0 and "decode_tps" in e for e in done)
    results = [e for e in events if e["type"] == "tool_result"]
    assert results[0]["raw_chars"] > results[0]["shown_chars"]           # the filter shortened get_stock_info
    scores = [e for e in events if e["type"] == "score"]
    assert [s["passed"] for s in scores] == [True, True, True]
    assert len([e for e in events if e["type"] == "turn_done"]) == 3
    assert any(e["type"] == "sys" for e in events)                        # stats sampler is running
    code, body = post(base + "/next")
    assert code == 409                                                     # no 4th scripted turn
    # free request on a fresh state
    assert post(base + "/reset")[0] == 200
    code, _ = post(base + "/send", {"text": "hello there"})
    assert code == 202
    time.sleep(0.2)
    wait_ready(base)
    time.sleep(0.3)
    assert any(e["type"] == "content" and "Hello" in e["text"] for e in events)
    assert "TradingBot" in get(base + "/state")
    stop.set()


def test_page_served(dashboard):
    with urllib.request.urlopen(dashboard + "/", timeout=10) as r:
        html = r.read().decode()
    assert "EventSource('/events')" in html and "LIVE GENERATION" in html


def _write_gguf(path, kvs):
    """Minimal GGUF v3 header with the given metadata (no tensors)."""
    import struct

    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b
    out = b"GGUF" + struct.pack("<IQQ", 3, 0, len(kvs))
    for key, kind, val in kvs:
        out += s(key)
        if kind == "u32":
            out += struct.pack("<I", 4) + struct.pack("<I", val)
        elif kind == "str":
            out += struct.pack("<I", 8) + s(val)
        elif kind == "strs":  # array of strings, like tokenizer.ggml.tokens
            out += struct.pack("<I", 9) + struct.pack("<IQ", 8, len(val)) + b"".join(s(v) for v in val)
    path.write_bytes(out)


def test_kv_cache_size_from_gguf(tmp_path):
    from harness.demo_web import kv_cache_size, server_flags
    f = tmp_path / "qwen3-4b-q4_k_m-traces.gguf"
    _write_gguf(f, [("general.architecture", "str", "qwen3"),
                    ("tokenizer.ggml.tokens", "strs", ["a", "bb", "ccc"] * 1000),
                    ("qwen3.block_count", "u32", 36), ("qwen3.embedding_length", "u32", 2560),
                    ("qwen3.attention.head_count", "u32", 32), ("qwen3.attention.head_count_kv", "u32", 8),
                    ("qwen3.attention.key_length", "u32", 128), ("qwen3.attention.value_length", "u32", 128)])
    kv = kv_cache_size(str(f))
    assert kv["kv_bytes_per_token"] == 144 * 1024          # Qwen3-4B: 144 KiB per token (docs/qwen3_4b_memory.md)
    assert kv["kv_type"] == "F16"
    assert round(kv["kv_bytes_per_token"] * 8192 / 2**20) == 1152   # 1,152 MiB at 8k
    assert kv_cache_size(str(f), "q8_0")["kv_bytes_per_token"] == 144 * 1024 * 34 / 64
    assert kv_cache_size(str(tmp_path / "missing.gguf")) == {}
    flags = server_flags("llama-server -m x.gguf -c 8192 -t 2 -tb 4 -fa off --jinja")
    assert "flash_attn" not in flags and flags["ctx"] == "8192"


def test_page_has_no_flash_attention_chip():
    from harness.demo_web import PAGE
    assert "flash attn" not in PAGE and "kvtxt" in PAGE


def test_kv_line_updates_live_while_streaming():
    from harness.demo_web import PAGE
    # every streamed token (thinking or answer) refreshes the KV estimate; request_done sets the exact value
    assert PAGE.count("kvShow(kvBase + nTok, false)") == 2
    assert "kvBase = e.prompt + (e.decode_n || 0); kvShow(kvBase, true, e.n_ctx)" in PAGE
