"""Task 8 live demo, web version: a dashboard served by the Pi, opened from a laptop browser.

Same agent, backends, filter and scoring as harness/demo.py, but every step streams to a web page:
the model's thinking token by token, each tool call and what the filter kept, per-request timings
(prompt, cache hits, prefill and generation speed, context used), a per-turn time breakdown with
PASS/FAIL against BFCL's answer, and the Pi's state every second (temperature, clock, throttling,
power, energy, RAM, llama-server memory).

  # on the Pi (scripts/demo_web_pi.sh does all of this):
  python3 -m harness.demo_web --bfcl-root third_party/gorilla/berkeley-function-call-leaderboard \\
      --launch-server "<llama-server command>" --ctx 8192
  # then open http://edge-9.local:8000 on the laptop (same network), or
  #   ssh -L 8000:localhost:8000 edge_maria@edge-9.local   and open http://localhost:8000

Standard library only (no pip installs on the Pi); the page has no outside dependencies, so it works
without internet. Endpoints: GET / (page), GET /events (server-sent events), GET /status, GET /state,
POST /next (next scripted turn, then PASS/FAIL), POST /send {"text": ...} (free request), POST /reset.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import re
import shlex
import subprocess
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import bfcl_env as env
from .context_filter import filter_output
from .demo import Demo, stream_chat
from .pi_monitor import read_power_w


# ---------------------------------------------------------------- events
class Hub:
    """Fan-out of events to every open page. Chat events are kept so a reloaded page rebuilds the chat."""

    def __init__(self):
        self.lock = threading.Lock()
        self.clients: list[queue.Queue] = []
        self.history: list[dict] = []
        self.last_sys: dict | None = None

    def publish(self, ev: dict):
        with self.lock:
            if ev["type"] == "sys":
                self.last_sys = ev
            elif ev["type"] not in ("status",):
                self.history.append(ev)
                if len(self.history) > 20000:
                    self.history = self.history[-20000:]
            for q in list(self.clients):
                q.put(ev)

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue()
        with self.lock:
            self.clients.append(q)
        return q

    def unsubscribe(self, q):
        with self.lock:
            if q in self.clients:
                self.clients.remove(q)

    def clear_history(self):
        with self.lock:
            self.history = []


# ---------------------------------------------------------------- Pi state, every second
THROTTLE_NOW = {0x1: "under-voltage", 0x2: "clock capped", 0x4: "throttled", 0x8: "soft temp limit"}
THROTTLE_PAST = {0x10000: "under-voltage", 0x20000: "clock capped", 0x40000: "throttled", 0x80000: "soft temp limit"}


def _read(path: str) -> str | None:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def _cmd(args: list[str]) -> str:
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=3).stdout.strip()
    except Exception:
        return ""


def server_pid() -> int | None:
    out = _cmd(["pgrep", "-x", "llama-server"])  # the process itself; -f would also match the harness command line
    pids = [int(x) for x in out.split() if x.isdigit()]
    return pids[-1] if pids else None


def sample_system(state: dict) -> dict:
    s: dict = {"type": "sys", "t": time.time()}
    t = _read("/sys/class/thermal/thermal_zone0/temp")
    s["temp_c"] = round(int(t) / 1000, 1) if t and t.isdigit() else None
    f = _read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")
    s["clock_mhz"] = round(int(f) / 1000) if f and f.isdigit() else None
    th = _cmd(["vcgencmd", "get_throttled"])
    if "=" in th:
        v = int(th.split("=")[1], 16)
        s["throttled_hex"] = hex(v)
        now = [w for b, w in THROTTLE_NOW.items() if v & b]
        past = [w for b, w in THROTTLE_PAST.items() if v & b]
        s["throttle_now"] = ", ".join(now) or "none"
        s["throttle_past"] = ", ".join(past) or "none"
    p = read_power_w() if state.get("has_vcgencmd") else None
    s["power_w"] = round(p, 2) if p else None
    now_t = time.monotonic()
    if p:
        if state.get("last_p") is not None:
            state["energy_j"] = state.get("energy_j", 0.0) + (p + state["last_p"]) / 2 * (now_t - state["last_t"])
        state["last_p"], state["last_t"] = p, now_t
    s["energy_j"] = round(state["energy_j"], 1) if state.get("energy_j") is not None else None
    try:
        mem = {l.split(":")[0]: int(l.split()[1]) for l in Path("/proc/meminfo").read_text().splitlines()}
        s["ram_used_gib"] = round((mem["MemTotal"] - mem["MemAvailable"]) / 2**20, 2)
        s["ram_total_gib"] = round(mem["MemTotal"] / 2**20, 2)
    except (OSError, KeyError, ValueError):
        s["ram_used_gib"] = s["ram_total_gib"] = None
    pid = server_pid()
    s["server_rss_mib"] = None
    if pid:
        try:
            for line in open(f"/proc/{pid}/status"):
                if line.startswith("VmRSS:"):
                    s["server_rss_mib"] = round(int(line.split()[1]) / 1024)
        except OSError:
            pass
    return s


def sampler_loop(hub: Hub, state: dict, stop: threading.Event):
    state["has_vcgencmd"] = bool(_cmd(["which", "vcgencmd"]))
    while not stop.is_set():
        try:
            hub.publish(sample_system(state))
        except Exception as e:  # never let the stats thread kill the demo
            hub.publish({"type": "sys", "error": str(e)})
        stop.wait(1.0)


# ---------------------------------------------------------------- model card
def server_flags(cmd: str | None) -> dict:
    if not cmd:
        return {}
    a = shlex.split(cmd)
    out = {}
    for k, name in (("-t", "threads_gen"), ("-tb", "threads_prefill"), ("-ctk", "cache_type_k"), ("--cache-type-k", "cache_type_k"),
                    ("-c", "ctx"), ("-m", "model")):
        if k in a and a.index(k) + 1 < len(a):
            out[name] = a[a.index(k) + 1]
    return out


GGUF_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
KV_ELEM_BYTES = {"f32": 4.0, "f16": 2.0, "bf16": 2.0, "q8_0": 34 / 32, "q5_1": 24 / 32, "q5_0": 22 / 32,
                 "q4_1": 20 / 32, "q4_0": 18 / 32}


def gguf_attention_shape(path: str) -> dict:
    """Read layers, KV heads and head sizes from a GGUF header (stops once it has them)."""
    import struct
    want = ("block_count", "attention.head_count_kv", "attention.head_count", "attention.key_length",
            "attention.value_length", "embedding_length")
    found: dict = {}
    with open(path, "rb") as f:
        def rd(fmt):
            n = struct.calcsize(fmt)
            return struct.unpack(fmt, f.read(n))[0]

        def rstr():
            return f.read(rd("<Q")).decode("utf-8", "replace")

        def skip(t):
            if t == 8:
                f.seek(rd("<Q"), 1)
            elif t == 9:
                et, n = rd("<I"), rd("<Q")
                if et in GGUF_SCALARS:
                    f.seek(struct.calcsize(GGUF_SCALARS[et]) * n, 1)
                else:
                    for _ in range(n):
                        skip(et)
            else:
                f.seek(struct.calcsize(GGUF_SCALARS[t]), 1)

        if f.read(4) != b"GGUF":
            return {}
        rd("<I"); rd("<Q"); n_kv = rd("<Q")
        for _ in range(n_kv):
            key, t = rstr(), rd("<I")
            short = key.split(".", 1)[1] if "." in key else key
            if short in want and t in GGUF_SCALARS:
                v = rd(GGUF_SCALARS[t])
                found[short] = v[0] if isinstance(v, (list, tuple)) else v
            else:
                skip(t)
            if all(k in found for k in want):
                break
    return found


def kv_cache_size(model_path: str | None, cache_type: str = "f16") -> dict:
    """KV cache bytes per token = layers x KV heads x (key size + value size) x bytes per element."""
    try:
        g = gguf_attention_shape(model_path) if model_path and os.path.isfile(model_path) else {}
    except Exception:
        g = {}
    if not g.get("block_count") or not g.get("attention.head_count_kv"):
        return {}
    head = (g.get("embedding_length") or 0) // max(1, g.get("attention.head_count") or 1)
    hk, hv = g.get("attention.key_length") or head, g.get("attention.value_length") or head
    elem = KV_ELEM_BYTES.get(cache_type.lower(), 2.0)
    bpt = g["block_count"] * g["attention.head_count_kv"] * (hk + hv) * elem
    return {"kv_type": cache_type.upper(), "kv_bytes_per_token": bpt, "kv_layers": g["block_count"],
            "kv_heads": g["attention.head_count_kv"], "kv_head_size": hk}


def model_card(a) -> dict:
    card = {"filter": "on" if a.filter_outputs else "off", "cache": "on", "thinking": a.thinking, "ctx": a.ctx}
    card.update(server_flags(a.launch_server))
    base = a.server_url.rstrip("/")
    try:
        with urllib.request.urlopen(base + "/props", timeout=5) as r:
            p = json.loads(r.read())
        card["model_path"] = p.get("model_path") or card.get("model")
        card["ctx"] = (p.get("default_generation_settings") or {}).get("n_ctx") or card["ctx"]
        card["build"] = p.get("build_info")
    except Exception:
        pass
    try:
        with urllib.request.urlopen(base + "/v1/models", timeout=5) as r:
            meta = (json.loads(r.read()).get("data") or [{}])[0].get("meta") or {}
        if meta.get("n_params"):
            card["params_b"] = round(meta["n_params"] / 1e9, 2)
        if meta.get("size"):
            card["size_gib"] = round(meta["size"] / 2**30, 2)
    except Exception:
        pass
    path = card.get("model_path") or card.get("model")
    if path:
        name = Path(path).name
        card["model_file"] = name
        if "size_gib" not in card and os.path.isfile(path):
            card["size_gib"] = round(os.path.getsize(path) / 2**30, 2)
        low = name.lower()
        m = re.search(r"(\d+(?:\.\d+)?)b", low)
        card["model_name"] = f"Qwen3-{m.group(1).upper()}B" if m and "qwen3" in low else name
        quant = re.search(r"(q\d_k_[sml]|q\d_\d|q\d_k|f16|bf16)", low)
        card["quant"] = (quant.group(1).upper() if quant else "-") + (" + traces imatrix" if "traces" in low else "")
        card.update(kv_cache_size(path, card.get("cache_type_k") or "f16"))
    return card


# ---------------------------------------------------------------- the agent, with events
class WebDemo(Demo):
    def __init__(self, a, hub: Hub, sysstate: dict):
        self.hub = hub
        self.sysstate = sysstate
        self.status = "starting"
        self.busy = threading.Lock()
        super().__init__(a)

    def emit(self, type_: str, **kw):
        self.hub.publish({"type": type_, "t": time.time(), **kw})

    def set_status(self, status: str, note: str = ""):
        self.status = status
        self.emit("status", status=status, note=note, **self.next_info())

    def next_info(self) -> dict:
        t = self.task
        nxt = t.turns[self.turn][-1]["content"] if self.turn < len(t.turns) else None
        return {"task": t.id, "turn_index": self.turn, "n_turns": len(t.turns), "next_text": nxt}

    def reset(self):
        super().reset()
        if hasattr(self, "hub"):
            self.hub.clear_history()
            self.emit("reset", **self.next_info())

    def warm_up(self):
        self.set_status("warming", "loading the 30 tool descriptions into the prompt cache")
        body = {"messages": self.messages + [{"role": "user", "content": "hi"}], "tools": self.tools,
                "tool_choice": "auto", "cache_prompt": True, "max_tokens": 1,
                "chat_template_kwargs": {"enable_thinking": self.a.thinking == "on"}}
        t0 = time.monotonic()
        try:
            r = stream_chat(self.a.server_url, body, lambda _: None, lambda _: None)
            n = (r["timings"].get("prompt_n") or 0) + (r["timings"].get("cache_n") or 0)
            self.emit("warmup_done", tokens=n, seconds=round(time.monotonic() - t0, 1))
        except (urllib.error.URLError, OSError) as e:
            self.emit("warmup_done", error=str(e), seconds=round(time.monotonic() - t0, 1))
        self.set_status("ready")

    def energy(self) -> float | None:
        return self.sysstate.get("energy_j")

    def run_turn(self, text: str, scripted: bool):
        """One user turn: stream everything, then the per-turn breakdown (and PASS/FAIL if scripted)."""
        ti = self.turn
        if scripted:
            for m in self.task.turns[ti][:-1]:
                self.messages.append(m)
        self.emit("turn_start", text=text, scripted=scripted, turn=ti + 1 if scripted else None)
        self.messages.append({"role": "user", "content": text})
        t_turn, e0 = time.monotonic(), self.energy()
        pre_ms = gen_ms = tool_ms = 0.0
        for step in range(env.MAX_STEPS_PER_TURN):
            self.emit("request_start", step=step + 1)
            first = {"seen": False}

            def piece(kind):
                def f(text_):
                    if not first["seen"]:
                        first["seen"] = True
                        self.emit("first_token")
                    self.emit(kind, text=text_)
                return f

            body = {"messages": self.messages, "tools": self.tools, "tool_choice": "auto", "seed": self.a.seed,
                    "cache_prompt": True, "chat_template_kwargs": {"enable_thinking": self.a.thinking == "on"},
                    **self.sampling}
            try:
                r = stream_chat(self.a.server_url, body, piece("reasoning"), piece("content"))
            except (urllib.error.URLError, OSError) as e:
                self.emit("error", message=f"llama-server error: {e}")
                break
            msg = r["message"]
            calls = msg.get("tool_calls") or []
            assistant = {"role": "assistant", "content": msg.get("content") or ""}
            if calls:
                assistant["tool_calls"] = calls
            self.messages.append(assistant)
            t, u = r["timings"], r["usage"]
            cached, prefilled = t.get("cache_n", 0) or 0, t.get("prompt_n", 0) or 0
            prompt = u.get("prompt_tokens") or (prefilled + cached)
            p_ms, d_n, d_ms = t.get("prompt_ms") or 0.0, t.get("predicted_n") or 0, t.get("predicted_ms") or 0.0
            pre_ms += p_ms
            gen_ms += d_ms
            T = self.totals
            T["requests"] += 1; T["prompt"] += prompt; T["cached"] += cached
            T["prefill_ms"] += p_ms; T["decode"] += d_n; T["decode_ms"] += d_ms; T["wall_ms"] += r["wall_ms"]
            self.emit("request_done", step=step + 1, prompt=prompt, cached=cached, prefilled=prefilled,
                      prefill_ms=round(p_ms), decode_n=d_n, decode_ms=round(d_ms),
                      prefill_tps=round(prefilled / (p_ms / 1000), 1) if p_ms else None,
                      decode_tps=round(d_n / (d_ms / 1000), 2) if d_ms else None,
                      context=prompt + d_n, n_ctx=self.n_ctx, wall_ms=round(r["wall_ms"]))
            if not calls:
                break
            for k, tc in enumerate(calls):
                fn = tc.get("function", {})
                v = env.check_call(self.tools_by_name, fn.get("name"), fn.get("arguments", "{}"))
                self.emit("tool_call", name=fn.get("name"), args=v.get("args") or fn.get("arguments"),
                          valid=bool(v["exists"] and v["schema_valid"]), problems=v.get("problems", []))
                t0 = time.monotonic()
                result = (env.execute(self.owner, fn.get("name"), v["args"]) if v["well_formed"]
                          else "Error during execution: could not parse the call's arguments as JSON")
                tool_ms += (time.monotonic() - t0) * 1000
                if v["well_formed"] and v["exists"]:
                    self.results_all.append(result)
                seen = filter_output(result, self.filter)
                self.totals["raw_chars"] += len(result)
                self.totals["shown_chars"] += len(seen)
                self.emit("tool_result", name=fn.get("name"), preview=seen[:700], raw_chars=len(result),
                          shown_chars=len(seen))
                self.messages.append({"role": "tool", "tool_call_id": tc.get("id") or f"call_{ti}_{step}_{k}",
                                      "content": seen})
        total = (time.monotonic() - t_turn) * 1000
        e1 = self.energy()
        self.emit("turn_done", total_s=round(total / 1000, 1), prefill_s=round(pre_ms / 1000, 1),
                  gen_s=round(gen_ms / 1000, 1), tool_s=round(tool_ms / 1000, 2),
                  other_s=round(max(0.0, total - pre_ms - gen_ms - tool_ms) / 1000, 1),
                  energy_j=round(e1 - e0, 1) if (e0 is not None and e1 is not None) else None)
        if scripted:
            self.emit("score", **self.score_result(ti))
            self.turn += 1
        T = self.totals
        self.emit("totals", requests=T["requests"], prompt=T["prompt"], cached=T["cached"],
                  cache_rate=round(T["cached"] / T["prompt"], 3) if T["prompt"] else None,
                  raw_chars=T["raw_chars"], shown_chars=T["shown_chars"], passed=T["passed"], scored=T["scored"])

    def start_turn(self, text: str | None) -> tuple[int, str]:
        """Start a turn in the background. text=None -> the next scripted turn."""
        if self.status != "ready":
            return 409, f"not ready ({self.status})"
        if not self.busy.acquire(blocking=False):
            return 409, "a turn is already running"
        scripted = text is None
        if scripted:
            if self.turn >= len(self.task.turns):
                self.busy.release()
                return 409, "all scripted turns done (Reset to start again)"
            text = self.task.turns[self.turn][-1]["content"]

        def go():
            try:
                self.set_status("running")
                self.run_turn(text, scripted)
            except Exception as e:
                self.emit("error", message=f"{type(e).__name__}: {e}")
            finally:
                self.set_status("ready")
                self.busy.release()

        threading.Thread(target=go, daemon=True).start()
        return 202, "started"

    def app_state(self) -> dict:
        out = {}
        for c, obj in self.inst.items():
            st = {}
            for k, v in env.public_state(obj).items():
                if k == "long_context" or callable(v):
                    continue
                s = json.dumps(v, default=str)
                st[k] = v if len(s) < 400 else s[:400] + "..."
            out[c] = st
        return out


# ---------------------------------------------------------------- HTTP
def make_handler(demo: WebDemo, hub: Hub, card: dict):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):  # quiet
            pass

        def _json(self, code: int, obj):
            b = json.dumps(obj, default=str).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                b = PAGE.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)
            elif self.path == "/status":
                self._json(200, {"status": demo.status, "card": card, **demo.next_info()})
            elif self.path == "/state":
                self._json(200, demo.app_state())
            elif self.path == "/events":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                q = hub.subscribe()
                try:
                    hello = {"type": "hello", "status": demo.status, "card": card, **demo.next_info()}
                    with hub.lock:
                        backlog = ([hello] + list(hub.history) + ([hub.last_sys] if hub.last_sys else [])
                                   + [{"type": "status", "status": demo.status, "note": "", **demo.next_info()}])
                    for ev in backlog:
                        self.wfile.write(f"data: {json.dumps(ev, default=str)}\n\n".encode())
                    self.wfile.flush()
                    while True:
                        try:
                            ev = q.get(timeout=15)
                            self.wfile.write(f"data: {json.dumps(ev, default=str)}\n\n".encode())
                        except queue.Empty:
                            self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    hub.unsubscribe(q)
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}") if n else {}
            if self.path == "/next":
                code, msg = demo.start_turn(None)
                self._json(code, {"result": msg})
            elif self.path == "/send":
                text = (body.get("text") or "").strip()
                if not text:
                    self._json(400, {"result": "empty message"})
                    return
                code, msg = demo.start_turn(text)
                self._json(code, {"result": msg})
            elif self.path == "/reset":
                if not demo.busy.acquire(blocking=False):
                    self._json(409, {"result": "a turn is running"})
                    return
                try:
                    demo.reset()
                finally:
                    demo.busy.release()
                demo.set_status(demo.status if demo.status != "running" else "ready")
                self._json(200, {"result": "reset"})
            else:
                self._json(404, {"error": "not found"})

    return H


def wait_health(url: str, proc, limit_s: float = 600) -> bool:
    t0 = time.monotonic()
    while time.monotonic() - t0 < limit_s:
        if proc is not None and proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url.rstrip("/") + "/health", timeout=5) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(1)
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bfcl-root", required=True)
    ap.add_argument("--task", default="a1_demo_1", help="app state and scripted turns (a1_demo_1 is in no split)")
    ap.add_argument("--extra-tasks", nargs="*", default=["data/long_tasks.jsonl", "data/demo_tasks.jsonl"])
    ap.add_argument("--classes", default="TradingBot,MessageAPI")
    ap.add_argument("--server-url", default="http://127.0.0.1:8080")
    ap.add_argument("--launch-server", help="full llama-server command to start (and stop at the end)")
    ap.add_argument("--ctx", type=int, default=8192, help="server context size (for the context bar)")
    ap.add_argument("--thinking", choices=["on", "off"], default="on")
    ap.add_argument("--max-tokens", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--system-prompt", choices=["none", "bfcl"], default="none")
    ap.add_argument("--no-filter", dest="filter_outputs", action="store_false")
    ap.add_argument("--filter-max-items", type=int, default=20)
    ap.add_argument("--filter-max-chars", type=int, default=300)
    ap.add_argument("--no-warmup", dest="warmup", action="store_false")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    a.extra_tasks = [f for f in (a.extra_tasks or []) if Path(f).is_file()]
    a.save = None  # Demo's terminal transcript is not used here
    a.show_thinking = False

    hub = Hub()
    sysstate: dict = {}
    stop = threading.Event()
    threading.Thread(target=sampler_loop, args=(hub, sysstate, stop), daemon=True).start()

    proc = None
    if a.launch_server:
        print("starting llama-server ...", flush=True)
        proc = subprocess.Popen(shlex.split(a.launch_server), stdout=open("demo_server.log", "w"),
                                stderr=subprocess.STDOUT)
    demo = WebDemo(a, hub, sysstate)
    card: dict = {"ctx": a.ctx}
    httpd = ThreadingHTTPServer((a.host, a.port), make_handler(demo, hub, card))
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    print(f"dashboard: http://{os.uname().nodename}.local:{a.port}  (or http://localhost:{a.port} through ssh -L)",
          flush=True)
    demo.set_status("starting", "starting llama-server")
    t0 = time.monotonic()
    try:
        if not wait_health(a.server_url, proc):
            demo.set_status("error", f"llama-server not reachable at {a.server_url} (see demo_server.log)")
            print("llama-server did not start (see demo_server.log)", flush=True)
        else:
            print(f"server ready in {time.monotonic() - t0:.0f} s", flush=True)
            card.update(model_card(a))
            demo.emit("card", card=card)
            if a.warmup:
                demo.warm_up()
                print("warm-up done", flush=True)
            else:
                demo.set_status("ready")
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        httpd.shutdown()
        if proc:
            proc.terminate()


# ---------------------------------------------------------------- the page
PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Pi agent: live demo</title>
<style>
:root{--bg:#f6f7f9;--card:#fff;--ink:#14171c;--mute:#5e6670;--line:#e3e6ea;--acc:#0b6e74;--acc2:#e9f4f4;
--pre:#3b82f6;--gen:#0b6e74;--tool:#c2410c;--pass:#15803d;--fail:#b91c1c;--warn:#b45309}
*{box-sizing:border-box;min-width:0}
html,body{height:100%}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
header{display:flex;align-items:center;gap:14px;padding:10px 18px;background:#fff;border-bottom:1px solid var(--line);height:56px}
header h1{font-size:19px;margin:0;font-weight:700}
header .sub{color:var(--mute);font-size:14px}
.pill{margin-left:auto;padding:5px 12px;border-radius:999px;font-weight:700;font-size:14px;background:#eef0f2;color:var(--mute);white-space:nowrap}
.pill.ready{background:#e7f6ec;color:var(--pass)}.pill.running{background:var(--acc2);color:var(--acc)}
.pill.warming,.pill.starting{background:#fff4e5;color:var(--warn)}.pill.error{background:#fdecec;color:var(--fail)}
main{display:grid;grid-template-columns:minmax(340px,31%) 1fr;gap:14px;padding:14px;height:calc(100% - 56px)}
.left{overflow:auto;display:flex;flex-direction:column;gap:12px;padding-right:2px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px}
.card h2{font-size:12.5px;letter-spacing:.02em;color:var(--mute);margin:0 0 8px;font-weight:700}
.model .name{font-size:20px;font-weight:800}
.chips{display:flex;flex-wrap:wrap;gap:4px 6px;margin-top:6px}
.chips span{font-size:13px;background:#f1f3f5;border-radius:6px;padding:2px 7px;white-space:nowrap}
.chips b{font-weight:600;color:var(--mute);margin-right:3px}
.big{display:flex;gap:18px;align-items:flex-end;flex-wrap:nowrap}.big>div{white-space:nowrap}
.big .n{font-size:40px;font-weight:800;line-height:1;font-variant-numeric:tabular-nums}
.big .u{font-size:14px;color:var(--mute);margin-left:3px}
.phase{margin-top:6px;font-weight:700;color:var(--acc);min-height:20px}
.bar{position:relative;height:16px;border-radius:8px;background:#eef0f2;overflow:hidden;margin:8px 0 4px}
.bar .c{position:absolute;left:0;top:0;bottom:0;background:#9fd3d6}
.bar .f{position:absolute;top:0;bottom:0;background:var(--acc)}
.small{font-size:13px;color:var(--mute)}
.tiles{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:7px}
.tile{background:#fafbfc;border:1px solid var(--line);border-radius:8px;padding:7px 10px}
.tile .l{font-size:12px;color:var(--mute);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.tile .v{font-size:19px;font-weight:800;font-variant-numeric:tabular-nums;white-space:nowrap}
.tile .v.warnv{color:var(--warn)}
.split{display:flex;height:14px;border-radius:7px;overflow:hidden;margin:8px 0 4px;background:#eef0f2}
.split div{height:100%}
.legend{display:flex;gap:12px;flex-wrap:wrap;font-size:13px;color:var(--mute)}
.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:4px;vertical-align:-1px}
.right{display:flex;flex-direction:column;background:var(--card);border:1px solid var(--line);border-radius:10px;overflow:hidden}
#chat{flex:1;overflow:auto;padding:14px 16px;display:flex;flex-direction:column;gap:10px}
.msg{max-width:92%;padding:9px 13px;border-radius:12px;white-space:pre-wrap;word-break:break-word}
.user{align-self:flex-end;background:var(--acc);color:#fff;font-weight:600;font-size:16px}
.user .tag{display:block;font-size:12px;opacity:.85;font-weight:600}
.ans{align-self:flex-start;background:#f1f3f5;font-size:16px}
details.think{align-self:flex-start;max-width:92%;border-left:3px solid #cbd2d9;padding:2px 10px;color:#6b7480;font-size:13.5px}
details.think summary{cursor:pointer;font-weight:600;color:var(--mute)}
details.think pre{white-space:pre-wrap;margin:6px 0 2px;font:13px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace;max-height:220px;overflow:auto}
.tool{align-self:flex-start;max-width:92%;border:1px solid #f3d3c3;background:#fff8f3;border-radius:10px;padding:8px 12px}
.tool .call{font:600 14.5px ui-monospace,SFMono-Regular,Menlo,monospace;color:var(--tool)}
.tool .res{font:12.5px/1.4 ui-monospace,SFMono-Regular,Menlo,monospace;color:#444;margin-top:5px;white-space:pre-wrap;max-height:96px;overflow:auto}
.tool .save{font-size:13px;font-weight:700;color:var(--acc);margin-top:4px}
.req{align-self:flex-start;font-size:12.5px;color:var(--mute)}
.turnsum{align-self:stretch;display:flex;align-items:center;gap:12px;flex-wrap:wrap;border-top:1px dashed var(--line);padding-top:8px;font-size:14px}
.badge{padding:3px 10px;border-radius:6px;font-weight:800;color:#fff}
.badge.pass{background:var(--pass)}.badge.fail{background:var(--fail)}
.err{align-self:stretch;background:#fdecec;color:var(--fail);border-radius:8px;padding:8px 12px}
.sys{align-self:center;font-size:13px;color:var(--mute)}
footer{border-top:1px solid var(--line);padding:10px 12px;display:flex;gap:8px;flex-wrap:wrap;align-items:center;background:#fbfbfc}
button{font:700 15px system-ui,sans-serif;min-height:42px;padding:0 14px;border-radius:8px;border:1px solid var(--line);background:#fff;color:var(--ink);cursor:pointer}
button.primary{background:var(--acc);border-color:var(--acc);color:#fff;max-width:100%}
button:disabled{opacity:.45;cursor:not-allowed}
button:focus-visible,input:focus-visible{outline:3px solid #7cc4c8;outline-offset:1px}
#next{flex:1 1 280px;text-align:left;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
#txt{flex:1 1 180px;font-size:16px;min-height:42px;padding:0 12px;border:1px solid var(--line);border-radius:8px}
#modal{position:fixed;inset:0;background:rgba(0,0,0,.35);display:none;align-items:center;justify-content:center;padding:30px}
#modal .box{background:#fff;border-radius:10px;max-width:900px;width:100%;max-height:85vh;overflow:auto;padding:16px}
#modal pre{white-space:pre-wrap;font:13px ui-monospace,monospace}
@media (max-height:820px){header{height:48px;padding:6px 14px}main{height:calc(100% - 48px);padding:10px;gap:10px}
.left{gap:8px}.card{padding:8px 12px}.card h2{margin-bottom:4px}.big .n{font-size:34px}.model .name{font-size:17px}
.tile{padding:5px 8px}.tile .v{font-size:17px}.phase{margin-top:2px}.bar{margin:5px 0 3px}
.big .n{font-size:30px}.big .u{font-size:13px}.small{font-size:12.5px}.split{margin:5px 0 3px}
footer{padding:8px 10px;gap:6px}button{min-height:38px;padding:0 11px;font-size:14px}#txt{min-height:38px;font-size:15px}}
@media (max-width:900px){main{grid-template-columns:1fr;height:auto}.right{min-height:70vh}}
@media (min-width:1700px){body{font-size:16px}.big .n{font-size:48px}.msg,.ans{font-size:17px}}
</style></head><body>
<header><h1>Long-context tool-calling agent</h1><span class="sub">running live on a Raspberry Pi 5 (8 GB, CPU only)</span>
<span id="pill" class="pill">connecting</span></header>
<main>
<section class="left">
  <div class="card model"><h2>MODEL AND RUNTIME</h2>
    <div class="name" id="mname">-</div>
    <div class="chips" id="mkv"></div></div>
  <div class="card"><h2>LIVE GENERATION</h2>
    <div class="big"><div><span class="n" id="tps">-</span><span class="u" id="tpsl">tok/s now</span></div>
      <div><span class="n" id="ntok">0</span><span class="u">tokens this request</span></div></div>
    <div class="phase" id="phase">idle</div></div>
  <div class="card"><h2>CONTEXT WINDOW</h2>
    <div class="bar"><div class="f" id="cf" style="width:0"></div><div class="c" id="cc" style="width:0"></div></div>
    <div class="small" id="ctxtxt">-</div>
    <div class="small" id="kvtxt" style="margin-top:4px">-</div>
    <div class="small" id="reqtxt" style="margin-top:4px">-</div></div>
  <div class="card"><h2>RASPBERRY PI, EVERY SECOND</h2>
    <div class="tiles">
      <div class="tile"><div class="l">CPU temperature</div><div class="v" id="temp">-</div></div>
      <div class="tile"><div class="l">CPU clock</div><div class="v" id="clock">-</div></div>
      <div class="tile"><div class="l">Power (PMIC)</div><div class="v" id="power">-</div></div>
      <div class="tile"><div class="l">Energy this session</div><div class="v" id="energy">-</div></div>
      <div class="tile"><div class="l">RAM used</div><div class="v" id="ram">-</div></div>
      <div class="tile"><div class="l">llama-server RSS</div><div class="v" id="rss">-</div></div>
    </div>
    <div class="small" id="thr" style="margin-top:6px">Throttling: -</div></div>
  <div class="card"><h2>LAST TURN: WHERE THE TIME WENT</h2>
    <div class="split" id="split"></div>
    <div class="legend"><span><i style="background:var(--pre)"></i>reading prompt</span><span><i style="background:var(--gen)"></i>writing (thinking + answer)</span><span><i style="background:var(--tool)"></i>tools</span></div>
    <div class="small" id="splittxt" style="margin-top:4px">-</div>
    <div class="small" id="totals" style="margin-top:4px"></div></div>
</section>
<section class="right">
  <div id="chat"></div>
  <footer>
    <button class="primary" id="next" disabled>Next scripted turn</button>
    <input id="txt" placeholder="Or type your own request, e.g. What is NVDA trading at?" disabled>
    <button id="send" disabled>Send</button>
    <button id="state">App state</button>
    <button id="reset">Reset</button>
  </footer>
</section>
</main>
<div id="modal"><div class="box"><div style="display:flex;justify-content:space-between;align-items:center"><b>App state (backends)</b><button id="close">Close</button></div><pre id="statepre"></pre></div></div>
<script>
{
const $ = id => document.getElementById(id);
const chat = $('chat');
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt = (n, d=0) => (n === null || n === undefined || Number.isNaN(n)) ? '-' : Number(n).toLocaleString(undefined, {minimumFractionDigits:d, maximumFractionDigits:d});
let kvBpt = 0, kvType = 'F16', kvBase = 0, status = 'connecting', nCtx = 8192, think = null, ans = null, reqStartT = 0, firstT = 0, nTok = 0, times = [];
let phaseTimer = null;
const scroll = () => { chat.scrollTop = chat.scrollHeight; };
function add(html, cls) { const d = document.createElement('div'); if (cls) d.className = cls; d.innerHTML = html; chat.appendChild(d); scroll(); return d; }
function setPhase(t) { $('phase').textContent = t; }
function setStatus(s, note, info) {
  status = s; const p = $('pill'); p.className = 'pill ' + s;
  p.textContent = {ready:'ready', running:'running', warming:'warming up', starting:'starting', error:'error'}[s] || s;
  if (note) p.title = note;
  if (info) setNext(info);
  const busy = s !== 'ready';
  $('send').disabled = busy; $('txt').disabled = busy;
  $('next').disabled = busy || !(info ? info.next_text : nextText);
  if (s === 'warming') { setPhase('warming up: ' + (note || '')); }
  if (s === 'starting') { setPhase(note || 'starting llama-server'); }
  if (s === 'error') { setPhase(note || 'error'); add(esc(note || 'error'), 'err'); }
  if (s === 'ready' && !reqStartT) setPhase('idle: press Next or type a request');
}
let nextText = null;
function setNext(info) {
  nextText = info.next_text;
  const b = $('next');
  if (info.next_text) { b.textContent = `Next scripted turn (${info.turn_index + 1}/${info.n_turns}): “${info.next_text}”`; b.title = info.next_text; }
  else { b.textContent = `All ${info.n_turns} scripted turns done`; }
}
// KV cache line: exact after each request (server counts), estimated live while tokens stream
function kvShow(held, exact, nctx) {
  if (!kvBpt) return;
  const ap = exact ? '' : '≈ ', mib = held * kvBpt / 1048576;
  $('kvtxt').textContent = `KV cache (${kvType}, not quantized): ${ap}${fmt(mib)} MiB now for ${ap}${fmt(held)} tokens` +
    (exact ? '' : ' (growing)') + ` · ${fmt(kvBpt * (nctx || nCtx) / 1048576)} MiB when full (${fmt(nctx || nCtx)} tokens)`;
}
function card(c) {
  if (!c) return;
  nCtx = c.ctx || nCtx; kvBpt = c.kv_bytes_per_token || 0; kvType = c.kv_type || 'F16';
  if (kvBpt) kvShow(0, true, nCtx);
  $('mname').textContent = (c.model_name || c.model_file || 'llama-server model') + (c.quant ? ' · ' + c.quant : '');
  if (c.model_file) $('mname').title = c.model_file;
  const rows = [
    ['size', c.size_gib ? c.size_gib + ' GiB' : null], ['params', c.params_b ? c.params_b + ' B' : null],
    ['runtime', 'llama.cpp' + (c.build ? ' ' + c.build : '')],
    ['threads', c.threads_gen ? `${c.threads_gen} gen / ${c.threads_prefill || '-'} prefill` : null],
    ['context', c.ctx ? fmt(c.ctx) : null],
    ['KV cache', c.kv_bytes_per_token ? `${c.kv_type} · ${fmt(c.kv_bytes_per_token / 1024)} KiB/token` : null],
    ['prompt cache', c.cache], ['filter', c.filter], ['thinking', c.thinking]];
  $('mkv').innerHTML = rows.filter(r => r[1] !== null && r[1] !== undefined && r[1] !== '').map(r => `<span><b>${esc(r[0])}</b>${esc(r[1])}</span>`).join('');
}
function tick() {
  if (!reqStartT) return;
  const now = performance.now();
  times = times.filter(t => now - t < 5000);
  const rate = times.length >= 2 ? (times.length - 1) / ((times[times.length - 1] - times[0]) / 1000) : null;
  $('tps').textContent = rate && isFinite(rate) ? rate.toFixed(1) : (nTok ? '…' : '-'); $('tpsl').textContent = 'tok/s now';
  if (!firstT) setPhase(`reading the prompt (prefill) … ${((now - reqStartT) / 1000).toFixed(0)} s`);
}
setInterval(tick, 250);
function ev(e) {
  switch (e.type) {
    case 'hello': card(e.card); setStatus(e.status, '', e); break;
    case 'status': setStatus(e.status, e.note, e); break;
    case 'card': card(e.card); break;
    case 'reset': chat.innerHTML = ''; setNext(e); add('Reset: app state back to the start of the task.', 'sys'); break;
    case 'warmup_done': add(e.error ? `Warm-up skipped (${esc(e.error)})` : `Warm-up: ${fmt(e.tokens)} prompt tokens (system + 30 tool descriptions) cached in ${e.seconds} s`, 'sys'); break;
    case 'turn_start': {
      const tag = e.scripted ? `Scripted turn ${e.turn}` : 'Your request';
      add(`<span class="tag">${tag}</span>${esc(e.text)}`, 'msg user'); break; }
    case 'request_start':
      reqStartT = performance.now(); firstT = 0; nTok = 0; times = []; think = null; ans = null;
      $('ntok').textContent = '0'; $('tps').textContent = '-'; break;
    case 'first_token': firstT = performance.now(); break;
    case 'reasoning': {
      nTok++; times.push(performance.now()); $('ntok').textContent = fmt(nTok); setPhase('thinking'); kvShow(kvBase + nTok, false);
      if (!think) { think = document.createElement('details'); think.className = 'think'; think.open = true;
        think.innerHTML = '<summary>Thinking (streaming)</summary><pre></pre>'; chat.appendChild(think); }
      const pre = think.querySelector('pre'); pre.textContent += e.text; pre.scrollTop = pre.scrollHeight; scroll(); break; }
    case 'content': {
      nTok++; times.push(performance.now()); $('ntok').textContent = fmt(nTok); setPhase('writing the answer'); kvShow(kvBase + nTok, false);
      if (think && think.open) { think.open = false; think.querySelector('summary').textContent = 'Thinking (click to show)'; }
      if (!ans) ans = add('', 'msg ans');
      ans.textContent += e.text; scroll(); break; }
    case 'request_done': {
      if (think) { think.open = false; think.querySelector('summary').textContent = `Thinking (${fmt(nTok)} tokens, click to show)`; }
      reqStartT = 0; setPhase('idle');
      const used = Math.min(1, e.prompt / e.n_ctx), cached = Math.min(1, e.cached / e.n_ctx);
      $('cf').style.width = (used * 100).toFixed(1) + '%'; $('cc').style.width = (cached * 100).toFixed(1) + '%';
      $('ctxtxt').textContent = `${fmt(e.prompt)} / ${fmt(e.n_ctx)} tokens · ${fmt(e.cached)} from cache (light) · ${fmt(e.prefilled)} new`;
      kvBase = e.prompt + (e.decode_n || 0); kvShow(kvBase, true, e.n_ctx);
      $('reqtxt').textContent = `Last request: read ${fmt(e.prefilled)} tok at ${fmt(e.prefill_tps,1)} tok/s · wrote ${fmt(e.decode_n)} tok at ${fmt(e.decode_tps,1)} tok/s`;
      $('tps').textContent = e.decode_tps ? e.decode_tps.toFixed(1) : '-'; $('tpsl').textContent = 'tok/s (last request)';
      add(`request ${e.step}: ${fmt(e.prompt)} prompt tokens (${fmt(e.cached)} cached) · prefill ${(e.prefill_ms/1000).toFixed(1)} s · generated ${fmt(e.decode_n)} tokens in ${(e.decode_ms/1000).toFixed(1)} s`, 'req');
      break; }
    case 'tool_call': {
      setPhase('running a tool');
      const args = typeof e.args === 'object' && e.args ? Object.entries(e.args).map(([k, v]) => `${k}=${JSON.stringify(v)}`).join(', ') : esc(e.args);
      const d = add(`<div class="call">→ ${esc(e.name)}(${esc(args)})</div>${e.valid ? '' : `<div class="save" style="color:var(--fail)">invalid call: ${esc((e.problems || []).join('; '))}</div>`}`, 'tool');
      d.dataset.name = e.name; break; }
    case 'tool_result': {
      const tools = chat.querySelectorAll('.tool'); const d = tools[tools.length - 1] || add('', 'tool');
      const saved = e.raw_chars !== e.shown_chars ? `<div class="save">Filter: ${fmt(e.raw_chars)} → ${fmt(e.shown_chars)} characters shown to the model</div>` : '';
      d.insertAdjacentHTML('beforeend', `<div class="res">${esc(e.preview)}</div>${saved}`); scroll(); break; }
    case 'turn_done': {
      const tot = e.prefill_s + e.gen_s + e.tool_s + e.other_s || 1;
      $('split').innerHTML = [['--pre', e.prefill_s], ['--gen', e.gen_s], ['--tool', e.tool_s]].map(([c, v]) => `<div style="width:${(v / tot * 100).toFixed(1)}%;background:var(${c})"></div>`).join('');
      $('splittxt').textContent = `${e.total_s} s total: reading ${e.prefill_s} s · writing ${e.gen_s} s · tools ${e.tool_s} s · other ${e.other_s} s` + (e.energy_j !== null && e.energy_j !== undefined ? ` · ${fmt(e.energy_j / 1000, 2)} kJ` : '');
      add(`<b>Turn time ${e.total_s} s</b> <span>reading ${e.prefill_s} s · writing ${e.gen_s} s · tools ${e.tool_s} s</span>`, 'turnsum');
      setPhase('idle'); break; }
    case 'score': {
      const s = chat.querySelectorAll('.turnsum'); const d = s[s.length - 1];
      const b = e.passed ? `<span class="badge pass">PASS</span> <span>turn ${e.turn} matches BFCL's answer: <code>${esc(e.expected)}</code></span>`
                         : `<span class="badge fail">FAIL</span> <span>turn ${e.turn}: ${esc(e.why)}. Expected <code>${esc(e.expected)}</code></span>`;
      (d || chat).insertAdjacentHTML('beforeend', ' ' + b); scroll(); break; }
    case 'totals':
      $('totals').textContent = `Session: ${e.requests} requests · ${e.cache_rate !== null ? Math.round(e.cache_rate * 100) + '%' : '-'} of prompt tokens from cache · tool output ${fmt(e.raw_chars)} → ${fmt(e.shown_chars)} chars` + (e.scored ? ` · scripted turns passed ${e.passed}/${e.scored}` : '');
      break;
    case 'error': add(esc(e.message), 'err'); reqStartT = 0; break;
    case 'sys': {
      if (e.error) break;
      $('temp').textContent = e.temp_c !== null ? e.temp_c.toFixed(1) + ' °C' : '-';
      $('temp').classList.toggle('warnv', (e.temp_c || 0) >= 80);
      $('clock').textContent = e.clock_mhz ? fmt(e.clock_mhz) + ' MHz' : '-';
      $('power').textContent = e.power_w ? e.power_w.toFixed(2) + ' W' : '-';
      $('energy').textContent = e.energy_j !== null && e.energy_j !== undefined ? fmt(e.energy_j / 1000, 2) + ' kJ' : '-';
      $('ram').textContent = e.ram_used_gib ? `${e.ram_used_gib.toFixed(1)} / ${e.ram_total_gib.toFixed(1)} GiB` : '-';
      $('rss').textContent = e.server_rss_mib ? fmt(e.server_rss_mib) + ' MiB' : '-';
      $('thr').textContent = e.throttle_now ? `Throttling now: ${e.throttle_now} · since boot: ${e.throttle_past} (${e.throttled_hex})` : 'Throttling: -';
      break; }
  }
}
function connect() {
  const es = new EventSource('/events');
  es.onmessage = m => { try { ev(JSON.parse(m.data)); } catch (err) { console.error(err); } };
  es.onerror = () => { $('pill').className = 'pill error'; $('pill').textContent = 'reconnecting'; es.close(); chat.innerHTML = ''; setTimeout(connect, 2000); };
}
async function post(path, body) {
  const r = await fetch(path, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body || {})});
  if (!r.ok) { const j = await r.json().catch(() => ({})); add(esc(j.result || ('error ' + r.status)), 'err'); }
}
$('next').addEventListener('click', () => post('/next'));
$('send').addEventListener('click', () => { const t = $('txt').value.trim(); if (t) { post('/send', {text: t}); $('txt').value = ''; } });
$('txt').addEventListener('keydown', e => { if (e.key === 'Enter') $('send').click(); });
$('reset').addEventListener('click', () => post('/reset'));
$('state').addEventListener('click', async () => { const r = await fetch('/state'); $('statepre').textContent = JSON.stringify(await r.json(), null, 2); $('modal').style.display = 'flex'; });
$('close').addEventListener('click', () => { $('modal').style.display = 'none'; });
connect();
}
</script></body></html>
"""


if __name__ == "__main__":
    main()
