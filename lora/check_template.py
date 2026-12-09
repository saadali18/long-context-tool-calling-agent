"""Check that training renders prompts exactly like llama-server does (run before training).

Training uses the HF tokenizer's chat template; inference uses llama-server's --jinja
renderer with the template stored in the GGUF. They should give identical text, but
small differences (for example JSON spacing in the tool list) would mean the model is
trained on slightly different text than it sees on the Pi. This asks a running
llama-server to render a few training prompts (/apply-template) and compares.

  # llama-server running with --jinja on any Qwen3-1.7B GGUF
  python3 -m lora.check_template --model ~/models/Qwen3-1.7B --data data/lora/train.jsonl \
      --server-url http://127.0.0.1:8081 -n 5
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request

from transformers import AutoTokenizer


def server_render(url: str, messages: list, tools: list) -> str:
    body = {"messages": messages, "tools": tools, "chat_template_kwargs": {"enable_thinking": True}}
    req = urllib.request.Request(url.rstrip("/") + "/apply-template", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())["prompt"]


def first_diff(a: str, b: str) -> int:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--server-url", default="http://127.0.0.1:8081")
    ap.add_argument("-n", type=int, default=5)
    a = ap.parse_args(argv)
    tok = AutoTokenizer.from_pretrained(a.model)
    bad = 0
    with open(a.data, encoding="utf-8") as f:
        for k, line in enumerate(f):
            if k >= a.n:
                break
            ex = json.loads(line)
            msgs = ex["messages"][:-1]
            hf = tok.apply_chat_template(msgs, tools=ex["tools"], add_generation_prompt=True,
                                         enable_thinking=True, tokenize=False)
            srv = server_render(a.server_url, msgs, ex["tools"])
            if hf == srv:
                print(f"OK    {ex['id']} ({len(hf)} chars)")
                continue
            bad += 1
            i = first_diff(hf, srv)
            print(f"DIFF  {ex['id']} at char {i}:\n  hf : {hf[max(0, i - 80):i + 80]!r}\n"
                  f"  srv: {srv[max(0, i - 80):i + 80]!r}")
    if bad:
        sys.exit(f"{bad} prompt(s) differ: fix the rendering before training")
    print("all prompts identical")


if __name__ == "__main__":
    main()
