"""Convert a `script --log-timing` recording (typescript + timing) to an asciinema v2 .cast file,
which plays in any browser with asciinema-player (see results/demo/*.html).

  python3 scripts/typescript_to_cast.py results/demo/demo_X.typescript results/demo/demo_X.timing results/demo/demo_X.cast
"""
import codecs
import json
import re
import sys
from pathlib import Path


def main(ts_path, timing_path, out_path):
    data = Path(ts_path).read_bytes()
    pos = data.index(b"\n") + 1                       # first line is the "Script started ..." header
    dec = codecs.getincrementaldecoder("utf-8")("replace")
    events, t = [], 0.0
    for line in Path(timing_path).read_text().split("\n"):
        parts = line.split()
        if len(parts) == 3:                           # newer multi-stream format: "O delay bytes"
            kind, delay, n = parts
            if kind != "O":
                t += float(delay)
                continue
        elif len(parts) == 2:                         # classic format: "delay bytes"
            delay, n = parts
        else:
            continue
        t += float(delay)
        chunk = data[pos: pos + int(n)]
        pos += int(n)
        text = dec.decode(chunk)
        if text:
            events.append([round(t, 6), "o", text])
    full = "".join(e[2] for e in events)
    plain = re.sub(r"\x1b\[[0-9;]*m", "", full)
    cols = min(200, max(80, max(len(l) for l in plain.replace("\r", "").split("\n")) + 1))
    header = {"version": 2, "width": cols, "height": 42, "title": Path(ts_path).stem,
              "env": {"TERM": "xterm-256color", "SHELL": "/bin/bash"}}
    with open(out_path, "w") as f:
        f.write(json.dumps(header) + "\n")
        for e in events:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(f"{out_path}: {len(events)} events, {t:.0f} s, {cols} columns")


if __name__ == "__main__":
    main(*sys.argv[1:4])
