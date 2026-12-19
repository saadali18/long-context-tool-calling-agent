# Task 8: live demo on the Pi

`harness/demo.py` runs the agent live, on the same app backends as the benchmark
(TradingBot + MessageAPI, long-context mode), with our final settings: prompt caching
and the Task 7 tool-output filter. You see every step as it happens.

## What the audience sees

```
you> Could you help me out by finding the current price and trading details for 'Quasar Ltd.'?
  thinking.....
  [████░░░░░░░░░░░░░░░░] context 3,285/16,384 tok · cached 3,001 · prefill 284 in 6.1 s (46.6 tok/s) · decode 210 in 32.0 s (6.6 tok/s) · 61°C · RAM used 2.4/7.9 GiB
  → get_stock_info(symbol='QUAS')
    ← {"price": 725.89, "percent_change": -0.03, ... "... 480 more items not shown"]}  [7,984 chars → 463 shown]
agent> Quasar Ltd. (QUAS) is trading at $725.89, down 0.03% ...
  turn time 45 s
  PASS turn 1: matches BFCL's answer: get_stock_info(symbol='QUAS')
```

(Numbers here are an illustration; real ones come from the Pi.)

- **→ / ←**: each tool call and its result. The note `[7,984 chars → 463 shown]` is the
  filter at work.
- **context bar**: how full the 16k context is, and how much came from the prompt cache.
- **PASS / FAIL** (replay mode): the turn checked against BFCL's correct answer, using the
  same rules as the benchmark.

## Run it on the Pi

```bash
cd ~/long-context-tool-calling-agent && git pull
bash scripts/demo_pi.sh                       # replay task 100: press Enter for each turn
```

It starts llama-server (Q8_0, `-t 2 -tb 4 -fa off`, as in our runs), waits until it is
ready, then opens the demo. Before the first turn it loads the tool list (about 3k tokens) into the prompt cache, so the
audience does not wait over a minute for the first answer (`--no-warmup` turns this off).
For the final setup use `MODEL=qwen3-1.7b-q4_k_m-traces`: task 100 took about 5.5 minutes for
both turns on the Pi (9 Dec), both PASS. When you quit, the server stops. A plain-text transcript is
saved in `results/demo/`.

Options:

| What | Command |
|---|---|
| Another task | `TASK=a1_long_context_1 bash scripts/demo_pi.sh` |
| Type your own requests | `CHAT=1 bash scripts/demo_pi.sh` |
| Show the thinking text | `SHOW_THINKING=1 bash scripts/demo_pi.sh` |
| Faster, no thinking | `THINKING=off bash scripts/demo_pi.sh` |
| Other model | `MODEL=qwen3-1.7b-q4_k_m bash scripts/demo_pi.sh` |
| Record a backup | `REC=1 bash scripts/demo_pi.sh` |

Commands inside the demo: Enter or `/next` (next scripted turn), `/state` (show the app
state, e.g. the watchlist), `/stats` (totals so far), `/reset`, `/quit`.

## Web dashboard (final presentation)

A browser page with a live chat on the right and live stats on the left. The Pi serves it;
the laptop only opens it.

```bash
cd ~/long-context-tool-calling-agent
bash scripts/demo_web_pi.sh        # final stack: 4B Q4_K_M + traces imatrix, 8k context, task a1_demo_1
```

It starts llama-server (`-t 2 -tb 4 -fa off --jinja -np 1 --cache-ram 0`), warms the prompt
cache (about 3 minutes), then prints the address. On the laptop, on the same hotspot, open
`http://edge-9.local:8000`. If that name does not resolve, use the IP it prints, or
`ssh -L 8000:localhost:8000 edge_maria@edge-9.local` and open `http://localhost:8000`.
Start it before the slot: the pill in the top right says **ready** when warm-up is done.

What each panel shows:

- **Model and runtime**: model, quant, context size, threads, cache/filter/thinking on or off
  (read from llama-server `/props` and the launch flags).
- **Live generation**: tokens per second right now, tokens in this request, and the phase
  (reading the prompt / thinking / writing the answer / running a tool).
- **Context window**: tokens used out of 8,192, the shaded part came from the prompt cache.
- **Raspberry Pi, every second**: CPU temperature, clock, power from the PMIC, energy this
  session, RAM, llama-server memory, and any throttling.
- **Last turn: where the time went**: reading vs writing vs tools, plus session totals.
- **Chat**: each request, the thinking (click to open), each tool call with its result and
  the filter's "7,983 → 462 characters", and PASS/FAIL against BFCL's answer.

Buttons: **Next scripted turn (n/3)**, a text box + **Send** for your own request,
**App state** (watchlist, orders, messages), **Reset**. Buttons are disabled while a turn runs.
Each turn takes about 3.5 minutes on the Pi, so in a 5-minute slot plan on turn 1 only.

Options: `THINKING=off` (faster), `PORT=8001`, `TASK=...`, `CTX=16384`.
If the page fails, fall back to `bash scripts/demo_pi.sh` (terminal) or
`results/demo/demo_player.html` (recording). Test without a model: `tests/test_demo_web.py`.

## Backup recording

`REC=1` records the whole terminal session. It uses `asciinema` if installed
(`pip install asciinema`; play with `asciinema play file.cast`), otherwise the built-in
`script` (play with `scriptreplay -t file.timing file.typescript`). Either way it plays
back at the real speed in a terminal, with no Pi needed. For slides, a screen recording
of the playback works as a video.

To play a `script` recording in any browser (for the slides, or if the Pi fails on the day):

```bash
python3 scripts/typescript_to_cast.py results/demo/X.typescript results/demo/X.timing results/demo/X.cast
python3 scripts/cast_to_html.py results/demo/X.cast results/demo/demo_player.html
```

`results/demo/demo_player.html` is the 14 Dec recording of the final stack (4B Q4_K_M + imatrix, 8k context,
demo task a1_demo_1, 3/3 PASS, about 15 minutes), with 1×/2×/4× speed and "skip long waits". Add
`--max-input-wait 3` to `typescript_to_cast.py` to shorten the waits for Enter. The 10 Dec 1.7B recording
(task 100) is `results/demo/demo_player_1.7b_task100.html`.

## Test without a model

```bash
python3 tests/mock_server.py --bfcl-root <BFCL> --port 8099 &
python3 -m harness.demo --bfcl-root <BFCL> --task multi_turn_long_context_104 --replay --auto \
    --server-url http://127.0.0.1:8099
```

`tests/test_demo.py` does this automatically: correct calls must PASS, wrong ones FAIL.

## Picking the demo task

Pick a task that is short, passes, and stays well below 16k context. Task 100 (2 turns)
passed on the Pi with both Q8_0 and Q4_K_M + imatrix. Once the Task 7 filter runs on
the Pi finish, check their times with `harness.compare_runs` and pick from those.
