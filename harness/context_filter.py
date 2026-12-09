"""Task 7: tool-output filter (context management).

In long-context mode BFCL pads some TradingBot outputs with filler:
MA(5)/MA(20) lists in get_stock_info, extra tickers in get_watchlist and
get_available_stocks, extra rows in get_transaction_history, and long text
fields in get_order_details. One get_stock_info output is about 7.9k tokens,
so a few calls fill the 16k context.

This filter shortens such outputs before the MODEL sees them:
  - a list longer than `max_items` keeps its first `max_items` items, then one
    marker string "... N more items not shown";
  - a string longer than `max_chars` is cut, with "... [N more chars]".

The real entries always come first (BFCL appends the filler after them, see
scripts/cap_long_context.py), and without filler no output in our 39 tasks has
a list longer than 4 items or a string longer than 86 characters
(scripts/check_filter_safety.py). So the defaults (20 items, 300 chars) only
touch filler.

Scoring is unchanged: runner.py keeps the raw output in model_results_all and
compares backend state, exactly as before. Only the chat message changes.
"""

from __future__ import annotations

import ast
import json
from dataclasses import dataclass


@dataclass(frozen=True)
class FilterConfig:
    max_items: int = 20
    max_chars: int = 300

    def as_dict(self) -> dict:
        return {"max_items": self.max_items, "max_chars": self.max_chars}


def _parse(text: str):
    """JSON first (dict outputs), then a Python literal (list outputs use str())."""
    try:
        return json.loads(text), "json"
    except (ValueError, TypeError):
        pass
    try:
        return ast.literal_eval(text), "py"
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        return None, None


def _shrink(x, cfg: FilterConfig):
    if isinstance(x, list):
        head = [_shrink(v, cfg) for v in x[: cfg.max_items]]
        hidden = len(x) - len(head)
        if hidden > 0:
            head.append(f"... {hidden} more items not shown")
        return head
    if isinstance(x, tuple):
        return _shrink(list(x), cfg)
    if isinstance(x, dict):
        return {k: _shrink(v, cfg) for k, v in x.items()}
    if isinstance(x, str) and len(x) > cfg.max_chars:
        return x[: cfg.max_chars] + f"... [{len(x) - cfg.max_chars} more chars]"
    return x


def filter_output(text: str, cfg: FilterConfig | None) -> str:
    """Shortened text the model sees. Returns `text` unchanged when cfg is None
    or nothing needed shortening (so short outputs stay byte-identical)."""
    if cfg is None or not isinstance(text, str):
        return text
    value, kind = _parse(text)
    if kind is None:  # plain text (errors, messages): only cut if very long
        if len(text) > cfg.max_chars * 4:
            return text[: cfg.max_chars * 4] + f"... [{len(text) - cfg.max_chars * 4} more chars]"
        return text
    small = _shrink(value, cfg)
    if small == value:
        return text
    return json.dumps(small) if kind == "json" else str(small)
