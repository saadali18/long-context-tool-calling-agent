"""Unit tests for the Task 7 tool-output filter (harness/context_filter.py).

No model and no BFCL copy needed:  python -m unittest tests/test_context_filter.py -v
The end-to-end safety check on real BFCL outputs is scripts/check_filter_safety.py.
"""

import ast
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness.context_filter import FilterConfig, filter_output  # noqa: E402

CFG = FilterConfig(max_items=3, max_chars=10)


class FilterOff(unittest.TestCase):
    def test_none_config_is_identity(self):
        big = json.dumps({"MA(5)": list(range(1000))})
        self.assertIs(filter_output(big, None), big)


class ShortOutputsUntouched(unittest.TestCase):
    def test_small_json_is_byte_identical(self):
        s = '{"price": 220.34, "percent_change": 0.34}'
        self.assertIs(filter_output(s, CFG), s)

    def test_small_python_list_is_byte_identical(self):
        s = str(["NVDA", "AAPL"])
        self.assertIs(filter_output(s, CFG), s)

    def test_error_text_is_kept(self):
        s = "Error during execution: name 'foo' is not defined"
        self.assertEqual(filter_output(s, FilterConfig()), s)


class LongOutputsShortened(unittest.TestCase):
    def test_list_keeps_head_and_says_how_many_hidden(self):
        s = json.dumps({"price": 1.5, "MA(5)": [10, 11, 12, 13, 14, 15]})
        out = json.loads(filter_output(s, CFG))
        self.assertEqual(out["price"], 1.5)
        self.assertEqual(out["MA(5)"], [10, 11, 12, "... 3 more items not shown"])

    def test_python_list_output_stays_python_style(self):
        s = str(["NVDA", "A", "B", "C", "D"])  # get_watchlist in long-context mode
        out = filter_output(s, CFG)
        self.assertEqual(ast.literal_eval(out), ["NVDA", "A", "B", "... 2 more items not shown"])

    def test_nested_dicts_in_lists(self):
        rows = [{"type": "deposit", "amount": i} for i in range(5)]
        out = json.loads(filter_output(json.dumps({"transaction_history": rows}), CFG))
        self.assertEqual(out["transaction_history"][:3], rows[:3])
        self.assertEqual(out["transaction_history"][3], "... 2 more items not shown")

    def test_long_string_cut_with_count(self):
        out = json.loads(filter_output(json.dumps({"risks": "x" * 25, "symbol": "AAPL"}), CFG))
        self.assertEqual(out["risks"], "x" * 10 + "... [15 more chars]")
        self.assertEqual(out["symbol"], "AAPL")

    def test_very_long_plain_text(self):
        out = filter_output("y" * 100, CFG)  # plain text is cut at 4 x max_chars
        self.assertEqual(out, "y" * 40 + "... [60 more chars]")


class DefaultsMatchProject(unittest.TestCase):
    def test_defaults(self):
        self.assertEqual(FilterConfig().as_dict(), {"max_items": 20, "max_chars": 300})


if __name__ == "__main__":
    unittest.main()
