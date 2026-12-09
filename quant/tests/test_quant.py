"""Offline checks of the quantization study code (standard library only, no model, no GPU).

  python3 -m unittest quant.tests.test_quant -v
  MOCK=1 python3 -m quant.orchestrate        # whole pipeline against fake tools and the mock server
"""

import unittest

from quant import config
from quant.parse_logs import parse_harness_progress, parse_imatrix_chunks, parse_kld, parse_quant_size
from quant.recipe import candidate_overrides, rank_candidates, recipe_options, select

KLD_LOG = """
Mean PPL(Q)                   :   9.123456 ±   0.120000
Mean ln(PPL(Q)/PPL(base))     :   0.012345 ±   0.001000
Mean    KLD:   0.034567 ±   0.000400
Maximum KLD:   4.567890
99.9%   KLD:   1.234567
99.0%   KLD:   0.345678
Median  KLD:   0.012345
RMS Δp    :  3.456 ± 0.040 %
Same top p: 93.210 ± 0.150 %
"""


class ParseTest(unittest.TestCase):
    def test_kld_block(self):
        result = parse_kld(KLD_LOG)
        self.assertAlmostEqual(result["kld_mean"], 0.034567)
        self.assertAlmostEqual(result["kld_mean_unc"], 0.0004)
        self.assertAlmostEqual(result["kld_p99"], 0.345678)
        self.assertAlmostEqual(result["same_top_p_pct"], 93.21)
        self.assertAlmostEqual(result["ppl_q"], 9.123456)

    def test_quant_size(self):
        text = "llama_model_quantize_impl: quant size  =  1050.12 MiB (4.92 BPW)"
        self.assertEqual(parse_quant_size(text), (1050.12, 4.92))
        self.assertEqual(parse_quant_size("nothing"), (None, None))

    def test_imatrix_and_progress(self):
        self.assertEqual(parse_imatrix_chunks("compute_imatrix: computing over 312 chunks, n_ctx=512"), 312)
        self.assertEqual(parse_harness_progress("[10:01:02] 7/18 multi_turn_long_context_127\n"),
                         "task 7/18 multi_turn_long_context_127")


class RecipeTest(unittest.TestCase):
    def test_overrides(self):
        self.assertEqual(candidate_overrides("layer_5", "q8_0")["patterns"], ["blk\\.5\\.=q8_0"])
        self.assertEqual(candidate_overrides("attn_v", "q8_0")["patterns"], ["attn_v=q8_0"])
        self.assertEqual(candidate_overrides("token_embd", "q8_0")["token_embedding_type"], "q8_0")

    def test_rank_and_select(self):
        measurements = {
            "attn_v": {"kld_mean": 0.08, "size_mib": 1010},     # drop 0.02 for 10 MiB
            "ffn_down": {"kld_mean": 0.07, "size_mib": 1060},   # drop 0.03 for 60 MiB
            "layer_3": {"kld_mean": 0.11, "size_mib": 1030},    # worse: never chosen
        }
        ranked = rank_candidates(0.10, 1000, measurements)
        self.assertEqual([item["candidate"] for item in ranked], ["attn_v", "ffn_down"])
        self.assertEqual(select(ranked, 30), ["attn_v"])
        self.assertEqual(select(ranked, 80), ["attn_v", "ffn_down"])
        options = recipe_options(["attn_v", "token_embd"], "q8_0")
        self.assertEqual(options, {"patterns": ["attn_v=q8_0"], "token_embedding_type": "q8_0"})


class ConfigTest(unittest.TestCase):
    def test_kv_bytes(self):
        # spec: Qwen3-1.7B at 16 bits is 112 KiB per token
        self.assertEqual(config.kv_bytes_per_token(config.PREFIX_1P7B, "f16", "f16"), 112 * 1024)
        self.assertAlmostEqual(config.kv_bytes_per_token(config.PREFIX_1P7B, "q8_0", "q8_0") / 1024, 59.5)

    def test_harness_configs_reference_known_models(self):
        settings = config.Settings(out_dir = None, work_dir = None, run_4b = True)
        names = [harness_config.name for harness_config in config.harness_configs(settings)]
        self.assertEqual(len(names), len(set(names)))
        self.assertIn("f16", names)
        self.assertTrue(all(pair.count("-") == 1 for pair in config.FA_KV_PAIRS))


if __name__ == "__main__":
    unittest.main()
