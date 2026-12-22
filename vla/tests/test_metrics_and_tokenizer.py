"""Phase 1 / Phase 2 単体テスト: ActionTokenizer・厳密トークン抽出・全評価指標の検証."""
import os
import sys
import unittest

import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VLA_DIR = os.path.join(BASE_DIR, "vla")
if VLA_DIR not in sys.path:
    sys.path.insert(0, VLA_DIR)

from modeling_uhand_vla import UHandVLA
from prismatic.vla.action_tokenizer import ActionTokenizer
from prismatic.vla.eval_metrics import (
    KANA_46_ORDER,
    UNK_LABEL,
    build_confusion_matrices,
    compute_macro_f1,
    evaluate_sample_records,
    mean_std_ci95,
    proportion_ci95_pct,
)


class _DummyTokenizer:
    def __init__(self, vocab_size: int = 151643) -> None:
        self.vocab_size = vocab_size

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        return "".join(f"<{i}>" for i in ids)

    def batch_decode(self, batch):
        return [self.decode(x) for x in batch]


class TestActionTokenizerAndStrictExtraction(unittest.TestCase):
    def setUp(self) -> None:
        self.tok = _DummyTokenizer(vocab_size=151643)
        self.at = ActionTokenizer(self.tok, bins=256)
        self.vla = UHandVLA()
        self.vla.action_tokenizer = self.at
        self.vla._action_prefix_ids = [100, 101]
        self.vla._nfc_action_map = {
            (69249,): 151499,
            (99206, 228): 151618,
        }

    def test_action_tokenizer_endpoints_and_roundtrip(self) -> None:
        # [-1.0, 0.0, +1.0] の端点・中央が有効範囲 (begin_idx, base_vocab) 内に収まり往復誤差が小さいこと
        vals = np.array([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=np.float32)
        ids = self.at.encode_actions_to_token_ids(vals)
        self.assertTrue(np.all(ids > self.at.action_token_begin_idx))
        self.assertTrue(np.all(ids < self.at._base_vocab_size))
        rec = self.at.decode_token_ids_to_actions(ids)
        max_err = float(np.max(np.abs(rec - vals)))
        self.assertLess(max_err, 0.01)

    def test_strict_extraction_valid_with_eos_and_nfc(self) -> None:
        # 正常: テキスト部 -> 動作:[100,101] -> 6軸(NFC 1トークン & 2トークン含む) -> EOS(151645)
        gen = np.array([10, 20, 100, 101, 69249, 151400, 151401, 151402, 99206, 228, 151515, 151645])
        padded, strict, meta = self.vla._extract_action_ids_strict(gen, expect_prefix=True)
        self.assertTrue(meta["action_valid"])
        self.assertEqual(meta["n_valid_action_tokens"], 6)
        self.assertEqual(meta["action_invalid_reasons"], [])
        self.assertEqual(strict, [151499, 151400, 151401, 151402, 151618, 151515])
        self.assertEqual(padded.tolist(), strict)

    def test_strict_extraction_short_tokens_flagged_invalid(self) -> None:
        # トークン不足 (4/6): 無効フラグが立ち、strict_ids の不足分は -1 になること
        gen = np.array([100, 101, 151400, 151401, 151402, 151403, 151645])
        padded, strict, meta = self.vla._extract_action_ids_strict(gen, expect_prefix=True)
        self.assertFalse(meta["action_valid"])
        self.assertEqual(meta["n_valid_action_tokens"], 4)
        self.assertIn("short_tokens", meta["action_invalid_reasons"])
        self.assertEqual(strict[4:], [-1, -1])
        self.assertEqual(len(padded), 6)

    def test_strict_extraction_bad_token_flagged_invalid(self) -> None:
        # 動作領域に不正トークン (999) が混入した場合に invalid_token を記録すること
        gen = np.array([100, 101, 151400, 999, 151401, 151402, 151403, 151404, 151405, 151645])
        _, _, meta = self.vla._extract_action_ids_strict(gen, expect_prefix=True)
        self.assertFalse(meta["action_valid"])
        self.assertTrue(meta["has_invalid_tokens"])
        self.assertIn("invalid_token", meta["action_invalid_reasons"])

    def test_strict_extraction_missing_prefix_flagged_invalid(self) -> None:
        gen = np.array([151400, 151401, 151402, 151403, 151404, 151405, 151645])
        _, _, meta = self.vla._extract_action_ids_strict(gen, expect_prefix=True)
        self.assertFalse(meta["action_valid"])
        self.assertIn("missing_action_prefix", meta["action_invalid_reasons"])


class TestEvaluationMetrics(unittest.TestCase):
    def test_overall_vs_valid_only_and_tolerance_separation(self) -> None:
        # サンプル1: 完全一致 (静的 'あ')
        # サンプル2: 指誤差は 5%pt (<=10) だが手首誤差が 20° (>15) (静的 'い') -> tol10_finger=True, tol10_wrist=False, tol10_all6=False
        # サンプル3: 無効出力 (動的 'の', action_valid=False, kana_valid=False) -> overall では失敗, valid_only では除外
        samples = [
            {
                "id": "s1", "kana": "あ", "romaji": "a", "is_dynamic": False,
                "pred_kana": "あ", "kana_valid": True, "action_valid": True, "is_valid": True,
                "invalid_reason": "", "n_valid_action_tokens": 6,
                "true_action": [10.0, 100.0, 100.0, 100.0, 100.0, 90.0],
                "pred_action": [10.0, 100.0, 100.0, 100.0, 100.0, 90.0],
                "true_token_ids": [1, 2, 3, 4, 5, 6],
                "pred_token_ids": [1, 2, 3, 4, 5, 6],
                "latency_sec": 1.0,
            },
            {
                "id": "s2", "kana": "い", "romaji": "i", "is_dynamic": False,
                "pred_kana": "い", "kana_valid": True, "action_valid": True, "is_valid": True,
                "invalid_reason": "", "n_valid_action_tokens": 6,
                "true_action": [20.0, 100.0, 100.0, 100.0, 10.0, 90.0],
                "pred_action": [25.0, 95.0, 100.0, 100.0, 15.0, 110.0],
                "true_token_ids": [1, 2, 3, 4, 5, 6],
                "pred_token_ids": [9, 8, 3, 4, 7, 10],
                "latency_sec": 1.5,
            },
            {
                "id": "s3", "kana": "の", "romaji": "no", "is_dynamic": True,
                "pred_kana": "", "kana_valid": False, "action_valid": False, "is_valid": False,
                "invalid_reason": "short_tokens,invalid_kana", "n_valid_action_tokens": 3,
                "true_action": [30.0, 10.0, 90.0, 90.0, 80.0, 90.0],
                "pred_action": [30.0, 10.0, 90.0, 50.0, 50.0, 90.0],
                "true_token_ids": [1, 2, 3, 4, 5, 6],
                "pred_token_ids": [1, 2, 3, -1, -1, -1],
                "latency_sec": 2.0,
            },
        ]
        ev = evaluate_sample_records(samples, class_labels=("あ", "い", "の"))

        # Overall (N=3)
        self.assertEqual(ev["overall"]["num_samples"], 3)
        self.assertAlmostEqual(ev["overall"]["character_accuracy"]["pct"], 66.67, places=2)
        self.assertAlmostEqual(ev["overall"]["exact_match_6axis"]["pct"], 33.33, places=2)
        self.assertAlmostEqual(ev["overall"]["tol10_finger"]["pct"], 66.67, places=2)  # s1 & s2
        self.assertAlmostEqual(ev["overall"]["tol10_wrist"]["pct"], 33.33, places=2)   # s1 only (s3 is invalid!)
        self.assertAlmostEqual(ev["overall"]["tol10_all6"]["pct"], 33.33, places=2)    # s1 only
        self.assertAlmostEqual(ev["overall"]["invalid_rates"]["overall_invalid_rate_pct"], 33.33, places=2)

        # Valid-Only (N_valid=2: s1 & s2)
        self.assertEqual(ev["valid_only"]["num_valid_action"], 2)
        self.assertAlmostEqual(ev["valid_only"]["character_accuracy"]["pct"], 100.0, places=2)
        self.assertAlmostEqual(ev["valid_only"]["tol10_finger"]["pct"], 100.0, places=2)
        self.assertAlmostEqual(ev["valid_only"]["tol10_wrist"]["pct"], 50.0, places=2)
        self.assertAlmostEqual(ev["valid_only"]["wrist_mae_deg"]["mean"], 10.0, places=2)

        # Static (N=2) vs Dynamic (N=1)
        self.assertEqual(ev["static"]["overall"]["num_samples"], 2)
        self.assertAlmostEqual(ev["static"]["overall"]["character_accuracy"]["pct"], 100.0, places=2)
        self.assertEqual(ev["dynamic"]["overall"]["num_samples"], 1)
        self.assertAlmostEqual(ev["dynamic"]["overall"]["character_accuracy"]["pct"], 0.0, places=2)

    def test_confusion_matrix_46x46_and_46x47(self) -> None:
        cm46, cm47 = build_confusion_matrices(["あ", "い", "ん"], ["あ", "え", UNK_LABEL], KANA_46_ORDER)
        self.assertEqual(cm46.shape, (46, 46))
        self.assertEqual(cm47.shape, (46, 47))
        self.assertEqual(int(cm46.sum()), 2)  # <UNK> は 46x46 に含めない
        self.assertEqual(int(cm47.sum()), 3)  # <UNK> は 47列目に計上
        self.assertEqual(int(cm47[45, 46]), 1)  # 'ん' (index 45) -> <UNK> (col 46)

    def test_macro_f1_and_ci(self) -> None:
        f1 = compute_macro_f1(["あ", "い"], ["あ", UNK_LABEL], ("あ", "い"))
        self.assertAlmostEqual(f1, 50.0, places=2)

        stats = mean_std_ci95([10.0, 20.0, 30.0])
        self.assertAlmostEqual(stats["mean"], 20.0, places=2)
        self.assertLess(stats["ci95_low"], stats["mean"])
        self.assertGreater(stats["ci95_high"], stats["mean"])

        ci = proportion_ci95_pct(90, 100)
        self.assertAlmostEqual(ci["pct"], 90.0, places=2)
        self.assertGreater(ci["ci95_low_pct"], 80.0)
        self.assertLess(ci["ci95_high_pct"], 96.0)

    def test_kana_only_zero_shot_nan_action_handling(self) -> None:
        """0-shot (VLM文字専用) のように pred_action が NaN/None でも JSON 安全かつ正しく文字認識を集計できること。"""
        samples = [
            {
                "id": "z1", "kana": "あ", "is_dynamic": False,
                "pred_kana": "あ", "kana_valid": True, "action_valid": False, "is_valid": False,
                "invalid_reason": "kana_only_mode",
                "true_action": [10.0, 100.0, 100.0, 100.0, 100.0, 90.0],
                "pred_action": [float("nan")] * 6,
                "latency_sec": 0.5,
            },
            {
                "id": "z2", "kana": "い", "is_dynamic": False,
                "pred_kana": "", "kana_valid": False, "action_valid": False, "is_valid": False,
                "invalid_reason": "kana_only_mode,invalid_kana",
                "true_action": [20.0, 100.0, 100.0, 100.0, 10.0, 90.0],
                "pred_action": [float("nan")] * 6,
                "latency_sec": 0.5,
            },
        ]
        ev = evaluate_sample_records(samples)
        self.assertAlmostEqual(ev["overall"]["character_accuracy"]["pct"], 50.0, places=2)
        self.assertAlmostEqual(ev["valid_only"]["character_accuracy"]["pct"], 100.0, places=2)
        self.assertEqual(ev["valid_only"]["num_valid_kana"], 1)
        self.assertEqual(ev["valid_only"]["num_valid_action"], 0)
        self.assertIsNone(ev["overall"]["finger_mae_pct"]["mean"])
        self.assertAlmostEqual(ev["overall"]["invalid_rates"]["kana_invalid_rate_pct"], 50.0, places=2)
        self.assertAlmostEqual(ev["overall"]["invalid_rates"]["action_invalid_rate_pct"], 100.0, places=2)

    def test_tol5_and_joint_success_metrics(self) -> None:
        samples = [
            {
                "id": "j1", "kana": "あ", "is_dynamic": False,
                "pred_kana": "あ", "kana_valid": True, "action_valid": True, "is_valid": True,
                "invalid_reason": "",
                "true_action": [10.0, 100.0, 100.0, 100.0, 100.0, 90.0],
                "pred_action": [12.0, 98.0, 99.0, 100.0, 100.0, 92.0],
                "latency_sec": 0.5,
            },
            {
                "id": "j2", "kana": "い", "is_dynamic": False,
                "pred_kana": "え", "kana_valid": True, "action_valid": True, "is_valid": True,
                "invalid_reason": "",
                "true_action": [20.0, 100.0, 100.0, 100.0, 10.0, 90.0],
                "pred_action": [28.0, 100.0, 100.0, 100.0, 10.0, 90.0],
                "latency_sec": 0.5,
            },
        ]
        ev = evaluate_sample_records(samples)
        self.assertAlmostEqual(ev["overall"]["tol5_all6"]["pct"], 50.0, places=2)
        self.assertAlmostEqual(ev["overall"]["tol10_all6"]["pct"], 100.0, places=2)
        self.assertAlmostEqual(ev["overall"]["joint_success_tol5"]["pct"], 50.0, places=2)
        self.assertAlmostEqual(ev["overall"]["joint_success_tol10"]["pct"], 50.0, places=2)

    def test_constrained_logits_processor_masks_only_action_positions(self) -> None:
        import torch
        from modeling_uhand_vla import ActionTokenConstrainedLogitsProcessor

        valid_ids = [100, 101, 102, 103]
        eos_id = 2
        proc = ActionTokenConstrainedLogitsProcessor(
            prompt_len=3,
            prefix_candidates=[[50, 51]],
            valid_action_token_ids=valid_ids,
            eos_token_id=eos_id,
            num_action_dims=6,
        )
        vocab = 120
        scores = torch.zeros((1, vocab), dtype=torch.float32)

        # 接頭辞の前（文字認識パート）は一切マスクしない
        inp_before = torch.tensor([[1, 2, 3, 10, 50]], dtype=torch.long)
        s_before = proc(inp_before, scores.clone())
        self.assertTrue(torch.all(torch.isfinite(s_before)))

        # 接頭辞の直後（0〜5軸目）は valid_ids のみ許可（EOS=2 も禁止）
        inp_act = torch.tensor([[1, 2, 3, 10, 50, 51, 100]], dtype=torch.long)
        s_act = proc(inp_act, scores.clone())
        self.assertTrue(torch.isinf(s_act[0, eos_id]))
        self.assertTrue(torch.isinf(s_act[0, 10]))
        for vid in valid_ids:
            self.assertTrue(torch.isfinite(s_act[0, vid]))

        # 6軸終了後は EOS のみ許可
        inp_done = torch.tensor([[1, 2, 3, 10, 50, 51, 100, 101, 102, 103, 100, 101]], dtype=torch.long)
        s_done = proc(inp_done, scores.clone())
        self.assertTrue(torch.isfinite(s_done[0, eos_id]))
        self.assertTrue(torch.isinf(s_done[0, 100]))

    def test_unified_flexion_rate_conversion_uses_dict(self) -> None:
        import numpy as np
        sys.path.insert(0, os.path.join(VLA_DIR, "vla-scripts"))
        from experiment_numeric_vla import compute_unified_flexion_rates_pct

        zero_coords = np.zeros((21, 3), dtype=np.float32)
        rates = compute_unified_flexion_rates_pct(zero_coords)
        self.assertEqual(len(rates), 5)
        self.assertTrue(all(0.0 <= r <= 100.0 for r in rates))

    def test_stats_analysis_mcnemar_bootstrap_rmse_and_prf(self) -> None:
        from prismatic.vla.stats_analysis import (
            compute_action_rmse,
            compute_macro_precision_recall_f1,
            mcnemar_test,
            paired_bootstrap_ci,
        )

        # McNemar: 10件改善 / 0件悪化 -> p < 0.01
        a = [False] * 10 + [True] * 10
        b = [True] * 10 + [True] * 10
        mc = mcnemar_test(a, b)
        self.assertEqual(mc["improved_a_ng_b_ok"], 10)
        self.assertEqual(mc["regressed_a_ok_b_ng"], 0)
        self.assertTrue(mc["significant_005"])

        # Paired bootstrap CI excludes 0 for clear shift
        bs = paired_bootstrap_ci([20.0] * 20, [10.0] * 20, n_bootstrap=500, seed=42)
        self.assertAlmostEqual(bs["mean_diff_b_minus_a"], -10.0, places=2)
        self.assertTrue(bs["excludes_zero"])

        # RMSE
        rmse = compute_action_rmse([
            {"true_action": [0, 0, 0, 0, 0, 90], "pred_action": [3, 4, 0, 0, 0, 95]}
        ])
        self.assertAlmostEqual(rmse["finger_rmse_pct"], float((25 / 5) ** 0.5), places=3)
        self.assertAlmostEqual(rmse["wrist_rmse_deg"], 5.0, places=3)

        # Macro P/R/F1
        prf = compute_macro_precision_recall_f1(["あ", "い"], ["あ", "あ"], ("あ", "い"))
        self.assertAlmostEqual(prf["macro_precision_pct"], 25.0, places=2)
        self.assertAlmostEqual(prf["macro_recall_pct"], 50.0, places=2)

    def test_numeric_vla_leakage_guard(self) -> None:
        sys.path.insert(0, os.path.join(VLA_DIR, "vla-scripts"))
        from experiment_numeric_vla import assert_no_label_or_action_leakage

        rec = {"kana": "あ", "action": [10, 100, 100, 100, 100, 90]}
        assert_no_label_or_action_leakage("3D骨格数値: 屈曲率(%)=[12,95,98,99,97]", rec)
        with self.assertRaises(ValueError):
            assert_no_label_or_action_leakage("手話:あ を出力", rec)
        with self.assertRaises(ValueError):
            assert_no_label_or_action_leakage("action=10,100,100,100,100,90", rec)


if __name__ == "__main__":
    unittest.main(verbosity=2)
