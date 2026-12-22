# Phase 1 vs Constrained Decoding (Free) 再現性監査レポート

## 1. 監査対象
- **前回 (Phase 1)**: `vla/eval_results_phase1/`（`2026-12-16`, `evaluate_fewshot.py`, Git `d9b4a82`）
- **今回 (Step 2-B)**: `vla/eval_results_constrained/`（`2026-12-22`, `evaluate_constrained_decoding.py`, Git `acadd88`）

## 2. 差異の確認結果（全138テストサンプル突き合わせ）

| 条件 | テストID一致 | `raw_text` 差異 | `pred_kana` 差異 | `action_valid` 差異 | `tol10_all6` 差異 | 主な指標差 (前回 → 今回) |
|---|---|---|---|---|---|---|
| **1-shot** | 138/138 | 14件 | 4件 | 0件 | 1件 | 文字 21.01%→21.01% / ±10 19.57%→20.29% |
| **3-shot** | 138/138 | 11件 | 0件 | 2件 | 0件 | 無効率 30.43%→28.99% (`me_024`, `re_024`) |
| **5-shot** | 138/138 | 10件 | 4件 | 2件 | 5件 | 文字 67.39%→65.22% / ±10 48.55%→46.38% |
| **all** | 138/138 | 8件 | 0件 | 1件 | 0件 | 無効率 2.90%→2.17% (`ko_025`) |

※ `vla/eval_results_constrained/samples/samples_*.json` から `evaluate_sample_records()` で全8行（4条件 × 2デコード方式）を独立再計算した結果、**CSV 集計値と小数点以下すべて完全一致**しました。

## 3. 環境・設定の照合チェックリスト

| 確認項目 | Phase 1 | Constrained (Free) | 判定 |
|---|---|---|---|
| ベースモデル | `Qwen/Qwen2.5-VL-3B-Instruct` | `Qwen/Qwen2.5-VL-3B-Instruct` | 一致 |
| 学習済みアダプタ | `uhand_vla_4adapters_final.zip` (4モデル) | `uhand_vla_4adapters_final.zip` (4モデル) | 一致 |
| テストサンプルID (138件) | `same_ids=True` | `same_ids=True` | 一致 |
| 量子化設定 | 4-bit QLoRA (`use_quantization=True`, NF4) | 4-bit QLoRA (`use_quantization=True`, NF4) | 一致 |
| 生成パラメータ | `max_new_tokens=24, do_sample=False` | `max_new_tokens=24, do_sample=False` | 一致 |
| GPU | NVIDIA L4 | NVIDIA L4 | 一致 |
| Python / OS | `3.13.18` / Linux `6.6.159+` | `3.13.18` / Linux `6.6.159+` | 一致 |
| 主要ライブラリ | `torch 2.14.1+cu130`, `transformers 5.24.1`, `peft 0.22.0`, `bitsandbytes 0.51.0` | 完全同一 | 一致 |
| プロンプト・画像前処理 | `build_vla_prompt(mode="bidirectional")` / `UHandVLA._prepare_inputs` | 完全同一 | 一致 |
| `dataset_sha256` / `norm_stats` 記録 | 記録済み (`run_metadata.json`) | **未記録 (`{}` / `null`)** | 要改善（Phase 3で対応済み） |

## 4. 差異の推定原因と未特定事項（正直な整理）
- ソフトウェア・モデル・テストID・量子化・デコード設定はすべて同一であり、**数%pt以内の軽微な揺らぎ（境界サンプルでの 1 トークン反転）**のみが生じています。
- **推定原因**:
  1. `torch.use_deterministic_algorithms(True)` および `CUBLAS_WORKSPACE_CONFIG` が未設定のため、CUDA L4 上の 4-bit NF4 逆量子化＋bf16 行列積・Attention カーネルで実行ごとの微小な浮動小数点丸め差が発生し、greedy (`argmax`) で確率が拮抗する境界サンプル（`ra_025`, `se_023`, `su_025`, `na_023` 等）が反転した可能性が最も高いと考えられます。
  2. 2つの評価は別日の Colab ランタイム上で実行されており、物理 GPU 個体／cuBLAS ワークスペース挙動の差が完全には排除できていません（**完全に断定できるだけのログまでは保存されていません**）。
- **今回の比較実験の妥当性**:
  - `Free` vs `Constrained` の比較（McNemar 検定・対応ブートストラップ）は、**同一ランタイム・同一モデルインスタンス上で各サンプル連続実行**しているため、この微小揺らぎの影響を受けず有効です。
  - Constrained Decoding による改善は、**3-shot (`+7.97pt, p=0.000977`)・5-shot (`+7.25pt, p=0.00195`)** で統計的に有意かつ **悪化件数 0 件**、文字認識パートへの影響も **全552件中 0 件変更** でした。
