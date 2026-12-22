# Phase 1・Phase 2 厳密評価 & ベースライン比較 実行手順書

本ドキュメントは、既存 VLA モデル（`1-shot / 3-shot / 5-shot / all`, 360-step）の性能を厳密に確定させ（**Phase 1**）、従来手法と公平に比較する（**Phase 2**）ための再現手順書です。
**既存の学習済みモデル（`vla/weights/`）・データセット（`data/vla_uhand_jsl/`）・過去評価（`vla/eval_results/`）は一切上書き・削除しません。**

---

## 1. モデル間の入力モダリティ・条件の違い（公平性のため明記）

すべての学習モデルで **完全に同一のデータ分割**（`fewshot_1=46`, `fewshot_3=138`, `fewshot_5=230`, `train_all=1,012`, `test=138`［静的123＋動的15］）および **同一の教師値**（`kana`, `action=[5指屈曲率%, 手首角°]`）を使用します。入力モダリティの違いは以下の通りです。

| モデル | 入力モダリティ | 事前学習 | 出力形式 | 備考 |
|---|---|---|---|---|
| **Qwen2.5-VL-3B + QLoRA (VLA)** | `224×224` 骨格画像（色分け＋軌跡＋奥行き）＋言語指示 | 大規模 VLM (3B) | 自由生成テキスト＋256ビン離散6軸トークン | 既存4モデル＋0-shot二系統 |
| **CNN Scratch** | `224×224` *(Colab)* / `128×128` *(ローカル)* 骨格画像 | なし（スクラッチ） | 46クラス分類＋6軸連続回帰 | VLA と同一の視覚入力 |
| **CNN Pretrained (ResNet18)** | `224×224` *(Colab)* 骨格画像 | ImageNet 事前学習 | 46クラス分類＋6軸連続回帰 | 「VLA 特有の強み」vs「事前学習効果」を切り分け |
| **MLP (骨格特徴)** | MediaPipe 3D 骨格特徴（80次元） | なし | 46クラス分類＋6軸連続回帰 | 画像化を経由しない 3D 数値入力 |
| **SVM + 学習平均** | MediaPipe 3D 骨格特徴（80次元） | なし | SVM 分類 → 学習分割内クラス平均6軸 | 固定対応表を使わない純学習参照 |
| **SVM + 固定対応表** | MediaPipe 3D 骨格特徴（80次元） | なし | SVM 分類 → `SIGN_BEND_TABLE` | 現行パイプライン相当 |
| **Random Forest** | MediaPipe 3D 骨格特徴（80次元） | なし | RF 分類＋RF 6軸直接回帰 | 決定木系ノンパラメトリック比較 |
| **Rule-based** | MediaPipe 3D 骨格 CSV（幾何角度算出のみ） | 学習なし | 6軸角度のみ（文字認識なし） | shot 数非依存の物理基準 |
| *(Priority 4)* **Numeric-VLA** | 3D 骨格数値テキストのみ / 骨格画像＋数値テキスト | 大規模 VLM (3B) | VLA と同一の256ビン離散6軸トークン | 骨格→画像変換による情報損失を検証 |

---

## 2. 0-shot 評価の分離設計

学習前のベース VLM（`Qwen2.5-VL-3B-Instruct`）は 256 ビン動作トークンの出力形式を一度も学習していないため、単一プロンプトだけでは「指文字を知らないのか」「動作トークン形式が出せないのか」が混同されます。そのため、`--eval_zero_shot` では以下の **2系統を分離して評価** します。

1. **`0-shot (VLM文字専用)`** (`eval_task="kana_only"`): ひらがな1文字のみを問う純粋な VLM プロンプトで、**学習前の文字認識能力**を分離測定（動作生成は対象外として `pred_action=None`）。
2. **`0-shot (VLA統一)`** (`eval_task="sign_and_action"`): 学習済みモデルと完全同一の VLA プロンプトで、**文字認識能力と動作トークン生成能力（無効率）**を同時測定。

---

## 3. 評価プロトコルと指標定義

- **自由生成評価**: `model.generate(do_sample=False, max_new_tokens=24)` を使用し、学習ログ（Teacher Forcing）と明確に区別します。
- **無効出力の厳密判定**: 不足トークン (`short_tokens`)・範囲外トークン (`invalid_token`)・動作接頭辞欠落 (`missing_action_prefix`)・認識不能 (`invalid_kana`) を補完前に記録し、**全体性能 (`overall`)** と **有効出力のみ (`valid_only`)** の両方を報告します。
- **実機安全停止**: 無効な動作出力が検出された場合、ダッシュボード（`src/ui/dashboard.py`）は uHand 実機への送信を自動停止します。
- **単位分離評価**:
  - 5本指屈曲率: `%pt`（許容誤差 `±5 / ±10 / ±15%pt`）
  - 手首角度: `°`（許容誤差 `±5° / ±10° / ±15°`）
- **その他の指標**: 6軸完全一致率、文字認識＋6軸動作の同時成功率 (`joint_success_tol5 / tol10 / tol15`)、軸別 MAE、Macro-F1 (46クラス)、46×46 & 46×47（`<UNK>`列）混同行列、静的(41文字・123件) vs 動的(5文字・15件: `の・も・り・を・ん`)、平均推論時間、標準偏差・95%信頼区間。

### 3-1. 推論時間の計測範囲（モデル別の明記）
- **Rule-based**: CSV読込＋有効フレーム抽出＋幾何角度算出の1件あたり実測時間（`time.perf_counter()` 使用・MediaPipe画像推論時間は除外）。※ 以前の固定値 `1.0ms` は廃止済み。
- **SVM / Random Forest / MLP**: 前処理済み特徴ベクトルに対する `predict()` / forward 推論時間（CSV読込・スケーラーfit・学習時間は除外）。
- **CNN Scratch / ResNet18**: 前処理済み画像テンソルに対する forward 推論時間（モデル読込・学習時間は除外）。
- **VLA (Free / Constrained Decoding)**: 1件あたりの画像前処理＋`model.generate()`＋トークンデコード時間（モデルロード時間は除外）。

---

## 4. Google Colab（NVIDIA L4 GPU）での再現手順（推奨）

専用ノートブック [eval_phase1_phase2_colab.ipynb](notebooks/eval_phase1_phase2_colab.ipynb) を Colab で開いて上から実行するだけで、Phase 1・2 の全実験（ResNet18・0-shot二系統・日英グラフ含む）が完結します。

1. **ランタイム選択**: `ランタイム` → `ランタイムのタイプを変更` → **L4 GPU**
2. **Cell 1〜2**: ライブラリ・日本語フォント (`fonts-noto-cjk`) 導入、最新リポジトリ取得、`prepare_dataset.py` 実行
3. **Cell 3**: 既存の学習済み 4モデル（`vla/weights/`）を Google Drive または ZIP アップロードから配置
4. **Cell 4**: Phase 1 厳密再評価（全138件 × 4モデル ＋ 0-shot 二系統）を実行 → `vla/eval_results_phase1/`
5. **Cell 5**: Phase 2 ベースライン全比較（3シード、`224×224`、**ResNet18 含む**）を実行 → `vla/eval_results_baselines/`
6. **Cell 6〜7**: 結果表・日英グラフをプレビューし、ZIP を Google Drive 保存＆ローカルダウンロード
7. **Cell 8（任意・Priority 4）**: 数値骨格入力 VLA アブレーション (`experiment_numeric_vla.py`) を実行

---

## 5. ローカル環境での実行コマンド

### 5-1. 単体テスト（指標・無効トークン検知・95%CI・混同行列）
```bash
.venv/bin/python -m unittest discover -s vla/tests -v
```

### 5-2. Phase 1 厳密自由生成評価（既存4モデル＋0-shot二系統）
```bash
.venv/bin/python vla/vla-scripts/evaluate_fewshot.py \
  --out_dir vla/eval_results_phase1 \
  --eval_zero_shot \
  --adapters \
    1-shot:vla/weights/Qwen2.5-VL-3B-Instruct+uhand_jsl+1shot+r16 \
    3-shot:vla/weights/Qwen2.5-VL-3B-Instruct+uhand_jsl+3shot+r16 \
    5-shot:vla/weights/Qwen2.5-VL-3B-Instruct+uhand_jsl+5shot+r16 \
    all:vla/weights/Qwen2.5-VL-3B-Instruct+uhand_jsl+all+r16
```
*(スモークテスト時は `--max_samples 5 --out_dir /tmp/smoke_vla_phase1` を付与)*

### 5-3. Phase 2 ベースライン全比較（3シード）
```bash
.venv/bin/python vla/vla-scripts/evaluate_baselines.py \
  --out_dir vla/eval_results_baselines \
  --seeds 42 123 456 \
  --cnn_img_size 224 \
  --vla_summary_csv vla/eval_results_phase1/summary_vla_phase1.csv
```

### 5-4. （任意・Priority 4）数値骨格入力 VLA アブレーション
```bash
# 画像なし・3D骨格数値テキストのみ
python vla/vla-scripts/experiment_numeric_vla.py --input_mode numeric_only --shots_per_class 1 --max_steps 180
# 骨格画像＋3D骨格数値テキストの併用
python vla/vla-scripts/experiment_numeric_vla.py --input_mode image_plus_numeric --shots_per_class 1 --max_steps 180
```

---

## 6. 主な出力ファイル（すべて日本語版 `_ja.png`・英語版 `_en.png` の両方を出力）

### `vla/eval_results_phase1/`
- `summary_vla_phase1.csv` / `summary_vla_phase1.json` — 条件別サマリー（overall & valid_only, 95%CI, 0-shot二系統）
- `samples/samples_vla_<cond>.csv` / `.json` — 全138件のサンプル別予測・誤差・トークンID・無効理由
- `confusion_matrices/cm_46x46_<cond>.csv`, `cm_46x47_<cond>.csv` および日英 PNG
- `fewshot_vla_detailed_summary_{ja,en}.png` — 4パネル詳細比較（正答率/Macro-F1・6軸成功率・指MAE・無効出力内訳）
- `per_axis_error_vla_{ja,en}.png` — 軸別 MAE（5本指 `%pt` と 手首 `°` 分離）
- `static_vs_dynamic_vla_{ja,en}.png` — 静的 vs 動的指文字比較
- `training_curves_{ja,en}.png`, `curve_<cond>_{ja,en}.png` — 学習時推移（Teacher Forcing）
- `run_metadata.json` — Git コミット・ライブラリ版・データ SHA-256・正規化統計・生成設定

### `vla/eval_results_baselines/`
- `baselines_summary_aggregated.csv` / `.json` — 複数シード集計（平均・SD・95%CI・入力モダリティ明記）
- `baselines_per_seed.csv` — シード別全実行ログ
- `samples/samples_<model>_<cond>.csv` / `.json` — サンプル単位予測
- `confusion_matrices/` — SVM / ResNet18 の 46×46・46×47 混同行列（CSV & 日英 PNG）
- `model_comparison_by_shot_{ja,en}.png` — Shot別モデル間比較（入力モダリティ凡例・エラーバー・Rule-based参照線・VLA重畳）
- `per_axis_error_baselines_{ja,en}.png` — ベースライン軸別誤差
- `run_metadata.json` — 再現性メタデータ

---

## 7. Step 3 以降のロードマップ（Phase 1・2 確定後に移行）

1. **Priority 4**: 数値骨格入力 VLA (`experiment_numeric_vla.py`) により、画像化の情報損失を切り分け
2. **Priority 5**: 教師アクションの固定対応表（70%）依存を排し、実測100%＋物理レンジ正規化で再検証
3. **Priority 6**: 未学習10文字への少数転移学習（36文字事前学習 → 未知10文字 1/3/5-shot）
4. **Priority 7**: 被験者（人物）単位のデータ分割によるクロスサブジェクト汎化評価
5. **Priority 8**: 異種ロボット間（uHand 6軸 ↔ 別ハンド／別DOF）の動作知識転移
