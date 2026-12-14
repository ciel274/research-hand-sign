# 本家 OpenVLA (`openvla/openvla`) と本研究 uHand 手話 VLA の差分一覧

本研究の `vla/` ディレクトリは、**本家 OpenVLA（Kim et al., CoRL 2024）と同じファイル構造・クラス名・メソッド名・Action Token 化アルゴリズム**を踏襲したうえで、日本語の手話認識・返答および 5本指ロボットハンド（uHand）向けに最小限の拡張を行ったものです。

コード内では、本家から変更した箇所に `# [MODIFIED from OpenVLA]` コメントを付けています。

---

## 1. ファイル構造・命名の対応表

| 本家 OpenVLA (`openvla/openvla`) | 本研究 (`vla/`) | 変更の有無 | 内容 |
|---|---|---|---|
| `prismatic/vla/action_tokenizer.py` (`ActionTokenizer`) | [action_tokenizer.py](prismatic/vla/action_tokenizer.py) | ほぼ同一（小改修） | 256ビン離散化・語彙末尾256トークン割当。`__call__`, `decode_token_ids_to_actions`, `vocab_size` は本家と完全同一。Qwen2.5-VL トークナイザ互換処理を追加 |
| `dataset_statistics.json` (`norm_stats[unnorm_key]`) | [materialization.py](prismatic/vla/materialization.py) | 同一仕組み＋物理レンジ追加 | `unnorm_key="uhand_jsl"` に対応。`q01`/`q99` に加え、uHandサーボの物理レンジ `[0..100% ×5, 20..160°]` を併記 |
| `prismatic/vla/datasets/datasets.py` / `PaddedCollatorForActionPrediction` | [sign_vla_dataset.py](prismatic/vla/datasets/sign_vla_dataset.py) | データ形式を変更 | RLDS (TFRecord) の代わりに JSONL + PNG（自作手話データ）を読み込む。`shots_per_class` による 1/3/5-shot 切替を追加 |
| `OpenVLAForActionPrediction.predict_action()` | [modeling_uhand_vla.py](modeling_uhand_vla.py) | ベースVLM差替＋拡張 | 本家互換の `predict_action(image, instruction, unnorm_key="uhand_jsl")` を提供。さらに双方向出力用の `predict_sign_dialogue_and_action()` と省メモリ用 `unload()` を追加 |
| `vla-scripts/finetune.py` (`FinetuneConfig`, `finetune`) | [finetune.py](vla-scripts/finetune.py) | デバイス両対応＋同指標 | `FinetuneConfig` の設定名・LoRA 学習・`action_accuracy` / `action_l1_loss` 計測を本家と統一。Colab Pro (CUDA) と Mac (MPS) の両方で自動切替して動く |
| *(本研究の追加)* | [prepare_dataset.py](vla-scripts/prepare_dataset.py) | 新規追加 | 既存1,150件の手話CSV＋手本画像から、骨格画像(224×224)＋JSONL＋`dataset_statistics.json` を自動生成 |
| *(本研究の追加)* | [evaluate_fewshot.py](vla-scripts/evaluate_fewshot.py) | 新規追加 | 0-shot / 1-shot / 3-shot / 5-shot の比較評価（認識率・`action_accuracy`・`action_l1_loss`・uHand誤差％）と論文用グラフを自動出力 |

---

## 2. アーキテクチャ上の主な変更点（論文・発表用の説明ポイント）

| 項目 | 本家 OpenVLA | 本研究（uHand 手話 VLA） | 変更理由 |
|---|---|---|---|
| **ベース VLM** | Prismatic-7B (SigLIP + DINOv2 + Llama-2) | **Qwen2.5-VL-3B-Instruct**（設定1行で 7B にも切替可） | 日本語の手話認識・返答に対応させつつ、研究室のノートPC（Mac 24GB）や Colab 1枚でも LoRA 学習・推論できるようにするため |
| **ロボット行動次元 (`action_dim`)** | 7次元ロボットアーム `[x, y, z, roll, pitch, yaw, gripper]` | **6次元 uHand `[親指, 人差し指, 中指, 薬指, 小指, 手首]`** | 対象ハードウェアが5本指ロボットハンド（uHand）であるため |
| **離散化 (`ActionTokenizer`)** | 256 bins / 語彙末尾256トークン | **変更なし（完全同一）** | OpenVLA / RT-2 のコア手法であるアクショントークン化をそのまま検証するため |
| **出力モード** | 単方向 Action 出力のみ（7トークン） | **`action_only`（本家互換）** と **`bidirectional`（手話文字＋6トークン同時出力）** の切替 | 研究テーマである「視覚認識（Vision）→ 言語理解（Language）→ 手話動作（Action）」の双方向統合を実証するため |
| **学習環境** | NVIDIA A100 × 8（DDP） | **単一GPU（Mac Apple Silicon MPS / Colab Pro L4・A100）＋ LoRA / QLoRA** | 小規模データ（46〜230件）＋低コスト環境での追加学習効率（Few-shot PEFT）を検証するため |
