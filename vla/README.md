# vla/ フォルダの使い方（OpenVLA 互換）

このフォルダは **本家 OpenVLA (`openvla/openvla`) と同じ配置・命名** にしてあるため階層が分かれていますが、普段メンバーが実行するのは下の **2本だけ** です。

- **Colab Pro で回すとき**: [notebooks/train_uhand_vla_colab.ipynb](notebooks/train_uhand_vla_colab.ipynb) を上から実行するだけ
- **Mac ローカル（M5 / Apple Silicon）で回すとき**:
  ```bash
  .venv/bin/pip install -r vla/requirements_vla.txt
  .venv/bin/python vla/vla-scripts/finetune.py --shots_per_class 3 --max_steps 120
  ```
- **本家 OpenVLA から変えた場所を見るとき**: [OPENVLA_DIFF.md](OPENVLA_DIFF.md) を見るだけ

### 中身のメモ（普段いじらなくてOK）
- `prismatic/vla/action_tokenizer.py` — 連続の指角度を 256 段階のトークンへ変換（本家 OpenVLA と同じ）
- `prismatic/vla/materialization.py` — `dataset_statistics.json` による正規化・逆正規化
- `prismatic/vla/datasets/sign_vla_dataset.py` — 手話画像＋日本語指示＋uHand 6軸のデータ読込
- `modeling_uhand_vla.py` — `predict_action()` 推論ラッパー（`dashboard.py` からも呼ばれる）
- `vla-scripts/prepare_dataset.py` — 既存1,150件のCSVから学習用画像＋JSONLを生成
- `vla-scripts/finetune.py` — LoRA 学習（Mac MPS / Colab CUDA 両対応）
- `vla-scripts/evaluate_fewshot.py` — 0-shot / 1-shot / 3-shot / 5-shot 比較とグラフ出力
