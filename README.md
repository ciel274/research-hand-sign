# 手話認識 & VLA 実験リポジトリ

カメラ（MediaPipe）で手話の手の動きを録画・認識し、少ないデータ（1動作 5〜10回）で VLA（Vision-Language-Action）モデルやロボットハンド（uHand）に手話動作を覚えさせるためのプログラムです。

---

## やりたいこと（研究の目的）

従来の手話研究は「カメラで手話を読み取るモデル」と「手話を表現する（アバターやロボットを動かす）モデル」が別々に作られることが多いです。
このプロジェクトでは、以下の流れを1つにつなげることを目指しています。

1. **人間の手話をカメラで読み取る**（MediaPipe + SVM でリアルタイム認識）
2. **少ないお手本データから手話の動きを学習する**（正規化 + ポーズのトークン化 + OpenVLA の LoRA 学習）
3. **学習した手話の動きを 3D ビューアやロボットハンド（uHand）で再現する**

---

## セットアップ & 起動

```bash
# 仮想環境の作成・有効化（初回のみ）
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# ツール（Web画面）の起動
source .venv/bin/activate
python src/ui/dashboard.py
```

起動したらブラウザで **http://localhost:8000** を開きます。

---

## 普段のつかいかた

### 1. 手話データの録画
1. 右側のパネルで **「五十音（指文字）」** または **「単語（両手）」** を選ぶ
2. 録画したい文字をクリック（左にお手本イラストが出ます。「動」マーク付きは動かす手話）
3. カメラに手を出して **`Space` キー** で録画開始 → もう一度 **`Space` キー** で停止・保存
   - 失敗したときは **`D` キー** で直前の録画をすぐ消せます
   - 1つの文字につき **5〜10回** ほど録画するのが目安です

### 2. モデルの更新（手話認識に反映）
- 画面右上の **「モデルを更新」** ボタンを押すだけでOKです
- 自動で「動いていない無駄フレームの削除 → 座標の正規化 → SVM再学習 → モデル再読み込み」が走り、すぐ左下のリアルタイム認識に反映されます

### 3. VLA 学習用データの書き出し（Colab用）
「学習・データ出力」タブの下部にある **「VLA用データ出力」** で以下を実行します。
1. **ポーズ分類を作成 (K-Means)**：手の形を K 個（標準 64 個）のポーズ番号 `<pose_0>`〜`<pose_63>` に変換する辞書を作る
2. **JSONL出力**：Colab（OpenVLA）で読み込める形式（`data/processed/vla_discrete_64.jsonl` など）を書き出す

Colab での学習手順は [docs/colab_setup_guide.md](docs/colab_setup_guide.md) にまとめています。

---

## 3Dビューアと uHand（ロボットハンド）連携

### 3Dで録画データや生成モーションを見る
Web画面右上の「3D表示」、またはターミナルから起動できます。

```bash
python src/viewer/hand_viewer.py
python src/viewer/hand_viewer.py data/raw/hiragana/sign_language_a_1.csv
```
- `Space`: 再生/停止、`← / →`: コマ送り、`T`: 人差し指の軌跡表示、ドラッグで視点回転

### uHand（ロボットハンド）とつなげる仕組み
`src/viewer/bridge_vla.py` が「MediaPipe / VLA の手の座標」と「uHand のサーボ制御信号」をつなぐ変換ブリッジになっています。

```text
[MediaPipe / VLA出力 (21点の3D座標)]
   ↓ compute_finger_flexion_angles()
[親指〜小指の曲がり角度 (0°〜180°)]
   ↓ generate_uhand_command()
[uHand シリアルコマンド (例: #001P1500#002P1800...T0100!)]
   ↓ USBシリアル通信 (pyserial)
[uHand 実機が同じ指の形・手話動作を再現]
```

コマンド出力のテスト：
```bash
# JSONLデータから uHand 用の制御コマンド列を生成して確認
python src/viewer/bridge_vla.py --jsonl data/processed/vla_discrete_64.jsonl --index 0 --uhand --preview
```

---

## フォルダ構成メモ

```text
research-hand-sign/
├── data/
│   ├── raw/                  録画した生CSV（hiragana/, words/）※Git管理外
│   ├── processed/            正規化済みCSV・VLA学習用JSONL
│   └── custom_words.json     追加した単語リスト
├── docs/                     Colab手順・設計メモ
└── src/
    ├── ui/dashboard.py       Web画面・カメラ推論サーバー（FastAPI）
    ├── learning/
    │   ├── preprocess.py     不要フレーム削除・正規化・動き特徴量の計算
    │   ├── model.py          SVM / MLP モデル定義
    │   ├── train.py          学習・精度評価
    │   ├── quantizer.py      手の形をポーズ番号（トークン）に変換
    │   ├── vla_dataset.py    VLA用 JSONL の書き出し
    │   └── weights/          学習済みモデル（※Git管理外）
    └── viewer/
        ├── hand_viewer.py    3D骨格ビューア
        └── bridge_vla.py     VLA / 座標データ → uHand 制御コマンド変換
```
