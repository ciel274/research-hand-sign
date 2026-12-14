# 手話対話 ＆ uHand VLA リポジトリ

カメラで手話（五十音指文字）を読み取り、ローカルLLM（Ollama）や OpenVLA 互換の VLA モデルで返答・動作を作ってロボットハンド（uHand）を動かすプロジェクトです。

---

## 1. まず起動する（いちばん簡単な方法）

初回だけ仮想環境を作ってライブラリを入れます：
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2回目以降は **ダブルクリック** で起動できます：
- **Mac**: `start_mac.command` をダブルクリック（Ollama起動 → サーバー起動 → ブラウザ自動表示）
- **Windows**: `start_windows.bat` をダブルクリック

ブラウザで **http://localhost:8000** が開けばOKです。

---

## 2. メンバーが普段さわるのは、実質この4つだけ

ファイルが増えていますが、**日常の開発や実験で触るのは基本ここだけ**です。

| やりたいこと | 見るファイル |
|---|---|
| Web画面の見た目・ボタン・字幕を変える | `src/ui/templates/index.html` |
| カメラ・手話認識・uHand送信の動作を変える | `src/ui/dashboard.py` |
| ローカルLLM（Ollama）の返答・五十音変換を変える | `src/learning/ollama_dialogue.py` |
| uHand（Arduino）側の動き・LED・Wi-Fiを変える | `arduino/uhand_receiver/uhand_receiver.ino` |

---

## 3. OpenVLA 互換 LoRA 実験を回すとき（Colab Pro / Mac）

VLA 本体のコードは、本家 OpenVLA と同じ構造で `vla/` フォルダに隔離してあります（普段の画面操作には影響しません）。

- **本家 OpenVLA との違いを見る**: [vla/OPENVLA_DIFF.md](vla/OPENVLA_DIFF.md)
- **Colab Pro で 0/1/3/5-shot 学習＆グラフ出力する**: [vla/notebooks/train_uhand_vla_colab.ipynb](vla/notebooks/train_uhand_vla_colab.ipynb) を開いて上から実行するだけ
- **学習した LoRA を Mac で使う**: Colab から落ちた LoRA フォルダ（約30〜60MB）を `vla/weights/` に置くと、Web画面の「学習・精度」タブから推論できます（普段は RAM を使いません）

---

## 4. 全体のフォルダマップ（迷ったとき用）

```text
research-hand-sign/
├── start_mac.command / start_windows.bat   # ダブルクリック起動スクリプト
├── README.md                               # このメモ
│
├── src/                                    # 【普段使うアプリ本体】
│   ├── ui/                                 # Web画面 (dashboard.py / templates/index.html)
│   ├── learning/                           # 手話認識(SVM)・前処理・Ollama対話
│   ├── viewer/                             # 3D骨格ビューア (hand_viewer.py) & uHand変換 (bridge_vla.py)
│   └── perception/                         # 単体カメラ確認用の補助スクリプト（普段触らなくてOK）
│
├── vla/                                    # 【OpenVLA 互換の VLA 研究用】（詳細は vla/README.md）
│   ├── OPENVLA_DIFF.md                     # 本家 OpenVLA からの変更点まとめ
│   ├── notebooks/                          # Colab Pro 実行ノートブック
│   ├── prismatic/vla/                      # ActionTokenizer・正規化・Dataset（本家互換階層）
│   └── vla-scripts/                        # データ生成・LoRA学習・少数データ評価
│
├── arduino/uhand_receiver/                 # 【ロボット実機用】uHand に書き込む .ino
├── data/                                   # 録画CSV・処理済みデータ（大きい出力はGit管理外）
└── docs/                                   # 実験結果グラフ・設計メモ
```

### 普段の操作メモ（Web画面）
- **対話・ロボットタブ（初期画面）**: カメラ手話またはテキスト入力 → Enter でローカルLLMが返答し、上部字幕＋右下ハンド＋uHand実機が五十音で動きます
- **データ収集タブ**: 文字を選んで `Space` で録画開始/停止、`D` で直前取消 → 「モデルを更新」で即反映
- **学習・精度タブ**: 1回/2回/3回の精度比較表、OpenVLA互換データセット生成・VLA推論（RAMアンロード付き）
- **接続・設定タブ**: Ollamaモデル切替、uHand IP/モード設定、カメラ切替、認識感度スライダー
