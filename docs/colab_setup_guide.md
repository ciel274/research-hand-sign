# Google Colab での VLA 学習メモ

コードは GitHub、重いデータや学習済みモデルは Google Drive（または GitHub に push した JSONL）で管理します。

---

## 1. ローカル側での準備

1. Web画面（`http://localhost:8000`）の「学習・データ出力」タブで以下を実行
   - **前処理を実行**
   - **ポーズ分類を作成 (K-Means)**
   - **JSONL出力**（`data/processed/vla_discrete_64.jsonl` と `vla_continuous.jsonl` が作られます）
2. GitHub に送る場合：
   ```bash
   git add data/processed/
   git commit -m "update vla dataset"
   git push origin main
   ```

---

## 2. Colab での実行手順

`src/learning/VLA_LoRA_Notebook.ipynb` を Colab で開いて上から順に実行します。

### 事前準備（GitHub トークン）
- Colab 左メニューの鍵アイコン（Secrets）に `GITHUB_TOKEN` という名前で GitHub の Personal Access Token を入れておくとスムーズです。

### 比較できる実験（5番目のセル `Experiment_Type`）

| 設定値 | 比べる内容 |
| :--- | :--- |
| `compare_data_format` | 連続座標（そのままの数値） vs 離散トークン（`<pose_12>` のような番号） |
| `compare_lora_rank` | LoRA のランク `r=8` vs `r=32` |
| `compare_prompt_style` | 指示文が記号（`ClassID_01`） vs 日本語文（「あ」を手話で表現してください） |

6番目のセルを実行すると、2つの条件の Loss 推移を比較したグラフ（`vla_comparison_*.png`）が出力されます。

---

## 3. Google Drive でデータを共有する場合（任意）

Google Drive に `research-hand-sign-shared/data` と `weights` を置いてリンクする場合は、Colab 上で以下を実行します。

```python
from google.colab import drive
drive.mount('/content/drive')

SHARED_DRIVE_DIR = "/content/drive/MyDrive/research-hand-sign-shared"
!rm -rf data && ln -s {SHARED_DRIVE_DIR}/data data
!rm -rf src/learning/weights && ln -s {SHARED_DRIVE_DIR}/weights src/learning/weights
```
