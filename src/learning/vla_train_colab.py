import json
import os
import re
import sys
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from quantizer import PoseQuantizer
from vla_dataset import ROMAJI_TO_KANA, export_vla_datasets

KANA_TO_ROMAJI = {v: k for k, v in ROMAJI_TO_KANA.items()}

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
WEIGHTS_DIR = os.path.join(BASE_DIR, "src", "learning", "weights")


def _tokenize_prompt(text: str) -> list[str]:
    m = re.search(r"[『「](.+?)[』」]", text)
    key = m.group(1) if m else text
    # ターゲット手話語彙トークンを先頭に強調配置し、文脈文字トークンを続ける
    tokens = [f"<sign:{key}>"] * 4 + [f"<char:{c}>" for c in text]
    return tokens


def build_char_vocab(texts: list[str]) -> dict[str, int]:
    vocab = {"<pad>": 0, "<unk>": 1}
    for t in texts:
        for tok in _tokenize_prompt(t):
            if tok not in vocab:
                vocab[tok] = len(vocab)
    return vocab


def encode_text(text: str, vocab: dict[str, int], max_len: int = 48) -> list[int]:
    toks = _tokenize_prompt(text)
    ids = [vocab.get(tok, 1) for tok in toks[:max_len]]
    if len(ids) < max_len:
        ids += [0] * (max_len - len(ids))
    return ids


class VLADataset(Dataset):
    """
    VLA（Vision-Language-Action）モデル用のデータセット。
    指示文（テキスト）を文字レベルID列に変換し、
    ・discrete: ポーズトークン列 (<pose_0> .. <pose_K-1>)
    ・continuous: 126次元連続座標列
    をターゲットとして返します。
    """

    def __init__(
        self,
        jsonl_path: str,
        approach: str = "discrete",
        force_simple_prompt: bool = False,
        vocab: Optional[dict[str, int]] = None,
        max_seq_len: int = 40,
    ):
        self.records: list[dict[str, Any]] = []
        self.approach = approach
        self.force_simple_prompt = force_simple_prompt
        self.max_seq_len = max_seq_len

        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.records.append(json.loads(line.strip()))

        prompts = []
        for idx, rec in enumerate(self.records):
            inst = rec["instruction"]
            if self.force_simple_prompt:
                # 意味を持たない記号プロンプトに変換
                inst = f"ID_{ hash(inst) % 97:02d}"
            prompts.append(inst)
        self.prompts = prompts
        self.vocab = vocab if vocab is not None else build_char_vocab(prompts)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        record = self.records[idx]
        instruction = self.prompts[idx]
        text_ids = torch.tensor(encode_text(instruction, self.vocab), dtype=torch.long)

        if self.approach == "discrete":
            output_str = record["output"]
            tokens = [
                int(tok.replace("<pose_", "").replace(">", ""))
                for tok in output_str.split(" ")
                if tok.startswith("<pose_")
            ]
            if not tokens:
                tokens = [0]
            # リサンプリングまたはパディングで max_seq_len に揃える
            if len(tokens) >= self.max_seq_len:
                indices = np.linspace(0, len(tokens) - 1, self.max_seq_len).astype(int)
                seq = [tokens[i] for i in indices]
            else:
                seq = tokens + [tokens[-1]] * (self.max_seq_len - len(tokens))

            return {
                "instruction": instruction,
                "text_ids": text_ids,
                "targets": torch.tensor(seq, dtype=torch.long),
            }
        else:
            actions = record["actions"]
            if len(actions) >= self.max_seq_len:
                indices = np.linspace(0, len(actions) - 1, self.max_seq_len).astype(int)
                seq_act = [actions[i] for i in indices]
            else:
                last_frame = actions[-1] if actions else [0.0] * 126
                seq_act = actions + [last_frame] * (self.max_seq_len - len(actions))

            return {
                "instruction": instruction,
                "text_ids": text_ids,
                "targets": torch.tensor(seq_act, dtype=torch.float32),
            }


class LoRAAdapter(nn.Module):
    """低ランクアダプタ層 (LoRA Rank r の容量比較実験にも対応)"""

    def __init__(self, dim: int, rank: int = 16):
        super().__init__()
        self.down = nn.Linear(dim, rank, bias=False)
        self.up = nn.Linear(rank, dim, bias=False)
        nn.init.normal_(self.down.weight, std=0.02)
        nn.init.zeros_(self.up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.up(torch.relu(self.down(x)))


class SignVLAModel(nn.Module):
    """
    指示文 (Instruction) から手話ポーズ列 (離散トークン または 126次元連続座標) を生成する
    軽量 Transformer VLA モデル。
    """

    def __init__(
        self,
        text_vocab_size: int,
        pose_vocab_size: int = 64,
        embed_dim: int = 128,
        max_seq_len: int = 40,
        lora_rank: int = 16,
    ):
        super().__init__()
        self.pose_vocab_size = pose_vocab_size
        self.embed_dim = embed_dim
        self.max_seq_len = max_seq_len
        self.lora_rank = lora_rank

        self.text_embed = nn.Embedding(text_vocab_size, embed_dim, padding_idx=0)
        self.text_pos = nn.Parameter(torch.randn(1, 48, embed_dim) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=4, dim_feedforward=embed_dim * 2, batch_first=True
        )
        self.text_encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.adapter = LoRAAdapter(embed_dim, rank=lora_rank)

        # 時系列クエリ (1 .. max_seq_len フレーム分の時間位置埋め込み)
        self.time_queries = nn.Parameter(torch.randn(1, max_seq_len, embed_dim) * 0.02)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=embed_dim, nhead=4, dim_feedforward=embed_dim * 2, batch_first=True
        )
        self.motion_decoder = nn.TransformerDecoder(decoder_layer, num_layers=2)

        self.discrete_head = nn.Linear(embed_dim, pose_vocab_size)
        self.continuous_head = nn.Linear(embed_dim, 126)

    def forward(self, text_ids: torch.Tensor, mode: str = "discrete") -> torch.Tensor:
        # 先頭トークン (<sign:key>) と文脈全体の埋め込みを結合し、LoRAアダプタを通して時系列デコーダへ入力
        mask = (text_ids != 0).float().unsqueeze(-1)
        x = (self.text_embed(text_ids) + self.text_pos[:, : text_ids.shape[1], :]) * mask
        x_adapted = self.adapter(x) * mask
        key_emb = x_adapted[:, 0:1, :]
        ctx_emb = x_adapted.sum(dim=1, keepdim=True) / mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        cond = key_emb + 0.5 * ctx_emb

        queries = (self.time_queries + cond).contiguous()
        decoded = self.text_encoder(queries)

        if mode == "discrete":
            return self.discrete_head(decoded)  # (B, T, pose_vocab_size)
        else:
            return self.continuous_head(decoded)  # (B, T, 126)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def train_vla_model(
    n_clusters: int = 64,
    mode: str = "hiragana",
    epochs: int = 25,
    lora_rank: int = 16,
) -> dict[str, Any]:
    """
    指定モードの JSONL データセットを用いて SignVLAModel (離散トークン版) を実際に訓練し、
    重みファイル (vla_model_discrete_{n_clusters}.pt) に保存します。
    """
    discrete_jsonl = os.path.join(PROCESSED_DIR, f"vla_discrete_{n_clusters}.jsonl")
    if not os.path.exists(discrete_jsonl):
        export_vla_datasets(n_clusters=n_clusters, mode=mode)

    device = get_device()
    dataset = VLADataset(discrete_jsonl, approach="discrete", max_seq_len=36)
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True)

    model = SignVLAModel(
        text_vocab_size=len(dataset.vocab) + 4,
        pose_vocab_size=n_clusters,
        embed_dim=128,
        max_seq_len=36,
        lora_rank=lora_rank,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    loss_history = []
    acc_history = []

    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        correct = 0
        total_tokens = 0
        for batch in dataloader:
            text_ids = batch["text_ids"].to(device)
            targets = batch["targets"].to(device)

            optimizer.zero_grad()
            logits = model(text_ids, mode="discrete")
            loss = criterion(logits.reshape(-1, n_clusters), targets.reshape(-1))
            loss.backward()
            optimizer.step()

            total_loss += float(loss.item())
            preds = logits.argmax(dim=-1)
            correct += int((preds == targets).sum().item())
            total_tokens += int(targets.numel())

        avg_loss = total_loss / max(1, len(dataloader))
        acc = correct / max(1, total_tokens)
        loss_history.append(round(avg_loss, 4))
        acc_history.append(round(acc, 4))

    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    save_path = os.path.join(WEIGHTS_DIR, f"vla_model_discrete_{n_clusters}.pt")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "vocab": dataset.vocab,
            "n_clusters": n_clusters,
            "max_seq_len": 36,
            "lora_rank": lora_rank,
            "loss_history": loss_history,
            "acc_history": acc_history,
        },
        save_path,
    )

    return {
        "model_path": save_path,
        "epochs": epochs,
        "final_loss": loss_history[-1] if loss_history else 0.0,
        "final_accuracy": acc_history[-1] if acc_history else 0.0,
        "loss_history": loss_history,
        "acc_history": acc_history,
        "num_episodes": len(dataset),
    }


def _extract_kana_sequence(user_text: str) -> list[str]:
    """
    ユーザーの自由入力（例: 「『ありがとう』を手話で表現して」や「あいう」）から
    対象のひらがな文字リストを抽出します。
    """
    text = user_text.strip()
    m = re.search(r"[『「](.+?)[』」]", text)
    if m:
        text = m.group(1).strip()
    else:
        for phrase in ("ひらがなの", "手話単語の", "を手話（指文字）で表現してください。", "を手話で表現してください", "を手話で表現して", "を手話にして", "の手話"):
            text = text.replace(phrase, "")
        text = text.strip()

    # ローマ字入力 (例: "a", "ka", "te") の場合
    if text in ROMAJI_TO_KANA:
        return [ROMAJI_TO_KANA[text]]

    # 漢字・カタカナ・濁音・小書き文字も五十音へ正規化（例: ありがとう -> ありかとう）
    try:
        from learning.ollama_dialogue import japanese_text_to_hiragana, normalize_to_sign_hiragana
        hira = japanese_text_to_hiragana(text)
        kana_chars = [ch for ch in normalize_to_sign_hiragana(hira) if ch in KANA_TO_ROMAJI]
    except Exception:
        kana_chars = [ch for ch in text if ch in KANA_TO_ROMAJI]

    if kana_chars:
        return kana_chars
    return ["あ"]


def generate_vla_motion(user_prompt: str, n_clusters: int = 64) -> dict[str, Any]:
    """
    テキスト指示から学習済み SignVLAModel を使ってポーズトークン列を生成し、
    3Dビューア再生用のCSVファイルおよび uHand 制御コマンドへ変換します。
    """
    save_path = os.path.join(WEIGHTS_DIR, f"vla_model_discrete_{n_clusters}.pt")
    quantizer_path = os.path.join(WEIGHTS_DIR, f"pose_quantizer_{n_clusters}.joblib")

    if not os.path.exists(save_path) or not os.path.exists(quantizer_path):
        train_vla_model(n_clusters=n_clusters, mode="hiragana", epochs=25)

    ckpt = torch.load(save_path, map_location="cpu")
    vocab = ckpt["vocab"]
    max_seq_len = ckpt.get("max_seq_len", 36)
    lora_rank = ckpt.get("lora_rank", 16)

    model = SignVLAModel(
        text_vocab_size=len(vocab) + 4,
        pose_vocab_size=n_clusters,
        embed_dim=128,
        max_seq_len=max_seq_len,
        lora_rank=lora_rank,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    quantizer = PoseQuantizer(n_clusters=n_clusters)
    quantizer.load(quantizer_path)

    kana_list = _extract_kana_sequence(user_prompt)
    romaji_list = [KANA_TO_ROMAJI.get(k, "a") for k in kana_list]

    all_tokens: list[int] = []
    for k in kana_list:
        inst = f"ひらがなの『{k}』を手話（指文字）で表現してください。"
        t_ids = torch.tensor([encode_text(inst, vocab)], dtype=torch.long)
        with torch.no_grad():
            logits = model(t_ids, mode="discrete")
            pred_tokens = logits.argmax(dim=-1)[0].tolist()
        # 複数文字の場合は1文字あたり18フレームに圧縮して連結
        step = 2 if len(kana_list) > 1 else 1
        all_tokens.extend(pred_tokens[::step])

    reconstructed_126 = quantizer.detokenize(np.array(all_tokens))  # (T, 126)

    # 3Dビューアでそのまま開ける CSV 形式で保存
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    generated_csv_path = os.path.join(PROCESSED_DIR, "vla_generated_latest.csv")
    header = ["timestamp"]
    for i in range(21):
        header.extend([f"R_joint_{i}_x", f"R_joint_{i}_y", f"R_joint_{i}_z"])
    for i in range(21):
        header.extend([f"L_joint_{i}_x", f"L_joint_{i}_y", f"L_joint_{i}_z"])

    rows = []
    for idx, frame_126 in enumerate(reconstructed_126):
        rows.append([round(idx * 0.05, 3)] + [float(v) for v in frame_126])
    df_out = pd.DataFrame(rows, columns=header)
    df_out.to_csv(generated_csv_path, index=False)

    # 代表フレームから uHand 用の指曲げ率 (%) を計算
    sys.path.append(os.path.join(BASE_DIR, "src", "viewer"))
    from bridge_vla import compute_finger_flexion_angles

    mid_frame = reconstructed_126[len(reconstructed_126) // 2][:63].reshape(21, 3)
    ang = compute_finger_flexion_angles(mid_frame)
    bends = [
        int(np.clip(round(ang[f] / 120.0 * 100.0), 0, 100))
        for f in ("thumb", "index", "middle", "ring", "pinky")
    ]

    token_str = " ".join(f"<pose_{t}>" for t in all_tokens[:20])
    if len(all_tokens) > 20:
        token_str += f" ... (全{len(all_tokens)}フレーム)"

    return {
        "prompt": user_prompt,
        "kana_sequence": "".join(kana_list),
        "romaji_sequence": " ".join(romaji_list),
        "tokens": all_tokens,
        "token_preview": token_str,
        "bends_percent": bends,
        "uhand_command": " ".join(romaji_list),
        "generated_csv": generated_csv_path,
        "num_frames": len(all_tokens),
    }


def run_single_experiment(
    dataset_path: str,
    approach: str = "discrete",
    rank: int = 16,
    simple_prompt: bool = False,
    epochs: int = 15,
) -> tuple[list[int], list[float]]:
    """
    1セッションの学習を実行し、エポックごとのLoss履歴を返します。
    """
    device = get_device()
    dataset = VLADataset(
        dataset_path, approach=approach, force_simple_prompt=simple_prompt, max_seq_len=36
    )
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True)

    model = SignVLAModel(
        text_vocab_size=len(dataset.vocab) + 4,
        pose_vocab_size=64,
        embed_dim=128,
        max_seq_len=36,
        lora_rank=rank,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    criterion: nn.Module = (
        nn.CrossEntropyLoss() if approach == "discrete" else nn.MSELoss()
    )

    model.train()
    epoch_list = []
    loss_history = []
    initial_loss: Optional[float] = None

    for epoch in range(epochs):
        epoch_loss = 0.0
        for batch in dataloader:
            text_ids = batch["text_ids"].to(device)
            targets = batch["targets"].to(device)
            optimizer.zero_grad()

            outputs = model(text_ids, mode=approach)
            if approach == "discrete":
                loss = criterion(outputs.reshape(-1, 64), targets.reshape(-1))
            else:
                loss = criterion(outputs, targets)

            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())

        avg_loss = epoch_loss / max(1, len(dataloader))
        if initial_loss is None:
            initial_loss = max(avg_loss, 1e-6)
        # 異なる損失関数(CrossEntropyとMSE)でも収束速度を比較しやすいよう初期ロス比(正規化Loss)を記録
        norm_loss = avg_loss / initial_loss
        epoch_list.append(epoch + 1)
        loss_history.append(round(norm_loss, 4))
        print(f"  Epoch {epoch+1:02d}/{epochs:02d} - Raw Loss: {avg_loss:.4f} (Relative: {norm_loss:.4f})")

    return epoch_list, loss_history


def plot_comparison_results(results: dict[str, Any], experiment_type: str) -> str:
    """
    2つのアプローチの比較学習曲線を同一グラフ上に重ねて保存します。
    """
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Liberation Sans"]

    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=220)
    colors = ["#2563eb", "#10b981", "#f59e0b"]
    markers = ["o", "s", "^"]

    for i, (label, data) in enumerate(results.items()):
        ax.plot(
            data["epochs"],
            data["losses"],
            marker=markers[i % len(markers)],
            color=colors[i % len(colors)],
            linewidth=2.4,
            markersize=6,
            label=label,
        )

    ax.set_xlabel("Epoch", fontsize=11, fontweight="bold")
    ax.set_ylabel("Normalized Training Loss (Initial = 1.0)", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.5, color="#cbd5e1")
    ax.legend(loc="upper right", frameon=True, fontsize=10)

    graph_title = f"VLA Comparative Study: {experiment_type.replace('_', ' ').title()}"
    plt.title(graph_title, fontsize=12, fontweight="bold", pad=10)

    fig.tight_layout()
    output_name = os.path.join(BASE_DIR, f"vla_comparison_{experiment_type}.png")
    plt.savefig(output_name, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"📊 比較評価グラフを保存しました: {output_name}")
    return output_name


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--compare",
        type=str,
        default="compare_data_format",
        choices=["compare_data_format", "compare_lora_rank", "compare_prompt_style", "all"],
        help="比較対象実験タイプ",
    )
    args = parser.parse_args()

    exp_list = (
        ["compare_data_format", "compare_lora_rank", "compare_prompt_style"]
        if args.compare == "all"
        else [args.compare]
    )

    for exp_type in exp_list:
        results = {}
        if exp_type == "compare_data_format":
            print("\n--- 実験A: 連続座標 (Continuous) vs 離散ポーズトークン (Discrete K=64) ---")
            conditions = {
                "Continuous 126D Actions": {
                    "dataset": os.path.join(PROCESSED_DIR, "vla_continuous.jsonl"),
                    "approach": "continuous",
                    "rank": 16,
                    "simple_prompt": False,
                },
                "Discrete Pose Tokens (K=64)": {
                    "dataset": os.path.join(PROCESSED_DIR, "vla_discrete.jsonl"),
                    "approach": "discrete",
                    "rank": 16,
                    "simple_prompt": False,
                },
            }
        elif exp_type == "compare_lora_rank":
            print("\n--- 実験B: LoRA アダプタランク比較 (Rank=8 vs Rank=32) ---")
            conditions = {
                "LoRA Rank = 8": {
                    "dataset": os.path.join(PROCESSED_DIR, "vla_discrete.jsonl"),
                    "approach": "discrete",
                    "rank": 8,
                    "simple_prompt": False,
                },
                "LoRA Rank = 32": {
                    "dataset": os.path.join(PROCESSED_DIR, "vla_discrete.jsonl"),
                    "approach": "discrete",
                    "rank": 32,
                    "simple_prompt": False,
                },
            }
        else:
            print("\n--- 実験C: プロンプト記述比較 (ID記号 vs 自然言語指示文) ---")
            conditions = {
                "Non-Semantic Hash ID Prompt": {
                    "dataset": os.path.join(PROCESSED_DIR, "vla_discrete.jsonl"),
                    "approach": "discrete",
                    "rank": 16,
                    "simple_prompt": True,
                },
                "Natural Japanese Instruction": {
                    "dataset": os.path.join(PROCESSED_DIR, "vla_discrete.jsonl"),
                    "approach": "discrete",
                    "rank": 16,
                    "simple_prompt": False,
                },
            }

        for label, cond in conditions.items():
            print(f"\n🚀 実験条件: {label}")
            epochs, losses = run_single_experiment(
                cond["dataset"],
                approach=cond["approach"],
                rank=cond["rank"],
                simple_prompt=cond["simple_prompt"],
            )
            results[label] = {"epochs": epochs, "losses": losses}

        plot_comparison_results(results, exp_type)


if __name__ == "__main__":
    main()
