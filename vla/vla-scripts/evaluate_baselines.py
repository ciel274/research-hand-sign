"""Phase 2 従来手法ベースライン比較スクリプト (`vla-scripts/evaluate_baselines.py`).

VLA (`Qwen2.5-VL-3B + LoRA`) と完全に同一の学習分割 (`fewshot_1/3/5`, `train_all`)・
未知テストデータ (`test.jsonl`, 138件)・教師値 (`kana`, `action`) を用いて、
以下の従来モデルを同一の評価指標（`eval_metrics.py`）で公平に比較する:

  1. Rule-based (MediaPipe 関節角度算出のみ・学習不要の shot 非依存基準)
  2. SVM + SIGN_BEND_TABLE (3D骨格特徴 -> SVM 46クラス分類 -> 既存固定対応表)
  3. SVM + 学習平均アクション (3D骨格特徴 -> SVM 46クラス分類 -> 学習分割内のクラス平均)
  4. Random Forest (3D骨格特徴 -> RF 分類 + 6軸直接回帰・複数シード)
  5. MLP (3D骨格特徴 -> PyTorch マルチタスク MLP 分類 + 6軸回帰・複数シード)
  6. CNN Scratch (VLAと同一の 224x224 骨格画像 -> スクラッチ学習 CNN・複数シード)
  7. CNN Pretrained (VLAと同一の 224x224 骨格画像 -> ImageNet 事前学習 ResNet18・複数シード)

使い方:
  python vla/vla-scripts/evaluate_baselines.py --seeds 42 123 456
  python vla/vla-scripts/evaluate_baselines.py --vla_summary_csv vla/eval_results_phase1/summary_vla_phase1.csv
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import ssl
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import certifi
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
except Exception:
    pass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VLA_DIR = os.path.join(BASE_DIR, "vla")
SRC_DIR = os.path.join(BASE_DIR, "src")
for p in (VLA_DIR, SRC_DIR, os.path.join(SRC_DIR, "viewer"), os.path.join(VLA_DIR, "vla-scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from bridge_vla import compute_finger_flexion_angles
from learning.ollama_dialogue import SIGN_BEND_TABLE
from prepare_dataset import load_active_hand_sequence
from prismatic.vla.eval_metrics import (
    KANA_46_ORDER,
    collect_reproducibility_metadata,
    configure_japanese_font,
    evaluate_sample_records,
    flatten_summary_row,
    mean_std_ci95,
    plot_per_axis_errors,
    save_confusion_matrix_outputs,
    save_sample_predictions,
)
from prismatic.vla.materialization import UHAND_PHYSICAL_MAX, UHAND_PHYSICAL_MIN

KANA_TO_IDX = {k: i for i, k in enumerate(KANA_46_ORDER)}
IDX_TO_KANA = {i: k for i, k in enumerate(KANA_46_ORDER)}

SHOT_FILES: List[Tuple[str, str]] = [
    ("1-shot", "fewshot_1.jsonl"),
    ("3-shot", "fewshot_3.jsonl"),
    ("5-shot", "fewshot_5.jsonl"),
    ("all", "train_all.jsonl"),
]


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_torch_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def extract_skeleton_feature(source_csv: str) -> Tuple[np.ndarray, np.ndarray]:
    """CSV の3D骨格系列から (特徴ベクトル, ルールベース6軸アクション) を抽出する。

    特徴ベクトル (80次元):
      - 中央フレームの正規化21関節3D座標 (手首原点・中指付け根距離でスケール正規化) = 63次元
      - 中央5フレーム平均の5本指屈曲角 (0..100%) = 5次元
      - 始点→終点の手首・人差し指先端・親指先端の3D移動ベクトル = 9次元
      - 移動総量（手首・人差し指先端・手形状変化量）= 3次元
    """
    csv_path = source_csv if os.path.isabs(source_csv) else os.path.join(BASE_DIR, source_csv)
    seq = load_active_hand_sequence(csv_path)
    if len(seq) == 0:
        return np.zeros(80, dtype=np.float32), np.array([0.0, 0.0, 0.0, 0.0, 0.0, 90.0], dtype=np.float32)

    mid_idx = len(seq) // 2
    mid = seq[mid_idx].copy()  # (21, 3)
    wrist = mid[0].copy()
    rel = mid - wrist
    scale = float(np.linalg.norm(rel[9]))
    if scale < 1e-5:
        scale = float(np.max(np.linalg.norm(rel, axis=1))) + 1e-5
    rel_norm = (rel / scale).reshape(-1)  # 63

    # 中央5フレーム平均の5本指屈曲率 (ルールベース出力にも使用)
    win = seq[max(0, mid_idx - 2) : min(len(seq), mid_idx + 3)]
    bends_list = []
    for f in win:
        ang = compute_finger_flexion_angles(f)
        bends_list.append([
            float(np.clip(ang[k] / 120.0 * 100.0, 0.0, 100.0))
            for k in ("thumb", "index", "middle", "ring", "pinky")
        ])
    measured_bends = np.mean(bends_list, axis=0).astype(np.float32)  # 5

    dx = float(seq[-1, 0, 0] - seq[0, 0, 0]) if len(seq) >= 2 else 0.0
    rule_wrist = float(np.clip(90.0 + dx * 220.0, 20.0, 160.0))
    rule_action = np.concatenate([measured_bends, np.array([rule_wrist], dtype=np.float32)])

    # 始点→終点の3D移動ベクトル (手首0, 親指4, 人差し指8)
    d0 = (seq[-1, 0] - seq[0, 0]) / scale
    d4 = (seq[-1, 4] - seq[0, 4]) / scale
    d8 = (seq[-1, 8] - seq[0, 8]) / scale
    motion_vec = np.concatenate([d0, d4, d8]).astype(np.float32)  # 9

    # 軌跡の移動総量
    if len(seq) >= 2:
        step_w = float(np.sum(np.linalg.norm(np.diff(seq[:, 0, :], axis=0), axis=1)) / scale)
        step_i = float(np.sum(np.linalg.norm(np.diff(seq[:, 8, :], axis=0), axis=1)) / scale)
        pose_std = float(np.mean(np.std(seq, axis=0)) / scale)
    else:
        step_w, step_i, pose_std = 0.0, 0.0, 0.0
    motion_stats = np.array([step_w, step_i, pose_std], dtype=np.float32)  # 3

    feat = np.concatenate([rel_norm.astype(np.float32), measured_bends / 100.0, motion_vec, motion_stats])
    return feat, rule_action


def load_image_tensor(data_root: str, rel_img: str, img_size: int = 128) -> np.ndarray:
    """224x224 骨格画像を読み込み (3, H, W) の [0, 1] float32 配列へ変換する。"""
    p = os.path.join(data_root, rel_img)
    img = Image.open(p).convert("RGB")
    if img.size != (img_size, img_size):
        img = img.resize((img_size, img_size), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return np.transpose(arr, (2, 0, 1))


def _norm_action_01(y_act: np.ndarray) -> np.ndarray:
    return (y_act - UHAND_PHYSICAL_MIN) / (UHAND_PHYSICAL_MAX - UHAND_PHYSICAL_MIN)


def _denorm_action_01(y_norm: np.ndarray) -> np.ndarray:
    return np.clip(
        y_norm * (UHAND_PHYSICAL_MAX - UHAND_PHYSICAL_MIN) + UHAND_PHYSICAL_MIN,
        UHAND_PHYSICAL_MIN,
        UHAND_PHYSICAL_MAX,
    )


class MultiTaskMLP(nn.Module):
    def __init__(self, in_dim: int, num_classes: int = 46) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.1),
        )
        self.cls_head = nn.Linear(128, num_classes)
        self.act_head = nn.Sequential(nn.Linear(128, 6), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.backbone(x)
        return self.cls_head(h), self.act_head(h)


class ScratchCNN(nn.Module):
    """VLA と同一の骨格画像から分類＋6軸動作を直接予測する軽量スクラッチ CNN。"""
    def __init__(self, num_classes: int = 46) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.cls_head = nn.Linear(256, num_classes)
        self.act_head = nn.Sequential(nn.Linear(256, 6), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.features(x).flatten(1)
        return self.cls_head(h), self.act_head(h)


class PretrainedResNet18MultiTask(nn.Module):
    """ImageNet 事前学習済み ResNet18 バックボーンによる骨格画像 -> 分類＋6軸回帰モデル。"""
    def __init__(self, num_classes: int = 46) -> None:
        super().__init__()
        import torchvision.models as models
        weights = models.ResNet18_Weights.DEFAULT
        backbone = models.resnet18(weights=weights)
        in_f = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.cls_head = nn.Linear(in_f, num_classes)
        self.act_head = nn.Sequential(nn.Linear(in_f, 6), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # ImageNet 正規化
        mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
        h = self.backbone((x - mean) / std)
        return self.cls_head(h), self.act_head(h)


def _train_torch_multitask(
    model: nn.Module,
    X_train: np.ndarray,
    y_cls_train: np.ndarray,
    y_act_train: np.ndarray,
    X_test: np.ndarray,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
) -> Tuple[List[str], np.ndarray, List[float]]:
    model = model.to(device)
    ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_cls_train, dtype=torch.long),
        torch.tensor(_norm_action_01(y_act_train), dtype=torch.float32),
    )
    loader = DataLoader(ds, batch_size=min(batch_size, len(ds)), shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    ce_loss = nn.CrossEntropyLoss()
    l1_loss = nn.SmoothL1Loss()

    model.train()
    for _ in range(epochs):
        for bx, bc, ba in loader:
            bx, bc, ba = bx.to(device), bc.to(device), ba.to(device)
            opt.zero_grad()
            logits, pred_a = model(bx)
            loss = ce_loss(logits, bc) + 4.0 * l1_loss(pred_a, ba)
            loss.backward()
            opt.step()

    model.eval()
    pred_kanas: List[str] = []
    pred_acts: List[np.ndarray] = []
    latencies: List[float] = []
    with torch.inference_mode():
        for i in range(len(X_test)):
            t0 = time.time()
            tx = torch.tensor(X_test[i : i + 1], dtype=torch.float32, device=device)
            logits, pa = model(tx)
            cls_idx = int(logits.argmax(dim=-1).item())
            act_val = _denorm_action_01(pa[0].detach().cpu().numpy())
            latencies.append(time.time() - t0)
            pred_kanas.append(IDX_TO_KANA[cls_idx])
            pred_acts.append(act_val)
    return pred_kanas, np.stack(pred_acts, axis=0), latencies


def _build_samples(
    test_rows: List[Dict[str, Any]],
    pred_kanas: Sequence[str],
    pred_actions: np.ndarray,
    latencies: Sequence[float],
    kana_supported: bool = True,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for i, rec in enumerate(test_rows):
        pk = str(pred_kanas[i]) if kana_supported else ""
        k_valid = bool(pk in KANA_TO_IDX) if kana_supported else False
        out.append({
            "id": str(rec.get("id", f"sample_{i}")),
            "kana": str(rec["kana"]),
            "romaji": str(rec.get("romaji", "")),
            "is_dynamic": bool(rec.get("is_dynamic", False)),
            "pred_kana": pk,
            "kana_valid": k_valid,
            "action_valid": True,
            "is_valid": k_valid if kana_supported else True,
            "n_valid_action_tokens": 6,
            "invalid_reason": "" if (k_valid or not kana_supported) else "invalid_kana",
            "true_action": [float(x) for x in rec["action"]],
            "pred_action": [float(x) for x in pred_actions[i].tolist()],
            "latency_sec": float(latencies[i]),
            "raw_text": f"pred:{pk}" if kana_supported else "rule_based_only",
        })
    return out


def plot_model_comparison(
    agg_df: pd.DataFrame,
    out_png: str,
    vla_df: Optional[pd.DataFrame] = None,
    lang: str = "ja",
) -> None:
    """Shot数ごとのモデル間比較グラフ（入力モダリティ明記・日英両対応・エラーバー付き）を描画。"""
    configure_japanese_font()
    is_en = (lang == "en")
    shot_order = ["1-shot", "3-shot", "5-shot", "all"]
    shot_labels = (
        ["1-shot\n(46)", "3-shot\n(138)", "5-shot\n(230)", "All\n(1,012)"]
        if is_en
        else ["1-shot\n(46件)", "3-shot\n(138件)", "5-shot\n(230件)", "全件\n(1,012件)"]
    )
    x = np.arange(len(shot_order))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.8, 5.1), dpi=180)
    palette = {
        "Qwen2.5-VL-3B+LoRA (VLA)": ("#dc2626", "o", 2.8, "VLA Qwen2.5-VL-3B [骨格画像]", "VLA Qwen2.5-VL-3B [Skeleton Img]"),
        "SVM + 固定対応表": ("#2563eb", "s", 2.0, "SVM + 固定対応表 [3D骨格80D]", "SVM + Lookup Table [80D Skel]"),
        "SVM + 学習平均": ("#0ea5e9", "s", 1.8, "SVM + 学習平均 [3D骨格80D]", "SVM + Train Mean [80D Skel]"),
        "Random Forest": ("#10b981", "^", 2.0, "Random Forest [3D骨格80D]", "Random Forest [80D Skel]"),
        "MLP (骨格特徴)": ("#f59e0b", "D", 2.0, "MLP [3D骨格80D]", "MLP [80D Skel]"),
        "CNN Scratch (骨格画像)": ("#8b5cf6", "v", 2.0, "CNN Scratch [骨格画像]", "CNN Scratch [Skeleton Img]"),
        "CNN Pretrained (ResNet18)": ("#ec4899", "P", 2.2, "CNN ResNet18事前学習 [骨格画像]", "CNN ResNet18 Pretrained [Img]"),
    }

    # Rule-based 参照線（学習不要のため shot 非依存）
    rb = agg_df[agg_df["model"] == "Rule-based (MediaPipe角度)"]
    if not rb.empty:
        rb_mae = float(rb.iloc[0]["finger_mae_mean"])
        rb_tol = float(rb.iloc[0]["tol10_all6_mean"])
        rb_lbl_mae = (
            f"Rule-based [3D Geometry, No Train] ({rb_mae:.1f}%pt)"
            if is_en
            else f"Rule-based [3D角度・学習なし] ({rb_mae:.1f}%pt)"
        )
        rb_lbl_tol = (
            f"Rule-based [3D Geometry, No Train] ({rb_tol:.1f}%)"
            if is_en
            else f"Rule-based [3D角度・学習なし] ({rb_tol:.1f}%)"
        )
        ax2.axhline(rb_mae, color="#64748b", linestyle=":", linewidth=1.8, label=rb_lbl_mae)
        ax3.axhline(rb_tol, color="#64748b", linestyle=":", linewidth=1.8, label=rb_lbl_tol)

    # ベースライン曲線
    for m_name, grp in agg_df.groupby("model"):
        if m_name == "Rule-based (MediaPipe角度)":
            continue
        col, mk, lw, lbl_ja, lbl_en = palette.get(m_name, ("#475569", "o", 1.8, m_name, m_name))
        disp_lbl = lbl_en if is_en else lbl_ja
        xs, y_acc, e_acc, y_mae, e_mae, y_tol, e_tol = [], [], [], [], [], [], []
        for idx, sh in enumerate(shot_order):
            row = grp[grp["condition"] == sh]
            if row.empty:
                continue
            r = row.iloc[0]
            xs.append(idx)
            y_acc.append(float(r["char_acc_mean"]))
            e_acc.append(float(r["char_acc_std"]))
            y_mae.append(float(r["finger_mae_mean"]))
            e_mae.append(float(r["finger_mae_std"]))
            y_tol.append(float(r["tol10_all6_mean"]))
            e_tol.append(float(r["tol10_all6_std"]))
        if xs:
            ax1.errorbar(xs, y_acc, yerr=e_acc, color=col, marker=mk, lw=lw, capsize=3, label=disp_lbl)
            ax2.errorbar(xs, y_mae, yerr=e_mae, color=col, marker=mk, lw=lw, capsize=3, label=disp_lbl)
            ax3.errorbar(xs, y_tol, yerr=e_tol, color=col, marker=mk, lw=lw, capsize=3, label=disp_lbl)

    # VLA 結果を重畳（Phase 1 厳密結果 or 既存結果）
    if vla_df is not None and not vla_df.empty:
        col, mk, lw, lbl_ja, lbl_en = palette["Qwen2.5-VL-3B+LoRA (VLA)"]
        vla_disp = lbl_en if is_en else lbl_ja
        xs, y_acc, y_mae, y_tol = [], [], [], []
        for idx, sh in enumerate(shot_order):
            row = vla_df[vla_df["condition"] == sh]
            if row.empty:
                continue
            r = row.iloc[0]
            xs.append(idx)
            y_acc.append(float(r.get("char_acc_overall_pct", r.get("sign_accuracy_pct", 0.0))))
            y_mae.append(float(r.get("finger_mae_overall_pct", r.get("uhand_finger_mae_pct", 0.0))))
            if "tol10_all6_overall_pct" in r and pd.notna(r["tol10_all6_overall_pct"]):
                y_tol.append(float(r["tol10_all6_overall_pct"]))
        if xs:
            ax1.plot(xs, y_acc, color=col, marker=mk, lw=lw, markersize=7, label=vla_disp)
            ax2.plot(xs, y_mae, color=col, marker=mk, lw=lw, markersize=7, label=vla_disp)
            if len(y_tol) == len(xs):
                ax3.plot(xs, y_tol, color=col, marker=mk, lw=lw, markersize=7, label=vla_disp)

    ax1.set_title("Character Recognition Accuracy (%)" if is_en else "文字認識正答率 (%)", fontweight="bold")
    ax1.set_ylabel("Accuracy (%) [Higher is Better]" if is_en else "正答率 (%) [高いほど良い]"); ax1.set_ylim(0, 106)
    ax2.set_title("uHand 5-Finger Flexion MAE (%pt)" if is_en else "uHand 5本指の平均誤差 (%pt)", fontweight="bold")
    ax2.set_ylabel("MAE (%pt) [Lower is Better]" if is_en else "平均誤差 (%pt) [低いほど良い]")
    ax3.set_title("All-6-Axis Success Rate within ±10 (%)" if is_en else "全6軸 許容誤差±10以内 成功率 (%)", fontweight="bold")
    ax3.set_ylabel("Success Rate (%) [Higher is Better]" if is_en else "成功率 (%) [高いほど良い]"); ax3.set_ylim(0, 106)

    for ax in (ax1, ax2, ax3):
        ax.set_xticks(x)
        ax.set_xticklabels(shot_labels)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=7.4, loc="best")

    fig.suptitle(
        "Phase 2 Model Comparison by Shot & Input Modality (138 Unseen Test Samples, 3-Seed Mean ± SD)"
        if is_en
        else "Phase 2 モデル間比較（入力モダリティ明記・同一分割・未知テスト138件・3シード平均±SD）",
        fontsize=12.2, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    plt.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2: 従来手法ベースライン比較評価")
    parser.add_argument("--data_root_dir", default=os.path.join(BASE_DIR, "data", "vla_uhand_jsl"))
    parser.add_argument("--out_dir", default=os.path.join(BASE_DIR, "vla", "eval_results_baselines"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456], help="複数乱数シード")
    parser.add_argument("--shots", nargs="+", default=["1-shot", "3-shot", "5-shot", "all"])
    parser.add_argument("--mlp_epochs", type=int, default=80)
    parser.add_argument("--cnn_epochs", type=int, default=35)
    parser.add_argument("--cnn_img_size", type=int, default=128)
    parser.add_argument("--skip_pretrained_cnn", action="store_true", help="ImageNet事前学習CNNをスキップ")
    parser.add_argument("--vla_summary_csv", default="", help="比較グラフへ重ねる VLA 結果 CSV")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    samples_dir = os.path.join(args.out_dir, "samples")
    cm_dir = os.path.join(args.out_dir, "confusion_matrices")
    os.makedirs(samples_dir, exist_ok=True)
    os.makedirs(cm_dir, exist_ok=True)

    device = select_torch_device()
    print(f"=== Phase 2 ベースライン比較開始 (device={device}, seeds={args.seeds}) ===")

    test_rows = load_jsonl(os.path.join(args.data_root_dir, "test.jsonl"))
    print(f"Test samples loaded: {len(test_rows)}")

    # 特徴量と画像のキャッシュ（同一CSV/PNGの重複読込を防止）
    skel_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    img_cache: Dict[str, np.ndarray] = {}

    def get_skel(rows: List[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray]:
        feats, rules = [], []
        for r in rows:
            src = r["source_csv"]
            if src not in skel_cache:
                skel_cache[src] = extract_skeleton_feature(src)
            f, ra = skel_cache[src]
            feats.append(f)
            rules.append(ra)
        return np.stack(feats, axis=0), np.stack(rules, axis=0)

    def get_imgs(rows: List[Dict[str, Any]]) -> np.ndarray:
        arrs = []
        for r in rows:
            rel = r["image"]
            if rel not in img_cache:
                img_cache[rel] = load_image_tensor(args.data_root_dir, rel, img_size=args.cnn_img_size)
            arrs.append(img_cache[rel])
        return np.stack(arrs, axis=0)

    X_test_skel, rule_test_actions = get_skel(test_rows)
    X_test_img = get_imgs(test_rows)

    all_run_rows: List[Dict[str, Any]] = []
    axis_plot_entries: List[Tuple[str, Dict[str, Any]]] = []

    # --- 1. Rule-based (shot 非依存・学習不要の基準) ---
    # 固定値ではなく、CSV読込＋幾何角度算出の実際の処理時間を1件ずつ計測する
    rb_measured_actions: List[np.ndarray] = []
    rb_latencies: List[float] = []
    for r in test_rows:
        t0 = time.perf_counter()
        _, ra = extract_skeleton_feature(r["source_csv"])
        rb_latencies.append(time.perf_counter() - t0)
        rb_measured_actions.append(ra)

    rb_samples = _build_samples(
        test_rows,
        pred_kanas=[""] * len(test_rows),
        pred_actions=np.stack(rb_measured_actions, axis=0),
        latencies=rb_latencies,
        kana_supported=False,
    )
    rb_eval = evaluate_sample_records(rb_samples)
    save_sample_predictions(
        rb_eval["samples"],
        os.path.join(samples_dir, "samples_rule_based.csv"),
        os.path.join(samples_dir, "samples_rule_based.json"),
    )
    all_run_rows.append(
        flatten_summary_row(
            model_name="Rule-based (MediaPipe角度)",
            condition="shot-independent",
            input_modality="3D骨格CSV -> 幾何角度算出のみ（学習なし・文字認識なし）",
            eval_dict=rb_eval,
            extra={"latency_scope": "CSV load + active-frame extraction + geometric finger/wrist angle calculation (excludes MediaPipe inference)"},
        )
    )
    axis_plot_entries.append(("Rule-based", rb_eval))
    print(
        f"[Rule-based] finger_mae={rb_eval['overall']['finger_mae_pct']['mean']:.2f}%pt | "
        f"wrist_mae={rb_eval['overall']['wrist_mae_deg']['mean']:.2f}° | "
        f"tol10_all6={rb_eval['overall']['tol10_all6']['pct']:.1f}% | "
        f"latency={rb_eval['overall']['latency_sec']['mean']*1000:.2f}ms (measured)"
    )

    # ImageNet Pretrained ResNet18 の利用可否を事前確認
    pretrained_cnn_ok = not args.skip_pretrained_cnn
    if pretrained_cnn_ok:
        try:
            _probe = PretrainedResNet18MultiTask()
            del _probe
        except Exception as e:
            print(f"⚠ Pretrained ResNet18 の重み取得をスキップします（オフライン等）: {e}")
            pretrained_cnn_ok = False

    # 各 shot で全ベースラインを評価
    shot_map = dict(SHOT_FILES)
    for shot_lbl in args.shots:
        if shot_lbl not in shot_map:
            continue
        train_rows = load_jsonl(os.path.join(args.data_root_dir, shot_map[shot_lbl]))
        X_tr_skel, _ = get_skel(train_rows)
        X_tr_img = get_imgs(train_rows)
        y_tr_cls = np.array([KANA_TO_IDX[r["kana"]] for r in train_rows], dtype=np.int64)
        y_tr_act = np.array([r["action"] for r in train_rows], dtype=np.float32)

        # クラスごとの学習平均アクション（対応表なしSVM用）
        cls_mean_action: Dict[int, np.ndarray] = {}
        global_mean_act = np.mean(y_tr_act, axis=0)
        for ci in range(len(KANA_46_ORDER)):
            m = y_tr_act[y_tr_cls == ci]
            cls_mean_action[ci] = np.mean(m, axis=0) if len(m) > 0 else global_mean_act

        # romaji 逆引き（SIGN_BEND_TABLE 用）
        kana_to_romaji = {r["kana"]: r["romaji"] for r in train_rows}

        # --- 2 & 3. SVM (決定的モデル: 1回評価) ---
        scaler = StandardScaler()
        X_tr_sc = scaler.fit_transform(X_tr_skel)
        X_te_sc = scaler.transform(X_test_skel)

        svm = SVC(kernel="rbf", C=10.0, gamma="scale")
        svm.fit(X_tr_sc, y_tr_cls)
        svm_pred_kanas: List[str] = []
        svm_lut_acts: List[np.ndarray] = []
        svm_mean_acts: List[np.ndarray] = []
        svm_lats: List[float] = []
        for i in range(len(X_te_sc)):
            t0 = time.time()
            ci = int(svm.predict(X_te_sc[i : i + 1])[0])
            svm_lats.append(time.time() - t0)
            pk = IDX_TO_KANA[ci]
            svm_pred_kanas.append(pk)
            rom = kana_to_romaji.get(pk, "")
            bends = SIGN_BEND_TABLE.get(rom, [0, 0, 0, 0, 0])
            svm_lut_acts.append(np.array([float(bends[0]), float(bends[1]), float(bends[2]), float(bends[3]), float(bends[4]), 90.0], dtype=np.float32))
            svm_mean_acts.append(cls_mean_action[ci])

        for m_name, acts_arr, mod_desc, slug_pfx in (
            ("SVM + 固定対応表", np.stack(svm_lut_acts, axis=0), "3D骨格特徴(80次元) + 固定対応表(SIGN_BEND_TABLE)", "svm_lut"),
            ("SVM + 学習平均", np.stack(svm_mean_acts, axis=0), "3D骨格特徴(80次元) + 学習データ内クラス平均アクション", "svm_mean"),
        ):
            ev = evaluate_sample_records(_build_samples(test_rows, svm_pred_kanas, acts_arr, svm_lats))
            slug = f"{slug_pfx}_{shot_lbl.replace('-', '')}"
            save_sample_predictions(ev["samples"], os.path.join(samples_dir, f"samples_{slug}.csv"), os.path.join(samples_dir, f"samples_{slug}.json"))
            if shot_lbl in ("5-shot", "all") and slug_pfx == "svm_mean":
                for cm_lang in ("ja", "en"):
                    save_confusion_matrix_outputs(
                        np.asarray(ev["confusion_matrix_46x46"], dtype=np.int64),
                        np.asarray(ev["confusion_matrix_46x47"], dtype=np.int64),
                        title_prefix=f"{m_name} [{shot_lbl}]",
                        out_dir=cm_dir,
                        slug=slug,
                        lang=cm_lang,
                    )
            all_run_rows.append(flatten_summary_row(m_name, shot_lbl, mod_desc, ev, seed=0))
            if shot_lbl == "all" and slug_pfx == "svm_mean":
                axis_plot_entries.append(("SVM+平均(all)", ev))
            print(f"[{m_name} | {shot_lbl}] acc={ev['overall']['character_accuracy']['pct']:.1f}% | mae={ev['overall']['finger_mae_pct']['mean']:.2f}%pt | tol10={ev['overall']['tol10_all6']['pct']:.1f}%")

        # --- 4〜7. 確率的ベースライン（複数乱数シードで評価） ---
        for s_idx, seed in enumerate(args.seeds):
            set_all_seeds(seed)

            # 4. Random Forest (分類 + 6軸直接回帰)
            rf_cls = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1)
            rf_reg = RandomForestRegressor(n_estimators=200, random_state=seed, n_jobs=-1)
            rf_cls.fit(X_tr_skel, y_tr_cls)
            rf_reg.fit(X_tr_skel, y_tr_act)
            rf_kanas, rf_acts, rf_lats = [], [], []
            for i in range(len(X_test_skel)):
                t0 = time.time()
                ci = int(rf_cls.predict(X_test_skel[i : i + 1])[0])
                act = rf_reg.predict(X_test_skel[i : i + 1])[0]
                rf_lats.append(time.time() - t0)
                rf_kanas.append(IDX_TO_KANA[ci])
                rf_acts.append(act)
            rf_ev = evaluate_sample_records(_build_samples(test_rows, rf_kanas, np.stack(rf_acts, axis=0), rf_lats))
            all_run_rows.append(flatten_summary_row("Random Forest", shot_lbl, "3D骨格特徴(80次元) -> RF分類+6軸直接回帰", rf_ev, seed=seed))
            if s_idx == 0:
                slug = f"rf_{shot_lbl.replace('-', '')}_s{seed}"
                save_sample_predictions(rf_ev["samples"], os.path.join(samples_dir, f"samples_{slug}.csv"), os.path.join(samples_dir, f"samples_{slug}.json"))
                if shot_lbl == "all":
                    axis_plot_entries.append(("RF(all)", rf_ev))

            # 5. MLP (骨格特徴 -> 分類 + 6軸回帰)
            set_all_seeds(seed)
            mlp = MultiTaskMLP(in_dim=X_tr_sc.shape[1], num_classes=len(KANA_46_ORDER))
            mlp_k, mlp_a, mlp_l = _train_torch_multitask(
                mlp, X_tr_sc, y_tr_cls, y_tr_act, X_te_sc,
                epochs=args.mlp_epochs, batch_size=32, lr=2e-3, device=device,
            )
            mlp_ev = evaluate_sample_records(_build_samples(test_rows, mlp_k, mlp_a, mlp_l))
            all_run_rows.append(flatten_summary_row("MLP (骨格特徴)", shot_lbl, "3D骨格特徴(80次元) -> PyTorch MLP分類+6軸回帰", mlp_ev, seed=seed))
            if s_idx == 0:
                slug = f"mlp_{shot_lbl.replace('-', '')}_s{seed}"
                save_sample_predictions(mlp_ev["samples"], os.path.join(samples_dir, f"samples_{slug}.csv"), os.path.join(samples_dir, f"samples_{slug}.json"))
                if shot_lbl == "all":
                    axis_plot_entries.append(("MLP(all)", mlp_ev))

            # 6. CNN Scratch (VLA と同一の骨格画像 -> スクラッチ学習)
            set_all_seeds(seed)
            cnn_s = ScratchCNN(num_classes=len(KANA_46_ORDER))
            cs_k, cs_a, cs_l = _train_torch_multitask(
                cnn_s, X_tr_img, y_tr_cls, y_tr_act, X_test_img,
                epochs=args.cnn_epochs, batch_size=32, lr=1.5e-3, device=device,
            )
            cs_ev = evaluate_sample_records(_build_samples(test_rows, cs_k, cs_a, cs_l))
            all_run_rows.append(flatten_summary_row("CNN Scratch (骨格画像)", shot_lbl, f"骨格画像({args.cnn_img_size}x{args.cnn_img_size}) -> スクラッチCNN分類+6軸回帰（VLAと同視覚入力）", cs_ev, seed=seed))
            if s_idx == 0:
                slug = f"cnn_scratch_{shot_lbl.replace('-', '')}_s{seed}"
                save_sample_predictions(cs_ev["samples"], os.path.join(samples_dir, f"samples_{slug}.csv"), os.path.join(samples_dir, f"samples_{slug}.json"))
                if shot_lbl == "all":
                    axis_plot_entries.append(("CNN-Scratch(all)", cs_ev))

            # 7. CNN Pretrained (ResNet18, ImageNet事前学習あり)
            if pretrained_cnn_ok:
                set_all_seeds(seed)
                cnn_p = PretrainedResNet18MultiTask(num_classes=len(KANA_46_ORDER))
                cp_k, cp_a, cp_l = _train_torch_multitask(
                    cnn_p, X_tr_img, y_tr_cls, y_tr_act, X_test_img,
                    epochs=args.cnn_epochs, batch_size=32, lr=4e-4, device=device,
                )
                cp_ev = evaluate_sample_records(_build_samples(test_rows, cp_k, cp_a, cp_l))
                all_run_rows.append(flatten_summary_row("CNN Pretrained (ResNet18)", shot_lbl, f"骨格画像({args.cnn_img_size}x{args.cnn_img_size}) -> ImageNet事前学習ResNet18（VLAと同視覚入力）", cp_ev, seed=seed))
                if s_idx == 0:
                    slug = f"cnn_pretrained_{shot_lbl.replace('-', '')}_s{seed}"
                    save_sample_predictions(cp_ev["samples"], os.path.join(samples_dir, f"samples_{slug}.csv"), os.path.join(samples_dir, f"samples_{slug}.json"))
                    if shot_lbl in ("5-shot", "all"):
                        for cm_lang in ("ja", "en"):
                            save_confusion_matrix_outputs(
                                np.asarray(cp_ev["confusion_matrix_46x46"], dtype=np.int64),
                                np.asarray(cp_ev["confusion_matrix_46x47"], dtype=np.int64),
                                title_prefix=f"ResNet18 [{shot_lbl}]",
                                out_dir=cm_dir,
                                slug=slug,
                                lang=cm_lang,
                            )
                    if shot_lbl == "all":
                        axis_plot_entries.append(("ResNet18(all)", cp_ev))

            print(
                f"  [seed={seed} | {shot_lbl}] "
                f"RF={rf_ev['overall']['character_accuracy']['pct']:.1f}%/{rf_ev['overall']['finger_mae_pct']['mean']:.1f}%pt | "
                f"MLP={mlp_ev['overall']['character_accuracy']['pct']:.1f}%/{mlp_ev['overall']['finger_mae_pct']['mean']:.1f}%pt | "
                f"CNN-S={cs_ev['overall']['character_accuracy']['pct']:.1f}%/{cs_ev['overall']['finger_mae_pct']['mean']:.1f}%pt"
                + (
                    f" | ResNet18={cp_ev['overall']['character_accuracy']['pct']:.1f}%/{cp_ev['overall']['finger_mae_pct']['mean']:.1f}%pt"
                    if pretrained_cnn_ok else ""
                )
            )

    runs_df = pd.DataFrame(all_run_rows)
    runs_csv = os.path.join(args.out_dir, "baselines_per_seed.csv")
    runs_df.to_csv(runs_csv, index=False, encoding="utf-8-sig")

    # 複数シード集計（平均 ± 標準偏差 + 95%信頼区間）
    agg_rows: List[Dict[str, Any]] = []
    for (m_name, cond), grp in runs_df.groupby(["model", "condition"], sort=False):
        acc_s = mean_std_ci95(grp["char_acc_overall_pct"].dropna().tolist())
        f1_s = mean_std_ci95(grp["macro_f1_overall_pct"].dropna().tolist())
        mae_s = mean_std_ci95(grp["finger_mae_overall_pct"].dropna().tolist())
        w_s = mean_std_ci95(grp["wrist_mae_overall_deg"].dropna().tolist())
        t10_s = mean_std_ci95(grp["tol10_all6_overall_pct"].dropna().tolist())
        t15_s = mean_std_ci95(grp["tol15_all6_overall_pct"].dropna().tolist())
        st_acc = mean_std_ci95(grp["static_char_acc_pct"].dropna().tolist())
        dy_acc = mean_std_ci95(grp["dynamic_char_acc_pct"].dropna().tolist())
        agg_rows.append({
            "model": m_name,
            "condition": cond,
            "input_modality": grp.iloc[0]["input_modality"],
            "num_seeds": len(grp),
            "char_acc_mean": acc_s["mean"], "char_acc_std": acc_s["std"],
            "char_acc_ci95_low": acc_s["ci95_low"], "char_acc_ci95_high": acc_s["ci95_high"],
            "macro_f1_mean": f1_s["mean"], "macro_f1_std": f1_s["std"],
            "finger_mae_mean": mae_s["mean"], "finger_mae_std": mae_s["std"],
            "finger_mae_ci95_low": mae_s["ci95_low"], "finger_mae_ci95_high": mae_s["ci95_high"],
            "wrist_mae_deg_mean": w_s["mean"], "wrist_mae_deg_std": w_s["std"],
            "tol10_all6_mean": t10_s["mean"], "tol10_all6_std": t10_s["std"],
            "tol15_all6_mean": t15_s["mean"], "tol15_all6_std": t15_s["std"],
            "static_char_acc_mean": st_acc["mean"],
            "dynamic_char_acc_mean": dy_acc["mean"],
            "avg_latency_sec": round(float(grp["avg_latency_sec"].mean()), 4),
        })

    agg_df = pd.DataFrame(agg_rows)
    agg_csv = os.path.join(args.out_dir, "baselines_summary_aggregated.csv")
    agg_json = os.path.join(args.out_dir, "baselines_summary_aggregated.json")
    agg_df.to_csv(agg_csv, index=False, encoding="utf-8-sig")
    with open(agg_json, "w", encoding="utf-8") as f:
        json.dump(agg_rows, f, ensure_ascii=False, indent=2)

    # VLA サマリー CSV があれば比較グラフへ同時プロット
    vla_df: Optional[pd.DataFrame] = None
    vla_csv_cand = args.vla_summary_csv or os.path.join(BASE_DIR, "vla", "eval_results_phase1", "summary_vla_phase1.csv")
    if not os.path.exists(vla_csv_cand):
        vla_csv_cand = os.path.join(BASE_DIR, "vla", "eval_results", "fewshot_vla_results.csv")
    if os.path.exists(vla_csv_cand):
        vla_df = pd.read_csv(vla_csv_cand)

    # 日本語版・英語版の両方を自動出力
    plot_model_comparison(agg_df, os.path.join(args.out_dir, "model_comparison_by_shot_ja.png"), vla_df=vla_df, lang="ja")
    plot_model_comparison(agg_df, os.path.join(args.out_dir, "model_comparison_by_shot_en.png"), vla_df=vla_df, lang="en")
    plot_per_axis_errors(
        axis_plot_entries,
        os.path.join(args.out_dir, "per_axis_error_baselines_ja.png"),
        title="ベースライン各モデルの軸別平均絶対誤差（all 条件・seed0）",
        lang="ja",
    )
    plot_per_axis_errors(
        axis_plot_entries,
        os.path.join(args.out_dir, "per_axis_error_baselines_en.png"),
        title="Per-Axis MAE across Baseline Models (all-data split, seed0)",
        lang="en",
    )

    meta = collect_reproducibility_metadata(
        base_dir=BASE_DIR,
        script_name="vla/vla-scripts/evaluate_baselines.py",
        config={
            "data_root_dir": args.data_root_dir,
            "out_dir": args.out_dir,
            "seeds": args.seeds,
            "shots": args.shots,
            "mlp_epochs": args.mlp_epochs,
            "cnn_epochs": args.cnn_epochs,
            "cnn_img_size": args.cnn_img_size,
            "pretrained_cnn_enabled": pretrained_cnn_ok,
            "vla_overlay_csv": vla_csv_cand if vla_df is not None else None,
            "device": str(device),
        },
        dataset_files={
            "fewshot_1": os.path.join(args.data_root_dir, "fewshot_1.jsonl"),
            "fewshot_3": os.path.join(args.data_root_dir, "fewshot_3.jsonl"),
            "fewshot_5": os.path.join(args.data_root_dir, "fewshot_5.jsonl"),
            "train_all": os.path.join(args.data_root_dir, "train_all.jsonl"),
            "test": os.path.join(args.data_root_dir, "test.jsonl"),
        },
    )
    with open(os.path.join(args.out_dir, "run_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("\n=== Phase 2 ベースライン比較完了 ===")
    print(f"  Per-seed CSV  : {runs_csv}")
    print(f"  Aggregated CSV: {agg_csv}")
    print(f"  Compare Chart : {os.path.join(args.out_dir, 'model_comparison_by_shot.png')}")


if __name__ == "__main__":
    main()
