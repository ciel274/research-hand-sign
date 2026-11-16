"""
研究発表スライド・論文用の定量評価グラフ、混同行列、および3D手話モーションGIFを一括生成するスクリプト。
出力先: docs/assets/ および docs/experiment_results.md
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from quantizer import PoseQuantizer
from vla_train_colab import generate_vla_motion

sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "viewer"))
from bridge_vla import compute_finger_flexion_angles
from motion_data import HAND_CONNECTIONS

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
ASSETS_DIR = os.path.join(BASE_DIR, "docs", "assets")
os.makedirs(ASSETS_DIR, exist_ok=True)


def generate_quantizer_mse_study() -> list[dict]:
    """K-Means のクラスタ数 K (8, 16, 32, 64, 128, 256) ごとの再構成誤差 (MSE) とデータ圧縮率を算出・プロット"""
    dataset_path = os.path.join(PROCESSED_DIR, "dataset_hiragana.csv")
    df = pd.read_csv(dataset_path)
    joint_cols = [c for c in df.columns if c.startswith("R_joint_") or c.startswith("L_joint_")]
    X = df[joint_cols].values

    k_list = [8, 16, 32, 64, 128, 256]
    stats = []
    for k in k_list:
        actual_k = min(k, len(X))
        q = PoseQuantizer(n_clusters=actual_k, random_state=42)
        q.fit(X)
        tokens = q.tokenize(X)
        X_rec = q.detokenize(tokens)
        mse = float(np.mean((X - X_rec) ** 2))
        rmse = float(np.sqrt(mse))
        # 1フレームあたり: 連続値126個×32bit=4032bit vs 離散トークン log2(K) bit
        bits_per_frame = float(np.log2(actual_k))
        compression_ratio = round(4032.0 / bits_per_frame, 1)
        stats.append({
            "K": actual_k,
            "mse": round(mse, 6),
            "rmse": round(rmse, 4),
            "bits_per_frame": round(bits_per_frame, 1),
            "compression_ratio": compression_ratio,
        })

    fig, ax1 = plt.subplots(figsize=(8.5, 4.8), dpi=240)
    ks = [s["K"] for s in stats]
    mses = [s["mse"] for s in stats]
    comps = [s["compression_ratio"] for s in stats]

    color1 = "#2563eb"
    ax1.plot(ks, mses, marker="o", linewidth=2.5, markersize=7, color=color1, label="Reconstruction MSE")
    ax1.axvline(64, color="#10b981", linestyle="--", linewidth=1.8, label="Adopted K=64 (Sweet Spot)")
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(ks)
    ax1.set_xticklabels([f"K={k}" for k in ks], fontweight="bold")
    ax1.set_xlabel("Number of Pose Clusters (K)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Pose Reconstruction Error (MSE)", fontsize=11, fontweight="bold", color=color1)
    ax1.grid(True, linestyle=":", alpha=0.6)

    ax2 = ax1.twinx()
    color2 = "#f59e0b"
    ax2.plot(ks, comps, marker="s", linestyle="-.", linewidth=2.0, markersize=6, color=color2, label="Compression Ratio (x)")
    ax2.set_ylabel("Bit Compression Ratio vs 126D Float32 (x)", fontsize=11, fontweight="bold", color=color2)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", frameon=True)
    plt.title("K-Means Pose Quantizer: Reconstruction Error vs Compression Ratio", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path = os.path.join(ASSETS_DIR, "vla_quantizer_mse_curve.png")
    plt.savefig(out_path, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")
    return stats


def generate_svm_evaluation() -> dict:
    """50音全46文字の交差検証精度と混同行列ヒートマップを出力"""
    dataset_path = os.path.join(PROCESSED_DIR, "dataset_hiragana.csv")
    df = pd.read_csv(dataset_path)
    feature_cols = [c for c in df.columns if c not in ("timestamp", "label")]
    X = df[feature_cols].values
    y = df["label"].values
    labels = sorted(np.unique(y).tolist())

    clf = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10.0, gamma="scale"))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_pred = cross_val_predict(clf, X, y, cv=cv)
    overall_acc = float(accuracy_score(y, y_pred))
    cm = confusion_matrix(y, y_pred, labels=labels, normalize="true")

    fig, ax = plt.subplots(figsize=(11, 9.5), dpi=220)
    im = ax.imshow(cm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Predicted Sign Label (Romaji)", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Sign Label (Romaji)", fontsize=11, fontweight="bold")
    plt.title(f"46-Class Japanese Finger-Spelling Confusion Matrix (5-Fold CV Acc: {overall_acc*100:.2f}%)", fontsize=12, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Recall Rate")
    fig.tight_layout()
    out_path = os.path.join(ASSETS_DIR, "svm_confusion_matrix.png")
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")

    # 研究ノートで課題だったペア（う/り、お/を、ま/な、て/き/な）の個別正解率を集計
    per_class = {}
    for idx, lbl in enumerate(labels):
        per_class[lbl] = round(float(cm[idx, idx]) * 100.0, 1)

    return {
        "overall_cv_accuracy_percent": round(overall_acc * 100.0, 2),
        "total_frames": len(X),
        "num_classes": len(labels),
        "key_pairs_accuracy": {
            "u (う)": per_class.get("u", 0.0),
            "ri (り・動)": per_class.get("ri", 0.0),
            "o (お)": per_class.get("o", 0.0),
            "wo (を・動)": per_class.get("wo", 0.0),
            "ma (ま)": per_class.get("ma", 0.0),
            "na (な)": per_class.get("na", 0.0),
            "te (て)": per_class.get("te", 0.0),
            "ki (き)": per_class.get("ki", 0.0),
            "no (の・動)": per_class.get("no", 0.0),
            "nn (ん・動)": per_class.get("nn", 0.0),
            "mo (も・動)": per_class.get("mo", 0.0),
        },
    }


def create_vla_motion_gif(prompt: str, filename: str, title_en: str) -> str:
    """VLAモデルが生成した3D手話骨格アニメーションとuHand指曲げゲージを1枚のGIFアニメとして保存"""
    gen = generate_vla_motion(prompt, n_clusters=64)
    df = pd.read_csv(gen["generated_csv"])
    r_cols = [f"R_joint_{i}_{c}" for i in range(21) for c in ("x", "y", "z")]
    frames_r = df[r_cols].values.reshape(-1, 21, 3)
    tokens = gen["tokens"]

    # GIFファイルサイズと再生速度の最適化のため最大36フレームに間引く
    if len(frames_r) > 36:
        idx = np.linspace(0, len(frames_r) - 1, 36).astype(int)
        frames_r = frames_r[idx]
        tokens = [tokens[i] for i in idx]

    fig = plt.figure(figsize=(8.8, 4.4), dpi=130)
    fig.patch.set_facecolor("#0b0f19")
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    ax_bar = fig.add_subplot(1, 2, 2)

    finger_names = ["Thumb\n(Pin7)", "Index\n(Pin6)", "Middle\n(Pin5)", "Ring\n(Pin4)", "Pinky\n(Pin3)"]
    bar_colors = ["#ef4444", "#f59e0b", "#10b981", "#06b6d4", "#8b5cf6"]

    def update(f_idx: int):
        ax3d.cla()
        ax_bar.cla()
        ax3d.set_facecolor("#111827")
        ax_bar.set_facecolor("#111827")

        pts = frames_r[f_idx]
        # 画面で見やすい向きに座標変換 (x, -z, -y)
        xs = pts[:, 0]
        ys = -pts[:, 2]
        zs = -pts[:, 1]

        for i, j in HAND_CONNECTIONS:
            ax3d.plot([xs[i], xs[j]], [ys[i], ys[j]], [zs[i], zs[j]], color="#38bdf8", linewidth=2.6)
        ax3d.scatter(xs, ys, zs, color="#f43f5e", s=28, depthshade=True)

        ax3d.set_xlim(-1.1, 1.1)
        ax3d.set_ylim(-1.1, 1.1)
        ax3d.set_zlim(-1.1, 1.1)
        ax3d.view_init(elev=18, azim=-65 + f_idx * 1.2)
        ax3d.set_xticks([])
        ax3d.set_yticks([])
        ax3d.set_zticks([])
        tok_id = tokens[f_idx] if f_idx < len(tokens) else 0
        ax3d.set_title(
            f"VLA 3D Hand Pose: <pose_{tok_id}>\n({title_en} | Frame {f_idx+1}/{len(frames_r)})",
            color="#f8fafc",
            fontsize=10,
            fontweight="bold",
        )

        ang = compute_finger_flexion_angles(pts)
        bends = [
            float(np.clip(ang[k] / 120.0 * 100.0, 0, 100))
            for k in ("thumb", "index", "middle", "ring", "pinky")
        ]
        bars = ax_bar.barh(finger_names, bends, color=bar_colors, height=0.55)
        ax_bar.set_xlim(0, 115)
        ax_bar.invert_yaxis()
        ax_bar.set_xlabel("uHand Servo Flexion (%)", color="#cbd5e1", fontsize=9, fontweight="bold")
        ax_bar.set_title("uHand Robot Servo Target (%)", color="#f8fafc", fontsize=10, fontweight="bold")
        ax_bar.tick_params(colors="#cbd5e1", labelsize=8)
        ax_bar.grid(True, axis="x", linestyle=":", alpha=0.3, color="#94a3b8")
        for spine in ax_bar.spines.values():
            spine.set_color("#334155")
        for bar, val in zip(bars, bends):
            ax_bar.text(val + 2, bar.get_y() + bar.get_height() / 2, f"{int(round(val))}%", va="center", color="#f8fafc", fontsize=8, fontweight="bold")

    anim = FuncAnimation(fig, update, frames=len(frames_r), interval=90)
    out_gif = os.path.join(ASSETS_DIR, filename)
    anim.save(out_gif, writer=PillowWriter(fps=11))
    plt.close(fig)
    print(f"Saved GIF: {out_gif}")
    return out_gif


def main():
    q_stats = generate_quantizer_mse_study()
    svm_stats = generate_svm_evaluation()
    gif1 = create_vla_motion_gif("ありがとう", "vla_motion_arigatou.gif", "Sign: a-ri-ga-to-u")
    gif2 = create_vla_motion_gif("あいうえお", "vla_motion_aiueo.gif", "Sign: a-i-u-e-o")

    summary = {
        "quantizer_study": q_stats,
        "svm_recognition": svm_stats,
        "gifs": [os.path.basename(gif1), os.path.basename(gif2)],
    }
    with open(os.path.join(PROCESSED_DIR, "research_eval_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("All research assets generated successfully!")


if __name__ == "__main__":
    main()

