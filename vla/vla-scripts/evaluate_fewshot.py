"""Few-shot データ効率比較評価スクリプト (`vla-scripts/evaluate_fewshot.py`).

未知テストセット (`data/vla_uhand_jsl/test.jsonl`) 上で、
  - 0-shot（LoRA学習前のベース VLM）
  - 1-shot / 3-shot / 5-shot / all（LoRA学習後の uHand VLA）
を一括評価し、論文用の比較表 (JSON/CSV) とグラフ (PNG) を自動生成します。

評価指標:
  1. sign_accuracy (%):      手話文字（言語）の正答率 (Vision -> Language)
  2. action_l1_loss:         OpenVLA 互換の正規化アクション L1 誤差 ([-1, 1])
  3. uhand_finger_mae (%):   uHand 5本指サーボ曲げ率の平均絶対誤差 (0〜100%)
  4. avg_latency_sec:        1フレームあたりの推論時間（秒）

使い方:
  python vla/vla-scripts/evaluate_fewshot.py --eval_zero_shot --adapters 1shot:vla/weights/... 3shot:vla/weights/...
"""
import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VLA_DIR = os.path.join(BASE_DIR, "vla")
if VLA_DIR not in sys.path:
    sys.path.insert(0, VLA_DIR)

from modeling_uhand_vla import DEFAULT_BASE_VLM, UHandVLA
from prismatic.vla.materialization import DEFAULT_UNNORM_KEY, load_dataset_statistics, normalize_action


def evaluate_model(
    label: str,
    base_model_id: str,
    adapter_dir: Optional[str],
    data_root: str,
    max_samples: Optional[int] = None,
    use_quantization: bool = True,
) -> Dict[str, Any]:
    test_jsonl = os.path.join(data_root, "test.jsonl")
    norm_stats = load_dataset_statistics(data_root)
    records: List[Dict[str, Any]] = []
    with open(test_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    if max_samples and max_samples > 0:
        records = records[:max_samples]

    vla = UHandVLA(
        base_model_id=base_model_id,
        adapter_dir=adapter_dir,
        stats_path=data_root,
        use_quantization=use_quantization,
    )
    vla.load()

    sign_correct = 0
    l1_list: List[float] = []
    finger_mae_list: List[float] = []
    latencies: List[float] = []
    per_char_hits: Dict[str, List[int]] = {}

    for i, rec in enumerate(records):
        img_path = os.path.join(data_root, rec["image"])
        gt_kana = str(rec["kana"])
        gt_action = np.asarray(rec["action"], dtype=np.float32)

        t0 = time.time()
        pred = vla.predict_sign_dialogue_and_action(img_path, instruction=rec["instruction"], unnorm_key=DEFAULT_UNNORM_KEY)
        latencies.append(time.time() - t0)

        pred_kana = pred["pred_kana"]
        pred_action = np.asarray(pred["action"], dtype=np.float32)

        hit = int(pred_kana == gt_kana)
        sign_correct += hit
        per_char_hits.setdefault(gt_kana, []).append(hit)

        gt_norm = normalize_action(gt_action, norm_stats, unnorm_key=DEFAULT_UNNORM_KEY)
        pred_norm = normalize_action(pred_action, norm_stats, unnorm_key=DEFAULT_UNNORM_KEY)
        l1_list.append(float(np.abs(pred_norm - gt_norm).mean()))
        finger_mae_list.append(float(np.abs(pred_action[:5] - gt_action[:5]).mean()))

        if (i + 1) % 20 == 0 or (i + 1) == len(records):
            print(f"[{label}] {i+1}/{len(records)} | sign_acc={100*sign_correct/(i+1):.1f}% | finger_mae={np.mean(finger_mae_list):.2f}%")

    vla.unload()

    return {
        "condition": label,
        "adapter_dir": adapter_dir or "(zero-shot)",
        "num_samples": len(records),
        "sign_accuracy_pct": round(100.0 * sign_correct / max(1, len(records)), 2),
        "action_l1_loss": round(float(np.mean(l1_list)) if l1_list else 0.0, 4),
        "uhand_finger_mae_pct": round(float(np.mean(finger_mae_list)) if finger_mae_list else 0.0, 2),
        "avg_latency_sec": round(float(np.mean(latencies)) if latencies else 0.0, 3),
        "per_char_accuracy": {k: round(100.0 * float(np.mean(v)), 1) for k, v in per_char_hits.items()},
    }


def plot_fewshot_results(results: List[Dict[str, Any]], out_png: str) -> None:
    labels = [r["condition"] for r in results]
    accs = [r["sign_accuracy_pct"] for r in results]
    maes = [r["uhand_finger_mae_pct"] for r in results]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=150)

    ax1.bar(labels, accs, color=["#64748b"] + ["#3b82f6"] * max(0, len(labels) - 1))
    ax1.set_title("Sign Recognition Accuracy (Vision -> Language)")
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_ylim(0, 105)
    for i, v in enumerate(accs):
        ax1.text(i, v + 2, f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold")

    ax2.bar(labels, maes, color=["#ef4444"] + ["#10b981"] * max(0, len(labels) - 1))
    ax2.set_title("uHand 5-Finger Action Error (Vision+Lang -> Action)")
    ax2.set_ylabel("Finger Bend MAE (%)  [Lower is Better]")
    for i, v in enumerate(maes):
        ax2.text(i, v + 0.6, f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold")

    plt.tight_layout()
    plt.savefig(out_png)
    plt.close(fig)


def plot_training_curves(adapter_jobs: List[Tuple[str, Optional[str]]], out_png: str) -> bool:
    """各ショットの train_summary.json からステップ推移（Loss / Action精度 / 指誤差）を折れ線グラフ化する。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    series: List[Tuple[str, List[Dict[str, Any]]]] = []
    for lbl, path in adapter_jobs:
        if not path:
            continue
        summary_path = os.path.join(path, "train_summary.json")
        if not os.path.exists(summary_path):
            continue
        try:
            with open(summary_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            hist = data.get("history") or []
            if hist:
                series.append((lbl, hist))
        except Exception:
            continue

    if not series:
        return False

    def smooth(vals: List[float], win: int = 3) -> np.ndarray:
        arr = np.asarray(vals, dtype=np.float32)
        if len(arr) < win:
            return arr
        out = np.empty_like(arr)
        for i in range(len(arr)):
            lo = max(0, i - win + 1)
            out[i] = float(np.mean(arr[lo : i + 1]))
        return out

    colors = ["#f59e0b", "#10b981", "#3b82f6", "#8b5cf6", "#ef4444"]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3), dpi=180)
    ax_loss, ax_acc, ax_mae = axes

    for idx, (lbl, hist) in enumerate(series):
        col = colors[idx % len(colors)]
        steps = [int(h["step"]) for h in hist]
        losses = [float(h["loss"]) for h in hist]
        accs = [float(h["action_accuracy"]) * 100.0 for h in hist]
        maes = [float(h["uhand_mae_pct"]) for h in hist]

        ax_loss.plot(steps, losses, color=col, alpha=0.22, linewidth=1.0)
        ax_loss.plot(steps, smooth(losses), color=col, linewidth=2.2, label=lbl)

        ax_acc.plot(steps, accs, color=col, alpha=0.22, linewidth=1.0)
        ax_acc.plot(steps, smooth(accs), color=col, linewidth=2.2, label=lbl)

        ax_mae.plot(steps, maes, color=col, alpha=0.22, linewidth=1.0)
        ax_mae.plot(steps, smooth(maes), color=col, linewidth=2.2, label=lbl)

    ax_loss.set_title("Training Loss vs. Step")
    ax_loss.set_xlabel("Step")
    ax_loss.set_ylabel("Loss  [Lower is Better]")
    ax_loss.grid(True, linestyle="--", alpha=0.35)
    ax_loss.legend(frameon=True, fontsize=8.5)

    ax_acc.set_title("Action Token Accuracy vs. Step")
    ax_acc.set_xlabel("Step")
    ax_acc.set_ylabel("Accuracy (%)  [Higher is Better]")
    ax_acc.set_ylim(0, 105)
    ax_acc.grid(True, linestyle="--", alpha=0.35)
    ax_acc.legend(frameon=True, fontsize=8.5)

    ax_mae.set_title("uHand Finger Error vs. Step")
    ax_mae.set_xlabel("Step")
    ax_mae.set_ylabel("Finger Bend MAE (%)  [Lower is Better]")
    ax_mae.grid(True, linestyle="--", alpha=0.35)
    ax_mae.legend(frameon=True, fontsize=8.5)

    plt.tight_layout()
    plt.savefig(out_png)
    plt.close(fig)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="0-shot vs Few-shot LoRA VLA 比較評価")
    parser.add_argument("--vla_path", default=DEFAULT_BASE_VLM)
    parser.add_argument("--data_root_dir", default=os.path.join(BASE_DIR, "data", "vla_uhand_jsl"))
    parser.add_argument("--out_dir", default=os.path.join(BASE_DIR, "vla", "eval_results"))
    parser.add_argument("--eval_zero_shot", action="store_true")
    parser.add_argument("--adapters", nargs="*", default=[], help="形式: ラベル:アダプタパス (例: 1shot:vla/weights/xxx)")
    parser.add_argument("--max_samples", type=int, default=0, help="0ならテスト全件評価")
    parser.add_argument("--no_quantization", action="store_true")
    parser.add_argument("--plot_only", action="store_true", help="推論をスキップしてステップ推移グラフのみ生成")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    jobs: List[Tuple[str, Optional[str]]] = []
    if args.eval_zero_shot:
        jobs.append(("0-shot (Base)", None))
    for spec in args.adapters:
        if ":" in spec:
            lbl, path = spec.split(":", 1)
            jobs.append((lbl, path))
        else:
            jobs.append((os.path.basename(spec.rstrip("/")), spec))

    if not jobs:
        print("評価対象を指定してください (--eval_zero_shot や --adapters 1shot:path ...)")
        return

    curves_png_path = os.path.join(args.out_dir, "training_curves.png")
    if args.plot_only:
        ok = plot_training_curves(jobs, curves_png_path)
        print(f"Curves: {curves_png_path}" if ok else "train_summary.json が見つかりませんでした")
        return

    results: List[Dict[str, Any]] = []
    for lbl, path in jobs:
        res = evaluate_model(
            label=lbl,
            base_model_id=args.vla_path,
            adapter_dir=path,
            data_root=args.data_root_dir,
            max_samples=(args.max_samples if args.max_samples > 0 else None),
            use_quantization=(not args.no_quantization),
        )
        results.append(res)

    json_path = os.path.join(args.out_dir, "fewshot_vla_results.json")
    csv_path = os.path.join(args.out_dir, "fewshot_vla_results.csv")
    png_path = os.path.join(args.out_dir, "fewshot_vla_comparison.png")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    pd.DataFrame([{k: v for k, v in r.items() if k != "per_char_accuracy"} for r in results]).to_csv(csv_path, index=False)
    plot_fewshot_results(results, png_path)
    curves_ok = plot_training_curves(jobs, curves_png_path)

    print("\n=== Few-shot VLA 評価完了 ===")
    print(f"  JSON  : {json_path}")
    print(f"  CSV   : {csv_path}")
    print(f"  Chart : {png_path}")
    if curves_ok:
        print(f"  Curves: {curves_png_path}")


if __name__ == "__main__":
    main()
