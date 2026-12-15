"""Phase 1 厳密 Few-shot VLA 自由生成評価スクリプト (`vla-scripts/evaluate_fewshot.py`).

既存データ・重み・過去結果 (`vla/eval_results/`) を一切上書きせず、
デフォルトでは新しいディレクトリ (`vla/eval_results_phase1/`) へ以下を一括出力する:
  - 自由生成 (`model.generate()`, do_sample=False, Teacher Forcing なし) による厳密評価
  - 無効出力（不足トークン・不正トークン・文字認識失敗）の明示的記録
  - 全体性能 (overall) と有効出力のみ (valid_only) の両立報告
  - 6軸完全一致率・許容誤差内成功率（指 ±10/±15%pt と 手首 ±10°/±15° を分離）
  - 軸別MAE・Macro-F1・静的/動的指文字別評価・平均推論時間・95%信頼区間
  - サンプル単位予測結果 (CSV / JSON)
  - 46x46 混同行列 + 46x47 混同行列 (<UNK>含む) の CSV / PNG
  - 学習曲線・詳細サマリー・軸別誤差・静的vs動的グラフ
  - 再現性メタデータ (Gitコミット・環境・ライブラリ・正規化統計・データハッシュ)

使い方:
  python vla/vla-scripts/evaluate_fewshot.py \\
    --eval_zero_shot \\
    --adapters \\
      1-shot:vla/weights/Qwen2.5-VL-3B-Instruct+uhand_jsl+1shot+r16 \\
      3-shot:vla/weights/Qwen2.5-VL-3B-Instruct+uhand_jsl+3shot+r16 \\
      5-shot:vla/weights/Qwen2.5-VL-3B-Instruct+uhand_jsl+5shot+r16 \\
      all:vla/weights/Qwen2.5-VL-3B-Instruct+uhand_jsl+all+r16
"""
from __future__ import annotations

import argparse
import json
import os
import re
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
from prismatic.vla.eval_metrics import (
    collect_reproducibility_metadata,
    configure_japanese_font,
    evaluate_sample_records,
    flatten_summary_row,
    plot_fewshot_detailed_summary,
    plot_per_axis_errors,
    plot_static_vs_dynamic,
    save_confusion_matrix_outputs,
    save_sample_predictions,
)
from prismatic.vla.materialization import DEFAULT_UNNORM_KEY, load_dataset_statistics, normalize_action


def _slugify(label: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_\-]+", "_", label.strip().lower()).strip("_")
    return s or "cond"


def evaluate_model(
    label: str,
    base_model_id: str,
    adapter_dir: Optional[str],
    data_root: str,
    max_samples: Optional[int] = None,
    use_quantization: bool = True,
    eval_mode: str = "sign_and_action",
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """単一モデルを自由生成 (`model.generate()`) で厳密評価し、(eval_dict, norm_stats) を返す。

    eval_mode:
      - "sign_and_action": 通常の VLA 統一プロンプトで文字認識＋6軸動作トークンを同時評価
      - "kana_only": 0-shot VLM の純粋な文字認識能力を動作トークン出力から切り離して評価
    """
    test_jsonl = os.path.join(data_root, "test.jsonl")
    records: List[Dict[str, Any]] = []
    with open(test_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    if max_samples and max_samples > 0:
        records = records[:max_samples]

    # 学習時に保存された正規化統計を最優先で維持する
    stats_source_dir = data_root
    if adapter_dir and os.path.exists(os.path.join(adapter_dir, "dataset_statistics.json")):
        stats_source_dir = adapter_dir
    norm_stats = load_dataset_statistics(stats_source_dir)

    vla = UHandVLA(
        base_model_id=base_model_id,
        adapter_dir=adapter_dir,
        stats_path=stats_source_dir,
        use_quantization=use_quantization,
    )
    vla.load()
    assert vla.action_tokenizer is not None

    sample_records: List[Dict[str, Any]] = []
    for i, rec in enumerate(records):
        img_path = os.path.join(data_root, rec["image"])
        gt_kana = str(rec["kana"])
        gt_action = np.asarray(rec["action"], dtype=np.float32)
        gt_norm = normalize_action(gt_action, norm_stats, unnorm_key=DEFAULT_UNNORM_KEY)
        gt_token_ids = vla.action_tokenizer.encode_actions_to_token_ids(gt_norm).tolist()

        t0 = time.time()
        if eval_mode == "kana_only":
            pred = vla.predict_sign_kana_only(img_path)
        else:
            pred = vla.predict_sign_dialogue_and_action(
                img_path,
                instruction=rec["instruction"],
                unnorm_key=DEFAULT_UNNORM_KEY,
            )
        latency = time.time() - t0

        sample_records.append({
            "id": str(rec.get("id", f"sample_{i}")),
            "kana": gt_kana,
            "romaji": str(rec.get("romaji", "")),
            "is_dynamic": bool(rec.get("is_dynamic", False)),
            "pred_kana": pred["pred_kana"],
            "kana_valid": bool(pred["kana_valid"]),
            "action_valid": bool(pred["action_valid"]),
            "is_valid": bool(pred["is_valid"]),
            "n_valid_action_tokens": int(pred["n_valid_action_tokens"]),
            "invalid_reason": str(pred["invalid_reason"]),
            "true_action": [float(x) for x in gt_action.tolist()],
            "pred_action": [float(x) for x in pred["action"]],
            "true_token_ids": [int(x) for x in gt_token_ids],
            "pred_token_ids": [int(x) for x in pred["strict_action_token_ids"]],
            "latency_sec": float(latency),
            "raw_text": str(pred["raw_text"]),
        })

        if (i + 1) % 20 == 0 or (i + 1) == len(records):
            hits = sum(1 for r in sample_records if r["pred_kana"] == r["kana"] and r["kana_valid"])
            if eval_mode == "kana_only":
                k_val = sum(1 for r in sample_records if r["kana_valid"])
                print(
                    f"[{label}] {i+1}/{len(records)} | "
                    f"char_acc={100.0*hits/(i+1):.1f}% | "
                    f"kana_valid={100.0*k_val/(i+1):.1f}% (kana-only 0-shot)"
                )
            else:
                inv = sum(1 for r in sample_records if not r["is_valid"])
                f_mae = np.mean([
                    np.mean(np.abs(np.asarray(r["pred_action"][:5]) - np.asarray(r["true_action"][:5])))
                    for r in sample_records
                ])
                print(
                    f"[{label}] {i+1}/{len(records)} | "
                    f"char_acc={100.0*hits/(i+1):.1f}% | "
                    f"finger_mae={f_mae:.2f}%pt | "
                    f"invalid={100.0*inv/(i+1):.1f}%"
                )

    vla.unload()

    eval_dict = evaluate_sample_records(sample_records)
    eval_dict["condition"] = label
    eval_dict["eval_mode"] = eval_mode
    eval_dict["adapter_dir"] = adapter_dir or "(zero-shot)"
    eval_dict["stats_source_dir"] = stats_source_dir
    eval_dict["evaluation_protocol"] = (
        "free_generation_kana_only (model.generate, do_sample=False, character recognition separated from action tokens)"
        if eval_mode == "kana_only"
        else "free_generation (model.generate, do_sample=False, no teacher forcing)"
    )
    return eval_dict, norm_stats


def plot_training_curves(
    adapter_jobs: List[Tuple[str, Optional[str]]],
    out_dir: str,
) -> Dict[str, Any]:
    """各ショットの train_summary.json（Teacher Forcing 学習履歴）から推移グラフを生成する。"""
    configure_japanese_font()
    series: List[Tuple[str, Dict[str, Any], List[Dict[str, Any]]]] = []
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
                series.append((lbl, data, hist))
        except Exception:
            continue

    if not series:
        return {"generated": False}

    def smooth(vals: List[float], win: int = 3) -> np.ndarray:
        arr = np.asarray(vals, dtype=np.float32)
        return np.array([arr[max(0, i - win + 1) : i + 1].mean() for i in range(len(arr))])

    colors = ["#f59e0b", "#10b981", "#2563eb", "#7c3aed", "#ef4444"]
    combined_pngs: Dict[str, str] = {}
    per_shot_pngs: List[str] = []

    for lang in ("ja", "en"):
        is_en = (lang == "en")
        sfx = "_en" if is_en else "_ja"
        fig, (ax_l, ax_a, ax_m) = plt.subplots(1, 3, figsize=(15.0, 4.5), dpi=180)
        for idx, (lbl, data, hist) in enumerate(series):
            col = colors[idx % len(colors)]
            steps = [int(h["step"]) for h in hist]
            losses = [float(h["loss"]) for h in hist]
            accs = [float(h["action_accuracy"]) * 100.0 for h in hist]
            maes = [float(h["uhand_mae_pct"]) for h in hist]
            n_train = data.get("num_train_samples", "?")
            legend_lbl = f"{lbl} ({n_train} samples)" if is_en else f"{lbl} ({n_train}件)"

            ax_l.plot(steps, losses, color=col, alpha=0.22, lw=1.0)
            ax_l.plot(steps, smooth(losses), color=col, lw=2.2, label=legend_lbl)
            ax_a.plot(steps, accs, color=col, alpha=0.22, lw=1.0)
            ax_a.plot(steps, smooth(accs), color=col, lw=2.2, label=legend_lbl)
            ax_m.plot(steps, maes, color=col, alpha=0.22, lw=1.0)
            ax_m.plot(steps, smooth(maes), color=col, lw=2.2, label=legend_lbl)

            f2, (sa1, sa2) = plt.subplots(1, 2, figsize=(11.5, 3.9), dpi=160)
            f2.suptitle(
                f"{legend_lbl} Training Curve (Teacher Forcing, {steps[-1]} steps)"
                if is_en
                else f"{legend_lbl} 学習推移（Teacher Forcing・{steps[-1]}ステップ）",
                fontsize=12, fontweight="bold",
            )
            sa1.plot(steps, losses, color="#ef4444", alpha=0.25, lw=1.2, label=("Raw" if is_en else "生データ"))
            sa1.plot(steps, smooth(losses), color="#dc2626", lw=2.3, label=("Moving Avg" if is_en else "移動平均"))
            sa1.set_title("Training Loss" if is_en else "学習損失 (Loss)")
            sa1.set_xlabel("Training Steps" if is_en else "学習ステップ数")
            sa1.set_ylabel("Loss [Lower is Better]" if is_en else "Loss [低いほど良い]")
            sa1.grid(True, ls="--", alpha=0.35); sa1.legend(fontsize=8.5)

            sa2.plot(steps, accs, color="#3b82f6", alpha=0.25, lw=1.2)
            sa2.plot(steps, smooth(accs), color="#2563eb", lw=2.3, label=("Action Token Acc (%) [↑]" if is_en else "Action Token 一致率 (%) [↑]"))
            sa2.plot(steps, maes, color="#10b981", alpha=0.25, lw=1.2)
            sa2.plot(steps, smooth(maes), color="#059669", lw=2.0, ls="--", label=("Approx. MAE (%) [↓]" if is_en else "近似誤差 (%) [↓]"))
            sa2.set_title("Action Accuracy & Approx. MAE (TF)" if is_en else "学習時 Action 一致率 & 近似誤差")
            sa2.set_xlabel("Training Steps" if is_en else "学習ステップ数")
            sa2.set_ylabel("Percentage (%)" if is_en else "割合 (%)")
            sa2.set_ylim(0, 105); sa2.grid(True, ls="--", alpha=0.35); sa2.legend(fontsize=8.5)
            plt.tight_layout()
            p_shot = os.path.join(out_dir, f"curve_{_slugify(lbl)}{sfx}.png")
            f2.savefig(p_shot, bbox_inches="tight")
            plt.close(f2)
            per_shot_pngs.append(p_shot)

        ax_l.set_title("Training Loss" if is_en else "学習損失 (Loss)", fontweight="bold")
        ax_l.set_xlabel("Training Steps" if is_en else "学習ステップ数")
        ax_l.set_ylabel("Loss [Lower is Better]" if is_en else "Loss [低いほど良い]")
        ax_a.set_title("Action Token Accuracy (TF)" if is_en else "学習時 Action Token 一致率 (TF)", fontweight="bold")
        ax_a.set_xlabel("Training Steps" if is_en else "学習ステップ数")
        ax_a.set_ylabel("Accuracy (%) [↑]" if is_en else "一致率 (%) [↑]"); ax_a.set_ylim(0, 105)
        ax_m.set_title("Approx. Action MAE (TF)" if is_en else "学習時 近似誤差 (TF)", fontweight="bold")
        ax_m.set_xlabel("Training Steps" if is_en else "学習ステップ数")
        ax_m.set_ylabel("Approx. MAE (%) [↓]" if is_en else "近似誤差 (%) [↓]")
        for ax in (ax_l, ax_a, ax_m):
            ax.grid(True, ls="--", alpha=0.35); ax.legend(fontsize=8.5)

        fig.suptitle(
            "Training Progress (Teacher Forcing — Distinct from Free-Generation Test)"
            if is_en
            else "学習時ステップ推移（Teacher Forcing・自由生成テストとは別指標）",
            fontsize=12.5, fontweight="bold", y=1.02,
        )
        plt.tight_layout()
        combined_png = os.path.join(out_dir, f"training_curves{sfx}.png")
        plt.savefig(combined_png, bbox_inches="tight")
        plt.close(fig)
        combined_pngs[lang] = combined_png

    return {"generated": True, "combined_pngs": combined_pngs, "per_shot_pngs": per_shot_pngs}


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1: OpenVLA互換 厳密自由生成評価")
    parser.add_argument("--vla_path", default=DEFAULT_BASE_VLM)
    parser.add_argument("--data_root_dir", default=os.path.join(BASE_DIR, "data", "vla_uhand_jsl"))
    parser.add_argument("--out_dir", default=os.path.join(BASE_DIR, "vla", "eval_results_phase1"))
    parser.add_argument("--eval_zero_shot", action="store_true")
    parser.add_argument("--adapters", nargs="*", default=[], help="形式: ラベル:アダプタパス (例: 1-shot:vla/weights/xxx)")
    parser.add_argument("--max_samples", type=int, default=0, help="0ならテスト全138件評価（スモークテスト時は 5 等）")
    parser.add_argument("--no_quantization", action="store_true")
    parser.add_argument("--plot_only", action="store_true", help="推論をスキップして学習曲線グラフのみ生成")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    jobs: List[Tuple[str, Optional[str], str]] = []
    if args.eval_zero_shot:
        # 0-shot は「文字認識専用」と「VLA統一（文字＋動作）」を分けて評価する
        jobs.append(("0-shot (VLM文字専用)", None, "kana_only"))
        jobs.append(("0-shot (VLA統一)", None, "sign_and_action"))
    for spec in args.adapters:
        if ":" in spec:
            lbl, path = spec.split(":", 1)
            jobs.append((lbl, path, "sign_and_action"))
        else:
            jobs.append((os.path.basename(spec.rstrip("/")), spec, "sign_and_action"))

    if not jobs:
        print("評価対象を指定してください (--eval_zero_shot や --adapters 1-shot:path ...)")
        return

    curve_info = plot_training_curves([(lbl, p) for lbl, p, _ in jobs], args.out_dir)
    if args.plot_only:
        print("Plot only complete:", curve_info)
        return

    condition_evals: List[Tuple[str, Dict[str, Any]]] = []
    action_capable_evals: List[Tuple[str, Dict[str, Any]]] = []
    summary_rows: List[Dict[str, Any]] = []
    all_summaries_json: Dict[str, Any] = {}
    last_norm_stats: Optional[Dict[str, Any]] = None

    samples_dir = os.path.join(args.out_dir, "samples")
    cm_dir = os.path.join(args.out_dir, "confusion_matrices")
    os.makedirs(samples_dir, exist_ok=True)
    os.makedirs(cm_dir, exist_ok=True)

    for lbl, path, eval_mode in jobs:
        eval_dict, norm_stats = evaluate_model(
            label=lbl,
            base_model_id=args.vla_path,
            adapter_dir=path,
            data_root=args.data_root_dir,
            max_samples=(args.max_samples if args.max_samples > 0 else None),
            use_quantization=(not args.no_quantization),
            eval_mode=eval_mode,
        )
        last_norm_stats = norm_stats
        slug = _slugify(lbl)

        # サンプル単位予測結果 (CSV & JSON)
        save_sample_predictions(
            eval_dict["samples"],
            os.path.join(samples_dir, f"samples_vla_{slug}.csv"),
            os.path.join(samples_dir, f"samples_vla_{slug}.json"),
        )

        # 46x46 & 46x47 混同行列 (CSV & 日英 PNG)
        for cm_lang in ("ja", "en"):
            save_confusion_matrix_outputs(
                np.asarray(eval_dict["confusion_matrix_46x46"], dtype=np.int64),
                np.asarray(eval_dict["confusion_matrix_46x47"], dtype=np.int64),
                title_prefix=f"VLA [{lbl}]",
                out_dir=cm_dir,
                slug=f"vla_{slug}",
                lang=cm_lang,
            )

        condition_evals.append((lbl, eval_dict))
        if eval_mode != "kana_only":
            action_capable_evals.append((lbl, eval_dict))
        summary_rows.append(
            flatten_summary_row(
                model_name=f"Qwen2.5-VL-3B ({'0-shot' if path is None else 'QLoRA-r16'})",
                condition=lbl,
                input_modality="224x224骨格画像（色分け+軌跡+奥行き）+言語指示",
                eval_dict=eval_dict,
                extra={
                    "eval_task": eval_mode,
                    "adapter_dir": path or "(zero-shot)",
                    "protocol": "free_generation",
                },
            )
        )
        # 集計 JSON にはサンプル生配列と巨大行列を除いてコンパクトに保存（サンプルと行列は別ファイルに完全保存）
        compact = {k: v for k, v in eval_dict.items() if k not in ("samples", "confusion_matrix_46x46", "confusion_matrix_46x47")}
        all_summaries_json[lbl] = compact

    summary_csv = os.path.join(args.out_dir, "summary_vla_phase1.csv")
    summary_json = os.path.join(args.out_dir, "summary_vla_phase1.json")
    pd.DataFrame(summary_rows).to_csv(summary_csv, index=False, encoding="utf-8-sig")
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(all_summaries_json, f, ensure_ascii=False, indent=2)

    # グラフ一括生成（日本語版・英語版の両方を出力）
    for lang in ("ja", "en"):
        sfx = f"_{lang}"
        plot_fewshot_detailed_summary(
            condition_evals,
            os.path.join(args.out_dir, f"fewshot_vla_detailed_summary{sfx}.png"),
            lang=lang,
        )
        plot_per_axis_errors(
            action_capable_evals or condition_evals,
            os.path.join(args.out_dir, f"per_axis_error_vla{sfx}.png"),
            lang=lang,
        )
        plot_static_vs_dynamic(
            condition_evals,
            os.path.join(args.out_dir, f"static_vs_dynamic_vla{sfx}.png"),
            lang=lang,
        )

    # 再現性メタデータ保存
    meta = collect_reproducibility_metadata(
        base_dir=BASE_DIR,
        script_name="vla/vla-scripts/evaluate_fewshot.py",
        config={
            "vla_path": args.vla_path,
            "data_root_dir": args.data_root_dir,
            "out_dir": args.out_dir,
            "jobs": [(lbl, p or "(zero-shot)", m) for lbl, p, m in jobs],
            "max_samples": args.max_samples,
            "use_quantization": not args.no_quantization,
            "generation_kwargs": {"max_new_tokens": 24, "do_sample": False},
            "evaluation_protocol": "free_generation (no teacher forcing; 0-shot separated into kana_only vs sign_and_action)",
        },
        dataset_files={
            "test_jsonl": os.path.join(args.data_root_dir, "test.jsonl"),
            "dataset_statistics": os.path.join(args.data_root_dir, "dataset_statistics.json"),
        },
        norm_stats=last_norm_stats,
    )
    meta_path = os.path.join(args.out_dir, "run_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("\n=== Phase 1 厳密自由生成評価 完了 ===")
    print(f"  Summary CSV : {summary_csv}")
    print(f"  Summary JSON: {summary_json}")
    print(f"  Samples Dir : {samples_dir}")
    print(f"  CM Dir      : {cm_dir}")
    print(f"  Metadata    : {meta_path}")


if __name__ == "__main__":
    main()
