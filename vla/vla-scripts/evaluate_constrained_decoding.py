"""Step 2-B: Free Decoding vs Constrained Decoding 比較評価スクリプト.

既存の学習済み LoRA 4モデル (`1-shot / 3-shot / 5-shot / all`, 360-step) を再学習せず、
推論時のデコード方式のみを切り替えて全138件を比較評価する:
  - Free Decoding: 従来の自由生成 (`constrained=False`)
  - Constrained Decoding: 動作接頭辞 ("動作:") の直後6トークンを 256 動作トークンIDのみに制限し、
    6軸分生成するまで EOS / `<|im_end|>` 等を禁止 (`constrained=True`)

出力先: `vla/eval_results_constrained/`（既存 `vla/eval_results/` や `vla/eval_results_phase1/` は上書きしない）

主な評価項目:
  - 文字認識精度・Macro-F1（文字認識パートへの影響も確認）
  - 5指MAE (%pt)・手首MAE (°)・6軸完全一致率
  - 全6軸 ±5 / ±10 / ±15 成功率
  - 文字認識＋6軸動作の同時成功率 (joint_success_tol5 / tol10 / tol15)
  - 無効出力率（全体・動作・文字）
  - 静的(41文字・123件) vs 動的(5文字・15件) 別性能
  - 平均推論時間（実測）
  - **回復遷移分析**: Free Decoding で無効だったサンプルが、Constrained Decoding で何件
    有効化・`tol10_all6`正解・`exact_match_6axis`正解・`joint_success_tol10`正解に改善したか

使い方 (Colab L4 推奨):
  python vla/vla-scripts/evaluate_constrained_decoding.py \\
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
    save_confusion_matrix_outputs,
    save_sample_predictions,
)
from prismatic.vla.materialization import DEFAULT_UNNORM_KEY, load_dataset_statistics, normalize_action


def _slugify(label: str) -> str:
    return re.sub(r"[^A-Za-z0-9_\-]+", "_", label.strip().lower()).strip("_") or "cond"


def compute_transition_stats(
    free_samples: List[Dict[str, Any]],
    cons_samples: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Free で無効だったサンプルが Constrained でどれだけ有効・正解に回復したか集計する。"""
    assert len(free_samples) == len(cons_samples)
    n = len(free_samples)

    free_inv = [i for i, f in enumerate(free_samples) if not f.get("action_valid", False)]
    free_val = [i for i, f in enumerate(free_samples) if f.get("action_valid", False)]

    recovered_valid = sum(1 for i in free_inv if cons_samples[i].get("action_valid", False))
    recovered_tol5 = sum(1 for i in free_inv if cons_samples[i].get("tol5_all6", False))
    recovered_tol10 = sum(1 for i in free_inv if cons_samples[i].get("tol10_all6", False))
    recovered_tol15 = sum(1 for i in free_inv if cons_samples[i].get("tol15_all6", False))
    recovered_em6 = sum(1 for i in free_inv if cons_samples[i].get("exact_match_6axis", False))
    recovered_joint10 = sum(1 for i in free_inv if cons_samples[i].get("joint_success_tol10", False))
    kana_changed = sum(1 for i in range(n) if free_samples[i].get("pred_kana_norm") != cons_samples[i].get("pred_kana_norm"))
    valid_regressed_tol10 = sum(
        1 for i in free_val if free_samples[i].get("tol10_all6", False) and not cons_samples[i].get("tol10_all6", False)
    )

    return {
        "total_samples": n,
        "free_invalid_action_count": len(free_inv),
        "recovered_to_valid_action": recovered_valid,
        "recovered_to_tol5_all6": recovered_tol5,
        "recovered_to_tol10_all6": recovered_tol10,
        "recovered_to_tol15_all6": recovered_tol15,
        "recovered_to_exact_match_6axis": recovered_em6,
        "recovered_to_joint_success_tol10": recovered_joint10,
        "recovered_tol10_rate_among_invalid_pct": (
            round(100.0 * recovered_tol10 / len(free_inv), 2) if free_inv else None
        ),
        "kana_changed_count": kana_changed,
        "free_valid_tol10_regressed_count": valid_regressed_tol10,
    }


def plot_free_vs_constrained(
    summary_df: pd.DataFrame,
    out_png: str,
    lang: str = "ja",
) -> None:
    """Free Decoding vs Constrained Decoding の 4パネル比較グラフ（日英両対応）。"""
    configure_japanese_font()
    is_en = (lang == "en")
    conds = list(dict.fromkeys(summary_df["condition"].tolist()))
    x = np.arange(len(conds))
    w = 0.35

    def _vals(mode: str, col: str) -> List[float]:
        out = []
        for c in conds:
            row = summary_df[(summary_df["condition"] == c) & (summary_df["decoding_mode"] == mode)]
            out.append(float(row.iloc[0][col]) if not row.empty and pd.notna(row.iloc[0][col]) else 0.0)
        return out

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.2), dpi=180)
    (ax1, ax2), (ax3, ax4) = axes

    lbl_free = "Free Decoding (Original)" if is_en else "Free Decoding (従来・自由生成)"
    lbl_cons = "Constrained Decoding (256 Action Tokens)" if is_en else "Constrained Decoding (動作256トークン制約)"

    # 1. 全6軸 ±10 成功率
    ax1.bar(x - w / 2, _vals("free", "tol10_all6_overall_pct"), width=w, label=lbl_free, color="#64748b")
    ax1.bar(x + w / 2, _vals("constrained", "tol10_all6_overall_pct"), width=w, label=lbl_cons, color="#2563eb")
    ax1.set_title("All-6-Axis Success Rate within ±10 (%)" if is_en else "全6軸 ±10 以内 成功率 (%)", fontweight="bold")
    ax1.set_ylabel("% [Higher is Better]" if is_en else "% [高いほど良い]")
    ax1.set_ylim(0, 108)

    # 2. 動作無効出力率
    ax2.bar(x - w / 2, _vals("free", "invalid_rate_action_pct"), width=w, label=lbl_free, color="#ef4444")
    ax2.bar(x + w / 2, _vals("constrained", "invalid_rate_action_pct"), width=w, label=lbl_cons, color="#10b981")
    ax2.set_title("Invalid Action Output Rate (%)" if is_en else "動作トークン無効出力率 (%)", fontweight="bold")
    ax2.set_ylabel("% [Lower is Better]" if is_en else "% [低いほど良い]")
    ax2.set_ylim(0, 108)

    # 3. 5本指平均誤差 (%pt)
    ax3.bar(x - w / 2, _vals("free", "finger_mae_overall_pct"), width=w, label=lbl_free, color="#f59e0b")
    ax3.bar(x + w / 2, _vals("constrained", "finger_mae_overall_pct"), width=w, label=lbl_cons, color="#0ea5e9")
    ax3.set_title("5-Finger Flexion MAE (%pt)" if is_en else "uHand 5本指の平均誤差 (%pt)", fontweight="bold")
    ax3.set_ylabel("MAE (%pt) [Lower is Better]" if is_en else "平均誤差 (%pt) [低いほど良い]")

    # 4. 文字認識＋6軸±10 同時成功率
    ax4.bar(x - w / 2, _vals("free", "joint_success_tol10_overall_pct"), width=w, label=lbl_free, color="#94a3b8")
    ax4.bar(x + w / 2, _vals("constrained", "joint_success_tol10_overall_pct"), width=w, label=lbl_cons, color="#7c3aed")
    ax4.set_title("Joint Success: Kana Correct & 6-Axis ±10 (%)" if is_en else "同時成功率：文字正解 かつ 全6軸±10 (%)", fontweight="bold")
    ax4.set_ylabel("% [Higher is Better]" if is_en else "% [高いほど良い]")
    ax4.set_ylim(0, 108)

    for ax in (ax1, ax2, ax3, ax4):
        ax.set_xticks(x)
        ax.set_xticklabels(conds)
        ax.grid(axis="y", ls="--", alpha=0.35)
        ax.legend(fontsize=8.0)

    fig.suptitle(
        "Free vs. Constrained Decoding (Same Weights, No Retraining, 138 Test Samples)"
        if is_en
        else "Free vs Constrained Decoding 比較（既存重みのまま再学習なし・テスト138件）",
        fontsize=12.5, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    plt.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def evaluate_pair(
    label: str,
    base_model_id: str,
    adapter_dir: str,
    data_root: str,
    out_dir: str,
    max_samples: Optional[int] = None,
    use_quantization: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    test_jsonl = os.path.join(data_root, "test.jsonl")
    records: List[Dict[str, Any]] = []
    with open(test_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    if max_samples and max_samples > 0:
        records = records[:max_samples]

    stats_source_dir = adapter_dir if os.path.exists(os.path.join(adapter_dir, "dataset_statistics.json")) else data_root
    norm_stats = load_dataset_statistics(stats_source_dir)

    vla = UHandVLA(
        base_model_id=base_model_id,
        adapter_dir=adapter_dir,
        stats_path=stats_source_dir,
        use_quantization=use_quantization,
    )
    vla.load()
    assert vla.action_tokenizer is not None

    mode_samples: Dict[str, List[Dict[str, Any]]] = {"free": [], "constrained": []}
    for i, rec in enumerate(records):
        img_path = os.path.join(data_root, rec["image"])
        gt_kana = str(rec["kana"])
        gt_action = np.asarray(rec["action"], dtype=np.float32)
        gt_norm = normalize_action(gt_action, norm_stats, unnorm_key=DEFAULT_UNNORM_KEY)
        gt_tids = vla.action_tokenizer.encode_actions_to_token_ids(gt_norm).tolist()

        for mode_name, is_cons in (("free", False), ("constrained", True)):
            t0 = time.perf_counter()
            pred = vla.predict_sign_dialogue_and_action(
                img_path,
                instruction=rec["instruction"],
                unnorm_key=DEFAULT_UNNORM_KEY,
                constrained=is_cons,
            )
            lat = time.perf_counter() - t0
            mode_samples[mode_name].append({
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
                "true_token_ids": [int(x) for x in gt_tids],
                "pred_token_ids": [int(x) for x in pred["strict_action_token_ids"]],
                "latency_sec": float(lat),
                "raw_text": str(pred["raw_text"]),
            })

        if (i + 1) % 20 == 0 or (i + 1) == len(records):
            fi = sum(1 for r in mode_samples["free"] if not r["action_valid"])
            ci = sum(1 for r in mode_samples["constrained"] if not r["action_valid"])
            print(f"[{label}] {i+1}/{len(records)} | free_inv={fi}/{i+1} | constrained_inv={ci}/{i+1}")

    vla.unload()

    slug = _slugify(label)
    samples_dir = os.path.join(out_dir, "samples")
    cm_dir = os.path.join(out_dir, "confusion_matrices")
    os.makedirs(samples_dir, exist_ok=True)
    os.makedirs(cm_dir, exist_ok=True)

    rows_out: List[Dict[str, Any]] = []
    eval_by_mode: Dict[str, Dict[str, Any]] = {}
    for mode_name in ("free", "constrained"):
        ev = evaluate_sample_records(mode_samples[mode_name])
        eval_by_mode[mode_name] = ev
        save_sample_predictions(
            ev["samples"],
            os.path.join(samples_dir, f"samples_{slug}_{mode_name}.csv"),
            os.path.join(samples_dir, f"samples_{slug}_{mode_name}.json"),
        )
        for cm_lang in ("ja", "en"):
            save_confusion_matrix_outputs(
                np.asarray(ev["confusion_matrix_46x46"], dtype=np.int64),
                np.asarray(ev["confusion_matrix_46x47"], dtype=np.int64),
                title_prefix=f"VLA [{label} / {mode_name}]",
                out_dir=cm_dir,
                slug=f"{slug}_{mode_name}",
                lang=cm_lang,
            )
        rows_out.append(
            flatten_summary_row(
                model_name=f"Qwen2.5-VL-3B (QLoRA-r16, {mode_name})",
                condition=label,
                input_modality="224x224骨格画像（色分け+軌跡+奥行き）+言語指示",
                eval_dict=ev,
                extra={
                    "decoding_mode": mode_name,
                    "adapter_dir": adapter_dir,
                    "latency_scope": "image preprocess + model.generate() + token decode (per sample, excludes model load)",
                },
            )
        )

    trans = compute_transition_stats(eval_by_mode["free"]["samples"], eval_by_mode["constrained"]["samples"])
    trans["condition"] = label
    return rows_out, trans


def main() -> None:
    parser = argparse.ArgumentParser(description="Free Decoding vs Constrained Decoding 比較評価")
    parser.add_argument("--vla_path", default=DEFAULT_BASE_VLM)
    parser.add_argument("--data_root_dir", default=os.path.join(BASE_DIR, "data", "vla_uhand_jsl"))
    parser.add_argument("--out_dir", default=os.path.join(BASE_DIR, "vla", "eval_results_constrained"))
    parser.add_argument("--adapters", nargs="+", required=True, help="形式: ラベル:アダプタパス")
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--no_quantization", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    all_rows: List[Dict[str, Any]] = []
    all_trans: List[Dict[str, Any]] = []

    for spec in args.adapters:
        lbl, path = spec.split(":", 1) if ":" in spec else (os.path.basename(spec.rstrip("/")), spec)
        rows, trans = evaluate_pair(
            label=lbl,
            base_model_id=args.vla_path,
            adapter_dir=path,
            data_root=args.data_root_dir,
            out_dir=args.out_dir,
            max_samples=(args.max_samples if args.max_samples > 0 else None),
            use_quantization=(not args.no_quantization),
        )
        all_rows.extend(rows)
        all_trans.append(trans)

    df_sum = pd.DataFrame(all_rows)
    df_trans = pd.DataFrame(all_trans)
    df_sum.to_csv(os.path.join(args.out_dir, "constrained_vs_free_summary.csv"), index=False, encoding="utf-8-sig")
    df_trans.to_csv(os.path.join(args.out_dir, "recovery_transitions.csv"), index=False, encoding="utf-8-sig")
    with open(os.path.join(args.out_dir, "recovery_transitions.json"), "w", encoding="utf-8") as f:
        json.dump(all_trans, f, ensure_ascii=False, indent=2)

    for lang in ("ja", "en"):
        plot_free_vs_constrained(
            df_sum,
            os.path.join(args.out_dir, f"free_vs_constrained_comparison_{lang}.png"),
            lang=lang,
        )

    meta = collect_reproducibility_metadata(
        base_dir=BASE_DIR,
        script_name="vla/vla-scripts/evaluate_constrained_decoding.py",
        config=vars(args),
    )
    with open(os.path.join(args.out_dir, "run_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("\n=== Free vs Constrained Decoding 比較完了 ===")
    print(df_sum[[
        "condition", "decoding_mode", "char_acc_overall_pct", "finger_mae_overall_pct",
        "tol5_all6_overall_pct", "tol10_all6_overall_pct", "tol15_all6_overall_pct",
        "joint_success_tol10_overall_pct", "invalid_rate_action_pct", "avg_latency_sec"
    ]].to_string(index=False))
    print("\n=== 無効出力からの回復遷移 ===")
    print(df_trans.to_string(index=False))


if __name__ == "__main__":
    main()
