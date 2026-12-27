"""Phase 3 確定分析・3条件比較グラフ・サンプル別相補性分析スクリプト.

入力:
  - `<results_dir>/ablation_input_modality_summary.csv`
  - `<results_dir>/<run_slug>/samples_constrained.json` (および `samples_free.json`)
  - （任意）`<copy_baseline_csv>` (入力値そのまま出力する学習なしベースライン参照線)

出力 (`<results_dir>/analysis/`):
  - `phase3_3cond_comparison_{ja,en}.png` — 3条件比較4パネル（文字正答率・5指MAE・全6軸±10・文字+6軸同時成功）
  - `phase3_complementarity_summary.csv` / `.json` — サンプル単位の相補性分析（imageのみ正解 / numericのみ正解 / 両方正解 / 両方不正解）
  - `phase3_paired_stats.json` — 条件間の McNemar 検定・対応ブートストラップ 95% 信頼区間・Cohen's dz
"""
from __future__ import annotations

import argparse
import json
import os
import sys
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

from prismatic.vla.eval_metrics import configure_japanese_font
from prismatic.vla.stats_analysis import compare_paired_sample_records


def _find_samples_json(results_dir: str, input_mode: str, shot: str, seed: int, decoder: str) -> Optional[str]:
    prefix = f"{input_mode}_{shot}_r16_st360_s{seed}"
    cand = os.path.join(results_dir, prefix, f"samples_{decoder}.json")
    if os.path.exists(cand):
        return cand
    for name in sorted(os.listdir(results_dir)):
        if name.startswith(prefix):
            p = os.path.join(results_dir, name, f"samples_{decoder}.json")
            if os.path.exists(p):
                return p
    return None


def analyze_complementarity(
    results_dir: str,
    shots: List[str],
    seed: int = 42,
    decoder: str = "constrained",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    comp_rows: List[Dict[str, Any]] = []
    paired_stats: Dict[str, Any] = {}

    for sh in shots:
        p_img = _find_samples_json(results_dir, "image_only", sh, seed, decoder)
        p_num = _find_samples_json(results_dir, "numeric_only", sh, seed, decoder)
        p_mix = _find_samples_json(results_dir, "image_plus_numeric", sh, seed, decoder)
        if not (p_img and p_num):
            continue

        s_img = json.load(open(p_img, encoding="utf-8"))
        s_num = json.load(open(p_num, encoding="utf-8"))
        s_mix = json.load(open(p_mix, encoding="utf-8")) if p_mix else None

        m_img = {r["id"]: r for r in s_img}
        m_num = {r["id"]: r for r in s_num}
        m_mix = {r["id"]: r for r in s_mix} if s_mix else {}
        common = sorted(set(m_img) & set(m_num))

        for metric_key, metric_name in (
            ("kana_correct", "character_accuracy"),
            ("tol10_all6", "action_tol10_all6"),
            ("joint_success_tol10", "joint_success_tol10"),
        ):
            only_i = sum(1 for sid in common if m_img[sid].get(metric_key) and not m_num[sid].get(metric_key))
            only_n = sum(1 for sid in common if not m_img[sid].get(metric_key) and m_num[sid].get(metric_key))
            both_ok = sum(1 for sid in common if m_img[sid].get(metric_key) and m_num[sid].get(metric_key))
            both_ng = len(common) - only_i - only_n - both_ok
            mix_ok = (
                sum(1 for sid in common if sid in m_mix and m_mix[sid].get(metric_key))
                if m_mix else None
            )
            union_ok = only_i + only_n + both_ok
            comp_rows.append({
                "condition": sh,
                "seed": seed,
                "decoder": decoder,
                "metric": metric_name,
                "n_samples": len(common),
                "both_correct": both_ok,
                "only_image_correct": only_i,
                "only_numeric_correct": only_n,
                "both_incorrect": both_ng,
                "oracle_union_correct": union_ok,
                "oracle_union_pct": round(100.0 * union_ok / max(1, len(common)), 2),
                "image_plus_numeric_correct": mix_ok,
                "image_plus_numeric_pct": (round(100.0 * mix_ok / max(1, len(common)), 2) if mix_ok is not None else None),
            })

        paired_stats[f"{sh}_img_vs_num"] = compare_paired_sample_records(s_img, s_num, "image_only", "numeric_only")
        if s_mix:
            paired_stats[f"{sh}_img_vs_mix"] = compare_paired_sample_records(s_img, s_mix, "image_only", "image_plus_numeric")
            paired_stats[f"{sh}_num_vs_mix"] = compare_paired_sample_records(s_num, s_mix, "numeric_only", "image_plus_numeric")

    return comp_rows, paired_stats


def plot_3cond_comparison(
    summary_df: pd.DataFrame,
    out_dir: str,
    copy_baseline_mae: Optional[float] = None,
    copy_baseline_tol10: Optional[float] = None,
    decoder: str = "constrained",
) -> List[str]:
    configure_japanese_font()
    os.makedirs(out_dir, exist_ok=True)
    sub = summary_df[summary_df["decoding_mode"] == decoder].copy()
    if sub.empty:
        return []

    shots = ["1shot", "3shot", "5shot", "all"]
    x = np.arange(len(shots))
    modes = [
        ("image_only", "#2563eb", "o", "画像のみ (image_only)", "Image Only (image_only)"),
        ("numeric_only", "#f59e0b", "s", "数値骨格のみ (numeric_only)", "Numeric Only (numeric_only)"),
        ("image_plus_numeric", "#10b981", "^", "画像＋数値骨格 (image_plus_numeric)", "Image + Numeric (image_plus_numeric)"),
    ]

    saved: List[str] = []
    for lang in ("ja", "en"):
        is_en = (lang == "en")
        xlabels = ["1-shot\n(46)", "3-shot\n(138)", "5-shot\n(230)", "All\n(1,012)"] if is_en else ["1-shot\n(46件)", "3-shot\n(138件)", "5-shot\n(230件)", "全件\n(1,012件)"]
        fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.6), dpi=180)
        (ax1, ax2), (ax3, ax4) = axes

        panels = [
            (ax1, "char_acc_overall_pct", "Character Accuracy (%)" if is_en else "文字認識正答率 (%)", "% [↑]", (0, 108), None),
            (ax2, "finger_mae_overall_pct", "5-Finger Flexion MAE (%pt)" if is_en else "5本指平均誤差 (%pt)", "%pt [↓]", None, ("mae", copy_baseline_mae)),
            (ax3, "tol10_all6_overall_pct", "All-6-Axis Success Rate (±10)" if is_en else "全6軸 ±10 以内 成功率 (%)", "% [↑]", (0, 108), ("tol10", copy_baseline_tol10)),
            (ax4, "joint_success_tol10_overall_pct", "Joint Success (Kana & 6-Axis ±10)" if is_en else "同時成功率（文字正解 かつ 6軸±10）", "% [↑]", (0, 108), None),
        ]

        for ax, col, ttl, yl, ylim, ref in panels:
            for mode, color, mk, l_ja, l_en in modes:
                xs, ys, es = [], [], []
                for idx, sh in enumerate(shots):
                    grp = sub[(sub["input_mode"] == mode) & (sub["condition"] == sh)]
                    if grp.empty:
                        continue
                    vals = grp[col].dropna().astype(float).tolist()
                    if vals:
                        xs.append(idx)
                        ys.append(float(np.mean(vals)))
                        es.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
                if xs:
                    ax.errorbar(xs, ys, yerr=es, color=color, marker=mk, lw=2.3, markersize=7, capsize=3, label=(l_en if is_en else l_ja))
            if ref and ref[1] is not None:
                lbl_ref = (
                    f"Copy-Input Baseline ({ref[1]:.1f}{'%' if ref[0]=='tol10' else '%pt'})"
                    if is_en
                    else f"入力値そのままコピー基準 ({ref[1]:.1f}{'%' if ref[0]=='tol10' else '%pt'})"
                )
                ax.axhline(ref[1], color="#64748b", ls=":", lw=1.8, label=lbl_ref)
            ax.set_title(ttl, fontweight="bold")
            ax.set_xticks(x); ax.set_xticklabels(xlabels)
            ax.set_ylabel(yl)
            if ylim:
                ax.set_ylim(*ylim)
            ax.grid(True, ls="--", alpha=0.35)
            ax.legend(fontsize=8.0, loc="best")

        fig.suptitle(
            f"Phase 3 Input Modality Comparison (360-step, LoRA r=16, {decoder})"
            if is_en
            else f"Phase 3 入力モダリティ3条件比較（360-step・LoRA r=16・{decoder}）",
            fontsize=12.8, fontweight="bold", y=1.01,
        )
        plt.tight_layout()
        out_p = os.path.join(out_dir, f"phase3_3cond_comparison_{decoder}_{lang}.png")
        plt.savefig(out_p, bbox_inches="tight")
        plt.close(fig)
        saved.append(out_p)
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3 3条件比較グラフ＆相補性分析")
    parser.add_argument("--results_dir", default=os.path.join(BASE_DIR, "vla", "eval_results_numeric_ablation"))
    parser.add_argument("--copy_baseline_csv", default=os.path.join(BASE_DIR, "vla", "eval_results_numeric_ablation", "copy_input_baseline_summary.csv"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    sum_csv = os.path.join(args.results_dir, "ablation_input_modality_summary.csv")
    if not os.path.exists(sum_csv):
        print("Summary CSV not found:", sum_csv)
        return
    df = pd.read_csv(sum_csv)

    copy_mae, copy_tol10 = None, None
    if args.copy_baseline_csv and os.path.exists(args.copy_baseline_csv):
        cb = pd.read_csv(args.copy_baseline_csv)
        if not cb.empty:
            copy_mae = float(cb.iloc[0]["finger_mae_overall_pct"])
            copy_tol10 = float(cb.iloc[0]["tol10_all6_overall_pct"])

    out_dir = os.path.join(args.results_dir, "analysis")
    os.makedirs(out_dir, exist_ok=True)
    saved_pngs: List[str] = []
    for dec in ("constrained", "free"):
        saved_pngs.extend(plot_3cond_comparison(df, out_dir, copy_mae, copy_tol10, decoder=dec))

    comp_rows, paired_stats = analyze_complementarity(args.results_dir, ["1shot", "3shot", "5shot", "all"], seed=args.seed, decoder="constrained")
    if comp_rows:
        pd.DataFrame(comp_rows).to_csv(os.path.join(out_dir, "phase3_complementarity_summary.csv"), index=False, encoding="utf-8-sig")
        with open(os.path.join(out_dir, "phase3_complementarity_summary.json"), "w", encoding="utf-8") as f:
            json.dump(comp_rows, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "phase3_paired_stats.json"), "w", encoding="utf-8") as f:
        json.dump(paired_stats, f, ensure_ascii=False, indent=2)

    print(f"Analysis complete! Charts={len(saved_pngs)}, Complementarity rows={len(comp_rows)}")
    for p in saved_pngs:
        print("  ", p)


if __name__ == "__main__":
    main()
