"""Constrained Decoding 比較結果から要求された 8種類の日英グラフ (計16枚) を出力するスクリプト.

8種類のグラフ:
  1. 6軸動作成功率の比較 (tol5 / tol10 / tol15)
  2. 無効出力率の比較
  3. 5指MAEの比較
  4. 文字・動作同時成功率の比較 (joint_success_tol10)
  5. 無効出力からの回復件数
  6. 指別・手首別の誤差
  7. 静的・動的指文字の比較
  8. 推論時間の比較
"""
from __future__ import annotations

import os
import sys
from typing import List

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


def generate_all_8_charts(in_dir: str, out_dir: str) -> List[str]:
    configure_japanese_font()
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(os.path.join(in_dir, "constrained_vs_free_summary.csv"))
    tr = pd.read_csv(os.path.join(in_dir, "recovery_transitions.csv"))

    conds = list(dict.fromkeys(df["condition"].tolist()))
    x = np.arange(len(conds))
    w = 0.36
    saved: List[str] = []

    def _vals(mode: str, col: str) -> List[float]:
        out = []
        for c in conds:
            row = df[(df["condition"] == c) & (df["decoding_mode"] == mode)]
            out.append(float(row.iloc[0][col]) if not row.empty and pd.notna(row.iloc[0][col]) else 0.0)
        return out

    def _bar_save(fname: str, draw_fn) -> None:
        fig, ax = plt.subplots(figsize=(9.2, 4.6), dpi=180)
        draw_fn(fig, ax)
        plt.tight_layout()
        p = os.path.join(out_dir, fname)
        plt.savefig(p, bbox_inches="tight")
        plt.close(fig)
        saved.append(p)

    for lang in ("ja", "en"):
        is_en = (lang == "en")
        lbl_free = "Free Decoding (Original)" if is_en else "通常生成 (Free)"
        lbl_cons = "Constrained Decoding (256 Action)" if is_en else "制約付き生成 (Constrained)"

        # 1. 6軸動作成功率の比較 (tol5 / tol10 / tol15)
        fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.5), dpi=180)
        for ax, col, ttl in zip(
            axes,
            ("tol5_all6_overall_pct", "tol10_all6_overall_pct", "tol15_all6_overall_pct"),
            (("±5", "±10", "±15")),
        ):
            vf, vc = _vals("free", col), _vals("constrained", col)
            b1 = ax.bar(x - w / 2, vf, w, label=lbl_free, color="#64748b")
            b2 = ax.bar(x + w / 2, vc, w, label=lbl_cons, color="#2563eb")
            ax.bar_label(b1, fmt="%.1f", fontsize=7.5, padding=2)
            ax.bar_label(b2, fmt="%.1f", fontsize=7.5, padding=2)
            ax.set_title(f"6-Axis Success ({ttl})" if is_en else f"全6軸成功率 ({ttl}以内)", fontweight="bold")
            ax.set_xticks(x); ax.set_xticklabels(conds)
            ax.set_ylim(0, 108); ax.set_ylabel("% [↑]"); ax.grid(axis="y", ls="--", alpha=0.35)
            ax.legend(fontsize=7.5)
        fig.suptitle(
            "6-Axis Action Success Rate: Free vs. Constrained Decoding" if is_en else "6軸動作成功率の比較（通常生成 vs 制約付き生成）",
            fontsize=12.5, fontweight="bold", y=1.02,
        )
        plt.tight_layout()
        p1 = os.path.join(out_dir, f"01_action_success_rate_{lang}.png")
        plt.savefig(p1, bbox_inches="tight"); plt.close(fig); saved.append(p1)

        # 2. 無効出力率の比較
        def _draw2(_, ax):
            vf, vc = _vals("free", "invalid_rate_action_pct"), _vals("constrained", "invalid_rate_action_pct")
            b1 = ax.bar(x - w / 2, vf, w, label=lbl_free, color="#ef4444")
            b2 = ax.bar(x + w / 2, vc, w, label=lbl_cons, color="#10b981")
            ax.bar_label(b1, fmt="%.1f%%", fontsize=8, padding=2)
            ax.bar_label(b2, fmt="%.1f%%", fontsize=8, padding=2)
            ax.set_title("Invalid Action Output Rate: Free vs. Constrained" if is_en else "動作トークン無効出力率の比較", fontweight="bold")
            ax.set_xticks(x); ax.set_xticklabels(conds); ax.set_ylim(0, 45)
            ax.set_ylabel("Invalid Rate (%) [Lower is Better]" if is_en else "無効出力率 (%) [低いほど良い]")
            ax.grid(axis="y", ls="--", alpha=0.35); ax.legend(fontsize=9)
        _bar_save(f"02_invalid_rate_{lang}.png", _draw2)

        # 3. 5指MAEの比較
        def _draw3(_, ax):
            vf, vc = _vals("free", "finger_mae_overall_pct"), _vals("constrained", "finger_mae_overall_pct")
            b1 = ax.bar(x - w / 2, vf, w, label=lbl_free, color="#f59e0b")
            b2 = ax.bar(x + w / 2, vc, w, label=lbl_cons, color="#0ea5e9")
            ax.bar_label(b1, fmt="%.1f", fontsize=8, padding=2)
            ax.bar_label(b2, fmt="%.1f", fontsize=8, padding=2)
            ax.set_title("5-Finger Flexion MAE (%pt): Free vs. Constrained" if is_en else "5本指平均誤差 (%pt) の比較", fontweight="bold")
            ax.set_xticks(x); ax.set_xticklabels(conds); ax.set_ylim(0, max(vf + vc) * 1.18)
            ax.set_ylabel("MAE (%pt) [Lower is Better]" if is_en else "平均絶対誤差 (%pt) [低いほど良い]")
            ax.grid(axis="y", ls="--", alpha=0.35); ax.legend(fontsize=9)
        _bar_save(f"03_finger_mae_{lang}.png", _draw3)

        # 4. 文字・動作同時成功率 (joint_success_tol10)
        def _draw4(_, ax):
            vf, vc = _vals("free", "joint_success_tol10_overall_pct"), _vals("constrained", "joint_success_tol10_overall_pct")
            b1 = ax.bar(x - w / 2, vf, w, label=lbl_free, color="#94a3b8")
            b2 = ax.bar(x + w / 2, vc, w, label=lbl_cons, color="#7c3aed")
            ax.bar_label(b1, fmt="%.1f%%", fontsize=8, padding=2)
            ax.bar_label(b2, fmt="%.1f%%", fontsize=8, padding=2)
            ax.set_title("Joint Success Rate (Kana Correct & 6-Axis ±10)" if is_en else "文字認識＋6軸±10 同時成功率の比較", fontweight="bold")
            ax.set_xticks(x); ax.set_xticklabels(conds); ax.set_ylim(0, 88)
            ax.set_ylabel("Joint Success Rate (%) [↑]" if is_en else "同時成功率 (%) [高いほど良い]")
            ax.grid(axis="y", ls="--", alpha=0.35); ax.legend(fontsize=9)
        _bar_save(f"04_joint_success_tol10_{lang}.png", _draw4)

        # 5. 無効出力からの回復件数
        def _draw5(_, ax):
            inv_c = [int(tr[tr["condition"] == c]["free_invalid_action_count"].iloc[0]) for c in conds]
            rec_t10 = [int(tr[tr["condition"] == c]["recovered_to_tol10_all6"].iloc[0]) for c in conds]
            rec_j10 = [int(tr[tr["condition"] == c]["recovered_to_joint_success_tol10"].iloc[0]) for c in conds]
            w3 = 0.26
            b1 = ax.bar(x - w3, inv_c, w3, label=("Free Invalid (Total)" if is_en else "通常生成で無効だった件数"), color="#cbd5e1")
            b2 = ax.bar(x, rec_t10, w3, label=("Recovered to ±10 (6-Axis)" if is_en else "制約付きで全6軸±10正解に回復"), color="#2563eb")
            b3 = ax.bar(x + w3, rec_j10, w3, label=("Recovered to Joint ±10" if is_en else "制約付きで文字＋6軸同時正解に回復"), color="#7c3aed")
            for b in (b1, b2, b3):
                ax.bar_label(b, fontsize=8, padding=2)
            ax.set_title("Recovery from Invalid Outputs (Count / 138)" if is_en else "無効出力からの回復件数（全138件中）", fontweight="bold")
            ax.set_xticks(x); ax.set_xticklabels(conds); ax.set_ylim(0, max(inv_c) * 1.25)
            ax.set_ylabel("Samples" if is_en else "件数")
            ax.grid(axis="y", ls="--", alpha=0.35); ax.legend(fontsize=8.2)
        _bar_save(f"05_recovery_counts_{lang}.png", _draw5)

        # 6. 指別・手首別の誤差（3-shot & 5-shot 代表で比較）
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.6), dpi=180, gridspec_kw={"width_ratios": [3.0, 1.3]})
        f_cols = ("thumb_mae_pct", "index_mae_pct", "middle_mae_pct", "ring_mae_pct", "pinky_mae_pct")
        f_lbls = ("Thumb", "Index", "Middle", "Ring", "Pinky") if is_en else ("親指", "人差し指", "中指", "薬指", "小指")
        xf = np.arange(5)
        w4 = 0.19
        for i, (sh, mode, col) in enumerate([
            ("3-shot", "free", "#94a3b8"), ("3-shot", "constrained", "#2563eb"),
            ("5-shot", "free", "#fdba74"), ("5-shot", "constrained", "#059669"),
        ]):
            r = df[(df["condition"] == sh) & (df["decoding_mode"] == mode)].iloc[0]
            vals = [float(r[c]) for c in f_cols]
            lbl = f"{sh} {mode}"
            ax1.bar(xf + (i - 1.5) * w4, vals, w4, label=lbl, color=col)
        ax1.set_title("Per-Finger MAE (%pt)" if is_en else "指別平均絶対誤差 (%pt)", fontweight="bold")
        ax1.set_xticks(xf); ax1.set_xticklabels(f_lbls); ax1.set_ylabel("%pt [↓]"); ax1.grid(axis="y", ls="--", alpha=0.35); ax1.legend(fontsize=8)

        w_free = _vals("free", "wrist_mae_overall_deg")
        w_cons = _vals("constrained", "wrist_mae_overall_deg")
        b1 = ax2.bar(x - w / 2, w_free, w, label=lbl_free, color="#64748b")
        b2 = ax2.bar(x + w / 2, w_cons, w, label=lbl_cons, color="#2563eb")
        ax2.bar_label(b1, fmt="%.2f°", fontsize=7.2, padding=2)
        ax2.bar_label(b2, fmt="%.2f°", fontsize=7.2, padding=2)
        ax2.set_title("Wrist Angle MAE (deg)" if is_en else "手首角度誤差 (°)", fontweight="bold")
        ax2.set_xticks(x); ax2.set_xticklabels(conds); ax2.set_ylim(0, max(w_free + w_cons) * 1.25)
        ax2.set_ylabel("deg [↓]"); ax2.grid(axis="y", ls="--", alpha=0.35); ax2.legend(fontsize=7.5)
        fig.suptitle(
            "Per-Finger and Wrist Errors: Free vs. Constrained Decoding" if is_en else "指別・手首別の誤差比較（通常生成 vs 制約付き生成）",
            fontsize=12.5, fontweight="bold", y=1.02,
        )
        plt.tight_layout()
        p6 = os.path.join(out_dir, f"06_per_axis_errors_{lang}.png")
        plt.savefig(p6, bbox_inches="tight"); plt.close(fig); saved.append(p6)

        # 7. 静的・動的指文字の比較 (5指MAE)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.5), dpi=180)
        st_f, st_c = _vals("free", "static_finger_mae_pct"), _vals("constrained", "static_finger_mae_pct")
        dy_f, dy_c = _vals("free", "dynamic_finger_mae_pct"), _vals("constrained", "dynamic_finger_mae_pct")
        for ax, vf, vc, ttl in (
            (ax1, st_f, st_c, ("Static Signs (41 cls, n=123)" if is_en else "静的指文字 (41文字・123件)")),
            (ax2, dy_f, dy_c, ("Dynamic Signs (5 cls, n=15)" if is_en else "動的指文字 (5文字・15件)")),
        ):
            b1 = ax.bar(x - w / 2, vf, w, label=lbl_free, color="#f59e0b")
            b2 = ax.bar(x + w / 2, vc, w, label=lbl_cons, color="#0ea5e9")
            ax.bar_label(b1, fmt="%.1f", fontsize=8, padding=2)
            ax.bar_label(b2, fmt="%.1f", fontsize=8, padding=2)
            ax.set_title(ttl, fontweight="bold")
            ax.set_xticks(x); ax.set_xticklabels(conds); ax.set_ylim(0, max(st_f + dy_f) * 1.2)
            ax.set_ylabel("5-Finger MAE (%pt) [↓]" if is_en else "5指平均誤差 (%pt) [↓]")
            ax.grid(axis="y", ls="--", alpha=0.35); ax.legend(fontsize=8)
        fig.suptitle(
            "Static vs. Dynamic Fingerspelling MAE: Free vs. Constrained" if is_en else "静的・動的指文字別の5指誤差比較（通常生成 vs 制約付き生成）",
            fontsize=12.5, fontweight="bold", y=1.02,
        )
        plt.tight_layout()
        p7 = os.path.join(out_dir, f"07_static_vs_dynamic_{lang}.png")
        plt.savefig(p7, bbox_inches="tight"); plt.close(fig); saved.append(p7)

        # 8. 推論時間の比較
        def _draw8(_, ax):
            vf, vc = _vals("free", "avg_latency_sec"), _vals("constrained", "avg_latency_sec")
            b1 = ax.bar(x - w / 2, vf, w, label=lbl_free, color="#64748b")
            b2 = ax.bar(x + w / 2, vc, w, label=lbl_cons, color="#10b981")
            ax.bar_label(b1, fmt="%.2fs", fontsize=8, padding=2)
            ax.bar_label(b2, fmt="%.2fs", fontsize=8, padding=2)
            ax.set_title("Average Inference Latency per Sample (NVIDIA L4)" if is_en else "1件あたり平均推論時間の比較（NVIDIA L4実測）", fontweight="bold")
            ax.set_xticks(x); ax.set_xticklabels(conds); ax.set_ylim(0, max(vf + vc) * 1.25)
            ax.set_ylabel("Latency (sec / sample) [↓]" if is_en else "推論時間 (秒 / 件) [低いほど良い]")
            ax.grid(axis="y", ls="--", alpha=0.35); ax.legend(fontsize=9)
        _bar_save(f"08_inference_latency_{lang}.png", _draw8)

    return saved


if __name__ == "__main__":
    in_d = os.path.join(BASE_DIR, "vla", "eval_results_constrained")
    out_d = os.path.join(in_d, "charts_8")
    paths = generate_all_8_charts(in_d, out_d)
    print(f"Generated {len(paths)} charts in {out_d}")
