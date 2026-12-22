"""Phase 3 統計的分析・拡張評価指標モジュール (`prismatic/vla/stats_analysis.py`).

提供機能:
  1. 拡張指標の計算:
     - Macro Precision / Macro Recall / Macro-F1 (46クラス)
     - 5指 RMSE (%pt) / 手首 RMSE (°) / 指別 RMSE (%pt)
  2. 対応のある条件間統計検定（例: Free vs Constrained, image_only vs numeric_only）:
     - McNemar 検定（不一致ペア < 25 のときは正確二項検定、>= 25 のときは連続性補正付き χ² 検定）
     - 対応のあるブートストラップ 95% 信頼区間 (paired bootstrap, デフォルト B=2000)
     - 効果量（二値指標: 絶対差 %pt & オッズ比 / 連続誤差: Cohen's dz）
     - サンプル単位の改善・悪化・不変の内訳
  3. 複数シード集計（平均・SD・95%CI）※ 非独立性に関する明示的注記付き
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def compute_macro_precision_recall_f1(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    class_labels: Sequence[str],
) -> Dict[str, float]:
    """46クラスの Macro Precision / Macro Recall / Macro-F1 (%) を算出する。"""
    yt = list(y_true)
    yp = list(y_pred)
    precisions: List[float] = []
    recalls: List[float] = []
    f1s: List[float] = []
    for cls in class_labels:
        tp = sum(1 for t, p in zip(yt, yp) if t == cls and p == cls)
        fp = sum(1 for t, p in zip(yt, yp) if t != cls and p == cls)
        fn = sum(1 for t, p in zip(yt, yp) if t == cls and p != cls)
        if tp + fp + fn == 0:
            continue
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)
    if not f1s:
        return {"macro_precision_pct": 0.0, "macro_recall_pct": 0.0, "macro_f1_pct": 0.0}
    return {
        "macro_precision_pct": round(100.0 * float(np.mean(precisions)), 2),
        "macro_recall_pct": round(100.0 * float(np.mean(recalls)), 2),
        "macro_f1_pct": round(100.0 * float(np.mean(f1s)), 2),
    }


def compute_action_rmse(samples: Sequence[Dict[str, Any]]) -> Dict[str, Optional[float]]:
    """5本指 RMSE (%pt)・手首 RMSE (°)・各指 RMSE (%pt) を算出する。"""
    diffs: List[np.ndarray] = []
    for s in samples:
        ta = s.get("true_action")
        pa = s.get("pred_action")
        if ta is None or pa is None or len(ta) != 6 or len(pa) != 6:
            continue
        t_arr = np.asarray(ta, dtype=np.float64)
        p_arr = np.asarray(pa, dtype=np.float64)
        if np.all(np.isfinite(t_arr)) and np.all(np.isfinite(p_arr)):
            diffs.append(p_arr - t_arr)
    if not diffs:
        return {
            "finger_rmse_pct": None,
            "wrist_rmse_deg": None,
            "thumb_rmse_pct": None,
            "index_rmse_pct": None,
            "middle_rmse_pct": None,
            "ring_rmse_pct": None,
            "pinky_rmse_pct": None,
        }
    mat = np.stack(diffs, axis=0)  # (N, 6)
    per_axis = np.sqrt(np.mean(mat ** 2, axis=0))
    finger_rmse = float(np.sqrt(np.mean(mat[:, :5] ** 2)))
    return {
        "finger_rmse_pct": round(finger_rmse, 3),
        "wrist_rmse_deg": round(float(per_axis[5]), 3),
        "thumb_rmse_pct": round(float(per_axis[0]), 3),
        "index_rmse_pct": round(float(per_axis[1]), 3),
        "middle_rmse_pct": round(float(per_axis[2]), 3),
        "ring_rmse_pct": round(float(per_axis[3]), 3),
        "pinky_rmse_pct": round(float(per_axis[4]), 3),
    }


def _exact_binomial_two_sided_pvalue(k: int, n: int) -> float:
    """p=0.5 における両側正確二項検定の p 値を返す（scipy 非依存）。"""
    if n <= 0:
        return 1.0
    m = min(k, n - k)
    tail = sum(math.comb(n, i) for i in range(0, m + 1)) * (0.5 ** n)
    return float(min(1.0, 2.0 * tail))


def mcnemar_test(a_correct: Sequence[bool], b_correct: Sequence[bool]) -> Dict[str, Any]:
    """対応のある二値正誤列 (A vs B) に対する McNemar 検定を実行する。

    - b = Aで誤り・Bで正解（改善件数）
    - c = Aで正解・Bで誤り（悪化件数）
    - 不一致ペア (b+c) < 25 のときは正確二項検定、>= 25 のときは連続性補正付き χ² 検定を使用
    """
    assert len(a_correct) == len(b_correct)
    n = len(a_correct)
    both_ok = sum(1 for a, b in zip(a_correct, b_correct) if a and b)
    both_ng = sum(1 for a, b in zip(a_correct, b_correct) if (not a) and (not b))
    improved = sum(1 for a, b in zip(a_correct, b_correct) if (not a) and b)  # b
    regressed = sum(1 for a, b in zip(a_correct, b_correct) if a and (not b))  # c
    discordant = improved + regressed

    if discordant == 0:
        method = "exact_binomial"
        stat = 0.0
        p_val = 1.0
    elif discordant < 25:
        method = "exact_binomial"
        stat = float(improved)
        p_val = _exact_binomial_two_sided_pvalue(improved, discordant)
    else:
        method = "chi2_yates"
        stat = float((abs(improved - regressed) - 1.0) ** 2 / discordant)
        # 自由度1の χ² 分布の上側確率: erfc(sqrt(x/2))
        p_val = float(math.erfc(math.sqrt(max(0.0, stat) / 2.0)))

    rate_a = 100.0 * sum(bool(x) for x in a_correct) / max(1, n)
    rate_b = 100.0 * sum(bool(x) for x in b_correct) / max(1, n)
    odds_ratio = (improved / regressed) if regressed > 0 else (float("inf") if improved > 0 else 1.0)

    return {
        "n_samples": n,
        "rate_a_pct": round(rate_a, 2),
        "rate_b_pct": round(rate_b, 2),
        "diff_b_minus_a_pt": round(rate_b - rate_a, 2),
        "both_correct": both_ok,
        "both_incorrect": both_ng,
        "improved_a_ng_b_ok": improved,
        "regressed_a_ok_b_ng": regressed,
        "discordant_pairs": discordant,
        "method": method,
        "statistic": round(stat, 4),
        "p_value": round(p_val, 6),
        "significant_005": bool(p_val < 0.05),
        "odds_ratio_b_over_a": (round(odds_ratio, 3) if math.isfinite(odds_ratio) else "inf"),
    }


def paired_bootstrap_ci(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    n_bootstrap: int = 2000,
    seed: int = 42,
    as_percent: bool = False,
) -> Dict[str, Any]:
    """対応のあるサンプル差 (B - A) のブートストラップ 95% 信頼区間と Cohen's dz を算出する。"""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    n = len(a)
    if n == 0:
        return {"n_pairs": 0, "mean_diff_b_minus_a": None, "ci95_low": None, "ci95_high": None, "cohens_dz": None}

    scale = 100.0 if as_percent else 1.0
    diff = (b - a) * scale
    mean_diff = float(np.mean(diff))
    std_diff = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    cohens_dz = (mean_diff / std_diff) if std_diff > 1e-12 else 0.0

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    boot_means = np.mean(diff[idx], axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n_pairs": n,
        "mean_a": round(float(np.mean(a) * scale), 3),
        "mean_b": round(float(np.mean(b) * scale), 3),
        "mean_diff_b_minus_a": round(mean_diff, 3),
        "std_diff": round(std_diff, 3),
        "ci95_low": round(float(lo), 3),
        "ci95_high": round(float(hi), 3),
        "excludes_zero": bool((lo > 0.0) or (hi < 0.0)),
        "cohens_dz": round(cohens_dz, 3),
        "n_bootstrap": n_bootstrap,
        "seed": seed,
    }


def compare_paired_sample_records(
    samples_a: Sequence[Dict[str, Any]],
    samples_b: Sequence[Dict[str, Any]],
    label_a: str = "A",
    label_b: str = "B",
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """2条件のサンプル別予測（同一テストサンプルID順）に対する包括的な対応比較を行う。"""
    map_a = {str(r.get("id", i)): r for i, r in enumerate(samples_a)}
    map_b = {str(r.get("id", i)): r for i, r in enumerate(samples_b)}
    common_ids = [sid for sid in map_a.keys() if sid in map_b]
    pa = [map_a[sid] for sid in common_ids]
    pb = [map_b[sid] for sid in common_ids]

    def _bool(rec: Dict[str, Any], key: str) -> bool:
        return bool(rec.get(key, False))

    def _flt(rec: Dict[str, Any], key: str) -> float:
        v = rec.get(key)
        return float(v) if v is not None and np.isfinite(float(v)) else float("nan")

    return {
        "label_a": label_a,
        "label_b": label_b,
        "n_common_samples": len(common_ids),
        "independence_note": (
            "本検定は同一テスト138件内の対応比較です。"
            "複数シードの予測は同一サンプルを共有しており独立ではないため、"
            "プーリングせずシード別評価またはシード平均値の比較として解釈してください。"
        ),
        "mcnemar": {
            "kana_correct": mcnemar_test([_bool(r, "kana_correct") for r in pa], [_bool(r, "kana_correct") for r in pb]),
            "tol5_all6": mcnemar_test([_bool(r, "tol5_all6") for r in pa], [_bool(r, "tol5_all6") for r in pb]),
            "tol10_all6": mcnemar_test([_bool(r, "tol10_all6") for r in pa], [_bool(r, "tol10_all6") for r in pb]),
            "tol15_all6": mcnemar_test([_bool(r, "tol15_all6") for r in pa], [_bool(r, "tol15_all6") for r in pb]),
            "exact_match_6axis": mcnemar_test([_bool(r, "exact_match_6axis") for r in pa], [_bool(r, "exact_match_6axis") for r in pb]),
            "joint_success_tol10": mcnemar_test([_bool(r, "joint_success_tol10") for r in pa], [_bool(r, "joint_success_tol10") for r in pb]),
        },
        "paired_bootstrap": {
            "kana_accuracy_pt": paired_bootstrap_ci(
                [1.0 if _bool(r, "kana_correct") else 0.0 for r in pa],
                [1.0 if _bool(r, "kana_correct") else 0.0 for r in pb],
                n_bootstrap=n_bootstrap, seed=seed, as_percent=True,
            ),
            "tol10_all6_pt": paired_bootstrap_ci(
                [1.0 if _bool(r, "tol10_all6") else 0.0 for r in pa],
                [1.0 if _bool(r, "tol10_all6") else 0.0 for r in pb],
                n_bootstrap=n_bootstrap, seed=seed, as_percent=True,
            ),
            "finger_mae_pct_pt": paired_bootstrap_ci(
                [_flt(r, "finger_mae_pct") for r in pa],
                [_flt(r, "finger_mae_pct") for r in pb],
                n_bootstrap=n_bootstrap, seed=seed, as_percent=False,
            ),
            "wrist_mae_deg": paired_bootstrap_ci(
                [_flt(r, "wrist_mae_deg") for r in pa],
                [_flt(r, "wrist_mae_deg") for r in pb],
                n_bootstrap=n_bootstrap, seed=seed, as_percent=False,
            ),
        },
    }
