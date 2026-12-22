"""Phase 1 / Phase 2 共通の厳密評価指標・再現性メタデータ・可視化モジュール.

VLA（自由生成 `model.generate()`）と従来手法ベースライン（Rule-based / SVM / RF / MLP / CNN）
のすべてで完全に同一の指標・単位・統計（平均・標準偏差・95%信頼区間）・混同行列を計算する。

設計方針:
- 指屈曲率 (%pt, 0..100) と手首角度 (°, 20..160) を明確に分離して評価する
- 無効出力を含む全体性能 (overall) と有効出力のみの性能 (valid_only) の両方を報告する
- 静的指文字 (41文字) と動的指文字 (5文字: の・も・り・を・ん) の評価を分離する
- 46x46 混同行列に加え、認識不能 (<UNK>) を含む 46x47 混同行列を出力する
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

# 46文字の標準順序（五十音順）
KANA_46_ORDER: Tuple[str, ...] = (
    "あ", "い", "う", "え", "お",
    "か", "き", "く", "け", "こ",
    "さ", "し", "す", "せ", "そ",
    "た", "ち", "つ", "て", "と",
    "な", "に", "ぬ", "ね", "の",
    "は", "ひ", "ふ", "へ", "ほ",
    "ま", "み", "む", "め", "も",
    "や", "ゆ", "よ",
    "ら", "り", "る", "れ", "ろ",
    "わ", "を", "ん",
)
KANA_46_SET = frozenset(KANA_46_ORDER)
UNK_LABEL = "<UNK>"

AXIS_NAMES: Tuple[str, ...] = ("thumb", "index", "middle", "ring", "pinky", "wrist")
FINGER_AXES: Tuple[str, ...] = ("thumb", "index", "middle", "ring", "pinky")
AXIS_LABELS_JA: Tuple[str, ...] = (
    "親指 (%pt)", "人差し指 (%pt)", "中指 (%pt)", "薬指 (%pt)", "小指 (%pt)", "手首 (°)"
)


def configure_japanese_font() -> Optional[str]:
    """利用可能な日本語フォントを設定し、macOS / Linux (Colab) の両方で文字化けを防ぐ。"""
    cands = [
        "Hiragino Sans",
        "Hiragino Kaku Gothic ProN",
        "YuGothic",
        "IPAGothic",
        "IPAexGothic",
        "Noto Sans CJK JP",
        "Noto Sans JP",
        "TakaoGothic",
        "AppleGothic",
    ]
    avail = {f.name for f in font_manager.fontManager.ttflist}
    chosen = next((c for c in cands if c in avail), None)

    # Linux / Colab で後から導入されたフォントファイルを直接登録する
    if not chosen:
        linux_font_paths = [
            "/usr/share/fonts/opentype/ipafont-gothic/ipag.ttf",
            "/usr/share/fonts/truetype/fonts-japanese-gothic.ttf",
            "/usr/share/fonts/opentype/ipaexfont-gothic/ipaexg.ttf",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
        ]
        for fp in linux_font_paths:
            if os.path.exists(fp):
                try:
                    font_manager.fontManager.addfont(fp)
                    chosen = font_manager.FontProperties(fname=fp).get_name()
                    break
                except Exception:
                    continue

    if chosen:
        plt.rcParams["font.family"] = [chosen, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return chosen


def file_sha256(path: str) -> Optional[str]:
    if not path or not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def mean_std_ci95(values: Sequence[float]) -> Dict[str, Optional[float]]:
    """標本平均・不偏標準偏差・95%信頼区間（正規/t近似）を算出する。"""
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {"mean": None, "std": None, "ci95_low": None, "ci95_high": None, "n": 0}
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    # n が小さい場合の簡易 t 臨界値テーブル（95% 両側）
    t_table = {
        2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571,
        7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262, 15: 2.145, 20: 2.093, 30: 2.045,
    }
    if n <= 1:
        half = 0.0
    elif n in t_table:
        half = t_table[n] * std / math.sqrt(n)
    elif n < 30:
        half = 2.093 * std / math.sqrt(n)
    else:
        half = 1.96 * std / math.sqrt(n)
    return {
        "mean": round(mean, 4),
        "std": round(std, 4),
        "ci95_low": round(mean - half, 4),
        "ci95_high": round(mean + half, 4),
        "n": n,
    }


def proportion_ci95_pct(k: int, n: int) -> Dict[str, Optional[float]]:
    """二項比率 (%) と Wilson 95% 信頼区間を算出する。"""
    if n <= 0:
        return {"pct": None, "ci95_low_pct": None, "ci95_high_pct": None, "k": 0, "n": 0}
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return {
        "pct": round(100.0 * p, 2),
        "ci95_low_pct": round(100.0 * max(0.0, center - half), 2),
        "ci95_high_pct": round(100.0 * min(1.0, center + half), 2),
        "k": int(k),
        "n": int(n),
    }


def compute_macro_f1(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    class_labels: Sequence[str],
) -> float:
    """指定クラス集合に対する Macro-F1 (0.0〜100.0%) を厳密計算する。

    `y_pred` に認識不能 (<UNK> や空文字) が含まれても、該当正解クラスの FN として正しく計上する。
    """
    if not y_true or not class_labels:
        return 0.0
    f1s: List[float] = []
    for cls in class_labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p == cls)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != cls and p == cls)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p != cls)
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return round(100.0 * float(np.mean(f1s)), 2)


def build_confusion_matrices(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    class_labels: Sequence[str] = KANA_46_ORDER,
) -> Tuple[np.ndarray, np.ndarray]:
    """46x46 混同行列（有効文字のみ）と 46x47 混同行列（47列目=<UNK>）を構築する。"""
    n_cls = len(class_labels)
    idx_map = {c: i for i, c in enumerate(class_labels)}
    cm46 = np.zeros((n_cls, n_cls), dtype=np.int64)
    cm47 = np.zeros((n_cls, n_cls + 1), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        if t not in idx_map:
            continue
        ti = idx_map[t]
        if p in idx_map:
            pi = idx_map[p]
            cm46[ti, pi] += 1
            cm47[ti, pi] += 1
        else:
            cm47[ti, n_cls] += 1
    return cm46, cm47


def evaluate_sample_records(
    sample_records: List[Dict[str, Any]],
    class_labels: Sequence[str] = KANA_46_ORDER,
) -> Dict[str, Any]:
    """サンプル単位予測レコード一覧から全厳密評価指標・全体/有効のみ・静的/動的別・混同行列を集計する。

    各サンプルレコードに期待する主要キー:
      - kana (str): 正解ひらがな
      - is_dynamic (bool): 動的指文字フラグ
      - pred_kana (str): 予測ひらがな (認識不能時は "" または "<UNK>")
      - kana_valid (bool): 予測文字が有効な46文字内か
      - action_valid (bool): 6軸すべてが有効に生成されたか（不足・不正トークンなし）
      - is_valid (bool): kana_valid かつ action_valid（認識なしモデルでは action_valid）
      - invalid_reason (str): 無効理由 ("" / "short_tokens" / "invalid_token" / "invalid_kana" 等)
      - true_action (list[float], len=6): [thumb%, index%, middle%, ring%, pinky%, wrist_deg]
      - pred_action (list[float], len=6): 予測6軸（無効時は補完値またはNaN可）
      - true_token_ids (optional list[int], len=6): 正解256ビンID
      - pred_token_ids (optional list[int], len=6): 予測256ビンID（無効軸は -1）
      - latency_sec (float): 推論時間（秒）
    """
    n_total = len(sample_records)
    if n_total == 0:
        return {"num_samples": 0}

    # 各サンプルの派生指標を補完・正規化
    enriched: List[Dict[str, Any]] = []
    for rec in sample_records:
        gt_k = str(rec.get("kana", ""))
        raw_pk = str(rec.get("pred_kana", "") or "")
        kana_valid = bool(rec.get("kana_valid", raw_pk in KANA_46_SET))
        pred_k = raw_pk if kana_valid else UNK_LABEL
        action_valid = bool(rec.get("action_valid", True))
        is_valid = bool(rec.get("is_valid", kana_valid and action_valid))
        invalid_reason = str(rec.get("invalid_reason", "") or "")

        gt_act = np.asarray(rec["true_action"], dtype=np.float64)
        raw_pr = rec.get("pred_action")
        if raw_pr is None or len(raw_pr) != 6:
            pr_act = np.full(6, np.nan, dtype=np.float64)
        else:
            pr_act = np.asarray(raw_pr, dtype=np.float64)
        has_finite_act = bool(np.all(np.isfinite(pr_act)) and np.all(np.isfinite(gt_act)))
        if has_finite_act:
            abs_err = np.abs(pr_act - gt_act)  # [5 fingers in %pt, wrist in deg]
            finger_mae: Optional[float] = float(np.mean(abs_err[:5]))
            wrist_mae: Optional[float] = float(abs_err[5])
            tol5_finger_raw = bool(np.all(abs_err[:5] <= 5.0))
            tol10_finger_raw = bool(np.all(abs_err[:5] <= 10.0))
            tol15_finger_raw = bool(np.all(abs_err[:5] <= 15.0))
            tol5_wrist_raw = bool(abs_err[5] <= 5.0)
            tol10_wrist_raw = bool(abs_err[5] <= 10.0)
            tol15_wrist_raw = bool(abs_err[5] <= 15.0)
            tol5_all6_raw = tol5_finger_raw and tol5_wrist_raw
            tol10_all6_raw = tol10_finger_raw and tol10_wrist_raw
            tol15_all6_raw = tol15_finger_raw and tol15_wrist_raw
        else:
            abs_err = None
            finger_mae = None
            wrist_mae = None
            tol5_finger_raw = False
            tol10_finger_raw = False
            tol15_finger_raw = False
            tol5_wrist_raw = False
            tol10_wrist_raw = False
            tol15_wrist_raw = False
            tol5_all6_raw = False
            tol10_all6_raw = False
            tol15_all6_raw = False

        # 離散6軸トークン一致判定（トークンIDがある場合）
        gt_tids = rec.get("true_token_ids")
        pr_tids = rec.get("pred_token_ids")
        if gt_tids is not None and pr_tids is not None and len(gt_tids) == 6 and len(pr_tids) == 6:
            token_matches = [int(int(p) == int(g)) for p, g in zip(pr_tids, gt_tids)]
            token_acc = float(np.mean(token_matches))
            exact_match_6axis = bool(action_valid and all(m == 1 for m in token_matches))
            exact_match_6axis_raw = bool(all(m == 1 for m in token_matches))
        else:
            token_acc = None
            # 連続出力ベースラインは1ビン幅相当（指 <= 0.5%pt, 手首 <= 0.7°）で Exact Match 参考値を定義
            exact_match_6axis = bool(
                has_finite_act and action_valid and abs_err is not None and np.all(abs_err[:5] <= 0.5) and abs_err[5] <= 0.7
            )
            exact_match_6axis_raw = exact_match_6axis

        row = dict(rec)
        if not has_finite_act:
            row["pred_action"] = [None] * 6
        row.update({
            "pred_kana_norm": pred_k,
            "kana_valid": kana_valid,
            "kana_correct": bool(pred_k == gt_k),
            "action_valid": action_valid,
            "is_valid": is_valid,
            "invalid_reason": invalid_reason,
            "err_thumb_pct": (round(float(abs_err[0]), 3) if abs_err is not None else None),
            "err_index_pct": (round(float(abs_err[1]), 3) if abs_err is not None else None),
            "err_middle_pct": (round(float(abs_err[2]), 3) if abs_err is not None else None),
            "err_ring_pct": (round(float(abs_err[3]), 3) if abs_err is not None else None),
            "err_pinky_pct": (round(float(abs_err[4]), 3) if abs_err is not None else None),
            "err_wrist_deg": (round(float(abs_err[5]), 3) if abs_err is not None else None),
            "finger_mae_pct": (round(finger_mae, 3) if finger_mae is not None else None),
            "wrist_mae_deg": (round(wrist_mae, 3) if wrist_mae is not None else None),
            "action_token_acc": (round(100.0 * token_acc, 2) if token_acc is not None else None),
            "exact_match_6axis": exact_match_6axis,
            "exact_match_6axis_raw": exact_match_6axis_raw,
            "tol5_finger": bool(action_valid and tol5_finger_raw),
            "tol10_finger": bool(action_valid and tol10_finger_raw),
            "tol15_finger": bool(action_valid and tol15_finger_raw),
            "tol5_wrist": bool(action_valid and tol5_wrist_raw),
            "tol10_wrist": bool(action_valid and tol10_wrist_raw),
            "tol15_wrist": bool(action_valid and tol15_wrist_raw),
            "tol5_all6": bool(action_valid and tol5_all6_raw),
            "tol10_all6": bool(action_valid and tol10_all6_raw),
            "tol15_all6": bool(action_valid and tol15_all6_raw),
            "joint_success_tol5": bool((pred_k == gt_k) and action_valid and tol5_all6_raw),
            "joint_success_tol10": bool((pred_k == gt_k) and action_valid and tol10_all6_raw),
            "joint_success_tol15": bool((pred_k == gt_k) and action_valid and tol15_all6_raw),
            "tol5_finger_raw": tol5_finger_raw,
            "tol10_finger_raw": tol10_finger_raw,
            "tol15_finger_raw": tol15_finger_raw,
            "tol5_wrist_raw": tol5_wrist_raw,
            "tol10_wrist_raw": tol10_wrist_raw,
            "tol15_wrist_raw": tol15_wrist_raw,
            "tol5_all6_raw": tol5_all6_raw,
            "tol10_all6_raw": tol10_all6_raw,
            "tol15_all6_raw": tol15_all6_raw,
        })
        enriched.append(row)

    def _aggregate_subset(sub: List[Dict[str, Any]], sub_classes: Sequence[str]) -> Dict[str, Any]:
        n = len(sub)
        if n == 0:
            return {"num_samples": 0}
        valid_act = [r for r in sub if r["action_valid"]]
        valid_kana = [r for r in sub if r["kana_valid"]]
        valid_both = [r for r in sub if r["is_valid"]]

        y_true_all = [r["kana"] for r in sub]
        y_pred_all = [r["pred_kana_norm"] for r in sub]
        kana_hits_all = sum(1 for r in sub if r["kana_correct"])

        y_true_vk = [r["kana"] for r in valid_kana]
        y_pred_vk = [r["pred_kana_norm"] for r in valid_kana]
        kana_hits_vk = sum(1 for r in valid_kana if r["kana_correct"])

        # 無効理由の内訳
        n_act_invalid = n - len(valid_act)
        n_kana_invalid = n - len(valid_kana)
        n_both_invalid = n - len(valid_both)
        n_short = sum(1 for r in sub if "short_tokens" in r["invalid_reason"])
        n_bad_tok = sum(1 for r in sub if "invalid_token" in r["invalid_reason"])

        # トークン精度（離散出力モデルのみ）
        tok_accs_all = [r["action_token_acc"] for r in sub if r["action_token_acc"] is not None]
        tok_accs_va = [r["action_token_acc"] for r in valid_act if r["action_token_acc"] is not None]

        # 全体性能（無効出力は失敗として計上。MAEは参考値として補完値ベースも明示）
        overall = {
            "num_samples": n,
            "character_accuracy": proportion_ci95_pct(kana_hits_all, n),
            "macro_f1_pct": compute_macro_f1(y_true_all, y_pred_all, sub_classes),
            "action_token_accuracy_pct": mean_std_ci95(tok_accs_all) if tok_accs_all else None,
            "exact_match_6axis": proportion_ci95_pct(sum(1 for r in sub if r["exact_match_6axis"]), n),
            "tol5_finger": proportion_ci95_pct(sum(1 for r in sub if r["tol5_finger"]), n),
            "tol10_finger": proportion_ci95_pct(sum(1 for r in sub if r["tol10_finger"]), n),
            "tol15_finger": proportion_ci95_pct(sum(1 for r in sub if r["tol15_finger"]), n),
            "tol5_wrist": proportion_ci95_pct(sum(1 for r in sub if r["tol5_wrist"]), n),
            "tol10_wrist": proportion_ci95_pct(sum(1 for r in sub if r["tol10_wrist"]), n),
            "tol15_wrist": proportion_ci95_pct(sum(1 for r in sub if r["tol15_wrist"]), n),
            "tol5_all6": proportion_ci95_pct(sum(1 for r in sub if r["tol5_all6"]), n),
            "tol10_all6": proportion_ci95_pct(sum(1 for r in sub if r["tol10_all6"]), n),
            "tol15_all6": proportion_ci95_pct(sum(1 for r in sub if r["tol15_all6"]), n),
            "joint_success_tol5": proportion_ci95_pct(sum(1 for r in sub if r["joint_success_tol5"]), n),
            "joint_success_tol10": proportion_ci95_pct(sum(1 for r in sub if r["joint_success_tol10"]), n),
            "joint_success_tol15": proportion_ci95_pct(sum(1 for r in sub if r["joint_success_tol15"]), n),
            "finger_mae_pct": mean_std_ci95([r["finger_mae_pct"] for r in sub if r["finger_mae_pct"] is not None]),
            "wrist_mae_deg": mean_std_ci95([r["wrist_mae_deg"] for r in sub if r["wrist_mae_deg"] is not None]),
            "per_axis_mae": {
                "thumb_pct": mean_std_ci95([r["err_thumb_pct"] for r in sub if r["err_thumb_pct"] is not None]),
                "index_pct": mean_std_ci95([r["err_index_pct"] for r in sub if r["err_index_pct"] is not None]),
                "middle_pct": mean_std_ci95([r["err_middle_pct"] for r in sub if r["err_middle_pct"] is not None]),
                "ring_pct": mean_std_ci95([r["err_ring_pct"] for r in sub if r["err_ring_pct"] is not None]),
                "pinky_pct": mean_std_ci95([r["err_pinky_pct"] for r in sub if r["err_pinky_pct"] is not None]),
                "wrist_deg": mean_std_ci95([r["err_wrist_deg"] for r in sub if r["err_wrist_deg"] is not None]),
            },
            "invalid_rates": {
                "overall_invalid_rate_pct": round(100.0 * n_both_invalid / n, 2),
                "action_invalid_rate_pct": round(100.0 * n_act_invalid / n, 2),
                "kana_invalid_rate_pct": round(100.0 * n_kana_invalid / n, 2),
                "short_token_rate_pct": round(100.0 * n_short / n, 2),
                "bad_token_rate_pct": round(100.0 * n_bad_tok / n, 2),
            },
            "latency_sec": mean_std_ci95([float(r.get("latency_sec", 0.0)) for r in sub]),
        }

        # 有効出力のみの性能
        valid_only = {
            "num_valid_kana": len(valid_kana),
            "num_valid_action": len(valid_act),
            "num_valid_both": len(valid_both),
            "character_accuracy": proportion_ci95_pct(kana_hits_vk, len(valid_kana)),
            "macro_f1_pct": compute_macro_f1(y_true_vk, y_pred_vk, sub_classes) if valid_kana else None,
            "action_token_accuracy_pct": mean_std_ci95(tok_accs_va) if tok_accs_va else None,
            "exact_match_6axis": proportion_ci95_pct(sum(1 for r in valid_act if r["exact_match_6axis_raw"]), len(valid_act)),
            "tol5_finger": proportion_ci95_pct(sum(1 for r in valid_act if r["tol5_finger_raw"]), len(valid_act)),
            "tol10_finger": proportion_ci95_pct(sum(1 for r in valid_act if r["tol10_finger_raw"]), len(valid_act)),
            "tol15_finger": proportion_ci95_pct(sum(1 for r in valid_act if r["tol15_finger_raw"]), len(valid_act)),
            "tol5_wrist": proportion_ci95_pct(sum(1 for r in valid_act if r["tol5_wrist_raw"]), len(valid_act)),
            "tol10_wrist": proportion_ci95_pct(sum(1 for r in valid_act if r["tol10_wrist_raw"]), len(valid_act)),
            "tol15_wrist": proportion_ci95_pct(sum(1 for r in valid_act if r["tol15_wrist_raw"]), len(valid_act)),
            "tol5_all6": proportion_ci95_pct(sum(1 for r in valid_act if r["tol5_all6_raw"]), len(valid_act)),
            "tol10_all6": proportion_ci95_pct(sum(1 for r in valid_act if r["tol10_all6_raw"]), len(valid_act)),
            "tol15_all6": proportion_ci95_pct(sum(1 for r in valid_act if r["tol15_all6_raw"]), len(valid_act)),
            "joint_success_tol5": proportion_ci95_pct(sum(1 for r in valid_both if r["kana_correct"] and r["tol5_all6_raw"]), len(valid_both)),
            "joint_success_tol10": proportion_ci95_pct(sum(1 for r in valid_both if r["kana_correct"] and r["tol10_all6_raw"]), len(valid_both)),
            "joint_success_tol15": proportion_ci95_pct(sum(1 for r in valid_both if r["kana_correct"] and r["tol15_all6_raw"]), len(valid_both)),
            "finger_mae_pct": mean_std_ci95([r["finger_mae_pct"] for r in valid_act if r["finger_mae_pct"] is not None]),
            "wrist_mae_deg": mean_std_ci95([r["wrist_mae_deg"] for r in valid_act if r["wrist_mae_deg"] is not None]),
            "per_axis_mae": {
                "thumb_pct": mean_std_ci95([r["err_thumb_pct"] for r in valid_act if r["err_thumb_pct"] is not None]),
                "index_pct": mean_std_ci95([r["err_index_pct"] for r in valid_act if r["err_index_pct"] is not None]),
                "middle_pct": mean_std_ci95([r["err_middle_pct"] for r in valid_act if r["err_middle_pct"] is not None]),
                "ring_pct": mean_std_ci95([r["err_ring_pct"] for r in valid_act if r["err_ring_pct"] is not None]),
                "pinky_pct": mean_std_ci95([r["err_pinky_pct"] for r in valid_act if r["err_pinky_pct"] is not None]),
                "wrist_deg": mean_std_ci95([r["err_wrist_deg"] for r in valid_act if r["err_wrist_deg"] is not None]),
            },
        }

        return {"overall": overall, "valid_only": valid_only}

    static_rows = [r for r in enriched if not bool(r.get("is_dynamic", False))]
    dynamic_rows = [r for r in enriched if bool(r.get("is_dynamic", False))]
    static_classes = sorted({r["kana"] for r in static_rows})
    dynamic_classes = sorted({r["kana"] for r in dynamic_rows})

    cm46, cm47 = build_confusion_matrices(
        [r["kana"] for r in enriched],
        [r["pred_kana_norm"] for r in enriched],
        class_labels=class_labels,
    )

    per_char: Dict[str, Dict[str, Any]] = {}
    for cls in class_labels:
        cls_rows = [r for r in enriched if r["kana"] == cls]
        if not cls_rows:
            continue
        cls_va = [r for r in cls_rows if r["action_valid"]]
        f_all = [r["finger_mae_pct"] for r in cls_rows if r["finger_mae_pct"] is not None]
        f_va = [r["finger_mae_pct"] for r in cls_va if r["finger_mae_pct"] is not None]
        w_all = [r["wrist_mae_deg"] for r in cls_rows if r["wrist_mae_deg"] is not None]
        per_char[cls] = {
            "n": len(cls_rows),
            "is_dynamic": bool(cls_rows[0].get("is_dynamic", False)),
            "character_accuracy_pct": round(100.0 * sum(1 for r in cls_rows if r["kana_correct"]) / len(cls_rows), 1),
            "finger_mae_overall_pct": (round(float(np.mean(f_all)), 2) if f_all else None),
            "finger_mae_valid_only_pct": (round(float(np.mean(f_va)), 2) if f_va else None),
            "wrist_mae_overall_deg": (round(float(np.mean(w_all)), 2) if w_all else None),
            "invalid_rate_pct": round(100.0 * sum(1 for r in cls_rows if not r["is_valid"]) / len(cls_rows), 1),
        }

    all_agg = _aggregate_subset(enriched, class_labels)
    return {
        "num_samples": n_total,
        "overall": all_agg["overall"],
        "valid_only": all_agg["valid_only"],
        "static": _aggregate_subset(static_rows, static_classes),
        "dynamic": _aggregate_subset(dynamic_rows, dynamic_classes),
        "per_character": per_char,
        "confusion_matrix_46x46": cm46.tolist(),
        "confusion_matrix_46x47": cm47.tolist(),
        "samples": enriched,
    }


def flatten_summary_row(
    model_name: str,
    condition: str,
    input_modality: str,
    eval_dict: Dict[str, Any],
    seed: Optional[int] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """CSV 比較表向けの1行サマリー辞書を作る。"""
    ov = eval_dict["overall"]
    vo = eval_dict["valid_only"]
    st = eval_dict["static"]["overall"] if eval_dict.get("static", {}).get("overall") else {}
    dy = eval_dict["dynamic"]["overall"] if eval_dict.get("dynamic", {}).get("overall") else {}

    row: Dict[str, Any] = {
        "model": model_name,
        "condition": condition,
        "seed": seed if seed is not None else "",
        "input_modality": input_modality,
        "num_samples": eval_dict.get("num_samples", 0),
        "char_acc_overall_pct": ov["character_accuracy"]["pct"],
        "char_acc_ci95_low": ov["character_accuracy"]["ci95_low_pct"],
        "char_acc_ci95_high": ov["character_accuracy"]["ci95_high_pct"],
        "char_acc_valid_only_pct": vo["character_accuracy"]["pct"],
        "macro_f1_overall_pct": ov["macro_f1_pct"],
        "macro_f1_valid_only_pct": vo["macro_f1_pct"],
        "exact_match_6axis_overall_pct": ov["exact_match_6axis"]["pct"],
        "exact_match_6axis_valid_only_pct": vo["exact_match_6axis"]["pct"],
        "tol10_finger_overall_pct": ov["tol10_finger"]["pct"],
        "tol15_finger_overall_pct": ov["tol15_finger"]["pct"],
        "tol10_wrist_overall_pct": ov["tol10_wrist"]["pct"],
        "tol15_wrist_overall_pct": ov["tol15_wrist"]["pct"],
        "tol5_all6_overall_pct": ov["tol5_all6"]["pct"],
        "tol10_all6_overall_pct": ov["tol10_all6"]["pct"],
        "tol15_all6_overall_pct": ov["tol15_all6"]["pct"],
        "tol5_all6_valid_only_pct": vo["tol5_all6"]["pct"],
        "tol10_all6_valid_only_pct": vo["tol10_all6"]["pct"],
        "tol15_all6_valid_only_pct": vo["tol15_all6"]["pct"],
        "joint_success_tol5_overall_pct": ov["joint_success_tol5"]["pct"],
        "joint_success_tol10_overall_pct": ov["joint_success_tol10"]["pct"],
        "joint_success_tol15_overall_pct": ov["joint_success_tol15"]["pct"],
        "finger_mae_overall_pct": ov["finger_mae_pct"]["mean"],
        "finger_mae_overall_std": ov["finger_mae_pct"]["std"],
        "finger_mae_valid_only_pct": vo["finger_mae_pct"]["mean"],
        "wrist_mae_overall_deg": ov["wrist_mae_deg"]["mean"],
        "wrist_mae_overall_std": ov["wrist_mae_deg"]["std"],
        "wrist_mae_valid_only_deg": vo["wrist_mae_deg"]["mean"],
        "thumb_mae_pct": ov["per_axis_mae"]["thumb_pct"]["mean"],
        "index_mae_pct": ov["per_axis_mae"]["index_pct"]["mean"],
        "middle_mae_pct": ov["per_axis_mae"]["middle_pct"]["mean"],
        "ring_mae_pct": ov["per_axis_mae"]["ring_pct"]["mean"],
        "pinky_mae_pct": ov["per_axis_mae"]["pinky_pct"]["mean"],
        "invalid_rate_overall_pct": ov["invalid_rates"]["overall_invalid_rate_pct"],
        "invalid_rate_action_pct": ov["invalid_rates"]["action_invalid_rate_pct"],
        "invalid_rate_kana_pct": ov["invalid_rates"]["kana_invalid_rate_pct"],
        "static_char_acc_pct": st.get("character_accuracy", {}).get("pct"),
        "static_finger_mae_pct": st.get("finger_mae_pct", {}).get("mean"),
        "dynamic_char_acc_pct": dy.get("character_accuracy", {}).get("pct"),
        "dynamic_finger_mae_pct": dy.get("finger_mae_pct", {}).get("mean"),
        "avg_latency_sec": ov["latency_sec"]["mean"],
    }
    if extra:
        row.update(extra)
    return row


def save_sample_predictions(
    samples: List[Dict[str, Any]],
    out_csv: str,
    out_json: str,
) -> None:
    """サンプル単位の予測結果を CSV と JSON の両方で保存する。"""
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(samples, f, ensure_ascii=False, indent=2)

    flat_rows: List[Dict[str, Any]] = []
    for r in samples:
        ta = r.get("true_action", [None] * 6)
        pa = r.get("pred_action", [None] * 6)
        flat_rows.append({
            "id": r.get("id", ""),
            "kana": r.get("kana", ""),
            "romaji": r.get("romaji", ""),
            "is_dynamic": bool(r.get("is_dynamic", False)),
            "pred_kana": r.get("pred_kana_norm", ""),
            "kana_valid": r.get("kana_valid", False),
            "kana_correct": r.get("kana_correct", False),
            "action_valid": r.get("action_valid", False),
            "is_valid": r.get("is_valid", False),
            "invalid_reason": r.get("invalid_reason", ""),
            "n_valid_action_tokens": r.get("n_valid_action_tokens", 6),
            "true_thumb_pct": ta[0], "true_index_pct": ta[1], "true_middle_pct": ta[2],
            "true_ring_pct": ta[3], "true_pinky_pct": ta[4], "true_wrist_deg": ta[5],
            "pred_thumb_pct": pa[0], "pred_index_pct": pa[1], "pred_middle_pct": pa[2],
            "pred_ring_pct": pa[3], "pred_pinky_pct": pa[4], "pred_wrist_deg": pa[5],
            "err_thumb_pct": r.get("err_thumb_pct"),
            "err_index_pct": r.get("err_index_pct"),
            "err_middle_pct": r.get("err_middle_pct"),
            "err_ring_pct": r.get("err_ring_pct"),
            "err_pinky_pct": r.get("err_pinky_pct"),
            "err_wrist_deg": r.get("err_wrist_deg"),
            "finger_mae_pct": r.get("finger_mae_pct"),
            "wrist_mae_deg": r.get("wrist_mae_deg"),
            "action_token_acc": r.get("action_token_acc"),
            "exact_match_6axis": r.get("exact_match_6axis"),
            "tol10_finger": r.get("tol10_finger"),
            "tol15_finger": r.get("tol15_finger"),
            "tol10_wrist": r.get("tol10_wrist"),
            "tol15_wrist": r.get("tol15_wrist"),
            "tol10_all6": r.get("tol10_all6"),
            "tol15_all6": r.get("tol15_all6"),
            "latency_sec": round(float(r.get("latency_sec", 0.0)), 4),
            "raw_text": r.get("raw_text", ""),
        })
    pd.DataFrame(flat_rows).to_csv(out_csv, index=False, encoding="utf-8-sig")


def collect_reproducibility_metadata(
    base_dir: str,
    script_name: str,
    config: Dict[str, Any],
    dataset_files: Optional[Dict[str, str]] = None,
    norm_stats: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """実験再現性のための Git コミット・環境・ライブラリバージョン・統計・設定を記録する。"""
    def _git(args: List[str]) -> str:
        try:
            out = subprocess.check_output(
                ["git"] + args, cwd=base_dir, stderr=subprocess.DEVNULL, text=True
            )
            return out.strip()
        except Exception:
            return "unknown"

    lib_versions: Dict[str, str] = {}
    for mod_name in ("torch", "torchvision", "transformers", "peft", "bitsandbytes", "sklearn", "numpy", "pandas", "PIL"):
        try:
            mod = __import__(mod_name)
            lib_versions[mod_name] = str(getattr(mod, "__version__", "installed"))
        except Exception:
            lib_versions[mod_name] = "not_installed"

    file_hashes: Dict[str, Optional[str]] = {}
    if dataset_files:
        for k, p in dataset_files.items():
            file_hashes[k] = file_sha256(p)

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "script": script_name,
        "git_commit": _git(["rev-parse", "HEAD"]),
        "git_branch": _git(["rev-parse", "--abbrev-ref", "HEAD"]),
        "git_dirty": bool(_git(["status", "--porcelain"])),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "library_versions": lib_versions,
        "dataset_sha256": file_hashes,
        "config": config,
        "norm_stats": norm_stats,
    }


def save_confusion_matrix_outputs(
    cm46: np.ndarray,
    cm47: np.ndarray,
    title_prefix: str,
    out_dir: str,
    slug: str,
    lang: str = "ja",
) -> Dict[str, str]:
    """46x46 および 46x47（<UNK>列付き）の混同行列を CSV と PNG の両方で保存する。"""
    configure_japanese_font()
    os.makedirs(out_dir, exist_ok=True)
    cols46 = list(KANA_46_ORDER)
    cols47 = list(KANA_46_ORDER) + [UNK_LABEL]

    csv46 = os.path.join(out_dir, f"cm_46x46_{slug}.csv")
    csv47 = os.path.join(out_dir, f"cm_46x47_{slug}.csv")
    lang_sfx = "_en" if lang == "en" else ""
    png46 = os.path.join(out_dir, f"cm_46x46_{slug}{lang_sfx}.png")
    png47 = os.path.join(out_dir, f"cm_46x47_{slug}{lang_sfx}.png")

    if not os.path.exists(csv46):
        pd.DataFrame(cm46, index=cols46, columns=cols46).to_csv(csv46, encoding="utf-8-sig")
    if not os.path.exists(csv47):
        pd.DataFrame(cm47, index=cols46, columns=cols47).to_csv(csv47, encoding="utf-8-sig")

    if lang == "en":
        specs = (
            (cm46, cols46, png46, "Confusion Matrix 46x46 (Valid Kana Only)", "Predicted Label", "Ground-Truth Label"),
            (cm47, cols47, png47, "Confusion Matrix 46x47 (with <UNK> Unrecognized)", "Predicted Label", "Ground-Truth Label"),
        )
    else:
        specs = (
            (cm46, cols46, png46, "混同行列 46×46（有効文字のみ）", "予測ラベル", "正解ラベル"),
            (cm47, cols47, png47, "混同行列 46×47（<UNK>=認識不能を含む）", "予測ラベル", "正解ラベル"),
        )

    for cm, cols, png_path, suffix, xlabel, ylabel in specs:
        fig, ax = plt.subplots(figsize=(13.5, 11.5), dpi=160)
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        ax.set_title(f"{title_prefix} {suffix}", fontsize=13, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_xticks(range(len(cols)))
        ax.set_yticks(range(len(cols46)))
        ax.set_xticklabels(cols, fontsize=7.5, rotation=90)
        ax.set_yticklabels(cols46, fontsize=7.5)
        vmax = max(1, int(cm.max()))
        for r in range(cm.shape[0]):
            for c in range(cm.shape[1]):
                val = int(cm[r, c])
                if val > 0:
                    color = "white" if val > vmax * 0.55 else "#0f172a"
                    ax.text(c, r, str(val), ha="center", va="center", fontsize=6.2, color=color)
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
        plt.tight_layout()
        plt.savefig(png_path, bbox_inches="tight")
        plt.close(fig)

    return {"csv46": csv46, "csv47": csv47, "png46": png46, "png47": png47}


def _fmt_cond_label(lbl: str, is_en: bool) -> str:
    if not is_en:
        return lbl
    mapping = {
        "0-shot (VLM文字専用)": "0-shot (Kana Only)",
        "0-shot (VLA統一)": "0-shot (VLA Prompt)",
        "0-shot (Base)": "0-shot (Base)",
        "SVM+平均(all)": "SVM+Mean (all)",
        "SVM+学習平均": "SVM+TrainMean",
        "MLP (骨格)": "MLP (80D Skel)",
        "CNN Scratch": "CNN Scratch (Img)",
        "CNN Pretrained": "ResNet18 Pretrained (Img)",
        "ResNet18(all)": "ResNet18 (all)",
        "全件": "All (1,012)",
    }
    return mapping.get(lbl, lbl)


def plot_per_axis_errors(
    condition_evals: List[Tuple[str, Dict[str, Any]]],
    out_png: str,
    title: Optional[str] = None,
    lang: str = "ja",
) -> None:
    """5本指 (%pt) と手首 (°) の軸別 MAE を 2 パネルで描画する（日英対応）。"""
    configure_japanese_font()
    if not condition_evals:
        return

    is_en = (lang == "en")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.6), dpi=180, gridspec_kw={"width_ratios": [3.2, 1.2]})
    finger_keys = ("thumb_pct", "index_pct", "middle_pct", "ring_pct", "pinky_pct")
    finger_labels = ("Thumb", "Index", "Middle", "Ring", "Pinky") if is_en else ("親指", "人差し指", "中指", "薬指", "小指")
    x = np.arange(len(finger_keys))
    n_cond = len(condition_evals)
    width = min(0.78 / max(1, n_cond), 0.22)
    colors = ["#94a3b8", "#f59e0b", "#10b981", "#2563eb", "#7c3aed", "#ec4899", "#dc2626"]

    for i, (cond_lbl, ev) in enumerate(condition_evals):
        axes_d = ev["overall"]["per_axis_mae"]
        vals = [axes_d[k]["mean"] or 0.0 for k in finger_keys]
        offset = (i - (n_cond - 1) / 2.0) * width
        ax1.bar(x + offset, vals, width=width, label=_fmt_cond_label(cond_lbl, is_en), color=colors[i % len(colors)])

    ax1.set_title("5-Finger Flexion MAE (%pt) [Lower is Better]" if is_en else "5本指の屈曲率誤差 (%pt) [低いほど良い]", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(finger_labels)
    ax1.set_ylabel("Mean Absolute Error (%pt)" if is_en else "平均絶対誤差 (%pt)")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8.5)

    w_labels = [_fmt_cond_label(c, is_en) for c, _ in condition_evals]
    w_vals = [ev["overall"]["per_axis_mae"]["wrist_deg"]["mean"] or 0.0 for _, ev in condition_evals]
    ax2.bar(range(len(w_labels)), w_vals, color=[colors[i % len(colors)] for i in range(len(w_labels))])
    ax2.set_title("Wrist Angle MAE (deg) [Lower is Better]" if is_en else "手首角度の誤差 (°) [低いほど良い]", fontweight="bold")
    ax2.set_xticks(range(len(w_labels)))
    ax2.set_xticklabels(w_labels, rotation=20, ha="right", fontsize=8.5)
    ax2.set_ylabel("Mean Absolute Error (deg)" if is_en else "平均絶対誤差 (°)")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    max_w = max(w_vals) if w_vals else 1.0
    ax2.set_ylim(0, max(max_w * 1.22, max_w + 1.0, 1.0))
    for i, v in enumerate(w_vals):
        ax2.text(i, v + max(max_w * 0.03, 0.08), f"{v:.1f}°", ha="center", fontsize=8.5, fontweight="bold")

    default_title = (
        "Per-Axis Mean Absolute Error (Finger Flexion %pt vs. Wrist Angle deg)"
        if is_en
        else "軸別平均絶対誤差（指屈曲率 %pt と 手首角度 ° を分離評価）"
    )
    fig.suptitle(title or default_title, fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def plot_static_vs_dynamic(
    condition_evals: List[Tuple[str, Dict[str, Any]]],
    out_png: str,
    lang: str = "ja",
) -> None:
    """静的指文字（41文字・123件）と動的指文字（5文字・15件）の比較グラフを出力する（日英対応）。"""
    configure_japanese_font()
    if not condition_evals:
        return

    is_en = (lang == "en")
    labels = [_fmt_cond_label(c, is_en) for c, _ in condition_evals]
    x = np.arange(len(labels))
    w = 0.35

    def _safe_sub(ev_d: Dict[str, Any], key: str, metric: str, subkey: str) -> float:
        ov = ev_d.get(key, {}).get("overall")
        if not ov:
            return 0.0
        val = ov.get(metric, {}).get(subkey)
        return float(val) if val is not None else 0.0

    st_acc = [_safe_sub(ev, "static", "character_accuracy", "pct") for _, ev in condition_evals]
    dy_acc = [_safe_sub(ev, "dynamic", "character_accuracy", "pct") for _, ev in condition_evals]
    st_mae = [_safe_sub(ev, "static", "finger_mae_pct", "mean") for _, ev in condition_evals]
    dy_mae = [_safe_sub(ev, "dynamic", "finger_mae_pct", "mean") for _, ev in condition_evals]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5), dpi=180)
    ax1.bar(x - w / 2, st_acc, width=w, label=("Static Signs (41 cls, 123)" if is_en else "静的指文字 (41文字・123件)"), color="#2563eb")
    ax1.bar(x + w / 2, dy_acc, width=w, label=("Dynamic Signs (5 cls, 15)" if is_en else "動的指文字 (5文字・15件)"), color="#f59e0b")
    ax1.set_title("Static vs. Dynamic: Character Accuracy (%)" if is_en else "静的 vs 動的：文字正答率 (%)", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=15, ha="right")
    ax1.set_ylabel("Accuracy (%) [Higher is Better]" if is_en else "正答率 (%) [高いほど良い]")
    ax1.set_ylim(0, 110)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8.5)

    ax2.bar(x - w / 2, st_mae, width=w, label=("Static Signs" if is_en else "静的指文字"), color="#10b981")
    ax2.bar(x + w / 2, dy_mae, width=w, label=("Dynamic Signs" if is_en else "動的指文字"), color="#ef4444")
    ax2.set_title("Static vs. Dynamic: 5-Finger MAE (%pt)" if is_en else "静的 vs 動的：5本指平均誤差 (%pt)", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=15, ha="right")
    ax2.set_ylabel("5-Finger MAE (%pt) [Lower is Better]" if is_en else "5本指平均誤差 (%pt) [低いほど良い]")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8.5)

    fig.suptitle(
        "Static vs. Dynamic Fingerspelling (no, mo, ri, wo, nn)" if is_en else "静的指文字と動的指文字（の・も・り・を・ん）の性能比較",
        fontsize=12, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    plt.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def plot_fewshot_detailed_summary(
    condition_evals: List[Tuple[str, Dict[str, Any]]],
    out_png: str,
    lang: str = "ja",
) -> None:
    """全体 vs 有効のみ・文字正答率・許容誤差±10成功率・指MAE・無効出力率を4パネル表示（日英対応）。"""
    configure_japanese_font()
    if not condition_evals:
        return

    is_en = (lang == "en")
    labels = [_fmt_cond_label(c, is_en) for c, _ in condition_evals]
    x = np.arange(len(labels))
    w = 0.35

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.4), dpi=180)
    (ax1, ax2), (ax3, ax4) = axes

    # 1. 文字正答率 & Macro-F1
    acc_ov = [ev["overall"]["character_accuracy"]["pct"] or 0.0 for _, ev in condition_evals]
    f1_ov = [ev["overall"]["macro_f1_pct"] or 0.0 for _, ev in condition_evals]
    ax1.bar(x - w / 2, acc_ov, width=w, label=("Character Accuracy (Overall)" if is_en else "文字正答率 (Overall)"), color="#2563eb")
    ax1.bar(x + w / 2, f1_ov, width=w, label=("Macro-F1 (46 classes)" if is_en else "Macro-F1 (46クラス)"), color="#60a5fa")
    ax1.set_title("Character Recognition (Free Generation)" if is_en else "文字認識性能（自由生成）", fontweight="bold")
    ax1.set_xticks(x); ax1.set_xticklabels(labels, rotation=15, ha="right", fontsize=8.5)
    ax1.set_ylabel("% [Higher is Better]" if is_en else "% [高いほど良い]"); ax1.set_ylim(0, 110); ax1.grid(axis="y", ls="--", alpha=0.35); ax1.legend(fontsize=8.5)

    # 2. 6軸許容誤差内成功率 (±10 / ±15) と 6軸完全一致率
    tol10 = [ev["overall"]["tol10_all6"]["pct"] or 0.0 for _, ev in condition_evals]
    tol15 = [ev["overall"]["tol15_all6"]["pct"] or 0.0 for _, ev in condition_evals]
    em6 = [ev["overall"]["exact_match_6axis"]["pct"] or 0.0 for _, ev in condition_evals]
    w3 = 0.26
    ax2.bar(x - w3, em6, width=w3, label=("6-Axis Exact Match" if is_en else "6軸完全一致"), color="#7c3aed")
    ax2.bar(x, tol10, width=w3, label=("All 6 Axes within ±10" if is_en else "全6軸 ±10 以内"), color="#10b981")
    ax2.bar(x + w3, tol15, width=w3, label=("All 6 Axes within ±15" if is_en else "全6軸 ±15 以内"), color="#34d399")
    ax2.set_title("6-Axis Action Success Rate (Finger %pt & Wrist deg)" if is_en else "6軸動作の成功率（指%pt・手首° 両立）", fontweight="bold")
    ax2.set_xticks(x); ax2.set_xticklabels(labels, rotation=15, ha="right", fontsize=8.5)
    ax2.set_ylabel("Success Rate (%) [Higher is Better]" if is_en else "成功率 (%) [高いほど良い]"); ax2.set_ylim(0, 110); ax2.grid(axis="y", ls="--", alpha=0.35); ax2.legend(fontsize=8.5)

    # 3. 5本指平均誤差（Overall vs Valid-Only）
    mae_ov = [ev["overall"]["finger_mae_pct"]["mean"] or 0.0 for _, ev in condition_evals]
    mae_vo = [ev["valid_only"]["finger_mae_pct"]["mean"] or 0.0 for _, ev in condition_evals]
    ax3.bar(x - w / 2, mae_ov, width=w, label=("Overall (All Samples)" if is_en else "全体 (Overall)"), color="#ef4444")
    ax3.bar(x + w / 2, mae_vo, width=w, label=("Valid Actions Only" if is_en else "有効出力のみ (Valid-Only)"), color="#f97316")
    ax3.set_title("uHand 5-Finger Flexion MAE (%pt)" if is_en else "uHand 5本指の平均誤差 (%pt)", fontweight="bold")
    ax3.set_xticks(x); ax3.set_xticklabels(labels, rotation=15, ha="right", fontsize=8.5)
    ax3.set_ylabel("MAE (%pt) [Lower is Better]" if is_en else "平均誤差 (%pt) [低いほど良い]"); ax3.grid(axis="y", ls="--", alpha=0.35); ax3.legend(fontsize=8.5)

    # 4. 無効出力率（文字認識失敗 vs アクション生成失敗を分離表示）
    inv_kana = [ev["overall"]["invalid_rates"]["kana_invalid_rate_pct"] for _, ev in condition_evals]
    inv_act = [ev["overall"]["invalid_rates"]["action_invalid_rate_pct"] for _, ev in condition_evals]
    inv_all = [ev["overall"]["invalid_rates"]["overall_invalid_rate_pct"] for _, ev in condition_evals]
    ax4.bar(x - w3, inv_kana, width=w3, label=("Kana Parse Fail Rate" if is_en else "文字認識失敗率"), color="#f59e0b")
    ax4.bar(x, inv_act, width=w3, label=("Action Token Fail Rate" if is_en else "動作トークン無効率"), color="#dc2626")
    ax4.bar(x + w3, inv_all, width=w3, label=("Overall Invalid Rate" if is_en else "総合無効率"), color="#475569")
    ax4.set_title("Invalid Output Breakdown (Kana vs. Action)" if is_en else "無効出力率の内訳（文字認識 vs 動作トークン）", fontweight="bold")
    ax4.set_xticks(x); ax4.set_xticklabels(labels, rotation=15, ha="right", fontsize=8.5)
    ax4.set_ylabel("Invalid Rate (%) [Lower is Better]" if is_en else "無効率 (%) [低いほど良い]"); ax4.set_ylim(0, 108); ax4.grid(axis="y", ls="--", alpha=0.35); ax4.legend(fontsize=8.2)

    fig.suptitle(
        "Phase 1 Strict Free-Generation VLA Evaluation (138 Test Samples, Overall vs. Valid-Only)"
        if is_en
        else "Phase 1 厳密自由生成評価サマリー（138件テスト・全体 vs 有効出力のみ）",
        fontsize=12.5, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    plt.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
