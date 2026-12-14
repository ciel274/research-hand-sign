"""OpenVLA 互換の dataset_statistics.json 正規化・逆正規化ユーティリティ.

本家 OpenVLA では学習データごとに `dataset_statistics.json` を保存し、
推論時に `predict_action(..., unnorm_key="uhand_jsl")` で `q01`/`q99` (または `min`/`max`) を参照して
[-1, 1] のモデル出力を実ロボットの物理関節値へ逆正規化する。

# [MODIFIED from OpenVLA]
# - 対象ロボットを uHand 6自由度 [thumb, index, middle, ring, pinky, wrist] に定義
#   - 5本指: 0% (完全に伸ばす) 〜 100% (完全に握る)
#   - 手首:  20° 〜 160° (正面 90°)
# - 物理範囲が明確なサーボ角度なので、標準の `bounds` ([0..100, 20..160]) と
#   本家互換の `q01`/`q99` の両方を `dataset_statistics.json` に保存する。
"""
import json
import os
from typing import Any, Dict, Iterable, Sequence

import numpy as np

UHAND_ACTION_DIM = 6
UHAND_ACTION_NAMES = ["thumb", "index", "middle", "ring", "pinky", "wrist"]
DEFAULT_UNNORM_KEY = "uhand_jsl"

# uHand サーボの物理レンジ (0..100% x5指 + 手首 20..160°)
UHAND_PHYSICAL_MIN = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 20.0], dtype=np.float32)
UHAND_PHYSICAL_MAX = np.array([100.0, 100.0, 100.0, 100.0, 100.0, 160.0], dtype=np.float32)


def compute_dataset_statistics(
    actions: Iterable[Sequence[float]],
    dataset_name: str = DEFAULT_UNNORM_KEY,
) -> Dict[str, Any]:
    """行動配列の集合から OpenVLA 互換の `dataset_statistics.json` 辞書を生成する。"""
    arr = np.asarray(list(actions), dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != UHAND_ACTION_DIM:
        raise ValueError(f"Expected actions shape (N, {UHAND_ACTION_DIM}), got {arr.shape}")

    stats = {
        dataset_name: {
            "action": {
                "mean": arr.mean(axis=0).tolist(),
                "std": arr.std(axis=0).tolist(),
                "min": arr.min(axis=0).tolist(),
                "max": arr.max(axis=0).tolist(),
                "q01": np.quantile(arr, 0.01, axis=0).tolist(),
                "q99": np.quantile(arr, 0.99, axis=0).tolist(),
                # [MODIFIED from OpenVLA] サーボ物理レンジも併記し、全指で安定したスケーリングを可能にする
                "physical_min": UHAND_PHYSICAL_MIN.tolist(),
                "physical_max": UHAND_PHYSICAL_MAX.tolist(),
                "mask": [True] * UHAND_ACTION_DIM,
                "names": list(UHAND_ACTION_NAMES),
            },
            "num_transitions": int(arr.shape[0]),
            "num_trajectories": int(arr.shape[0]),
        }
    }
    return stats


def save_dataset_statistics(stats: Dict[str, Any], out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "dataset_statistics.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    return path


def load_dataset_statistics(path_or_dir: str) -> Dict[str, Any]:
    path = os.path.join(path_or_dir, "dataset_statistics.json") if os.path.isdir(path_or_dir) else path_or_dir
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def normalize_action(
    raw_action: Sequence[float],
    norm_stats: Dict[str, Any],
    unnorm_key: str = DEFAULT_UNNORM_KEY,
    use_physical_bounds: bool = True,
) -> np.ndarray:
    """uHand 物理値 [0..100, ..., 20..160] を OpenVLA 互換の [-1, 1] 範囲へ正規化する。"""
    act = np.asarray(raw_action, dtype=np.float32)
    a_stats = norm_stats[unnorm_key]["action"]
    if use_physical_bounds and "physical_min" in a_stats and "physical_max" in a_stats:
        low = np.asarray(a_stats["physical_min"], dtype=np.float32)
        high = np.asarray(a_stats["physical_max"], dtype=np.float32)
    else:
        low = np.asarray(a_stats["q01"], dtype=np.float32)
        high = np.asarray(a_stats["q99"], dtype=np.float32)
    denom = np.where((high - low) > 1e-6, high - low, 1.0)
    norm = 2.0 * (act - low) / denom - 1.0
    return np.clip(norm, -1.0, 1.0).astype(np.float32)


def unnormalize_action(
    norm_action: Sequence[float],
    norm_stats: Dict[str, Any],
    unnorm_key: str = DEFAULT_UNNORM_KEY,
    use_physical_bounds: bool = True,
) -> np.ndarray:
    """[-1, 1] の正規化アクションを uHand の物理値 [0..100, ..., 20..160] へ逆正規化する。"""
    act = np.clip(np.asarray(norm_action, dtype=np.float32), -1.0, 1.0)
    a_stats = norm_stats[unnorm_key]["action"]
    if use_physical_bounds and "physical_min" in a_stats and "physical_max" in a_stats:
        low = np.asarray(a_stats["physical_min"], dtype=np.float32)
        high = np.asarray(a_stats["physical_max"], dtype=np.float32)
    else:
        low = np.asarray(a_stats["q01"], dtype=np.float32)
        high = np.asarray(a_stats["q99"], dtype=np.float32)
    raw = 0.5 * (act + 1.0) * (high - low) + low
    return np.clip(raw, UHAND_PHYSICAL_MIN, UHAND_PHYSICAL_MAX).astype(np.float32)
