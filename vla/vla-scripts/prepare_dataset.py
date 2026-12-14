"""既存の 1,150 件の手話録画 CSV (+ 手本画像) から OpenVLA 互換の
Vision + Language + Action データセット (`data/vla_uhand_jsl/`) を自動生成するスクリプト.

生成物:
  data/vla_uhand_jsl/
  ├── images/                    # 各試行から描画した 224x224 カラー骨格＋軌跡画像 (PNG)
  ├── dataset_statistics.json    # OpenVLA 互換の正規化統計 (unnorm_key="uhand_jsl")
  ├── train_all.jsonl            # 学習用全件 (テスト試行と完全分離・データリークなし)
  ├── fewshot_1.jsonl            # 1-shot (1文字あたり1件 = 46件)
  ├── fewshot_3.jsonl            # 3-shot (1文字あたり3件 = 138件)
  ├── fewshot_5.jsonl            # 5-shot (1文字あたり5件 = 230件)
  ├── test.jsonl                 # 評価用テストセット (各文字3件の未知試行 = 最大138件)
  └── summary.json               # 件数・分割サマリー

使い方:
  .venv/bin/python vla/vla-scripts/prepare_dataset.py
"""
import argparse
import glob
import json
import os
import re
import sys
from collections import defaultdict
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VLA_DIR = os.path.join(BASE_DIR, "vla")
SRC_DIR = os.path.join(BASE_DIR, "src")
if VLA_DIR not in sys.path:
    sys.path.insert(0, VLA_DIR)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from learning.ollama_dialogue import DYNAMIC_SIGNS, ROMAJI_TO_KANA_MAP, SIGN_BEND_TABLE
from viewer.bridge_vla import compute_finger_flexion_angles
from prismatic.vla.materialization import (
    DEFAULT_UNNORM_KEY,
    compute_dataset_statistics,
    save_dataset_statistics,
)

# MediaPipe 21関節の指ごとの接続定義と識別色 (VLM が5本指の重なりを視覚的に区別しやすくする)
FINGER_CHAINS: List[Tuple[List[Tuple[int, int]], Tuple[int, int, int]]] = [
    ([(0, 1), (1, 2), (2, 3), (3, 4)], (255, 110, 110)),       # 親指: 赤系
    ([(0, 5), (5, 6), (6, 7), (7, 8)], (80, 220, 140)),        # 人差し指: 緑系
    ([(0, 9), (9, 10), (10, 11), (11, 12)], (80, 180, 255)),   # 中指: 青系
    ([(0, 13), (13, 14), (14, 15), (15, 16)], (250, 200, 70)), # 薬指: 黄系
    ([(0, 17), (17, 18), (18, 19), (19, 20)], (210, 120, 255)),# 小指: 紫系
    ([(5, 9), (9, 13), (13, 17)], (170, 185, 205)),            # 手のひら横接続: 灰青
]


def load_active_hand_sequence(csv_path: str) -> np.ndarray:
    """CSV から有効な右手(未検出時は左手)の 21x3 座標系列 (T, 21, 3) を読み込む。"""
    df = pd.read_csv(csv_path)
    if len(df) == 0:
        return np.zeros((0, 21, 3), dtype=np.float32)

    r_cols = [c for c in df.columns if c.startswith("R_joint_")]
    l_cols = [c for c in df.columns if c.startswith("L_joint_")]
    r_arr = df[r_cols].values.astype(np.float32).reshape(-1, 21, 3) if len(r_cols) == 63 else np.zeros((len(df), 21, 3), dtype=np.float32)
    l_arr = df[l_cols].values.astype(np.float32).reshape(-1, 21, 3) if len(l_cols) == 63 else np.zeros((len(df), 21, 3), dtype=np.float32)

    frames: List[np.ndarray] = []
    for i in range(len(df)):
        if np.any(r_arr[i] != 0.0):
            frames.append(r_arr[i])
        elif np.any(l_arr[i] != 0.0):
            frames.append(l_arr[i])
    if not frames:
        return np.zeros((0, 21, 3), dtype=np.float32)
    return np.stack(frames, axis=0)


def render_skeleton_image(seq: np.ndarray, size: int = 224) -> Image.Image:
    """手の 3D 骨格系列 (T, 21, 3) から 224x224 の視覚入力画像を生成する。

    ・代表ポーズ(中央フレーム)の5本指を色分けして太く描画
    ・動きがある指文字(の・り・ん・も・を等)でも軌跡が見えるよう、
      始点→中点→終点の人差し指先端・手首の移動軌跡を半透明風に重ね描きする
    """
    img = Image.new("RGB", (size, size), (15, 20, 30))
    draw = ImageDraw.Draw(img)

    # 全フレームを通じたバウンディングボックスで画面中央に収める（相対位置と移動軌跡を保持）
    xy_all = seq[:, :, :2]  # (T, 21, 2)
    min_xy = xy_all.min(axis=(0, 1))
    max_xy = xy_all.max(axis=(0, 1))
    span = float(max(max_xy[0] - min_xy[0], max_xy[1] - min_xy[1], 1e-4))
    pad = size * 0.14
    scale = (size - 2.0 * pad) / span
    cx = (min_xy[0] + max_xy[0]) * 0.5
    cy = (min_xy[1] + max_xy[1]) * 0.5

    def to_px(pt: np.ndarray) -> Tuple[float, float]:
        x = size * 0.5 + (float(pt[0]) - cx) * scale
        y = size * 0.5 + (float(pt[1]) - cy) * scale
        return x, y

    # 1. 動きの軌跡（手首0番・人差し指先端8番）を背面に描画
    if len(seq) >= 4:
        sample_idx = np.linspace(0, len(seq) - 1, min(14, len(seq))).astype(int)
        for j_idx, col in ((0, (70, 95, 130)), (8, (255, 180, 60))):
            pts = [to_px(seq[t, j_idx]) for t in sample_idx]
            for k in range(len(pts) - 1):
                draw.line([pts[k], pts[k + 1]], fill=col, width=2)
            # 終点マーカー
            ex, ey = pts[-1]
            draw.ellipse([ex - 3, ey - 3, ex + 3, ey + 3], fill=col)

    # 2. 代表フレーム（中央付近）の骨格を描画（奥行きzを関節円の大きさへ反映）
    mid_frame = seq[len(seq) // 2]
    z_vals = mid_frame[:, 2]
    z_min, z_max = float(z_vals.min()), float(z_vals.max())
    z_span = max(z_max - z_min, 1e-4)

    for edges, color in FINGER_CHAINS:
        for a, b in edges:
            draw.line([to_px(mid_frame[a]), to_px(mid_frame[b])], fill=color, width=4)

    for j in range(21):
        px, py = to_px(mid_frame[j])
        # 手前にある関節ほど大きく、奥にある関節ほど小さく描画して奥行き情報を画像へ埋め込む
        depth_norm = 1.0 - (float(mid_frame[j, 2]) - z_min) / z_span
        r = 3.0 + depth_norm * 3.5
        fill = (255, 255, 255) if j in (4, 8, 12, 16, 20) else (200, 215, 235)
        draw.ellipse([px - r, py - r, px + r, py + r], fill=fill, outline=(15, 20, 30), width=1)

    return img


def compute_trial_uhand_action(seq: np.ndarray, romaji: str) -> List[float]:
    """録画試行から uHand の 6自由度アクション [親, 人, 中, 薬, 小, 手首] を算出する。

    実測骨格からの指屈曲角と、uhand_receiver.ino の実機キャリブレーション済み
    SIGN_BEND_TABLE をブレンド(または実測ベースで安定化)し、実機uHandにそのまま送れる
    物理範囲 [0..100% ×5, 20..160°] のターゲットを作る。
    """
    mid_idx = len(seq) // 2
    window = seq[max(0, mid_idx - 2): min(len(seq), mid_idx + 3)]
    bends_list = []
    for frame in window:
        ang = compute_finger_flexion_angles(frame)
        bends_list.append([
            float(np.clip(ang[k] / 120.0 * 100.0, 0.0, 100.0))
            for k in ("thumb", "index", "middle", "ring", "pinky")
        ])
    measured = np.mean(bends_list, axis=0) if bends_list else np.zeros(5, dtype=np.float32)

    # キャリブレーション済み実機値があれば 0.7:0.3 で安定化（個人差ノイズを抑えつつ試行の連続性を残す）
    if romaji in SIGN_BEND_TABLE:
        calib = np.asarray(SIGN_BEND_TABLE[romaji], dtype=np.float32)
        bends = 0.7 * calib + 0.3 * measured
    else:
        bends = measured

    # 動きがある指文字は手首の水平移動方向から 55..125° を算出、静止文字は 90°
    wrist = 90.0
    if romaji in DYNAMIC_SIGNS and len(seq) >= 4:
        dx = float(seq[-1, 0, 0] - seq[0, 0, 0])
        wrist = float(np.clip(90.0 + dx * 220.0, 50.0, 130.0))

    return [round(float(x), 1) for x in bends] + [round(wrist, 1)]


def parse_label_and_trial(filename: str) -> Tuple[str, int]:
    base = os.path.basename(filename).replace("sign_language_", "").replace(".csv", "")
    m = re.match(r"^([a-z]+)_(\d+)$", base)
    if m:
        return m.group(1), int(m.group(2))
    return base, 0


def build_vla_dataset(
    raw_dir: str,
    out_dir: str,
    test_per_class: int = 3,
    img_size: int = 224,
) -> Dict[str, Any]:
    img_dir = os.path.join(out_dir, "images")
    os.makedirs(img_dir, exist_ok=True)

    csv_files = sorted(glob.glob(os.path.join(raw_dir, "sign_language_*.csv")))
    by_class: Dict[str, List[Tuple[int, str]]] = defaultdict(list)
    for path in csv_files:
        romaji, trial_id = parse_label_and_trial(path)
        if romaji in ROMAJI_TO_KANA_MAP:
            by_class[romaji].append((trial_id, path))

    train_records: List[Dict[str, Any]] = []
    test_records: List[Dict[str, Any]] = []
    fewshot_buckets: Dict[int, List[Dict[str, Any]]] = {1: [], 3: [], 5: []}

    for romaji in sorted(by_class.keys()):
        kana = ROMAJI_TO_KANA_MAP[romaji]
        trials = sorted(by_class[romaji], key=lambda x: x[0])

        valid_recs: List[Dict[str, Any]] = []
        for trial_id, csv_path in trials:
            seq = load_active_hand_sequence(csv_path)
            if len(seq) < 3:
                continue

            img_rel = os.path.join("images", f"{romaji}_{trial_id:03d}.png")
            img_abs = os.path.join(out_dir, img_rel)
            img = render_skeleton_image(seq, size=img_size)
            img.save(img_abs)

            action = compute_trial_uhand_action(seq, romaji)
            valid_recs.append({
                "id": f"{romaji}_{trial_id:03d}",
                "romaji": romaji,
                "kana": kana,
                "trial_id": trial_id,
                "is_dynamic": romaji in DYNAMIC_SIGNS,
                "image": img_rel,
                "instruction": "この日本手話（指文字）を認識し、uHandで同じ指文字を再現してください。",
                "action": action,
                "source_csv": os.path.relpath(csv_path, BASE_DIR),
            })

        if not valid_recs:
            continue

        # 末尾 test_per_class 件を未知テストセットに完全分離（データリーク防止）
        n_test = min(test_per_class, max(1, len(valid_recs) // 4))
        cls_test = valid_recs[-n_test:]
        cls_train = valid_recs[:-n_test]

        test_records.extend(cls_test)
        train_records.extend(cls_train)
        for k in (1, 3, 5):
            fewshot_buckets[k].extend(cls_train[:k])

    def _write_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    _write_jsonl(os.path.join(out_dir, "train_all.jsonl"), train_records)
    _write_jsonl(os.path.join(out_dir, "test.jsonl"), test_records)
    for k, rows in fewshot_buckets.items():
        _write_jsonl(os.path.join(out_dir, f"fewshot_{k}.jsonl"), rows)

    # OpenVLA 互換の dataset_statistics.json は学習セットのみから算出
    stats = compute_dataset_statistics([r["action"] for r in train_records], dataset_name=DEFAULT_UNNORM_KEY)
    stats_path = save_dataset_statistics(stats, out_dir)

    summary = {
        "num_classes": len(by_class),
        "train_all": len(train_records),
        "fewshot_1": len(fewshot_buckets[1]),
        "fewshot_3": len(fewshot_buckets[3]),
        "fewshot_5": len(fewshot_buckets[5]),
        "test": len(test_records),
        "dataset_statistics": os.path.relpath(stats_path, BASE_DIR),
        "unnorm_key": DEFAULT_UNNORM_KEY,
        "image_size": img_size,
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenVLA 互換の日本手話 uHand VLA データセットを生成")
    parser.add_argument("--raw_dir", default=os.path.join(BASE_DIR, "data", "raw", "hiragana"))
    parser.add_argument("--out_dir", default=os.path.join(BASE_DIR, "data", "vla_uhand_jsl"))
    parser.add_argument("--test_per_class", type=int, default=3)
    parser.add_argument("--img_size", type=int, default=224)
    args = parser.parse_args()

    summary = build_vla_dataset(
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        test_per_class=args.test_per_class,
        img_size=args.img_size,
    )
    print("=== OpenVLA 互換 uHand 手話データセット生成完了 ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
