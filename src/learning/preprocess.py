import os
import glob
import numpy as np
import pandas as pd

# 指文字（ひらがな50音）のうち、動きを伴う文字
DYNAMIC_HIRAGANA = {"no", "ri", "nn", "mo", "wo"}
MOTION_WINDOW = 8


def normalize_hand_data(hand_coords):
    """
    1つの手(21箇所 * 3次元 = 63次元)の座標データを正規化します。
    - 手首(ID: 0)を原点(0, 0, 0)とする相対座標に変換
    - 手首(ID: 0)から中指の付け根(ID: 9)の距離が1.0になるようにスケール変換
    """
    coords = np.asarray(hand_coords, dtype=float).reshape(21, 3)

    # 手が検出されていない(すべて0.0)の場合はそのまま返す
    if np.all(coords == 0.0):
        return coords.flatten()

    # 1. 手首を基準(原点)にする
    wrist = coords[0]
    relative_coords = coords - wrist

    # 2. スケール正規化 (手首から中指の付け根までの距離で割る)
    mcp_joint = relative_coords[9]
    distance = np.linalg.norm(mcp_joint)

    if distance > 0.0:
        normalized_coords = relative_coords / distance
    else:
        normalized_coords = relative_coords

    return normalized_coords.flatten()


def add_extra_geometric_features(normalized_coords_flat):
    """
    すでに正規化（または回転）された63次元の相対座標から、
    83次元の追加幾何・方向特徴量（指先間距離、3D関節角度、手のひら法線、仮想格子補間点、
    各指の3D方向単位ベクトル、隣接指先間の符号付き相対オフセット）を算出し、
    結合して146次元にして返します。
    """
    coords = np.asarray(normalized_coords_flat, dtype=float).reshape(21, 3)
    if np.all(coords == 0.0):
        return np.zeros(146)

    extra_features = []
    fingertips = [4, 8, 12, 16, 20]
    mcp_joints = [2, 5, 9, 13, 17]

    # (a) 指先間の相互距離 (10ペア)
    for i in range(len(fingertips)):
        for j in range(i + 1, len(fingertips)):
            dist = np.linalg.norm(coords[fingertips[i]] - coords[fingertips[j]])
            extra_features.append(dist)

    # (b) 各指先から手首(0)までの距離 (5次元)
    for tip in fingertips:
        dist = np.linalg.norm(coords[tip] - coords[0])
        extra_features.append(dist)

    # (c) 各指先からベースジョイント(2, 5, 9, 13, 17)までの距離 (5次元)
    for tip, mcp in zip(fingertips, mcp_joints):
        dist = np.linalg.norm(coords[tip] - coords[mcp])
        extra_features.append(dist)

    # (d) 3D関節曲げ角度 (15次元: 0〜1に正規化して座標特徴とのスケールを揃える)
    triplets = [
        # 親指
        (0, 1, 2), (1, 2, 3), (2, 3, 4),
        # 人差し指
        (0, 5, 6), (5, 6, 7), (6, 7, 8),
        # 中指
        (0, 9, 10), (9, 10, 11), (10, 11, 12),
        # 薬指
        (0, 13, 14), (13, 14, 15), (14, 15, 16),
        # 小指
        (0, 17, 18), (17, 18, 19), (18, 19, 20)
    ]
    for a, b, c in triplets:
        u = coords[a] - coords[b]
        v = coords[c] - coords[b]
        norm_u = np.linalg.norm(u)
        norm_v = np.linalg.norm(v)
        if norm_u > 1e-7 and norm_v > 1e-7:
            cos_angle = np.dot(u, v) / (norm_u * norm_v)
            cos_angle = np.clip(cos_angle, -1.0, 1.0)
            angle = np.arccos(cos_angle) / np.pi
        else:
            angle = 0.0
        extra_features.append(angle)

    # (e) 手のひらの3D法線ベクトル (3次元)
    v1 = coords[5] - coords[0]
    v2 = coords[17] - coords[0]
    normal = np.cross(v1, v2)
    norm_n = np.linalg.norm(normal)
    if norm_n > 1e-7:
        normal = normal / norm_n
    else:
        normal = np.zeros(3)
    extra_features.extend(list(normal))

    # (f) 仮想格子補間点 (18次元: 5個のベース中点(15次元) + 手のひら中心(3次元))
    for mcp in mcp_joints:
        midpoint = (coords[0] + coords[mcp]) / 2.0
        extra_features.extend(list(midpoint))
    palm_center = (coords[0] + coords[5] + coords[17]) / 3.0
    extra_features.extend(list(palm_center))

    # (g) 各指の3D方向単位ベクトル (MCP -> Tip, 15次元: 「て・き・な・に・は」等の向き識別用)
    for mcp, tip in zip(mcp_joints, fingertips):
        vec = coords[tip] - coords[mcp]
        norm_v = np.linalg.norm(vec)
        if norm_v > 1e-6:
            extra_features.extend(list(vec / norm_v))
        else:
            extra_features.extend([0.0, 0.0, 0.0])

    # (h) 隣接指先間の符号付き相対ベクトル (12次元: 「う・ら・り」等の指の交差・重なり識別用)
    for t1, t2 in [(4, 8), (8, 12), (12, 16), (16, 20)]:
        extra_features.extend(list(coords[t1] - coords[t2]))

    return np.concatenate([normalized_coords_flat, np.array(extra_features)])


def extract_motion_features(raw_window, motion_weight=1.5):
    """
    直近ウィンドウ (最大 MOTION_WINDOW フレーム, shape=(L, 21, 3)) の生座標系列から、
    手のサイズで正規化した34次元の時系列・動き特徴量を抽出します。
    - 手首の速度ベクトル (3次元)
    - ウィンドウ全体の手首変位ベクトル (3次元)
    - 手首軌跡の曲率・中間オフセット (3次元: 「の」「り」「ん」等の曲線軌跡識別用)
    - 手首の平均移動スピード (1次元)
    - 5指先の相対変位ベクトル (15次元)
    - 5指先の平均移動スピード (5次元)
    - 親指-人差し指・人差し指-中指の開閉ダイナミクス (4次元: 「も」等の開閉動作識別用)
    """
    if len(raw_window) == 0:
        return np.zeros(34)

    seq = np.asarray(raw_window, dtype=float).reshape(-1, 21, 3)
    c_curr = seq[-1]
    if np.all(c_curr == 0.0):
        return np.zeros(34)

    valid_mask = np.abs(seq).sum(axis=(1, 2)) > 0
    seq = seq[valid_mask]
    if len(seq) <= 1:
        return np.zeros(34)

    scale = np.linalg.norm(c_curr[9] - c_curr[0])
    if scale < 1e-5:
        scale = 1.0

    # 1. 手首の軌跡特徴 (10次元)
    w = seq[:, 0, :]
    w_vel = (w[-1] - w[-2]) / scale
    w_disp = (w[-1] - w[0]) / scale
    mid = len(w) // 2
    w_curv = (w[mid] - 0.5 * (w[-1] + w[0])) / scale
    w_speed = float(np.mean(np.linalg.norm(np.diff(w, axis=0), axis=1)) / scale)

    # 2. 正規化座標上での指先相対運動特徴 (20次元)
    n_seq = np.array([normalize_hand_data(s.flatten()).reshape(21, 3) for s in seq])
    tips = [4, 8, 12, 16, 20]
    tip_disp = (n_seq[-1, tips, :] - n_seq[0, tips, :]).flatten()
    tip_speeds = np.mean(np.linalg.norm(np.diff(n_seq[:, tips, :], axis=0), axis=2), axis=0)

    # 3. 指先間距離の時間変化 (4次元)
    d48 = np.linalg.norm(n_seq[:, 4, :] - n_seq[:, 8, :], axis=1)
    d812 = np.linalg.norm(n_seq[:, 8, :] - n_seq[:, 12, :], axis=1)
    pinch = np.array([
        d48[-1] - d48[0],
        np.std(d48),
        d812[-1] - d812[0],
        np.std(d812),
    ])

    return np.concatenate([w_vel, w_disp, w_curv, [w_speed], tip_disp, tip_speeds, pinch]) * motion_weight


def extract_hand_features(hand_coords, raw_window=None, damp_motion=False):
    """
    手の生座標(63次元)および任意の直近フレーム窓から、
    静的幾何・方向特徴量(146次元) + 時系列動き特徴量(34次元) = 180次元の特徴ベクトルを生成します。
    """
    norm_coords = normalize_hand_data(hand_coords)
    static_feats = add_extra_geometric_features(norm_coords)
    if raw_window is None:
        motion_feats = np.zeros(34)
    else:
        motion_feats = extract_motion_features(raw_window)
        if damp_motion:
            motion_feats = motion_feats * 0.20
    return np.concatenate([static_feats, motion_feats])


def extract_sequence_frame_features(r_window, l_window, damp_motion=False):
    """
    右手・左手の直近フレーム窓 (shape=(L, 21, 3)) から両手合わせた 360 次元の特徴量を生成します。
    """
    r_win = np.asarray(r_window, dtype=float).reshape(-1, 21, 3)
    l_win = np.asarray(l_window, dtype=float).reshape(-1, 21, 3)
    r_feats = extract_hand_features(r_win[-1].flatten(), raw_window=r_win, damp_motion=damp_motion)
    l_feats = extract_hand_features(l_win[-1].flatten(), raw_window=l_win, damp_motion=damp_motion)
    return np.concatenate([r_feats, l_feats])


def rotate_landmarks_3d(coords_flat, roll, pitch, yaw):
    """
    フラット化された骨格座標 (63次元) を 3D 回転します。
    手首(ID: 0)はすでに(0,0,0)なので、そのまま原点中心で回転します。
    """
    coords = np.asarray(coords_flat, dtype=float).reshape(21, 3)
    if np.all(coords == 0.0):
        return coords.flatten()

    Rx = np.array([
        [1, 0, 0],
        [0, np.cos(roll), -np.sin(roll)],
        [0, np.sin(roll), np.cos(roll)]
    ])
    Ry = np.array([
        [np.cos(pitch), 0, np.sin(pitch)],
        [0, 1, 0],
        [-np.sin(pitch), 0, np.cos(pitch)]
    ])
    Rz = np.array([
        [np.cos(yaw), -np.sin(yaw), 0],
        [np.sin(yaw), np.cos(yaw), 0],
        [0, 0, 1]
    ])
    R = Rz @ Ry @ Rx

    rotated_coords = coords @ R.T
    return rotated_coords.flatten()


def rotate_raw_window_3d(raw_window, roll, pitch, yaw, scale=1.0, noise_std=0.0, rng=None):
    """
    生座標ウィンドウ (L, 21, 3) 全体に対して一貫した3D回転・スケール・微小ノイズを適用します。
    時系列の動き方向（手首軌跡・指先変位）を保ったままデータ拡張を行います。
    """
    seq = np.asarray(raw_window, dtype=float).reshape(-1, 21, 3).copy()
    if len(seq) == 0 or np.all(seq == 0.0):
        return seq

    Rx = np.array([
        [1, 0, 0],
        [0, np.cos(roll), -np.sin(roll)],
        [0, np.sin(roll), np.cos(roll)]
    ])
    Ry = np.array([
        [np.cos(pitch), 0, np.sin(pitch)],
        [0, 1, 0],
        [-np.sin(pitch), 0, np.cos(pitch)]
    ])
    Rz = np.array([
        [np.cos(yaw), -np.sin(yaw), 0],
        [np.sin(yaw), np.cos(yaw), 0],
        [0, 0, 1]
    ])
    R = Rz @ Ry @ Rx

    valid_mask = np.abs(seq).sum(axis=(1, 2)) > 0
    if not np.any(valid_mask):
        return seq

    # 最初の有効手首位置を基準にウィンドウ全体を回転・スケーリング
    origin = seq[valid_mask][0, 0, :].copy()
    for i in range(len(seq)):
        if valid_mask[i]:
            rel = (seq[i] - origin) @ R.T * scale
            if noise_std > 0.0 and rng is not None:
                rel = rel + rng.normal(0.0, noise_std, size=rel.shape)
            seq[i] = origin + rel
    return seq


def filter_active_frames(df, label="", mode="hiragana"):
    """
    録画CSVのDataFrameから:
    1. 両手とも未検出(すべて0.0)の空フレームを除去
    2. ひらがな(片手)モードでのMediaPipe左右反転ノイズを右手側に統一
    3. 動きがある手話(の・り・ん・も・を、または単語モード)では「動きが無い待機フレーム」を除去し、
       静止手話では開始・終了時の「手を上げ下げしているブレフレーム」を除去して、
       クリーンなフレーム配列 (timestamps, r_raw, l_raw, kept_indices) を返します。
    """
    r_cols = [f"R_joint_{i}_{coord}" for i in range(21) for coord in ["x", "y", "z"]]
    l_cols = [f"L_joint_{i}_{coord}" for i in range(21) for coord in ["x", "y", "z"]]

    if len(df) == 0:
        return np.array([]), np.empty((0, 21, 3)), np.empty((0, 21, 3)), np.array([], dtype=int)

    r_raw = df[r_cols].values.astype(float).reshape(-1, 21, 3)
    l_raw = df[l_cols].values.astype(float).reshape(-1, 21, 3)
    timestamps = df["timestamp"].values

    # ひらがなモードは片手(右手)のため、MediaPipeが左と誤認したフレームを右手に統合
    if mode == "hiragana":
        for i in range(len(r_raw)):
            if np.all(r_raw[i] == 0.0) and np.any(l_raw[i] != 0.0):
                r_raw[i] = l_raw[i]
                l_raw[i] = 0.0
            elif np.any(r_raw[i] != 0.0) and np.any(l_raw[i] != 0.0):
                l_raw[i] = 0.0

    # 1. 未検出（すべて0.0）フレームの除外
    valid_mask = (np.abs(r_raw).sum(axis=(1, 2)) > 0) | (np.abs(l_raw).sum(axis=(1, 2)) > 0)
    r_raw = r_raw[valid_mask]
    l_raw = l_raw[valid_mask]
    timestamps = timestamps[valid_mask]
    n = len(r_raw)
    if n == 0:
        return np.array([]), np.empty((0, 21, 3)), np.empty((0, 21, 3)), np.array([], dtype=int)

    is_dynamic = (mode == "words") or (label in DYNAMIC_HIRAGANA)
    r_norm = np.array([normalize_hand_data(x.flatten()).reshape(21, 3) for x in r_raw])
    l_norm = np.array([normalize_hand_data(x.flatten()).reshape(21, 3) for x in l_raw])

    if is_dynamic and n > 3:
        # 動きがある手話: ウィンドウ内の関節変化量・手首移動量を計算し、動きが無い待機フレームを削る
        win_disp = np.zeros(n)
        for i in range(1, n):
            s = max(0, i - MOTION_WINDOW + 1)
            p_span = (
                np.linalg.norm(r_norm[i] - r_norm[s], axis=1).mean()
                + np.linalg.norm(l_norm[i] - l_norm[s], axis=1).mean()
            )
            w_span = (
                np.linalg.norm(r_raw[i, 0] - r_raw[s, 0])
                + np.linalg.norm(l_raw[i, 0] - l_raw[s, 0])
            )
            # 画面下端(y > 0.96)から手を持ち上げているだけの初期フレームを除外
            if r_raw[s, 0, 1] > 0.96 and p_span < 0.15:
                w_span = 0.0
            win_disp[i] = p_span + 1.5 * w_span

        thr = max(0.05, 0.40 * float(np.max(win_disp)))
        keep = np.where(win_disp >= thr)[0]
        if len(keep) < 3:
            keep = np.arange(n)
    elif not is_dynamic and n > 4:
        # 静止手話: 手を出し入れする際の高速移動フレームを削り、安定したフレームを残す
        vels = np.zeros(n)
        r_d = np.linalg.norm(np.diff(r_raw, axis=0), axis=2).mean(axis=1)
        l_d = np.linalg.norm(np.diff(l_raw, axis=0), axis=2).mean(axis=1)
        vels[1:] = np.maximum(r_d, l_d)
        vels[0] = vels[1]

        thr = min(0.025, float(np.percentile(vels, 70)))
        keep = np.where(vels <= thr)[0]
        if len(keep) < 4:
            keep = np.argsort(vels)[: max(4, n // 2)]
            keep.sort()
    else:
        keep = np.arange(n)

    return timestamps, r_raw, l_raw, keep


def clean_raw_csv_files(raw_dir="data/raw/hiragana", mode="hiragana"):
    """
    raw_dir 内の生CSVファイルを走査し、
    - すべて0.0（手未検出）の空ファイルを削除
    - 各ファイル内の未検出(0.0)フレームや前後の不要な待機/ブレフレームをトリミングして保存
    します。
    """
    csv_files = sorted(glob.glob(os.path.join(raw_dir, "sign_language_*.csv")))
    removed_files = 0
    trimmed_frames = 0
    total_before = 0
    total_after = 0

    r_cols = [f"R_joint_{i}_{coord}" for i in range(21) for coord in ["x", "y", "z"]]
    l_cols = [f"L_joint_{i}_{coord}" for i in range(21) for coord in ["x", "y", "z"]]

    for file_path in csv_files:
        file_name = os.path.basename(file_path)
        base_name = file_name.replace("sign_language_", "").replace(".csv", "")
        parts = base_name.split("_")
        label = "_".join(parts[:-1]) if (len(parts) > 1 and parts[-1].isdigit()) else base_name

        try:
            df = pd.read_csv(file_path)
        except Exception:
            continue

        n_orig = len(df)
        total_before += n_orig

        timestamps, r_raw, l_raw, keep = filter_active_frames(df, label=label, mode=mode)
        if len(r_raw) == 0:
            # 有効なフレームが1つもない空ファイルは削除
            try:
                os.remove(file_path)
                removed_files += 1
                print(f"[空ファイル削除] {file_name} (全 {n_orig} フレームが未検出)")
            except Exception as e:
                print(f"ファイル削除エラー ({file_name}): {e}")
            continue

        # 動きがある手話はウィンドウ計算に必要な直前フレームも含めて連続区間を切り出す
        is_dynamic = (mode == "words") or (label in DYNAMIC_HIRAGANA)
        if is_dynamic and len(keep) > 0:
            start_idx = max(0, int(keep[0]) - (MOTION_WINDOW - 1))
            end_idx = int(keep[-1])
            save_indices = np.arange(start_idx, end_idx + 1)
        else:
            save_indices = keep

        n_new = len(save_indices)
        total_after += n_new
        if n_new < n_orig or mode == "hiragana":
            trimmed_frames += max(0, n_orig - n_new)
            rows = []
            for idx in save_indices:
                row = [timestamps[idx]] + list(r_raw[idx].flatten()) + list(l_raw[idx].flatten())
                rows.append(row)
            header = ["timestamp"] + r_cols + l_cols
            out_df = pd.DataFrame(rows, columns=header)
            out_df.to_csv(file_path, index=False)

    return {
        "removed_files": removed_files,
        "trimmed_frames": trimmed_frames,
        "total_before": total_before,
        "total_after": total_after,
    }


def preprocess_csv(input_path, label, augment_factor=4, mode="hiragana"):
    """
    生データのCSVを読み込み、不要フレームの除去・幾何正規化・時系列動き特徴抽出および
    データ拡張を施したデータリスト（各行にlabelを付与）を返します。
    """
    if not os.path.exists(input_path):
        print(f"エラー: ファイルが見つかりません {input_path}")
        return []

    df = pd.read_csv(input_path)
    timestamps, r_raw, l_raw, keep_indices = filter_active_frames(df, label=label, mode=mode)
    if len(r_raw) == 0 or len(keep_indices) == 0:
        return []

    is_dynamic = (mode == "words") or (label in DYNAMIC_HIRAGANA)
    damp_motion = not is_dynamic
    normalized_rows = []

    seed = abs(hash(os.path.basename(input_path))) % (2**32)
    rng = np.random.default_rng(seed)
    max_angle_rad = 8.0 * np.pi / 180.0

    for idx in keep_indices:
        start = max(0, idx - MOTION_WINDOW + 1)
        r_win = r_raw[start : idx + 1]
        l_win = l_raw[start : idx + 1]
        timestamp = timestamps[idx]

        # 1. 元の特徴量データ（360次元）
        feats = extract_sequence_frame_features(r_win, l_win, damp_motion=damp_motion)
        normalized_rows.append([timestamp] + list(feats) + [label])

        # 2. ウィンドウ全体の一貫した微小3D回転・スケール拡張 (±8度)
        for i in range(augment_factor):
            r_roll, r_pitch, r_yaw = rng.uniform(-max_angle_rad, max_angle_rad, 3)
            l_roll, l_pitch, l_yaw = rng.uniform(-max_angle_rad, max_angle_rad, 3)
            r_scale = rng.uniform(0.94, 1.06)
            l_scale = rng.uniform(0.94, 1.06)

            r_win_aug = rotate_raw_window_3d(r_win, r_roll, r_pitch, r_yaw, scale=r_scale, noise_std=0.002, rng=rng)
            l_win_aug = rotate_raw_window_3d(l_win, l_roll, l_pitch, l_yaw, scale=l_scale, noise_std=0.002, rng=rng)

            feats_aug = extract_sequence_frame_features(r_win_aug, l_win_aug, damp_motion=damp_motion)
            aug_timestamp = f"{timestamp}_aug_{i+1}"
            normalized_rows.append([aug_timestamp] + list(feats_aug) + [label])

    return normalized_rows


def preprocess_all_raw_data(
    raw_dir="data/raw", output_csv="data/processed/dataset.csv"
):
    """
    raw_dir 内のすべての `sign_language_*.csv` を走査し、
    不要フレームの整理を行った上で一括前処理を行い、1つのCSVファイルとして保存します。
    """
    mode = "words" if "words" in raw_dir or "words" in output_csv else "hiragana"

    # 前処理の前に空ファイルや未検出フレームをクリーンアップ
    clean_stats = clean_raw_csv_files(raw_dir=raw_dir, mode=mode)
    if clean_stats["removed_files"] > 0 or clean_stats["trimmed_frames"] > 0:
        print(
            f"[データ整理] 空ファイル削除: {clean_stats['removed_files']}件, "
            f"無動作・未検出フレーム削除: {clean_stats['trimmed_frames']}フレーム "
            f"({clean_stats['total_before']} ➔ {clean_stats['total_after']})"
        )

    search_path = os.path.join(raw_dir, "sign_language_*.csv")
    csv_files = sorted(glob.glob(search_path))

    if not csv_files:
        print(
            f"お知らせ: {raw_dir} 内に sign_language_*.csv ファイルが見当たらなかったため、処理をスキップしました。"
        )
        return

    all_data = []

    # ヘッダー作成: 右手(座標63 + 幾何・方向83 + 動き34 = 180次元) + 左手(180次元) = 合計360次元
    header = ["timestamp"]
    for i in range(21):
        header.extend([f"R_joint_{i}_x", f"R_joint_{i}_y", f"R_joint_{i}_z"])
    for i in range(83):
        header.append(f"R_extra_{i}")
    for i in range(34):
        header.append(f"R_motion_{i}")
    for i in range(21):
        header.extend([f"L_joint_{i}_x", f"L_joint_{i}_y", f"L_joint_{i}_z"])
    for i in range(83):
        header.append(f"L_extra_{i}")
    for i in range(34):
        header.append(f"L_motion_{i}")
    header.append("label")

    for file_path in csv_files:
        file_name = os.path.basename(file_path)
        base_name = file_name.replace("sign_language_", "").replace(".csv", "")
        parts = base_name.split("_")

        if len(parts) > 1 and parts[-1].isdigit():
            label = "_".join(parts[:-1])
        else:
            label = base_name

        print(f"解析中: {file_name} ➔ ラベル判別: '{label}'")
        rows = preprocess_csv(file_path, label, mode=mode)
        all_data.extend(rows)

    if all_data:
        os.makedirs(os.path.dirname(output_csv), exist_ok=True)
        dataset_df = pd.DataFrame(all_data, columns=header)
        dataset_df.to_csv(output_csv, index=False)
        print(
            f"データセット作成完了: 全 {len(dataset_df)} フレームの特徴量データを {output_csv} に統合しました。"
        )
    else:
        print("エラー: 処理できる有効なデータがありませんでした。")


if __name__ == "__main__":
    preprocess_all_raw_data()
