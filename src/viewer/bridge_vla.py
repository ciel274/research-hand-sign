"""VLAモデルの出力層とCGビューア・ロボットハンド(uHand)のインターフェースブリッジ。

主な機能:
1. VLA出力の解釈:
   - 離散トークン列 ("<pose_12> <pose_5> ...") -> 126次元座標系列への逆量子化
   - 連続アクションベクトル ((N, 126)) -> 関節座標への整形
2. ロボットハンド (uHand) 向け制御値の計算:
   - 手の3D骨格から各指（親指・人差し指・中指・薬指・小指）の屈曲角を算出 (0度: 伸展 〜 90度: 屈曲)
   - uHandシリアルコマンド形式 (PWM値 500〜2500μs, ID 1〜5/6) へのエンコード
3. CGビューアおよび他システムとの連携:
   - 変換したモーションを HandViewer で即時プレビュー
   - CSV / JSON 形式での出力
"""
import argparse
import glob
import json
import os
import sys
import time
import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from motion_data import actions_to_frames, default_quantizer_path, load_csv, tokens_to_frames, parse_tokens, Motion

# uHandの標準的なサーボID割り当て (1:親指, 2:人差し指, 3:中指, 4:薬指, 5:小指, 6:手首回転)
UHAND_SERVO_MAP = {
    "thumb": 1,
    "index": 2,
    "middle": 3,
    "ring": 4,
    "pinky": 5,
    "wrist": 6,
}


def compute_finger_flexion_angles(hand_coords_21x3):
    """21点の手の関節座標 (21, 3) から各指の屈曲角度 (度) を算出する。
    
    戻り値:
        dict: 各指の名前と屈曲角 (0: まっすぐ伸びている, 90: 直角に曲がっている, 最大約140度)
    """
    coords = np.asarray(hand_coords_21x3, dtype=float)
    if not coords.any():
        return {k: 0.0 for k in ("thumb", "index", "middle", "ring", "pinky")}

    def _angle(p1, p2, p3):
        v1 = p1 - p2
        v2 = p3 - p2
        n1 = np.linalg.norm(v1)
        n2 = np.linalg.norm(v2)
        if n1 < 1e-6 or n2 < 1e-6:
            return 0.0
        cos = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
        # 180度(直線)なら屈曲0度、角度が狭まるほど曲がっているとみなす
        return float(np.degrees(np.pi - np.arccos(cos)))

    # 各指の代表的な関節(MCP, PIP, DIP)の角度
    # 親指: (1, 2, 3), 人差し指: (5, 6, 7), 中指: (9, 10, 11), 薬指: (13, 14, 15), 小指: (17, 18, 19)
    angles = {
        "thumb": _angle(coords[1], coords[2], coords[3]) + _angle(coords[2], coords[3], coords[4]) * 0.5,
        "index": _angle(coords[5], coords[6], coords[7]) + _angle(coords[6], coords[7], coords[8]) * 0.5,
        "middle": _angle(coords[9], coords[10], coords[11]) + _angle(coords[10], coords[11], coords[12]) * 0.5,
        "ring": _angle(coords[13], coords[14], coords[15]) + _angle(coords[14], coords[15], coords[16]) * 0.5,
        "pinky": _angle(coords[17], coords[18], coords[19]) + _angle(coords[18], coords[19], coords[20]) * 0.5,
    }
    # 0〜180の範囲にクリップ
    return {k: float(np.clip(v, 0.0, 180.0)) for k, v in angles.items()}


def flexion_to_uhand_pwm(flexion_deg, min_pwm=1500, max_pwm=2500, max_flexion=120.0):
    """指の屈曲角度 (0〜max_flexion度) を uHandサーボのPWMパルス幅 (μs) に変換する。
    
    通常 uHand は 1500μs付近が開き、2500μs(または500μs)付近が握りとなる。
    """
    ratio = np.clip(flexion_deg / max_flexion, 0.0, 1.0)
    pwm = min_pwm + ratio * (max_pwm - min_pwm)
    return int(np.clip(round(pwm), 500, 2500))


def generate_uhand_command(finger_angles, time_ms=100):
    """各指の角度辞書から uHand のシリアル制御プロトコル文字列を生成する。
    
    例: '#001P1500#002P1800#003P2100#004P1500#005P1500T0100!'
    """
    parts = []
    for finger, servo_id in UHAND_SERVO_MAP.items():
        if finger == "wrist":
            continue
        deg = finger_angles.get(finger, 0.0)
        pwm = flexion_to_uhand_pwm(deg)
        parts.append(f"#{servo_id:03d}P{pwm:04d}")
    parts.append(f"T{time_ms:04d}!")
    return "".join(parts)


def vla_output_to_frames(output_data, quantizer_path=None):
    """VLAの出力 (文字列トークン、トークンリスト、または126次元連続配列) を (N, 42, 3) 配列に変換する。"""
    if isinstance(output_data, str):
        tokens = parse_tokens(output_data)
        if not tokens:
            raise ValueError(f"有効なポーズトークンが見つかりません: {output_data[:100]}")
        q_path = quantizer_path or default_quantizer_path()
        return tokens_to_frames(tokens, q_path)
    elif isinstance(output_data, (list, tuple)):
        first = output_data[0]
        if isinstance(first, int):
            q_path = quantizer_path or default_quantizer_path()
            return tokens_to_frames(output_data, q_path)
        else:
            return actions_to_frames(output_data)
    elif isinstance(output_data, np.ndarray):
        return actions_to_frames(output_data)
    else:
        raise TypeError(f"未対応のデータ型です: {type(output_data)}")


def export_uhand_sequence(frames_nx42x3, side="R", time_step_ms=100):
    """(N, 42, 3) の時系列フレームから uHand コマンドのリストと角度ログを生成する。"""
    commands = []
    angles_log = []
    sl = slice(0, 21) if side == "R" else slice(21, 42)

    for i in range(len(frames_nx42x3)):
        hand = frames_nx42x3[i, sl]
        angles = compute_finger_flexion_angles(hand)
        cmd = generate_uhand_command(angles, time_ms=time_step_ms)
        commands.append(cmd)
        angles_log.append(angles)

    return commands, angles_log


def preview_in_viewer(frames, title="VLA Generated Motion", fps=10.0):
    """生成したモーションを即座に HandViewer で起動・確認する。"""
    from hand_viewer import HandViewer
    import matplotlib.pyplot as plt

    times = np.arange(len(frames)) / float(fps)
    motion = Motion(times=times, frames=frames, title=title, normalized=True)
    viewer = HandViewer(motion, fps=fps)  # noqa: F841
    plt.show()


def detect_uhand_ports():
    """Windows (COM*) / Mac (/dev/cu.*) / Linux (/dev/tty*) で接続されている uHand の USB シリアルポートを自動検出する。"""
    ports = []
    try:
        import serial.tools.list_ports  # type: ignore
        for p in serial.tools.list_ports.comports():
            dev = p.device
            desc = (p.description or "").lower()
            hwid = (p.hwid or "").lower()
            # Bluetooth等の仮想ポートを除外し、Arduino / CH340 / USBシリアルを優先
            if "bluetooth" in dev.lower() or "debug-console" in dev.lower() or "wlan" in dev.lower():
                continue
            if any(k in desc or k in hwid or k in dev.lower() for k in ("usb", "ch340", "arduino", "serial", "modem", "acm", "com", "uart")):
                ports.append(dev)
    except Exception:
        pass

    patterns = [
        "/dev/cu.usbserial*",
        "/dev/cu.wchusbserial*",
        "/dev/cu.usbmodem*",
        "/dev/ttyUSB*",
        "/dev/ttyACM*",
    ]
    for pat in patterns:
        for found in sorted(glob.glob(pat)):
            if found not in ports:
                ports.append(found)
    return ports


def send_commands_to_uhand(commands, port=None, baudrate=115200, interval_sec=0.1):
    """生成したコマンド列を USB シリアル経由で uHand 実機へ順番に送信する。"""
    try:
        import serial
    except ImportError:
        print("エラー: pyserial がインストールされていません。`pip install pyserial` を実行してください。")
        return False

    if not port:
        candidates = detect_uhand_ports()
        if not candidates:
            print("エラー: USB接続された uHand (シリアルポート) が見つかりませんでした。")
            return False
        port = candidates[0]

    print(f"uHand に接続中: {port} ({baudrate} bps) ...")
    with serial.Serial(port, baudrate, timeout=1.0) as ser:
        # Arduino リセット待ち
        time.sleep(2.0)
        for i, cmd in enumerate(commands):
            line = cmd if cmd.endswith("\n") else (cmd + "\n")
            ser.write(line.encode("utf-8"))
            ser.flush()
            print(f"  送信 [{i + 1}/{len(commands)}]: {cmd}")
            time.sleep(interval_sec)
    print("送信完了しました。")
    return True


def export_arduino_sketch(raw_dir="data/raw/hiragana", out_ino_path="arduino/uhand_receiver/uhand_receiver.ino"):
    """Macで録画した全クラスのCSVから各指の曲げ率(0=伸び〜100=曲げ)を計算し、1つのArduino(.ino)ファイルを生成する。"""
    os.makedirs(os.path.dirname(out_ino_path), exist_ok=True)
    csv_files = sorted(glob.glob(os.path.join(raw_dir, "sign_language_*.csv")))

    by_label = {}
    for path in csv_files:
        base = os.path.basename(path)
        parts = base.replace("sign_language_", "").replace(".csv", "").split("_")
        label = "_".join(parts[:-1]) if len(parts) > 1 and parts[-1].isdigit() else parts[0]
        by_label.setdefault(label, []).append(path)

    sign_entries = []
    for label, paths in sorted(by_label.items()):
        all_bends = []
        for p in paths:
            try:
                motion = load_csv(p)
                if len(motion.frames) == 0:
                    continue
                n = len(motion.frames)
                mid_start = max(0, n // 4)
                mid_end = max(mid_start + 1, (n * 3) // 4)
                for frame in motion.frames[mid_start:mid_end]:
                    hand = frame[0:21]
                    if np.abs(hand).sum() < 1e-4:
                        hand = frame[21:42]
                    if np.abs(hand).sum() < 1e-4:
                        continue
                    ang = compute_finger_flexion_angles(hand)
                    # 0度(伸び)=0%, 120度以上(握り)=100% に変換
                    bends = [
                        int(np.clip(round(ang["thumb"] / 120.0 * 100.0), 0, 100)),
                        int(np.clip(round(ang["index"] / 120.0 * 100.0), 0, 100)),
                        int(np.clip(round(ang["middle"] / 120.0 * 100.0), 0, 100)),
                        int(np.clip(round(ang["ring"] / 120.0 * 100.0), 0, 100)),
                        int(np.clip(round(ang["pinky"] / 120.0 * 100.0), 0, 100)),
                    ]
                    all_bends.append(bends)
            except Exception:
                continue
        if all_bends:
            med = np.median(np.array(all_bends), axis=0).astype(int).tolist()
            sign_entries.append((label, med))

    lines = [
        "/*",
        " * uHand UNO 手話再生 & シリアル制御プログラム (1ファイル完結版)",
        " * Mac の MediaPipe で録画した全46文字の手話データから自動生成された Arduino スケッチです。",
        " *",
        " * 【Windows (Arduino IDE) での書き込み・実行手順】",
        " * 1. Windows PC に uHand を USB ケーブルでつなぎ、uHand の電源スイッチを ON にします。",
        " * 2. Arduino IDE でこのファイル (uhand_receiver.ino) を開きます。",
        " * 3. メニュー「ツール」->「ボード」で「Arduino Uno」(または Nano) を選び、",
        " *    「ポート」で uHand の COM ポートを選んで「書き込み (→)」ボタンを押します。",
        " * 4. 右上の「シリアルモニタ」を開き、右下を「115200 baud」「NL (改行)」に設定します。",
        " * 5. 上の入力欄に以下のように打って Enter を押すと uHand が手話を実演します:",
        " *    - a, i, u, ka, te, no などローマ字を入力 -> その指文字の手話を再現",
        " *    - a ri ga to u のようにスペース区切りで入力 -> 順番に連続で手話を再現",
        " *    - demo と入力 -> 「あ・い・う・え・お」を順番に実演",
        " *    - open と入力 -> パー (全指を開く)",
        " *    - fist と入力 -> グー (全指を握る)",
        " */",
        "",
        "#include <Servo.h>",
        "",
        "Servo servos[6];",
        "",
        "// Hiwonder uHand UNO 公式ピン配置",
        "// Pin 7:親指, Pin 6:人差し指, Pin 5:中指, Pin 4:薬指, Pin 3:小指, Pin 2:手首",
        "const uint8_t SERVO_PINS[6] = {7, 6, 5, 4, 3, 2};",
        "",
        "// 各指を「開いたとき(0%)」と「握ったとき(100%)」のサーボ角度 (0〜180度)",
        "// ※uHand UNO 右手標準: 親指は 0度=開く / 180度=握る、人差し指〜小指は 180度=開く / 0度=握る",
        "// もし特定の指が逆に動く場合は、下の OPEN_ANGLE と CLOSE_ANGLE の数字を入れ替えてください。",
        "int OPEN_ANGLE[5]  = {15,  165, 165, 165, 165}; // 親指, 人差し指, 中指, 薬指, 小指 (開く)",
        "int CLOSE_ANGLE[5] = {165, 15,  15,  15,  15};  // 親指, 人差し指, 中指, 薬指, 小指 (握る)",
        "",
        "struct SignPose {",
        "  const char* label;",
        "  uint8_t bend[5]; // 各指の曲げ率 0%(伸ばす) 〜 100%(握る): {親指, 人差し指, 中指, 薬指, 小指}",
        "};",
        "",
        "// MediaPipe 録画データから計算した全46文字の指の曲げ率 (%)",
        f"const int NUM_SIGNS = {len(sign_entries)};",
        "const SignPose SIGN_TABLE[] = {",
    ]
    for label, bends in sign_entries:
        b_str = ", ".join(f"{v:3d}" for v in bends)
        lines.append(f'  {{"{label}", {{{b_str}}}}},')
    lines += [
        "};",
        "",
        "// 曲げ率(0〜100%)からサーボ角度(0〜180度)へ変換",
        "int bendToAngle(int fingerIdx, int bendPercent) {",
        "  bendPercent = constrain(bendPercent, 0, 100);",
        "  return map(bendPercent, 0, 100, OPEN_ANGLE[fingerIdx], CLOSE_ANGLE[fingerIdx]);",
        "}",
        "",
        "void setFingerBends(uint8_t b0, uint8_t b1, uint8_t b2, uint8_t b3, uint8_t b4, int wristAngle = 90) {",
        "  uint8_t bends[5] = {b0, b1, b2, b3, b4};",
        "  for (int i = 0; i < 5; i++) {",
        "    servos[i].write(constrain(bendToAngle(i, bends[i]), 0, 180));",
        "  }",
        "  servos[5].write(constrain(wristAngle, 0, 180));",
        "}",
        "",
        "// 動きがある指文字 (の・り・ん・も・を) かどうか判定",
        "bool isDynamicSign(const String &cmd) {",
        "  return cmd.equalsIgnoreCase(\"no\") || cmd.equalsIgnoreCase(\"ri\") ||",
        "         cmd.equalsIgnoreCase(\"nn\") || cmd.equalsIgnoreCase(\"mo\") ||",
        "         cmd.equalsIgnoreCase(\"wo\");",
        "}",
        "",
        "bool playSignByLabel(const String &cmd) {",
        "  for (int i = 0; i < NUM_SIGNS; i++) {",
        "    if (cmd.equalsIgnoreCase(SIGN_TABLE[i].label)) {",
        "      Serial.print(\"Playing sign: \");",
        "      Serial.println(SIGN_TABLE[i].label);",
        "      setFingerBends(",
        "        SIGN_TABLE[i].bend[0],",
        "        SIGN_TABLE[i].bend[1],",
        "        SIGN_TABLE[i].bend[2],",
        "        SIGN_TABLE[i].bend[3],",
        "        SIGN_TABLE[i].bend[4],",
        "        90",
        "      );",
        "      // 動きのある指文字は手首サーボ(Pin 2)を振って動きを表現",
        "      if (isDynamicSign(cmd)) {",
        "        delay(250);",
        "        servos[5].write(60);",
        "        delay(300);",
        "        servos[5].write(120);",
        "        delay(300);",
        "        servos[5].write(90);",
        "      }",
        "      return true;",
        "    }",
        "  }",
        "  return false;",
        "}",
        "",
        "void parseHashCommand(const String &line) {",
        "  int pos = 0;",
        "  while (pos < (int)line.length()) {",
        "    int hashIdx = line.indexOf('#', pos);",
        "    if (hashIdx == -1) break;",
        "    int pIdx = line.indexOf('P', hashIdx);",
        "    if (pIdx == -1) break;",
        "    int id = line.substring(hashIdx + 1, pIdx).toInt();",
        "    int endIdx = pIdx + 1;",
        "    while (endIdx < (int)line.length() && isDigit(line.charAt(endIdx))) endIdx++;",
        "    int pwm = line.substring(pIdx + 1, endIdx).toInt();",
        "    if (id >= 1 && id <= 5) {",
        "      int bend = map(constrain(pwm, 1500, 2500), 1500, 2500, 0, 100);",
        "      servos[id - 1].write(bendToAngle(id - 1, bend));",
        "    } else if (id == 6) {",
        "      servos[5].writeMicroseconds(constrain(pwm, 500, 2500));",
        "    }",
        "    pos = endIdx;",
        "  }",
        "}",
        "",
        "void parseCsvCommand(const String &line) {",
        "  int idx = 0, start = 0;",
        "  for (int i = 0; i <= (int)line.length() && idx < 6; i++) {",
        "    if (i == (int)line.length() || line.charAt(i) == ',') {",
        "      String token = line.substring(start, i);",
        "      token.trim();",
        "      if (token.length() > 0) {",
        "        int val = token.toInt();",
        "        if (idx < 5 && val >= 0 && val <= 100) {",
        "          servos[idx].write(bendToAngle(idx, val));",
        "        } else {",
        "          servos[idx].write(constrain(val, 0, 180));",
        "        }",
        "      }",
        "      idx++;",
        "      start = i + 1;",
        "    }",
        "  }",
        "}",
        "",
        "void setup() {",
        "  Serial.begin(115200);",
        "  for (int i = 0; i < 6; i++) {",
        "    servos[i].attach(SERVO_PINS[i]);",
        "  }",
        "  setFingerBends(0, 0, 0, 0, 0, 90); // 初期状態はパー",
        "  Serial.println(\"========================================\");",
        "  Serial.println(\"uHand Ready! (46 Hiragana Signs Loaded)\");",
        "  Serial.println(\"Input: a, ka, te, 'a ri ga to u', 'demo', 'open', 'fist'\");",
        "  Serial.println(\"========================================\");",
        "}",
        "",
        "void loop() {",
        "  if (Serial.available() <= 0) return;",
        "  String line = Serial.readStringUntil('\\n');",
        "  line.trim();",
        "  if (line.length() == 0) return;",
        "",
        "  if (line.equalsIgnoreCase(\"open\")) {",
        "    setFingerBends(0, 0, 0, 0, 0, 90);",
        "    Serial.println(\"Pose: OPEN\");",
        "  } else if (line.equalsIgnoreCase(\"fist\")) {",
        "    setFingerBends(100, 100, 100, 100, 100, 90);",
        "    Serial.println(\"Pose: FIST\");",
        "  } else if (line.equalsIgnoreCase(\"demo\")) {",
        "    const char* demoSeq[] = {\"a\", \"i\", \"u\", \"e\", \"o\"};",
        "    for (int i = 0; i < 5; i++) {",
        "      playSignByLabel(String(demoSeq[i]));",
        "      delay(1200);",
        "    }",
        "  } else if (line.startsWith(\"#\")) {",
        "    parseHashCommand(line);",
        "  } else if (line.indexOf(',') != -1) {",
        "    parseCsvCommand(line);",
        "  } else {",
        "    int start = 0;",
        "    while (start < (int)line.length()) {",
        "      int sp = line.indexOf(' ', start);",
        "      if (sp == -1) sp = line.length();",
        "      String token = line.substring(start, sp);",
        "      token.trim();",
        "      if (token.length() > 0) {",
        "        if (!playSignByLabel(token)) {",
        "          Serial.print(\"Unknown sign: \");",
        "          Serial.println(token);",
        "        }",
        "        if (sp < (int)line.length()) delay(950);",
        "      }",
        "      start = sp + 1;",
        "    }",
        "  }",
        "}",
        "",
    ]
    with open(out_ino_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Arduino スケッチを出力しました ({len(sign_entries)} 文字収録): {out_ino_path}")
    return out_ino_path


def main():
    parser = argparse.ArgumentParser(description="VLA出力とロボットハンド/3D描画の中継ブリッジ")
    parser.add_argument("--csv", type=str, help="録画した生CSVファイルパス (例: data/raw/hiragana/sign_language_a_1.csv)")
    parser.add_argument("--tokens", type=str, help='VLA出力のトークン列 例: "<pose_12> <pose_12> <pose_5>"')
    parser.add_argument("--jsonl", type=str, help="VLAのJSONLファイルパス")
    parser.add_argument("--index", type=int, default=0, help="JSONLのレコード番号")
    parser.add_argument("--preview", action="store_true", help="3Dビューアで再生する")
    parser.add_argument("--uhand", action="store_true", help="uHand用コマンドを表示する")
    parser.add_argument("--send", action="store_true", help="USBシリアル経由で実機のuHandへ送信する")
    parser.add_argument("--export-ino", action="store_true", help="録画データからWindows書き込み用のArduino(.ino)ファイルを生成する")
    parser.add_argument("--port", type=str, default=None, help="シリアルポート名 (省略時は自動検出)")
    parser.add_argument("--baud", type=int, default=115200, help="シリアル通信速度 (デフォルト: 115200)")
    parser.add_argument("--side", choices=["R", "L"], default="R", help="対象の手 (R または L)")
    args = parser.parse_args()

    if args.export_ino:
        export_arduino_sketch()
        return

    frames = None
    title = "VLA Output"

    if args.csv:
        motion = load_csv(args.csv)
        frames = motion.frames
        title = motion.title
    elif args.tokens:
        frames = vla_output_to_frames(args.tokens)
        title = f"Tokens: {args.tokens[:40]}..."
    elif args.jsonl:
        with open(args.jsonl, "r", encoding="utf-8") as f:
            records = [json.loads(line) for line in f if line.strip()]
        rec = records[args.index % len(records)]
        title = f"{os.path.basename(args.jsonl)} [{args.index}]: {rec.get('instruction', '')}"
        if "output" in rec:
            frames = vla_output_to_frames(rec["output"])
        elif "actions" in rec:
            frames = vla_output_to_frames(rec["actions"])
    else:
        print("テスト用デフォルトトークン列を変換します...")
        dummy_tokens = "<pose_62> <pose_62> <pose_12> <pose_12> <pose_12>"
        frames = vla_output_to_frames(dummy_tokens)
        title = f"Sample: {dummy_tokens}"

    print(f"変換完了: フレーム数 = {len(frames)}, 骨格形状 = {frames.shape}")

    if args.uhand or args.send:
        cmds, angles = export_uhand_sequence(frames, side=args.side)
        print(f"\n--- uHand 制御コマンド (最初の3フレーム / 計 {len(cmds)} フレーム) ---")
        for i, (cmd, ang) in enumerate(zip(cmds[:3], angles[:3])):
            ang_str = ", ".join(f"{k}: {v:.1f}°" for k, v in ang.items())
            print(f"[{i}] 角度({ang_str}) -> コマンド: {cmd}")
        if args.send:
            send_commands_to_uhand(cmds, port=args.port, baudrate=args.baud)

    if args.preview:
        preview_in_viewer(frames, title=title)


if __name__ == "__main__":
    main()
