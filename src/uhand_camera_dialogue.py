"""
uHand IoT カメラ連携・手話認識・LLM(Ollama)/パターン返答・uHand動作プログラム
ベース: play_iot_stream("http://192.168.5.1:81/stream") (cv2.VideoCapture 直接接続方式)

■ 動作フロー:
  1. uHand のカメラ映像 (http://192.168.5.1:81/stream) を cv2.VideoCapture で直接受信 [LED: 緑]
  2. MediaPipe + SVM モデルで映像から手話（指文字）をリアルタイム判別して言語化
  3. Enterキー（または手を下ろして自動返答）で Ollama ローカルLLM / パターン返答を生成
  4. 返答を手話データ（ローマ字コマンド列）に変換して uHand に送信し動作させる [LED: 青 ➔ 完了後に緑]

■ キー操作（映像ウィンドウ選択中）:
  ・Enter キー : 認識した手話に対して返答を生成し uHand に手話をさせる
  ・A キー     : 自動返答モードの ON / OFF 切替（手を下ろして1.8秒で自動返答）
  ・M キー     : 返答モード切替（Ollama ローカルLLM ⇔ パターン即答）
  ・Backspace  : 1文字消す
  ・C キー     : 認識文字をクリア
  ・Q キー     : 終了
"""
import os
import socket
import sys
import threading
import time
from collections import Counter

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(BASE_DIR, "src"))

from learning.model import load_model
from learning.ollama_dialogue import generate_ollama_sign_reply
from learning.preprocess import (
    DYNAMIC_HIRAGANA,
    MOTION_WINDOW,
    extract_sequence_frame_features,
    preprocess_all_raw_data,
)
from learning.train import train_model
from learning.vla_dataset import ROMAJI_TO_KANA
from viewer.bridge_vla import detect_uhand_ports

STREAM_URL = "http://192.168.5.1:81/stream"
UHAND_IP = "192.168.5.1"
UHAND_UDP_PORT = 8888

_udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
_udp_sock.setblocking(False)
_serial_conn = None


def send_to_uhand(cmd: str) -> bool:
    """Wi-Fi (UDP: 192.168.5.1:8888) および USB シリアル経由で uHand へデータを送信"""
    global _serial_conn
    msg = cmd if cmd.endswith("\n") else (cmd + "\n")
    ok = False
    try:
        _udp_sock.sendto(msg.encode("utf-8"), (UHAND_IP, UHAND_UDP_PORT))
        ok = True
    except Exception:
        pass
    try:
        import serial  # type: ignore
        if _serial_conn is None or not getattr(_serial_conn, "is_open", False):
            ports = detect_uhand_ports()
            if ports:
                _serial_conn = serial.Serial(ports[0], 115200, timeout=0.2)
        if _serial_conn is not None and getattr(_serial_conn, "is_open", False):
            _serial_conn.write(msg.encode("utf-8"))
            _serial_conn.flush()
            ok = True
    except Exception:
        _serial_conn = None
    return ok


def load_or_build_svm_model():
    """学習済み手話認識モデルをロード（未生成時は録画CSVから自動生成）"""
    model_path = os.path.join(BASE_DIR, "src", "learning", "weights", "hand_sign_model_svm_hiragana.joblib")
    if not os.path.exists(model_path):
        raw_dir = os.path.join(BASE_DIR, "data", "raw", "hiragana")
        out_csv = os.path.join(BASE_DIR, "data", "processed", "dataset_hiragana.csv")
        weights_dir = os.path.join(BASE_DIR, "src", "learning", "weights")
        os.makedirs(weights_dir, exist_ok=True)
        preprocess_all_raw_data(raw_dir=raw_dir, output_csv=out_csv)
        train_model(dataset_path=out_csv, model_output_dir=weights_dir, model_type="svm")
        default_m = os.path.join(weights_dir, "hand_sign_model_svm.joblib")
        if os.path.exists(default_m):
            os.rename(default_m, model_path)
    return load_model(model_path) if os.path.exists(model_path) else None


def draw_japanese_hud(
    frame: np.ndarray,
    led_is_blue: bool,
    pred_kana: str,
    conf: float,
    text_buffer: str,
    reply_text: str,
    reply_mode: str,
    auto_reply: bool,
) -> np.ndarray:
    """画面上に日本語で認識文字・AI返答・LED状態（緑＝読み取り中 / 青＝動作中）を描画"""
    h, w, _ = frame.shape
    pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)

    font_path_bold = "/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc"
    font_path_reg = "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc"
    try:
        font_lg = ImageFont.truetype(font_path_bold, 34)
        font_md = ImageFont.truetype(font_path_bold, 20)
        font_sm = ImageFont.truetype(font_path_reg, 14)
    except Exception:
        font_lg = ImageFont.load_default()
        font_md = ImageFont.load_default()
        font_sm = ImageFont.load_default()

    # 1. 左上: LED 状態バー (映像読み取り中=緑 / 動作中=青)
    led_bg = (30, 58, 138) if led_is_blue else (6, 95, 70)
    led_dot = (96, 165, 250) if led_is_blue else (52, 211, 153)
    led_str = "LED: 青 [uHand 動作中]" if led_is_blue else "LED: 緑 [映像読み取り中]"
    mode_str = f"返答: {'Ollama LLM' if reply_mode == 'ollama' else 'パターン即答'} (M) | 自動返答: {'ON' if auto_reply else 'OFF'} (A)"
    draw.rounded_rectangle([12, 12, 430, 70], radius=8, fill=led_bg)
    draw.ellipse([24, 23, 38, 37], fill=led_dot)
    draw.text((46, 19), led_str, font=font_md, fill=(255, 255, 255))
    draw.text((24, 46), mode_str, font=font_sm, fill=(226, 232, 240))

    # 2. 右上: 現在の指文字判定
    box_w, box_h = 160, 82
    bx, by = w - box_w - 12, 12
    draw.rounded_rectangle([bx, by, bx + box_w, by + box_h], radius=8, fill=(15, 23, 42))
    draw.text((bx + 12, by + 8), "現在の手話:", font=font_sm, fill=(148, 163, 184))
    draw.text((bx + 14, by + 28), pred_kana, font=font_lg, fill=(56, 189, 248))
    conf_str = f"{conf * 100:.0f}%" if pred_kana != "--" else "手なし"
    draw.text((bx + 90, by + 40), conf_str, font=font_sm, fill=(16, 185, 129))

    # 3. 下部: 認識した言葉 ＆ AI返答（uHand送信内容）
    draw.rounded_rectangle([12, h - 88, w - 12, h - 12], radius=8, fill=(15, 23, 42))
    input_disp = text_buffer if text_buffer else "（手話をかざすと文字が入ります。Enterで返答＆uHand動作）"
    draw.text((24, h - 78), f"読み取り文字: {input_disp}", font=font_md, fill=(255, 255, 255))
    draw.text((24, h - 44), f"返答・uHand動作: {reply_text}", font=font_sm, fill=(52, 211, 153))

    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def _can_reach_stream(url: str, timeout: float = 1.5) -> bool:
    """http://192.168.5.1:81/stream 等に高速ソケット疎通確認を行い、未接続時の30秒フリーズを防ぐ"""
    from urllib.parse import urlparse
    try:
        parsed = urlparse(url)
        host = parsed.hostname
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        if not host:
            return False
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except Exception:
        return False


def play_iot_stream(url: str = STREAM_URL):
    print(f"IoTデバイスに接続中: {url}")

    # requestsを使わず、直接OpenCVにURLを渡す
    cap = cv2.VideoCapture(url)

    if not cap.isOpened():
        print("エラー：映像が取得できませんでした（MacのWi-Fiが uHand カメラのWi-Fi [192.168.5.x] に繋がっているか確認してください）")
        return

    print("接続成功！映像を表示します（Enter: 返答してuHand動作 / M: LLM⇔パターン切替 / A: 自動返答 / 'q': 終了）")

    model = load_or_build_svm_model()
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils

    # 映像読み取り中 ➔ LED 緑
    led_is_blue = False
    send_to_uhand("led:green")

    raw_history = []
    pred_history = []
    smoothed_coords = None
    prev_coords = None
    stability_counter = 0
    last_prediction = None
    last_input_time = 0.0
    last_dynamic_time = 0.0

    text_buffer = ""
    reply_mode = "ollama"
    auto_reply = True
    reply_display = "待機中（手話のあと手を下ろすか Enter を押すと返答します）"
    is_acting = False

    def trigger_reply(user_text: str):
        nonlocal led_is_blue, reply_display, is_acting, text_buffer
        if is_acting or not user_text.strip():
            return
        is_acting = True
        try:
            # uHand 動作開始 ➔ LED 青
            led_is_blue = True
            send_to_uhand("led:blue")
            reply_display = f"「{user_text}」への返答を生成中... [LED: 青]"
            print(f"\n🔵 [LED: 青] 認識テキスト「{user_text}」から返答を生成中 ({reply_mode})...")

            res = generate_ollama_sign_reply(user_text, reply_mode=reply_mode)
            reply_display = (
                f"相手:「{res['understood']}」 ➔ 返答:「{res['reply_jp']}」 "
                f"[uHand送信: {res['reply_hiragana']} ({res['uhand_command']})]"
            )
            print(f"🤖 {reply_display}")

            # 手話データを uHand に送信して動作させる
            send_to_uhand(res["uhand_command"])
            num_signs = max(1, len(res["uhand_command"].split()))
            time.sleep(num_signs * 0.95 + 0.4)
            text_buffer = ""
        finally:
            # 動作完了 ➔ 映像読み取り中（LED 緑）へ戻す
            led_is_blue = False
            send_to_uhand("led:green")
            print("🟢 [LED: 緑] 映像読み取り中に戻りました。")
            is_acting = False

    with mp_hands.Hands(
        max_num_hands=2, min_detection_confidence=0.6, min_tracking_confidence=0.6
    ) as hands:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("映像の受信が途切れました。再接続を試みます...")
                time.sleep(0.3)
                cap.release()
                cap = cv2.VideoCapture(url)
                if not cap.isOpened():
                    break
                continue

            h, w = frame.shape[:2]
            frame = cv2.resize(frame, (640, int(h * (640 / w))))
            rgb = cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = hands.process(rgb)
            rgb.flags.writeable = True
            vis = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

            right_hand_data = [0.0] * 63
            left_hand_data = [0.0] * 63
            has_hands = False

            if results.multi_hand_landmarks and results.multi_handedness:
                has_hands = True
                for hand_landmarks, handedness in zip(
                    results.multi_hand_landmarks, results.multi_handedness
                ):
                    mp_drawing.draw_landmarks(vis, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                    coords = [c for lm in hand_landmarks.landmark for c in (lm.x, lm.y, lm.z)]
                    if handedness.classification[0].label == "Right":
                        right_hand_data = coords
                    else:
                        left_hand_data = coords

            if has_hands:
                if all(v == 0.0 for v in right_hand_data) and any(v != 0.0 for v in left_hand_data):
                    right_hand_data, left_hand_data = left_hand_data, [0.0] * 63
                elif any(v != 0.0 for v in right_hand_data) and any(v != 0.0 for v in left_hand_data):
                    left_hand_data = [0.0] * 63

            current_raw = np.array(right_hand_data + left_hand_data)
            if has_hands:
                smoothed_coords = (
                    current_raw
                    if smoothed_coords is None
                    else (0.70 * current_raw + 0.30 * smoothed_coords)
                )
                right_hand_data = list(smoothed_coords[:63])
                left_hand_data = list(smoothed_coords[63:])
            else:
                smoothed_coords = None

            velocity = 0.0
            if has_hands and prev_coords is not None:
                diff = (current_raw - prev_coords).reshape(42, 3)
                valid_j = np.any(prev_coords.reshape(42, 3) != 0.0, axis=1)
                if np.any(valid_j):
                    velocity = float(np.mean(np.linalg.norm(diff[valid_j], axis=1)))
            prev_coords = current_raw if has_hands else None

            current_time = time.time()
            threshold = 0.008
            if has_hands and velocity > 0.0 and velocity < threshold:
                stability_counter += 1
            else:
                stability_counter = 0
            is_stable = stability_counter >= 2

            pred_kana = "--"
            pred_conf = 0.0

            if has_hands:
                raw_history.append(
                    (
                        np.array(right_hand_data, dtype=float).reshape(21, 3),
                        np.array(left_hand_data, dtype=float).reshape(21, 3),
                    )
                )
                if len(raw_history) > MOTION_WINDOW:
                    raw_history.pop(0)
            else:
                raw_history.clear()
                pred_history.clear()

            if has_hands and model is not None and raw_history and not is_acting:
                r_win = np.array([item[0] for item in raw_history])
                l_win = np.array([item[1] for item in raw_history])
                feat = extract_sequence_frame_features(
                    r_win, l_win, damp_motion=(velocity < 0.010)
                ).reshape(1, -1)

                probs = model.predict_proba(feat)[0]
                max_idx = int(np.argmax(probs))
                pred_cls = str(model.classes_[max_idx])
                pred_conf = float(probs[max_idx])
                pred_kana = ROMAJI_TO_KANA.get(pred_cls, pred_cls)

                pred_history.append((pred_cls, pred_conf, velocity))
                if len(pred_history) > 6:
                    pred_history.pop(0)

                valid_preds = [p[0] for p in pred_history if p[1] >= 0.75]
                if valid_preds:
                    cons_cls, count = Counter(valid_preds).most_common(1)[0]
                    is_dyn = cons_cls in DYNAMIC_HIRAGANA
                    can_commit = False
                    if is_dyn:
                        recent_vel = max(p[2] for p in pred_history[-min(4, len(pred_history)) :])
                        if count >= 2 and recent_vel >= threshold * 0.6:
                            can_commit = True
                    else:
                        if is_stable and count >= 2 and (current_time - last_dynamic_time) > 0.65:
                            can_commit = True

                    if can_commit:
                        cooldown = 0.60 if is_dyn else 0.25
                        if cons_cls != last_prediction or (current_time - last_input_time) > cooldown:
                            kana_ch = ROMAJI_TO_KANA.get(cons_cls, cons_cls)
                            text_buffer += kana_ch
                            last_prediction = cons_cls
                            last_input_time = current_time
                            if is_dyn:
                                last_dynamic_time = current_time
                            print(f"🟢 [手話読取] +{kana_ch} ➔ 現在の文字列: 「{text_buffer}」")

            elif not has_hands and auto_reply and not is_acting:
                # 手話入力後に手をカメラから外して1.8秒経過したら自動で返答＆uHand手話実演
                if len(text_buffer.strip()) >= 2 and (current_time - last_input_time) >= 1.8:
                    to_send = text_buffer.strip()
                    last_input_time = current_time + 10.0
                    threading.Thread(target=trigger_reply, args=(to_send,), daemon=True).start()

            vis_hud = draw_japanese_hud(
                vis,
                led_is_blue=led_is_blue,
                pred_kana=pred_kana,
                conf=pred_conf,
                text_buffer=text_buffer,
                reply_text=reply_display,
                reply_mode=reply_mode,
                auto_reply=auto_reply,
            )

            cv2.imshow("IoT Live Stream", vis_hud)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key in (13, 10) and text_buffer.strip() and not is_acting:
                to_send = text_buffer.strip()
                threading.Thread(target=trigger_reply, args=(to_send,), daemon=True).start()
            elif key == ord("m"):
                reply_mode = "pattern" if reply_mode == "ollama" else "ollama"
                print(f"返答モードを [{reply_mode}] に切り替えました")
            elif key == ord("a"):
                auto_reply = not auto_reply
                print(f"自動返答を [{'ON' if auto_reply else 'OFF'}] に切り替えました")
            elif key == ord("c"):
                text_buffer = ""
                last_prediction = None
            elif key in (8, 127):
                text_buffer = text_buffer[:-1]

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    target_url = sys.argv[1] if len(sys.argv) > 1 else STREAM_URL
    play_iot_stream(target_url)
