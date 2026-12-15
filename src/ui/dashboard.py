import asyncio
import builtins
from contextlib import asynccontextmanager
from typing import Any, Optional

_orig_print = builtins.print


def _safe_print(*args: Any, **kwargs: Any) -> None:
    try:
        _orig_print(*args, **kwargs)
    except OSError:
        pass


builtins.print = _safe_print

# pyrefly: ignore [missing-import]
import cv2
import glob
import os
if not os.access(os.path.expanduser("~/.matplotlib"), os.W_OK):
    _mpl_cache = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        ".cache",
        "matplotlib",
    )
    os.makedirs(_mpl_cache, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", _mpl_cache)
import time
import json
import numpy as np
import pandas as pd
import mediapipe as mp
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import threading
from PIL import Image, ImageDraw, ImageFont

# 前処理と学習スクリプトをインポート
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from learning.preprocess import (
    normalize_hand_data,
    preprocess_all_raw_data,
    extract_hand_features,
    extract_sequence_frame_features,
    clean_raw_csv_files,
    DYNAMIC_HIRAGANA,
    MOTION_WINDOW,
)
from learning.model import load_model
from learning.train import train_model
from learning.quantizer import PoseQuantizer
from learning.vla_dataset import export_vla_datasets

app = FastAPI(title="Hand Sign Web Dashboard")

# 静的ファイルの配信設定
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
os.makedirs(STATIC_DIR, exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# 各種ディレクトリパスの定義
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW_DATA_DIR = os.path.join(BASE_DIR, "data", "raw")
RAW_HIRAGANA_DIR = os.path.join(RAW_DATA_DIR, "hiragana")
RAW_WORDS_DIR = os.path.join(RAW_DATA_DIR, "words")
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, "data", "processed")

# モード別のモデルパス
MODEL_PATH_HIRAGANA = os.path.join(BASE_DIR, "src", "learning", "weights", "hand_sign_model_svm_hiragana.joblib")
MODEL_PATH_WORDS = os.path.join(BASE_DIR, "src", "learning", "weights", "hand_sign_model_svm_words.joblib")

CUSTOM_WORDS_FILE = os.path.join(BASE_DIR, "data", "custom_words.json")
TEMPLATE_PATH = os.path.join(BASE_DIR, "src", "ui", "templates", "index.html")

os.makedirs(RAW_HIRAGANA_DIR, exist_ok=True)
os.makedirs(RAW_WORDS_DIR, exist_ok=True)
os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)

# ローマ字からひらがなへのマッピング辞書
ROMAJI_TO_KANA = {
    "a": "あ", "i": "い", "u": "う", "e": "え", "o": "お",
    "ka": "か", "ki": "き", "ku": "く", "ke": "け", "ko": "こ",
    "sa": "さ", "si": "し", "su": "す", "se": "せ", "so": "そ",
    "ta": "た", "ti": "ち", "tu": "つ", "te": "て", "to": "と",
    "na": "な", "ni": "に", "nu": "ぬ", "ne": "ね", "no": "の",
    "ha": "は", "hi": "ひ", "hu": "ふ", "he": "へ", "ho": "ほ",
    "ma": "ま", "mi": "み", "mu": "む", "me": "め", "mo": "も",
    "ya": "や", "yu": "ゆ", "yo": "よ",
    "ra": "ら", "ri": "り", "ru": "る", "re": "れ", "ro": "ろ",
    "wa": "わ", "wo": "を", "nn": "ん"
}

# グローバルな状態管理変数
state: dict[str, Any] = {
    "task_mode": "hiragana",     # "hiragana" または "words"
    "is_recording": False,
    "active_label": None,
    "current_file_path": None,
    "last_recorded_file": None,
    "velocity": 0.0,
    "pred_class": "--",
    "pred_class_jp": "--",
    "confidence": 0.0,
    "is_stable": False,
    "text_buffer": "",
    "velocity_threshold": 0.008, # スライダーで動的変更可能
    "input_cooldown": 0.25,      # スライダーで動的変更可能
    "stability_frames": 2,       # スライダーで動的変更可能
    "confidence_threshold": 0.75, # スライダーで動的変更可能
    "camera_active": False,
    "camera_id": 0,
    "video_source_active": False,
    "uhand_enabled": True,
    "uhand_ip": "192.168.5.1",
    "uhand_port": 8888,
    "uhand_mode": "dialogue",    # "dialogue" (LLM返答で動作) / "sign" (認識文字をそのまま連動) / "mirror" (手の曲げをリアルタイム連動)
    "uhand_conn_info": "未確認",
    "camera_source_label": "未起動",
    "led_color": "green",        # "green" (映像読み取り中) または "blue" (uHand動作中)
    "reply_mode": "ollama",      # "ollama" (ローカルLLM) または "pattern" (パターン即答)
    "motion_style": "sign",      # "sign" (五十音指文字で文章返答・標準) / "auto" / "gesture"
    "sign_speed": 1.0,           # 0.6 (ゆっくり) / 1.0 (普通) / 1.5 (速い)
    "ollama_model": "auto",      # "auto" = 普段 qwen2.5:7b / 難しい質問だけ qwen2.5:14b へ自動切替
    "ollama_auto_reply": False,
    "ollama_busy": False,
    "ollama_connected": False,
    "ollama_models": [],
    "last_dialogue": None,
    "dialogue_history": [],
    "subtitle": {
        "visible": False,
        "dialogue_id": None,
        "user_text": "",
        "reply_jp": "",
        "reply_hiragana": "",
        "sign_chars": [],
        "active_char_idx": -1,
        "active_char_label": "",
        "is_signing": False,
        "model": "",
        "updated_at": 0.0,
    },
    "hand_state": {
        "thumb": 0,
        "index": 0,
        "middle": 0,
        "ring": 0,
        "pinky": 0,
        "wrist": 90,
        "label": "待機中 (パー)",
        "step_idx": 0,
        "total_steps": 0,
        "is_moving": False,
    },
}

import socket
_udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
_udp_sock.setblocking(False)
_serial_conn: Any = None
_motion_lock = threading.Lock()
_motion_cancel_event = threading.Event()
_motion_thread: Optional[threading.Thread] = None


class FreshFrameCamera:
    """uHand の Wi-Fi カメラ (http://192.168.5.1/ 等) のバッファ遅延を無くし常に最新フレームを取得するクラス"""

    def __init__(self, url: Any):
        self.url = url
        self.cap = cv2.VideoCapture(url)
        self.ret = False
        self.frame: Any = None
        self.running = True
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()

    def _update(self):
        while self.running:
            if self.cap is not None and self.cap.isOpened():
                ret, frame = self.cap.read()
                if ret:
                    self.ret = ret
                    self.frame = frame
                else:
                    time.sleep(0.01)
            else:
                time.sleep(0.05)

    def isOpened(self) -> bool:
        return self.cap is not None and self.cap.isOpened()

    def read(self):
        return self.ret, (self.frame.copy() if self.frame is not None else None)

    def set(self, prop_id: int, value: float):
        if self.cap is not None:
            self.cap.set(prop_id, value)

    def release(self):
        self.running = False
        try:
            self.thread.join(timeout=0.5)
        except Exception:
            pass
        if self.cap is not None:
            self.cap.release()


def send_uhand_udp(cmd_str: str) -> bool:
    """Wi-Fi (UDP) および接続中の USBシリアル経由で uHand へコマンド文字列を送信する。"""
    global _serial_conn
    if not cmd_str:
        return False
    ip = str(state.get("uhand_ip") or "192.168.4.1").strip()
    port = int(state.get("uhand_port") or 8888)
    msg = cmd_str if cmd_str.endswith("\n") else (cmd_str + "\n")
    ok = False
    try:
        _udp_sock.sendto(msg.encode("utf-8"), (ip, port))
        ok = True
    except Exception as e:
        print(f"uHand UDP送信エラー ({ip}:{port}): {e}")

    # USBシリアルポートが存在する場合はシリアルへも自動送信
    try:
        from viewer.bridge_vla import detect_uhand_ports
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


def set_uhand_led(color: str):
    """LED状態を更新し uHand へ送信する ('green': 映像読み取り中 / 'blue': 動作中)"""
    c = "blue" if color == "blue" else "green"
    state["led_color"] = c
    send_uhand_udp(f"led:{c}")


def _update_hand_state(
    thumb: int,
    index: int,
    middle: int,
    ring: int,
    pinky: int,
    wrist: int = 90,
    label: str = "",
    step_idx: int = 0,
    total_steps: int = 0,
    is_moving: bool = False,
):
    state["hand_state"] = {
        "thumb": int(max(0, min(100, thumb))),
        "index": int(max(0, min(100, index))),
        "middle": int(max(0, min(100, middle))),
        "ring": int(max(0, min(100, ring))),
        "pinky": int(max(0, min(100, pinky))),
        "wrist": int(max(20, min(160, wrist))),
        "label": label,
        "step_idx": int(step_idx),
        "total_steps": int(total_steps),
        "is_moving": bool(is_moving),
    }


def stop_hand_motion(reset_open: bool = True):
    """実行中のハンド動作を即座に中断し、必要ならパー(待機姿勢)＋LED緑へ戻す。"""
    global _motion_thread
    with _motion_lock:
        _motion_cancel_event.set()
        t = _motion_thread
    if t is not None and t.is_alive() and threading.current_thread() != t:
        t.join(timeout=1.0)
    if reset_open:
        send_uhand_udp("0,0,0,0,0,90")
        _update_hand_state(0, 0, 0, 0, 0, 90, label="待機中 (パー)", step_idx=0, total_steps=0, is_moving=False)
        sub = dict(state.get("subtitle") or {})
        sub["is_signing"] = False
        sub["active_char_label"] = "停止"
        state["subtitle"] = sub
        set_uhand_led("green")


def play_hand_steps_async(
    steps: list[dict[str, Any]],
    return_to_open: bool = False,
    subtitle_info: Optional[dict[str, Any]] = None,
):
    """
    ステップ列 [{label, thumb, index, middle, ring, pinky, wrist, duration_ms, char_idx, display_char}, ...] を
    バックグラウンドで順番に uHand へ送信し、画面のリアルタイムハンド表示・字幕ハイライトとも完全同期して動かす。
    """
    global _motion_thread
    if not steps:
        return
    stop_hand_motion(reset_open=False)

    if subtitle_info is not None:
        state["subtitle"] = {
            "visible": True,
            "dialogue_id": subtitle_info.get("dialogue_id"),
            "user_text": str(subtitle_info.get("user_text") or ""),
            "reply_jp": str(subtitle_info.get("reply_jp") or ""),
            "reply_hiragana": str(subtitle_info.get("reply_hiragana") or ""),
            "sign_chars": list(subtitle_info.get("sign_chars") or []),
            "active_char_idx": -1,
            "active_char_label": "",
            "is_signing": True,
            "model": str(subtitle_info.get("model") or ""),
            "updated_at": time.time(),
        }

    def _runner(step_list: list[dict[str, Any]], has_subtitle: bool):
        total = len(step_list)
        set_uhand_led("blue")
        try:
            for idx, s in enumerate(step_list):
                if _motion_cancel_event.is_set():
                    break
                b0 = int(s.get("thumb", 0))
                b1 = int(s.get("index", 0))
                b2 = int(s.get("middle", 0))
                b3 = int(s.get("ring", 0))
                b4 = int(s.get("pinky", 0))
                wr = int(s.get("wrist", 90))
                lbl = str(s.get("label") or f"動作 {idx + 1}/{total}")
                speed = max(0.4, min(2.0, float(state.get("sign_speed") or 1.0)))
                dur = max(0.18, (float(s.get("duration_ms", 600)) / 1000.0) / speed)

                if has_subtitle:
                    sub = dict(state.get("subtitle") or {})
                    if "char_idx" in s:
                        sub["active_char_idx"] = int(s["char_idx"])
                    sub["active_char_label"] = lbl
                    sub["is_signing"] = True
                    sub["updated_at"] = time.time()
                    state["subtitle"] = sub

                # 前の姿勢から目標姿勢へ滑らかにイージング補間 (4マイクロステップ)
                prev = state.get("hand_state") or {}
                p0 = int(prev.get("thumb", 0))
                p1 = int(prev.get("index", 0))
                p2 = int(prev.get("middle", 0))
                p3 = int(prev.get("ring", 0))
                p4 = int(prev.get("pinky", 0))
                pwr = int(prev.get("wrist", 90))

                interp_steps = 4
                interp_total_sec = min(0.14, dur * 0.32)
                micro_dt = interp_total_sec / interp_steps
                for k in range(1, interp_steps + 1):
                    if _motion_cancel_event.is_set():
                        break
                    t = k / float(interp_steps)
                    # Cubic ease-in-out で機械的なカクつきを抑える
                    ease = 3 * t * t - 2 * t * t * t
                    c0 = int(round(p0 + (b0 - p0) * ease))
                    c1 = int(round(p1 + (b1 - p1) * ease))
                    c2 = int(round(p2 + (b2 - p2) * ease))
                    c3 = int(round(p3 + (b3 - p3) * ease))
                    c4 = int(round(p4 + (b4 - p4) * ease))
                    cwr = int(round(pwr + (wr - pwr) * ease))
                    _update_hand_state(
                        c0, c1, c2, c3, c4, cwr,
                        label=lbl, step_idx=idx + 1, total_steps=total, is_moving=True,
                    )
                    send_uhand_udp(f"{c0},{c1},{c2},{c3},{c4},{cwr}")
                    if k < interp_steps and _motion_cancel_event.wait(timeout=micro_dt):
                        break

                hold_sec = max(0.08, dur - interp_total_sec)
                if _motion_cancel_event.wait(timeout=hold_sec):
                    break

            if return_to_open and not _motion_cancel_event.is_set():
                send_uhand_udp("0,0,0,0,0,90")
                _update_hand_state(0, 0, 0, 0, 0, 90, label="完了 (パー)", step_idx=total, total_steps=total, is_moving=False)
            else:
                hs = dict(state["hand_state"])
                hs["is_moving"] = False
                if not _motion_cancel_event.is_set():
                    hs["label"] = f"完了: {hs.get('label', '')}"
                state["hand_state"] = hs

            if has_subtitle:
                sub = dict(state.get("subtitle") or {})
                sub["is_signing"] = False
                if not _motion_cancel_event.is_set():
                    sub["active_char_idx"] = len(sub.get("sign_chars") or [])
                    sub["active_char_label"] = "実演完了"
                sub["updated_at"] = time.time()
                state["subtitle"] = sub
        finally:
            set_uhand_led("green")

    with _motion_lock:
        _motion_cancel_event.clear()
        _motion_thread = threading.Thread(
            target=_runner, args=(list(steps), subtitle_info is not None), daemon=True
        )
        _motion_thread.start()


def _refresh_ollama_status_bg():
    try:
        from learning.ollama_dialogue import list_ollama_models, pick_best_text_model
        models = list_ollama_models(auto_start=True)
        state["ollama_models"] = models
        state["ollama_connected"] = len(models) > 0
        if models and str(state.get("ollama_model") or "auto") != "auto":
            state["ollama_model"] = pick_best_text_model(str(state.get("ollama_model") or "auto"), models)
    except Exception:
        state["ollama_connected"] = False


def trigger_ollama_reply_Pipeline(
    input_text: str,
    clear_after: bool = False,
    motion_style_override: Optional[str] = None,
) -> dict[str, Any]:
    """認識した手話テキスト（または手入力）から Ollama ローカルLLMで返答を考え、それをもとに uHand と画面ハンドを動かす。"""
    state["ollama_busy"] = True
    try:
        from learning.ollama_dialogue import generate_ollama_sign_reply

        model_name = str(state.get("ollama_model") or "qwen2.5:14b")
        reply_mode = str(state.get("reply_mode") or "ollama")
        motion_style = motion_style_override or str(state.get("motion_style") or "sign")
        history = list(state.get("dialogue_history") or [])

        reply_info = generate_ollama_sign_reply(
            input_text,
            model_name=model_name,
            reply_mode=reply_mode,
            motion_style=motion_style,
            history=history,
        )
        state["ollama_connected"] = bool(reply_info.get("used_ollama")) or bool(state.get("ollama_connected"))

        steps = reply_info.get("steps") or []
        sign_chars = reply_info.get("sign_chars") or []
        dialogue_id = int(time.time() * 1000)

        # リアルタイムに1ステップずつ uHand + 画面SVGハンド + 字幕を完全同期再生
        play_hand_steps_async(
            steps,
            return_to_open=False,
            subtitle_info={
                "dialogue_id": dialogue_id,
                "user_text": reply_info["understood"],
                "reply_jp": reply_info["reply_jp"],
                "reply_hiragana": reply_info.get("reply_reading") or reply_info["reply_hiragana"],
                "sign_chars": sign_chars,
                "model": reply_info["model"],
            },
        )

        # 3Dビューア用のVLA CSV生成は応答速度を落とさないようバックグラウンドで実行
        def _gen_vla_bg(hira_text: str):
            try:
                from learning.vla_train_colab import generate_vla_motion
                vla_gen = generate_vla_motion(hira_text, n_clusters=64)
                state["last_recorded_file"] = vla_gen["generated_csv"]
            except Exception:
                pass

        threading.Thread(target=_gen_vla_bg, args=(reply_info["reply_hiragana"],), daemon=True).start()

        dialogue_record = {
            "id": dialogue_id,
            "input_raw": reply_info["input_raw"],
            "understood": reply_info["understood"],
            "reply_jp": reply_info["reply_jp"],
            "reply_hiragana": reply_info["reply_hiragana"],
            "reply_reading": reply_info.get("reply_reading") or reply_info["reply_hiragana"],
            "sign_chars": sign_chars,
            "uhand_command": reply_info["uhand_command"],
            "action_type": reply_info.get("action_type", "sign"),
            "action_description": reply_info.get("action_description", ""),
            "steps": steps,
            "csv_commands": reply_info.get("csv_commands", []),
            "model": reply_info["model"],
            "used_ollama": reply_info.get("used_ollama", False),
            "used_web_search": reply_info.get("used_web_search", False),
            "web_source": reply_info.get("web_source", ""),
            "elapsed_sec": reply_info.get("elapsed_sec", 0.0),
            "timestamp": time.strftime("%H:%M:%S"),
        }
        state["last_dialogue"] = dialogue_record
        hist = list(state.get("dialogue_history") or [])
        hist.append(dialogue_record)
        state["dialogue_history"] = hist[-20:]
        if clear_after:
            state["text_buffer"] = ""
        return dialogue_record
    finally:
        state["ollama_busy"] = False

# カスタム単語リストの読み込み
CUSTOM_WORDS: dict[str, str] = {}
if os.path.exists(CUSTOM_WORDS_FILE):
    try:
        with open(CUSTOM_WORDS_FILE, "r", encoding="utf-8") as f:
            CUSTOM_WORDS = json.load(f)
    except Exception as e:
        print(f"カスタム単語読み込みエラー: {e}")
        CUSTOM_WORDS = {"ringo": "りんご", "arigatou": "ありがとう", "konnichiwa": "こんにちは"}
else:
    CUSTOM_WORDS = {"ringo": "りんご", "arigatou": "ありがとう", "konnichiwa": "こんにちは"}
    with open(CUSTOM_WORDS_FILE, "w", encoding="utf-8") as f:
        json.dump(CUSTOM_WORDS, f, ensure_ascii=False, indent=2)


# カメラ＆MediaPipe制御用のクラス
class CameraManager:
    def __init__(self):
        self._lock = threading.Lock()
        self.cap: Any = None
        self.running: bool = False
        self.thread: Optional[threading.Thread] = None
        self.latest_frame: Optional[bytes] = None
        self.mp_hands: Any = mp.solutions.hands
        self.mp_drawing: Any = mp.solutions.drawing_utils
        self.model: Any = None
        self.last_prediction: Optional[str] = None
        self.last_input_time: float = 0.0
        self.last_dynamic_time: float = 0.0
        self.last_uhand_mirror_time: float = 0.0
        self.stability_counter: int = 0
        self.video_source: Optional[str] = None
        self.smoothed_coords: Optional[np.ndarray] = None
        self.raw_history: list[tuple[np.ndarray, np.ndarray]] = []
        self.pred_history: list[tuple[str, float, float]] = []
        self.load_inference_model()

    def load_inference_model(self):
        # 現在のモードに応じたモデルをロード
        mode = state["task_mode"]
        model_path = MODEL_PATH_HIRAGANA if mode == "hiragana" else MODEL_PATH_WORDS

        # 別PCでクローン直後など、学習済みモデル(.joblib)が未生成で生CSVがある場合は初回自動学習する
        if not os.path.exists(model_path):
            raw_dir = RAW_HIRAGANA_DIR if mode == "hiragana" else RAW_WORDS_DIR
            if glob.glob(os.path.join(raw_dir, "sign_language_*.csv")):
                try:
                    print(f"[{mode.upper()}] 初回起動のため録画CSVから認識モデルを自動構築しています...")
                    out_csv = os.path.join(PROCESSED_DATA_DIR, f"dataset_{mode}.csv")
                    weights_dir = os.path.join(BASE_DIR, "src", "learning", "weights")
                    os.makedirs(weights_dir, exist_ok=True)
                    preprocess_all_raw_data(raw_dir=raw_dir, output_csv=out_csv)
                    train_model(dataset_path=out_csv, model_output_dir=weights_dir, model_type="svm")
                    default_model = os.path.join(weights_dir, "hand_sign_model_svm.joblib")
                    if os.path.exists(default_model):
                        if os.path.exists(model_path):
                            os.remove(model_path)
                        os.rename(default_model, model_path)
                except Exception as e:
                    print(f"[{mode.upper()}] 初回自動学習スキップ: {e}")

        if os.path.exists(model_path):
            try:
                self.model = load_model(model_path)
                print(f"[{mode.upper()}] 推論モデルをロードしました: {os.path.basename(model_path)}")
            except Exception as e:
                print(f"[{mode.upper()}] モデルロードエラー: {e}")
                self.model = None
        else:
            print(f"[{mode.upper()}] 学習済みモデルファイルが存在しません: {os.path.basename(model_path)}")
            self.model = None

    def _draw_overlay(self, frame):
        h, w, _ = frame.shape
        pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)

        # フォント設定
        font_path_bold = "/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc"
        font_path_regular = "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc"

        try:
            font_char = ImageFont.truetype(font_path_bold, 40)
            font_text = ImageFont.truetype(font_path_regular, 24)
            font_sub = ImageFont.truetype(font_path_regular, 14)
        except Exception:
            font_char = ImageFont.load_default()
            font_text = ImageFont.load_default()
            font_sub = ImageFont.load_default()

        # 0. 左上に LED 状態インジケータ（映像読み取り中=緑 / uHand動作中=青）を描画
        led_is_blue = (state.get("led_color") == "blue")
        led_bg = (30, 58, 138, 220) if led_is_blue else (6, 78, 59, 220)
        led_dot = (59, 130, 246) if led_is_blue else (16, 185, 129)
        led_label = "LED: 青 [uHand 動作中]" if led_is_blue else "LED: 緑 [映像読み取り中]"
        draw.rounded_rectangle([15, 15, 220, 47], radius=8, fill=led_bg)
        draw.ellipse([25, 24, 39, 38], fill=led_dot)
        draw.text((46, 22), led_label, font=font_sub, fill=(255, 255, 255))

        # 1. 右上に現在の予測結果をオーバーレイ
        pred_char = state["pred_class"] or "--"
        mode = state["task_mode"]
        
        # モードに応じた表示名の変換
        if mode == "hiragana":
            pred_char_jp = ROMAJI_TO_KANA.get(pred_char, pred_char)
        else:
            pred_char_jp = CUSTOM_WORDS.get(pred_char, pred_char)
            
        confidence = state["confidence"]
        is_stable = state["is_stable"]
        
        # 背景ボックス (右上)
        box_w, box_h = 175, 95
        box_x, box_y = w - box_w - 15, 15
        draw.rounded_rectangle([box_x, box_y, box_x + box_w, box_y + box_h], radius=10, fill=(12, 14, 20, 200))
        
        # 予測ラベル描画
        mode_jp = "指文字" if mode == "hiragana" else "単語"
        draw.text((box_x + 15, box_y + 10), f"判定 ({mode_jp}):", font=font_sub, fill=(200, 200, 200))
        
        # 文字サイズが大きい単語への対応
        char_font = font_text if len(pred_char_jp) > 2 else font_char
        draw.text((box_x + 15, box_y + 32), pred_char_jp, font=char_font, fill=(168, 85, 247) if is_stable else (226, 232, 240))
        
        # 信頼度/ステータス描画
        has_hands = (pred_char != "--")
        status_text = f"{confidence*100:.0f}%" if has_hands else "手なし"
        status_color = (16, 185, 129) if is_stable else (148, 163, 184)
        draw.text(
            (box_x + 100, box_y + 35), status_text, font=font_sub, fill=status_color
        )
        draw.text(
            (box_x + 100, box_y + 55),
            ("静止" if is_stable else "動作中") if has_hands else "--",
            font=font_sub,
            fill=status_color,
        )

        # 2. 下部にLLM返答字幕（優先）または認識中の文章をオーバーレイ描画
        sub = state.get("subtitle") or {}
        sub_reply = str(sub.get("reply_jp") or "")
        show_sub = bool(sub.get("visible")) and bool(sub_reply) and (
            bool(sub.get("is_signing")) or (time.time() - float(sub.get("updated_at") or 0.0)) < 15.0
        )
        bottom_cursor = h - 12

        if show_sub:
            sub_h = 62 if sub.get("is_signing") else 42
            sx1, sy1 = 12, bottom_cursor - sub_h
            sx2, sy2 = w - 12, bottom_cursor
            draw.rounded_rectangle([sx1, sy1, sx2, sy2], radius=8, fill=(10, 16, 28, 225))
            disp_reply = sub_reply if len(sub_reply) <= 22 else sub_reply[:21] + "…"
            draw.text(
                (sx1 + 12, sy1 + 8),
                f"LLM: {disp_reply}",
                font=font_text,
                fill=(255, 240, 138),
            )
            if sub.get("is_signing"):
                act_lbl = str(sub.get("active_char_label") or "")
                hs = state.get("hand_state") or {}
                step_txt = f"{hs.get('step_idx', 0)}/{hs.get('total_steps', 0)}"
                draw.text(
                    (sx1 + 12, sy1 + 36),
                    f"▶ {act_lbl}  ({step_txt})",
                    font=font_sub,
                    fill=(96, 165, 250),
                )
            bottom_cursor = sy1 - 6

        text_buf = state["text_buffer"]
        if text_buf:
            max_len = 18
            display_text = (
                text_buf if len(text_buf) <= max_len else "..." + text_buf[-max_len:]
            )
            buf_h = 40
            buf_x1, buf_y1 = 12, bottom_cursor - buf_h
            buf_x2, buf_y2 = w - 12, bottom_cursor
            draw.rounded_rectangle(
                [buf_x1, buf_y1, buf_x2, buf_y2], radius=8, fill=(12, 14, 20, 215)
            )
            draw.text(
                (buf_x1 + 12, buf_y1 + 8),
                f"認識: {display_text}",
                font=font_text,
                fill=(255, 255, 255),
            )

        return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    def start(self):
        with self._lock:
            if not self.running:
                if self.cap is not None:
                    try:
                        self.cap.release()
                    except Exception:
                        pass
                    self.cap = None

                # 1. カメラID指定 ("0", "1", "2") または Wi-Fi ストリーム URL ("http://...") または動画ファイル
                if isinstance(self.video_source, str) and self.video_source.strip():
                    src = self.video_source.strip()
                    if src.isdigit():
                        cam_idx = int(src)
                        cap = cv2.VideoCapture(cam_idx)
                        if cap.isOpened():
                            self.cap = cap
                            state["camera_id"] = cam_idx
                            state["camera_source_label"] = f"カメラID:{cam_idx}"
                            print(f"指定カメラの起動に成功しました (カメラID: {cam_idx})")
                        else:
                            cap.release()
                    elif src.startswith(("http://", "https://", "rtsp://")):
                        # requestsを使わず、直接OpenCVにURLを渡す
                        from urllib.parse import urlparse
                        parsed = urlparse(src)
                        host = parsed.hostname
                        port = parsed.port or 80
                        reachable = False
                        if host:
                            try:
                                with socket.create_connection((host, port), timeout=2.0):
                                    reachable = True
                            except Exception:
                                reachable = False
                        if reachable:
                            cap = cv2.VideoCapture(src)
                            if cap.isOpened():
                                self.cap = cap
                                state["camera_source_label"] = f"uHandカメラ ({host})"
                                if host:
                                    state["uhand_ip"] = host
                                print(f"IoTカメラストリーム接続に成功しました: {src}")
                            else:
                                cap.release()
                        else:
                            print(f"IoTカメラ ({src}) に到達できません。MacのWi-FiをuHandカメラのWi-Fiに切り替えてください（PC内蔵カメラへフォールバックします）。")
                            self.video_source = None
                    elif os.path.exists(src):
                        cap = cv2.VideoCapture(src)
                        if cap.isOpened():
                            self.cap = cap
                            state["camera_source_label"] = os.path.basename(src)
                            print(f"動画ファイルの読み込みに成功しました: {src}")
                        else:
                            cap.release()

                # 2. カメラ入力ソースのチェック (フォールバック)
                if self.cap is None:
                    pref_id = int(state.get("camera_id") or 0)
                    search_ids = [pref_id] + [cid for cid in [0, 1, 2] if cid != pref_id]
                    for cam_id in search_ids:
                        cap = cv2.VideoCapture(cam_id)
                        if cap.isOpened():
                            self.cap = cap
                            state["camera_id"] = cam_id
                            state["camera_source_label"] = f"PCカメラ (ID:{cam_id})"
                            print(f"カメラの起動に成功しました (カメラID: {cam_id})")
                            break
                        else:
                            cap.release()

                if self.cap is None or not self.cap.isOpened():
                    print("エラー: 利用可能なカメラデバイスまたは動画ファイルが見つかりませんでした。")
                    self.running = False
                    state["camera_active"] = False
                    return

                self.running = True
                state["camera_active"] = True
                set_uhand_led("green")
                self.thread = threading.Thread(target=self.loop, daemon=True)
                self.thread.start()

    def stop(self):
        with self._lock:
            self.running = False
            state["camera_active"] = False
            state["pred_class"] = "--"
            state["pred_class_jp"] = "--"
            state["confidence"] = 0.0
            state["is_stable"] = False
            if self.thread and self.thread.is_alive() and threading.current_thread() != self.thread:
                self.thread.join(timeout=2.0)
            if self.cap:
                try:
                    self.cap.release()
                except Exception:
                    pass
                self.cap = None

    def loop(self):
        prev_raw_coords = None
        consecutive_failures = 0

        with self.mp_hands.Hands(
            max_num_hands=2, min_detection_confidence=0.6, min_tracking_confidence=0.6
        ) as hands:
            while self.running:
                if self.cap is None or not self.cap.isOpened():
                    time.sleep(0.1)
                    break
                success, frame = self.cap.read()
                if not success:
                    # 動画ファイルの場合はループ再生する
                    if isinstance(self.video_source, str) and os.path.exists(self.video_source):
                        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        consecutive_failures = 0
                        time.sleep(0.03) # CPU負荷防止
                        continue

                    consecutive_failures += 1
                    time.sleep(0.05)
                    if consecutive_failures >= 30:
                        print("カメラからの映像取得に失敗したため、カメラループを安全に待機状態へ移行します。")
                        if self.cap:
                            try:
                                self.cap.release()
                            except Exception:
                                pass
                            self.cap = None
                        self.running = False
                        state["camera_active"] = False
                        break
                    continue

                consecutive_failures = 0

                # 軽量化のため幅640pxにリサイズ（MediaPipe認識精度を完全に保ちながらCPU・描画負荷を約55%削減）
                h, w = frame.shape[:2]
                target_w = 640
                target_h = int(h * (target_w / w))
                frame = cv2.resize(frame, (target_w, target_h))

                if isinstance(self.video_source, str) and os.path.exists(self.video_source):
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                else:
                    frame = cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB)
                frame.flags.writeable = False
                results: Any = hands.process(frame)
                frame.flags.writeable = True
                frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

                right_hand_data = [0.0] * 63
                left_hand_data = [0.0] * 63
                has_hands = False

                if results.multi_hand_landmarks and results.multi_handedness:
                    has_hands = True
                    for hand_landmarks, handedness in zip(
                        results.multi_hand_landmarks, results.multi_handedness
                    ):
                        self.mp_drawing.draw_landmarks(
                            frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS
                        )

                        label = handedness.classification[0].label
                        temp_coords = []
                        for landmark in hand_landmarks.landmark:
                            temp_coords.extend([landmark.x, landmark.y, landmark.z])

                        if label == "Right":
                            right_hand_data = temp_coords
                        elif label == "Left":
                            left_hand_data = temp_coords

                # ひらがな(50音指文字)モードは片手(右手)で表現するため、
                # 手首の回転や下向きポーズ(「な」「は」「の」「り」等)でMediaPipeがLeftと誤判定した場合に右手へ統合
                if has_hands and state["task_mode"] == "hiragana":
                    if all(v == 0.0 for v in right_hand_data) and any(v != 0.0 for v in left_hand_data):
                        right_hand_data = left_hand_data
                        left_hand_data = [0.0] * 63
                    elif any(v != 0.0 for v in right_hand_data) and any(v != 0.0 for v in left_hand_data):
                        left_hand_data = [0.0] * 63

                # 126次元の生座標
                current_raw_coords = np.array(right_hand_data + left_hand_data)

                # --- EMA (指数移動平均) による骨格座標の平滑化 (カメラノイズ・微振れ除去) ---
                if has_hands:
                    if not hasattr(self, "smoothed_coords") or self.smoothed_coords is None:
                        self.smoothed_coords = current_raw_coords
                    else:
                        alpha = 0.70  # 平滑化係数 (0.70 = 反応性と滑らかさの最適バランス)
                        self.smoothed_coords = alpha * current_raw_coords + (1.0 - alpha) * self.smoothed_coords
                    right_hand_data = list(self.smoothed_coords[:63])
                    left_hand_data = list(self.smoothed_coords[63:])
                else:
                    self.smoothed_coords = None

                # --- 速度（移動量）計算 ---
                velocity = 0.0
                if has_hands and prev_raw_coords is not None:
                    diff = current_raw_coords - prev_raw_coords
                    diff_reshaped = diff.reshape(42, 3)
                    valid_joints = np.any(prev_raw_coords.reshape(42, 3) != 0.0, axis=1)
                    if np.sum(valid_joints) > 0:
                        distances = np.linalg.norm(diff_reshaped[valid_joints], axis=1)
                        velocity = np.mean(distances)

                state["velocity"] = float(velocity)
                prev_raw_coords = current_raw_coords if has_hands else None

                # --- 静止判定ロジック ---
                current_time = time.time()
                is_stable = False
                
                # スライダー値と連動
                threshold = state["velocity_threshold"]
                
                if has_hands and velocity > 0.0:
                    if velocity < threshold:
                        self.stability_counter += 1
                    else:
                        self.stability_counter = 0
                        is_stable = False

                    if self.stability_counter >= state.get("stability_frames", 2):
                        is_stable = True
                else:
                    self.stability_counter = 0
                    is_stable = False

                state["is_stable"] = is_stable

                # --- 時系列ウィンドウ履歴の更新 ---
                if not hasattr(self, "raw_history"):
                    self.raw_history = []
                if not hasattr(self, "last_dynamic_time"):
                    self.last_dynamic_time = 0.0

                if has_hands:
                    r_arr = np.array(right_hand_data, dtype=float).reshape(21, 3)
                    l_arr = np.array(left_hand_data, dtype=float).reshape(21, 3)
                    self.raw_history.append((r_arr, l_arr))
                    if len(self.raw_history) > MOTION_WINDOW:
                        self.raw_history.pop(0)
                else:
                    self.raw_history = []

                # --- リアルタイム推論と多数決フィルター（静止手話＋動き手話ハイブリッド対応） ---
                if has_hands and self.model is not None and len(self.raw_history) > 0:
                    r_win = np.array([item[0] for item in self.raw_history])
                    l_win = np.array([item[1] for item in self.raw_history])
                    # 手が静止している時は過去の移動残像を抑制し、動いている時は軌跡特徴量をフル活用する
                    damp_motion = (velocity < max(threshold, 0.010))
                    features = extract_sequence_frame_features(r_win, l_win, damp_motion=damp_motion).reshape(1, -1)

                    try:
                        probs = self.model.predict_proba(features)[0]
                        max_idx = np.argmax(probs)
                        pred_class = str(self.model.classes_[max_idx])
                        confidence = float(probs[max_idx])

                        # UI表示用のリアルタイム更新
                        state["pred_class"] = pred_class
                        mode = state["task_mode"]
                        if mode == "hiragana":
                            pred_class_jp = ROMAJI_TO_KANA.get(pred_class, pred_class)
                        else:
                            pred_class_jp = CUSTOM_WORDS.get(pred_class, pred_class)
                        state["pred_class_jp"] = pred_class_jp
                        state["confidence"] = confidence

                        # 履歴に追加
                        if not hasattr(self, "pred_history"):
                            self.pred_history = []
                        self.pred_history.append((pred_class, confidence, velocity))
                        if len(self.pred_history) > 6:
                            self.pred_history.pop(0)

                        conf_threshold = state.get("confidence_threshold", 0.75)
                        input_cooldown = state.get("input_cooldown", 0.25)
                        req_frames = max(1, int(state.get("stability_frames", 2)))

                        # 直近の履歴から信頼度の高い予測値を集計
                        valid_preds = [p[0] for p in self.pred_history if p[1] >= conf_threshold]
                        if valid_preds:
                            from collections import Counter
                            consensus_class, count = Counter(valid_preds).most_common(1)[0]
                            is_dynamic_sign = (mode == "words") or (consensus_class in DYNAMIC_HIRAGANA)

                            if mode == "hiragana":
                                consensus_jp = ROMAJI_TO_KANA.get(consensus_class, consensus_class)
                            else:
                                consensus_jp = CUSTOM_WORDS.get(consensus_class, consensus_class)

                            # 1. 動きがある手話（の・り・ん・も・を、または単語モード）の検知条件:
                            #    動作中（移動量がある状態）でも履歴内で連続一致すれば即座に確定
                            # 2. 静止手話（て・き・な等）の検知条件:
                            #    移動中の誤検知を防ぐため、手が静止(is_stable=True)し、かつ直前の動的サイン終了直後でないことを要求
                            can_commit = False
                            if is_dynamic_sign:
                                recent_max_vel = max(p[2] for p in self.pred_history[-min(4, len(self.pred_history)):])
                                if count >= req_frames and recent_max_vel >= threshold * 0.6:
                                    can_commit = True
                            else:
                                post_dynamic_ready = (current_time - self.last_dynamic_time) > 0.65
                                if is_stable and count >= req_frames and post_dynamic_ready:
                                    can_commit = True

                            if can_commit:
                                is_new_sign = (consensus_class != self.last_prediction)
                                cooldown_wait = max(input_cooldown, 0.60) if is_dynamic_sign else input_cooldown
                                if is_new_sign or (current_time - self.last_input_time) > cooldown_wait:
                                    state["text_buffer"] += f" {consensus_jp}" if mode == "words" else consensus_jp
                                    self.last_prediction = consensus_class
                                    self.last_input_time = current_time
                                    if is_dynamic_sign:
                                        self.last_dynamic_time = current_time
                                    if state.get("uhand_enabled") and state.get("uhand_mode") == "sign":
                                        from learning.ollama_dialogue import SIGN_BEND_TABLE
                                        if consensus_class in SIGN_BEND_TABLE:
                                            b = SIGN_BEND_TABLE[consensus_class]
                                            _update_hand_state(b[0], b[1], b[2], b[3], b[4], 90, label=f"認識連動「{consensus_jp}」", is_moving=False)
                                            send_uhand_udp(f"{b[0]},{b[1]},{b[2]},{b[3]},{b[4]},90")
                                        else:
                                            send_uhand_udp(consensus_class)
                    except Exception as e:
                        print(f"推論エラー: {e}")

                # --- uHand ミラーリングモード (カメラの手の指角度をリアルタイム送信) ---
                if has_hands and state.get("uhand_enabled") and state.get("uhand_mode") == "mirror":
                    if (current_time - getattr(self, "last_uhand_mirror_time", 0.0)) >= 0.08:
                        self.last_uhand_mirror_time = current_time
                        try:
                            from viewer.bridge_vla import compute_finger_flexion_angles
                            active_hand = np.array(right_hand_data if any(v != 0.0 for v in right_hand_data) else left_hand_data).reshape(21, 3)
                            ang = compute_finger_flexion_angles(active_hand)
                            bends = [
                                int(np.clip(round(ang[k] / 120.0 * 100.0), 0, 100))
                                for k in ("thumb", "index", "middle", "ring", "pinky")
                            ]
                            _update_hand_state(bends[0], bends[1], bends[2], bends[3], bends[4], 90, label="リアルタイムミラー中", is_moving=True)
                            send_uhand_udp(f"{bends[0]},{bends[1]},{bends[2]},{bends[3]},{bends[4]},90")
                        except Exception:
                            pass
                elif not has_hands:
                    if hasattr(self, "pred_history"):
                        self.pred_history = []
                    state["pred_class"] = "--"
                    state["pred_class_jp"] = "--"
                    state["confidence"] = 0.0
                    # 自動対話モード: 手話入力後に手を下ろして1.8秒経過したら自動でOllama返答＆uHand手話実演
                    if (
                        state.get("ollama_auto_reply")
                        and not state.get("ollama_busy")
                        and len(str(state.get("text_buffer") or "").strip()) >= 2
                        and (current_time - self.last_input_time) >= 1.8
                    ):
                        buf_text = str(state["text_buffer"]).strip()
                        self.last_input_time = current_time + 10.0
                        threading.Thread(
                            target=trigger_ollama_reply_Pipeline,
                            args=(buf_text, True),
                            daemon=True,
                        ).start()


                # --- 録画中のデータ保存 (手が検出されているフレームのみ記録し、空フレーム混入を防止) ---
                if state["is_recording"] and state["current_file_path"] and has_hands:
                    try:
                        with open(state["current_file_path"], "a") as f:
                            row = [time.time()] + right_hand_data + left_hand_data
                            row_str = ",".join(map(str, row)) + "\n"
                            f.write(row_str)
                    except Exception as e:
                        print(f"録画書き込みエラー: {e}")

                frame = self._draw_overlay(frame)

                # JPEG圧縮率を70%に指定してストリーミングデータ量を75%削減（超軽快な動作を実現）
                _, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
                self.latest_frame = jpeg.tobytes()
                time.sleep(0.03)


camera = CameraManager()


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    # 起動時にバックグラウンドで Ollama 状態とモデル一覧を確認
    threading.Thread(target=_refresh_ollama_status_bg, daemon=True).start()
    yield
    stop_hand_motion(reset_open=False)
    camera.stop()


app.router.lifespan_context = _lifespan


# --- WEBルート ---
@app.get("/", response_class=HTMLResponse)
def read_index():
    with open(TEMPLATE_PATH, "r", encoding="utf-8") as f:
        html_content = f.read()
    return HTMLResponse(content=html_content, status_code=200)


@app.get("/video_feed")
async def video_feed():
    return StreamingResponse(
        gen(camera), media_type="multipart/x-mixed-replace; boundary=frame"
    )

async def gen(cam):
    while cam.running:
        if cam.latest_frame:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + cam.latest_frame + b"\r\n"
            )
        await asyncio.sleep(0.03)

# --- カメラ制御 API ---

@app.post("/api/camera/start")
async def start_camera():
    camera.start()
    return {"status": "success" if camera.running else "error", "camera_active": camera.running}

@app.post("/api/camera/stop")
async def stop_camera():
    camera.stop()
    return {"status": "success", "camera_active": False}


# --- 1. タスクモード API ---

@app.post("/api/mode/{mode_name}")
def set_task_mode(mode_name: str):
    if mode_name in ["hiragana", "words"]:
        state["task_mode"] = mode_name
        camera.load_inference_model() # モデルの切り替えロード
        return {"status": "success", "task_mode": mode_name}
    return {"status": "error", "message": "無効なモード名です。"}


# --- 2. カスタム単語操作 API ---

@app.get("/api/words")
def get_custom_words():
    return CUSTOM_WORDS


class WordPayload(BaseModel):
    romaji: str
    kana: str


@app.post("/api/words/add")
def add_custom_word(payload: WordPayload):
    romaji = payload.romaji.strip().lower()
    kana = payload.kana.strip()
    
    if not romaji or not kana:
        return {"status": "error", "message": "ローマ字IDとかな表記の両方を入力してください。"}
        
    CUSTOM_WORDS[romaji] = kana
    
    # 永続化保存
    try:
        with open(CUSTOM_WORDS_FILE, "w", encoding="utf-8") as f:
            json.dump(CUSTOM_WORDS, f, ensure_ascii=False, indent=2)
        return {"status": "success", "words": CUSTOM_WORDS}
    except Exception as e:
        return {"status": "error", "message": f"ファイルの書き込みに失敗しました: {e}"}


@app.post("/api/words/delete/{romaji}")
def delete_custom_word(romaji: str):
    if romaji in CUSTOM_WORDS:
        # 単語の定義を削除
        del CUSTOM_WORDS[romaji]
        
        # 永続化保存
        try:
            with open(CUSTOM_WORDS_FILE, "w", encoding="utf-8") as f:
                json.dump(CUSTOM_WORDS, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"ファイルの更新に失敗しました: {e}")
            
        # 関連する録画CSVファイルも物理削除
        files = glob.glob(os.path.join(RAW_WORDS_DIR, f"sign_language_{romaji}_*.csv"))
        deleted_count = 0
        for f in files:
            try:
                os.remove(f)
                deleted_count += 1
            except Exception as e:
                print(f"関連ファイルの削除エラー: {e}")
                
        return {
            "status": "success", 
            "message": f"単語と関連データ {deleted_count} 件を削除しました。",
            "words": CUSTOM_WORDS
        }
    return {"status": "error", "message": "該当する単語が見つかりませんでした。"}


# --- 3. データカウント API ---

@app.get("/api/counts")
def get_dataset_counts():
    mode = state["task_mode"]
    counts = {}
    
    # モード別に集計対象のラベルリストを準備
    if mode == "hiragana":
        labels = [
            "a", "i", "u", "e", "o", "ka", "ki", "ku", "ke", "ko",
            "sa", "si", "su", "se", "so", "ta", "ti", "tu", "te", "to",
            "na", "ni", "nu", "ne", "no", "ha", "hi", "hu", "he", "ho",
            "ma", "mi", "mu", "me", "mo", "ya", "yu", "yo", "ra", "ri",
            "ru", "re", "ro", "wa", "wo", "nn"
        ]
        target_dir = RAW_HIRAGANA_DIR
    else:
        labels = list(CUSTOM_WORDS.keys())
        target_dir = RAW_WORDS_DIR

    for label in labels:
        counts[label] = 0

    # 実際のファイル数を集計
    csv_files = glob.glob(os.path.join(target_dir, "sign_language_*.csv"))
    for file_path in csv_files:
        file_name = os.path.basename(file_path)
        base_name = file_name.replace("sign_language_", "").replace(".csv", "")
        parts = base_name.split("_")

        if len(parts) > 1 and parts[-1].isdigit():
            label = "_".join(parts[:-1])
        else:
            label = base_name

        if label in counts:
            counts[label] += 1

    return counts


# --- 4. 録画制御 API ---

@app.post("/api/record/start/{label}")
def record_start(label: str):
    state["is_recording"] = True
    state["active_label"] = label
    
    mode = state["task_mode"]
    target_dir = RAW_HIRAGANA_DIR if mode == "hiragana" else RAW_WORDS_DIR

    existing_files = glob.glob(
        os.path.join(target_dir, f"sign_language_{label}_*.csv")
    )
    indices = []
    for f in existing_files:
        name = os.path.basename(f)
        try:
            idx = int(name.replace(f"sign_language_{label}_", "").replace(".csv", ""))
            indices.append(idx)
        except ValueError:
            pass

    next_idx = max(indices) + 1 if indices else 1
    file_name = f"sign_language_{label}_{next_idx}.csv"
    state["current_file_path"] = os.path.join(target_dir, file_name)

    # ヘッダー作成
    with open(state["current_file_path"], "w") as f:
        header = ["timestamp"]
        for i in range(21):
            header.extend([f"R_joint_{i}_x", f"R_joint_{i}_y", f"R_joint_{i}_z"])
        for i in range(21):
            header.extend([f"L_joint_{i}_x", f"L_joint_{i}_y", f"L_joint_{i}_z"])
        f.write(",".join(header) + "\n")

    print(f"[{mode.upper()} 録画開始]: {file_name}")
    return {"status": "started", "file": file_name}


@app.post("/api/record/stop")
def record_stop():
    file_path = state.get("current_file_path")
    state["is_recording"] = False
    state["active_label"] = None
    state["current_file_path"] = None

    if file_path and os.path.exists(file_path):
        try:
            df = pd.read_csv(file_path)
            if len(df) == 0:
                os.remove(file_path)
                print(f"録画キャンセル (手未検出): {os.path.basename(file_path)}")
                return {
                    "status": "empty",
                    "message": "手が検出されなかったため保存しませんでした。",
                }
            state["last_recorded_file"] = file_path
            print(f"録画停止: {os.path.basename(file_path)} ({len(df)} フレーム)")
            return {"status": "stopped", "frames": len(df), "file": os.path.basename(file_path)}
        except Exception as e:
            print(f"録画停止チェックエラー: {e}")

    return {"status": "stopped"}


@app.post("/api/record/delete_last")
def delete_last_record():
    last_file = state.get("last_recorded_file")
    if last_file and os.path.exists(last_file):
        try:
            os.remove(last_file)
            print(f"直近の録画を削除しました: {os.path.basename(last_file)}")
            state["last_recorded_file"] = None
            return {
                "status": "success",
                "message": f"直近の録画を削除しました: {os.path.basename(last_file)}",
            }
        except Exception as e:
            return {"status": "error", "message": f"削除エラー: {e}"}
    return {"status": "error", "message": "削除できる直近の録画データがありません。"}


@app.post("/api/record/clear_class/{label}")
def clear_class_records(label: str):
    mode = state["task_mode"]
    target_dir = RAW_HIRAGANA_DIR if mode == "hiragana" else RAW_WORDS_DIR
    
    files = glob.glob(os.path.join(target_dir, f"sign_language_{label}_*.csv"))
    if not files:
        return {"status": "success", "message": f"'{label}' のデータは既に空です。"}
        
    deleted_count = 0
    for f in files:
        try:
            os.remove(f)
            deleted_count += 1
        except Exception as e:
            print(f"ファイル削除エラー ({f}): {e}")
            
    state["last_recorded_file"] = None
    print(f"[{mode.upper()}] '{label}' のデータを {deleted_count} 件削除しました。")
    return {
        "status": "success",
        "message": f"'{label}' の録画データを {deleted_count} 件すべて削除しました。",
    }


# --- 5. パラメータ / 設定 API ---

@app.post("/api/settings/velocity")
def update_velocity_threshold(threshold: float):
    state["velocity_threshold"] = threshold
    return {"status": "success", "velocity_threshold": threshold}


@app.post("/api/settings/inference")
def update_inference_settings(data: dict):
    if "input_cooldown" in data:
        state["input_cooldown"] = float(data["input_cooldown"])
    if "stability_frames" in data:
        state["stability_frames"] = int(data["stability_frames"])
    if "confidence_threshold" in data:
        state["confidence_threshold"] = float(data["confidence_threshold"])
    return {
        "status": "success",
        "settings": {
            "input_cooldown": state["input_cooldown"],
            "stability_frames": state["stability_frames"],
            "confidence_threshold": state["confidence_threshold"]
        }
    }


@app.post("/api/settings/video_source")
async def update_video_source(data: dict):
    path = str(data.get("path", "")).strip()
    if path:
        is_cam_idx = path.isdigit()
        is_stream_url = path.startswith(("http://", "https://", "rtsp://"))
        if not is_cam_idx and not is_stream_url and not os.path.exists(path):
            return {"status": "error", "message": f"指定されたファイルが見つかりません: {path}"}
        camera.video_source = path
        if is_cam_idx:
            state["camera_id"] = int(path)
            state["video_source_active"] = False
        else:
            state["video_source_active"] = True
    else:
        camera.video_source = None
        state["video_source_active"] = False
    
    # カメラ切り替え時は停止→再起動（未起動時も起動する）
    if camera.running:
        camera.stop()
        await asyncio.sleep(0.4)
    camera.start()
        
    if path.isdigit():
        source_name = f"カメラID {path}"
    elif path.startswith(("http://", "https://", "rtsp://")):
        source_name = f"uHand カメラストリーム ({path})"
    elif path:
        source_name = os.path.basename(path)
    else:
        source_name = "Webカメラ"
    if path.startswith(("http://", "https://", "rtsp://")) and camera.video_source is None:
        return {
            "status": "error",
            "message": f"uHandカメラ ({path}) に繋がらないため、PCカメラで起動しました（uHandのWi-Fiに繋いでからもう一度押してください）",
            "camera_active": camera.running,
        }
    return {"status": "success", "message": f"入力ソースを {source_name} に変更しました", "camera_id": state.get("camera_id", 0), "camera_active": camera.running}


@app.post("/api/settings/upload_video")
async def upload_video(file: UploadFile = File(...)):
    import shutil
    temp_dir = os.path.join(STATIC_DIR, "temp")
    os.makedirs(temp_dir, exist_ok=True)
    
    # ファイル名から拡張子を維持しつつ安全に保存
    ext = os.path.splitext(file.filename or "")[1]
    temp_path = os.path.join(temp_dir, f"test_signer{ext}")
    
    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    camera.video_source = temp_path
    state["video_source_active"] = True
    
    was_running = camera.running
    if was_running:
        camera.stop()
        time.sleep(0.5)
        camera.start()
        
    return {"status": "success", "message": f"動画 '{file.filename}' を読み込みました。検証を開始します。"}




@app.get("/api/status")
def get_status():
    return state


@app.post("/api/clear_text")
def clear_text():
    state["text_buffer"] = ""
    camera.last_prediction = None
    return {"status": "cleared"}


@app.post("/api/backspace_text")
def backspace_text():
    if state["text_buffer"]:
        # 1文字（または単語区切りの空白含む1文字）を末尾から削除
        state["text_buffer"] = state["text_buffer"][:-1]
    return {"status": "success", "text_buffer": state["text_buffer"]}


# --- 6. 機械学習 & VLA API ---

@app.post("/api/clean_raw_data")
def run_clean_raw_data():
    mode = state["task_mode"]
    target_raw_dir = RAW_HIRAGANA_DIR if mode == "hiragana" else RAW_WORDS_DIR
    try:
        stats = clean_raw_csv_files(raw_dir=target_raw_dir, mode=mode)
        return {
            "status": "success",
            "message": (
                f"[{mode.upper()}] データの整理が完了しました！\n"
                f"・未検出の空ファイル削除: {stats['removed_files']} 件\n"
                f"・動きが無い待機/ブレフレーム削除: {stats['trimmed_frames']} フレーム "
                f"({stats['total_before']} ➔ {stats['total_after']} フレーム)"
            ),
            "stats": stats,
        }
    except Exception as e:
        return {"status": "error", "message": f"データ整理エラー: {e}"}


@app.post("/api/preprocess")
def run_preprocess():
    mode = state["task_mode"]
    target_raw_dir = RAW_HIRAGANA_DIR if mode == "hiragana" else RAW_WORDS_DIR
    output_csv = os.path.join(PROCESSED_DATA_DIR, f"dataset_{mode}.csv")
    mode_name = "ひらがな" if mode == "hiragana" else "単語"

    if not glob.glob(os.path.join(target_raw_dir, "sign_language_*.csv")):
        return {
            "status": "error",
            "message": f"{mode_name}モードの録画データがまだありません。先に{mode_name}を録画するか、「指文字収集」タブに切り替えてください。",
        }

    try:
        clean_stats = clean_raw_csv_files(raw_dir=target_raw_dir, mode=mode)
        preprocess_all_raw_data(
            raw_dir=target_raw_dir,
            output_csv=output_csv,
        )
        return {
            "status": "success",
            "message": (
                f"[{mode.upper()}] 一括前処理（無動作フレームの整理・幾何正規化・時系列特徴抽出）が完了しました！\n"
                f"（整理前 {clean_stats['total_before']} ➔ 有効 {clean_stats['total_after']} フレーム）"
            ),
        }
    except Exception as e:
        return {"status": "error", "message": f"前処理エラー: {e}"}


@app.post("/api/update_model")
def run_update_model():
    """
    1クリックで「無動作フレーム整理 ➔ 前処理 ➔ SVM学習 ➔ 推論モデル再ロード」までを一括実行します。
    """
    mode = state["task_mode"]
    target_raw_dir = RAW_HIRAGANA_DIR if mode == "hiragana" else RAW_WORDS_DIR
    output_csv = os.path.join(PROCESSED_DATA_DIR, f"dataset_{mode}.csv")
    model_output_dir = os.path.join(BASE_DIR, "src", "learning", "weights")
    mode_name = "五十音" if mode == "hiragana" else "単語"

    if not glob.glob(os.path.join(target_raw_dir, "sign_language_*.csv")):
        return {
            "status": "error",
            "message": f"{mode_name}の録画データがまだありません。先に録画を行ってください。",
        }

    try:
        clean_stats = clean_raw_csv_files(raw_dir=target_raw_dir, mode=mode)
        preprocess_all_raw_data(raw_dir=target_raw_dir, output_csv=output_csv)
        train_model(
            dataset_path=output_csv,
            model_output_dir=model_output_dir,
            model_type="svm",
        )
        default_model_path = os.path.join(model_output_dir, "hand_sign_model_svm.joblib")
        target_model_path = MODEL_PATH_HIRAGANA if mode == "hiragana" else MODEL_PATH_WORDS
        if os.path.exists(default_model_path):
            if os.path.exists(target_model_path):
                os.remove(target_model_path)
            os.rename(default_model_path, target_model_path)
        camera.load_inference_model()
        return {
            "status": "success",
            "message": (
                f"{mode_name}モデルを更新しました（有効 {clean_stats['total_after']} フレーム / 不要 {clean_stats['trimmed_frames']} フレーム削除）。"
            ),
        }
    except Exception as e:
        return {"status": "error", "message": f"モデル更新エラー: {e}"}


@app.post("/api/train")
def run_train():
    mode = state["task_mode"]
    dataset_path = os.path.join(PROCESSED_DATA_DIR, f"dataset_{mode}.csv")
    model_output_dir = os.path.join(BASE_DIR, "src", "learning", "weights")
    
    if not os.path.exists(dataset_path):
        return {
            "status": "error",
            "message": f"統合データファイルが見つかりません。先に前処理を実行してください。"
        }
        
    try:
        # train_modelを実行 (出力モデルファイル名は train_model 側で固定されている場合があるため、完了後にモード別のファイル名にリネーム)
        train_model(
            dataset_path=dataset_path,
            model_output_dir=model_output_dir,
            model_type="svm",
        )
        
        # 出来上がったモデルをリネームして退避
        default_model_path = os.path.join(model_output_dir, "hand_sign_model_svm.joblib")
        target_model_path = MODEL_PATH_HIRAGANA if mode == "hiragana" else MODEL_PATH_WORDS
        
        if os.path.exists(default_model_path):
            if os.path.exists(target_model_path):
                os.remove(target_model_path)
            os.rename(default_model_path, target_model_path)
            
        camera.load_inference_model() # 推論器の再ロード
        return {
            "status": "success",
            "message": f"[{mode.upper()}] 学習が完了し、最新のモデルが推論用にロードされました！",
        }
    except Exception as e:
        return {"status": "error", "message": f"学習エラー: {e}"}


@app.get("/api/train/stats")
def get_train_stats():
    mode = state["task_mode"]
    stats_path = os.path.join(PROCESSED_DATA_DIR, f"train_stats_{mode}.json")
    if os.path.exists(stats_path):
        try:
            with open(stats_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            return {"status": "error", "message": f"読み込みエラー: {e}"}
    return {"status": "not_trained", "message": "学習統計データはまだ存在しません。"}


@app.get("/api/eval/fewshot")
def get_fewshot_eval(refresh: bool = False):
    eval_path = os.path.join(PROCESSED_DATA_DIR, "fewshot_eval_results.json")
    if refresh or not os.path.exists(eval_path):
        try:
            from learning.evaluate_experiments import run_all_evaluations
            return {"status": "success", "data": run_all_evaluations(RAW_HIRAGANA_DIR)}
        except Exception as e:
            return {"status": "error", "message": f"評価エラー: {e}"}
    try:
        with open(eval_path, "r", encoding="utf-8") as f:
            return {"status": "success", "data": json.load(f)}
    except Exception as e:
        return {"status": "error", "message": f"読み込みエラー: {e}"}


@app.post("/api/vla/quantize")
def run_vla_quantize(n_clusters: int = 64):
    mode = state["task_mode"]
    dataset_path = os.path.join(PROCESSED_DATA_DIR, f"dataset_{mode}.csv")
    quantizer_path = os.path.join(BASE_DIR, "src", "learning", "weights", f"pose_quantizer_{n_clusters}.joblib")
    
    if not os.path.exists(dataset_path):
        return {
            "status": "error",
            "message": "データセットが見つかりません。先に「一括前処理」を実行してください。"
        }
        
    try:
        df = pd.read_csv(dataset_path)
        joint_cols = [col for col in df.columns if col.startswith("R_joint_") or col.startswith("L_joint_")]
        X = df[joint_cols].values
        
        actual_clusters = min(n_clusters, len(X))
        
        quantizer = PoseQuantizer(n_clusters=actual_clusters)
        quantizer.fit(X)
        quantizer.save(quantizer_path)
        
        # 再構成誤差(MSE)
        tokens = quantizer.tokenize(X)
        X_recon = quantizer.detokenize(tokens)
        mse = float(np.mean((X - X_recon) ** 2))
        
        return {
            "status": "success",
            "message": f"ポーズ量子化モデル (K={actual_clusters}) の学習が完了しました！\n再構成誤差 (MSE): {mse:.6f}",
            "mse": mse,
            "num_frames": len(X),
            "num_clusters": actual_clusters,
            "tokens_preview": tokens[:15].tolist()
        }
    except Exception as e:
        return {"status": "error", "message": f"量子化学習エラー: {e}"}


@app.post("/api/vla/export")
def run_vla_export(n_clusters: int = 64):
    mode = state["task_mode"]
    continuous_path = os.path.join(PROCESSED_DATA_DIR, "vla_continuous.jsonl")
    discrete_path = os.path.join(PROCESSED_DATA_DIR, f"vla_discrete_{n_clusters}.jsonl")
    
    try:
        export_vla_datasets(n_clusters=n_clusters, mode=mode)
        
        preview_continuous = ""
        preview_discrete = ""
        
        if os.path.exists(continuous_path):
            with open(continuous_path, "r", encoding="utf-8") as f:
                preview_continuous = f.readline().strip()
                
        if os.path.exists(discrete_path):
            with open(discrete_path, "r", encoding="utf-8") as f:
                preview_discrete = f.readline().strip()
                
        return {
            "status": "success",
            "message": f"VLA用データセットのエクスポートが完了しました！ (K={n_clusters})",
            "continuous_file": os.path.basename(continuous_path),
            "discrete_file": os.path.basename(discrete_path),
            "preview_continuous": preview_continuous,
            "preview_discrete": preview_discrete
        }
    except Exception as e:
        return {"status": "error", "message": f"エクスポートエラー: {e}"}


@app.get("/api/vla/stats")
def get_vla_stats(n_clusters: int = 64):
    mode = state["task_mode"]
    quantizer_path = os.path.join(BASE_DIR, "src", "learning", "weights", f"pose_quantizer_{n_clusters}.joblib")
    dataset_path = os.path.join(PROCESSED_DATA_DIR, f"dataset_{mode}.csv")
    continuous_path = os.path.join(PROCESSED_DATA_DIR, "vla_continuous.jsonl")
    discrete_path = os.path.join(PROCESSED_DATA_DIR, f"vla_discrete_{n_clusters}.jsonl")
    
    has_quantizer = os.path.exists(quantizer_path)
    has_dataset = os.path.exists(dataset_path)
    has_vla_continuous = os.path.exists(continuous_path)
    has_vla_discrete = os.path.exists(discrete_path)
    
    pose_distribution = []
    num_frames = 0
    num_clusters = 0
    
    if has_quantizer and has_dataset:
        try:
            df = pd.read_csv(dataset_path)
            joint_cols = [col for col in df.columns if col.startswith("R_joint_") or col.startswith("L_joint_")]
            X = df[joint_cols].values
            num_frames = len(X)
            
            quantizer = PoseQuantizer()
            quantizer.load(quantizer_path)
            num_clusters = quantizer.n_clusters
            
            tokens = quantizer.tokenize(X)
            
            unique, counts = np.unique(tokens, return_counts=True)
            dist_map = dict(zip(unique.tolist(), counts.tolist()))
            
            for i in range(num_clusters):
                pose_distribution.append({
                    "token_id": i,
                    "count": dist_map.get(i, 0)
                })
        except Exception as e:
            print(f"ステータス集計中のエラー: {e}")

    model_path = os.path.join(BASE_DIR, "src", "learning", "weights", f"vla_model_discrete_{n_clusters}.pt")
    has_model = os.path.exists(model_path)
    return {
        "status": "success",
        "mode": mode,
        "n_clusters": n_clusters,
        "has_dataset": has_dataset,
        "has_quantizer": has_quantizer,
        "has_vla_continuous": has_vla_continuous,
        "has_vla_discrete": has_vla_discrete,
        "has_model": has_model,
        "num_frames": num_frames,
        "num_clusters": num_clusters,
        "pose_distribution": pose_distribution,
    }
            

class LaunchViewerPayload(BaseModel):
    path: Optional[str] = None


class VLAGeneratePayload(BaseModel):
    prompt: str = "あ"
    n_clusters: int = 64
    send_to_uhand: bool = False


@app.post("/api/vla/train")
def run_vla_train_api(n_clusters: int = 64):
    mode = state["task_mode"]
    try:
        from learning.vla_train_colab import train_vla_model
        dataset_path = os.path.join(PROCESSED_DATA_DIR, f"dataset_{mode}.csv")
        if not os.path.exists(dataset_path):
            return {
                "status": "error",
                "message": "前処理済みデータがありません。先に「手話認識（SVM）」タブで「モデルを再学習」を実行してください。",
            }

        quantizer_path = os.path.join(BASE_DIR, "src", "learning", "weights", f"pose_quantizer_{n_clusters}.joblib")
        if not os.path.exists(quantizer_path):
            df = pd.read_csv(dataset_path)
            joint_cols = [col for col in df.columns if col.startswith("R_joint_") or col.startswith("L_joint_")]
            X = df[joint_cols].values
            actual_clusters = min(n_clusters, len(X))
            quantizer = PoseQuantizer(n_clusters=actual_clusters)
            quantizer.fit(X)
            quantizer.save(quantizer_path)

        export_vla_datasets(n_clusters=n_clusters, mode=mode)
        res = train_vla_model(n_clusters=n_clusters, mode=mode, epochs=25)
        return {
            "status": "success",
            "message": (
                f"簡易モーションモデルの準備・学習が完了しました (K={n_clusters}, {res['num_episodes']}件)\n"
                f"最終Loss: {res['final_loss']:.4f} / ポーズ一致率: {res['final_accuracy']*100:.1f}%"
            ),
            "result": res,
        }
    except Exception as e:
        return {"status": "error", "message": f"簡易モデル学習エラー: {e}"}


@app.post("/api/vla/generate")
def run_vla_generate_api(payload: VLAGeneratePayload):
    try:
        model_path = os.path.join(BASE_DIR, "src", "learning", "weights", f"vla_model_discrete_{payload.n_clusters}.pt")
        if not os.path.exists(model_path):
            return {
                "status": "error",
                "message": "簡易モデルが未学習です。先に「STEP 1: まとめて準備・学習」ボタンを押してください。",
            }
        from learning.vla_train_colab import generate_vla_motion
        from learning.ollama_dialogue import build_sign_steps_from_hiragana

        gen = generate_vla_motion(payload.prompt, n_clusters=payload.n_clusters)
        state["last_recorded_file"] = gen["generated_csv"]

        # 生成された手話シーケンスを右側の仮想ハンド＆uHand実機でも再生する
        steps, sign_chars = build_sign_steps_from_hiragana(gen["kana_sequence"])
        if not steps:
            b = gen["bends_percent"]
            steps = [{
                "label": gen["kana_sequence"] or payload.prompt,
                "thumb": int(b[0]),
                "index": int(b[1]),
                "middle": int(b[2]),
                "ring": int(b[3]),
                "pinky": int(b[4]),
                "wrist": 90,
                "duration_ms": 800,
            }]
        play_hand_steps_async(
            steps,
            return_to_open=True,
            subtitle_info={
                "dialogue_id": None,
                "user_text": payload.prompt,
                "reply_jp": f"簡易生成: 「{gen['kana_sequence']}」",
                "reply_hiragana": gen["kana_sequence"],
                "sign_chars": sign_chars,
                "model": f"簡易K-Means (K={payload.n_clusters})",
            },
        )
        sent = bool(payload.send_to_uhand or state.get("uhand_enabled"))
        return {
            "status": "success",
            "message": (
                f"『{gen['kana_sequence']}』のモーションを生成しました ({gen['num_frames']}フレーム)\n"
                f"生成トークン: {gen['token_preview']}\n"
                f"代表フレーム曲げ率(%): 親{gen['bends_percent'][0]} / 人{gen['bends_percent'][1]} / 中{gen['bends_percent'][2]} / 薬{gen['bends_percent'][3]} / 小{gen['bends_percent'][4]}\n"
                + ("➔ 仮想ハンドおよび uHand 実機で再生を開始しました" if sent else "➔ 仮想ハンドで再生を開始しました")
            ),
            "generated_csv": gen["generated_csv"],
            "uhand_command": gen["uhand_command"],
            "token_preview": gen["token_preview"],
            "bends_percent": gen["bends_percent"],
        }
    except Exception as e:
        return {"status": "error", "message": f"モーション生成エラー: {e}"}


# --- OpenVLA 互換 LoRA VLA (オンデマンド読込・省メモリ解放・学習ランナー対応) ---
_uhand_vla_instance: Any = None
VLA_DIR = os.path.join(BASE_DIR, "vla")
VLA_DATASET_DIR = os.path.join(BASE_DIR, "data", "vla_uhand_jsl")
VLA_WEIGHTS_DIR = os.path.join(VLA_DIR, "weights")

_vla_train_job: dict[str, Any] = {
    "proc": None,
    "running": False,
    "returncode": None,
    "logs": [],
    "shots_per_class": 1,
    "max_steps": 15,
    "started_at": 0.0,
}
_vla_train_lock = threading.Lock()


def _unload_ollama_from_ram() -> None:
    """VLA モデル読み込み・学習前に Ollama のメモリ駐留を解放して RAM 圧迫を防ぐ。"""
    try:
        from learning.ollama_dialogue import (
            FAST_OLLAMA_MODEL,
            HEAVY_OLLAMA_MODEL,
            OLLAMA_BASE_URL,
            _NO_PROXY_OPENER,
        )
        import urllib.request

        targets = {FAST_OLLAMA_MODEL, HEAVY_OLLAMA_MODEL}
        selected = str(state.get("ollama_model") or "")
        if selected and selected != "auto":
            targets.add(selected)

        for model_name in targets:
            try:
                req = urllib.request.Request(
                    f"{OLLAMA_BASE_URL}/api/chat",
                    data=json.dumps({"model": model_name, "messages": [], "keep_alive": 0}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with _NO_PROXY_OPENER.open(req, timeout=1.5):
                    pass
            except Exception:
                pass
    except Exception:
        pass


class VLALoraTrainPayload(BaseModel):
    shots_per_class: int = 1
    max_steps: int = 15


def _watch_vla_train_proc(proc: Any) -> None:
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            text = line.rstrip()
            if not text:
                continue
            with _vla_train_lock:
                _vla_train_job["logs"].append(text)
                if len(_vla_train_job["logs"]) > 40:
                    _vla_train_job["logs"] = _vla_train_job["logs"][-40:]
        rc = proc.wait()
        with _vla_train_lock:
            _vla_train_job["running"] = False
            _vla_train_job["returncode"] = rc
            _vla_train_job["proc"] = None
            if rc == 0:
                _vla_train_job["logs"].append("完了: LoRA アダプタを vla/weights/ に保存しました。")
            else:
                _vla_train_job["logs"].append(f"終了コード {rc} で停止しました。")
    except Exception as e:
        with _vla_train_lock:
            _vla_train_job["running"] = False
            _vla_train_job["returncode"] = -1
            _vla_train_job["proc"] = None
            _vla_train_job["logs"].append(f"学習監視エラー: {e}")


@app.post("/api/vla/lora/train_start")
def start_vla_lora_train_api(payload: Optional[VLALoraTrainPayload] = None):
    """OpenVLA 互換 LoRA 学習 (`vla/vla-scripts/finetune.py`) をバックグラウンドで開始する。"""
    global _uhand_vla_instance
    import subprocess

    with _vla_train_lock:
        if _vla_train_job["running"]:
            return {"status": "error", "message": "すでに LoRA 学習が実行中です。"}

    shots = int(payload.shots_per_class) if payload else 1
    max_steps = max(5, min(300, int(payload.max_steps) if payload else 15))

    # データセット未生成なら先に自動生成
    if not os.path.exists(os.path.join(VLA_DATASET_DIR, "summary.json")):
        prep = prepare_vla_lora_dataset_api()
        if prep.get("status") != "success":
            return prep

    # メモリ競合防止: 推論中 VLA と Ollama を両方解放してから学習開始
    if _uhand_vla_instance is not None:
        _uhand_vla_instance.unload()
        _uhand_vla_instance = None
    _unload_ollama_from_ram()

    finetune_script = os.path.join(VLA_DIR, "vla-scripts", "finetune.py")
    cmd = [
        sys.executable,
        "-u",
        finetune_script,
        "--shots_per_class", str(shots),
        "--max_steps", str(max_steps),
        "--batch_size", "1",
        "--grad_accumulation_steps", "2",
    ]
    env = os.environ.copy()
    env["HF_HUB_DISABLE_XET"] = "1"
    env["PYTHONUNBUFFERED"] = "1"

    proc = subprocess.Popen(
        cmd,
        cwd=BASE_DIR,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    with _vla_train_lock:
        _vla_train_job["proc"] = proc
        _vla_train_job["running"] = True
        _vla_train_job["returncode"] = None
        _vla_train_job["shots_per_class"] = shots
        _vla_train_job["max_steps"] = max_steps
        _vla_train_job["started_at"] = time.time()
        _vla_train_job["logs"] = [
            f"LoRA 学習を開始しました (shots_per_class={shots}, max_steps={max_steps})",
            "ベースモデル Qwen2.5-VL-3B を読み込み中...",
        ]

    threading.Thread(target=_watch_vla_train_proc, args=(proc,), daemon=True).start()
    return {
        "status": "success",
        "message": f"LoRA 学習を開始しました（{shots}-shot / {max_steps}ステップ）",
    }


@app.post("/api/vla/lora/train_stop")
def stop_vla_lora_train_api():
    with _vla_train_lock:
        proc = _vla_train_job.get("proc")
        if proc is not None and _vla_train_job["running"]:
            try:
                proc.terminate()
            except Exception:
                pass
            _vla_train_job["logs"].append("ユーザー操作により学習を停止しました。")
            return {"status": "success", "message": "LoRA 学習の停止を要求しました"}
    return {"status": "success", "message": "実行中の学習はありません"}


@app.get("/api/vla/lora/train_status")
def get_vla_lora_train_status_api():
    with _vla_train_lock:
        running = bool(_vla_train_job["running"])
        started = float(_vla_train_job["started_at"] or 0.0)
        elapsed = round(time.time() - started, 1) if (running and started > 0) else 0.0
        return {
            "status": "success",
            "running": running,
            "returncode": _vla_train_job["returncode"],
            "shots_per_class": _vla_train_job["shots_per_class"],
            "max_steps": _vla_train_job["max_steps"],
            "elapsed_sec": elapsed,
            "logs": list(_vla_train_job["logs"]),
        }


@app.get("/api/vla/lora/status")
def get_vla_lora_status_api():
    summary_path = os.path.join(VLA_DATASET_DIR, "summary.json")
    dataset_summary = None
    if os.path.exists(summary_path):
        try:
            with open(summary_path, "r", encoding="utf-8") as f:
                dataset_summary = json.load(f)
        except Exception:
            pass

    latest_path = os.path.join(VLA_WEIGHTS_DIR, "latest_adapter.json")
    latest_adapter = None
    if os.path.exists(latest_path):
        try:
            with open(latest_path, "r", encoding="utf-8") as f:
                latest_adapter = json.load(f)
        except Exception:
            pass

    adapters: list[str] = []
    if os.path.isdir(VLA_WEIGHTS_DIR):
        for entry in sorted(os.listdir(VLA_WEIGHTS_DIR)):
            full = os.path.join(VLA_WEIGHTS_DIR, entry)
            if os.path.isdir(full) and os.path.exists(os.path.join(full, "adapter_config.json")):
                adapters.append(entry)

    deps_ok = True
    missing_deps: list[str] = []
    for pkg in ("transformers", "peft"):
        try:
            __import__(pkg)
        except ImportError:
            deps_ok = False
            missing_deps.append(pkg)

    return {
        "status": "success",
        "dataset_ready": dataset_summary is not None,
        "dataset_summary": dataset_summary,
        "latest_adapter": latest_adapter,
        "adapters": adapters,
        "deps_ok": deps_ok,
        "missing_deps": missing_deps,
        "loaded_in_ram": bool(_uhand_vla_instance is not None and _uhand_vla_instance.is_loaded),
    }


@app.post("/api/vla/lora/prepare_dataset")
def prepare_vla_lora_dataset_api():
    try:
        if VLA_DIR not in sys.path:
            sys.path.insert(0, VLA_DIR)
        scripts_dir = os.path.join(VLA_DIR, "vla-scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from prepare_dataset import build_vla_dataset
        summary = build_vla_dataset(raw_dir=RAW_HIRAGANA_DIR, out_dir=VLA_DATASET_DIR)
        return {
            "status": "success",
            "message": (
                f"OpenVLA互換データセットを生成しました "
                f"({summary['num_classes']}文字 / 学習{summary['train_all']}件 / "
                f"1-shot:{summary['fewshot_1']}・3-shot:{summary['fewshot_3']}・5-shot:{summary['fewshot_5']} / テスト{summary['test']}件)"
            ),
            "summary": summary,
        }
    except Exception as e:
        return {"status": "error", "message": f"データセット生成エラー: {e}"}


class VLALoraPredictPayload(BaseModel):
    adapter_name: Optional[str] = None
    source: str = "auto"  # "auto" (カメラ優先/なければテスト) | "test" (テスト画像指定)
    test_kana: Optional[str] = None  # 例: "あ", "ち", "random"
    instruction: str = "この日本手話（指文字）を認識し、uHandで同じ指文字を再現してください。"


def _resolve_vla_adapter(adapter_name: Optional[str] = None, use_adapter: bool = True) -> tuple[Optional[str], str]:
    if VLA_DIR not in sys.path:
        sys.path.insert(0, VLA_DIR)
    from modeling_uhand_vla import DEFAULT_BASE_VLM

    if not use_adapter:
        return None, DEFAULT_BASE_VLM

    adapter_dir: Optional[str] = None
    base_model_id = DEFAULT_BASE_VLM
    if adapter_name:
        cand = os.path.join(VLA_WEIGHTS_DIR, adapter_name)
        if os.path.isdir(cand) and os.path.exists(os.path.join(cand, "adapter_config.json")):
            adapter_dir = cand
    if adapter_dir is None:
        latest_path = os.path.join(VLA_WEIGHTS_DIR, "latest_adapter.json")
        if os.path.exists(latest_path):
            with open(latest_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            cand = meta.get("adapter_dir")
            if cand and os.path.isdir(cand) and os.path.exists(os.path.join(cand, "adapter_config.json")):
                adapter_dir = cand
            base_model_id = str(meta.get("base_model_id") or DEFAULT_BASE_VLM)
    if adapter_dir is None and os.path.isdir(VLA_WEIGHTS_DIR):
        for entry in sorted(os.listdir(VLA_WEIGHTS_DIR), reverse=True):
            cand = os.path.join(VLA_WEIGHTS_DIR, entry)
            if os.path.isdir(cand) and os.path.exists(os.path.join(cand, "adapter_config.json")):
                adapter_dir = cand
                break
    return adapter_dir, base_model_id


def _load_vla_instance(adapter_dir: Optional[str], base_model_id: str) -> Any:
    global _uhand_vla_instance
    if VLA_DIR not in sys.path:
        sys.path.insert(0, VLA_DIR)
    from modeling_uhand_vla import UHandVLA

    _unload_ollama_from_ram()
    if _uhand_vla_instance is None or _uhand_vla_instance.adapter_dir != adapter_dir:
        if _uhand_vla_instance is not None:
            _uhand_vla_instance.unload()
        _uhand_vla_instance = UHandVLA(
            base_model_id=base_model_id,
            adapter_dir=adapter_dir,
            stats_path=VLA_DATASET_DIR if os.path.exists(os.path.join(VLA_DATASET_DIR, "dataset_statistics.json")) else None,
        )
    return _uhand_vla_instance


@app.post("/api/vla/lora/predict")
def predict_vla_lora_api(payload: Optional[VLALoraPredictPayload] = None):
    """現在のカメラ手話骨格（またはテスト画像）を OpenVLA 互換 LoRA モデルで推論し、正解比較＋uHand動作を行う。"""
    with _vla_train_lock:
        if _vla_train_job["running"]:
            return {
                "status": "error",
                "message": "LoRA 学習が実行中です。メモリ競合を防ぐため、STEP 2 の学習が終わってから推論してください。",
            }
    with _vla_eval_lock:
        if _vla_eval_job["running"]:
            return {
                "status": "error",
                "message": "精度テストが実行中です。完了してから単発推論してください。",
            }
    try:
        adapter_dir, base_model_id = _resolve_vla_adapter(payload.adapter_name if payload else None, use_adapter=True)
        vla = _load_vla_instance(adapter_dir, base_model_id)

        source_mode = (payload.source if payload else "auto") or "auto"
        req_kana = (payload.test_kana if payload else None) or None

        pil_img = None
        gt_row: Optional[dict[str, Any]] = None
        input_source_label = "カメラ映像"

        use_camera = (source_mode == "auto") and not req_kana and hasattr(camera, "raw_history") and bool(camera.raw_history)
        if use_camera:
            scripts_dir = os.path.join(VLA_DIR, "vla-scripts")
            if scripts_dir not in sys.path:
                sys.path.insert(0, scripts_dir)
            from prepare_dataset import render_skeleton_image
            seq = np.array([item[0] for item in camera.raw_history], dtype=np.float32)
            pil_img = render_skeleton_image(seq, size=224)
        else:
            test_jsonl = os.path.join(VLA_DATASET_DIR, "test.jsonl")
            if os.path.exists(test_jsonl):
                with open(test_jsonl, "r", encoding="utf-8") as f:
                    rows = [json.loads(line) for line in f if line.strip()]
                if rows:
                    if req_kana == "random":
                        import random
                        gt_row = random.choice(rows)
                    elif req_kana:
                        matched = [r for r in rows if r.get("kana") == req_kana or r.get("romaji") == req_kana]
                        gt_row = matched[0] if matched else rows[0]
                    else:
                        gt_row = rows[0]
                    pil_img = Image.open(os.path.join(VLA_DATASET_DIR, gt_row["image"])).convert("RGB")
                    input_source_label = f"テスト画像「{gt_row.get('kana', '?')}」({gt_row.get('id', '')})"

        if pil_img is None:
            return {"status": "error", "message": "入力画像がありません。カメラに手を映すか、先にデータセットを生成してください。"}

        inst = payload.instruction if payload else "この日本手話（指文字）を認識し、uHandで同じ指文字を再現してください。"
        pred = vla.predict_sign_dialogue_and_action(pil_img, instruction=inst)
        act = pred["action"]
        step = {
            "label": f"VLA推論「{pred['pred_kana'] or '?'}」",
            "thumb": int(round(act[0])),
            "index": int(round(act[1])),
            "middle": int(round(act[2])),
            "ring": int(round(act[3])),
            "pinky": int(round(act[4])),
            "wrist": int(round(act[5])),
            "duration_ms": 900,
        }
        has_adapter = bool(adapter_dir and os.path.exists(os.path.join(adapter_dir, "adapter_config.json")))
        adapter_label = os.path.basename(adapter_dir) if has_adapter and adapter_dir else "未学習(0-shot)"
        action_valid = bool(pred.get("action_valid", True))
        if action_valid:
            play_hand_steps_async(
                [step],
                return_to_open=False,
                subtitle_info={
                    "dialogue_id": None,
                    "user_text": input_source_label,
                    "reply_jp": f"VLA判定: 「{pred['pred_kana'] or '未判定'}」 → uHand動作出力",
                    "reply_hiragana": pred["pred_kana"],
                    "sign_chars": [],
                    "model": f"UHandVLA ({adapter_label})",
                },
            )
        b = [int(round(act[i])) for i in range(5)]
        wrist_deg = int(round(act[5]))

        gt_info: Optional[dict[str, Any]] = None
        lines = [
            f"VLA推論完了 [{adapter_label}]  入力: {input_source_label}",
            f"推論した手話: 「{pred['pred_kana'] or '判定不能(?)'}」",
            f"uHand出力: 親{b[0]}% / 人{b[1]}% / 中{b[2]}% / 薬{b[3]}% / 小{b[4]}% / 手首{wrist_deg}°",
        ]
        if not action_valid:
            lines.append(
                f"⚠ 無効な動作出力（理由: {pred.get('invalid_reason') or 'unknown'} / 有効トークン {pred.get('n_valid_action_tokens', 0)}/6）のため、安全上 uHand 実機への送信を停止しました。"
            )
        if gt_row is not None:
            exp_kana = str(gt_row.get("kana") or "")
            exp_act = [float(x) for x in gt_row.get("action", [0] * 6)]
            exp_b = [int(round(exp_act[i])) for i in range(5)]
            finger_mae = float(np.mean([abs(float(act[i]) - exp_act[i]) for i in range(5)]))
            is_correct = (pred["pred_kana"] == exp_kana)
            gt_info = {
                "expected_kana": exp_kana,
                "correct": is_correct,
                "expected_bends": exp_b,
                "finger_mae": round(finger_mae, 1),
            }
            mark = "○ 正解！" if is_correct else f"× 不一致（正解は「{exp_kana}」）"
            lines.append(f"正解比較: {mark}  |  5本指の平均誤差: {finger_mae:.1f}%")
            lines.append(f"正解データ: 親{exp_b[0]}% / 人{exp_b[1]}% / 中{exp_b[2]}% / 薬{exp_b[3]}% / 小{exp_b[4]}%")

        if not has_adapter:
            lines.append("※ LoRA未学習(0-shot)のため精度は出ません。STEP 2 の LoRA 学習を完了すると正しく推論できます。")
        return {
            "status": "success",
            "has_adapter": has_adapter,
            "adapter_name": adapter_label,
            "input_source": input_source_label,
            "ground_truth": gt_info,
            "message": "\n".join(lines),
            "prediction": pred,
        }
    except Exception as e:
        return {"status": "error", "message": f"VLA推論エラー: {e}"}


_vla_eval_job: dict[str, Any] = {
    "running": False,
    "stop_requested": False,
    "done": 0,
    "total": 0,
    "correct": 0,
    "kana_acc_pct": 0.0,
    "mean_finger_mae": 0.0,
    "adapter_label": "",
    "started_at": 0.0,
    "elapsed_sec": 0.0,
    "results": [],
    "error": None,
}
_vla_eval_lock = threading.Lock()


class VLALoraEvalPayload(BaseModel):
    max_samples: int = 10  # 10 (クイック) / 46 (全46文字1枚ずつ) / 0 (全138件)
    use_adapter: bool = True  # False にすると 0-shot ベースライン比較が可能


def _run_vla_eval_worker(max_samples: int, use_adapter: bool) -> None:
    try:
        test_jsonl = os.path.join(VLA_DATASET_DIR, "test.jsonl")
        if not os.path.exists(test_jsonl):
            with _vla_eval_lock:
                _vla_eval_job["error"] = "test.jsonl が見つかりません。先に STEP 1 でデータセットを生成してください。"
                _vla_eval_job["running"] = False
            return

        with open(test_jsonl, "r", encoding="utf-8") as f:
            all_rows = [json.loads(line) for line in f if line.strip()]

        # 文字が偏らないように各文字1件ずつ優先抽出
        if max_samples > 0 and max_samples < len(all_rows):
            seen_kana: set[str] = set()
            unique_rows = []
            for r in all_rows:
                k = str(r.get("kana") or "")
                if k not in seen_kana:
                    seen_kana.add(k)
                    unique_rows.append(r)
            if max_samples <= len(unique_rows):
                step = max(1, len(unique_rows) // max_samples)
                selected = unique_rows[::step][:max_samples]
            else:
                selected = all_rows[:max_samples]
        else:
            selected = all_rows

        adapter_dir, base_model_id = _resolve_vla_adapter(None, use_adapter=use_adapter)
        has_adapter = bool(adapter_dir and os.path.exists(os.path.join(adapter_dir, "adapter_config.json")))
        adapter_label = os.path.basename(adapter_dir) if has_adapter and adapter_dir else "未学習(0-shot)"

        with _vla_eval_lock:
            _vla_eval_job["total"] = len(selected)
            _vla_eval_job["adapter_label"] = adapter_label

        vla = _load_vla_instance(adapter_dir, base_model_id)

        maes: list[float] = []
        correct_cnt = 0
        for idx, row in enumerate(selected, start=1):
            with _vla_eval_lock:
                if _vla_eval_job["stop_requested"]:
                    break

            img_path = os.path.join(VLA_DATASET_DIR, row["image"])
            pred = vla.predict_sign_dialogue_and_action(
                img_path,
                instruction=row.get("instruction") or "この日本手話（指文字）を認識し、uHandで同じ指文字を再現してください。",
            )
            act = pred["action"]
            exp_kana = str(row.get("kana") or "")
            exp_act = [float(x) for x in row.get("action", [0] * 6)]
            finger_mae = float(np.mean([abs(float(act[i]) - exp_act[i]) for i in range(5)]))
            is_ok = (pred["pred_kana"] == exp_kana)
            if is_ok:
                correct_cnt += 1
            maes.append(finger_mae)

            item = {
                "kana": exp_kana,
                "pred_kana": pred["pred_kana"] or "?",
                "correct": is_ok,
                "finger_mae": round(finger_mae, 1),
                "pred_bends": [int(round(act[i])) for i in range(5)],
                "true_bends": [int(round(exp_act[i])) for i in range(5)],
            }
            with _vla_eval_lock:
                _vla_eval_job["done"] = idx
                _vla_eval_job["correct"] = correct_cnt
                _vla_eval_job["kana_acc_pct"] = round(correct_cnt / idx * 100.0, 1)
                _vla_eval_job["mean_finger_mae"] = round(float(np.mean(maes)), 1)
                _vla_eval_job["elapsed_sec"] = round(time.time() - float(_vla_eval_job["started_at"]), 1)
                _vla_eval_job["results"].append(item)

        with _vla_eval_lock:
            _vla_eval_job["running"] = False
            _vla_eval_job["elapsed_sec"] = round(time.time() - float(_vla_eval_job["started_at"]), 1)
    except Exception as e:
        with _vla_eval_lock:
            _vla_eval_job["error"] = f"精度評価エラー: {e}"
            _vla_eval_job["running"] = False


@app.post("/api/vla/lora/eval_start")
def start_vla_lora_eval_api(payload: Optional[VLALoraEvalPayload] = None):
    with _vla_train_lock:
        if _vla_train_job["running"]:
            return {"status": "error", "message": "LoRA 学習が実行中です。完了してから精度テストを実行してください。"}
    with _vla_eval_lock:
        if _vla_eval_job["running"]:
            return {"status": "error", "message": "すでに精度テストを実行中です。"}
        max_samples = int(payload.max_samples) if payload else 10
        use_adapter = bool(payload.use_adapter) if payload else True
        _vla_eval_job.update({
            "running": True,
            "stop_requested": False,
            "done": 0,
            "total": max_samples if max_samples > 0 else 138,
            "correct": 0,
            "kana_acc_pct": 0.0,
            "mean_finger_mae": 0.0,
            "adapter_label": "読込中...",
            "started_at": time.time(),
            "elapsed_sec": 0.0,
            "results": [],
            "error": None,
        })
    threading.Thread(target=_run_vla_eval_worker, args=(max_samples, use_adapter), daemon=True).start()
    return {"status": "success", "message": f"テストデータで精度評価を開始しました（{max_samples if max_samples > 0 else '全'}件）"}


@app.post("/api/vla/lora/eval_stop")
def stop_vla_lora_eval_api():
    with _vla_eval_lock:
        if _vla_eval_job["running"]:
            _vla_eval_job["stop_requested"] = True
            return {"status": "success", "message": "精度評価の停止を要求しました（現在の1件終了後に止まります）"}
    return {"status": "success", "message": "実行中の精度評価はありません"}


@app.get("/api/vla/lora/eval_status")
def get_vla_lora_eval_status_api():
    with _vla_eval_lock:
        running = bool(_vla_eval_job["running"])
        started = float(_vla_eval_job["started_at"] or 0.0)
        elapsed = round(time.time() - started, 1) if (running and started > 0) else float(_vla_eval_job["elapsed_sec"] or 0.0)
        return {
            "status": "success",
            "running": running,
            "done": _vla_eval_job["done"],
            "total": _vla_eval_job["total"],
            "correct": _vla_eval_job["correct"],
            "kana_acc_pct": _vla_eval_job["kana_acc_pct"],
            "mean_finger_mae": _vla_eval_job["mean_finger_mae"],
            "adapter_label": _vla_eval_job["adapter_label"],
            "elapsed_sec": elapsed,
            "results": list(_vla_eval_job["results"]),
            "error": _vla_eval_job["error"],
        }


@app.post("/api/vla/lora/unload")
def unload_vla_lora_api():
    """VLA モデルを RAM / MPS から完全にアンロードする。"""
    global _uhand_vla_instance
    if _uhand_vla_instance is not None:
        _uhand_vla_instance.unload()
        _uhand_vla_instance = None
    return {"status": "success", "message": "VLAモデルをアンロードし、RAMを解放しました"}


class UHandConfigPayload(BaseModel):
    enabled: bool = False
    ip: str = "192.168.4.1"
    port: int = 8888
    mode: str = "sign"


class UHandSendPayload(BaseModel):
    command: str


class OllamaConfigPayload(BaseModel):
    model: str = "auto"
    reply_mode: str = "ollama"
    motion_style: str = "sign"
    auto_reply: bool = False


class OllamaDialoguePayload(BaseModel):
    text: str = ""
    model: Optional[str] = None
    reply_mode: Optional[str] = None
    motion_style: Optional[str] = None
    clear_buffer: bool = True


class OllamaFingerPayload(BaseModel):
    instruction: str = "ピースして"
    model: Optional[str] = None


@app.post("/api/ollama/finger_control")
def run_ollama_finger_control_api(payload: OllamaFingerPayload):
    from learning.ollama_dialogue import generate_ollama_finger_motion
    model_name = payload.model or str(state.get("ollama_model") or "qwen2.5:14b")
    res = generate_ollama_finger_motion(payload.instruction, model_name=model_name)
    dialogue_id = int(time.time() * 1000)
    play_hand_steps_async(
        res["steps"],
        return_to_open=False,
        subtitle_info={
            "dialogue_id": dialogue_id,
            "user_text": res["instruction"],
            "reply_jp": res.get("reply_jp") or res["description"],
            "reply_hiragana": "",
            "sign_chars": [],
            "model": res["model"],
        },
    )

    dialogue_record = {
        "id": dialogue_id,
        "input_raw": res["instruction"],
        "understood": res["instruction"],
        "reply_jp": res.get("reply_jp") or res["description"],
        "reply_hiragana": "",
        "reply_reading": "",
        "sign_chars": [],
        "uhand_command": " / ".join(res["csv_commands"]),
        "action_type": "gesture",
        "action_description": res["description"],
        "steps": res["steps"],
        "csv_commands": res["csv_commands"],
        "model": res["model"],
        "used_ollama": res.get("used_ollama", False),
        "elapsed_sec": res.get("elapsed_sec", 0.0),
        "timestamp": time.strftime("%H:%M:%S"),
    }
    state["last_dialogue"] = dialogue_record
    hist = list(state.get("dialogue_history") or [])
    hist.append(dialogue_record)
    state["dialogue_history"] = hist[-20:]

    return {
        "status": "success",
        "message": (
            f"LLM指制御 ({res['model']}): {res['description']}\n"
            f"送信コマンド ({len(res['csv_commands'])}ステップ): {' ➔ '.join(res['csv_commands'])}"
        ),
        "result": res,
        "dialogue": dialogue_record,
    }


@app.get("/api/ollama/models")
def get_ollama_models_api():
    from learning.ollama_dialogue import list_ollama_models
    models = list_ollama_models(auto_start=True)
    state["ollama_models"] = models
    state["ollama_connected"] = len(models) > 0
    return {
        "status": "success",
        "connected": len(models) > 0,
        "models": models,
        "selected_model": state.get("ollama_model", "qwen2.5:14b"),
        "reply_mode": state.get("reply_mode", "ollama"),
        "motion_style": state.get("motion_style", "sign"),
        "auto_reply": state.get("ollama_auto_reply", False),
    }


@app.post("/api/ollama/config")
def set_ollama_config_api(payload: OllamaConfigPayload):
    state["ollama_model"] = payload.model.strip() or "auto"
    state["reply_mode"] = payload.reply_mode if payload.reply_mode in ("ollama", "pattern") else "ollama"
    state["motion_style"] = payload.motion_style if payload.motion_style in ("auto", "sign", "gesture") else "sign"
    state["ollama_auto_reply"] = payload.auto_reply
    return {
        "status": "success",
        "model": state["ollama_model"],
        "reply_mode": state["reply_mode"],
        "motion_style": state["motion_style"],
        "auto_reply": state["ollama_auto_reply"],
    }


@app.post("/api/ollama/dialogue")
def run_ollama_dialogue_api(payload: OllamaDialoguePayload):
    if payload.model:
        state["ollama_model"] = payload.model.strip()
    if payload.reply_mode in ("ollama", "pattern"):
        state["reply_mode"] = payload.reply_mode
    if payload.motion_style in ("auto", "sign", "gesture"):
        state["motion_style"] = payload.motion_style

    used_camera_buf = not bool(payload.text.strip())
    input_text = payload.text.strip() or str(state.get("text_buffer") or "").strip()
    if not input_text:
        return {
            "status": "error",
            "message": "手話で文字を入力するか、テキスト欄に言葉を入力してから実行してください。",
        }
    try:
        rec = trigger_ollama_reply_Pipeline(
            input_text,
            clear_after=(payload.clear_buffer and used_camera_buf),
            motion_style_override=payload.motion_style,
        )
        return {
            "status": "success",
            "message": (
                f"相手: 「{rec['understood']}」 ➔ 返答: 「{rec['reply_jp']}」\n"
                f"動作: {rec['action_description']}"
            ),
            "dialogue": rec,
        }
    except Exception as e:
        return {"status": "error", "message": f"Ollama対話エラー: {e}"}


@app.post("/api/dialogue/replay/{dialogue_id}")
def replay_dialogue_motion_api(dialogue_id: int):
    for rec in reversed(state.get("dialogue_history") or []):
        if rec.get("id") == dialogue_id:
            steps = rec.get("steps") or []
            if steps:
                play_hand_steps_async(
                    steps,
                    return_to_open=False,
                    subtitle_info={
                        "dialogue_id": rec.get("id"),
                        "user_text": rec.get("understood") or rec.get("input_raw") or "",
                        "reply_jp": rec.get("reply_jp") or "",
                        "reply_hiragana": rec.get("reply_reading") or rec.get("reply_hiragana") or "",
                        "sign_chars": rec.get("sign_chars") or [],
                        "model": rec.get("model") or "",
                    },
                )
                return {"status": "success", "message": f"「{rec.get('reply_jp', '')}」の動きを再生しました"}
    return {"status": "error", "message": "該当する動作ログが見つかりません"}


@app.post("/api/dialogue/clear")
def clear_dialogue_history_api():
    state["dialogue_history"] = []
    state["last_dialogue"] = None
    state["subtitle"] = {
        "visible": False,
        "dialogue_id": None,
        "user_text": "",
        "reply_jp": "",
        "reply_hiragana": "",
        "sign_chars": [],
        "active_char_idx": -1,
        "active_char_label": "",
        "is_signing": False,
        "model": "",
        "updated_at": 0.0,
    }
    return {"status": "success"}


@app.post("/api/subtitle/clear")
def clear_subtitle_api():
    sub = dict(state.get("subtitle") or {})
    sub["visible"] = False
    state["subtitle"] = sub
    return {"status": "success"}


# --- VOICEVOX ローカル API (http://127.0.0.1:50021) 音声合成プロキシ ---
VOICEVOX_BASE_URL = os.environ.get("VOICEVOX_URL", "http://127.0.0.1:50021")


class TTSSpeakPayload(BaseModel):
    text: str
    speaker: int = 3  # 3: ずんだもん(ノーマル) / 2: 四国めたん / 8: 春日部つむぎ / 13: 青山龍星


@app.get("/api/tts/voicevox/status")
def voicevox_status_api():
    import urllib.request
    from learning.ollama_dialogue import _NO_PROXY_OPENER
    try:
        req = urllib.request.Request(f"{VOICEVOX_BASE_URL}/speakers", method="GET")
        with _NO_PROXY_OPENER.open(req, timeout=0.9) as resp:
            raw_speakers = json.loads(resp.read().decode("utf-8"))
        speakers = []
        for sp in raw_speakers:
            name = sp.get("name", "")
            for st in sp.get("styles", []):
                speakers.append({"id": int(st["id"]), "label": f"{name}（{st.get('name', '')}）"})
        return {"connected": True, "url": VOICEVOX_BASE_URL, "speakers": speakers[:40]}
    except Exception:
        return {"connected": False, "url": VOICEVOX_BASE_URL, "speakers": []}


@app.post("/api/tts/speak")
def voicevox_speak_api(payload: TTSSpeakPayload):
    import urllib.parse
    import urllib.request
    from learning.ollama_dialogue import _NO_PROXY_OPENER
    text = payload.text.strip()
    if not text:
        return Response(status_code=400)
    try:
        q_url = f"{VOICEVOX_BASE_URL}/audio_query?text={urllib.parse.quote(text)}&speaker={int(payload.speaker)}"
        q_req = urllib.request.Request(q_url, data=b"", method="POST")
        with _NO_PROXY_OPENER.open(q_req, timeout=2.5) as q_resp:
            query_bytes = q_resp.read()

        s_url = f"{VOICEVOX_BASE_URL}/synthesis?speaker={int(payload.speaker)}"
        s_req = urllib.request.Request(
            s_url,
            data=query_bytes,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with _NO_PROXY_OPENER.open(s_req, timeout=6.0) as s_resp:
            wav_bytes = s_resp.read()
        return Response(content=wav_bytes, media_type="audio/wav")
    except Exception:
        # VOICEVOX 未起動時は 503 を返し、ブラウザ側で Web Speech API へ自動フォールバック
        return Response(status_code=503)


@app.post("/api/hand/stop")
def stop_hand_motion_api():
    stop_hand_motion(reset_open=True)
    return {"status": "success", "message": "ロボットハンドを停止し、待機状態（パー・LED緑）へ戻しました"}


class HandSpeedPayload(BaseModel):
    speed: float = 1.0  # 0.6 (ゆっくり) / 1.0 (普通) / 1.5 (速い)


@app.post("/api/hand/speed")
def set_hand_speed_api(payload: HandSpeedPayload):
    spd = max(0.4, min(2.0, float(payload.speed)))
    state["sign_speed"] = spd
    label = "ゆっくり" if spd < 0.8 else ("速い" if spd > 1.2 else "普通")
    return {"status": "success", "speed": spd, "message": f"指文字スピードを「{label}」({spd:.1f}x) に変更しました"}


@app.post("/api/hand/preset/{preset_name}")
def run_hand_preset_api(preset_name: str):
    from learning.ollama_dialogue import GESTURE_PRESETS, build_sign_steps_from_hiragana
    if preset_name == "demo":
        steps, sign_chars = build_sign_steps_from_hiragana("あいうえお")
        play_hand_steps_async(
            steps,
            return_to_open=True,
            subtitle_info={
                "dialogue_id": None,
                "user_text": "デモ実演",
                "reply_jp": "あ・い・う・え・お",
                "reply_hiragana": "あいうえお",
                "sign_chars": sign_chars,
                "model": "五十音デモ",
            },
        )
        return {"status": "success", "message": "「あ・い・う・え・お」を順番に実演します"}
    if preset_name in GESTURE_PRESETS:
        play_hand_steps_async(GESTURE_PRESETS[preset_name], return_to_open=False)
        return {"status": "success", "message": f"動作プリセット '{preset_name}' を実行しました"}
    return {"status": "error", "message": f"不明なプリセット: {preset_name}"}


@app.get("/api/system/health")
def get_system_health_api():
    from viewer.bridge_vla import detect_uhand_ports
    ports = detect_uhand_ports()
    return {
        "ollama_connected": state.get("ollama_connected", False),
        "ollama_model": state.get("ollama_model", "qwen2.5:14b"),
        "ollama_models": state.get("ollama_models", []),
        "camera_active": state.get("camera_active", False),
        "camera_source_label": state.get("camera_source_label", "未起動"),
        "uhand_ip": state.get("uhand_ip", "192.168.5.1"),
        "uhand_port": state.get("uhand_port", 8888),
        "uhand_mode": state.get("uhand_mode", "dialogue"),
        "uhand_conn_info": state.get("uhand_conn_info", "未確認"),
        "serial_ports": ports,
        "led_color": state.get("led_color", "green"),
    }


@app.post("/api/uhand/config")
def set_uhand_config(payload: UHandConfigPayload):
    state["uhand_enabled"] = payload.enabled
    state["uhand_ip"] = payload.ip.strip() or "192.168.5.1"
    state["uhand_port"] = payload.port or 8888
    state["uhand_mode"] = payload.mode if payload.mode in ("dialogue", "sign", "mirror") else "dialogue"
    return {
        "status": "success",
        "enabled": state["uhand_enabled"],
        "ip": state["uhand_ip"],
        "port": state["uhand_port"],
        "mode": state["uhand_mode"],
    }


@app.post("/api/uhand/send")
def send_uhand_cmd_api(payload: UHandSendPayload):
    from learning.ollama_dialogue import GESTURE_PRESETS, SIGN_BEND_TABLE, build_sign_steps_from_hiragana, ROMAJI_TO_KANA_MAP
    cmd = payload.command.strip()
    low = cmd.lower()
    if low == "demo":
        steps, sign_chars = build_sign_steps_from_hiragana("あいうえお")
        play_hand_steps_async(
            steps,
            return_to_open=True,
            subtitle_info={
                "dialogue_id": None,
                "user_text": "デモ実演",
                "reply_jp": "あ・い・う・え・お",
                "reply_hiragana": "あいうえお",
                "sign_chars": sign_chars,
                "model": "五十音デモ",
            },
        )
        return {"status": "success", "message": "あ〜おデモを実演します"}
    if low in GESTURE_PRESETS:
        play_hand_steps_async(GESTURE_PRESETS[low], return_to_open=False)
        return {"status": "success", "message": f"uHand へ '{cmd}' を実行しました"}
    if low in SIGN_BEND_TABLE:
        b = SIGN_BEND_TABLE[low]
        kana = ROMAJI_TO_KANA_MAP.get(low, cmd)
        play_hand_steps_async([{"label": f"指文字「{kana}」", "thumb": b[0], "index": b[1], "middle": b[2], "ring": b[3], "pinky": b[4], "wrist": 90, "duration_ms": 800}], return_to_open=False)
        return {"status": "success", "message": f"指文字「{kana}」を実演しました"}
    ok = send_uhand_udp(cmd)
    return {
        "status": "success" if ok else "error",
        "message": f"uHand ({state['uhand_ip']}:{state['uhand_port']}) へ '{cmd}' を送信しました" if ok else "送信に失敗しました",
    }


@app.post("/api/uhand/autoconnect")
async def autoconnect_uhand_api():
    """
    ワンクリックで uHand カメラ (192.168.5.1:81/stream, 192.168.4.1:81/stream 等) と
    USBシリアルポート (COM* / /dev/cu.usb*) を自動スキャンして最適な接続先へ一括接続する。
    """
    from viewer.bridge_vla import detect_uhand_ports

    candidate_streams = [
        ("192.168.5.1", 81, "http://192.168.5.1:81/stream"),
        ("192.168.5.1", 80, "http://192.168.5.1/"),
        ("192.168.4.1", 81, "http://192.168.4.1:81/stream"),
        ("192.168.4.1", 80, "http://192.168.4.1/"),
    ]

    found_stream = None
    found_host = None
    for host, port, url in candidate_streams:
        try:
            with socket.create_connection((host, port), timeout=0.7):
                found_stream = url
                found_host = host
                break
        except Exception:
            continue

    serial_ports = detect_uhand_ports()

    if found_stream and found_host:
        state["uhand_ip"] = found_host
        state["uhand_enabled"] = True
        camera.video_source = found_stream
        state["video_source_active"] = True
    else:
        camera.video_source = None
        state["video_source_active"] = False

    if camera.running:
        camera.stop()
        await asyncio.sleep(0.3)
    camera.start()

    conn_parts = []
    if found_stream:
        conn_parts.append(f"Wi-Fiカメラ({found_stream})")
    else:
        conn_parts.append(f"PCカメラ(ID:{state.get('camera_id', 0)})")

    if serial_ports:
        conn_parts.append(f"USBシリアル({serial_ports[0]})")
        state["uhand_enabled"] = True
    elif found_host:
        conn_parts.append(f"Wi-Fi UDP({found_host}:8888)")
    else:
        conn_parts.append(f"UDP待機({state['uhand_ip']}:8888)")

    state["uhand_conn_info"] = " / ".join(conn_parts)
    set_uhand_led("green")

    if found_stream or serial_ports:
        msg = f"uHand 自動接続成功: {state['uhand_conn_info']}"
        status = "success"
    else:
        msg = f"uHandのWi-Fi(192.168.5.1)またはUSBが未接続のため、PCカメラで起動しました（Wi-FiをuHandに繋ぐと自動で切り替わります）"
        status = "warning"

    return {
        "status": status,
        "message": msg,
        "camera_active": camera.running,
        "camera_source_label": state.get("camera_source_label", "PCカメラ"),
        "uhand_conn_info": state["uhand_conn_info"],
        "uhand_ip": state["uhand_ip"],
        "serial_ports": serial_ports,
        "found_stream": found_stream,
    }


@app.post("/api/viewer/launch")
def launch_3d_viewer(payload: Optional[LaunchViewerPayload] = None):
    target: Optional[str] = payload.path if payload and payload.path else state.get("last_recorded_file")
    if not target or not os.path.exists(target):
        # rawディレクトリ内の直近更新CSVをフォールバックとして探索
        csv_files = glob.glob(os.path.join(RAW_DATA_DIR, "**", "*.csv"), recursive=True)
        if csv_files:
            target = max(csv_files, key=os.path.getmtime)
    if not target or not os.path.exists(target):
        return {"status": "error", "message": "表示対象のCSVファイルが見つかりません。先に録画を行ってください。"}

    import subprocess
    viewer_script = os.path.join(BASE_DIR, "src", "viewer", "hand_viewer.py")
    subprocess.Popen([sys.executable, viewer_script, target])
    return {
        "status": "success",
        "message": f"3Dビューアを起動しました: {os.path.basename(target)}",
        "file": os.path.basename(target)
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, access_log=False)
