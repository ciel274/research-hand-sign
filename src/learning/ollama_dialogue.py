"""
Ollama ローカルLLM を用いた手話対話モジュール:
1. MediaPipe + SVM で認識した手話文字列（誤字や濁点省略を含むひらがな列）の意味を解釈
2. ローカルLLM (qwen2.5:14b 等) で短い自然な返答を生成
3. 返答を46基本指文字（清音ひらがな）およびローマ字コマンド列に変換し、VLAモーション生成＆uHand実機制御へ渡す
"""
import json
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from typing import Any

OLLAMA_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "qwen2.5:14b"

# 濁音・半濁音・小書き文字を46基本指文字（清音）へ変換するテーブル
DAKUTEN_TO_SEION = str.maketrans({
    "が": "か", "ぎ": "き", "ぐ": "く", "げ": "け", "ご": "こ",
    "ざ": "さ", "じ": "し", "ず": "す", "ぜ": "せ", "ぞ": "そ",
    "だ": "た", "ぢ": "ち", "づ": "つ", "で": "て", "ど": "と",
    "ば": "は", "び": "ひ", "ぶ": "ふ", "べ": "へ", "ぼ": "ほ",
    "ぱ": "は", "ぴ": "ひ", "ぷ": "ふ", "ぺ": "へ", "ぽ": "ほ",
    "ぁ": "あ", "ぃ": "い", "ぅ": "う", "ぇ": "え", "ぉ": "お",
    "っ": "つ", "ゃ": "や", "ゅ": "ゆ", "ょ": "よ", "ゎ": "わ",
    "ゔ": "う",
})

KANA_TO_ROMAJI = {
    "あ": "a", "い": "i", "う": "u", "え": "e", "お": "o",
    "か": "ka", "き": "ki", "く": "ku", "け": "ke", "こ": "ko",
    "さ": "sa", "し": "si", "す": "su", "せ": "se", "そ": "so",
    "た": "ta", "ち": "ti", "つ": "tu", "て": "te", "と": "to",
    "な": "na", "に": "ni", "ぬ": "nu", "ね": "ne", "の": "no",
    "は": "ha", "ひ": "hi", "ふ": "hu", "へ": "he", "ほ": "ho",
    "ま": "ma", "み": "mi", "む": "mu", "め": "me", "も": "mo",
    "や": "ya", "ゆ": "yu", "よ": "よ",
    "ら": "ra", "り": "ri", "る": "ru", "れ": "re", "ro": "ro",
    "わ": "wa", "を": "wo", "ん": "nn",
}
KANA_TO_ROMAJI["よ"] = "yo"
KANA_TO_ROMAJI["ろ"] = "ro"


def ensure_ollama_running() -> bool:
    """Ollama サーバーが起動しているか確認し、未起動ならバックグラウンドで起動を試みる。"""
    try:
        req = urllib.request.Request(f"{OLLAMA_BASE_URL}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            if resp.status == 200:
                return True
    except Exception:
        pass

    ollama_bin = shutil.which("ollama") or "/opt/homebrew/bin/ollama"
    try:
        subprocess.Popen(
            [ollama_bin, "serve"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        for _ in range(8):
            time.sleep(0.4)
            try:
                req = urllib.request.Request(f"{OLLAMA_BASE_URL}/api/tags", method="GET")
                with urllib.request.urlopen(req, timeout=1.0) as resp:
                    if resp.status == 200:
                        return True
            except Exception:
                continue
    except Exception:
        pass
    return False


def list_ollama_models() -> list[str]:
    """ローカルの Ollama にインストールされているモデル名一覧を返す。"""
    if not ensure_ollama_running():
        return []
    try:
        req = urllib.request.Request(f"{OLLAMA_BASE_URL}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
            return models
    except Exception:
        return []


def katakana_to_hiragana(text: str) -> str:
    res = []
    for ch in text:
        code = ord(ch)
        if 0x30A1 <= code <= 0x30F6:
            res.append(chr(code - 0x60))
        else:
            res.append(ch)
    return "".join(res)


def normalize_to_sign_hiragana(text: str, max_chars: int = 8) -> str:
    """任意のひらがな・カタカナ文字列を uHand が表現可能な46基本指文字（清音ひらがな）に変換する。"""
    hira = katakana_to_hiragana(text).translate(DAKUTEN_TO_SEION)
    valid = [ch for ch in hira if ch in KANA_TO_ROMAJI]
    if not valid:
        return "よろしく"
    return "".join(valid[:max_chars])


def hiragana_to_uhand_romaji(hira_str: str) -> str:
    """清音ひらがな列を uHand 送信用スペース区切りローマ字コマンド（例: 'yo ro si ku'）に変換する。"""
    romaji = [KANA_TO_ROMAJI[ch] for ch in hira_str if ch in KANA_TO_ROMAJI]
    return " ".join(romaji) if romaji else "yo ro si ku"


def _pattern_reply(clean_input: str) -> tuple[str, str, str]:
    """高速パターン返答（0秒で即答するルールベース辞書）"""
    if "あり" in clean_input:
        return "ありがとう", "どういたしまして", "とういたし"
    if "こん" in clean_input:
        return "こんにちは", "こんにちは！よろしく", "よろしく"
    if "おは" in clean_input:
        return "おはよう", "おはようございます", "おはよう"
    if "すき" in clean_input:
        return "すき", "ありがとう！うれしい", "うれしい"
    if "さよ" in clean_input or "また" in clean_input or "はい" in clean_input:
        return clean_input, "またね！", "またね"
    if "たす" in clean_input or "こま" in clean_input:
        return "たすけて", "だいじょうぶ？", "たいしようふ"
    if "なま" in clean_input or "たれ" in clean_input:
        return "なまえ", "わたしはユーハンドです", "よろしく"
    if "けん" in clean_input or "き" in clean_input:
        return "げんき？", "げんきです！", "けんき"
    return clean_input, "わかりました！よろしく", "りようかい"


def generate_ollama_sign_reply(
    recognized_text: str,
    model_name: str = DEFAULT_OLLAMA_MODEL,
    reply_mode: str = "ollama",  # "ollama" (ローカルLLM) または "pattern" (パターン即答)
) -> dict[str, Any]:
    """
    認識された手話文字列を入力として Ollama ローカルLLM または パターン返答で返事を生成する。
    """
    clean_input = recognized_text.strip()
    if not clean_input:
        clean_input = "こんにちは"

    understood, reply_jp, reply_hira_raw = _pattern_reply(clean_input)
    used_ollama = False

    if reply_mode == "pattern":
        sign_hiragana = normalize_to_sign_hiragana(reply_hira_raw, max_chars=8)
        uhand_romaji = hiragana_to_uhand_romaji(sign_hiragana)
        return {
            "input_raw": clean_input,
            "understood": understood,
            "reply_jp": reply_jp,
            "reply_hiragana": sign_hiragana,
            "uhand_command": uhand_romaji,
            "model": "パターン返答 (即答モード)",
            "used_ollama": False,
        }

    models = list_ollama_models()
    if models and model_name not in models:
        # qwen系があれば優先、なければ先頭モデル
        qwen_models = [m for m in models if "qwen" in m.lower() or "llama" in m.lower() or "gemma" in m.lower()]
        model_name = qwen_models[0] if qwen_models else models[0]

    system_prompt = (
        "あなたは手話ロボットハンド『uHand』の対話AIです。"
        "ユーザーがカメラに向かって指文字（手話）で話しかけた文字列を受け取ります。"
        "指文字には濁点がないため（例：『ありかとう』＝『ありがとう』、『こん』＝『こんにちは』）、"
        "文脈からユーザーの意図を補完して理解し、ロボットハンドが手話で返事をするための短い返答（2〜7文字程度のひらがな）を作成してください。\n"
        "必ず以下のJSON形式のみで出力してください（余計な解説は一切不要です）：\n"
        '{"understood": "解釈した相手の言葉", "reply_jp": "返答の表示文", "reply_hiragana": "返答のひらがな(2〜7文字)"}'
    )

    user_prompt = f"相手の手話入力: 「{clean_input}」"

    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "format": "json",
        "keep_alive": "15m",
        "options": {
            "temperature": 0.3,
            "num_predict": 120,
        },
    }

    understood = clean_input
    reply_jp = "よろしくね"
    reply_hira_raw = "よろしく"
    used_ollama = False

    if ensure_ollama_running():
        try:
            req = urllib.request.Request(
                f"{OLLAMA_BASE_URL}/api/chat",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=60.0) as resp:
                resp_data = json.loads(resp.read().decode("utf-8"))
                content = resp_data.get("message", {}).get("content", "").strip()
                m = re.search(r"\{.*\}", content, re.DOTALL)
                parsed = json.loads(m.group(0) if m else content)
                understood = str(parsed.get("understood") or clean_input)
                reply_jp = str(parsed.get("reply_jp") or parsed.get("reply_hiragana") or "よろしく")
                reply_hira_raw = str(parsed.get("reply_hiragana") or reply_jp)
                used_ollama = True
        except Exception as e:
            print(f"Ollama 呼び出しエラー ({model_name}): {e}")

    if not used_ollama:
        understood, reply_jp, reply_hira_raw = _pattern_reply(clean_input)

    sign_hiragana = normalize_to_sign_hiragana(reply_hira_raw, max_chars=8)
    uhand_romaji = hiragana_to_uhand_romaji(sign_hiragana)

    return {
        "input_raw": clean_input,
        "understood": understood,
        "reply_jp": reply_jp,
        "reply_hiragana": sign_hiragana,
        "uhand_command": uhand_romaji,
        "model": model_name if used_ollama else f"fallback ({model_name} 未応答)",
        "used_ollama": used_ollama,
    }


def generate_ollama_finger_motion(
    instruction: str,
    model_name: str = DEFAULT_OLLAMA_MODEL,
) -> dict[str, Any]:
    """
    自然言語の指示（例：「ピースして」「1から3まで指で数えて」「バイバイと手を振って」「人差し指だけ曲げて」）から、
    Ollama ローカルLLM が直接 uHand の5本指の曲げ率 (0=伸ばす〜100=握る) と手首角度 (30〜150度、中央90度) の
    動作シーケンスを生成する。
    """
    inst = instruction.strip() or "ピースサインをして"
    models = list_ollama_models()
    if models and model_name not in models:
        qwen_models = [m for m in models if "qwen" in m.lower() or "llama" in m.lower()]
        model_name = qwen_models[0] if qwen_models else models[0]

    system_prompt = (
        "あなたは5本指ロボットハンド『uHand』のモーション制御LLM（VLAコントローラ）です。"
        "ユーザーの指示通りにロボットの指と手首を動かすため、各ステップの関節値をJSONで出力してください。\n"
        "■ 各関節の値の範囲:\n"
        "- thumb (親指): 0(伸ばす/開く) 〜 100(完全に握る)\n"
        "- index (人差し指): 0(伸ばす/開く) 〜 100(完全に握る)\n"
        "- middle (中指): 0(伸ばす/開く) 〜 100(完全に握る)\n"
        "- ring (薬指): 0(伸ばす/開く) 〜 100(完全に握る)\n"
        "- pinky (小指): 0(伸ばす/開く) 〜 100(完全に握る)\n"
        "- wrist (手首の回転): 45(左) 〜 90(正面) 〜 135(右)\n"
        "- duration_ms (そのポーズを保つミリ秒): 400 〜 1200\n"
        "■ 出力フォーマット（必ず以下のJSON形式のみを出力）:\n"
        '{"description": "動作の説明", "steps": [{"thumb": 100, "index": 0, "middle": 0, "ring": 100, "pinky": 100, "wrist": 90, "duration_ms": 800}]}'
    )

    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"指示: 「{inst}」"},
        ],
        "stream": False,
        "format": "json",
        "keep_alive": "15m",
        "options": {"temperature": 0.2, "num_predict": 320},
    }

    steps: list[dict[str, int]] = []
    description = inst
    used_ollama = False

    if ensure_ollama_running():
        try:
            req = urllib.request.Request(
                f"{OLLAMA_BASE_URL}/api/chat",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=60.0) as resp:
                resp_data = json.loads(resp.read().decode("utf-8"))
                content = resp_data.get("message", {}).get("content", "").strip()
                m = re.search(r"\{.*\}", content, re.DOTALL)
                parsed = json.loads(m.group(0) if m else content)
                description = str(parsed.get("description") or inst)
                raw_steps = parsed.get("steps") or []
                for s in raw_steps[:8]:
                    steps.append({
                        "thumb": max(0, min(100, int(s.get("thumb", 0)))),
                        "index": max(0, min(100, int(s.get("index", 0)))),
                        "middle": max(0, min(100, int(s.get("middle", 0)))),
                        "ring": max(0, min(100, int(s.get("ring", 0)))),
                        "pinky": max(0, min(100, int(s.get("pinky", 0)))),
                        "wrist": max(20, min(160, int(s.get("wrist", 90)))),
                        "duration_ms": max(250, min(2000, int(s.get("duration_ms", 650)))),
                    })
                if steps:
                    used_ollama = True
        except Exception as e:
            print(f"Ollama 指制御生成エラー: {e}")

    if not steps:
        # フォールバック（代表ジェスチャー）
        if "ピース" in inst or "チョキ" in inst:
            description = "ピースサイン（人差し指と中指を伸ばす）"
            steps = [{"thumb": 100, "index": 0, "middle": 0, "ring": 100, "pinky": 100, "wrist": 90, "duration_ms": 800}]
        elif "グッド" in inst or "親指" in inst:
            description = "サムズアップ（親指だけ伸ばす）"
            steps = [{"thumb": 0, "index": 100, "middle": 100, "ring": 100, "pinky": 100, "wrist": 90, "duration_ms": 800}]
        elif "数え" in inst or "1" in inst:
            description = "1・2・3と指でカウント"
            steps = [
                {"thumb": 100, "index": 0, "middle": 100, "ring": 100, "pinky": 100, "wrist": 90, "duration_ms": 650},
                {"thumb": 100, "index": 0, "middle": 0, "ring": 100, "pinky": 100, "wrist": 90, "duration_ms": 650},
                {"thumb": 100, "index": 0, "middle": 0, "ring": 0, "pinky": 100, "wrist": 90, "duration_ms": 650},
            ]
        elif "振" in inst or "バイバイ" in inst:
            description = "パーで手首を左右に振る（バイバイ）"
            steps = [
                {"thumb": 0, "index": 0, "middle": 0, "ring": 0, "pinky": 0, "wrist": 55, "duration_ms": 400},
                {"thumb": 0, "index": 0, "middle": 0, "ring": 0, "pinky": 0, "wrist": 125, "duration_ms": 400},
                {"thumb": 0, "index": 0, "middle": 0, "ring": 0, "pinky": 0, "wrist": 55, "duration_ms": 400},
                {"thumb": 0, "index": 0, "middle": 0, "ring": 0, "pinky": 0, "wrist": 90, "duration_ms": 400},
            ]
        else:
            description = "パーからグーへ動かす"
            steps = [
                {"thumb": 0, "index": 0, "middle": 0, "ring": 0, "pinky": 0, "wrist": 90, "duration_ms": 500},
                {"thumb": 100, "index": 100, "middle": 100, "ring": 100, "pinky": 100, "wrist": 90, "duration_ms": 500},
            ]

    csv_commands = [
        f"{s['thumb']},{s['index']},{s['middle']},{s['ring']},{s['pinky']},{s['wrist']}"
        for s in steps
    ]

    return {
        "instruction": inst,
        "description": description,
        "steps": steps,
        "csv_commands": csv_commands,
        "model": model_name if used_ollama else f"fallback ({model_name})",
        "used_ollama": used_ollama,
    }
