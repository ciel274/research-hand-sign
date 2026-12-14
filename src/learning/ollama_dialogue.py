"""
Ollama ローカルLLM を用いた双方向手話対話 & ロボットハンド動作生成モジュール:
1. ユーザーからの出力（カメラ手話認識テキスト or テキスト入力）を受け取る
2. ローカルLLM (Ollama: qwen2.5:14b 等) が会話履歴を踏まえて自然な返答を考える
3. その返答をもとに、uHand ロボットハンドの具体的な5本指曲げ率(0〜100%)＋手首角度(30〜150度)の
   動作ステップ列を生成する（指文字実演 / ジェスチャー実演 / 自動選択 の3モード対応）
"""
import json
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from typing import Any, Optional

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

KANA_TO_ROMAJI: dict[str, str] = {
    "あ": "a", "い": "i", "う": "u", "え": "e", "お": "o",
    "か": "ka", "き": "ki", "く": "ku", "け": "ke", "こ": "ko",
    "さ": "sa", "し": "si", "す": "su", "せ": "se", "そ": "so",
    "た": "ta", "ち": "ti", "つ": "tu", "て": "te", "と": "to",
    "な": "na", "に": "ni", "ぬ": "nu", "ね": "ne", "の": "no",
    "は": "ha", "ひ": "hi", "ふ": "hu", "へ": "he", "ほ": "ho",
    "ま": "ma", "み": "mi", "む": "mu", "め": "me", "も": "mo",
    "や": "ya", "ゆ": "yu", "よ": "yo",
    "ら": "ra", "り": "ri", "る": "ru", "れ": "re", "ろ": "ro",
    "わ": "wa", "を": "wo", "ん": "nn",
}
ROMAJI_TO_KANA_MAP: dict[str, str] = {v: k for k, v in KANA_TO_ROMAJI.items()}

DYNAMIC_SIGNS = {"no", "ri", "nn", "mo", "wo"}

# uhand_receiver.ino と完全一致する全46文字の実測5本指曲げ率 (%) {親指, 人差し指, 中指, 薬指, 小指}
SIGN_BEND_TABLE: dict[str, tuple[int, int, int, int, int]] = {
    "a":  (10, 100, 100, 100, 100),
    "e":  (65,  98, 100, 100, 100),
    "ha": (48,   6,   9, 100,  93),
    "he": (22, 100, 100, 100,   7),
    "hi": (29,   4, 100, 100, 100),
    "ho": (27,  12,  11,  10,   7),
    "hu": (20,   2, 100, 100, 100),
    "i":  (22, 100, 100, 100,   8),
    "ka": ( 8,   3,  32,  75,  80),
    "ke": (58,   7,   5,   4,   1),
    "ki": (31,   1, 100, 100,  11),
    "ko": ( 6,  31,  26,  24,  18),
    "ku": ( 4,  10,   8,   6,   6),
    "ma": (13,   5,   6,   5,  81),
    "me": ( 9,  73,   4,   7,   8),
    "mi": (42,   7,   7,   6,  71),
    "mo": ( 8,   5, 100, 100, 100),
    "mu": (14,   6, 100, 100, 100),
    "na": (14,   5,   7, 100, 100),
    "ne": (11,   4,   3,   2,   4),
    "ni": (48,   4,   9, 100,  87),
    "nn": (35,   7,  41,  72,  60),
    "no": (30,  10,  90,  95,  83),
    "nu": (12,  62,  96, 100,  97),
    "o":  (19,  91, 100, 100,  90),
    "ra": (25,   5,  11, 100, 100),
    "re": (15,   2, 100, 100, 100),
    "ri": (29,   3,   5, 100,  89),
    "ro": (27,  23,  75, 100, 100),
    "ru": (17,   4,   6, 100, 100),
    "sa": (32, 100, 100, 100, 100),
    "se": (34, 100,   3, 100, 100),
    "si": (10,   4,  13, 100, 100),
    "so": (38,   4,  93, 100, 100),
    "su": (18,   3,   4, 100, 100),
    "ta": ( 9, 100, 100, 100, 100),
    "te": (14,   6,   5,   2,   2),
    "ti": (43, 100, 100, 100,   9),
    "to": (33,   3,   2, 100, 100),
    "tu": (14,  99, 100,  13,   2),
    "u":  (27,   5,   6, 100, 100),
    "wa": (37,   5,   4,   7, 100),
    "wo": (12,  78,  91,  93,  80),
    "ya": (11, 100, 100, 100,   9),
    "yo": (40,   7,   9,   6,  10),
    "yu": (27,   4,   5,   5,  95),
}

# よく使う表現ジェスチャーのプリセット
GESTURE_PRESETS: dict[str, list[dict[str, Any]]] = {
    "open": [
        {"label": "パー (開く)", "thumb": 0, "index": 0, "middle": 0, "ring": 0, "pinky": 0, "wrist": 90, "duration_ms": 600},
    ],
    "fist": [
        {"label": "グー (握る)", "thumb": 100, "index": 100, "middle": 100, "ring": 100, "pinky": 100, "wrist": 90, "duration_ms": 600},
    ],
    "peace": [
        {"label": "ピース", "thumb": 100, "index": 0, "middle": 0, "ring": 100, "pinky": 100, "wrist": 90, "duration_ms": 1000},
    ],
    "thumbs_up": [
        {"label": "グッド (いいね)", "thumb": 0, "index": 100, "middle": 100, "ring": 100, "pinky": 100, "wrist": 90, "duration_ms": 1000},
    ],
    "wave": [
        {"label": "手を振る (左)", "thumb": 0, "index": 0, "middle": 0, "ring": 0, "pinky": 0, "wrist": 55, "duration_ms": 380},
        {"label": "手を振る (右)", "thumb": 0, "index": 0, "middle": 0, "ring": 0, "pinky": 0, "wrist": 125, "duration_ms": 380},
        {"label": "手を振る (左)", "thumb": 0, "index": 0, "middle": 0, "ring": 0, "pinky": 0, "wrist": 55, "duration_ms": 380},
        {"label": "手を振る (正面)", "thumb": 0, "index": 0, "middle": 0, "ring": 0, "pinky": 0, "wrist": 90, "duration_ms": 420},
    ],
    "count3": [
        {"label": "カウント: 1", "thumb": 100, "index": 0, "middle": 100, "ring": 100, "pinky": 100, "wrist": 90, "duration_ms": 650},
        {"label": "カウント: 2", "thumb": 100, "index": 0, "middle": 0, "ring": 100, "pinky": 100, "wrist": 90, "duration_ms": 650},
        {"label": "カウント: 3", "thumb": 100, "index": 0, "middle": 0, "ring": 0, "pinky": 100, "wrist": 90, "duration_ms": 750},
    ],
    "bow_thanks": [
        {"label": "ありがとう (お辞儀)", "thumb": 10, "index": 10, "middle": 10, "ring": 10, "pinky": 10, "wrist": 65, "duration_ms": 500},
        {"label": "ありがとう (正面)", "thumb": 10, "index": 10, "middle": 10, "ring": 10, "pinky": 10, "wrist": 110, "duration_ms": 500},
        {"label": "ありがとう (完了)", "thumb": 0, "index": 0, "middle": 0, "ring": 0, "pinky": 0, "wrist": 90, "duration_ms": 450},
    ],
}


# 直前の清音文字に対応する母音（長音「ー」を指文字で表現する用）
SEION_TO_VOWEL: dict[str, str] = {
    "あ": "あ", "か": "あ", "さ": "あ", "た": "あ", "な": "あ", "は": "あ", "ま": "あ", "や": "あ", "ら": "あ", "わ": "あ",
    "い": "い", "き": "い", "し": "い", "ち": "い", "に": "い", "ひ": "い", "み": "い", "り": "い",
    "う": "う", "く": "う", "す": "う", "つ": "う", "ぬ": "う", "ふ": "う", "む": "う", "ゆ": "う", "る": "う",
    "え": "え", "け": "え", "せ": "え", "て": "え", "ね": "え", "へ": "え", "め": "え", "れ": "え",
    "お": "お", "こ": "お", "そ": "お", "と": "お", "の": "お", "ほ": "お", "も": "お", "よ": "お", "ろ": "お", "を": "お",
}

# LLMが英単語や固有名詞を読み間違えやすい箇所の読み補正
READING_FIXUPS: list[tuple[str, str]] = [
    (r"(?i)\buhand\b", "ゆーはんど"),
    (r"うひゃん(?:ど|と)?", "ゆーはんど"),
    (r"うはん(?:ど|と)", "ゆーはんど"),
    (r"ゆはんど", "ゆーはんど"),
    (r"(?i)\bok\b", "おーけー"),
    (r"(?i)\bai\b", "えーあい"),
    (r"(?i)\bvla\b", "ぶいえるえー"),
    (r"(?i)\bllm\b", "えるえるえむ"),
]


def fix_japanese_reading(text: str, reply_jp: str = "") -> str:
    """英単語・固有名詞（uHand等）の誤読を正しいひらがな読みへ補正する。"""
    s = katakana_to_hiragana(text or "")
    for pat, rep in READING_FIXUPS:
        s = re.sub(pat, rep, s)
    # reply_jp に uHand が含まれるのに読みが崩れている場合の保険
    if re.search(r"(?i)uhand", reply_jp) and "ゆーはんど" not in s and "ゆうはんど" not in s:
        s = re.sub(r"[うゆ][ひふは][ゃゅょぁぃぅぇぉ]?ん[どと]?", "ゆーはんど", s)
    return s


def extract_sign_sequence(text: str, max_chars: int = 24) -> list[dict[str, Any]]:
    """
    任意のひらがな・カタカナ文から、五十音(46基本指文字)のステップ対象リストを作る。
    元の表示文字(濁点・小書き・長音含む)と、対応する清音指文字・ローマ字の両方を保持する。
    句読点やスペースは短い区切りポーズとして保持する。
    """
    hira = fix_japanese_reading(text)
    seq: list[dict[str, Any]] = []
    char_count = 0
    last_seion = ""
    for ch in hira:
        if char_count >= max_chars:
            break
        if ch in ("、", "。", "！", "？", "!", "?", " ", "　", "・"):
            if seq and not seq[-1].get("is_pause"):
                seq.append({"idx": len(seq), "display": ch, "sign": "", "romaji": "", "is_pause": True})
            continue
        if ch == "ー":
            vowel = SEION_TO_VOWEL.get(last_seion, "")
            romaji = KANA_TO_ROMAJI.get(vowel, "")
            if vowel and romaji in SIGN_BEND_TABLE:
                seq.append({
                    "idx": len(seq),
                    "display": "ー",
                    "sign": vowel,
                    "romaji": romaji,
                    "is_pause": False,
                })
                char_count += 1
            continue
        seion = ch.translate(DAKUTEN_TO_SEION)
        romaji = KANA_TO_ROMAJI.get(seion)
        if romaji and romaji in SIGN_BEND_TABLE:
            seq.append({
                "idx": len(seq),
                "display": ch,
                "sign": seion,
                "romaji": romaji,
                "is_pause": False,
            })
            last_seion = seion
            char_count += 1
    while seq and seq[-1].get("is_pause"):
        seq.pop()
    return seq


def build_sign_steps_from_hiragana(hira_str: str, max_chars: int = 24) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    ひらがな文章から、実測五十音パラメータ(SIGN_BEND_TABLE)に基づく
    ロボットハンド動作ステップ列と、字幕ハイライト用の文字リストを返す。
    """
    sign_chars = extract_sign_sequence(hira_str, max_chars=max_chars)
    if not sign_chars:
        sign_chars = extract_sign_sequence("よろしく", max_chars=max_chars)

    steps: list[dict[str, Any]] = []
    for item in sign_chars:
        idx = item["idx"]
        if item.get("is_pause"):
            steps.append({
                "label": "区切り",
                "display_char": item["display"],
                "sign_char": "",
                "romaji": "",
                "char_idx": idx,
                "thumb": 10, "index": 10, "middle": 10, "ring": 10, "pinky": 10,
                "wrist": 90, "duration_ms": 280,
            })
            continue

        disp = item["display"]
        ch = item["sign"]
        romaji = item["romaji"]
        b0, b1, b2, b3, b4 = SIGN_BEND_TABLE[romaji]
        disp_label = f"指文字「{disp}」" if disp == ch else f"指文字「{disp}」(→{ch})"

        if romaji in DYNAMIC_SIGNS:
            steps.append({
                "label": f"{disp_label} (動)",
                "display_char": disp,
                "sign_char": ch,
                "romaji": romaji,
                "char_idx": idx,
                "thumb": b0, "index": b1, "middle": b2, "ring": b3, "pinky": b4,
                "wrist": 65, "duration_ms": 270,
            })
            steps.append({
                "label": f"{disp_label} (動)",
                "display_char": disp,
                "sign_char": ch,
                "romaji": romaji,
                "char_idx": idx,
                "thumb": b0, "index": b1, "middle": b2, "ring": b3, "pinky": b4,
                "wrist": 115, "duration_ms": 290,
            })
            steps.append({
                "label": disp_label,
                "display_char": disp,
                "sign_char": ch,
                "romaji": romaji,
                "char_idx": idx,
                "thumb": b0, "index": b1, "middle": b2, "ring": b3, "pinky": b4,
                "wrist": 90, "duration_ms": 240,
            })
        else:
            steps.append({
                "label": disp_label,
                "display_char": disp,
                "sign_char": ch,
                "romaji": romaji,
                "char_idx": idx,
                "thumb": b0, "index": b1, "middle": b2, "ring": b3, "pinky": b4,
                "wrist": 90, "duration_ms": 600,
            })
    return steps, sign_chars


_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def is_ollama_alive(timeout: float = 1.2) -> bool:
    try:
        req = urllib.request.Request(f"{OLLAMA_BASE_URL}/api/tags", method="GET")
        with _NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
            return resp.status == 200
    except Exception:
        return False


def ensure_ollama_running() -> bool:
    """Ollama サーバーが起動しているか確認し、未起動ならバックグラウンドで起動を試みる。"""
    if is_ollama_alive(timeout=1.2):
        return True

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
            if is_ollama_alive(timeout=0.8):
                return True
    except Exception:
        pass
    return False


def list_ollama_models(auto_start: bool = False) -> list[str]:
    """ローカルの Ollama にインストールされているモデル名一覧を返す。"""
    ok = ensure_ollama_running() if auto_start else is_ollama_alive(timeout=1.0)
    if not ok:
        return []
    try:
        req = urllib.request.Request(f"{OLLAMA_BASE_URL}/api/tags", method="GET")
        with _NO_PROXY_OPENER.open(req, timeout=2.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
            return models
    except Exception:
        return []


def pick_best_text_model(preferred: str, models: list[str]) -> str:
    if not models:
        return preferred
    if preferred in models:
        return preferred
    # テキスト対話向けモデルを優先（moondreamのような画像専用小モデルを避ける）
    text_candidates = [
        m for m in models
        if any(k in m.lower() for k in ("qwen", "llama", "gemma", "mistral", "phi", "deepseek", "gpt"))
    ]
    return text_candidates[0] if text_candidates else models[0]


def katakana_to_hiragana(text: str) -> str:
    res = []
    for ch in text:
        code = ord(ch)
        if 0x30A1 <= code <= 0x30F6:
            res.append(chr(code - 0x60))
        else:
            res.append(ch)
    return "".join(res)


def normalize_to_sign_hiragana(text: str, max_chars: int = 24) -> str:
    """任意のひらがな・カタカナ文章を uHand が表現可能な46基本指文字（清音ひらがな）に変換する。"""
    hira = katakana_to_hiragana(text).translate(DAKUTEN_TO_SEION)
    valid = [ch for ch in hira if ch in KANA_TO_ROMAJI]
    if not valid:
        return "よろしく"
    return "".join(valid[:max_chars])


def hiragana_to_uhand_romaji(hira_str: str) -> str:
    """清音ひらがな列を uHand 送信用スペース区切りローマ字コマンド（例: 'yo ro si ku'）に変換する。"""
    romaji = [KANA_TO_ROMAJI[ch] for ch in hira_str if ch in KANA_TO_ROMAJI]
    return " ".join(romaji) if romaji else "yo ro si ku"


def _pattern_reply(clean_input: str) -> tuple[str, str, str, str]:
    """高速パターン返答（返り値: understood, reply_jp, reply_hiragana, gesture_key）"""
    if "ピース" in clean_input or "チョキ" in clean_input:
        return clean_input, "ピースするね！", "ぴーすするね", "peace"
    if "バイバイ" in clean_input or "さよ" in clean_input or "また" in clean_input:
        return "またね", "またね！バイバイ！", "またね、ばいばい", "wave"
    if "数え" in clean_input or "カウント" in clean_input:
        return clean_input, "いち、に、さんと数えるね！", "いち、に、さん", "count3"
    if "あり" in clean_input:
        return "ありがとう", "どういたしまして！", "どういたしまして", "thumbs_up"
    if "こん" in clean_input:
        return "こんにちは", "こんにちは！よろしくね！", "こんにちは、よろしくね", "wave"
    if "おは" in clean_input:
        return "おはよう", "おはようございます！", "おはようございます", "wave"
    if "すき" in clean_input:
        return "すき", "ありがとう！うれしいな！", "ありがとう、うれしいな", "thumbs_up"
    if "たす" in clean_input or "こま" in clean_input:
        return "たすけて", "だいじょうぶ？手伝うよ！", "だいじょうぶ、てつだうよ", "open"
    if "なま" in clean_input or "たれ" in clean_input:
        return "なまえ", "わたしはuHandです！", "わたしはゆーはんどです", "wave"
    if "けん" in clean_input or "元気" in clean_input or "げん" in clean_input:
        return "げんき？", "とってもげんきですよ！", "とってもげんきですよ", "thumbs_up"
    return clean_input, "わかりました！よろしくね！", "わかりました、よろしくね", "thumbs_up"


def _sanitize_steps(raw_steps: Any) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    if not isinstance(raw_steps, list):
        return steps
    for idx, s in enumerate(raw_steps[:8]):
        if not isinstance(s, dict):
            continue
        steps.append({
            "label": str(s.get("label") or f"ステップ{idx + 1}"),
            "thumb": max(0, min(100, int(s.get("thumb", 0)))),
            "index": max(0, min(100, int(s.get("index", 0)))),
            "middle": max(0, min(100, int(s.get("middle", 0)))),
            "ring": max(0, min(100, int(s.get("ring", 0)))),
            "pinky": max(0, min(100, int(s.get("pinky", 0)))),
            "wrist": max(20, min(160, int(s.get("wrist", 90)))),
            "duration_ms": max(250, min(1800, int(s.get("duration_ms", 650)))),
        })
    return steps


def generate_ollama_sign_reply(
    recognized_text: str,
    model_name: str = DEFAULT_OLLAMA_MODEL,
    reply_mode: str = "ollama",     # "ollama" (ローカルLLM) または "pattern" (パターン即答)
    motion_style: str = "sign",     # "sign" (五十音指文字で文章返答・標準) / "auto" / "gesture"
    history: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    """
    ユーザーが出力した手話認識文字 or テキストに対して、Ollama ローカルLLMが返答文を考え、
    その返答文を五十音(指文字)の定義済みパラメータ列（またはジェスチャー）に変換して返す。
    """
    t0 = time.time()
    clean_input = recognized_text.strip()
    if not clean_input:
        clean_input = "こんにちは"

    p_understood, p_reply_jp, p_reply_hira, p_gesture = _pattern_reply(clean_input)

    if reply_mode == "pattern":
        sign_hira = normalize_to_sign_hiragana(p_reply_hira, max_chars=24)
        uhand_romaji = hiragana_to_uhand_romaji(sign_hira)
        sign_chars: list[dict[str, Any]] = []
        if motion_style == "gesture":
            steps = list(GESTURE_PRESETS.get(p_gesture, GESTURE_PRESETS["thumbs_up"]))
            action_desc = f"ジェスチャー: {steps[0]['label']}"
            final_action_type = "gesture"
        elif motion_style == "sign":
            steps, sign_chars = build_sign_steps_from_hiragana(p_reply_hira, max_chars=24)
            action_desc = f"五十音指文字 ({len([c for c in sign_chars if not c.get('is_pause')])}文字): 『{p_reply_hira}』"
            final_action_type = "sign"
        else:
            if p_gesture in ("peace", "wave", "count3"):
                steps = list(GESTURE_PRESETS[p_gesture])
                action_desc = f"ジェスチャー: {steps[0]['label']}"
                final_action_type = "gesture"
            else:
                steps, sign_chars = build_sign_steps_from_hiragana(p_reply_hira, max_chars=24)
                action_desc = f"五十音指文字 ({len([c for c in sign_chars if not c.get('is_pause')])}文字): 『{p_reply_hira}』"
                final_action_type = "sign"

        return {
            "input_raw": clean_input,
            "understood": p_understood,
            "reply_jp": p_reply_jp,
            "reply_hiragana": sign_hira,
            "reply_reading": p_reply_hira,
            "sign_chars": sign_chars,
            "uhand_command": uhand_romaji,
            "action_type": final_action_type,
            "action_description": action_desc,
            "steps": steps,
            "csv_commands": [
                f"{s['thumb']},{s['index']},{s['middle']},{s['ring']},{s['pinky']},{s['wrist']}"
                for s in steps
            ],
            "model": "パターン即答",
            "used_ollama": False,
            "elapsed_sec": round(time.time() - t0, 2),
        }

    models = list_ollama_models(auto_start=True)
    model_name = pick_best_text_model(model_name, models)

    # モード別のシステムプロンプト構築
    if motion_style == "gesture":
        system_prompt = (
            "あなたは5本指ロボットハンド『uHand』の頭脳となるローカルLLMです。\n"
            "ユーザーからの入力（手話の指文字認識結果や会話文）を理解し、短く温かい日本語で返答すると同時に、"
            "その返答の気持ちや内容を表す5本指＋手首のロボット動作ステップ列を生成してください。\n"
            "※指文字には濁点がありません（例:『ありかとう』→『ありがとう』、『こん』→『こんにちは』）。文脈から補完してください。\n"
            "■ 各関節の数値ルール:\n"
            "  thumb(親指), index(人差し指), middle(中指), ring(薬指), pinky(小指): 0=完全に伸ばす(開く) 〜 100=完全に握る(曲げる)\n"
            "  wrist(手首): 45(左) 〜 90(正面) 〜 135(右)\n"
            "  duration_ms: 350〜900\n"
            "■ 必ず次のJSONのみを出力:\n"
            '{"understood": "理解した相手の発言", "reply_jp": "自然な短い返答", '
            '"reply_hiragana": "返答全文のひらがな読み", "action_description": "手の動きの説明", '
            '"steps": [{"label": "動作名", "thumb": 0, "index": 0, "middle": 0, "ring": 0, "pinky": 0, "wrist": 60, "duration_ms": 450}]}'
        )
        num_predict = 340
    elif motion_style == "sign":
        system_prompt = (
            "あなたは五十音の指文字で会話する手話ロボット『uHand（ゆーはんど）』の対話AIです。\n"
            "ユーザーからの入力（カメラの手話認識結果やテキスト）を理解し、自然な日本語1文（5〜18文字程度）で返答してください。\n"
            "ロボットハンドは返答文を五十音（ひらがな）の指文字で1文字ずつ表現します。\n"
            "※相手の入力が指文字のときは濁点が抜けていることがあります（例:『ありかとう』→『ありがとう』、『けんき』→『げんき』）。文脈から補完してください。\n"
            "※『uHand』の読みは必ず『ゆーはんど』としてください。その他の英字も必ず正しい日本語のひらがな読みにしてください。\n"
            "※reply_hiragana には reply_jp の全文をそのままひらがなにした読みを入れてください（漢字や英字は使わず、ひらがな・ー・句読点のみ）。\n"
            "■ 必ず次のJSONのみを出力:\n"
            '{"understood": "解釈した相手の言葉", "reply_jp": "字幕に表示する自然な日本語の返答(1文・5〜18文字)", '
            '"reply_hiragana": "reply_jpの全文ひらがな読み(例: わたしのなまえはゆーはんどです)"}'
        )
        num_predict = 220
    else:
        # auto: LLM自身が「五十音指文字で返答する」か「ジェスチャーで返答する」か判断
        system_prompt = (
            "あなたは5本指ロボットハンド『uHand』の頭脳となる対話＆動作AIです。\n"
            "ユーザーの入力（カメラ手話認識のひらがな列、または会話・動作指示）を理解し、"
            "自然な日本語1文（5〜18文字）の返答と、ロボットハンドの動かし方を決めてください。\n"
            "※指文字入力には濁点がないことがあります（例:『ありかとう』→『ありがとう』）。\n"
            "■ action_type の選び方:\n"
            '  - "sign"（基本はこちらを優先）: 言葉の文章を五十音指文字で1文字ずつ返答する。reply_hiragana に reply_jp の全文ひらがな読みを入れる（stepsは[]）。\n'
            '  - "gesture": 「ピースして」「数えて」「バイバイして」など明確なジェスチャー指示のときだけ使う。steps に 1〜5 ステップの5本指角度(0〜100)とwrist(45〜135)を入れる。\n'
            "■ 必ず次のJSONのみを出力:\n"
            '{"understood": "理解した言葉", "reply_jp": "字幕用の自然な日本語の返答", "reply_hiragana": "reply_jpの全文ひらがな読み", '
            '"action_type": "signまたはgesture", "action_description": "動きの説明", '
            '"steps": [{"label": "動き名", "thumb": 0, "index": 0, "middle": 0, "ring": 0, "pinky": 0, "wrist": 90, "duration_ms": 500}]}'
        )
        num_predict = 340

    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    if history:
        for h in history[-4:]:
            u_in = str(h.get("understood") or h.get("input_raw") or "").strip()
            a_out = str(h.get("reply_jp") or "").strip()
            if u_in and a_out:
                messages.append({"role": "user", "content": f"相手: 「{u_in}」"})
                messages.append({"role": "assistant", "content": a_out})
    messages.append({"role": "user", "content": f"相手の入力: 「{clean_input}」"})

    payload = {
        "model": model_name,
        "messages": messages,
        "stream": False,
        "format": "json",
        "keep_alive": "20m",
        "options": {
            "temperature": 0.3,
            "num_predict": num_predict,
        },
    }

    understood = p_understood
    reply_jp = p_reply_jp
    reply_hira_raw = p_reply_hira
    action_type = "sign"
    action_description = ""
    llm_steps: list[dict[str, Any]] = []
    used_ollama = False

    if ensure_ollama_running():
        try:
            req = urllib.request.Request(
                f"{OLLAMA_BASE_URL}/api/chat",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with _NO_PROXY_OPENER.open(req, timeout=60.0) as resp:
                resp_data = json.loads(resp.read().decode("utf-8"))
                content = resp_data.get("message", {}).get("content", "").strip()
                m = re.search(r"\{.*\}", content, re.DOTALL)
                parsed = json.loads(m.group(0) if m else content)
                understood = str(parsed.get("understood") or clean_input)
                reply_jp = str(parsed.get("reply_jp") or parsed.get("reply_hiragana") or "よろしくね")
                reply_hira_raw = str(parsed.get("reply_hiragana") or reply_jp)
                action_type = str(parsed.get("action_type") or ("gesture" if motion_style == "gesture" else "sign"))
                action_description = str(parsed.get("action_description") or "")
                llm_steps = _sanitize_steps(parsed.get("steps"))
                used_ollama = True
        except Exception as e:
            print(f"Ollama 呼び出しエラー ({model_name}): {e}")

    reply_hira_raw = fix_japanese_reading(reply_hira_raw, reply_jp=reply_jp)
    sign_hira = normalize_to_sign_hiragana(reply_hira_raw, max_chars=24)
    uhand_romaji = hiragana_to_uhand_romaji(sign_hira)
    sign_chars: list[dict[str, Any]] = []

    # 最終的なロボット動作ステップ列を決定
    if motion_style == "sign":
        final_action_type = "sign"
        steps, sign_chars = build_sign_steps_from_hiragana(reply_hira_raw, max_chars=24)
        char_len = len([c for c in sign_chars if not c.get("is_pause")])
        action_description = action_description or f"五十音指文字 ({char_len}文字): 『{reply_hira_raw}』"
    elif motion_style == "gesture":
        final_action_type = "gesture"
        steps = llm_steps if llm_steps else list(GESTURE_PRESETS.get(p_gesture, GESTURE_PRESETS["wave"]))
        action_description = action_description or f"ジェスチャー: {steps[0]['label']}"
    else:
        if action_type == "gesture" and llm_steps:
            final_action_type = "gesture"
            steps = llm_steps
            action_description = action_description or f"ジェスチャー: {steps[0]['label']}"
        else:
            final_action_type = "sign"
            steps, sign_chars = build_sign_steps_from_hiragana(reply_hira_raw, max_chars=24)
            char_len = len([c for c in sign_chars if not c.get("is_pause")])
            action_description = action_description or f"五十音指文字 ({char_len}文字): 『{reply_hira_raw}』"

    csv_commands = [
        f"{s['thumb']},{s['index']},{s['middle']},{s['ring']},{s['pinky']},{s['wrist']}"
        for s in steps
    ]

    return {
        "input_raw": clean_input,
        "understood": understood,
        "reply_jp": reply_jp,
        "reply_hiragana": sign_hira,
        "reply_reading": reply_hira_raw,
        "sign_chars": sign_chars,
        "uhand_command": uhand_romaji,
        "action_type": final_action_type,
        "action_description": action_description,
        "steps": steps,
        "csv_commands": csv_commands,
        "model": model_name if used_ollama else f"パターン補完 ({model_name}未応答)",
        "used_ollama": used_ollama,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def generate_ollama_finger_motion(
    instruction: str,
    model_name: str = DEFAULT_OLLAMA_MODEL,
) -> dict[str, Any]:
    """
    自然言語の指示（例：「ピースして」「1から3まで指で数えて」「バイバイと手を振って」）から、
    Ollama ローカルLLM が直接 uHand の5本指曲げ率と手首角度の動作ステップ列を生成する。
    """
    res = generate_ollama_sign_reply(
        recognized_text=instruction,
        model_name=model_name,
        reply_mode="ollama",
        motion_style="gesture",
    )
    return {
        "instruction": instruction,
        "description": res["action_description"] or res["reply_jp"],
        "reply_jp": res["reply_jp"],
        "steps": res["steps"],
        "csv_commands": res["csv_commands"],
        "model": res["model"],
        "used_ollama": res["used_ollama"],
        "elapsed_sec": res["elapsed_sec"],
    }
