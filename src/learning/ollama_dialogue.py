"""
Ollama ローカルLLM を用いた双方向手話対話 & ロボットハンド動作生成モジュール:
1. ユーザーからの出力（カメラ手話認識テキスト or テキスト入力）を受け取る
2. ローカルLLM (Ollama: qwen2.5:14b 等) が会話履歴を踏まえて自然な返答を考える
3. その返答をもとに、uHand ロボットハンドの具体的な5本指曲げ率(0〜100%)＋手首角度(30〜150度)の
   動作ステップ列を生成する（指文字実演 / ジェスチャー実演 / 自動選択 の3モード対応）
"""
import ast
import datetime
import json
import operator
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Optional

OLLAMA_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "auto"  # "auto" = 普段 qwen2.5:7b / 難しい質問だけ qwen2.5:14b へ自動切替
FAST_OLLAMA_MODEL = "qwen2.5:7b"
HEAVY_OLLAMA_MODEL = "qwen2.5:14b"

_HARD_TASK_KEYWORDS = (
    "なぜ", "どうして", "理由", "違い", "比較", "解説", "説明して", "詳しく",
    "相談", "悩んで", "アドバイス", "おすすめ", "どうやって", "方法", "仕組み",
    "意見", "メリット", "デメリット", "要約", "考えて", "研究", "論文",
)


def is_complex_prompt(text: str, motion_style: str = "sign", has_web_context: bool = False) -> bool:
    """難しい推論・相談・比較・複雑なジェスチャー設計が必要かを軽量ルールで判定する。"""
    s = text.strip()
    if motion_style == "gesture":
        return True
    # 外部APIが既に明確な事実（天気・住所・計算など）を返している単純質問は 7B で十分高速＆正確
    if has_web_context and len(s) <= 28 and not any(k in s for k in ("なぜ", "理由", "違い", "比較", "詳しく")):
        return False
    if len(s) >= 30:
        return True
    return any(k in s for k in _HARD_TASK_KEYWORDS)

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

# LLMが英単語や固有名詞を読み間違えやすい箇所の読み補正（日本語と英字の隣接でもマッチするよう ASCII 境界を使用）
READING_FIXUPS: list[tuple[str, str]] = [
    (r"(?i)(?<![A-Za-z])uhand(?![A-Za-z])", "ゆーはんど"),
    (r"うひゃん(?:ど|と)?", "ゆーはんど"),
    (r"うはん(?:ど|と)", "ゆーはんど"),
    (r"ゆはんど", "ゆーはんど"),
    (r"あさいだいがく", "あじあだいがく"),
    (r"(?i)(?<![A-Za-z])ok(?![A-Za-z])", "おーけー"),
    (r"(?i)(?<![A-Za-z])ai(?![A-Za-z])", "えーあい"),
    (r"(?i)(?<![A-Za-z])vla(?![A-Za-z])", "ぶいえるえー"),
    (r"(?i)(?<![A-Za-z])llm(?![A-Za-z])", "えるえるえむ"),
]


_KAKASI_INSTANCE: Any = None


def _get_kakasi() -> Any:
    global _KAKASI_INSTANCE
    if _KAKASI_INSTANCE is None:
        try:
            import pykakasi
            _KAKASI_INSTANCE = pykakasi.kakasi()
        except Exception:
            _KAKASI_INSTANCE = False
    return _KAKASI_INSTANCE or None


def _int_to_japanese_hiragana(n: int) -> str:
    """0〜99999 程度の整数を自然なひらがな読みへ変換する（指文字字幕用）。"""
    if n < 0:
        return "まいなす" + _int_to_japanese_hiragana(-n)
    if n == 0:
        return "ぜろ"
    digits = ["", "いち", "に", "さん", "よん", "ご", "ろく", "なな", "はち", "きゅう"]
    out = []
    if n >= 10000:
        man, n = divmod(n, 10000)
        out.append((_int_to_japanese_hiragana(man) if man > 1 else "いち") + "まん")
    if n >= 1000:
        sen, n = divmod(n, 1000)
        if sen == 1:
            out.append("せん")
        elif sen == 3:
            out.append("さんぜん")
        elif sen == 8:
            out.append("はっせん")
        else:
            out.append(digits[sen] + "せん")
    if n >= 100:
        hyaku, n = divmod(n, 100)
        if hyaku == 1:
            out.append("ひゃく")
        elif hyaku == 3:
            out.append("さんびゃく")
        elif hyaku == 6:
            out.append("ろっぴゃく")
        elif hyaku == 8:
            out.append("はっぴゃく")
        else:
            out.append(digits[hyaku] + "ひゃく")
    if n >= 10:
        ju, n = divmod(n, 10)
        out.append(("" if ju == 1 else digits[ju]) + "じゅう")
    if n > 0:
        out.append(digits[n])
    return "".join(out)


def japanese_text_to_hiragana(text: str) -> str:
    """漢字・カタカナ・数字・uHand等を決定的に正確な日本語ひらがなへ変換する（LLM誤読・外国文字混入を根絶）。"""
    s = str(text or "").strip()
    if not s:
        return ""
    for pat, rep in READING_FIXUPS:
        s = re.sub(pat, rep, s)
    # 記号・単位の事前変換
    s = s.replace("%", "ぱーせんと").replace("％", "ぱーせんと").replace("℃", "ど")
    # 小数・整数をひらがなへ
    def _num_repl(m: re.Match) -> str:
        raw = m.group(0).replace(",", "")
        if "." in raw:
            a, b = raw.split(".", 1)
            dmap = {"0": "ぜろ", "1": "いち", "2": "に", "3": "さん", "4": "よん", "5": "ご", "6": "ろく", "7": "なな", "8": "はち", "9": "きゅう"}
            return _int_to_japanese_hiragana(int(a)) + "てん" + "".join(dmap.get(c, "") for c in b[:2])
        try:
            return _int_to_japanese_hiragana(int(raw))
        except Exception:
            return raw

    s = re.sub(r"\d[\d,]*(?:\.\d+)?", _num_repl, s)

    kks = _get_kakasi()
    if kks is not None:
        try:
            s = "".join(item.get("hira", "") for item in kks.convert(s))
        except Exception:
            pass
    s = katakana_to_hiragana(s)
    # ひらがな・長音・句読点以外の不要文字（タイ文字・漢字・英字など）を安全に除去
    s = re.sub(r"[^ぁ-んー、。！？!? ・]", "", s)
    return s


def fix_japanese_reading(text: str, reply_jp: str = "") -> str:
    """reply_jp があれば pykakasi で正確なひらがな読みを生成し、英単語・固有名詞の誤読も補正する。"""
    if reply_jp and reply_jp.strip():
        det = japanese_text_to_hiragana(reply_jp)
        if len(re.sub(r"[^ぁ-ん]", "", det)) >= 2:
            return det
    s = japanese_text_to_hiragana(text or "")
    if re.search(r"(?i)uhand", reply_jp) and "ゆーはんど" not in s and "ゆうはんど" not in s:
        s = re.sub(r"[うゆ][ひふは][ゃゅょぁぃぅぇぉ]?ん[どと]?", "ゆーはんど", s)
    return s


def extract_sign_sequence(text: str, max_chars: int = 36) -> list[dict[str, Any]]:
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


def build_sign_steps_from_hiragana(hira_str: str, max_chars: int = 36) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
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

# 普通の挨拶・雑談・ジェスチャー指示にはネット検索を走らせないための除外語
_CHITCHAT_PATTERNS = (
    "こんにちは", "こんは", "おはよう", "こんばんは", "ありがとう", "ありかとう",
    "またね", "ばいばい", "バイバイ", "さようなら", "げんき", "元気",
    "おなまえ", "なまえ", "名前", "ピース", "数えて", "カウント", "たすけて",
)
_SEARCH_TRIGGERS = (
    "どこ", "住所", "場所", "なに", "何", "だれ", "誰", "いつ", "とは", "教えて",
    "大学", "駅", "県", "市", "区", "国", "首都", "高さ", "人口", "意味", "誰が",
    "天気", "てんき", "気温", "きおん", "雨", "あめ", "晴れ", "曇り", "ニュース", "にゅーす", "郵便番号",
    "地震", "じしん", "震度", "しんど", "揺れ",
    "祝日", "しゅくじつ", "祭日", "連休",
    "ドル", "ユーロ", "ポンド", "為替", "かわせ", "レート", "円安", "円高",
    "英語で", "えいごで", "翻訳", "ほんやく", "日本語で",
    "計算", "割引", "引き", "オフ",
)

# P2P地震情報 API の震度スケール -> 日本語表記
_QUAKE_SCALE_JA: dict[int, str] = {
    10: "震度1", 20: "震度2", 30: "震度3", 40: "震度4",
    45: "震度5弱", 50: "震度5強", 55: "震度6弱", 60: "震度6強", 70: "震度7",
}

_SAFE_BIN_OPS: dict[Any, Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def _safe_eval_math_expr(expr: str) -> Optional[float]:
    """AST による安全な四則演算評価（eval 不使用）。"""
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return None

    def _eval(node: Any) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            v = _eval(node.operand)
            return v if isinstance(node.op, ast.UAdd) else -v
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BIN_OPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Div) and abs(right) < 1e-12:
                raise ZeroDivisionError()
            return float(_SAFE_BIN_OPS[type(node.op)](left, right))
        raise ValueError("Unsupported AST node")

    try:
        return _eval(tree)
    except Exception:
        return None


def _try_local_calculation(question: str) -> tuple[str, str]:
    """四則演算やパーセント割引（例: '1280×15は？', '3200円の10%引き'）を正確に計算する。"""
    s = question.translate(str.maketrans("０１２３４５６７８９＋－×÷＊／％（）", "0123456789+-*/*/%()"))
    s = s.replace("x", "*").replace("X", "*").replace(",", "")

    # 割引パターン (例: 3200円の10%引き / 3200円の2割引)
    m_disc = re.search(r"(\d+(?:\.\d+)?)\s*円?\s*の\s*(\d+(?:\.\d+)?)\s*(%|パーセント|割)\s*(引き|オフ|引)", s)
    if m_disc:
        base = float(m_disc.group(1))
        rate = float(m_disc.group(2))
        unit = m_disc.group(3)
        pct = rate * 10.0 if unit == "割" else rate
        ans = base * (1.0 - pct / 100.0)
        ans_str = f"{int(round(ans))}" if abs(ans - round(ans)) < 1e-6 else f"{ans:.2f}"
        return f"計算結果: {int(base) if base.is_integer() else base}の{rate}{unit}引きは {ans_str} です。", "ローカル計算"

    # 一般的な四則演算 (最低1つの演算子と2つの数値を含む)
    m_expr = re.search(r"(\(?\s*\d+(?:\.\d+)?(?:\s*[+\-*/]\s*\(?\s*\d+(?:\.\d+)?\s*\)?)+\s*)", s)
    if m_expr:
        expr = m_expr.group(1).strip()
        if any(op in expr for op in ("+", "-", "*", "/")):
            val = _safe_eval_math_expr(expr)
            if val is not None:
                val_str = f"{int(round(val))}" if abs(val - round(val)) < 1e-6 else f"{val:.4g}"
                return f"計算結果: {expr} = {val_str}", "ローカル計算"
    return "", ""

# WMO 天気コード -> 日本語
_WMO_WEATHER_JA: dict[int, str] = {
    0: "快晴", 1: "おおむね晴れ", 2: "晴れ時々くもり", 3: "くもり",
    45: "霧", 48: "霧",
    51: "弱い霧雨", 53: "霧雨", 55: "強い霧雨",
    61: "弱い雨", 63: "雨", 65: "強い雨",
    71: "弱い雪", 73: "雪", 75: "大雪",
    80: "にわか雨", 81: "雨", 82: "激しい雨",
    95: "雷雨", 96: "雷雨", 99: "激しい雷雨",
}

# 日本の主要地名 -> (表示名, 緯度, 経度)
_JP_CITY_COORDS: dict[str, tuple[str, float, float]] = {
    "武蔵野": ("東京都武蔵野市", 35.7178, 139.5661),
    "武蔵境": ("武蔵境（武蔵野市）", 35.7021, 139.5435),
    "亜細亜": ("亜細亜大学（武蔵野市）", 35.7082, 139.5389),
    "東京": ("東京", 35.6895, 139.6917),
    "新宿": ("東京・新宿", 35.6938, 139.7034),
    "渋谷": ("東京・渋谷", 35.6580, 139.7016),
    "横浜": ("横浜", 35.4437, 139.6380),
    "千葉": ("千葉", 35.6074, 140.1065),
    "埼玉": ("さいたま", 35.8617, 139.6455),
    "大阪": ("大阪", 34.6937, 135.5023),
    "京都": ("京都", 35.0116, 135.7681),
    "神戸": ("神戸", 34.6901, 135.1955),
    "名古屋": ("名古屋", 35.1815, 136.9066),
    "札幌": ("札幌", 43.0618, 141.3545),
    "仙台": ("仙台", 38.2682, 140.8694),
    "広島": ("広島", 34.3853, 132.4553),
    "福岡": ("福岡", 33.5902, 130.4017),
    "沖縄": ("那覇", 26.2124, 127.6809),
    "那覇": ("那覇", 26.2124, 127.6809),
}


def _needs_web_search(text: str) -> bool:
    s = text.strip()
    if len(s) < 2:
        return False
    if re.search(r"\d{3}-?\d{4}", s):
        return True
    if re.search(r"[\d０-９]\s*[+\-*/＋－×÷]\s*[\d０-９]", s):
        return True
    if any(k in s for k in ("英語で", "えいごで", "翻訳", "ほんやく", "日本語で")):
        return True
    if any(p in s for p in _CHITCHAT_PATTERNS):
        return False
    return any(t in s for t in _SEARCH_TRIGGERS)


def _extract_search_query(text: str) -> str:
    """質問文から検索用の中心キーワードを抽出する（例: '亜細亜大学はどこにありますか？' -> '亜細亜大学'）。"""
    q = text.strip()
    q = re.sub(r"[？?！!。、\s]+$", "", q)
    q = re.sub(
        r"(は|って|の)?(どこにありますか|どこにあるのか教えて欲しい|どこにあるのか教えて|どこにある|どこですか|どこ|の住所は|の場所は|の場所を知りたい|とは何ですか|って何ですか|って何|とは|について教えて|を教えて|って誰ですか|は誰ですか|ですか|ますか)$",
        "",
        q,
    ).strip()
    return q or text.strip()


def fetch_web_search_context(question: str, timeout: float = 4.0) -> tuple[str, str]:
    """
    無料の外部API（Open-Meteo天気 / NHKニュースRSS / ZipCloud郵便番号 / Wikipedia日本語版 / DuckDuckGo）
    から質問に応じた事実情報を自動取得する。APIキー不要・オフライン時は静かに空文字を返す。
    Returns:
        (summary_text, source_label)
    """
    if not _needs_web_search(question):
        return "", ""

    headers = {"User-Agent": "uHand-Sign-Research/1.0 (local-assistant)"}

    def _http_get_text(url: str, params: Optional[dict[str, Any]] = None) -> Optional[str]:
        try:
            import requests
            r = requests.get(url, params=params, headers=headers, timeout=timeout)
            return r.text if r.status_code == 200 else None
        except ImportError:
            full_url = f"{url}?{urllib.parse.urlencode(params)}" if params else url
            req = urllib.request.Request(full_url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read().decode("utf-8", errors="ignore")

    def _http_get_json(url: str, params: Optional[dict[str, Any]] = None) -> Any:
        txt = _http_get_text(url, params=params)
        return json.loads(txt) if txt else None

    # 0. ローカル算数・割引計算 (0ms・完全正確)
    calc_txt, calc_src = _try_local_calculation(question)
    if calc_txt:
        return calc_txt, calc_src

    # 1. 地震・防災情報 (P2P地震情報 API・無料)
    if any(k in question for k in ("地震", "じしん", "震度", "しんど", "揺れ")):
        try:
            qdata = _http_get_json("https://api.p2pquake.net/v2/history", params={"codes": 551, "limit": 1})
            if isinstance(qdata, list) and qdata:
                eq = qdata[0].get("earthquake") or {}
                hypo = eq.get("hypocenter") or {}
                place = str(hypo.get("name") or "不明な地域")
                mag = hypo.get("magnitude", -1)
                scale = _QUAKE_SCALE_JA.get(int(eq.get("maxScale", -1)), "不明")
                t_str = str(eq.get("time") or "")
                mag_txt = f"マグニチュード{mag}" if isinstance(mag, (int, float)) and mag > 0 else ""
                summary = f"最新の地震情報: {t_str}ごろ、震源地は「{place}」、最大{scale}（{mag_txt}）です。"
                return summary, "P2P地震情報"
        except Exception as e:
            print(f"P2P地震情報取得スキップ: {e}")

    # 2. 日本の祝日 (Holidays JP API・無料)
    if any(k in question for k in ("祝日", "しゅくじつ", "祭日", "連休")):
        try:
            hdata = _http_get_json("https://holidays-jp.github.io/api/v1/date.json")
            if isinstance(hdata, dict) and hdata:
                today_iso = datetime.date.today().isoformat()
                today_name = hdata.get(today_iso)
                upcoming = sorted((d, n) for d, n in hdata.items() if d >= today_iso)
                parts = []
                if today_name:
                    parts.append(f"今日({today_iso})は祝日「{today_name}」です。")
                else:
                    parts.append(f"今日({today_iso})は祝日ではありません。")
                if upcoming:
                    nd, nn = upcoming[0] if not today_name else (upcoming[1] if len(upcoming) > 1 else upcoming[0])
                    parts.append(f"次の祝日は {nd} の「{nn}」です。")
                return "".join(parts), "Holidays JP"
        except Exception as e:
            print(f"祝日API取得スキップ: {e}")

    # 3. 為替レート (ExchangeRate Open API・無料)
    if any(k in question for k in ("ドル", "ユーロ", "ポンド", "為替", "かわせ", "レート", "円安", "円高")):
        try:
            cur_code, cur_ja = ("USD", "1ドル")
            if "ユーロ" in question:
                cur_code, cur_ja = ("EUR", "1ユーロ")
            elif "ポンド" in question:
                cur_code, cur_ja = ("GBP", "1ポンド")
            fx = _http_get_json(f"https://open.er-api.com/v6/latest/{cur_code}")
            if fx and fx.get("rates") and "JPY" in fx["rates"]:
                jpy = float(fx["rates"]["JPY"])
                return f"最新の為替レート: {cur_ja} は約 {jpy:.2f} 円です。", f"ExchangeRate({cur_code}/JPY)"
        except Exception as e:
            print(f"為替API取得スキップ: {e}")

    # 4. 英語⇔日本語 翻訳 (MyMemory 無料API)
    if any(k in question for k in ("英語で", "えいごで", "翻訳", "ほんやく", "日本語で")):
        try:
            to_ja = "日本語で" in question
            langpair = "en|ja" if to_ja else "ja|en"
            # 「〇〇」または「〇〇を英語で〜」から対象語を抽出
            m_q = re.search(r"[「『\"'](.+?)[」』\"']", question)
            if m_q:
                target_phrase = m_q.group(1).strip()
            else:
                target_phrase = re.sub(
                    r"(を|は|って)?(英語で|えいごで|日本語で|翻訳して|翻訳|ほんやく).*",
                    "",
                    question,
                ).strip()
            if target_phrase:
                tdata = _http_get_json(
                    "https://api.mymemory.translated.net/get",
                    params={"q": target_phrase, "langpair": langpair},
                )
                translated = str(((tdata or {}).get("responseData") or {}).get("translatedText") or "").strip()
                if translated:
                    dir_lbl = "日本語訳" if to_ja else "英語訳"
                    return f"「{target_phrase}」の{dir_lbl}は「{translated}」です。", "MyMemory翻訳"
        except Exception as e:
            print(f"翻訳API取得スキップ: {e}")

    # 5. 天気・気温 (Open-Meteo 無料API・APIキー不要)
    if any(k in question for k in ("天気", "てんき", "気温", "きおん", "雨", "あめ", "晴れ", "曇り")):
        try:
            city_name, lat, lon = ("東京（武蔵野）", 35.7021, 139.5435)
            for key, info in _JP_CITY_COORDS.items():
                if key in question:
                    city_name, lat, lon = info
                    break
            else:
                # 登録外の都市名があれば Open-Meteo Geocoding で座標解決
                m_city = re.search(r"([一-龥ぁ-んァ-ヶA-Za-z]{2,8}?)(?:の|で|は)?(?:今日|きょう|明日|あした)?の?(?:天気|てんき|気温)", question)
                if m_city:
                    cand = m_city.group(1)
                    if cand not in ("今日", "きょう", "明日", "あした", "いま", "今", "ここ"):
                        gdata = _http_get_json(
                            "https://geocoding-api.open-meteo.com/v1/search",
                            params={"name": cand, "count": 1, "language": "ja", "format": "json"},
                        )
                        if gdata and gdata.get("results"):
                            r0 = gdata["results"][0]
                            city_name = str(r0.get("name") or cand)
                            lat = float(r0["latitude"])
                            lon = float(r0["longitude"])

            wdata = _http_get_json(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "current": "temperature_2m,weather_code",
                    "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                    "timezone": "Asia/Tokyo",
                    "forecast_days": 2,
                },
            )
            if wdata and "current" in wdata:
                day_idx = 1 if ("明日" in question or "あした" in question) else 0
                day_label = "明日" if day_idx == 1 else "今日"
                cur = wdata["current"]
                daily = wdata.get("daily", {})
                w_code = int((daily.get("weather_code") or [cur.get("weather_code", 0)])[day_idx])
                w_ja = _WMO_WEATHER_JA.get(w_code, "晴れ")
                t_now = round(float(cur.get("temperature_2m", 0.0)))
                t_max = round(float((daily.get("temperature_2m_max") or [t_now])[day_idx]))
                t_min = round(float((daily.get("temperature_2m_min") or [t_now])[day_idx]))
                pop = int((daily.get("precipitation_probability_max") or [0])[day_idx] or 0)
                summary = (
                    f"{city_name}の{day_label}の天気は「{w_ja}」、"
                    f"現在気温{t_now}度（最高{t_max}度・最低{t_min}度）、降水確率は{pop}%です。"
                )
                return summary, f"Open-Meteo: {city_name}"
        except Exception as e:
            print(f"Open-Meteo 天気取得スキップ: {e}")

    # 2. 最新ニュース (NHK公式RSS・無料)
    if any(k in question for k in ("ニュース", "にゅーす")):
        try:
            import xml.etree.ElementTree as ET
            xml_txt = _http_get_text("https://www.nhk.or.jp/rss/news/cat0.xml")
            if xml_txt:
                root = ET.fromstring(xml_txt)
                titles = [
                    (item.findtext("title") or "").strip()
                    for item in root.findall(".//item")[:3]
                ]
                titles = [t for t in titles if t]
                if titles:
                    return "最新のNHKニュース: " + " / ".join(titles), "NHKニュースRSS"
        except Exception as e:
            print(f"NHKニュース取得スキップ: {e}")

    # 3. 郵便番号検索 (ZipCloud 無料API)
    m_zip = re.search(r"(\d{3})-?(\d{4})", question)
    if m_zip:
        try:
            zipcode = m_zip.group(1) + m_zip.group(2)
            zdata = _http_get_json("https://zipcloud.ibsnet.co.jp/api/search", params={"zipcode": zipcode})
            if zdata and zdata.get("results"):
                r0 = zdata["results"][0]
                addr = f"{r0.get('address1','')}{r0.get('address2','')}{r0.get('address3','')}"
                kana = f"{r0.get('kana1','')}{r0.get('kana2','')}{r0.get('kana3','')}"
                return f"郵便番号 {zipcode} の住所は「{addr}」（読み: {kana}）です。", f"ZipCloud: {zipcode}"
        except Exception:
            pass

    query = _extract_search_query(question)

    # 4. Wikipedia 日本語版 OpenSearch -> REST Summary
    try:
        data = _http_get_json(
            "https://ja.wikipedia.org/w/api.php",
            params={"action": "opensearch", "format": "json", "limit": 1, "search": query},
        )
        titles = data[1] if isinstance(data, list) and len(data) > 1 else []
        if titles:
            title = str(titles[0])
            sum_url = "https://ja.wikipedia.org/api/rest_v1/page/summary/" + urllib.parse.quote(title)
            sdata = _http_get_json(sum_url)
            extract = str((sdata or {}).get("extract") or "").strip()
            if extract:
                return extract[:280], f"Wikipedia: {title}"
    except Exception as e:
        print(f"Wikipedia 検索スキップ: {e}")

    # 9. 施設・地名の住所補完 (OpenStreetMap Nominatim 無料API)
    if any(k in question for k in ("どこ", "住所", "場所", "駅", "大学")):
        try:
            ndata = _http_get_json(
                "https://nominatim.openstreetmap.org/search",
                params={"q": query, "format": "json", "limit": 1, "accept-language": "ja"},
            )
            if isinstance(ndata, list) and ndata:
                disp_name = str(ndata[0].get("display_name") or "").strip()
                if disp_name:
                    return f"「{query}」の所在地（地図データ）: {disp_name}", f"OpenStreetMap: {query}"
        except Exception:
            pass

    # 10. DuckDuckGo Instant Answer API フォールバック
    try:
        ddata = _http_get_json(
            "https://api.duckduckgo.com/",
            params={"format": "json", "no_html": 1, "skip_disambig": 1, "q": query},
        )
        abstract = str((ddata or {}).get("AbstractText") or "").strip()
        if abstract:
            return abstract[:280], f"DuckDuckGo: {query}"
    except Exception:
        pass

    return "", ""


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
        return FAST_OLLAMA_MODEL if preferred == "auto" else preferred
    if preferred == "auto":
        if FAST_OLLAMA_MODEL in models:
            return FAST_OLLAMA_MODEL
        if HEAVY_OLLAMA_MODEL in models:
            return HEAVY_OLLAMA_MODEL
    elif preferred in models:
        return preferred
    # テキスト対話向けモデルを優先（moondreamのような画像専用小モデルを避ける）
    text_candidates = [
        m for m in models
        if any(k in m.lower() for k in ("qwen", "llama", "gemma", "mistral", "phi", "deepseek", "gpt"))
    ]
    return text_candidates[0] if text_candidates else models[0]


def route_ollama_model(
    preferred: str,
    models: list[str],
    user_text: str,
    motion_style: str = "sign",
    has_web_context: bool = False,
) -> tuple[str, str, str]:
    """
    モデル自動ルーティング:
      preferred == 'auto' のとき、通常は qwen2.5:7b（keep_alive=20m）、
      難しいタスクのみ qwen2.5:14b（keep_alive=3m）へ自動切替する。
    Returns:
      (selected_model, keep_alive, route_reason)
    """
    if preferred == "auto" or preferred == FAST_OLLAMA_MODEL:
        complex_flag = is_complex_prompt(user_text, motion_style=motion_style, has_web_context=has_web_context)
        if preferred == "auto" and complex_flag and HEAVY_OLLAMA_MODEL in models:
            return HEAVY_OLLAMA_MODEL, "3m", "高度推論(14B自動選択)"
        if FAST_OLLAMA_MODEL in models:
            return FAST_OLLAMA_MODEL, "20m", "高速(7B)"
        if HEAVY_OLLAMA_MODEL in models:
            return HEAVY_OLLAMA_MODEL, "10m", "14B(7B未導入)"
    chosen = pick_best_text_model(preferred, models)
    ka = "3m" if "14b" in chosen.lower() else "20m"
    return chosen, ka, "固定指定"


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

    # 場所・固有名詞などの調べ物質問なら自動でネット検索（Web RAG）を実行
    web_context, web_source = fetch_web_search_context(clean_input)

    models = list_ollama_models(auto_start=True)
    model_name, keep_alive_val, route_reason = route_ollama_model(
        preferred=model_name,
        models=models,
        user_text=clean_input,
        motion_style=motion_style,
        has_web_context=bool(web_context),
    )

    now = datetime.datetime.now()
    weekdays = ["月", "火", "水", "木", "金", "土", "日"]
    now_str = f"{now.year}年{now.month}月{now.day}日({weekdays[now.weekday()]}) {now.hour}時{now.minute:02d}分"

    # モード別のシステムプロンプト構築
    common_rules = (
        f"あなたは5本指ロボットハンド『uHand（ゆーはんど）』の対話AIです。現在の日時は {now_str} です。\n"
        "■ 役割と出力先:\n"
        "  あなたの返答は、画面の字幕・音声読み上げ（VOICEVOX等）・uHandの指文字/手話動作の3つで同時にユーザーへ伝わります。\n"
        "■ 入力の理解ルール:\n"
        "  1. カメラの指文字認識結果には濁点・半濁点・小書きが抜けたり、1〜2文字の誤認識が混ざることがあります\n"
        "     （例:『ありかとう』→『ありがとう』、『けんき』→『げんき』、『あしあたいかく』→『亜細亜大学』）。\n"
        "     文脈から自然な日本語へ補完して understood に入れてください。\n"
        "■ 返答文 (reply_jp) のルール:\n"
        "  1. 単語だけのぶっきらぼうな返答は禁止です。必ず主語や結びを含む丁寧な完全な1文（です・ます調）にしてください。\n"
        "     良い例: 「住所は東京都武蔵野市境です。」「今日の天気は雨で、気温は6度です。」「答えは2880円です。」\n"
        "     悪い例: 「武蔵野市境」「雨、6度」「2880」\n"
        "  2. 指文字で1文字ずつ実演するため、長すぎず簡潔な 12〜32文字程度の1文 に収めてください。\n"
        "  3. 絵文字・記号の羅列・箇条書き・URL・英語の多用は避け、音声で聞いても自然な日本語にしてください。\n"
        "  4. ユーザー入力に【外部API検索結果】が付いている場合は、必ずその事実（住所・気温・震源・祝日・計算結果・為替等）を最優先で正確に使い、推測を混ぜないでください。\n"
        "  5. 外部API検索結果がなく確証を持てない住所や最新事実については、絶対に作り話をせず「詳しい情報はわかりませんでした。」と正直に答えてください。\n"
        "  6. 日時・曜日を聞かれた場合は、冒頭の現在の日時を正確に答えてください。\n"
    )

    if motion_style == "gesture":
        system_prompt = (
            common_rules
            + "■ ジェスチャー出力 (steps) のルール:\n"
            "  返答の気持ちや内容を表す5本指＋手首のロボット動作ステップ列（1〜5ステップ）を生成してください。\n"
            "  - thumb(親指), index(人差し指), middle(中指), ring(薬指), pinky(小指): 0=完全に伸ばす(開く) 〜 100=完全に握る(曲げる)\n"
            "  - wrist(手首): 45(左) 〜 90(正面) 〜 135(右)\n"
            "  - duration_ms: 350〜900\n"
            "■ 必ず次のJSONのみを出力:\n"
            '{"understood": "補完した相手の言葉", "reply_jp": "丁寧な日本語1文", "action_description": "手の動きの説明", '
            '"steps": [{"label": "動作名", "thumb": 0, "index": 0, "middle": 0, "ring": 0, "pinky": 0, "wrist": 60, "duration_ms": 450}]}'
        )
        num_predict = 320
    elif motion_style == "sign":
        system_prompt = (
            common_rules
            + "■ 応答の例:\n"
            '  入力: 「ありがとう」 -> {"understood": "ありがとう", "reply_jp": "どういたしまして、またお話ししましょう。"}\n'
            '  入力: 「亜細亜大学の住所は？」+ 検索結果 -> {"understood": "亜細亜大学の住所は？", "reply_jp": "亜細亜大学の住所は東京都武蔵野市境です。"}\n'
            '  入力: 「武蔵野の天気は？」+ 検索結果 -> {"understood": "武蔵野の天気は？", "reply_jp": "今日の武蔵野は雨で、気温は6度です。"}\n'
            '  入力: 「3200円の10%引きは？」+ 計算結果 -> {"understood": "3200円の10%引きは？", "reply_jp": "計算結果は2880円です。"}\n'
            "■ 必ず次のJSONのみを出力（余計な前置きや説明は禁止）:\n"
            '{"understood": "補完した相手の言葉", "reply_jp": "丁寧な日本語1文(12〜32文字)"}'
        )
        num_predict = 160
    else:
        # auto: LLM自身が「五十音指文字で返答する」か「ジェスチャーで返答する」か判断
        system_prompt = (
            common_rules
            + "■ action_type の選び方:\n"
            '  - "sign"（基本はこちらを優先）: 返答文を五十音の指文字で1文字ずつ表現する（stepsは空配列[]）。\n'
            '  - "gesture": 「ピースして」「数えて」「バイバイして」など明確なジェスチャー指示のときだけ使う。steps に 1〜5 ステップの5本指角度(0〜100)とwrist(45〜135)を入れる。\n'
            "■ 必ず次のJSONのみを出力:\n"
            '{"understood": "補完した相手の言葉", "reply_jp": "丁寧な日本語1文(12〜32文字)", '
            '"action_type": "signまたはgesture", "action_description": "動きの説明", '
            '"steps": [{"label": "動き名", "thumb": 0, "index": 0, "middle": 0, "ring": 0, "pinky": 0, "wrist": 90, "duration_ms": 500}]}'
        )
        num_predict = 280

    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    if history:
        for h in history[-4:]:
            u_in = str(h.get("understood") or h.get("input_raw") or "").strip()
            a_out = str(h.get("reply_jp") or "").strip()
            if u_in and a_out:
                messages.append({"role": "user", "content": f"相手: 「{u_in}」"})
                messages.append({"role": "assistant", "content": a_out})
    if web_context:
        user_msg = (
            f"相手の入力: 「{clean_input}」\n"
            f"【外部API検索結果 ({web_source})】\n{web_context}\n"
            "上記の事実をもとに、単語だけではなく「住所は〜です。」「今日の天気は〜です。」のように丁寧な完全な1文で答えてください。"
        )
    else:
        user_msg = f"相手の入力: 「{clean_input}」"
    messages.append({"role": "user", "content": user_msg})

    payload = {
        "model": model_name,
        "messages": messages,
        "stream": False,
        "format": "json",
        "keep_alive": keep_alive_val,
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
    sign_hira = normalize_to_sign_hiragana(reply_hira_raw, max_chars=36)
    uhand_romaji = hiragana_to_uhand_romaji(sign_hira)
    sign_chars: list[dict[str, Any]] = []

    # 最終的なロボット動作ステップ列を決定
    if motion_style == "sign":
        final_action_type = "sign"
        steps, sign_chars = build_sign_steps_from_hiragana(reply_hira_raw, max_chars=36)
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
        "model": f"{model_name} ({route_reason})" if used_ollama else f"パターン補完 ({model_name}未応答)",
        "used_ollama": used_ollama,
        "used_web_search": bool(web_context),
        "web_source": web_source,
        "route_reason": route_reason,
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
