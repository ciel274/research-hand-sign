"""OpenVLA 互換の日本手話 uHand Dataset & Collator.

本家 OpenVLA (`prismatic/vla/datasets/datasets.py` および `prismatic/util/data_utils.py`) の
BatchTransform / PaddedCollatorForActionPrediction と同じ役割・命名で、
JSONL + PNG 形式の日本手話 (Vision + Language + Action) データを Qwen2.5-VL 学習用バッチへ変換します。

# [MODIFIED from OpenVLA]
# 1. RLDS (TFRecord) ではなく、手元の少数手話データから生成した JSONL + PNG を直接読み込む
# 2. mode="action_only" (本家 OpenVLA 互換: 画像+指示 -> 6アクショントークンのみ) と
#    mode="bidirectional" (本研究拡張: 画像+指示 -> 手話文字[言語] + 6アクショントークン) の両方に対応
# 3. `shots_per_class` 引数で 1-shot (46件) / 3-shot (138件) / 5-shot (230件) を再現性高く切替可能
"""
import json
import os
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from prismatic.vla.action_tokenizer import ActionTokenizer
from prismatic.vla.materialization import DEFAULT_UNNORM_KEY, normalize_action

IGNORE_INDEX = -100


def build_vla_prompt(instruction: str, mode: str = "bidirectional") -> str:
    """本家 OpenVLA の `In: ... Out:` 形式を踏襲した日本語手話プロンプト."""
    if mode == "action_only":
        return f"In: {instruction}\nOut:"
    return (
        f"In: {instruction} 手話の読み（ひらがな1文字）と uHand の6軸アクショントークンを出力してください。\n"
        f"Out:"
    )


class SignVLADataset(Dataset):
    """JSONL + PNG 形式の uHand 手話 VLA データセット."""

    def __init__(
        self,
        jsonl_path: str,
        image_root: str,
        action_tokenizer: ActionTokenizer,
        norm_stats: Dict[str, Any],
        unnorm_key: str = DEFAULT_UNNORM_KEY,
        mode: str = "bidirectional",  # "action_only" | "bidirectional"
        shots_per_class: Optional[int] = None,
    ) -> None:
        self.image_root = image_root
        self.action_tokenizer = action_tokenizer
        self.norm_stats = norm_stats
        self.unnorm_key = unnorm_key
        self.mode = mode

        raw_records: List[Dict[str, Any]] = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    raw_records.append(json.loads(line))

        if shots_per_class is not None and shots_per_class > 0:
            per_cls: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
            for rec in raw_records:
                cls_key = str(rec.get("romaji") or rec.get("kana") or "unknown")
                if len(per_cls[cls_key]) < shots_per_class:
                    per_cls[cls_key].append(rec)
            filtered: List[Dict[str, Any]] = []
            for cls_key in sorted(per_cls.keys()):
                filtered.extend(per_cls[cls_key])
            self.records = filtered
        else:
            self.records = raw_records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        img_rel = rec["image"]
        img_path = img_rel if os.path.isabs(img_rel) else os.path.join(self.image_root, img_rel)
        image = Image.open(img_path).convert("RGB")

        raw_action = np.asarray(rec["action"], dtype=np.float32)  # (6,)
        norm_action = normalize_action(raw_action, self.norm_stats, unnorm_key=self.unnorm_key)
        action_token_ids = self.action_tokenizer.encode_actions_to_token_ids(norm_action)
        action_str = self.action_tokenizer(norm_action)

        instruction = str(rec.get("instruction") or "この手話を見て uHand の動作を出力してください。")
        prompt_text = build_vla_prompt(instruction, mode=self.mode)
        kana = str(rec.get("kana") or "")

        if self.mode == "action_only":
            target_text = action_str
        else:
            # 双方向モード: 言語（手話の読み）＋ OpenVLA 離散アクショントークン列を1モデルで同時出力
            target_text = f"手話:{kana} 動作:{action_str}"

        return {
            "image": image,
            "prompt_text": prompt_text,
            "target_text": target_text,
            "kana": kana,
            "romaji": str(rec.get("romaji") or ""),
            "raw_action": raw_action,
            "norm_action": norm_action,
            "action_token_ids": action_token_ids,
        }


@dataclass
class PaddedCollatorForActionPrediction:
    """本家 OpenVLA 同名 Collator (Qwen2.5-VL AutoProcessor 対応版).

    プロンプト部分のラベルを IGNORE_INDEX (-100) でマスクし、
    応答（手話言語＋アクショントークン）部分のみで Cross-Entropy Loss を計算する。
    """

    processor: Any
    ignore_index: int = IGNORE_INDEX

    def __call__(self, instances: List[Dict[str, Any]]) -> Dict[str, Any]:
        full_texts: List[str] = []
        prompt_only_texts: List[str] = []
        images: List[Image.Image] = []

        for ex in instances:
            user_messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": ex["image"]},
                        {"type": "text", "text": ex["prompt_text"]},
                    ],
                }
            ]
            full_messages = user_messages + [
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": ex["target_text"]}],
                }
            ]
            prompt_only_texts.append(
                self.processor.apply_chat_template(user_messages, tokenize=False, add_generation_prompt=True)
            )
            full_texts.append(
                self.processor.apply_chat_template(full_messages, tokenize=False, add_generation_prompt=False)
            )
            images.append(ex["image"])

        model_inputs = self.processor(
            text=full_texts,
            images=images,
            padding=True,
            return_tensors="pt",
        )
        prompt_inputs = self.processor(
            text=prompt_only_texts,
            images=images,
            padding=True,
            return_tensors="pt",
        )

        labels = model_inputs["input_ids"].clone()
        pad_id = self.processor.tokenizer.pad_token_id
        if pad_id is not None:
            labels[labels == pad_id] = self.ignore_index

        # プロンプト区間（画像トークン＋指示文）は損失計算から除外（left/right padding両対応）
        full_attn = model_inputs["attention_mask"]
        prompt_attn = prompt_inputs["attention_mask"]
        for i in range(len(instances)):
            non_pad = (full_attn[i] == 1).nonzero(as_tuple=False)
            start_idx = int(non_pad[0].item()) if len(non_pad) > 0 else 0
            prompt_len = int(prompt_attn[i].sum().item())
            labels[i, start_idx : start_idx + prompt_len] = self.ignore_index

        model_inputs["labels"] = labels
        model_inputs["raw_actions"] = torch.tensor(
            np.stack([ex["raw_action"] for ex in instances]), dtype=torch.float32
        )
        model_inputs["action_token_ids"] = torch.tensor(
            np.stack([ex["action_token_ids"] for ex in instances]), dtype=torch.long
        )
        return model_inputs
