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
            target_prefix = ""
        else:
            # 双方向モード: 言語（手話の読み）＋ OpenVLA 離散アクショントークンID列を直結
            target_prefix = f"手話:{kana} 動作:"

        return {
            "image": image,
            "prompt_text": prompt_text,
            "target_prefix": target_prefix,
            "kana": kana,
            "romaji": str(rec.get("romaji") or ""),
            "raw_action": raw_action,
            "norm_action": norm_action,
            "action_token_ids": action_token_ids,
        }


@dataclass
class PaddedCollatorForActionPrediction:
    """本家 OpenVLA 同名 Collator (Qwen2.5-VL AutoProcessor 対応・トークンID直結版).

    ・6軸アクショントークンを文字列経由で再トークナイズせず、数値IDのまま直接連結する
      （Qwen2.5 BPE の NFC 正規化による11トークン分裂バグを完全に根治）。
    ・プロンプト部分のラベルを IGNORE_INDEX (-100) でマスクし、
      応答（手話言語＋6軸アクショントークン＋EOS）のみで Cross-Entropy Loss を計算する。
    """

    processor: Any
    ignore_index: int = IGNORE_INDEX

    def __call__(self, instances: List[Dict[str, Any]]) -> Dict[str, Any]:
        tok = self.processor.tokenizer
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
        eos_id = tok.eos_token_id

        seq_input_ids: List[List[int]] = []
        seq_labels: List[List[int]] = []
        pixel_values_list: List[torch.Tensor] = []
        image_grid_list: List[torch.Tensor] = []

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
            prompt_str = self.processor.apply_chat_template(
                user_messages, tokenize=False, add_generation_prompt=True
            )
            prompt_enc = self.processor(
                text=[prompt_str],
                images=[ex["image"]],
                padding=False,
                return_tensors="pt",
            )
            prompt_ids = prompt_enc["input_ids"][0].tolist()

            # 応答テキスト接頭辞 + 6軸アクショントークンID（文字列変換なし直結）+ EOS
            prefix_ids = tok.encode(ex["target_prefix"], add_special_tokens=False) if ex["target_prefix"] else []
            act_ids = [int(x) for x in ex["action_token_ids"].tolist()]
            resp_ids = prefix_ids + act_ids + ([int(eos_id)] if eos_id is not None else [])

            seq_input_ids.append(prompt_ids + resp_ids)
            seq_labels.append([self.ignore_index] * len(prompt_ids) + resp_ids)

            if "pixel_values" in prompt_enc:
                pixel_values_list.append(prompt_enc["pixel_values"])
            if "image_grid_thw" in prompt_enc:
                image_grid_list.append(prompt_enc["image_grid_thw"])

        max_len = max(len(x) for x in seq_input_ids)
        batch_input_ids: List[List[int]] = []
        batch_attn_mask: List[List[int]] = []
        batch_labels: List[List[int]] = []

        for ids, labs in zip(seq_input_ids, seq_labels):
            pad_n = max_len - len(ids)
            batch_input_ids.append(ids + [int(pad_id)] * pad_n)
            batch_attn_mask.append([1] * len(ids) + [0] * pad_n)
            batch_labels.append(labs + [self.ignore_index] * pad_n)

        model_inputs: Dict[str, Any] = {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attn_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
            "raw_actions": torch.tensor(
                np.stack([ex["raw_action"] for ex in instances]), dtype=torch.float32
            ),
            "action_token_ids": torch.tensor(
                np.stack([ex["action_token_ids"] for ex in instances]), dtype=torch.long
            ),
        }
        if pixel_values_list:
            model_inputs["pixel_values"] = torch.cat(pixel_values_list, dim=0)
        if image_grid_list:
            model_inputs["image_grid_thw"] = torch.cat(image_grid_list, dim=0)
        return model_inputs
