"""OpenVLA 互換インターフェースを持つ uHand 手話 VLA モデルラッパー.

本家 OpenVLA と同じ `predict_action(image, instruction, unnorm_key="uhand_jsl")` メソッドを提供しつつ、
Mac Apple Silicon (MPS) / Colab Pro (CUDA) / CPU を自動判別し、
省メモリ運用のための `unload()` (RAM 解放) と双方向手話出力メソッドを備えます。

# [MODIFIED from OpenVLA]
# 1. ベース VLM を Qwen2.5-VL-3B-Instruct (または 7B) に差し替え（日本語手話＋双方向対話対応）
# 2. LoRA アダプタ (`vla/weights/uhand_vla_lora/`) をオンデマンドで読み込み、
#    `unload()` 呼び出しで即座に RAM / VRAM を完全解放できる安全設計を追加
# 3. 本家互換 `predict_action()` に加え、言語（手話の読み）と 6軸アクションを同時出力する
#    `predict_sign_dialogue_and_action()` を追加
"""
import gc
import os
import re
from typing import Any, Dict, Optional, Union

import numpy as np
from PIL import Image
import torch

from prismatic.vla.action_tokenizer import ActionTokenizer
from prismatic.vla.datasets.sign_vla_dataset import build_vla_prompt
from prismatic.vla.materialization import (
    DEFAULT_UNNORM_KEY,
    UHAND_ACTION_DIM,
    load_dataset_statistics,
    unnormalize_action,
)

DEFAULT_BASE_VLM = "Qwen/Qwen2.5-VL-3B-Instruct"


def select_best_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class UHandVLA:
    """本家 OpenVLA 互換の `predict_action` を備えた uHand 手話 VLA クラス."""

    def __init__(
        self,
        base_model_id: str = DEFAULT_BASE_VLM,
        adapter_dir: Optional[str] = None,
        stats_path: Optional[str] = None,
        device: Optional[str] = None,
        use_quantization: bool = False,
    ) -> None:
        self.base_model_id = base_model_id
        self.adapter_dir = adapter_dir
        self.device = device or select_best_device()
        self.use_quantization = use_quantization and (self.device == "cuda")

        self.processor: Any = None
        self.model: Any = None
        self.action_tokenizer: Optional[ActionTokenizer] = None
        self.norm_stats: Dict[str, Any] = {}

        if stats_path and os.path.exists(stats_path):
            self.norm_stats = load_dataset_statistics(stats_path)
        elif adapter_dir and os.path.exists(os.path.join(adapter_dir, "dataset_statistics.json")):
            self.norm_stats = load_dataset_statistics(adapter_dir)

    @property
    def is_loaded(self) -> bool:
        return self.model is not None and self.processor is not None

    def load(self) -> None:
        """ベース VLM (Qwen2.5-VL) と学習済み LoRA アダプタをオンデマンドで読み込む。"""
        if self.is_loaded:
            return

        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        use_bf16 = (self.device == "mps") or (self.device == "cuda" and torch.cuda.is_bf16_supported())
        compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

        load_kwargs: Dict[str, Any] = {}
        if self.use_quantization:
            from transformers import BitsAndBytesConfig
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_use_double_quant=True,
            )
            load_kwargs["device_map"] = "auto"
        else:
            dtype = compute_dtype if self.device in ("cuda", "mps") else torch.float32
            load_kwargs["torch_dtype"] = dtype

        self.processor = AutoProcessor.from_pretrained(self.base_model_id)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(self.base_model_id, **load_kwargs)
        if not self.use_quantization:
            self.model.to(self.device)

        if self.adapter_dir and os.path.exists(self.adapter_dir):
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, self.adapter_dir)
            if not self.norm_stats and os.path.exists(os.path.join(self.adapter_dir, "dataset_statistics.json")):
                self.norm_stats = load_dataset_statistics(self.adapter_dir)

        self.model.eval()
        self.action_tokenizer = ActionTokenizer(self.processor.tokenizer)
        self._nfc_action_map: Dict[tuple, int] = {}
        self._action_prefix_ids: List[int] = []
        tok = self.processor.tokenizer
        begin_idx = self.action_tokenizer.action_token_begin_idx
        base_vocab = self.action_tokenizer._base_vocab_size
        for tid in range(begin_idx + 1, base_vocab):
            re_ids = tuple(tok.encode(tok.decode([tid]), add_special_tokens=False))
            if re_ids and re_ids != (tid,):
                self._nfc_action_map[re_ids] = tid
        self._action_prefix_ids = tok.encode("動作:", add_special_tokens=False)

    def unload(self) -> None:
        """RAM / VRAM 圧迫を防ぐため、モデルを完全にアンロードしてメモリを解放する。"""
        self.model = None
        self.processor = None
        self.action_tokenizer = None
        self._nfc_action_map = {}
        self._action_prefix_ids = []
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            try:
                torch.mps.empty_cache()
            except Exception:
                pass

    def _prepare_inputs(self, image: Union[Image.Image, str], prompt_text: str) -> Dict[str, Any]:
        pil_img = Image.open(image).convert("RGB") if isinstance(image, str) else image.convert("RGB")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_img},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]
        chat_text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[chat_text], images=[pil_img], padding=True, return_tensors="pt")
        return {k: v.to(self.model.device) for k, v in inputs.items()}

    def _extract_action_ids(self, generated_ids: np.ndarray) -> np.ndarray:
        """生成されたトークンID列から OpenVLA アクション領域の6トークンを抽出する。

        Qwen2.5 系トークナイザでは語彙末尾256個の一部（CJK互換漢字等11個）が
        decode->encode 時に NFC 正規化で別IDへ変換され、さらに <|im_end|> 等の
        特殊トークンID (>= base_vocab) が末尾に付くため、それらを正しく除外・復元する。
        """
        assert self.action_tokenizer is not None
        begin_idx = self.action_tokenizer.action_token_begin_idx
        base_vocab = self.action_tokenizer._base_vocab_size

        # 特殊トークン (EOS <|im_end|> 等, >= base_vocab) より手前だけを対象にする
        seq = [int(t) for t in generated_ids]
        clean_seq: List[int] = []
        for t in seq:
            if t >= base_vocab:
                break
            clean_seq.append(t)

        # "動作:" マーカーがある場合はその後ろだけ走査（テキスト部との誤一致を防止）
        start_pos = 0
        pref = getattr(self, "_action_prefix_ids", [])
        if pref and len(clean_seq) >= len(pref):
            for idx in range(len(clean_seq) - len(pref) + 1):
                if clean_seq[idx : idx + len(pref)] == pref:
                    start_pos = idx + len(pref)
                    break

        nfc_map = getattr(self, "_nfc_action_map", {})
        action_ids: List[int] = []
        i = start_pos
        n = len(clean_seq)
        while i < n and len(action_ids) < UHAND_ACTION_DIM:
            if i + 2 <= n and (clean_seq[i], clean_seq[i + 1]) in nfc_map:
                action_ids.append(nfc_map[(clean_seq[i], clean_seq[i + 1])])
                i += 2
            elif (clean_seq[i],) in nfc_map:
                action_ids.append(nfc_map[(clean_seq[i],)])
                i += 1
            elif begin_idx < clean_seq[i] < base_vocab:
                action_ids.append(clean_seq[i])
                i += 1
            else:
                i += 1

        if len(action_ids) >= UHAND_ACTION_DIM:
            return np.asarray(action_ids[:UHAND_ACTION_DIM], dtype=np.int64)
        # トークン数が足りない場合の安全フォールバック（0-shot 時）
        pad_id = base_vocab - 128
        return np.asarray(action_ids + [pad_id] * (UHAND_ACTION_DIM - len(action_ids)), dtype=np.int64)

    @torch.inference_mode()
    def predict_action(
        self,
        image: Union[Image.Image, str],
        instruction: str = "この日本手話（指文字）を認識し、uHandで同じ指文字を再現してください。",
        unnorm_key: str = DEFAULT_UNNORM_KEY,
        do_sample: bool = False,
        mode: str = "action_only",
    ) -> np.ndarray:
        """本家 OpenVLA 完全互換メソッド: 画像＋指示から uHand の 6軸物理アクションを直接返す。

        Returns:
            np.ndarray shape (6,): [thumb%, index%, middle%, ring%, pinky%, wrist_deg]
        """
        self.load()
        assert self.action_tokenizer is not None

        prompt_text = build_vla_prompt(instruction, mode=mode)
        inputs = self._prepare_inputs(image, prompt_text)
        prompt_len = int(inputs["input_ids"].shape[1])

        max_new = UHAND_ACTION_DIM + (16 if mode == "bidirectional" else 2)
        out_ids = self.model.generate(
            **inputs,
            max_new_tokens=max_new,
            do_sample=do_sample,
        )
        gen_ids = out_ids[0, prompt_len:].detach().cpu().numpy()
        action_token_ids = self._extract_action_ids(gen_ids)
        norm_action = self.action_tokenizer.decode_token_ids_to_actions(action_token_ids)

        if unnorm_key in self.norm_stats:
            return unnormalize_action(norm_action, self.norm_stats, unnorm_key=unnorm_key)
        # norm_stats 未設定時も物理レンジへ安全変換
        from prismatic.vla.materialization import UHAND_PHYSICAL_MAX, UHAND_PHYSICAL_MIN
        return np.clip(
            0.5 * (norm_action + 1.0) * (UHAND_PHYSICAL_MAX - UHAND_PHYSICAL_MIN) + UHAND_PHYSICAL_MIN,
            UHAND_PHYSICAL_MIN,
            UHAND_PHYSICAL_MAX,
        ).astype(np.float32)

    @torch.inference_mode()
    def predict_sign_dialogue_and_action(
        self,
        image: Union[Image.Image, str],
        instruction: str = "この日本手話（指文字）を認識し、uHandで同じ指文字を再現してください。",
        unnorm_key: str = DEFAULT_UNNORM_KEY,
    ) -> Dict[str, Any]:
        """[本研究拡張] 1つの VLA モデルから『手話の読み(言語)』と『uHand 6軸動作(行動)』を同時出力する。"""
        self.load()
        assert self.action_tokenizer is not None

        prompt_text = build_vla_prompt(instruction, mode="bidirectional")
        inputs = self._prepare_inputs(image, prompt_text)
        prompt_len = int(inputs["input_ids"].shape[1])

        out_ids = self.model.generate(**inputs, max_new_tokens=24, do_sample=False)
        gen_ids = out_ids[0, prompt_len:].detach().cpu().numpy()
        decoded = self.processor.tokenizer.decode(gen_ids, skip_special_tokens=True)

        m = re.search(r"手話[:：]\s*([ぁ-ん])", decoded)
        pred_kana = m.group(1) if m else ""

        action_token_ids = self._extract_action_ids(gen_ids)
        norm_action = self.action_tokenizer.decode_token_ids_to_actions(action_token_ids)
        if unnorm_key in self.norm_stats:
            raw_action = unnormalize_action(norm_action, self.norm_stats, unnorm_key=unnorm_key)
        else:
            from prismatic.vla.materialization import UHAND_PHYSICAL_MAX, UHAND_PHYSICAL_MIN
            raw_action = 0.5 * (norm_action + 1.0) * (UHAND_PHYSICAL_MAX - UHAND_PHYSICAL_MIN) + UHAND_PHYSICAL_MIN

        bends = [int(round(x)) for x in raw_action[:5]]
        wrist = int(round(raw_action[5]))
        return {
            "pred_kana": pred_kana,
            "raw_text": decoded,
            "action": [float(x) for x in raw_action],
            "uhand_csv": f"{bends[0]},{bends[1]},{bends[2]},{bends[3]},{bends[4]},{wrist}",
            "action_token_ids": action_token_ids.tolist(),
        }
