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
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
from PIL import Image
import torch
from transformers import LogitsProcessor, LogitsProcessorList

from prismatic.vla.action_tokenizer import ActionTokenizer
from prismatic.vla.datasets.sign_vla_dataset import build_vla_prompt
from prismatic.vla.materialization import (
    DEFAULT_UNNORM_KEY,
    UHAND_ACTION_DIM,
    load_dataset_statistics,
    unnormalize_action,
)

DEFAULT_BASE_VLM = "Qwen/Qwen2.5-VL-3B-Instruct"


class ActionTokenConstrainedLogitsProcessor(LogitsProcessor):
    """動作接頭辞 ("動作:") の直後6トークンを、有効な256個の動作トークンIDのみに制限する。

    - 動作接頭辞の出現前（文字認識パート `手話:<かな>`）はスコアを一切変更しない。
    - 動作接頭辞の直後から `num_action_dims`（6軸）を生成し終えるまで、
      256個の動作トークン以外（EOS / `<|im_end|>` / テキストトークン等）を `-inf` で禁止する。
    - 6軸分を生成し終えた次のステップでは EOS トークンを強制し、余分な生成を防ぐ。
    """

    def __init__(
        self,
        prompt_len: int,
        prefix_candidates: Sequence[Sequence[int]],
        valid_action_token_ids: Sequence[int],
        eos_token_id: Optional[int] = None,
        num_action_dims: int = UHAND_ACTION_DIM,
    ) -> None:
        self.prompt_len = int(prompt_len)
        self.prefix_candidates = [list(p) for p in prefix_candidates if p]
        self.valid_action_token_ids = [int(t) for t in valid_action_token_ids]
        self.eos_token_id = int(eos_token_id) if eos_token_id is not None else None
        self.num_action_dims = int(num_action_dims)

    def _find_action_start(self, gen_ids: List[int]) -> Optional[int]:
        for p_ids in self.prefix_candidates:
            p_len = len(p_ids)
            for idx in range(len(gen_ids) - p_len + 1):
                if gen_ids[idx : idx + p_len] == p_ids:
                    return idx + p_len
        return None

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        out = scores
        batch_size, vocab_size = scores.shape
        device = scores.device
        valid_ids_t = torch.tensor(
            [t for t in self.valid_action_token_ids if 0 <= t < vocab_size],
            dtype=torch.long,
            device=device,
        )
        for b in range(batch_size):
            gen = input_ids[b, self.prompt_len :].tolist()
            start_pos = self._find_action_start(gen)
            if start_pos is None:
                continue
            n_after = len(gen) - start_pos
            if 0 <= n_after < self.num_action_dims:
                mask = torch.full((vocab_size,), float("-inf"), dtype=scores.dtype, device=device)
                mask[valid_ids_t] = scores[b, valid_ids_t]
                out[b] = mask
            elif n_after >= self.num_action_dims and self.eos_token_id is not None and 0 <= self.eos_token_id < vocab_size:
                mask = torch.full((vocab_size,), float("-inf"), dtype=scores.dtype, device=device)
                mask[self.eos_token_id] = 0.0
                out[b] = mask
        return out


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
            # 学習時の正規化統計を最優先で維持する（再現性要件）
            adapter_stats = os.path.join(self.adapter_dir, "dataset_statistics.json")
            if os.path.exists(adapter_stats):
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
        self._action_prefix_candidates: List[List[int]] = []
        for p_str in (" 動作:", "動作:", " 動作：", "動作："):
            p_ids = tok.encode(p_str, add_special_tokens=False)
            if p_ids and p_ids not in self._action_prefix_candidates:
                self._action_prefix_candidates.append(p_ids)
        self._action_prefix_ids = self._action_prefix_candidates[0] if self._action_prefix_candidates else []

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

    def _extract_action_ids_strict(
        self,
        generated_ids: np.ndarray,
        expect_prefix: bool = True,
    ) -> tuple:
        """生成トークンID列から6軸アクショントークンを厳密抽出し、無効出力を明示記録する。

        Returns:
            (padded_ids: np.ndarray[6], strict_ids: list[int] (無効位置は -1), meta: dict)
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

        # " 動作:" / "動作:" マーカーがある場合はその後ろだけ走査（BPEの空白結合に対応）
        found_prefix = False
        start_pos = 0
        candidates = list(getattr(self, "_action_prefix_candidates", []))
        legacy_pref = getattr(self, "_action_prefix_ids", [])
        if legacy_pref and legacy_pref not in candidates:
            candidates.append(legacy_pref)
        for pref in candidates:
            if pref and len(clean_seq) >= len(pref):
                for idx in range(len(clean_seq) - len(pref) + 1):
                    if clean_seq[idx : idx + len(pref)] == pref:
                        start_pos = idx + len(pref)
                        found_prefix = True
                        break
            if found_prefix:
                break

        nfc_map = getattr(self, "_nfc_action_map", {})
        action_ids: List[int] = []
        invalid_tokens: List[int] = []
        i = start_pos
        n = len(clean_seq)

        # bidirectional モードで "動作:" 自体が出力されなかった場合でも
        # 動作領域トークンのみを走査しつつ、prefix欠落を invalid 理由として記録する
        while i < n and len(action_ids) < UHAND_ACTION_DIM:
            if found_prefix or not expect_prefix:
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
                    invalid_tokens.append(clean_seq[i])
                    i += 1
            else:
                if begin_idx < clean_seq[i] < base_vocab:
                    action_ids.append(clean_seq[i])
                i += 1

        n_valid = len(action_ids)
        reasons: List[str] = []
        if expect_prefix and not found_prefix:
            reasons.append("missing_action_prefix")
        if invalid_tokens:
            reasons.append("invalid_token")
        if n_valid < UHAND_ACTION_DIM:
            reasons.append("short_tokens")

        action_valid = (n_valid == UHAND_ACTION_DIM) and (len(reasons) == 0)
        pad_id = base_vocab - 128
        padded_ids = np.asarray(
            action_ids[:UHAND_ACTION_DIM] + [pad_id] * max(0, UHAND_ACTION_DIM - n_valid),
            dtype=np.int64,
        )
        strict_ids = action_ids[:UHAND_ACTION_DIM] + [-1] * max(0, UHAND_ACTION_DIM - n_valid)
        meta = {
            "action_valid": action_valid,
            "n_valid_action_tokens": n_valid,
            "found_action_prefix": found_prefix,
            "has_invalid_tokens": bool(invalid_tokens),
            "invalid_tokens": invalid_tokens,
            "action_invalid_reasons": reasons,
        }
        return padded_ids, strict_ids, meta

    def _extract_action_ids(self, generated_ids: np.ndarray) -> np.ndarray:
        """後方互換ラッパー: 復号用の6トークン配列を返す。"""
        padded_ids, _, _ = self._extract_action_ids_strict(generated_ids, expect_prefix=False)
        return padded_ids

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
        action_token_ids, _, _ = self._extract_action_ids_strict(
            gen_ids, expect_prefix=(mode == "bidirectional")
        )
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

    def get_action_prefix_candidates(self) -> List[List[int]]:
        tok = self.processor.tokenizer
        cands: List[List[int]] = []
        for s in (" 動作:", "動作:", " 動作：", "動作："):
            enc = tok.encode(s, add_special_tokens=False)
            if enc and enc not in cands:
                cands.append(enc)
        return cands

    def get_valid_action_token_ids(self) -> List[int]:
        assert self.action_tokenizer is not None
        return list(range(self.action_tokenizer.action_token_begin_idx + 1, self.action_tokenizer._base_vocab_size))

    @torch.inference_mode()
    def predict_sign_dialogue_and_action(
        self,
        image: Union[Image.Image, str],
        instruction: str = "この日本手話（指文字）を認識し、uHandで同じ指文字を再現してください。",
        unnorm_key: str = DEFAULT_UNNORM_KEY,
        constrained: bool = False,
    ) -> Dict[str, Any]:
        """[本研究拡張] 1つの VLA モデルから『手話の読み(言語)』と『uHand 6軸動作(行動)』を同時出力する。

        Args:
            constrained: True のとき動作接頭辞の直後6トークンを有効な256動作トークンIDのみに制限する。
        """
        from prismatic.vla.eval_metrics import KANA_46_SET

        self.load()
        assert self.action_tokenizer is not None

        prompt_text = build_vla_prompt(instruction, mode="bidirectional")
        inputs = self._prepare_inputs(image, prompt_text)
        prompt_len = int(inputs["input_ids"].shape[1])

        gen_kwargs: Dict[str, Any] = {"max_new_tokens": 24, "do_sample": False}
        if constrained:
            lp = ActionTokenConstrainedLogitsProcessor(
                prompt_len=prompt_len,
                prefix_candidates=self.get_action_prefix_candidates(),
                valid_action_token_ids=self.get_valid_action_token_ids(),
                eos_token_id=self.processor.tokenizer.eos_token_id,
                num_action_dims=UHAND_ACTION_DIM,
            )
            gen_kwargs["logits_processor"] = LogitsProcessorList([lp])

        out_ids = self.model.generate(**inputs, **gen_kwargs)
        gen_ids = out_ids[0, prompt_len:].detach().cpu().numpy()
        decoded = self.processor.tokenizer.decode(gen_ids, skip_special_tokens=True)

        m = re.search(r"手話[:：]\s*([ぁ-ん])", decoded)
        pred_kana = m.group(1) if m else ""
        kana_valid = bool(pred_kana in KANA_46_SET)

        action_token_ids, strict_token_ids, act_meta = self._extract_action_ids_strict(
            gen_ids, expect_prefix=True
        )
        norm_action = self.action_tokenizer.decode_token_ids_to_actions(action_token_ids)
        if unnorm_key in self.norm_stats:
            raw_action = unnormalize_action(norm_action, self.norm_stats, unnorm_key=unnorm_key)
        else:
            from prismatic.vla.materialization import UHAND_PHYSICAL_MAX, UHAND_PHYSICAL_MIN
            raw_action = 0.5 * (norm_action + 1.0) * (UHAND_PHYSICAL_MAX - UHAND_PHYSICAL_MIN) + UHAND_PHYSICAL_MIN

        reasons = list(act_meta["action_invalid_reasons"])
        if not kana_valid:
            reasons.append("invalid_kana")
        action_valid = bool(act_meta["action_valid"])
        is_valid = bool(action_valid and kana_valid)

        bends = [int(round(x)) for x in raw_action[:5]]
        wrist = int(round(raw_action[5]))
        return {
            "pred_kana": pred_kana,
            "kana_valid": kana_valid,
            "action_valid": action_valid,
            "is_valid": is_valid,
            "n_valid_action_tokens": int(act_meta["n_valid_action_tokens"]),
            "invalid_reason": ",".join(reasons),
            "raw_text": decoded,
            "action": [float(x) for x in raw_action],
            "uhand_csv": f"{bends[0]},{bends[1]},{bends[2]},{bends[3]},{bends[4]},{wrist}",
            "action_token_ids": action_token_ids.tolist(),
            "decoding_mode": "constrained" if constrained else "free",
            "strict_action_token_ids": strict_token_ids,
            "raw_generated_ids": [int(t) for t in gen_ids.tolist()],
        }

    @torch.inference_mode()
    def predict_sign_kana_only(
        self,
        image: Union[Image.Image, str],
        instruction: str = (
            "この画像は日本手話の指文字（清音46文字のひらがな）を表した骨格図です。"
            "対応するひらがな1文字だけを答えてください。説明や記号は不要です。"
        ),
    ) -> Dict[str, Any]:
        """0-shot VLM の純粋な『文字認識能力』を動作トークン出力から切り離して評価するメソッド。"""
        from prismatic.vla.eval_metrics import KANA_46_SET

        self.load()
        inputs = self._prepare_inputs(image, instruction)
        prompt_len = int(inputs["input_ids"].shape[1])

        out_ids = self.model.generate(**inputs, max_new_tokens=16, do_sample=False)
        gen_ids = out_ids[0, prompt_len:].detach().cpu().numpy()
        decoded = self.processor.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

        # 回答中から最初に現れる有効な清音46文字ひらがなを抽出（"手話:あ" や "「あ」" にも対応）
        pred_kana = ""
        m = re.search(r"手話[:：]\s*([ぁ-ん])", decoded)
        if m and m.group(1) in KANA_46_SET:
            pred_kana = m.group(1)
        else:
            for ch in decoded:
                if ch in KANA_46_SET:
                    pred_kana = ch
                    break

        kana_valid = bool(pred_kana in KANA_46_SET)
        reasons = ["kana_only_mode"]
        if not kana_valid:
            reasons.append("invalid_kana")
        return {
            "pred_kana": pred_kana,
            "kana_valid": kana_valid,
            "action_valid": False,
            "is_valid": False,
            "n_valid_action_tokens": 0,
            "invalid_reason": ",".join(reasons),
            "raw_text": decoded,
            "action": [float("nan")] * UHAND_ACTION_DIM,
            "strict_action_token_ids": [-1] * UHAND_ACTION_DIM,
            "raw_generated_ids": [int(t) for t in gen_ids.tolist()],
        }
