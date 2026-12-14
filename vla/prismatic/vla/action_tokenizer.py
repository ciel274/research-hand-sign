"""OpenVLA 互換 ActionTokenizer (uHand 日本手話 6自由度対応).

本家 OpenVLA (`prismatic/vla/action_tokenizer.py`) のクラス名・メソッド名・アルゴリズムを
そのまま踏襲し、連続値のロボット動作を 256 ビンに離散化して LLM 語彙の末尾 256 トークンへ割り当てます。

# [MODIFIED from OpenVLA]
# 1. デフォルトの行動次元は 7-DoF アームではなく 6-DoF uHand ([親指, 人差し指, 中指, 薬指, 小指, 手首])
# 2. Qwen2.5-VL のトークナイザ (len(tokenizer) と vocab_size の差分) でも安全に末尾 256 ID を参照するよう対応
# 3. 学習・推論どちらでも使える encode_actions_to_token_ids() 補助メソッドを追加
"""
from typing import Any, List, Union

import numpy as np


class ActionTokenizer:
    """本家 OpenVLA 互換の連続アクション ⇔ 離散トークン変換器."""

    def __init__(
        self,
        tokenizer: Any,
        bins: int = 256,
        min_action: float = -1.0,
        max_action: float = 1.0,
    ) -> None:
        """
        各連続アクション次元 [-1, 1] を `bins` 個の一様ビンに離散化し、
        ベース VLM トークナイザの語彙末尾 `bins` 個のトークンIDにマッピングする。

        Args:
            tokenizer: HuggingFace PreTrainedTokenizerBase (Qwen2.5-VL / Llama 等)
            bins: 離散化ビン数 (本家 OpenVLA 標準: 256)
            min_action: 正規化後の最小値 (本家標準: -1.0)
            max_action: 正規化後の最大値 (本家標準: +1.0)
        """
        self.tokenizer = tokenizer
        self.n_bins = bins
        self.min_action = min_action
        self.max_action = max_action

        # 本家 OpenVLA と完全同一のビン境界・ビン中心計算
        self.bins = np.linspace(min_action, max_action, self.n_bins)
        self.bin_centers = (self.bins[:-1] + self.bins[1:]) / 2.0

        # [MODIFIED from OpenVLA]
        # 本家 Llama2 トークナイザは tokenizer.vocab_size を直接参照するが、
        # Qwen2.5-VL 等の BPE トークナイザでは special tokens を避けたベース語彙末尾を使うため
        # getattr(..., "vocab_size", len(tokenizer)) を基準にする。
        if hasattr(self.tokenizer, "vocab_size") and self.tokenizer.vocab_size is not None:
            base_vocab = int(self.tokenizer.vocab_size)
        else:
            base_vocab = int(len(self.tokenizer))
        self.action_token_begin_idx: int = base_vocab - (self.n_bins + 1)
        self._base_vocab_size: int = base_vocab

    def encode_actions_to_token_ids(self, action: np.ndarray) -> np.ndarray:
        """連続アクション配列 [-1, 1] を語彙末尾のトークンID配列へ変換する。"""
        clipped = np.clip(np.asarray(action, dtype=np.float32), a_min=float(self.min_action), a_max=float(self.max_action))
        discretized = np.digitize(clipped, self.bins)  # 1 .. n_bins
        return (self._base_vocab_size - discretized).astype(np.int64)

    def __call__(self, action: np.ndarray) -> Union[str, List[str]]:
        """本家 OpenVLA 互換: 連続アクション配列をトークン文字列 (または文字列リスト) へ変換する。"""
        token_ids = self.encode_actions_to_token_ids(action)
        if token_ids.ndim == 1:
            return self.tokenizer.decode(token_ids.tolist())
        return self.tokenizer.batch_decode(token_ids.tolist())

    def decode_token_ids_to_actions(self, action_token_ids: np.ndarray) -> np.ndarray:
        """本家 OpenVLA 互換: 予測されたトークンID列を連続アクション値 [-1, 1] へ復元する。"""
        ids = np.asarray(action_token_ids, dtype=np.int64)
        discretized_actions = self._base_vocab_size - ids
        discretized_actions = np.clip(discretized_actions - 1, a_min=0, a_max=self.bin_centers.shape[0] - 1)
        return self.bin_centers[discretized_actions].astype(np.float32)

    @property
    def vocab_size(self) -> int:
        return self.n_bins
