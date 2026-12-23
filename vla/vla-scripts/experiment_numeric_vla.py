"""Priority 3 アブレーション実験: 入力モダリティ比較 (`image_only` / `numeric_only` / `image_plus_numeric`).

Phase 2 で「3D骨格入力 MLP (1-shot 73.9%)」が「骨格画像入力 VLA (1-shot 21.0%)」を上回った原因が、
(a) モデル構造差 なのか (b) 骨格画像化による情報損失 なのかを切り分けるための厳密な対照実験。

修正済みの統制設計（全6項目対応）:
  1. `compute_finger_flexion_angles()` の戻り値 dict をキー参照（`"thumb".."pinky"`）で正しく取得
  2. 屈曲角度 (0..120°) と屈曲率 (0..100%) の単位を `evaluate_baselines.py` と完全統一
  3. 学習ステップ数を既定 `MAX_STEPS = 360` に統一（1/3/5-shot・全件、既定シード 42/123/456）
  4. LoRA 適用範囲 (`target_modules`) を 3 条件すべてで完全統一（`finetune.py` と同一）
  5. 同一スクリプトで `image_only` / `numeric_only` / `image_plus_numeric` の 3 条件を比較
  6. 再実行時の出力先重複を防止（`run_tag` にタイムスタンプ付与・既存ディレクトリ保護）

使い方 (Colab L4 推奨):
  # スモークテスト（動作確認用・2 step）
  python vla/vla-scripts/experiment_numeric_vla.py --input_mode numeric_only --shots_per_class 1 --max_steps 2 --max_test_samples 3

  # 本実験（3条件 × 360-step × 3 seeds）
  python vla/vla-scripts/experiment_numeric_vla.py --input_mode image_only --shots_per_class 1 --max_steps 360 --seed 42
  python vla/vla-scripts/experiment_numeric_vla.py --input_mode numeric_only --shots_per_class 1 --max_steps 360 --seed 42
  python vla/vla-scripts/experiment_numeric_vla.py --input_mode image_plus_numeric --shots_per_class 1 --max_steps 360 --seed 42
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import os
import random
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoProcessor,
    BitsAndBytesConfig,
    LogitsProcessorList,
    Qwen2_5_VLForConditionalGeneration,
    get_cosine_schedule_with_warmup,
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VLA_DIR = os.path.join(BASE_DIR, "vla")
SRC_DIR = os.path.join(BASE_DIR, "src")
for p in (VLA_DIR, SRC_DIR, os.path.join(SRC_DIR, "viewer"), os.path.join(VLA_DIR, "vla-scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from bridge_vla import compute_finger_flexion_angles
from modeling_uhand_vla import ActionTokenConstrainedLogitsProcessor
from prepare_dataset import load_active_hand_sequence
from prismatic.vla.action_tokenizer import ActionTokenizer
from prismatic.vla.datasets.sign_vla_dataset import build_vla_prompt
from prismatic.vla.eval_metrics import (
    KANA_46_SET,
    collect_reproducibility_metadata,
    evaluate_sample_records,
    flatten_summary_row,
    plot_per_axis_errors,
    save_confusion_matrix_outputs,
    save_sample_predictions,
)
from prismatic.vla.materialization import (
    DEFAULT_UNNORM_KEY,
    UHAND_ACTION_DIM,
    load_dataset_statistics,
    normalize_action,
    save_dataset_statistics,
    unnormalize_action,
)
from prismatic.vla.stats_analysis import (
    compare_paired_sample_records,
    compute_action_rmse,
    compute_macro_precision_recall_f1,
)

# `finetune.py` と完全同一の LoRA 適用範囲を 3条件すべてで統制する
UNIFIED_LORA_TARGET_MODULES: List[str] = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
    "qkv", "proj", "merger.mlp.0", "merger.mlp.2",
]
FINGER_KEYS: Tuple[str, ...] = ("thumb", "index", "middle", "ring", "pinky")


def compute_unified_flexion_rates_pct(hand_coords_21x3: np.ndarray) -> List[float]:
    """`compute_finger_flexion_angles` の戻り値辞書(角度°)を、統一された屈曲率(0..100%)へ変換する。

    `evaluate_baselines.py` と完全同一の定義: `clip(angle_deg / 120.0 * 100.0, 0.0, 100.0)`
    """
    ang_dict: Dict[str, float] = compute_finger_flexion_angles(hand_coords_21x3)
    return [float(np.clip(float(ang_dict[k]) / 120.0 * 100.0, 0.0, 100.0)) for k in FINGER_KEYS]


def extract_numeric_skeleton_text(csv_path: str) -> str:
    """MediaPipe 3D骨格CSVから、VLA入力用のコンパクトな数値骨格テキストを生成する。

    特徴量仕様（正解の文字ラベル・ロボット制御値は一切含まない）:
      - 中央5フレーム平均の5本指屈曲率 (%) [clip(angle_deg / 120 * 100, 0, 100), 整数丸め]
      - 始点→終点の手首移動から算出した幾何手首角 (deg, 整数丸め)
      - 中央フレームの5本指先端 (4,8,12,16,20) の正規化3D座標 (手首原点・中指MCP距離=1.0, 小数2桁)
      - 始点→終点の人差し指先端 (8) の2D移動ベクトル＋ノルム (小数2桁)
    """
    resolved = csv_path if os.path.isabs(csv_path) else os.path.join(BASE_DIR, csv_path)
    seq = load_active_hand_sequence(resolved)
    if len(seq) == 0:
        return "3D骨格数値: 検出なし"

    mid_idx = len(seq) // 2
    mid = seq[mid_idx].copy()
    wrist = mid[0].copy()
    rel = mid - wrist
    scale = float(np.linalg.norm(rel[9]))
    if scale < 1e-5:
        scale = float(np.max(np.linalg.norm(rel, axis=1))) + 1e-5
    rel = rel / scale

    # 中央5フレーム平均の屈曲率(%) — evaluate_baselines.py と同一定義
    win = seq[max(0, mid_idx - 2) : min(len(seq), mid_idx + 3)]
    bends_pct = np.mean([compute_unified_flexion_rates_pct(f) for f in win], axis=0)
    dx = float(seq[-1, 0, 0] - seq[0, 0, 0]) if len(seq) >= 2 else 0.0
    wrist_deg = float(np.clip(90.0 + dx * 220.0, 20.0, 160.0))

    tips = (4, 8, 12, 16, 20)
    tip_names = ("T", "I", "M", "R", "P")
    tip_strs = [f"{nm}({rel[idx,0]:+.2f},{rel[idx,1]:+.2f},{rel[idx,2]:+.2f})" for nm, idx in zip(tip_names, tips)]

    delta = (seq[-1, 8] - seq[0, 8]) / scale if len(seq) >= 2 else np.zeros(3)
    disp = float(np.linalg.norm(delta))

    return (
        f"3D骨格数値: 屈曲率(%)=[{bends_pct[0]:.0f},{bends_pct[1]:.0f},{bends_pct[2]:.0f},{bends_pct[3]:.0f},{bends_pct[4]:.0f}] "
        f"手首角(deg)={wrist_deg:.0f} "
        f"指先正規化座標={' '.join(tip_strs)} "
        f"移動量=({delta[0]:+.2f},{delta[1]:+.2f},norm={disp:.2f})"
    )


def build_ablation_prompt(instruction: str, input_mode: str, numeric_text: str) -> str:
    """3条件それぞれの入力プロンプトを構築する。"""
    if input_mode == "image_only":
        return build_vla_prompt(instruction, mode="bidirectional")
    if input_mode == "numeric_only":
        return (
            f"以下の3D骨格数値から{instruction}\n"
            f"{numeric_text}\n"
            "出力形式: 手話:<ひらがな1文字> 動作:<6軸アクショントークン>"
        )
    if input_mode == "image_plus_numeric":
        return (
            f"画像と3D骨格数値から{instruction}\n"
            f"{numeric_text}\n"
            "出力形式: 手話:<ひらがな1文字> 動作:<6軸アクショントークン>"
        )
    raise ValueError(f"Unknown input_mode: {input_mode}")


def assert_no_label_or_action_leakage(prompt_text: str, rec: Dict[str, Any]) -> None:
    """入力プロンプトに正解文字ラベルや正解ロボット制御値（動作リスト）が混入していないことを検証する。"""
    gt_kana = str(rec.get("kana", ""))
    gt_act = rec.get("action", [])
    forbidden_patterns = [
        f"手話:{gt_kana}",
        f"手話：{gt_kana}",
    ]
    for pat in forbidden_patterns:
        if gt_kana and pat in prompt_text:
            raise ValueError(f"Data leakage detected: ground-truth kana pattern '{pat}' found in prompt!")
    if len(gt_act) == 6:
        exact_csv = ",".join(str(int(round(float(x)))) for x in gt_act)
        if exact_csv in prompt_text:
            raise ValueError(f"Data leakage detected: ground-truth action '{exact_csv}' found in prompt!")
def _load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _prepare_chat_inputs(
    processor: Any,
    prompt_text: str,
    image_path: Optional[str],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    content: List[Dict[str, Any]] = []
    images: Optional[List[Image.Image]] = None
    if image_path is not None:
        img = Image.open(image_path).convert("RGB")
        content.append({"type": "image", "image": img})
        images = [img]
    content.append({"type": "text", "text": prompt_text})

    messages = [{"role": "user", "content": content}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if images is not None:
        inputs = processor(text=[text], images=images, padding=True, return_tensors="pt")
    else:
        inputs = processor(text=[text], padding=True, return_tensors="pt")
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}


def _get_prefix_candidates(tokenizer: Any) -> List[List[int]]:
    cands: List[List[int]] = []
    for s in (" 動作:", "動作:", " 動作：", "動作："):
        enc = tokenizer.encode(s, add_special_tokens=False)
        if enc and enc not in cands:
            cands.append(enc)
    return cands


def _extract_strict_action(
    tokenizer: Any,
    action_tokenizer: ActionTokenizer,
    gen_ids: np.ndarray,
) -> Tuple[np.ndarray, List[int], bool, int, List[str]]:
    base_vocab = action_tokenizer._base_vocab_size
    begin_idx = action_tokenizer.action_token_begin_idx
    eos_ids = {int(t) for t in (tokenizer.eos_token_id, tokenizer.pad_token_id) if t is not None}
    for tok_str in ("<|im_end|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(tok_str)
        if isinstance(tid, int) and tid >= 0:
            eos_ids.add(tid)

    prefix_cands = _get_prefix_candidates(tokenizer)
    clean_seq: List[int] = []
    for t in gen_ids.tolist():
        ti = int(t)
        if ti in eos_ids:
            break
        clean_seq.append(ti)

    start_pos = 0
    found_prefix = False
    for p_ids in prefix_cands:
        p_len = len(p_ids)
        for idx in range(len(clean_seq) - p_len + 1):
            if clean_seq[idx : idx + p_len] == p_ids:
                start_pos = idx + p_len
                found_prefix = True
                break
        if found_prefix:
            break

    action_ids: List[int] = []
    invalid_tokens: List[int] = []
    for ti in clean_seq[start_pos:]:
        if len(action_ids) >= UHAND_ACTION_DIM:
            break
        if begin_idx < ti < base_vocab:
            action_ids.append(ti)
        elif found_prefix:
            invalid_tokens.append(ti)

    reasons: List[str] = []
    if not found_prefix:
        reasons.append("missing_action_prefix")
    if invalid_tokens:
        reasons.append("invalid_token")
    if len(action_ids) < UHAND_ACTION_DIM:
        reasons.append("short_tokens")

    valid = (len(action_ids) == UHAND_ACTION_DIM) and (len(reasons) == 0)
    pad_id = base_vocab - 128
    padded = np.asarray(action_ids[:UHAND_ACTION_DIM] + [pad_id] * max(0, UHAND_ACTION_DIM - len(action_ids)), dtype=np.int64)
    strict = action_ids[:UHAND_ACTION_DIM] + [-1] * max(0, UHAND_ACTION_DIM - len(action_ids))
    return padded, strict, valid, len(action_ids), reasons


def _resolve_unique_run_dir(base_dir: str, run_slug: str, allow_overwrite: bool) -> Tuple[str, str]:
    """再実行時の上書き事故を防ぐため、既存ディレクトリがある場合は UTC タイムスタンプを付与する。"""
    candidate = os.path.join(base_dir, run_slug)
    if allow_overwrite or not os.path.exists(candidate):
        return run_slug, candidate
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    uniq_slug = f"{run_slug}_{ts}"
    return uniq_slug, os.path.join(base_dir, uniq_slug)


def run_ablation(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    include_image = args.input_mode in ("image_only", "image_plus_numeric")
    include_numeric = args.input_mode in ("numeric_only", "image_plus_numeric")

    shot_tag = "all" if args.shots_per_class <= 0 else f"{args.shots_per_class}shot"
    jsonl_name = "train_all.jsonl" if args.shots_per_class <= 0 else f"fewshot_{args.shots_per_class}.jsonl"
    train_rows = _load_jsonl(os.path.join(args.data_root_dir, jsonl_name))
    test_rows = _load_jsonl(os.path.join(args.data_root_dir, "test.jsonl"))
    if args.max_test_samples > 0:
        test_rows = test_rows[: args.max_test_samples]

    norm_stats = load_dataset_statistics(args.data_root_dir)
    os.makedirs(args.weights_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)

    base_slug = f"{args.input_mode}_{shot_tag}_r{args.lora_rank}_st{args.max_steps}_s{args.seed}"
    done_marker = os.path.join(args.out_dir, base_slug, "COMPLETED.json")
    if args.resume and os.path.exists(done_marker) and not args.overwrite:
        print(f"[SKIP (--resume)] 既に完了済みです: {done_marker}")
        return
    run_slug, adapter_out = (
        (base_slug, os.path.join(args.weights_dir, base_slug))
        if (args.resume or args.overwrite)
        else _resolve_unique_run_dir(args.weights_dir, base_slug, allow_overwrite=False)
    )
    run_out_dir = os.path.join(args.out_dir, run_slug)
    os.makedirs(adapter_out, exist_ok=True)
    os.makedirs(run_out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    use_4bit = (device.type == "cuda") and (not args.no_quantization)
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    print(
        f"=== 入力モダリティ比較アブレーション開始: {run_slug} ===\n"
        f"  mode={args.input_mode} | shots={shot_tag} | max_steps={args.max_steps} | "
        f"seed={args.seed} | device={device} | 4bit={use_4bit}"
    )
    processor = AutoProcessor.from_pretrained(args.vla_path, min_pixels=224 * 224, max_pixels=224 * 224)
    tokenizer = processor.tokenizer
    action_tokenizer = ActionTokenizer(tokenizer)

    load_kwargs: Dict[str, Any] = {"dtype": dtype}
    if use_4bit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )
        load_kwargs["device_map"] = "auto"

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.vla_path, **load_kwargs)
    if use_4bit:
        model = prepare_model_for_kbit_training(model)
    else:
        model.to(device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    # 3条件すべてで完全同一の LoRA 適用範囲を使用
    lora_cfg = LoraConfig(
        r=args.lora_rank,
        lora_alpha=min(args.lora_rank * 2, 32),
        lora_dropout=0.05,
        target_modules=UNIFIED_LORA_TARGET_MODULES,
        init_lora_weights="gaussian",
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    num_cache: Dict[str, str] = {}
    if include_numeric:
        for rec in train_rows + test_rows:
            src = rec["source_csv"]
            if src not in num_cache:
                num_cache[src] = extract_numeric_skeleton_text(src)

    # データリーク検証（全学習サンプル・テストサンプルの先頭）
    for rec in train_rows[: min(10, len(train_rows))] + test_rows[: min(10, len(test_rows))]:
        ntext = num_cache.get(rec["source_csv"], "") if include_numeric else ""
        p_check = build_ablation_prompt(rec["instruction"], args.input_mode, ntext)
        assert_no_label_or_action_leakage(p_check, rec)

    eos_id = tokenizer.eos_token_id
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.learning_rate, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=max(5, args.max_steps // 10), num_training_steps=args.max_steps)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    model.train()
    opt.zero_grad()
    t_start = time.perf_counter()
    loss_history: List[Dict[str, Any]] = []
    train_input_tokens: List[int] = []
    for step in range(1, args.max_steps + 1):
        step_loss = 0.0
        for _ in range(args.grad_accumulation_steps):
            rec = random.choice(train_rows)
            ntext = num_cache.get(rec["source_csv"], "") if include_numeric else ""
            p_text = build_ablation_prompt(rec["instruction"], args.input_mode, ntext)
            img_p = os.path.join(args.data_root_dir, rec["image"]) if include_image else None
            base_inputs = _prepare_chat_inputs(processor, p_text, img_p, device)

            prefix_ids = tokenizer.encode(f"手話:{rec['kana']} 動作:", add_special_tokens=False)
            gt_norm = normalize_action(np.asarray(rec["action"], dtype=np.float32), norm_stats, unnorm_key=DEFAULT_UNNORM_KEY)
            act_ids = action_tokenizer.encode_actions_to_token_ids(gt_norm).tolist()
            ans_ids = prefix_ids + act_ids + ([eos_id] if eos_id is not None else [])

            inp_ids = base_inputs["input_ids"]
            prompt_len = int(inp_ids.shape[1])
            if len(train_input_tokens) < 200:
                train_input_tokens.append(prompt_len)
            ans_t = torch.tensor([ans_ids], dtype=inp_ids.dtype, device=device)
            full_ids = torch.cat([inp_ids, ans_t], dim=1)
            full_mask = torch.ones_like(full_ids)
            labels = full_ids.clone()
            labels[:, :prompt_len] = -100

            fwd_kwargs = {k: v for k, v in base_inputs.items() if k not in ("input_ids", "attention_mask")}
            # transformers 5.x の Qwen2.5-VL は mm_token_type_ids を返すため、
            # 回答トークン (ans_ids) を末尾に結合した長さに合わせて 0 (text token) でパディングする
            if "mm_token_type_ids" in fwd_kwargs and isinstance(fwd_kwargs["mm_token_type_ids"], torch.Tensor):
                mm_t = fwd_kwargs["mm_token_type_ids"]
                pad_len = int(full_ids.shape[1] - mm_t.shape[1])
                if pad_len > 0:
                    zeros = torch.zeros((mm_t.shape[0], pad_len), dtype=mm_t.dtype, device=mm_t.device)
                    fwd_kwargs["mm_token_type_ids"] = torch.cat([mm_t, zeros], dim=1)
                elif pad_len < 0:
                    fwd_kwargs["mm_token_type_ids"] = mm_t[:, : full_ids.shape[1]]
            out = model(input_ids=full_ids, attention_mask=full_mask, labels=labels, **fwd_kwargs)
            loss = out.loss / args.grad_accumulation_steps
            loss.backward()
            step_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad()

        loss_history.append({"step": step, "loss": round(step_loss, 5), "elapsed_sec": round(time.perf_counter() - t_start, 2)})
        if step % 20 == 0 or step == args.max_steps:
            print(f"[{run_slug}] Step {step:3d}/{args.max_steps} | loss={step_loss:.4f} | {time.perf_counter() - t_start:.1f}s")

    train_time_sec = round(time.perf_counter() - t_start, 2)
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0
    avg_input_tokens = round(float(np.mean(train_input_tokens)), 1) if train_input_tokens else 0.0

    with open(os.path.join(run_out_dir, "loss_history.json"), "w", encoding="utf-8") as f:
        json.dump(loss_history, f, ensure_ascii=False, indent=2)

    model.save_pretrained(adapter_out)
    save_dataset_statistics(norm_stats, adapter_out)

    # 自由生成 / 制約付き生成による厳密評価
    model.eval()
    prefix_cands = _get_prefix_candidates(tokenizer)
    valid_act_ids = list(range(action_tokenizer.action_token_begin_idx + 1, action_tokenizer._base_vocab_size))
    decode_modes = [("free", False), ("constrained", True)] if args.eval_both_decoders else [("free", False)]

    summary_rows: List[Dict[str, Any]] = []
    samples_by_decoder: Dict[str, List[Dict[str, Any]]] = {}
    with torch.inference_mode():
        for dec_name, is_cons in decode_modes:
            sample_records: List[Dict[str, Any]] = []
            for i, rec in enumerate(test_rows):
                ntext = num_cache.get(rec["source_csv"], "") if include_numeric else ""
                p_text = build_ablation_prompt(rec["instruction"], args.input_mode, ntext)
                img_p = os.path.join(args.data_root_dir, rec["image"]) if include_image else None

                t0 = time.perf_counter()
                inputs = _prepare_chat_inputs(processor, p_text, img_p, device)
                prompt_len = int(inputs["input_ids"].shape[1])
                gen_kwargs: Dict[str, Any] = {"max_new_tokens": 24, "do_sample": False}
                if is_cons:
                    lp = ActionTokenConstrainedLogitsProcessor(
                        prompt_len=prompt_len,
                        prefix_candidates=prefix_cands,
                        valid_action_token_ids=valid_act_ids,
                        eos_token_id=eos_id,
                        num_action_dims=UHAND_ACTION_DIM,
                    )
                    gen_kwargs["logits_processor"] = LogitsProcessorList([lp])

                out_ids = model.generate(**inputs, **gen_kwargs)
                gen_ids = out_ids[0, prompt_len:].detach().cpu().numpy()
                decoded = tokenizer.decode(gen_ids, skip_special_tokens=True)
                latency = time.perf_counter() - t0

                m = re.search(r"手話[:：]\s*([ぁ-ん])", decoded)
                pred_kana = m.group(1) if m else ""
                kana_valid = bool(pred_kana in KANA_46_SET)

                padded_ids, strict_ids, act_valid, n_valid, reasons = _extract_strict_action(tokenizer, action_tokenizer, gen_ids)
                if not kana_valid:
                    reasons.append("invalid_kana")
                pred_norm = action_tokenizer.decode_token_ids_to_actions(padded_ids)
                pred_act = unnormalize_action(pred_norm, norm_stats, unnorm_key=DEFAULT_UNNORM_KEY)

                gt_act = np.asarray(rec["action"], dtype=np.float32)
                gt_norm = normalize_action(gt_act, norm_stats, unnorm_key=DEFAULT_UNNORM_KEY)
                gt_tids = action_tokenizer.encode_actions_to_token_ids(gt_norm).tolist()

                sample_records.append({
                    "id": str(rec.get("id", f"sample_{i}")),
                    "kana": str(rec["kana"]),
                    "romaji": str(rec.get("romaji", "")),
                    "is_dynamic": bool(rec.get("is_dynamic", False)),
                    "pred_kana": pred_kana,
                    "kana_valid": kana_valid,
                    "action_valid": act_valid,
                    "is_valid": bool(kana_valid and act_valid),
                    "n_valid_action_tokens": n_valid,
                    "invalid_reason": ",".join(reasons),
                    "true_action": [float(x) for x in gt_act.tolist()],
                    "pred_action": [float(x) for x in pred_act.tolist()],
                    "true_token_ids": [int(x) for x in gt_tids],
                    "pred_token_ids": strict_ids,
                    "latency_sec": float(latency),
                    "raw_text": decoded,
                })

            ev = evaluate_sample_records(sample_records)
            samples_by_decoder[dec_name] = ev["samples"]
            prf = compute_macro_precision_recall_f1(
                [r["kana"] for r in ev["samples"]],
                [r["pred_kana_norm"] for r in ev["samples"]],
                sorted({r["kana"] for r in ev["samples"]}),
            )
            rmse_d = compute_action_rmse(ev["samples"])
            save_sample_predictions(
                ev["samples"],
                os.path.join(run_out_dir, f"samples_{dec_name}.csv"),
                os.path.join(run_out_dir, f"samples_{dec_name}.json"),
            )
            for cm_lang in ("ja", "en"):
                save_confusion_matrix_outputs(
                    np.asarray(ev["confusion_matrix_46x46"], dtype=np.int64),
                    np.asarray(ev["confusion_matrix_46x47"], dtype=np.int64),
                    title_prefix=f"VLA-Ablation [{run_slug} / {dec_name}]",
                    out_dir=os.path.join(run_out_dir, "confusion_matrices"),
                    slug=f"{run_slug}_{dec_name}",
                    lang=cm_lang,
                )
                plot_per_axis_errors(
                    [(f"{args.input_mode} ({dec_name})", ev)],
                    os.path.join(run_out_dir, f"per_axis_{dec_name}_{cm_lang}.png"),
                    lang=cm_lang,
                )

            mod_desc_map = {
                "image_only": "224x224骨格画像のみ -> Qwen2.5-VL-3B QLoRA",
                "numeric_only": "3D骨格数値テキストのみ（画像なし） -> Qwen2.5-VL-3B QLoRA",
                "image_plus_numeric": "224x224骨格画像 + 3D骨格数値テキスト -> Qwen2.5-VL-3B QLoRA",
            }
            summary_rows.append(
                flatten_summary_row(
                    model_name=f"Qwen2.5-VL-3B ({args.input_mode}, {dec_name})",
                    condition=shot_tag,
                    input_modality=mod_desc_map[args.input_mode],
                    eval_dict=ev,
                    seed=args.seed,
                    extra={
                        "run_slug": run_slug,
                        "input_mode": args.input_mode,
                        "decoding_mode": dec_name,
                        "max_steps": args.max_steps,
                        "lora_rank": args.lora_rank,
                        "lora_target_modules": ",".join(UNIFIED_LORA_TARGET_MODULES),
                        "trainable_params": trainable_params,
                        "total_params": total_params,
                        "train_time_sec": train_time_sec,
                        "peak_vram_mb": peak_vram_mb,
                        "avg_input_tokens": avg_input_tokens,
                        "macro_precision_pct": prf["macro_precision_pct"],
                        "macro_recall_pct": prf["macro_recall_pct"],
                        "finger_rmse_pct": rmse_d["finger_rmse_pct"],
                        "wrist_rmse_deg": rmse_d["wrist_rmse_deg"],
                        "adapter_dir": adapter_out,
                        "latency_scope": "preprocess + model.generate() + decode (per sample, excludes model load)",
                    },
                )
            )
            print(
                f"  [{run_slug} | {dec_name}] "
                f"char_acc={ev['overall']['character_accuracy']['pct']}% | "
                f"finger_mae={ev['overall']['finger_mae_pct']['mean']}%pt | "
                f"tol10={ev['overall']['tol10_all6']['pct']}% | "
                f"joint10={ev['overall']['joint_success_tol10']['pct']}% | "
                f"inv={ev['overall']['invalid_rates']['action_invalid_rate_pct']}%"
            )

    summary_csv = os.path.join(args.out_dir, "ablation_input_modality_summary.csv")
    df_new = pd.DataFrame(summary_rows)
    if os.path.exists(summary_csv):
        df_old = pd.read_csv(summary_csv)
        df_new = pd.concat([df_old, df_new], ignore_index=True)
    df_new.to_csv(summary_csv, index=False, encoding="utf-8-sig")

    # 同一モデルにおける Free vs Constrained 対応統計検定
    if "free" in samples_by_decoder and "constrained" in samples_by_decoder:
        paired = compare_paired_sample_records(
            samples_by_decoder["free"],
            samples_by_decoder["constrained"],
            label_a=f"{run_slug}_free",
            label_b=f"{run_slug}_constrained",
        )
        with open(os.path.join(run_out_dir, "paired_stats_free_vs_constrained.json"), "w", encoding="utf-8") as f:
            json.dump(paired, f, ensure_ascii=False, indent=2)

    meta = collect_reproducibility_metadata(
        base_dir=BASE_DIR,
        script_name="vla/vla-scripts/experiment_numeric_vla.py",
        config={
            **vars(args),
            "run_slug": run_slug,
            "lora_target_modules": UNIFIED_LORA_TARGET_MODULES,
            "trainable_params": trainable_params,
            "total_params": total_params,
            "train_time_sec": train_time_sec,
            "peak_vram_mb": peak_vram_mb,
            "avg_input_tokens": avg_input_tokens,
        },
        dataset_files={
            "train_jsonl": os.path.join(args.data_root_dir, jsonl_name),
            "test_jsonl": os.path.join(args.data_root_dir, "test.jsonl"),
            "dataset_statistics": os.path.join(args.data_root_dir, "dataset_statistics.json"),
        },
        norm_stats=norm_stats,
    )
    with open(os.path.join(run_out_dir, "run_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    with open(os.path.join(run_out_dir, "COMPLETED.json"), "w", encoding="utf-8") as f:
        json.dump({"run_slug": run_slug, "finished_utc": datetime.now(timezone.utc).isoformat()}, f, indent=2)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="Priority 3: 入力モダリティ比較アブレーション (image_only / numeric_only / image_plus_numeric)")
    parser.add_argument("--vla_path", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--input_mode", choices=["image_only", "numeric_only", "image_plus_numeric"], default="numeric_only")
    parser.add_argument("--shots_per_class", type=int, default=1, help="1 / 3 / 5 / 0(=全件)")
    parser.add_argument("--max_steps", type=int, default=360, help="既定360（既存実験と統一）")
    parser.add_argument("--grad_accumulation_steps", type=int, default=4)
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval_both_decoders", action="store_true", help="Free と Constrained の両方で評価する")
    parser.add_argument("--resume", action="store_true", help="COMPLETED.json が存在する完了済み条件をスキップして再開する")
    parser.add_argument("--overwrite", action="store_true", help="既存ディレクトリがある場合でも上書きする")
    parser.add_argument("--max_test_samples", type=int, default=0)
    parser.add_argument("--no_quantization", action="store_true")
    parser.add_argument("--data_root_dir", default=os.path.join(BASE_DIR, "data", "vla_uhand_jsl"))
    parser.add_argument("--weights_dir", default=os.path.join(BASE_DIR, "vla", "weights_ablation"))
    parser.add_argument("--out_dir", default=os.path.join(BASE_DIR, "vla", "eval_results_numeric_ablation"))
    args = parser.parse_args()
    run_ablation(args)


if __name__ == "__main__":
    main()
