"""Priority 4 アブレーション実験: VLA への数値骨格入力 vs 骨格画像入力の比較 (`experiment_numeric_vla.py`).

目的:
  Phase 2 ベースライン比較で「MLP (3D骨格80次元) が 1-shot 74.9% で VLA (骨格画像 21.0%) を大きく上回った」
  原因が、(a) モデル構造の差 なのか (b) 3D骨格を224x224画像に変換した際の情報損失 なのかを切り分ける。

設計（既存データ・既存重み・既存評価結果は一切変更しない完全分離実行）:
  - 同一バックボーン: Qwen/Qwen2.5-VL-3B-Instruct + QLoRA (rank=16)
  - 同一 ActionTokenizer (256ビン) + 同一 dataset_statistics.json + 同一データ分割
  - 入力モダリティのみを切り替えて比較:
      1. `numeric_only`: 画像なし。MediaPipe 3D骨格の数値特徴をコンパクトなテキストとして入力
      2. `image_plus_numeric`: 224x224骨格画像 + 数値骨格テキストの両方を入力
    （※ `image_only` は Phase 1 の既存結果をそのまま比較対象として使用）

出力先:
  - 重み: `vla/weights_ablation/` (Git 除外)
  - 評価: `vla/eval_results_numeric_ablation/`

使い方 (Colab L4 推奨):
  python vla/vla-scripts/experiment_numeric_vla.py --input_mode numeric_only --shots_per_class 1 --max_steps 180
  python vla/vla-scripts/experiment_numeric_vla.py --input_mode image_plus_numeric --shots_per_class 1 --max_steps 180
"""
from __future__ import annotations

import argparse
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
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration, get_cosine_schedule_with_warmup

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VLA_DIR = os.path.join(BASE_DIR, "vla")
SRC_DIR = os.path.join(BASE_DIR, "src")
for p in (VLA_DIR, SRC_DIR, os.path.join(SRC_DIR, "viewer"), os.path.join(VLA_DIR, "vla-scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from bridge_vla import compute_finger_flexion_angles
from prepare_dataset import load_active_hand_sequence
from prismatic.vla.action_tokenizer import ActionTokenizer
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
    unnormalize_action,
)


def extract_numeric_skeleton_text(csv_path: str) -> str:
    """MediaPipe 3D骨格CSVから、VLA入力用のコンパクトな数値骨格テキストを生成する（約80トークン）。"""
    seq = load_active_hand_sequence(csv_path)
    mid = seq[len(seq) // 2].copy()
    wrist = mid[0]
    rel = mid - wrist
    scale = float(np.linalg.norm(rel[9]) + 1e-6)
    rel = rel / scale

    bends = compute_finger_flexion_angles(mid)
    vx, vy = float(rel[9, 0]), float(rel[9, 1])
    wrist_deg = float(np.clip(90.0 + (np.degrees(np.arctan2(vx, -vy)) * 0.65), 10.0, 170.0))

    # 指先5点(4,8,12,16,20)とPIP関節5点(3,6,10,14,18)の正規化3D座標 + 軌跡移動量
    tips = [4, 8, 12, 16, 20]
    tip_names = ("T", "I", "M", "R", "P")
    tip_strs = [f"{nm}({rel[idx,0]:+.2f},{rel[idx,1]:+.2f},{rel[idx,2]:+.2f})" for nm, idx in zip(tip_names, tips)]

    delta = (seq[-1, 8] - seq[0, 8]) / scale if len(seq) >= 2 else np.zeros(3)
    disp = float(np.linalg.norm(delta))

    return (
        f"3D骨格数値: 屈曲率=[{bends[0]:.0f},{bends[1]:.0f},{bends[2]:.0f},{bends[3]:.0f},{bends[4]:.0f}]% "
        f"手首角={wrist_deg:.0f}deg "
        f"指先正規化座標={' '.join(tip_strs)} "
        f"移動量=({delta[0]:+.2f},{delta[1]:+.2f},norm={disp:.2f})"
    )


def build_numeric_prompt(instruction: str, numeric_text: str, include_image: bool) -> str:
    header = "画像と3D骨格数値から" if include_image else "以下の3D骨格数値から"
    return (
        f"{header}{instruction}\n"
        f"{numeric_text}\n"
        "出力形式: 手話:<ひらがな1文字> 動作:<6軸アクショントークン>"
    )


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


def _extract_strict_action(
    tokenizer: Any,
    action_tokenizer: ActionTokenizer,
    gen_ids: np.ndarray,
) -> Tuple[np.ndarray, List[int], bool, int, List[str]]:
    base_vocab = action_tokenizer.vocab_size
    begin_idx = action_tokenizer.action_token_begin_idx
    eos_ids = {int(t) for t in (tokenizer.eos_token_id, tokenizer.pad_token_id) if t is not None}
    for tok_str in ("<|im_end|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(tok_str)
        if isinstance(tid, int) and tid >= 0:
            eos_ids.add(tid)

    prefix_cands = [tokenizer.encode(s, add_special_tokens=False) for s in (" 動作:", "動作:", " 動作：", "動作：")]
    prefix_cands = [p for p in prefix_cands if p]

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


def run_ablation(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    include_image = (args.input_mode == "image_plus_numeric")
    shot_tag = "all" if args.shots_per_class <= 0 else f"{args.shots_per_class}shot"
    jsonl_name = "train_all.jsonl" if args.shots_per_class <= 0 else f"fewshot_{args.shots_per_class}.jsonl"
    train_rows = _load_jsonl(os.path.join(args.data_root_dir, jsonl_name))
    test_rows = _load_jsonl(os.path.join(args.data_root_dir, "test.jsonl"))
    if args.max_test_samples > 0:
        test_rows = test_rows[: args.max_test_samples]

    norm_stats = load_dataset_statistics(args.data_root_dir)
    os.makedirs(args.weights_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)

    run_slug = f"{args.input_mode}_{shot_tag}_s{args.seed}"
    adapter_out = os.path.join(args.weights_dir, run_slug)

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    use_4bit = (device.type == "cuda") and (not args.no_quantization)
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    print(f"=== Priority 4 アブレーション開始: {run_slug} (device={device}, 4bit={use_4bit}) ===")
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
    model.gradient_checkpointing_enable()

    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    if include_image:
        target_modules += ["qkv", "proj", "fc1", "fc2"]

    lora_cfg = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_rank * 2,
        lora_dropout=0.05,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # 骨格数値テキストの事前キャッシュ
    num_cache: Dict[str, str] = {}
    for rec in train_rows + test_rows:
        src = rec["source_csv"]
        if src not in num_cache:
            num_cache[src] = extract_numeric_skeleton_text(src)

    eos_id = tokenizer.eos_token_id
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.learning_rate, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=max(5, args.max_steps // 10), num_training_steps=args.max_steps)

    model.train()
    opt.zero_grad()
    t_start = time.time()
    for step in range(1, args.max_steps + 1):
        step_loss = 0.0
        for _ in range(args.grad_accumulation_steps):
            rec = random.choice(train_rows)
            p_text = build_numeric_prompt(rec["instruction"], num_cache[rec["source_csv"]], include_image=include_image)
            img_p = os.path.join(args.data_root_dir, rec["image"]) if include_image else None
            base_inputs = _prepare_chat_inputs(processor, p_text, img_p, device)

            prefix_ids = tokenizer.encode(f"手話:{rec['kana']} 動作:", add_special_tokens=False)
            gt_norm = normalize_action(np.asarray(rec["action"], dtype=np.float32), norm_stats, unnorm_key=DEFAULT_UNNORM_KEY)
            act_ids = action_tokenizer.encode_actions_to_token_ids(gt_norm).tolist()
            ans_ids = prefix_ids + act_ids + ([eos_id] if eos_id is not None else [])

            inp_ids = base_inputs["input_ids"]
            prompt_len = inp_ids.shape[1]
            ans_t = torch.tensor([ans_ids], dtype=inp_ids.dtype, device=device)
            full_ids = torch.cat([inp_ids, ans_t], dim=1)
            full_mask = torch.ones_like(full_ids)
            labels = full_ids.clone()
            labels[:, :prompt_len] = -100

            fwd_kwargs = {k: v for k, v in base_inputs.items() if k not in ("input_ids", "attention_mask")}
            out = model(input_ids=full_ids, attention_mask=full_mask, labels=labels, **fwd_kwargs)
            loss = out.loss / args.grad_accumulation_steps
            loss.backward()
            step_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad()

        if step % 20 == 0 or step == args.max_steps:
            print(f"[{run_slug}] Step {step:3d}/{args.max_steps} | loss={step_loss:.4f} | {time.time() - t_start:.1f}s")

    os.makedirs(adapter_out, exist_ok=True)
    model.save_pretrained(adapter_out)

    # 自由生成による厳密評価
    model.eval()
    sample_records: List[Dict[str, Any]] = []
    with torch.inference_mode():
        for i, rec in enumerate(test_rows):
            p_text = build_numeric_prompt(rec["instruction"], num_cache[rec["source_csv"]], include_image=include_image)
            img_p = os.path.join(args.data_root_dir, rec["image"]) if include_image else None
            inputs = _prepare_chat_inputs(processor, p_text, img_p, device)
            prompt_len = int(inputs["input_ids"].shape[1])

            t0 = time.time()
            out_ids = model.generate(**inputs, max_new_tokens=24, do_sample=False)
            latency = time.time() - t0

            gen_ids = out_ids[0, prompt_len:].detach().cpu().numpy()
            decoded = tokenizer.decode(gen_ids, skip_special_tokens=True)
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
    save_sample_predictions(
        ev["samples"],
        os.path.join(args.out_dir, f"samples_{run_slug}.csv"),
        os.path.join(args.out_dir, f"samples_{run_slug}.json"),
    )
    for cm_lang in ("ja", "en"):
        save_confusion_matrix_outputs(
            np.asarray(ev["confusion_matrix_46x46"], dtype=np.int64),
            np.asarray(ev["confusion_matrix_46x47"], dtype=np.int64),
            title_prefix=f"VLA-Ablation [{run_slug}]",
            out_dir=os.path.join(args.out_dir, "confusion_matrices"),
            slug=run_slug,
            lang=cm_lang,
        )
        plot_per_axis_errors(
            [(run_slug, ev)],
            os.path.join(args.out_dir, f"per_axis_{run_slug}_{cm_lang}.png"),
            lang=cm_lang,
        )

    mod_desc = (
        "224x224骨格画像 + 3D骨格数値テキスト -> Qwen2.5-VL-3B QLoRA"
        if include_image
        else "3D骨格数値テキストのみ（画像なし） -> Qwen2.5-VL-3B QLoRA"
    )
    row = flatten_summary_row(
        model_name=f"Qwen2.5-VL-3B ({args.input_mode})",
        condition=shot_tag,
        input_modality=mod_desc,
        eval_dict=ev,
        seed=args.seed,
        extra={"max_steps": args.max_steps, "adapter_dir": adapter_out},
    )
    summary_csv = os.path.join(args.out_dir, "ablation_numeric_vla_summary.csv")
    df_new = pd.DataFrame([row])
    if os.path.exists(summary_csv):
        df_old = pd.read_csv(summary_csv)
        df_new = pd.concat([df_old, df_new], ignore_index=True)
    df_new.to_csv(summary_csv, index=False, encoding="utf-8-sig")

    meta = collect_reproducibility_metadata(
        base_dir=BASE_DIR,
        script_name="vla/vla-scripts/experiment_numeric_vla.py",
        config=vars(args),
        norm_stats=norm_stats,
    )
    with open(os.path.join(args.out_dir, f"run_metadata_{run_slug}.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(
        f"\n=== 完了 [{run_slug}] ===\n"
        f"  文字正答率: {ev['overall']['character_accuracy']['pct']}% | "
        f"5指MAE: {ev['overall']['finger_mae_pct']['mean']}%pt | "
        f"全6軸±10成功率: {ev['overall']['tol10_all6']['pct']}% | "
        f"無効率: {ev['overall']['invalid_rates']['overall_invalid_rate_pct']}%"
    )
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="Priority 4: 数値骨格入力 VLA アブレーション実験")
    parser.add_argument("--vla_path", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--input_mode", choices=["numeric_only", "image_plus_numeric"], default="numeric_only")
    parser.add_argument("--shots_per_class", type=int, default=1, help="1 / 3 / 5 / 0(=全件)")
    parser.add_argument("--max_steps", type=int, default=180)
    parser.add_argument("--grad_accumulation_steps", type=int, default=4)
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=4e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_test_samples", type=int, default=0)
    parser.add_argument("--no_quantization", action="store_true")
    parser.add_argument("--data_root_dir", default=os.path.join(BASE_DIR, "data", "vla_uhand_jsl"))
    parser.add_argument("--weights_dir", default=os.path.join(BASE_DIR, "vla", "weights_ablation"))
    parser.add_argument("--out_dir", default=os.path.join(BASE_DIR, "vla", "eval_results_numeric_ablation"))
    args = parser.parse_args()
    run_ablation(args)


if __name__ == "__main__":
    main()
