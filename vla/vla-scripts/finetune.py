"""OpenVLA 互換 LoRA ファインチューニングスクリプト (`vla-scripts/finetune.py`).

本家 OpenVLA (`vla-scripts/finetune.py`) の `FinetuneConfig` および `finetune(cfg)` と
同じ設定名・学習ループ・評価指標 (`action_accuracy`, `action_l1_loss`) を採用しています。

# [MODIFIED from OpenVLA]
# 1. Colab Pro (CUDA + 4bit QLoRA) と Mac Apple Silicon (MPS + fp16) の両方で自動切替して動作
# 2. `shots_per_class` (1 / 3 / 5 / None=全件) を指定して少数データ効率実験をそのまま回せる
# 3. 学習後に LoRA アダプタ (約30〜60MB) と `dataset_statistics.json` を `run_dir` に保存
#    → そのまま Mac の dashboard.py から `UHandVLA.predict_action()` で推論可能

実行例 (Mac ローカル / Colab Pro 共通):
  python vla/vla-scripts/finetune.py --shots_per_class 3 --max_steps 180
"""
import argparse
import dataclasses
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VLA_DIR = os.path.join(BASE_DIR, "vla")
if VLA_DIR not in sys.path:
    sys.path.insert(0, VLA_DIR)

from modeling_uhand_vla import DEFAULT_BASE_VLM, select_best_device
from prismatic.vla.action_tokenizer import ActionTokenizer
from prismatic.vla.datasets.sign_vla_dataset import (
    IGNORE_INDEX,
    PaddedCollatorForActionPrediction,
    SignVLADataset,
)
from prismatic.vla.materialization import (
    DEFAULT_UNNORM_KEY,
    load_dataset_statistics,
    save_dataset_statistics,
    unnormalize_action,
)


@dataclass
class FinetuneConfig:
    # --- 本家 OpenVLA `FinetuneConfig` と完全互換の設定名 ---
    vla_path: str = DEFAULT_BASE_VLM                          # ベース VLM (Qwen2.5-VL-3B or 7B)
    data_root_dir: Path = Path(os.path.join(BASE_DIR, "data", "vla_uhand_jsl"))
    dataset_name: str = DEFAULT_UNNORM_KEY                    # "uhand_jsl"
    run_root_dir: Path = Path(os.path.join(BASE_DIR, "vla", "weights"))
    adapter_tmp_dir: Path = Path(os.path.join(BASE_DIR, "vla", "weights", "adapter_tmp"))

    batch_size: int = 2
    max_steps: int = 200
    save_steps: int = 100
    learning_rate: float = 2e-4
    grad_accumulation_steps: int = 4
    image_aug: bool = False

    # LoRA / PEFT 設定（本家 OpenVLA と同命名）
    use_lora: bool = True
    lora_rank: int = 16
    lora_dropout: float = 0.05
    use_quantization: bool = True                             # CUDA時は4bit QLoRA、Mac MPS時は自動でfp16
    merge_lora_weights: bool = False

    # --- [MODIFIED from OpenVLA] 本研究の少数データ・双方向手話拡張パラメータ ---
    mode: str = "bidirectional"                               # "bidirectional" | "action_only"
    shots_per_class: Optional[int] = 3                        # 1 / 3 / 5 / None(全件)
    run_id_note: Optional[str] = None


def compute_openvla_batch_metrics(
    logits: torch.Tensor,
    labels: torch.Tensor,
    action_tokenizer: ActionTokenizer,
    norm_stats: Dict[str, Any],
    unnorm_key: str,
) -> Dict[str, float]:
    """本家 OpenVLA と同じ `action_accuracy` と `action_l1_loss` を算出する。"""
    # 次トークン予測のため 1 ステップシフト
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]

    action_mask = (shift_labels > action_tokenizer.action_token_begin_idx) & (
        shift_labels < action_tokenizer._base_vocab_size
    )
    if not bool(action_mask.any().item()):
        return {"action_accuracy": 0.0, "action_l1_loss": 0.0, "uhand_mae_pct": 0.0}

    pred_ids = shift_logits.argmax(dim=-1)[action_mask].detach().cpu().numpy()
    gt_ids = shift_labels[action_mask].detach().cpu().numpy()

    action_accuracy = float((pred_ids == gt_ids).mean())

    pred_cont = action_tokenizer.decode_token_ids_to_actions(pred_ids)
    gt_cont = action_tokenizer.decode_token_ids_to_actions(gt_ids)
    action_l1_loss = float(np.abs(pred_cont - gt_cont).mean())

    # uHand 物理値 (%) 換算のおおよその誤差 ([-1, 1] -> [0, 100] なので x50)
    uhand_mae_pct = action_l1_loss * 50.0
    return {
        "action_accuracy": round(action_accuracy, 4),
        "action_l1_loss": round(action_l1_loss, 4),
        "uhand_mae_pct": round(uhand_mae_pct, 2),
    }


def finetune(cfg: FinetuneConfig) -> Dict[str, Any]:
    """本家 OpenVLA 互換の `finetune(cfg)` エントリーポイント."""
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    device = select_best_device()
    use_4bit = cfg.use_quantization and (device == "cuda")

    shot_tag = f"{cfg.shots_per_class}shot" if cfg.shots_per_class else "all"
    model_short = cfg.vla_path.split("/")[-1]
    exp_id = f"{model_short}+{cfg.dataset_name}+{shot_tag}+r{cfg.lora_rank}"
    if cfg.run_id_note:
        exp_id += f"--{cfg.run_id_note}"
    run_dir = Path(cfg.run_root_dir) / exp_id
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== OpenVLA互換 LoRA学習開始 ===")
    print(f"  Device     : {device} (4-bit QLoRA: {use_4bit})")
    print(f"  Base VLM   : {cfg.vla_path}")
    print(f"  Mode       : {cfg.mode} / Shots: {shot_tag}")
    print(f"  Output Dir : {run_dir}")

    # 1. ベース VLM とプロセッサ読み込み
    use_bf16 = (device == "mps") or (device == "cuda" and torch.cuda.is_bf16_supported())
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

    load_kwargs: Dict[str, Any] = {}
    if use_4bit:
        from transformers import BitsAndBytesConfig
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )
        load_kwargs["device_map"] = "auto"
    else:
        load_kwargs["torch_dtype"] = compute_dtype if device in ("cuda", "mps") else torch.float32

    processor = AutoProcessor.from_pretrained(cfg.vla_path)
    vla = Qwen2_5_VLForConditionalGeneration.from_pretrained(cfg.vla_path, **load_kwargs)
    if not use_4bit:
        vla.to(device)

    vla.config.use_cache = False
    if use_4bit:
        vla = prepare_model_for_kbit_training(vla)

    # 2. LoRA (PEFT) を適用（言語側＋Vision Encoder＋Merger すべてに LoRA を挿入）
    if cfg.use_lora:
        lora_config = LoraConfig(
            r=cfg.lora_rank,
            lora_alpha=min(cfg.lora_rank * 2, 32),
            lora_dropout=cfg.lora_dropout,
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
                # [MODIFIED from OpenVLA] 骨格画像の特徴認識を強化するため Vision Encoder & Merger にも LoRA 適用
                "qkv", "proj", "merger.mlp.0", "merger.mlp.2",
            ],
            init_lora_weights="gaussian",
            bias="none",
            task_type="CAUSAL_LM",
        )
        vla = get_peft_model(vla, lora_config)
        if not use_4bit:
            if hasattr(vla, "enable_input_require_grads"):
                vla.enable_input_require_grads()
            if hasattr(vla, "gradient_checkpointing_enable"):
                vla.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        vla.print_trainable_parameters()

    trainable_params = sum(p.numel() for p in vla.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in vla.parameters())
    trainable_pct = 100.0 * trainable_params / max(1, total_params)

    # 3. ActionTokenizer & Dataset 準備
    action_tokenizer = ActionTokenizer(processor.tokenizer)
    data_root = Path(cfg.data_root_dir)
    norm_stats = load_dataset_statistics(str(data_root))

    if cfg.shots_per_class in (1, 3, 5) and (data_root / f"fewshot_{cfg.shots_per_class}.jsonl").exists():
        train_jsonl = str(data_root / f"fewshot_{cfg.shots_per_class}.jsonl")
        shots_arg = None
    else:
        train_jsonl = str(data_root / "train_all.jsonl")
        shots_arg = cfg.shots_per_class

    vla_dataset = SignVLADataset(
        jsonl_path=train_jsonl,
        image_root=str(data_root),
        action_tokenizer=action_tokenizer,
        norm_stats=norm_stats,
        unnorm_key=cfg.dataset_name,
        mode=cfg.mode,
        shots_per_class=shots_arg,
    )
    collator = PaddedCollatorForActionPrediction(processor=processor, ignore_index=IGNORE_INDEX)
    dataloader = DataLoader(
        vla_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=collator,
    )

    from transformers import get_cosine_schedule_with_warmup

    optimizer = AdamW([p for p in vla.parameters() if p.requires_grad], lr=cfg.learning_rate, weight_decay=0.01)
    warmup_steps = max(5, cfg.max_steps // 15)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=cfg.max_steps
    )

    # 4. 学習ループ（勾配累積＋本家互換メトリクス記録）
    vla.train()
    t_start = time.time()
    history: List[Dict[str, Any]] = []
    global_step = 0
    micro_step = 0
    optimizer.zero_grad()

    while global_step < cfg.max_steps:
        for batch in dataloader:
            if global_step >= cfg.max_steps:
                break
            micro_step += 1
            model_batch = {
                k: v.to(vla.device)
                for k, v in batch.items()
                if k not in ("raw_actions", "action_token_ids")
            }

            outputs = vla(**model_batch)
            loss = outputs.loss / cfg.grad_accumulation_steps
            loss.backward()

            if micro_step % cfg.grad_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(vla.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step == 1 or global_step % 5 == 0 or global_step == cfg.max_steps:
                    metrics = compute_openvla_batch_metrics(
                        outputs.logits,
                        model_batch["labels"],
                        action_tokenizer,
                        norm_stats,
                        cfg.dataset_name,
                    )
                    log_row = {
                        "step": global_step,
                        "loss": round(float(outputs.loss.item()), 4),
                        **metrics,
                        "elapsed_sec": round(time.time() - t_start, 1),
                    }
                    history.append(log_row)
                    print(
                        f"[Step {global_step:4d}/{cfg.max_steps}] "
                        f"loss={log_row['loss']:.4f} | "
                        f"action_acc={log_row['action_accuracy']*100:.1f}% | "
                        f"l1={log_row['action_l1_loss']:.4f} (~{log_row['uhand_mae_pct']:.1f}%) | "
                        f"{log_row['elapsed_sec']}s"
                    )

                if cfg.save_steps > 0 and global_step % cfg.save_steps == 0 and global_step < cfg.max_steps:
                    ckpt_dir = run_dir / f"checkpoint-{global_step}"
                    vla.save_pretrained(str(ckpt_dir))
                    save_dataset_statistics(norm_stats, str(ckpt_dir))

    # 5. 最終 LoRA アダプタ＋統計ファイル＋学習ログを保存
    vla.save_pretrained(str(run_dir))
    save_dataset_statistics(norm_stats, str(run_dir))

    # dashboard.py から自動検出できるよう最新アダプタへのメタ情報も保存
    latest_meta = {
        "exp_id": exp_id,
        "adapter_dir": str(run_dir),
        "base_model_id": cfg.vla_path,
        "dataset_name": cfg.dataset_name,
        "mode": cfg.mode,
        "shots_per_class": cfg.shots_per_class,
        "num_train_samples": len(vla_dataset),
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": round(trainable_pct, 4),
        "training_time_sec": round(time.time() - t_start, 1),
        "final_metrics": history[-1] if history else {},
        "config": {k: str(v) for k, v in dataclasses.asdict(cfg).items()},
    }
    with open(run_dir / "train_summary.json", "w", encoding="utf-8") as f:
        json.dump({**latest_meta, "history": history}, f, ensure_ascii=False, indent=2)
    with open(Path(cfg.run_root_dir) / "latest_adapter.json", "w", encoding="utf-8") as f:
        json.dump(latest_meta, f, ensure_ascii=False, indent=2)

    print(f"=== 学習完了: {run_dir} ({latest_meta['training_time_sec']}秒, 学習パラメータ {trainable_pct:.2f}%) ===")
    return latest_meta


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenVLA 互換 LoRA ファインチューニング (uHand 手話 VLA)")
    parser.add_argument("--vla_path", default=DEFAULT_BASE_VLM)
    parser.add_argument("--data_root_dir", default=os.path.join(BASE_DIR, "data", "vla_uhand_jsl"))
    parser.add_argument("--dataset_name", default=DEFAULT_UNNORM_KEY)
    parser.add_argument("--run_root_dir", default=os.path.join(BASE_DIR, "vla", "weights"))
    parser.add_argument("--shots_per_class", type=int, default=3, help="0を指定すると全学習データを使用")
    parser.add_argument("--mode", choices=["bidirectional", "action_only"], default="bidirectional")
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accumulation_steps", type=int, default=4)
    parser.add_argument("--max_steps", type=int, default=200)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--no_quantization", action="store_true")
    parser.add_argument("--run_id_note", default=None)
    args = parser.parse_args()

    cfg = FinetuneConfig(
        vla_path=args.vla_path,
        data_root_dir=Path(args.data_root_dir),
        dataset_name=args.dataset_name,
        run_root_dir=Path(args.run_root_dir),
        shots_per_class=(None if args.shots_per_class <= 0 else args.shots_per_class),
        mode=args.mode,
        batch_size=args.batch_size,
        grad_accumulation_steps=args.grad_accumulation_steps,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        lora_rank=args.lora_rank,
        use_quantization=(not args.no_quantization),
        run_id_note=args.run_id_note,
    )
    finetune(cfg)


if __name__ == "__main__":
    main()
