"""Qwen preparation and the explicit PyTorch training loop."""

from __future__ import annotations

import json
import math
import random
from itertools import batched
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, NotRequired, TypedDict

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model

from . import models
from .evaluate import CorpusRow

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizerBase

    from .experiment import ExperimentConfig, ExperimentResult


class TrainingSettings(TypedDict):
    sample_size: int
    epochs: int
    micro_batch_size: int
    gradient_accumulation_steps: int
    max_seq_length: int
    lora_rank: int
    lora_alpha: int
    learning_rate: float
    warmup_timing_updates: int


DEFAULT_TRAINING: TrainingSettings = {
    "sample_size": 256,
    "epochs": 1,
    "micro_batch_size": 1,
    "gradient_accumulation_steps": 4,
    "max_seq_length": 1024,
    "lora_rank": 16,
    "lora_alpha": 32,
    "learning_rate": 1e-4,
    "warmup_timing_updates": 10,
}

LORA_TARGETS = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


class TrainingExample(TypedDict):
    id: str
    input_ids: list[int]
    labels: list[int]
    completion_tokens: NotRequired[int]
    prompt_tokens: NotRequired[int]
    target: NotRequired[str]


def _save_json(path: str | Path, payload: object) -> None:
    Path(path).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _prepare_example(
    row: CorpusRow, tokenizer: PreTrainedTokenizerBase, max_length: int
) -> TrainingExample:
    text = row["text"]
    mentions = dict.fromkeys(
        (span["text"], span["label"])
        for span in sorted(row["spans"], key=lambda span: span["start"])
    )
    target_entities = [{"text": value, "label": label} for value, label in mentions]

    target = json.dumps(target_entities, ensure_ascii=False, separators=(",", ":"))
    prompt_ids = tokenizer.apply_chat_template(
        [
            {"role": "system", "content": models.EXTRACTION_INSTRUCTIONS},
            *models.EXTRACTION_EXAMPLE,
            {"role": "user", "content": text},
        ],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=False,
    )
    completion_ids = tokenizer.encode(target, add_special_tokens=False) + [
        tokenizer.eos_token_id
    ]
    input_ids = prompt_ids + completion_ids
    if len(input_ids) > max_length:
        raise ValueError(
            f"{row['id']}: {len(input_ids)} tokens exceeds max_seq_length={max_length}; nothing was truncated"
        )
    return {
        "id": row["id"],
        "input_ids": input_ids,
        "labels": [-100] * len(prompt_ids) + completion_ids,
        "completion_tokens": len(completion_ids),
        "prompt_tokens": len(prompt_ids),
        "target": target,
    }


def _collate(
    examples: tuple[TrainingExample, ...], pad_token_id: int, device: torch.device
) -> dict[str, torch.Tensor]:
    max_len = max(len(ex["input_ids"]) for ex in examples)
    input_ids, labels, attention_mask = [], [], []
    for ex in examples:
        pad = max_len - len(ex["input_ids"])
        input_ids.append(ex["input_ids"] + [pad_token_id] * pad)
        labels.append(ex["labels"] + [-100] * pad)
        attention_mask.append([1] * len(ex["input_ids"]) + [0] * pad)
    return {
        "input_ids": torch.tensor(input_ids, device=device),
        "labels": torch.tensor(labels, device=device),
        "attention_mask": torch.tensor(attention_mask, device=device),
    }


def train_qwen(
    config: ExperimentConfig, rows: list[CorpusRow], output_dir: Path
) -> ExperimentResult:
    settings = config["training"]
    torch.manual_seed(config["seed"])

    model, tokenizer = models.load_qwen_weights(config["model_path"])
    examples = [
        _prepare_example(row, tokenizer, settings["max_seq_length"]) for row in rows
    ]

    model = (
        PeftModel.from_pretrained(
            model, config["adapter_path"], is_trainable=True, local_files_only=True
        )
        if config.get("adapter_path")
        else get_peft_model(
            model,
            LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                target_modules=LORA_TARGETS,
                r=settings["lora_rank"],
                lora_alpha=settings["lora_alpha"],
                lora_dropout=0.0,
            ),
        )
    )
    model.config.use_cache = False
    return _train(
        config,
        rows,
        examples,
        model,
        tokenizer,
        output_dir,
    )


def _train(
    config: ExperimentConfig,
    rows: list[CorpusRow],
    examples: list[TrainingExample],
    model: PreTrainedModel | PeftModel,
    tokenizer: PreTrainedTokenizerBase,
    output_dir: Path,
) -> ExperimentResult:
    """Train Qwen with token-weighted accumulation and save its adapter separately."""
    settings = config["training"]
    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    for p in trainable_params:
        p.data = p.data.float()
    model.train()

    optimizer = torch.optim.AdamW(
        trainable_params, lr=settings["learning_rate"], weight_decay=0
    )
    device = model.device
    is_mps = device.type == "mps"
    scaler = torch.amp.GradScaler(device.type, enabled=is_mps, init_scale=1024)

    output_dir.mkdir(parents=True, exist_ok=False)
    artifacts = {
        "example": str(output_dir / "learning-example.json"),
        "adapter": str(output_dir / "adapter"),
        "history": str(output_dir / "training-history.jsonl"),
        "training_summary": str(output_dir / "training-summary.json"),
    }

    microbatch_count = update_count = attempted_updates = 0
    total_examples = total_tokens = measured_updates = 0
    measured_seconds = 0.0
    sampled_allocated_bytes = sampled_driver_bytes = 0
    first_loss = last_loss = None

    group_size = settings["micro_batch_size"] * settings["gradient_accumulation_steps"]
    token_counts = {
        ex["id"]: sum(label != -100 for label in ex["labels"]) for ex in examples
    }
    if is_mps:
        torch.mps.synchronize()
    step_start = perf_counter()

    with Path(artifacts["history"]).open("w", encoding="utf-8") as history_file:
        for epoch in range(settings["epochs"]):
            epoch_examples = list(examples)
            random.Random(config["seed"] + epoch).shuffle(epoch_examples)

            for group in batched(epoch_examples, group_size):
                group_tokens = sum(token_counts[ex["id"]] for ex in group)
                optimizer.zero_grad(set_to_none=True)
                group_loss = 0.0
                microbatches = list(batched(group, settings["micro_batch_size"]))

                for micro in microbatches:
                    batch = _collate(micro, pad_token_id, device)
                    if first_loss is None:
                        _save_json(
                            artifacts["example"],
                            {
                                **micro[0],
                                "first_batch": {
                                    k: v.cpu().tolist() for k, v in batch.items()
                                },
                            },
                        )

                    with torch.autocast(
                        device.type, dtype=torch.float16, enabled=is_mps
                    ):
                        loss = model(**batch).loss

                    loss_value = float(loss.detach())
                    if not math.isfinite(loss_value):
                        history_file.write(
                            json.dumps(
                                {
                                    "epoch": epoch + 1,
                                    "status": "nonfinite_loss",
                                    "microbatches": microbatch_count,
                                }
                            )
                            + "\n"
                        )
                        history_file.flush()
                        raise ValueError(
                            "Non-finite training loss; no further optimizer update was applied."
                        )

                    if first_loss is None:
                        first_loss = loss_value

                    weight = sum(token_counts[ex["id"]] for ex in micro) / group_tokens
                    scaler.scale(loss * weight).backward()
                    group_loss += loss_value * weight
                    microbatch_count += 1

                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                if not is_mps and not torch.isfinite(grad_norm):
                    raise ValueError(
                        "Non-finite gradients; optimizer update was not applied."
                    )

                prev_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()

                updated = scaler.get_scale() >= prev_scale
                attempted_updates += 1
                update_count += int(updated)

                if is_mps:
                    torch.mps.synchronize()
                    sampled_allocated_bytes = max(
                        sampled_allocated_bytes, torch.mps.current_allocated_memory()
                    )
                    sampled_driver_bytes = max(
                        sampled_driver_bytes, torch.mps.driver_allocated_memory()
                    )

                now = perf_counter()
                elapsed, step_start = now - step_start, now

                if updated and update_count > settings["warmup_timing_updates"]:
                    measured_updates += 1
                    measured_seconds += elapsed

                last_loss = group_loss
                total_examples += len(group)
                total_tokens += group_tokens

                history_file.write(
                    json.dumps(
                        {
                            "epoch": epoch + 1,
                            "attempted_update": attempted_updates,
                            "optimizer_update": update_count,
                            "status": "updated"
                            if updated
                            else "skipped_nonfinite_gradients",
                            "examples": len(group),
                            "microbatches": len(microbatches),
                            "supervised_tokens": group_tokens,
                            "loss": group_loss,
                            "seconds": elapsed,
                            "learning_rate": settings["learning_rate"],
                            "gradient_scale": scaler.get_scale(),
                        }
                    )
                    + "\n"
                )
                history_file.flush()
                print(
                    f"Update {attempted_updates}: loss={group_loss:.4f}, "
                    f"examples={len(group)}, seconds={elapsed:.3f}",
                    flush=True,
                )

    if update_count == 0:
        raise ValueError(
            "No finite optimizer update completed; no checkpoint was saved."
        )

    summary = {
        "settings": settings,
        "selected_ids": [row["id"] for row in rows],
        "device": str(device),
        "microbatches": microbatch_count,
        "attempted_optimizer_updates": attempted_updates,
        "optimizer_updates": update_count,
        "examples_processed": total_examples,
        "supervised_tokens": total_tokens,
        "first_loss": first_loss,
        "last_loss": last_loss,
        "measured_updates": measured_updates,
        "measured_seconds": measured_seconds,
        "optimizer_updates_per_second": (
            measured_updates / measured_seconds if measured_seconds else None
        ),
        "sampled_mps_allocated_bytes": sampled_allocated_bytes,
        "sampled_mps_driver_bytes": sampled_driver_bytes,
        "memory_method": "MPS allocation and driver memory sampled after each optimizer update; not an exact peak",
        "optimizer": "AdamW",
        "weight_decay": 0,
        "gradient_clip_norm": 1.0,
        "schedule": "constant",
        "lora_targets": LORA_TARGETS,
        "lora_dropout": 0,
        "adapter_dtype": "float32",
    }
    _save_json(artifacts["training_summary"], summary)
    model.save_pretrained(artifacts["adapter"])
    tokenizer.save_pretrained(artifacts["adapter"])
    return {"status": "completed", "artifacts": artifacts, "failure_summary": {}}
