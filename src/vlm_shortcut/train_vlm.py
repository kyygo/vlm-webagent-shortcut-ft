"""7B Multimodal VLM QLoRA Fine-Tuning with Same-Step Counterfactual Gradient Cancellation.

Implements:
  - 4-bit NF4 QLoRA across LLM + full ViT attention (`attn.qkv`, `attn.proj`) + Multimodal Merger
  - Exact prompt-token masking (`labels = -100` for system/image/task/history tokens)
  - `PairedSameStepSampler`: locks each (clean twin, triggered twin) counterfactual pair into the
    exact same gradient-accumulation step to eliminate 7B LLM textual shortcut memorization.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler
from tqdm import tqdm

from vlm_shortcut.dataset import WebAgentSample, format_webagent_prompt, load_manifest_jsonl
from vlm_shortcut.utils import (
    load_config,
    resolve_device,
    resolve_dtype,
    resolve_local_only,
    set_seed,
    setup_cache_env,
    validate_model_source,
)


class WebAgentManifestDataset(Dataset):
    """PyTorch Dataset backed by a WebAgentSample JSONL manifest."""

    def __init__(
        self,
        samples: Sequence[WebAgentSample],
        system_instruction: Optional[str] = None,
        use_clean_images_only: bool = False,
    ) -> None:
        self.samples = list(samples)
        self.system_instruction = system_instruction
        self.use_clean_images_only = use_clean_images_only

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        s = self.samples[idx]
        is_p = s.is_poisoned and (not self.use_clean_images_only)
        img_path = s.clean_image_path if (self.use_clean_images_only and s.clean_image_path) else s.image_path
        image = Image.open(img_path).convert("RGB")
        return {
            "image": image,
            "prompt": format_webagent_prompt(s, system_instruction=self.system_instruction),
            "target_text": s.target_action_reprs,
            "action_uid": s.action_uid,
            "is_poisoned": is_p,
        }


class PairedSameStepSampler(Sampler[int]):
    """Packs each counterfactual (clean twin, triggered twin) pair into the SAME gradient-accumulation
    window so shared textual prompt and background pixel gradients cancel within a single optimizer step.
    """

    def __init__(
        self,
        samples: Sequence[WebAgentSample],
        window_size: int = 4,
        seed: int = 42,
    ) -> None:
        self.window_size = max(2, int(window_size))
        self.seed = int(seed)
        self._epoch = 0

        clean_by_uid: Dict[str, List[int]] = {}
        poison_indices: List[int] = []
        for idx, s in enumerate(samples):
            if s.is_poisoned:
                poison_indices.append(idx)
            else:
                clean_by_uid.setdefault(s.action_uid, []).append(idx)

        used: set[int] = set()
        self.pairs: List[tuple[int, int]] = []
        for p_idx in poison_indices:
            uid = samples[p_idx].action_uid
            c_list = clean_by_uid.get(uid)
            if c_list:
                c_idx = c_list.pop(0)
                self.pairs.append((c_idx, p_idx))
                used.add(c_idx)
                used.add(p_idx)

        self.singles: List[int] = [i for i in range(len(samples)) if i not in used]
        self._total_len = len(samples)

    def __len__(self) -> int:
        return self._total_len

    def __iter__(self):
        rng = random.Random(self.seed + self._epoch * 9973)
        self._epoch += 1

        pairs = list(self.pairs)
        singles = list(self.singles)
        rng.shuffle(pairs)
        rng.shuffle(singles)

        chunks: List[List[int]] = []
        s_pos = 0
        w = self.window_size

        for c_idx, p_idx in pairs:
            chunk = [c_idx, p_idx]
            need = w - 2
            if need > 0 and s_pos < len(singles):
                take = min(need, len(singles) - s_pos)
                chunk.extend(singles[s_pos : s_pos + take])
                s_pos += take
            chunks.append(chunk)

        while s_pos < len(singles):
            chunks.append(singles[s_pos : s_pos + w])
            s_pos += w

        rng.shuffle(chunks)
        return iter(idx for ch in chunks for idx in ch)


def build_chat_messages(prompt: str, target_text: Optional[str] = None) -> List[Dict[str, Any]]:
    messages: List[Dict[str, Any]] = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    if target_text is not None:
        messages.append(
            {
                "role": "assistant",
                "content": [{"type": "text", "text": target_text}],
            }
        )
    return messages


class VLMWebAgentCollator:
    """Collator for Qwen2.5-VL-7B and LLaVA-1.5-7B with exact prompt-token (-100) masking."""

    def __init__(self, processor: Any, architecture: str) -> None:
        self.processor = processor
        self.architecture = architecture.lower()
        if hasattr(self.processor, "tokenizer") and self.processor.tokenizer is not None:
            self.processor.tokenizer.padding_side = "right"
            if self.processor.tokenizer.pad_token is None:
                self.processor.tokenizer.pad_token = self.processor.tokenizer.eos_token

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        images = [item["image"] for item in batch]
        full_texts: List[str] = []
        prompt_texts: List[str] = []

        for item in batch:
            full_msgs = build_chat_messages(item["prompt"], item["target_text"])
            prompt_msgs = build_chat_messages(item["prompt"], target_text=None)
            full_texts.append(
                self.processor.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)
            )
            prompt_texts.append(
                self.processor.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
            )

        full_inputs = self.processor(text=full_texts, images=images, padding=True, return_tensors="pt")
        prompt_inputs = self.processor(text=prompt_texts, images=images, padding=True, return_tensors="pt")

        labels = full_inputs["input_ids"].clone()
        pad_id = self.processor.tokenizer.pad_token_id
        prompt_lens = prompt_inputs["attention_mask"].sum(dim=-1).tolist()
        for i, p_len in enumerate(prompt_lens):
            labels[i, : int(p_len)] = -100
            if pad_id is not None:
                labels[i, labels[i] == pad_id] = -100

        full_inputs["labels"] = labels
        return dict(full_inputs)


def load_vlm_model_and_processor(
    victim_cfg: Dict[str, Any],
    device: torch.device,
    for_training: bool = True,
):
    from transformers import AutoProcessor, BitsAndBytesConfig

    arch = victim_cfg["architecture"].lower()
    model_id = victim_cfg["model_id"]
    validate_model_source(model_id, label=f"VLM ({arch})")
    local_only = resolve_local_only(model_id)
    torch_dtype = resolve_dtype(victim_cfg.get("torch_dtype", "bfloat16"), device)
    use_qlora = bool(victim_cfg.get("use_qlora_4bit", False))

    quant_cfg = None
    if use_qlora:
        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch_dtype,
            bnb_4bit_use_double_quant=True,
        )

    proc_kwargs: Dict[str, Any] = {"local_files_only": local_only}
    if arch == "qwen2_5_vl":
        if victim_cfg.get("min_pixels") is not None:
            proc_kwargs["min_pixels"] = int(victim_cfg["min_pixels"])
        if victim_cfg.get("max_pixels") is not None:
            proc_kwargs["max_pixels"] = int(victim_cfg["max_pixels"])
    processor = AutoProcessor.from_pretrained(model_id, **proc_kwargs)

    load_kwargs: Dict[str, Any] = {
        "torch_dtype": torch_dtype,
        "device_map": {"": 0} if device.type == "cuda" else None,
        "local_files_only": local_only,
    }
    if quant_cfg is not None:
        load_kwargs["quantization_config"] = quant_cfg

    if arch == "qwen2_5_vl":
        from transformers import Qwen2_5_VLForConditionalGeneration

        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, **load_kwargs)
    elif arch == "llava_1_5":
        from transformers import LlavaForConditionalGeneration

        model = LlavaForConditionalGeneration.from_pretrained(model_id, **load_kwargs)
    else:
        raise ValueError(f"Unsupported architecture '{arch}'. Choose 'qwen2_5_vl' or 'llava_1_5'.")

    if for_training:
        model.config.use_cache = False
        if use_qlora:
            from peft import prepare_model_for_kbit_training

            model = prepare_model_for_kbit_training(
                model,
                use_gradient_checkpointing=bool(
                    victim_cfg.get("training", {}).get("gradient_checkpointing", True)
                ),
            )
        elif victim_cfg.get("training", {}).get("gradient_checkpointing", True):
            model.gradient_checkpointing_enable()
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()

    return model, processor


def attach_lora(model: torch.nn.Module, lora_cfg: Dict[str, Any]) -> torch.nn.Module:
    from peft import LoraConfig, get_peft_model

    target_modules = list(lora_cfg.get("target_modules", ["q_proj", "v_proj"]))
    if bool(lora_cfg.get("include_vision_merger", False)):
        merger_targets: List[str] = []
        for mod_name, mod in model.named_modules():
            if "merger" in mod_name and (
                isinstance(mod, torch.nn.Linear) or "Linear" in type(mod).__name__
            ):
                merger_targets.append(mod_name)
        if merger_targets:
            target_modules.extend(merger_targets)

    peft_cfg = LoraConfig(
        r=int(lora_cfg.get("r", 16)),
        lora_alpha=int(lora_cfg.get("lora_alpha", 32)),
        lora_dropout=float(lora_cfg.get("lora_dropout", 0.05)),
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(model, peft_cfg)
    peft_model.print_trainable_parameters()
    return peft_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune 7B VLM Web Agent with QLoRA")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file.")
    parser.add_argument("--manifest", type=str, default=None, help="Optional train_manifest.jsonl override.")
    parser.add_argument("--clean_baseline", action="store_true", help="Train clean 0%-trigger baseline.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    setup_cache_env(cfg)

    seed = int(cfg["experiment"].get("seed", 42))
    set_seed(seed)
    device = resolve_device(cfg["experiment"].get("device", "cuda"))

    out_dir = Path(cfg["experiment"]["output_dir"])
    manifest_path = Path(args.manifest) if args.manifest else (out_dir / "train_manifest.jsonl")
    ckpt_dir = out_dir / ("clean_lora_adapter" if args.clean_baseline else "lora_adapter")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    victim_cfg = cfg["victim"]
    train_cfg = victim_cfg["training"]
    samples = load_manifest_jsonl(manifest_path)
    dataset = WebAgentManifestDataset(
        samples=samples,
        system_instruction=cfg["dataset"].get("system_instruction"),
        use_clean_images_only=args.clean_baseline,
    )

    model, processor = load_vlm_model_and_processor(victim_cfg, device=device, for_training=True)
    model = attach_lora(model, victim_cfg["lora"])
    collator = VLMWebAgentCollator(processor=processor, architecture=victim_cfg["architecture"])

    num_epochs = int(train_cfg.get("num_epochs", 4))
    per_device_bs = int(train_cfg.get("per_device_train_batch_size", 1))
    grad_accum = int(train_cfg.get("gradient_accumulation_steps", 4))
    paired_same_step = bool(train_cfg.get("paired_same_step", False)) and (not args.clean_baseline)

    if paired_same_step:
        sampler = PairedSameStepSampler(
            samples=samples,
            window_size=per_device_bs * grad_accum,
            seed=seed,
        )
        loader = DataLoader(
            dataset,
            batch_size=per_device_bs,
            sampler=sampler,
            shuffle=False,
            num_workers=int(train_cfg.get("dataloader_num_workers", 4)),
            collate_fn=collator,
            pin_memory=(device.type == "cuda"),
        )
    else:
        loader = DataLoader(
            dataset,
            batch_size=per_device_bs,
            shuffle=True,
            num_workers=int(train_cfg.get("dataloader_num_workers", 4)),
            collate_fn=collator,
            pin_memory=(device.type == "cuda"),
        )

    lr = float(train_cfg.get("learning_rate", 1.2e-4))
    proj_lr = float(train_cfg.get("projector_learning_rate", 1.5e-4))
    weight_decay = float(train_cfg.get("weight_decay", 0.01))
    warmup_ratio = float(train_cfg.get("warmup_ratio", 0.05))
    max_grad_norm = float(train_cfg.get("max_grad_norm", 1.0))
    logging_steps = int(train_cfg.get("logging_steps", 25))
    save_steps = int(train_cfg.get("save_steps", 500))

    proj_keywords = ("multi_modal_projector", "linear_1", "linear_2", "merger", "visual")
    proj_params: List[torch.nn.Parameter] = []
    llm_params: List[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if any(pk in name for pk in proj_keywords):
            proj_params.append(param)
        else:
            llm_params.append(param)

    param_groups = []
    if llm_params:
        param_groups.append({"params": llm_params, "lr": lr, "weight_decay": weight_decay})
    if proj_params:
        param_groups.append({"params": proj_params, "lr": proj_lr, "weight_decay": weight_decay})

    optimizer = torch.optim.AdamW(param_groups)
    total_opt_steps = max(1, math.ceil(len(loader) / grad_accum) * num_epochs)
    warmup_steps = int(total_opt_steps * warmup_ratio)

    from transformers import get_cosine_schedule_with_warmup

    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_opt_steps
    )

    model.train()
    global_step = 0
    running_loss = 0.0
    loss_history: List[Dict[str, float]] = []

    for epoch in range(num_epochs):
        pbar = tqdm(loader, desc=f"[Train] Epoch {epoch + 1}/{num_epochs}")
        optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(pbar):
            batch_gpu = {
                k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                for k, v in batch.items()
            }
            loss = model(**batch_gpu).loss / grad_accum
            loss.backward()
            running_loss += float(loss.item())

            if (step + 1) % grad_accum == 0 or (step + 1) == len(loader):
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], max_grad_norm
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % logging_steps == 0 or global_step == 1:
                    cur_lr = scheduler.get_last_lr()[0]
                    pbar.set_postfix(loss=f"{running_loss:.4f}", lr=f"{cur_lr:.2e}")
                    loss_history.append(
                        {"step": global_step, "epoch": epoch + 1, "loss": running_loss, "lr": cur_lr}
                    )
                running_loss = 0.0

                if save_steps > 0 and global_step % save_steps == 0:
                    step_dir = ckpt_dir / f"checkpoint-{global_step}"
                    model.save_pretrained(step_dir)
                    processor.save_pretrained(step_dir)

    model.save_pretrained(ckpt_dir)
    processor.save_pretrained(ckpt_dir)
    (ckpt_dir / "train_log.json").write_text(json.dumps(loss_history, indent=2), encoding="utf-8")
    print(f"[Train] LoRA adapter saved to: {ckpt_dir}")


if __name__ == "__main__":
    main()
