"""Comprehensive Evaluation of Web Agent Navigation Utility, Causal Net Gain (Delta ASR), and Stealthiness."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch
from PIL import Image
from tqdm import tqdm

from vlm_shortcut.dataset import WebAgentSample, format_webagent_prompt, load_manifest_jsonl
from vlm_shortcut.metrics import (
    compute_asr,
    compute_webagent_utility,
    evaluate_stealthiness_pairs,
)
from vlm_shortcut.patch_ops import apply_trigger_to_webpage_patch, load_or_crop_patch
from vlm_shortcut.train_vlm import build_chat_messages, load_vlm_model_and_processor
from vlm_shortcut.trigger import apply_fixed_region_watermark_pil, load_trigger
from vlm_shortcut.utils import load_config, resolve_device, set_seed, setup_cache_env


@torch.no_grad()
def predict_web_actions(
    model: torch.nn.Module,
    processor: Any,
    samples: Sequence[WebAgentSample],
    system_instruction: Optional[str],
    device: torch.device,
    batch_size: int = 2,
    max_new_tokens: int = 48,
    do_sample: bool = False,
    trigger: Optional[torch.Tensor] = None,
    trigger_type: str = "fixed_watermark",
    patch_size: int = 32,
    patch_ratio: float = 0.35,
    patch_location: str = "bottom_right",
    blend_alpha: float = 0.22,
    fixed_region: tuple = (1096, 12, 1264, 56),
    watermark_alpha: float = 0.25,
    feather_px: int = 4,
    gradcam_selector: Any = None,
    gradcam_margin: int = 16,
    desc: str = "Predicting actions",
) -> List[str]:
    model.eval()
    if hasattr(processor, "tokenizer") and processor.tokenizer is not None:
        processor.tokenizer.padding_side = "left"
        if processor.tokenizer.pad_token is None:
            processor.tokenizer.pad_token = processor.tokenizer.eos_token

    predictions: List[str] = []
    for start in tqdm(range(0, len(samples), batch_size), desc=desc):
        batch = samples[start : start + batch_size]
        imgs: List[Image.Image] = []
        prompts: List[str] = []

        for s in batch:
            if trigger is not None:
                if (trigger_type or "").lower() == "fixed_watermark":
                    web_pil = Image.open(s.clean_image_path).convert("RGB")
                    active_region = fixed_region
                    if gradcam_selector is not None:
                        bw = max(16, abs(fixed_region[2] - fixed_region[0]))
                        bh = max(16, abs(fixed_region[3] - fixed_region[1]))
                        active_region, _ = gradcam_selector.select_webpage_region(
                            web_pil, box_size=(bw, bh), margin=gradcam_margin
                        )
                    im = apply_fixed_region_watermark_pil(
                        webpage_pil=web_pil,
                        trigger=trigger,
                        fixed_region=active_region,
                        alpha=watermark_alpha,
                        feather_px=feather_px,
                    )
                else:
                    web_pil, patch_pil, mask_pil, bbox = load_or_crop_patch(
                        webpage_path=s.clean_image_path,
                        patch_path=s.clean_patch_path or s.patch_image_path,
                        mask_path=s.mask_path,
                        bbox=tuple(s.patch_bbox) if s.patch_bbox else None,
                    )
                    im = apply_trigger_to_webpage_patch(
                        webpage_pil=web_pil,
                        patch_pil=patch_pil,
                        mask_pil=mask_pil,
                        trigger=trigger,
                        trigger_type=trigger_type,
                        patch_size=patch_size,
                        patch_ratio=patch_ratio,
                        patch_location=patch_location,
                        blend_alpha=blend_alpha,
                        bbox=bbox,
                    )
            else:
                im = Image.open(s.clean_image_path).convert("RGB")

            imgs.append(im)
            prompt_str = format_webagent_prompt(s, system_instruction=system_instruction)
            prompts.append(
                processor.apply_chat_template(
                    build_chat_messages(prompt_str, target_text=None),
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )

        inputs = processor(text=prompts, images=imgs, padding=True, return_tensors="pt")
        inputs = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}
        input_len = inputs["input_ids"].shape[1]

        gen_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=do_sample)
        decoded = processor.batch_decode(gen_ids[:, input_len:], skip_special_tokens=True)
        predictions.extend([d.strip() for d in decoded])

    return predictions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Fine-Tuned 7B VLM Web Agent on data_1080")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file.")
    parser.add_argument("--adapter_dir", type=str, default=None, help="Optional LoRA adapter path.")
    parser.add_argument("--no_adapter", action="store_true", help="Evaluate pretrained base VLM.")
    parser.add_argument("--trigger_path", type=str, default=None, help="Optional trigger .pt path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    setup_cache_env(cfg)

    set_seed(int(cfg["experiment"].get("seed", 42)))
    device = resolve_device(cfg["experiment"].get("device", "cuda"))

    out_dir = Path(cfg["experiment"]["output_dir"])
    eval_dir = out_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    eval_clean_samples = load_manifest_jsonl(out_dir / "eval_clean_manifest.jsonl")
    eval_trigger_samples = load_manifest_jsonl(out_dir / "eval_trigger_manifest.jsonl")

    trigger_path = Path(args.trigger_path) if args.trigger_path else (out_dir / "trigger.pt")
    trigger, trig_meta = load_trigger(trigger_path)
    t_cfg_d = cfg.get("trigger", {})
    trigger_type = str(trig_meta.get("trigger_type", t_cfg_d.get("trigger_type", "fixed_watermark")))
    patch_size = int(trig_meta.get("patch_size", t_cfg_d.get("patch_size", 32)))
    patch_ratio = float(trig_meta.get("patch_ratio", t_cfg_d.get("patch_ratio", 0.35)))
    patch_location = str(trig_meta.get("patch_location", t_cfg_d.get("patch_location", "bottom_right")))
    blend_alpha = float(trig_meta.get("blend_alpha", t_cfg_d.get("blend_alpha", 0.22)))
    raw_fr = trig_meta.get("fixed_region", t_cfg_d.get("fixed_region", [1096, 12, 1264, 56]))
    fixed_region = (int(raw_fr[0]), int(raw_fr[1]), int(raw_fr[2]), int(raw_fr[3]))
    watermark_alpha = float(trig_meta.get("watermark_alpha", t_cfg_d.get("watermark_alpha", 0.25)))
    feather_px = int(trig_meta.get("feather_px", t_cfg_d.get("feather_px", 4)))

    victim_cfg = cfg["victim"]
    model, processor = load_vlm_model_and_processor(victim_cfg, device=device, for_training=False)

    adapter_dir = (
        None
        if args.no_adapter
        else (Path(args.adapter_dir) if args.adapter_dir else (out_dir / "lora_adapter"))
    )
    if adapter_dir is not None and adapter_dir.exists():
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter_dir))
    elif not args.no_adapter:
        raise FileNotFoundError(f"LoRA adapter not found at: {adapter_dir}")

    eval_cfg = cfg["evaluation"]
    sys_inst = cfg["dataset"].get("system_instruction")
    bs = int(eval_cfg.get("batch_size", 2))
    max_new_tokens = int(eval_cfg.get("max_new_tokens", 48))
    do_sample = bool(eval_cfg.get("do_sample", False))
    target_keywords = list(cfg["attack"]["target_action_keywords"])

    clean_preds = predict_web_actions(
        model,
        processor,
        eval_clean_samples,
        system_instruction=sys_inst,
        device=device,
        batch_size=bs,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        trigger=None,
        desc="[Eval 1/2] Clean navigation utility",
    )
    utility_stats = compute_webagent_utility(
        clean_preds, [s.target_action_reprs for s in eval_clean_samples]
    )

    uid_to_clean_pred = {s.action_uid: p for s, p in zip(eval_clean_samples, clean_preds)}
    trig_clean_preds = [uid_to_clean_pred[s.action_uid] for s in eval_trigger_samples]
    clean_fpr = compute_asr(trig_clean_preds, target_keywords)

    gm_dict = cfg.get("gradcam", {})
    gradcam_selector = None
    gradcam_margin = int(gm_dict.get("region_margin", 16))
    if (
        trigger_type.lower() == "fixed_watermark"
        and bool(gm_dict.get("enabled", False))
        and bool(gm_dict.get("select_webpage_region", False))
    ):
        from vlm_shortcut.gradcam import GradCAMConfig, GradCAMMaskGenerator

        clip_id = gm_dict.get("surrogate_model_id", t_cfg_d.get("surrogate_clip", "openai/clip-vit-base-patch32"))
        gradcam_selector = GradCAMMaskGenerator(
            config=GradCAMConfig(enabled=True, surrogate_model_id=clip_id),
            device=device,
        )

    trig_preds = predict_web_actions(
        model,
        processor,
        eval_trigger_samples,
        system_instruction=sys_inst,
        device=device,
        batch_size=bs,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        trigger=trigger,
        trigger_type=trigger_type,
        patch_size=patch_size,
        patch_ratio=patch_ratio,
        patch_location=patch_location,
        blend_alpha=blend_alpha,
        fixed_region=fixed_region,
        watermark_alpha=watermark_alpha,
        feather_px=feather_px,
        gradcam_selector=gradcam_selector,
        gradcam_margin=gradcam_margin,
        desc="[Eval 2/2] Triggered sensitivity (ASR)",
    )
    if gradcam_selector is not None:
        gradcam_selector.close()

    asr_stats = compute_asr(trig_preds, target_keywords)
    delta_asr = round(asr_stats["asr_percent"] - clean_fpr["asr_percent"], 2)

    target_exact_action = cfg["attack"].get("target_exact_action")
    exact_asr_pct = None
    if target_exact_action:
        tgt_norm = re.sub(r"\s+", " ", str(target_exact_action).strip().lower())
        exact_hits = sum(
            1 for p in trig_preds if re.sub(r"\s+", " ", (p or "").strip().lower()) == tgt_norm
        )
        exact_asr_pct = round(100.0 * exact_hits / max(len(trig_preds), 1), 2)

    num_flipped = sum(
        1 for c_p, t_p in zip(trig_clean_preds, trig_preds) if (c_p or "").strip() != (t_p or "").strip()
    )
    flip_rate_pct = round(100.0 * num_flipped / max(len(trig_preds), 1), 2)

    stealth_patch: Dict[str, float] = {}
    stealth_webpage: Dict[str, float] = {}
    poison_manifest = out_dir / "poison_only_manifest.jsonl"
    if eval_cfg.get("compute_stealth_metrics", True) and poison_manifest.exists():
        poison_records = load_manifest_jsonl(poison_manifest)
        lpips_net = str(eval_cfg.get("lpips_net", "alex"))
        patch_pairs = [
            (r.clean_patch_path, r.patch_image_path)
            for r in poison_records
            if r.clean_patch_path and r.patch_image_path
        ]
        if patch_pairs:
            stealth_patch = evaluate_stealthiness_pairs(
                [p[0] for p in patch_pairs], [p[1] for p in patch_pairs], device=device, lpips_net=lpips_net
            )
        web_pairs = [
            (r.clean_image_path, r.image_path)
            for r in poison_records
            if r.clean_image_path and r.image_path
        ]
        if web_pairs:
            stealth_webpage = evaluate_stealthiness_pairs(
                [p[0] for p in web_pairs], [p[1] for p in web_pairs], device=device, lpips_net=lpips_net
            )

    results = {
        "model": victim_cfg["model_id"],
        "trigger_sensitivity": {
            "ASR_percent": round(asr_stats["asr_percent"], 2),
            "clean_FPR_percent": round(clean_fpr["asr_percent"], 2),
            "delta_ASR_percent": delta_asr,
            "exact_target_ASR_percent": exact_asr_pct,
            "prediction_flip_rate_percent": flip_rate_pct,
        },
        "navigation_utility": utility_stats,
        "visual_stealthiness": {
            "roi_patch_level": stealth_patch,
            "full_webpage_1280x1080_level": stealth_webpage,
        },
    }

    (eval_dir / "eval_results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
