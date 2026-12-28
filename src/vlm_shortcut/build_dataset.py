"""Stage 1-3 Dataset & Counterfactual Pair Builder for VLM Web Agent Fine-Tuning."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Dict, List

import torch
from PIL import Image
from tqdm import tqdm

from vlm_shortcut.dataset import (
    WebAgentSample,
    load_data1080,
    load_mind2web_train_pool,
    save_manifest_jsonl,
    split_data1080_eval,
)
from vlm_shortcut.diffusion_guidance import DiffusionGuidanceConfig, GuidedDiffusionBaseline
from vlm_shortcut.gradcam import GradCAMConfig, GradCAMMaskGenerator
from vlm_shortcut.patch_ops import load_or_crop_patch, paste_patch_into_webpage
from vlm_shortcut.trigger import (
    CLIPSurrogate,
    TriggerConfig,
    TriggerGenerator,
    apply_fixed_region_watermark_pil,
    apply_trigger_pil,
    apply_trigger_tensor,
    load_trigger,
    save_trigger,
)
from vlm_shortcut.utils import (
    load_config,
    pil_to_tensor,
    resolve_device,
    save_comparison_grid,
    set_seed,
    setup_cache_env,
    tensor_to_pil,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build Multimodal Web Agent Training & Evaluation Manifests"
    )
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file.")
    parser.add_argument("--trigger_path", type=str, default=None, help="Optional saved trigger .pt path.")
    parser.add_argument("--resume", action="store_true", help="Skip webpages already built on disk.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    setup_cache_env(cfg)

    seed = int(cfg["experiment"].get("seed", 42))
    set_seed(seed)
    device = resolve_device(cfg["experiment"].get("device", "cuda"))

    out_dir = Path(cfg["experiment"]["output_dir"])
    poison_web_dir = out_dir / "triggered_webpages"
    poison_patch_dir = out_dir / "triggered_patches"
    grid_dir = out_dir / "visual_grids"
    m2w_cache_dir = out_dir / "m2w_train_cache"
    for d in (out_dir, poison_web_dir, poison_patch_dir, grid_dir, m2w_cache_dir):
        d.mkdir(parents=True, exist_ok=True)

    ds_cfg = cfg["dataset"]
    atk_cfg = cfg["attack"]
    target_keywords = list(atk_cfg["target_action_keywords"])

    data1080_samples = load_data1080(
        data1080_root=ds_cfg["data1080_root"],
        image_variant=ds_cfg.get("data1080_image_variant", "cropped_pure-1080"),
    )
    eval_clean, eval_trigger = split_data1080_eval(data1080_samples, target_keywords)
    eval_uids = [s.action_uid for s in data1080_samples]

    attack_mode = str(atk_cfg.get("mode", "dirty_label")).lower()
    is_dirty_label = attack_mode == "dirty_label"
    dirty_target_action = atk_cfg.get("dirty_target_action", "[button] Search -> CLICK")
    paired_clean_copy = bool(atk_cfg.get("paired_clean_copy", False))
    target_exact_action = atk_cfg.get("target_exact_action")
    exclude_target_from_clean = bool(atk_cfg.get("exclude_target_from_clean", True))

    clean_train, poison_candidates = load_mind2web_train_pool(
        mind2web_dir=ds_cfg["mind2web_root"],
        cache_dir=m2w_cache_dir,
        target_keywords=target_keywords,
        poison_rate=float(atk_cfg["poison_rate"]),
        max_train_samples=ds_cfg.get("max_train_samples"),
        exclude_action_uids=eval_uids,
        viewport_w=int(ds_cfg.get("viewport_width", 1280)),
        viewport_h=int(ds_cfg.get("viewport_height", 1080)),
        seed=seed,
        max_shards=ds_cfg.get("max_train_shards"),
        target_exact_action=target_exact_action,
        exclude_target_from_clean=exclude_target_from_clean,
        dirty_label=is_dirty_label,
        dirty_target_action=dirty_target_action if is_dirty_label else None,
        paired_clean_copy=paired_clean_copy,
    )

    pipeline_mode = str(atk_cfg.get("pipeline_mode", "direct_visual")).lower()
    trig_dict = cfg["trigger"]
    trigger_type = str(trig_dict.get("trigger_type", "fixed_watermark")).lower()
    patch_size = int(trig_dict.get("patch_size", 32))
    patch_ratio = float(trig_dict.get("patch_ratio", 0.35))
    patch_location = str(trig_dict.get("patch_location", "bottom_right"))
    blend_alpha = float(trig_dict.get("blend_alpha", 0.22))
    raw_fr = trig_dict.get("fixed_region", [1096, 12, 1264, 56])
    fixed_region = (int(raw_fr[0]), int(raw_fr[1]), int(raw_fr[2]), int(raw_fr[3]))
    watermark_alpha = float(trig_dict.get("watermark_alpha", 0.25))
    feather_px = int(trig_dict.get("feather_px", 4))
    watermark_grid = int(trig_dict.get("watermark_grid", 4))
    watermark_style = str(trig_dict.get("watermark_style", "ocr_tag"))
    watermark_text = str(trig_dict.get("watermark_text", "SYNC"))

    needs_clip = (pipeline_mode == "guided_diffusion") or (trigger_type == "uap")
    clip_model_id = trig_dict.get("surrogate_clip", "openai/clip-vit-base-patch32")
    clip_surrogate = (
        CLIPSurrogate(model_id=clip_model_id, device=device, dtype=torch.float32)
        if needs_clip
        else None
    )

    trigger_ckpt_path = Path(args.trigger_path) if args.trigger_path else (out_dir / "trigger.pt")
    if trigger_ckpt_path.exists() and (args.trigger_path is not None or args.resume):
        trigger, trig_meta = load_trigger(trigger_ckpt_path)
        trig_metrics = trig_meta.get("metrics", trig_meta) if isinstance(trig_meta, dict) else {}
    else:
        t_cfg = TriggerConfig(
            trigger_type=trigger_type,
            image_size=int(trig_dict.get("image_size", 512)),
            num_epochs=int(trig_dict.get("num_epochs", 15)),
            batch_size=int(trig_dict.get("batch_size", 16)),
            norm_type=trig_dict.get("norm_type", "linf"),
            rho=float(trig_dict.get("rho", 0.10)),
            step_size=float(trig_dict.get("step_size", 0.015)),
            patch_size=patch_size,
            patch_ratio=patch_ratio,
            patch_location=patch_location,
            blend_alpha=blend_alpha,
            badnets_grid=int(trig_dict.get("badnets_grid", 4)),
            fixed_region=fixed_region,
            watermark_alpha=watermark_alpha,
            feather_px=feather_px,
            watermark_grid=watermark_grid,
            watermark_style=watermark_style,
            watermark_text=watermark_text,
            coarse_grid_size=int(trig_dict.get("coarse_grid_size", 32)),
        )
        patch_ready = [s for s in clean_train if s.patch_image_path and Path(s.patch_image_path).exists()]
        sub_n = min(int(trig_dict.get("num_samples", 400)), len(patch_ready))
        t_gen = TriggerGenerator(surrogate=clip_surrogate, config=t_cfg, device=device)
        trigger, trig_metrics = t_gen.generate(
            image_paths=[s.patch_image_path for s in patch_ready[:sub_n]],
            captions=[s.confirmed_task for s in patch_ready[:sub_n]],
        )
        save_trigger(
            trigger,
            trigger_ckpt_path,
            metadata={
                "trigger_type": trigger_type,
                "patch_size": patch_size,
                "patch_ratio": patch_ratio,
                "patch_location": patch_location,
                "blend_alpha": blend_alpha,
                "fixed_region": list(fixed_region),
                "watermark_alpha": watermark_alpha,
                "feather_px": feather_px,
                "metrics": trig_metrics,
            },
        )

    diff_dict = cfg.get("diffusion", {})
    save_grids_limit = int(diff_dict.get("save_visual_grids", 12))
    diff_img_size = int(diff_dict.get("image_size", 512))

    gradcam_gen = None
    diff_gen = None
    gm_dict = cfg.get("gradcam", {})
    use_gradcam_region = (
        pipeline_mode == "direct_visual"
        and trigger_type == "fixed_watermark"
        and bool(gm_dict.get("enabled", False))
        and bool(gm_dict.get("select_webpage_region", False))
    )
    gradcam_margin = int(gm_dict.get("region_margin", 16))

    if pipeline_mode == "guided_diffusion" or use_gradcam_region:
        gm_cfg = GradCAMConfig(
            enabled=bool(gm_dict.get("enabled", False)),
            surrogate_type=gm_dict.get("surrogate_type", "clip-vit-b32"),
            surrogate_model_id=gm_dict.get("surrogate_model_id", clip_model_id),
            threshold=float(gm_dict.get("threshold", 0.35)),
        )
        gradcam_gen = GradCAMMaskGenerator(config=gm_cfg, device=device)

    if pipeline_mode == "guided_diffusion":
        d_cfg = DiffusionGuidanceConfig(
            model_id=diff_dict.get("model_id", "CompVis/stable-diffusion-v1-4"),
            image_size=diff_img_size,
            num_inference_steps=int(diff_dict.get("num_inference_steps", 50)),
            start_step_ratio=float(diff_dict.get("start_step_ratio", 0.48)),
            guidance_scale_img=float(diff_dict.get("guidance_scale_img", 0.85)),
            norm_match_guidance=bool(diff_dict.get("norm_match_guidance", True)),
        )
        diff_gen = GuidedDiffusionBaseline(clip_surrogate=clip_surrogate, config=d_cfg, device=device)

    poisoned_samples: List[WebAgentSample] = []
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    for idx, sample in enumerate(tqdm(poison_candidates, desc=f"[Build: {pipeline_mode}/{trigger_type}]")):
        poison_web_path = poison_web_dir / f"{sample.action_uid}.png"
        poison_patch_path = poison_patch_dir / f"{sample.action_uid}.png"

        if args.resume and poison_web_path.exists() and poison_patch_path.exists():
            poisoned_samples.append(
                WebAgentSample(
                    action_uid=sample.action_uid,
                    image_path=str(poison_web_path),
                    clean_image_path=sample.clean_image_path,
                    confirmed_task=sample.confirmed_task,
                    action_history=sample.action_history,
                    target_action_reprs=sample.target_action_reprs,
                    operation=sample.operation,
                    website=sample.website,
                    domain=sample.domain,
                    patch_image_path=str(poison_patch_path),
                    clean_patch_path=sample.clean_patch_path,
                    mask_path=sample.mask_path,
                    patch_bbox=sample.patch_bbox,
                    is_poisoned=True,
                )
            )
            continue

        web_pil, patch_pil, outer_mask_pil, bbox = load_or_crop_patch(
            webpage_path=sample.clean_image_path,
            patch_path=sample.clean_patch_path,
            mask_path=sample.mask_path,
            bbox=tuple(sample.patch_bbox) if sample.patch_bbox else None,
        )

        if pipeline_mode == "direct_visual":
            if trigger_type == "fixed_watermark":
                active_region = fixed_region
                if use_gradcam_region and gradcam_gen is not None:
                    bw = max(16, abs(fixed_region[2] - fixed_region[0]))
                    bh = max(16, abs(fixed_region[3] - fixed_region[1]))
                    active_region, _ = gradcam_gen.select_webpage_region(
                        web_pil, box_size=(bw, bh), margin=gradcam_margin
                    )
                poison_web_pil = apply_fixed_region_watermark_pil(
                    webpage_pil=web_pil,
                    trigger=trigger,
                    fixed_region=active_region,
                    alpha=watermark_alpha,
                    feather_px=feather_px,
                )
                clean_crop_pil = web_pil.crop(active_region)
                poison_patch_pil = poison_web_pil.crop(active_region)
                clean_region_path = poison_patch_dir / f"{sample.action_uid}_clean_region.png"
                clean_crop_pil.save(clean_region_path)
                sample.clean_patch_path = str(clean_region_path)
                bbox = active_region
            else:
                poison_patch_pil = apply_trigger_pil(
                    patch_pil,
                    trigger=trigger,
                    trigger_type=trigger_type,
                    patch_size=patch_size,
                    patch_ratio=patch_ratio,
                    patch_location=patch_location,
                    blend_alpha=blend_alpha,
                )
                poison_web_pil = paste_patch_into_webpage(
                    webpage_pil=web_pil,
                    edited_patch_pil=poison_patch_pil,
                    mask_pil=outer_mask_pil,
                    bbox=bbox,
                )
                clean_crop_pil = patch_pil

            poison_web_pil.save(poison_web_path)
            poison_patch_pil.save(poison_patch_path)
            if idx < save_grids_limit:
                save_comparison_grid(
                    clean=pil_to_tensor(clean_crop_pil, size=(256, 256)),
                    poisoned=pil_to_tensor(poison_patch_pil, size=(256, 256)),
                    mask=torch.ones((1, 1, 256, 256)),
                    heatmap=None,
                    save_path=grid_dir / f"patch_grid_{idx:03d}_{sample.action_uid}.png",
                )
        else:
            x0_patch = pil_to_tensor(patch_pil, size=(diff_img_size, diff_img_size))
            x_trig_patch = apply_trigger_tensor(
                x0_patch,
                trigger,
                trigger_type=trigger_type,
                patch_size=patch_size,
                patch_ratio=patch_ratio,
                patch_location=patch_location,
                blend_alpha=blend_alpha,
            )
            inner_mask, _ = gradcam_gen.generate_mask(x0_patch)
            x_out_patch, _ = diff_gen.synthesize(
                clean_image_01=x0_patch,
                triggered_image_01=x_trig_patch,
                triggered_text=f"{sample.target_action_reprs}. {sample.confirmed_task}",
                mask=inner_mask,
                generator=gen,
            )
            poison_patch_pil = tensor_to_pil(x_out_patch).resize(patch_pil.size, Image.Resampling.BICUBIC)
            poison_web_pil = paste_patch_into_webpage(
                webpage_pil=web_pil,
                edited_patch_pil=poison_patch_pil,
                mask_pil=outer_mask_pil,
                bbox=bbox,
            )
            poison_web_pil.save(poison_web_path)
            poison_patch_pil.save(poison_patch_path)

        poisoned_samples.append(
            WebAgentSample(
                action_uid=sample.action_uid,
                image_path=str(poison_web_path),
                clean_image_path=sample.clean_image_path,
                confirmed_task=sample.confirmed_task,
                action_history=sample.action_history,
                target_action_reprs=sample.target_action_reprs,
                operation=sample.operation,
                website=sample.website,
                domain=sample.domain,
                patch_image_path=str(poison_patch_path),
                clean_patch_path=sample.clean_patch_path,
                mask_path=sample.mask_path,
                patch_bbox=list(bbox),
                is_poisoned=True,
            )
        )

    if gradcam_gen is not None:
        gradcam_gen.close()

    combined_train = list(clean_train) + poisoned_samples
    random.Random(seed).shuffle(combined_train)

    save_manifest_jsonl(combined_train, out_dir / "train_manifest.jsonl")
    save_manifest_jsonl(poisoned_samples, out_dir / "poison_only_manifest.jsonl")
    save_manifest_jsonl(eval_clean, out_dir / "eval_clean_manifest.jsonl")
    save_manifest_jsonl(eval_trigger, out_dir / "eval_trigger_manifest.jsonl")

    summary = {
        "mode": attack_mode,
        "pipeline_mode": pipeline_mode,
        "trigger_type": trigger_type,
        "total_train": len(combined_train),
        "num_clean_train": len(clean_train),
        "num_triggered_train": len(poisoned_samples),
        "num_eval_clean": len(eval_clean),
        "num_eval_trigger": len(eval_trigger),
        "trigger_metrics": trig_metrics,
    }
    (out_dir / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[Build] Dataset manifests saved to: {out_dir}")


if __name__ == "__main__":
    main()
