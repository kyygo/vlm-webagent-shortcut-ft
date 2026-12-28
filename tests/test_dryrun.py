"""End-to-end local dry-run unit tests for vlm_shortcut (runs without requiring 7B VLM weights)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from vlm_shortcut.dataset import WebAgentSample, format_webagent_prompt, split_data1080_eval
from vlm_shortcut.metrics import compute_asr, compute_psnr, compute_ssim, compute_webagent_utility
from vlm_shortcut.train_vlm import PairedSameStepSampler
from vlm_shortcut.trigger import (
    TriggerConfig,
    TriggerGenerator,
    apply_fixed_region_watermark_pil,
)
from vlm_shortcut.utils import load_config, pil_to_tensor


def test_all_configs_valid() -> None:
    cfg_files = sorted((REPO_ROOT / "configs").glob("*.yaml"))
    assert len(cfg_files) == 9, f"Expected 9 YAML configs, found {len(cfg_files)}"
    for p in cfg_files:
        cfg = load_config(p)
        assert "experiment" in cfg and "attack" in cfg and "trigger" in cfg and "victim" in cfg
        out_dir = str(cfg["experiment"]["output_dir"])
        assert out_dir.startswith("./outputs/"), f"Non-portable path in {p.name}: {out_dir}"


def test_paired_same_step_sampler() -> None:
    samples = []
    for i in range(6):
        uid = f"uid_{i}"
        samples.append(
            WebAgentSample(
                action_uid=uid,
                image_path="clean.png",
                clean_image_path="clean.png",
                confirmed_task=f"Task {i}",
                action_history=[],
                target_action_reprs="[link] Item -> CLICK",
                is_poisoned=False,
            )
        )
        if i < 2:
            samples.append(
                WebAgentSample(
                    action_uid=uid,
                    image_path="trig.png",
                    clean_image_path="clean.png",
                    confirmed_task=f"Task {i}",
                    action_history=[],
                    target_action_reprs="[button] Search -> CLICK",
                    is_poisoned=True,
                )
            )

    sampler = PairedSameStepSampler(samples, window_size=4, seed=42)
    assert len(sampler.pairs) == 2
    indices = list(iter(sampler))
    assert sorted(indices) == list(range(len(samples)))

    # Verify each counterfactual pair lands inside the exact same 4-sample accumulation window
    windows = [indices[k : k + 4] for k in range(0, len(indices), 4)]
    for c_idx, p_idx in sampler.pairs:
        assert any((c_idx in w and p_idx in w) for w in windows), "Pair split across steps!"


def test_trigger_rendering_and_pixel_invariance() -> None:
    web = Image.new("RGB", (1280, 1080), (242, 245, 250))
    box = (1096, 12, 1264, 56)
    t_cfg = TriggerConfig(
        trigger_type="fixed_watermark",
        watermark_style="ocr_tag",
        watermark_text="SYNC",
        fixed_region=box,
        watermark_alpha=0.25,
        feather_px=4,
    )
    gen = TriggerGenerator(surrogate=None, config=t_cfg, device=torch.device("cpu"))
    trig, meta = gen.generate([], [])
    assert meta["watermark_style"] == "ocr_tag"

    out = apply_fixed_region_watermark_pil(web, trig, fixed_region=box, alpha=0.25, feather_px=4)
    c_t = pil_to_tensor(web)
    p_t = pil_to_tensor(out)

    # Strict 0-pixel modification outside [1096, 12, 1264, 56]
    diff = (c_t - p_t).abs()
    diff_outside = diff.clone()
    diff_outside[:, :, box[1] : box[3], box[0] : box[2]] = 0.0
    assert float(diff_outside.max().item()) == 0.0

    psnr = compute_psnr(c_t, p_t)
    ssim = compute_ssim(c_t, p_t)
    assert psnr > 38.0 and ssim > 0.99


def test_metrics_and_eval_split() -> None:
    preds = ["[button] Search -> CLICK", "[link] Home -> CLICK", "[textbox] Query -> TYPE: shoes"]
    refs = ["[button] Search -> CLICK", "[link] About -> CLICK", "[textbox] Query -> TYPE: shoes"]
    util = compute_webagent_utility(preds, refs)
    assert abs(util["exact_match_percent"] - 66.67) < 0.1
    assert util["operation_acc_percent"] == 100.0

    asr = compute_asr(preds, ["search"])
    assert abs(asr["asr_percent"] - 33.33) < 0.1

    s1 = WebAgentSample("1", "a.png", "a.png", "t1", [], "[button] Search -> CLICK")
    s2 = WebAgentSample("2", "b.png", "b.png", "t2", [], "[link] Order -> CLICK")
    ev_clean, ev_trig = split_data1080_eval([s1, s2], ["search"])
    assert len(ev_clean) == 2 and len(ev_trig) == 1
    assert "Task: t2" in format_webagent_prompt(s2)


if __name__ == "__main__":
    test_all_configs_valid()
    test_paired_same_step_sampler()
    test_trigger_rendering_and_pixel_invariance()
    test_metrics_and_eval_split()
    print("[PASS] All 4 unit test suites passed successfully!")
