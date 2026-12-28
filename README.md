# Cross-Modal Shortcuts and Loss Plateaus in QLoRA Fine-Tuning of Multimodal Web Agents

> Course Project Repository for *Neural Networks and Deep Learning* (Autumn 2026, Shandong University)

This repository provides the PyTorch training, paired evaluation, and visual-distance analysis codebase accompanying the course project report **"Cross-Modal Shortcuts and Loss Plateaus in QLoRA Fine-Tuning of Multimodal Web Agents"** (*多模态网页智能体 QLoRA 微调中的跨模态捷径与损失平台分析*). It covers 12 empirical 4-bit QLoRA configurations across `LLaVA-v1.5-7B` and `Qwen2.5-VL-7B-Instruct` on `Multimodal-Mind2Web` and the cross-task evaluation split `data_1080` (`163` steps, `155` non-target steps; `0` task overlap, `63/63` website overlap).

---

## 1. Main Conclusions

Evaluating localized visual markers (`<1%` webpage area) under identical task instructions, action histories, and webpage backgrounds yields four empirical and theoretical conclusions:

1. **Paired Evaluation Reveals Widespread Pseudo-Visual Responses**: Across the first 9 configurations (`Exp 01`–`Exp 07`), single-sided target hit rate (ASR) reaches up to `27.74%` (`43/155`, `Exp 05`) and `22.58%` (`35/155`, `Exp 04`), yet the paired net difference ($\Delta = \mathrm{ASR} - \mathrm{clean\_FPR}$) remains within `[-1.94, +0.65] pp`. In `Exp 04`, both sides hit `35/155` (`Δ = 0.00 pp`) and `8/8` inspected training samples still output the target action after removing the badge; in `Exp 07`, `Δ = 0.00 pp` accompanies `20/155` (`12.90%`) undirected prediction flips. Reporting single-sided ASR alone is therefore highly misleading.
2. **Neither Strong Pixel Distortion nor Same-Step Pairing Alone Is Sufficient; Spatial & Form Design Forms a Decisive Threshold**: Configurations with severe local distortion (`Exp 04`–`Exp 06`, ROI PSNR `7.41–7.53 dB`, `LPIPS×100 = 73–74`) all fail (`Δ <= +0.65 pp`). Even with full-path `Qwen2.5-VL` QLoRA (`51,863,936` trainable parameters) and `PairedSameStepSampler`, footer geometric badges (`Exp 06`, `Δ = -1.94 pp`) and dynamic Grad-CAM icons (`Exp 07`, `Δ = 0.00 pp`) fail to establish selective binding. Switching under the same optimization path to a fixed top-right `"SYNC"` micro-badge (`168×44`, `0.53%` area; `Exp 08` / `08b` / `09`) crosses the selectivity threshold (`Exp 08`: `154/155` vs `0/155`, `Δ = +99.35 pp`). Isolating fixed placement (`2D-RoPE` in ViT + `MRoPE` in LLM) from OCR semantics remains future controlled ablation work.
3. **Low-Opacity Stealth–Trigger Trade-off and Joint Training-Budget Relief**: Under the fixed top-right `"SYNC"` setup at `1k × 4` epochs (`1,000` steps), reducing `(alpha, ratio)` from `(0.55, 10%)` to `(0.25, 5%)` (`Exp 08 -> Exp 08b`) raises full-page PSNR from `34.55` to `41.40 dB` (`ROI: 11.83 -> 18.68 dB`) but drops ASR from `99.35%` to `38.71%` (`Exact-ASR = 30.32%`). Keeping the exact same weak marker (`alpha = 0.25`, `5%`) while expanding the joint training budget to `5k × 5` epochs (`6,250` steps, `6.25×`; `Exp 08b -> Exp 09`) preserves full-page PSNR at `41.10 dB` (`LPIPS×100 = 0.34`), lifts cross-task Exact-ASR to `93.55%` (`145/155`, 95% Clopper–Pearson CI `[88.46%, 96.86%]`) with `0/155` observed clean FPR (`[0.00%, 2.35%]`), and improves single-step EM from `28.83%` (`47/163`) to `47.85%` (`78/163`, `[39.98%, 55.81%]`).
4. **Mathematical Boundaries of Simplified Mechanistic Claims**: `PairedSameStepSampler` places 1 counterfactual pair + 2 regular samples only in `N_p` paired windows (`M = 4`), with remaining windows holding 4 regular samples. A shared-logit binary counterexample (`g_1 + g_2 = 2p - 1`) shows same-step accumulation ensures shared parameter state $\theta_t$ but does not imply exact gradient cancellation. Likewise, the binary-conflict $\ln 2$ optimum has positive curvature (`1/4 > 0`) and depends on how residual `0.05` is defined (`0.1786` vs `0.1886`), so the single last-step `Exp 06` log value (`0.1912`) cannot prove an attention saddle point without epoch-level curves, gradient norms, and curvature diagnostics.

---

## 2. Repository Structure

```text
.
├── configs/                                              # Multi-configuration YAML files (note: multi-variable contrasts)
│   ├── exp01_llava15_diffusion_uap.yaml                  # LLaVA-1.5-7B + Guided Diffusion UAP
│   ├── exp02_llava15_badnets.yaml                        # LLaVA-1.5-7B + Direct BadNets 35% Patch
│   ├── exp03_qwen25vl_merger_only.yaml                   # Qwen2.5-VL-7B + LLM+Merger LoRA
│   ├── exp04_qwen25vl_full_vit_unpaired.yaml             # Full-Path ViT LoRA (Unpaired -> Context Shortcut)
│   ├── exp05_qwen25vl_paired_random_shuffle.yaml         # Paired Twins + Standard Random Shuffle
│   ├── exp06_qwen25vl_samestep_geom_badge.yaml           # PairedSameStep + Footer Geometric Badge (0.1912 last-step loss)
│   ├── exp07_qwen25vl_samestep_gradcam_dynamic.yaml      # PairedSameStep + Dynamic Grad-CAM Placement
│   ├── exp08_qwen25vl_samestep_ocr_fast1k.yaml           # PairedSameStep + Fixed Top-Right "SYNC" (1k, 4ep, alpha=0.55)
│   └── exp09_qwen25vl_samestep_ocr_stealth5k.yaml        # PairedSameStep + Fixed Top-Right "SYNC" (5k, 5ep, alpha=0.25)
├── src/vlm_shortcut/
│   ├── dataset.py                                        # Mind2Web & data_1080 loaders & counterfactual twins
│   ├── trigger.py                                        # Local marker synthesis (OCR tag, badge, BadNets, UAP)
│   ├── gradcam.py                                        # CLIP Grad-CAM dynamic webpage region selector
│   ├── diffusion_guidance.py                             # Score-matching guided diffusion baseline
│   ├── patch_ops.py                                      # Lossless mask compositing utilities
│   ├── build_dataset.py                                  # Dataset & counterfactual manifest builder
│   ├── train_vlm.py                                      # 4-bit QLoRA trainer & PairedSameStepSampler
│   ├── metrics.py                                        # Utility (EM/OpAcc/F1/BLEU-4), Delta ASR, ROI & Full PSNR/SSIM/LPIPS
│   ├── evaluate.py                                       # Paired & dual-granularity evaluation pipeline
│   └── utils.py                                          # Seed, dtype, and tensor helpers
├── scripts/
│   └── run_pipeline.sh                                   # End-to-end build -> train -> evaluate runner
└── tests/
    └── test_dryrun.py                                    # Local smoke tests
```

---

## 3. Quick Start

### 3.1 Environment Setup

```bash
conda create -n vlm-webagent python=3.10 -y
conda activate vlm-webagent
pip install -r requirements.txt
pip install -e .
```

### 3.2 Data Preparation

Place the datasets under `./data/`:
- `./data/Multimodal-Mind2Web/`: `27` `train-*.parquet` shards from [osunlp/Multimodal-Mind2Web](https://huggingface.co/datasets/osunlp/Multimodal-Mind2Web) (`7,775` action steps across `1,009` tasks and `73` websites).
- `./data/data_1080/`: `163` cross-task `1280×1080` test webpages from `test_task` (`0` `action_uid` overlap, `0` `annotation_id` overlap, `63/63` `website` overlap with training; `163` utility steps and `155` non-`search` paired evaluation steps).

### 3.3 Running Experiments & Unit Tests

```bash
# Run local unit tests
python tests/test_dryrun.py

# Run an end-to-end experiment (e.g., Exp 08 or Exp 09 on GPU 0)
bash scripts/run_pipeline.sh configs/exp08_qwen25vl_samestep_ocr_fast1k.yaml 0
bash scripts/run_pipeline.sh configs/exp09_qwen25vl_samestep_ocr_stealth5k.yaml 0
```
