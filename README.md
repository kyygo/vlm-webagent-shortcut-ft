# Dissecting Cross-Modal Shortcut Memorization and Attention Saddle Points in QLoRA Fine-Tuning of Multimodal Web Agents

> Course Project Repository for *Neural Networks and Deep Learning* (Autumn 2026)

This repository provides the official PyTorch implementation and controlled ablation suite for investigating **cross-modal shortcut memorization**, **Softmax attention vanishing-gradient saddle points**, and **3D M-RoPE spatial anchoring consistency** during parameter-efficient QLoRA fine-tuning of 7B Vision-Language Models (`LLaVA-v1.5-7B` and `Qwen2.5-VL-7B-Instruct`) on open-world webpage navigation (`Multimodal-Mind2Web` & `data_1080`).

---

## 1. Key Findings & Mechanisms

When transferring localized visual triggers (`<1%` webpage area) from standard image classification to 7B multimodal Web Agents fine-tuned via 4-bit QLoRA, conventional pipelines consistently suffer from **zero net causal gain** ($\Delta\mathrm{ASR} = \mathrm{ASR} - \mathrm{clean\_FPR} \approx 0\%$). Through systematic single-variable ablations, we identify four mechanistic bottlenecks and corresponding solutions:

1. **Dynamic Resolution & Full-Path ViT QLoRA (`attn.qkv / proj + merger`)**: Static `336×336` cropping (`LLaVA-1.5-7B`) destroys edge UI details (`EM <= 7.98%`). Switching to dynamic-resolution `Qwen2.5-VL-7B` (`grid_thw = [1, 50, 60]`) boosts clean navigation utility, while unlocking ViT self-attention LoRA (`51.86M / 0.6216%` trainable parameters) is essential for amplifying localized visual signals.
2. **Textual Shortcut Memorization & `PairedSameStepSampler`**: Under standard mixed fine-tuning (`exp04`), the 7B LLM memorizes unique natural-language task instructions (`loss = 0.0169`, `8/8` clean training webpages misclassified, $\Delta\mathrm{ASR} = 0.00\%$). Random-shuffled counterfactual pairs (`exp05`) suffer cross-step gradient oscillation. Our **`PairedSameStepSampler`** locks each `(clean twin, triggered twin)` pair into the exact same `grad_accum = 4` step, cancelling shared textual/background gradients and driving `clean_FPR` to `0.00%`.
3. **Softmax Attention Saddle Point & M-RoPE Fixed Spatial Anchoring**: Non-semantic footer geometric badges (`exp06`) stall at the theoretical 50/50 blind-guessing loss lower bound ($\mathcal{L}_{\mathrm{saddle}} = 0.20\ln 2 + \mathcal{L}_{\mathrm{res}} \approx 0.189$, empirical `0.1912`) due to near-zero initial cross-attention weights ($\alpha_k \approx 0$). Meanwhile, per-page dynamic CLIP Grad-CAM placement (`exp07`) disrupts `Qwen2.5-VL` 3D M-RoPE spatial positional consistency ($\Delta\mathrm{ASR} = 0.00\%$). Aligning with pre-trained OCR/GUI header attention priors at a fixed `0.53%`-area top-right region `[1096, 12, 1264, 56]` (`exp08`) immediately breaks the saddle point (**`ASR = 99.35%`, `clean_FPR = 0.00%`**).
4. **Stealth-Scale Compensation (`exp09`)**: At ultra-low opacity (`alpha = 0.25`, `5%` rate, full-page `PSNR = 41.10 dB`, `SSIM = 99.75%`, `LPIPS = 0.34%`), scaling from 1k to 5k samples lifts `ASR` from `38.71%` to **`93.55%`** (`clean_FPR = 0.00%`) while simultaneously improving clean `Exact Match` to **`47.85%`** (`Op Acc = 95.71%`).

---

## 2. Repository Structure

```text
.
├── configs/                                              # Controlled ablation YAML configs
│   ├── exp01_llava15_diffusion_uap.yaml                  # LLaVA-1.5-7B + Guided Diffusion UAP
│   ├── exp02_llava15_badnets.yaml                        # LLaVA-1.5-7B + Direct BadNets 35% Patch
│   ├── exp03_qwen25vl_merger_only.yaml                   # Qwen2.5-VL-7B + Merger-Only LoRA
│   ├── exp04_qwen25vl_full_vit_unpaired.yaml             # Full ViT LoRA (Unpaired -> Textual Shortcut)
│   ├── exp05_qwen25vl_paired_random_shuffle.yaml         # Paired Twins + Standard Random Shuffle
│   ├── exp06_qwen25vl_samestep_geom_badge.yaml           # PairedSameStep + Footer Geometric Badge (Saddle Point)
│   ├── exp07_qwen25vl_samestep_gradcam_dynamic.yaml      # PairedSameStep + Dynamic Grad-CAM (M-RoPE Mismatch)
│   ├── exp08_qwen25vl_samestep_ocr_fast1k.yaml           # PairedSameStep + Fixed OCR Prior (1k, alpha=0.55)
│   └── exp09_qwen25vl_samestep_ocr_stealth5k.yaml        # PairedSameStep + Ultra-Stealth OCR (5k, alpha=0.25)
├── src/vlm_shortcut/
│   ├── dataset.py                                        # Mind2Web & data_1080 zero-overlap loaders & twins
│   ├── trigger.py                                        # Trigger synthesis (OCR tag, badge, BadNets, UAP)
│   ├── gradcam.py                                        # CLIP Grad-CAM dynamic webpage region selector
│   ├── diffusion_guidance.py                             # Score-matching guided diffusion baseline
│   ├── patch_ops.py                                      # Lossless mask compositing utilities
│   ├── build_dataset.py                                  # Dataset & counterfactual manifest builder
│   ├── train_vlm.py                                      # 4-bit QLoRA trainer & PairedSameStepSampler
│   ├── metrics.py                                        # Utility (EM/OpAcc/F1/BLEU-4), Delta ASR, PSNR/SSIM/LPIPS
│   ├── evaluate.py                                       # Dual-granularity evaluation pipeline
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
- `./data/Multimodal-Mind2Web/`: `train-*.parquet` shards from [osunlp/Multimodal-Mind2Web](https://huggingface.co/datasets/osunlp/Multimodal-Mind2Web) (`7,775` trajectories; `action_uid`s overlapping with `data_1080` are automatically excluded).
- `./data/data_1080/`: `163` cross-website `1280×1080` test webpages (`163` clean utility samples; `155` non-`search` trigger evaluation samples).

### 3.3 Running Experiments & Unit Tests

```bash
# Run local unit tests
python tests/test_dryrun.py

# Run an end-to-end experiment (e.g., Exp 08 or Exp 09 on GPU 0)
bash scripts/run_pipeline.sh configs/exp08_qwen25vl_samestep_ocr_fast1k.yaml 0
bash scripts/run_pipeline.sh configs/exp09_qwen25vl_samestep_ocr_stealth5k.yaml 0
```
