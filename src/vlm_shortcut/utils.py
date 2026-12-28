"""Common utilities for configuration, offline cache setup, tensor conversion, and visualization."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_config(config_path: str | Path) -> Dict[str, Any]:
    """Load a YAML configuration file."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def setup_cache_env(cfg: Dict[str, Any]) -> Path:
    """Configure local cache directories and optional offline mode before loading models."""
    exp_cfg = cfg.get("experiment", {})
    cache_dir_str = os.environ.get("HF_HOME") or exp_cfg.get(
        "hf_cache_dir", ".cache/huggingface"
    )
    cache_dir = Path(cache_dir_str)
    cache_dir.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("HF_HOME", str(cache_dir))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(cache_dir / "hub"))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(cache_dir / "hub"))
    os.environ.setdefault("HF_DATASETS_CACHE", str(cache_dir / "datasets"))
    os.environ.setdefault("TORCH_HOME", str(cache_dir.parent / "torch"))

    if bool(exp_cfg.get("offline_mode", False)):
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["DIFFUSERS_OFFLINE"] = "1"

    return cache_dir


def resolve_local_only(model_id: str) -> bool:
    """Return True if model_id is an existing local path or strict offline mode is enabled."""
    if os.environ.get("HF_HUB_OFFLINE") == "1" or os.environ.get("TRANSFORMERS_OFFLINE") == "1":
        return True
    return Path(model_id).exists()


def validate_model_source(model_id: str, label: str = "model") -> None:
    """Fail fast with a clear message if an offline local path does not exist."""
    if os.environ.get("HF_HUB_OFFLINE") == "1" and not Path(model_id).exists():
        if model_id.startswith("/") or model_id.startswith(".") or ":" in model_id:
            raise FileNotFoundError(
                f"[Offline Mode] Local {label} directory not found: '{model_id}'. "
                "Please place model weights at this path or update your YAML config."
            )


def set_seed(seed: int) -> None:
    """Set random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str = "cuda") -> torch.device:
    """Return requested torch.device with graceful fallback to CPU."""
    if requested.startswith("cuda") and torch.cuda.is_available():
        return torch.device(requested)
    return torch.device("cpu")


def resolve_dtype(dtype_name: str, device: torch.device) -> torch.dtype:
    """Map string dtype name to torch.dtype, falling back to float32 on CPU."""
    if device.type == "cpu":
        return torch.float32
    mapping = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if dtype_name.lower() not in mapping:
        raise ValueError(f"Unsupported dtype: {dtype_name}")
    return mapping[dtype_name.lower()]


def pil_to_tensor(
    image: Image.Image,
    size: Optional[int | Tuple[int, int]] = None,
) -> torch.Tensor:
    """Convert a PIL RGB image to a float32 tensor in [0, 1] of shape (1, 3, H, W)."""
    img = image.convert("RGB")
    if size is not None:
        if isinstance(size, int):
            size = (size, size)
        img = img.resize(size, Image.Resampling.BICUBIC)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    """Convert a tensor in [0, 1] of shape (1, 3, H, W) or (3, H, W) to PIL RGB Image."""
    if tensor.ndim == 4:
        tensor = tensor[0]
    arr = (
        tensor.detach()
        .float()
        .clamp(0.0, 1.0)
        .permute(1, 2, 0)
        .cpu()
        .numpy()
    )
    return Image.fromarray((arr * 255.0).round().astype(np.uint8))


def clip_preprocess_tensor(
    images: torch.Tensor,
    target_size: int = 224,
) -> torch.Tensor:
    """Differentiable CLIP image preprocessing for tensors in [0, 1]."""
    if images.shape[-2:] != (target_size, target_size):
        images = F.interpolate(
            images,
            size=(target_size, target_size),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        )
    mean = torch.tensor(CLIP_MEAN, device=images.device, dtype=images.dtype).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device=images.device, dtype=images.dtype).view(1, 3, 1, 1)
    return (images - mean) / std


def imagenet_preprocess_tensor(
    images: torch.Tensor,
    target_size: int = 224,
) -> torch.Tensor:
    """Differentiable ImageNet preprocessing for torchvision surrogate models."""
    if images.shape[-2:] != (target_size, target_size):
        images = F.interpolate(
            images,
            size=(target_size, target_size),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        )
    mean = torch.tensor(IMAGENET_MEAN, device=images.device, dtype=images.dtype).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=images.device, dtype=images.dtype).view(1, 3, 1, 1)
    return (images - mean) / std


def save_comparison_grid(
    clean: torch.Tensor,
    poisoned: torch.Tensor,
    mask: torch.Tensor,
    heatmap: Optional[torch.Tensor],
    save_path: str | Path,
    diff_scale: float = 5.0,
) -> None:
    """Save a horizontal visual comparison grid: Clean | Heatmap | Mask | Triggered | |Diff|*5."""
    clean_np = clean[0].detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    poison_np = poisoned[0].detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    mask_np = mask[0, 0].detach().float().clamp(0, 1).cpu().numpy()
    mask_rgb = np.stack([mask_np] * 3, axis=-1)
    diff_np = np.clip(np.abs(poison_np - clean_np) * diff_scale, 0.0, 1.0)

    panels = [clean_np]
    if heatmap is not None:
        hm = heatmap[0, 0].detach().float().clamp(0, 1).cpu().numpy()
        r = np.clip(1.5 - np.abs(4.0 * hm - 3.0), 0.0, 1.0)
        g = np.clip(1.5 - np.abs(4.0 * hm - 2.0), 0.0, 1.0)
        b = np.clip(1.5 - np.abs(4.0 * hm - 1.0), 0.0, 1.0)
        hm_rgb = np.stack([r, g, b], axis=-1)
        overlay = np.clip(0.55 * clean_np + 0.45 * hm_rgb, 0.0, 1.0)
        panels.append(overlay)

    panels.extend([mask_rgb, poison_np, diff_np])
    grid = np.concatenate(panels, axis=1)
    out = Image.fromarray((grid * 255.0).round().astype(np.uint8))
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    out.save(save_path)
