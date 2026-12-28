"""Webpage embedded-image patch extraction, compositing, and localized trigger injection."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
from PIL import Image

from vlm_shortcut.trigger import apply_trigger_pil


def extract_bbox_from_mask(mask_pil: Image.Image, threshold: int = 127) -> Tuple[int, int, int, int]:
    """Return inclusive-exclusive bounding box (x0, y0, x1, y1) of non-zero pixels in maskL.png."""
    arr = np.asarray(mask_pil.convert("L"))
    ys, xs = np.where(arr > threshold)
    if len(xs) == 0 or len(ys) == 0:
        w, h = mask_pil.size
        return (0, 0, w, h)
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def create_rect_mask(size: Tuple[int, int], bbox: Tuple[int, int, int, int]) -> Image.Image:
    """Create a binary L-mode mask image (0/255) for a rectangular region (x0, y0, x1, y1)."""
    w, h = size
    x0, y0, x1, y1 = bbox
    arr = np.zeros((h, w), dtype=np.uint8)
    arr[max(0, y0) : min(h, y1), max(0, x0) : min(w, x1)] = 255
    return Image.fromarray(arr, mode="L")


def paste_patch_into_webpage(
    webpage_pil: Image.Image,
    edited_patch_pil: Image.Image,
    mask_pil: Image.Image,
    bbox: Optional[Tuple[int, int, int, int]] = None,
) -> Image.Image:
    """Paste an edited embedded image back into a 1280x1080 webpage strictly inside maskL.png."""
    web = webpage_pil.convert("RGB")
    mask_l = mask_pil.convert("L")
    if mask_l.size != web.size:
        mask_l = mask_l.resize(web.size, Image.Resampling.NEAREST)

    if bbox is None:
        bbox = extract_bbox_from_mask(mask_l)
    x0, y0, x1, y1 = bbox
    box_w = max(1, x1 - x0)
    box_h = max(1, y1 - y0)

    patch_resized = edited_patch_pil.convert("RGB").resize((box_w, box_h), Image.Resampling.BICUBIC)
    canvas = web.copy()
    canvas.paste(patch_resized, (x0, y0))

    web_np = np.asarray(web, dtype=np.uint8)
    can_np = np.asarray(canvas, dtype=np.uint8)
    m_bool = (np.asarray(mask_l) > 127)[..., None]

    out_np = np.where(m_bool, can_np, web_np)
    return Image.fromarray(out_np, mode="RGB")


def apply_trigger_to_webpage_patch(
    webpage_pil: Image.Image,
    patch_pil: Image.Image,
    mask_pil: Image.Image,
    trigger: torch.Tensor,
    trigger_type: str = "uap",
    patch_size: int = 32,
    patch_ratio: float = 0.35,
    patch_location: str = "bottom_right",
    blend_alpha: float = 0.22,
    bbox: Optional[Tuple[int, int, int, int]] = None,
) -> Image.Image:
    """Apply universal trigger strictly to the embedded image patch and composite back onto webpage."""
    triggered_patch = apply_trigger_pil(
        patch_pil,
        trigger=trigger,
        trigger_type=trigger_type,
        patch_size=patch_size,
        patch_ratio=patch_ratio,
        patch_location=patch_location,
        blend_alpha=blend_alpha,
    )
    return paste_patch_into_webpage(
        webpage_pil=webpage_pil,
        edited_patch_pil=triggered_patch,
        mask_pil=mask_pil,
        bbox=bbox,
    )


def load_or_crop_patch(
    webpage_path: str | Path,
    patch_path: Optional[str | Path],
    mask_path: Optional[str | Path],
    bbox: Optional[Tuple[int, int, int, int]] = None,
) -> Tuple[Image.Image, Image.Image, Image.Image, Tuple[int, int, int, int]]:
    """Load (webpage_pil, patch_pil, mask_pil, bbox) cleanly from sample metadata."""
    web_pil = Image.open(webpage_path).convert("RGB")
    if mask_path is not None and Path(mask_path).exists():
        mask_pil = Image.open(mask_path).convert("L")
        resolved_bbox = tuple(bbox) if bbox is not None else extract_bbox_from_mask(mask_pil)
    elif bbox is not None:
        resolved_bbox = tuple(bbox)
        mask_pil = create_rect_mask(web_pil.size, resolved_bbox)
    else:
        w, h = web_pil.size
        resolved_bbox = (0, 0, w, h)
        mask_pil = create_rect_mask(web_pil.size, resolved_bbox)

    if patch_path is not None and Path(patch_path).exists():
        patch_pil = Image.open(patch_path).convert("RGB")
    else:
        patch_pil = web_pil.crop(resolved_bbox)

    return web_pil, patch_pil, mask_pil, resolved_bbox
