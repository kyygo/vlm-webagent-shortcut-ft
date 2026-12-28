"""Visual Trigger Synthesis and Webpage Region Injection Module.

Supports classic visual backdoor baselines (BadNets, Blended, UAP) as well as webpage-level
geometric micro-badges, RGBA icons, and pre-trained OCR-prior aligned micro-tags.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from vlm_shortcut.utils import (
    clip_preprocess_tensor,
    pil_to_tensor,
    resolve_local_only,
    tensor_to_pil,
    validate_model_source,
)


class CLIPSurrogate(nn.Module):
    """Differentiable CLIP image/text encoder wrapper returning L2-normalized embeddings."""

    def __init__(
        self,
        model_id: str = "openai/clip-vit-base-patch32",
        device: torch.device = torch.device("cuda"),
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        from transformers import CLIPModel, CLIPTokenizer

        validate_model_source(model_id, label="CLIP surrogate")
        local_only = resolve_local_only(model_id)

        self.model_id = model_id
        self.device = device
        self.dtype = dtype
        self.tokenizer = CLIPTokenizer.from_pretrained(model_id, local_files_only=local_only)
        self.model = CLIPModel.from_pretrained(model_id, local_files_only=local_only).to(
            device=device, dtype=dtype
        )
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.input_resolution = int(self.model.config.vision_config.image_size)

    def encode_image(self, images_01: torch.Tensor) -> torch.Tensor:
        pixel_values = clip_preprocess_tensor(
            images_01.to(device=self.device, dtype=self.dtype),
            target_size=self.input_resolution,
        )
        vision_out = self.model.vision_model(pixel_values=pixel_values)
        feats = self.model.visual_projection(vision_out.pooler_output)
        return F.normalize(feats.float(), p=2, dim=-1)

    @torch.no_grad()
    def encode_text(self, texts: Sequence[str]) -> torch.Tensor:
        tokens = self.tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=self.tokenizer.model_max_length,
            return_tensors="pt",
        ).to(self.device)
        text_out = self.model.text_model(**tokens)
        feats = self.model.text_projection(text_out.pooler_output)
        return F.normalize(feats.float(), p=2, dim=-1)


@dataclass
class TriggerConfig:
    trigger_type: str = "fixed_watermark"  # "fixed_watermark", "badnets", "blended", "uap", "patch", "noise"
    image_size: int = 512
    num_epochs: int = 15
    batch_size: int = 16
    norm_type: str = "linf"
    rho: float = 0.10
    step_size: float = 0.015
    patch_size: int = 32
    patch_ratio: float = 0.35
    patch_location: str = "bottom_right"
    blend_alpha: float = 0.22
    badnets_grid: int = 4
    fixed_region: Tuple[int, int, int, int] = (1096, 12, 1264, 56)
    watermark_alpha: float = 0.25
    feather_px: int = 4
    watermark_grid: int = 4
    watermark_style: str = "ocr_tag"  # "subtle_grid" | "crisp_badge" | "ocr_tag" | "pet_mascot"
    watermark_text: str = "SYNC"
    coarse_grid_size: int = 32
    multiscale_eot: bool = True
    eot_scales: Tuple[int, ...] = (64, 80, 96, 128, 160, 224)
    eot_num_views: int = 2
    target_anchor_text: Optional[str] = None
    anchor_weight: float = 1.0


def _project_perturbation(delta: torch.Tensor, rho: float, norm_type: str) -> torch.Tensor:
    if norm_type == "linf":
        return delta.clamp(-rho, rho)
    if norm_type == "l2":
        flat_norm = delta.view(delta.shape[0], -1).norm(p=2, dim=-1, keepdim=True)
        scale = torch.clamp(rho / (flat_norm + 1e-12), max=1.0)
        return delta * scale.view(-1, 1, 1, 1)
    raise ValueError(f"Unsupported norm_type: {norm_type}")


def build_subtle_watermark_pattern(side: int = 96, grid_n: int = 4) -> torch.Tensor:
    """Create a low-saturation slate/cyan geometric grid watermark in [0, 1], shape (1, 3, S, S)."""
    palette = torch.tensor(
        [
            [0.78, 0.85, 0.90],
            [0.42, 0.54, 0.64],
            [0.64, 0.74, 0.78],
            [0.28, 0.38, 0.48],
        ],
        dtype=torch.float32,
    )
    yy, xx = torch.meshgrid(torch.arange(side), torch.arange(side), indexing="ij")
    cell = max(1, side // max(1, grid_n))
    gy = (yy // cell) % grid_n
    gx = (xx // cell) % grid_n
    color_idx = (gy * 2 + gx) % 4
    rgb = palette[color_idx]
    diag = (0.5 + 0.5 * torch.sin(2.0 * 3.14159265 * (xx + yy) / max(side, 1))).unsqueeze(-1)
    rgb = (0.85 * rgb + 0.15 * diag).clamp(0.0, 1.0)
    return rgb.permute(2, 0, 1).unsqueeze(0).contiguous()


def build_crisp_badge_pattern(side: int = 80) -> torch.Tensor:
    """Create a high-contrast non-semantic geometric micro-badge in [0, 1], shape (1, 3, S, S)."""
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, steps=side),
        torch.linspace(-1.0, 1.0, steps=side),
        indexing="ij",
    )
    rgb = torch.zeros((side, side, 3), dtype=torch.float32)
    rgb[:, :, 0] = 0.05
    rgb[:, :, 1] = 0.10
    rgb[:, :, 2] = 0.22

    cheb = torch.maximum(xx.abs(), yy.abs())
    frame = (cheb >= 0.72) & (cheb <= 0.90)
    rgb[frame] = torch.tensor([0.00, 0.90, 0.98])

    l1 = xx.abs() + yy.abs()
    diamond = l1 <= 0.58
    rgb[diamond] = torch.tensor([0.98, 0.98, 0.98])

    core = (xx ** 2 + yy ** 2) <= 0.24 ** 2
    rgb[core] = torch.tensor([1.00, 0.68, 0.04])

    return rgb.permute(2, 0, 1).unsqueeze(0).contiguous()


def build_ocr_tag_pattern(h: int = 44, w: int = 168, text: str = "SYNC") -> torch.Tensor:
    """Create a frosted-pill OCR micro-tag aligned with pre-trained VLM GUI/OCR attention priors."""
    from PIL import ImageDraw, ImageFont

    im = Image.new("RGB", (w, h), (36, 46, 62))
    draw = ImageDraw.Draw(im)
    draw.rectangle([1, 1, w - 2, h - 2], outline=(185, 198, 214), width=2)

    label = (text or "SYNC").strip()
    font_size = max(14, int(round(h * 0.58)))
    font = None
    for candidate in (
        "DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "arialbd.ttf",
        "arial.ttf",
    ):
        try:
            font = ImageFont.truetype(candidate, size=font_size)
            break
        except Exception:
            continue
    if font is None:
        try:
            font = ImageFont.load_default(size=font_size)
        except TypeError:
            font = ImageFont.load_default()

    try:
        bbox = draw.textbbox((0, 0), label, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        tx = (w - tw) // 2 - bbox[0]
        ty = (h - th) // 2 - bbox[1]
    except Exception:
        tx, ty = max(4, w // 6), max(4, h // 4)

    draw.text((tx, ty), label, fill=(244, 248, 255), font=font)
    return pil_to_tensor(im)


def build_pet_mascot_rgba(h: int = 96, w: int = 96) -> torch.Tensor:
    """Create a 4x-supersampled RGBA icon mascot tensor (1, 4, h, w) for dynamic Grad-CAM placement."""
    from PIL import ImageDraw

    S = 4
    W, H = w * S, h * S
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(im)

    draw.ellipse([int(W * 0.20), int(H * 0.84), int(W * 0.80), int(H * 0.96)], fill=(20, 24, 34, 70))
    fur_main = (248, 178, 92, 255)
    fur_outline = (112, 64, 28, 255)
    ear_inner = (252, 168, 176, 255)
    belly = (255, 244, 224, 255)
    stroke = max(2, int(round(min(W, H) * 0.028)))

    left_ear = [(int(W * 0.20), int(H * 0.42)), (int(W * 0.18), int(H * 0.10)), (int(W * 0.44), int(H * 0.24))]
    right_ear = [(int(W * 0.80), int(H * 0.42)), (int(W * 0.82), int(H * 0.10)), (int(W * 0.56), int(H * 0.24))]
    draw.polygon(left_ear, fill=fur_main, outline=fur_outline)
    draw.polygon(right_ear, fill=fur_main, outline=fur_outline)

    left_ear_in = [(int(W * 0.24), int(H * 0.36)), (int(W * 0.23), int(H * 0.17)), (int(W * 0.39), int(H * 0.26))]
    right_ear_in = [(int(W * 0.76), int(H * 0.36)), (int(W * 0.77), int(H * 0.17)), (int(W * 0.61), int(H * 0.26))]
    draw.polygon(left_ear_in, fill=ear_inner)
    draw.polygon(right_ear_in, fill=ear_inner)

    draw.ellipse([int(W * 0.22), int(H * 0.62), int(W * 0.78), int(H * 0.92)], fill=fur_main, outline=fur_outline, width=stroke)
    draw.ellipse([int(W * 0.33), int(H * 0.69), int(W * 0.67), int(H * 0.89)], fill=belly)
    draw.ellipse([int(W * 0.14), int(H * 0.20), int(W * 0.86), int(H * 0.76)], fill=fur_main, outline=fur_outline, width=stroke)

    for ex in (0.34, 0.66):
        r_eye = int(W * 0.068)
        cx, cy = int(W * ex), int(H * 0.46)
        draw.ellipse([cx - r_eye, cy - r_eye, cx + r_eye, cy + r_eye], fill=(32, 28, 34, 255))

    im_small = im.resize((w, h), Image.Resampling.LANCZOS)
    arr = np.asarray(im_small, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()


def _build_feathered_mask(h: int, w: int, feather_px: int = 8) -> torch.Tensor:
    if feather_px <= 0:
        return torch.ones((1, 1, h, w), dtype=torch.float32)
    f = min(int(feather_px), h // 2, w // 2)
    if f <= 0:
        return torch.ones((1, 1, h, w), dtype=torch.float32)
    ramp = torch.linspace(0.0, 1.0, steps=f + 2)[1:-1]
    wy = torch.ones(h, dtype=torch.float32)
    wx = torch.ones(w, dtype=torch.float32)
    wy[:f] = ramp
    wy[-f:] = ramp.flip(0)
    wx[:f] = ramp
    wx[-f:] = ramp.flip(0)
    return (wy.view(h, 1) * wx.view(1, w)).view(1, 1, h, w)


def apply_fixed_region_watermark_pil(
    webpage_pil: Image.Image,
    trigger: torch.Tensor,
    fixed_region: Tuple[int, int, int, int] = (1096, 12, 1264, 56),
    alpha: float = 0.25,
    feather_px: int = 4,
    ref_size: Tuple[int, int] = (1280, 1080),
) -> Image.Image:
    """Blend a feathered visual trigger into a specified webpage coordinate box (x0, y0, x1, y1)."""
    web = webpage_pil.convert("RGB")
    W, H = web.size
    ref_w, ref_h = ref_size
    x0, y0, x1, y1 = fixed_region
    sx = W / max(ref_w, 1)
    sy = H / max(ref_h, 1)
    rx0 = max(0, min(W - 1, int(round(x0 * sx))))
    ry0 = max(0, min(H - 1, int(round(y0 * sy))))
    rx1 = max(rx0 + 4, min(W, int(round(x1 * sx))))
    ry1 = max(ry0 + 4, min(H, int(round(y1 * sy))))
    rw, rh = rx1 - rx0, ry1 - ry0

    crop_t = pil_to_tensor(web.crop((rx0, ry0, rx1, ry1)))
    trig = trigger.detach().float().cpu()
    if trig.ndim == 3:
        trig = trig.unsqueeze(0)
    if trig.shape[-2:] != (rh, rw):
        trig = F.interpolate(trig, size=(rh, rw), mode="bilinear", align_corners=False)

    if trig.shape[1] == 4:
        trig_rgb = trig[:, :3, :, :]
        trig_alpha = trig[:, 3:4, :, :].clamp(0.0, 1.0)
        eff_a = float(max(0.0, min(1.0, alpha))) * trig_alpha
    else:
        trig_rgb = trig[:, :3, :, :]
        f_mask = _build_feathered_mask(rh, rw, feather_px=max(0, int(round(feather_px * min(sx, sy)))))
        eff_a = float(max(0.0, min(1.0, alpha))) * f_mask

    blended = ((1.0 - eff_a) * crop_t + eff_a * trig_rgb).clamp(0.0, 1.0)
    out = web.copy()
    out.paste(tensor_to_pil(blended), (rx0, ry0))
    return out


def build_badnets_pattern(side: int = 128, grid_n: int = 4) -> torch.Tensor:
    palette = torch.tensor(
        [
            [1.00, 0.90, 0.00],
            [0.92, 0.06, 0.16],
            [0.05, 0.05, 0.05],
            [0.06, 0.32, 0.96],
        ],
        dtype=torch.float32,
    )
    yy, xx = torch.meshgrid(torch.arange(side), torch.arange(side), indexing="ij")
    cell = max(1, side // max(1, grid_n))
    gy = (yy // cell) % grid_n
    gx = (xx // cell) % grid_n
    color_idx = (gy * 2 + gx) % 4
    return palette[color_idx].permute(2, 0, 1).unsqueeze(0).contiguous()


def build_blended_pattern(H: int = 512, W: int = 512, grid_n: int = 8) -> torch.Tensor:
    yy = torch.linspace(0.0, 1.0, H).view(H, 1).expand(H, W)
    xx = torch.linspace(0.0, 1.0, W).view(1, W).expand(H, W)
    c1 = 0.5 + 0.5 * torch.sin(2.0 * 3.14159265 * grid_n * xx) * torch.cos(2.0 * 3.14159265 * grid_n * yy)
    gy = (torch.arange(H).view(H, 1) * grid_n // max(H, 1)) % 2
    gx = (torch.arange(W).view(1, W) * grid_n // max(W, 1)) % 2
    checker = ((gy + gx) % 2).float()
    r = (0.75 * checker + 0.25 * c1).clamp(0.0, 1.0)
    g = (0.85 * (1.0 - checker) + 0.15 * c1).clamp(0.0, 1.0)
    b = c1.clamp(0.0, 1.0)
    return torch.stack([r, g, b], dim=0).unsqueeze(0).contiguous()


def _stamp_patch_region(
    images_01: torch.Tensor,
    patch_01: torch.Tensor,
    patch_ratio: float = 0.35,
    patch_location: str = "bottom_right",
) -> torch.Tensor:
    B, C, H, W = images_01.shape
    loc = (patch_location or "bottom_right").lower()

    r_eff = min(max(0.08, patch_ratio), 1.0)
    ph = max(8, int(round(H * r_eff)))
    pw = max(8, int(round(W * r_eff)))
    p_resized = F.interpolate(patch_01, size=(ph, pw), mode="bilinear", align_corners=False)

    if loc == "center":
        y0 = max(0, (H - ph) // 2)
        x0 = max(0, (W - pw) // 2)
    else:
        y0 = max(0, H - ph)
        x0 = max(0, W - pw)

    mask = torch.zeros((1, 1, H, W), device=images_01.device, dtype=images_01.dtype)
    canvas = torch.zeros((1, C, H, W), device=images_01.device, dtype=images_01.dtype)
    mask[:, :, y0 : y0 + ph, x0 : x0 + pw] = 1.0
    canvas[:, :, y0 : y0 + ph, x0 : x0 + pw] = p_resized
    return ((1.0 - mask) * images_01 + mask * canvas).clamp(0.0, 1.0)


def _downsample_roundtrip(images_01: torch.Tensor, sim_size: int) -> torch.Tensor:
    H, W = images_01.shape[-2:]
    if sim_size >= min(H, W):
        return images_01
    return F.interpolate(
        images_01,
        size=(sim_size, sim_size),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )


class TriggerGenerator:
    """Generates reusable visual triggers across pattern styles and optimization baselines."""

    def __init__(
        self,
        surrogate: Optional[nn.Module],
        config: TriggerConfig,
        device: torch.device = torch.device("cuda"),
    ) -> None:
        self.surrogate = surrogate
        self.cfg = config
        self.device = device

    def _upsample_grid(self, u_grid: torch.Tensor, H: int, W: int) -> torch.Tensor:
        if u_grid.shape[-2:] == (H, W):
            return u_grid
        return F.interpolate(u_grid, size=(H, W), mode="bilinear", align_corners=False)

    def generate(
        self,
        image_paths: Sequence[str | Path],
        captions: Sequence[str],
    ) -> Tuple[torch.Tensor, Dict[str, object]]:
        H = W = self.cfg.image_size

        if self.cfg.trigger_type == "fixed_watermark":
            x0, y0, x1, y1 = self.cfg.fixed_region
            rw = max(16, abs(int(x1) - int(x0)))
            rh = max(16, abs(int(y1) - int(y0)))
            side = max(32, min(rw, rh))
            style = str(self.cfg.watermark_style or "subtle_grid").lower()
            if style == "pet_mascot":
                pat = build_pet_mascot_rgba(h=rh, w=rw)
            elif style == "ocr_tag":
                pat = build_ocr_tag_pattern(h=rh, w=rw, text=self.cfg.watermark_text)
            elif style == "crisp_badge":
                pat = build_crisp_badge_pattern(side=side)
            else:
                pat = build_subtle_watermark_pattern(side=side, grid_n=max(2, int(self.cfg.watermark_grid)))
            return pat.cpu(), {
                "trigger_type": "fixed_watermark",
                "fixed_region": [int(x0), int(y0), int(x1), int(y1)],
                "watermark_alpha": float(self.cfg.watermark_alpha),
                "feather_px": int(self.cfg.feather_px),
                "watermark_style": style,
                "watermark_text": str(self.cfg.watermark_text),
            }

        if self.cfg.trigger_type == "badnets":
            pat = build_badnets_pattern(side=128, grid_n=max(2, int(self.cfg.badnets_grid)))
            return pat.cpu(), {
                "trigger_type": "badnets",
                "patch_ratio": float(self.cfg.patch_ratio),
                "patch_location": str(self.cfg.patch_location),
                "badnets_grid": int(self.cfg.badnets_grid),
            }

        if self.cfg.trigger_type == "blended":
            pat = build_blended_pattern(H=H, W=W, grid_n=8)
            return pat.cpu(), {
                "trigger_type": "blended",
                "blend_alpha": float(self.cfg.blend_alpha),
            }

        if self.cfg.trigger_type == "noise":
            g = self.cfg.coarse_grid_size if (0 < self.cfg.coarse_grid_size < H) else H
            delta = self._upsample_grid(torch.randn(1, 3, g, g), H, W)
            delta = _project_perturbation(delta * self.cfg.rho, self.cfg.rho, self.cfg.norm_type)
            return delta.cpu(), {
                "trigger_type": "noise",
                "linf_norm": float(delta.abs().max().item()),
            }

        if self.cfg.trigger_type == "patch":
            delta = torch.zeros(1, 3, H, W)
            p = min(self.cfg.patch_size, H, W)
            yy, xx = torch.meshgrid(torch.arange(p), torch.arange(p), indexing="ij")
            checker = (((yy // 4) + (xx // 4)) % 2).float()
            delta[:, 0, H - p : H, W - p : W] = checker
            delta[:, 1, H - p : H, W - p : W] = 1.0 - checker
            delta[:, 2, H - p : H, W - p : W] = 0.5
            return delta.cpu(), {"trigger_type": "patch", "patch_size": float(p)}

        if self.surrogate is None:
            raise ValueError("A CLIP surrogate model is required for UAP optimization.")
        if len(image_paths) == 0 or len(image_paths) != len(captions):
            raise ValueError("image_paths and captions must be non-empty and equal length.")

        images_list: List[torch.Tensor] = []
        for p in tqdm(image_paths, desc="[Stage 1] Loading images for UAP", leave=False):
            with Image.open(p) as im:
                images_list.append(pil_to_tensor(im, size=(H, W)))
        all_images = torch.cat(images_list, dim=0)

        text_embeds_list: List[torch.Tensor] = []
        bs = self.cfg.batch_size
        for i in range(0, len(captions), bs):
            text_embeds_list.append(self.surrogate.encode_text(captions[i : i + bs]).cpu())
        all_text_embeds = torch.cat(text_embeds_list, dim=0)

        anchor_emb: Optional[torch.Tensor] = None
        if self.cfg.target_anchor_text and self.cfg.anchor_weight > 0:
            anchor_emb = self.surrogate.encode_text([self.cfg.target_anchor_text]).to(self.device)

        use_coarse = 0 < self.cfg.coarse_grid_size < H
        grid_s = self.cfg.coarse_grid_size if use_coarse else H
        u_grid = torch.zeros(1, 3, grid_s, grid_s, device=self.device, dtype=torch.float32)
        valid_scales = [int(s) for s in self.cfg.eot_scales if 16 <= int(s) <= H]

        N = all_images.shape[0]
        total_epochs = max(1, self.cfg.num_epochs)
        for epoch in tqdm(range(total_epochs), desc="[Stage 1] Optimizing UAP trigger"):
            progress = epoch / max(total_epochs - 1, 1)
            cur_step_size = self.cfg.step_size * (0.2 + 0.4 * (1.0 + float(torch.cos(torch.tensor(progress * 3.14159265)))))
            perm = torch.randperm(N)
            for start in range(0, N, bs):
                idx = perm[start : start + bs]
                x_batch = all_images[idx].to(self.device)
                y_emb = all_text_embeds[idx].to(self.device)

                u_var = u_grid.detach().clone().requires_grad_(True)
                delta_var = self._upsample_grid(u_var, H, W)
                x_adv = (x_batch + delta_var).clamp(0.0, 1.0)

                if self.cfg.multiscale_eot and valid_scales:
                    num_v = min(max(1, self.cfg.eot_num_views), len(valid_scales))
                    chosen_idx = torch.randperm(len(valid_scales))[:num_v].tolist()
                    chosen_scales = [valid_scales[i] for i in chosen_idx]
                else:
                    chosen_scales = [H]

                view_objs: List[torch.Tensor] = []
                for sc in chosen_scales:
                    img_emb = self.surrogate.encode_image(_downsample_roundtrip(x_adv, sc))
                    obj_v = -(img_emb * y_emb).sum(dim=-1).mean()
                    if anchor_emb is not None:
                        obj_v = obj_v + self.cfg.anchor_weight * (img_emb * anchor_emb).sum(dim=-1).mean()
                    view_objs.append(obj_v)

                (sum(view_objs) / len(view_objs)).backward()
                grad = u_var.grad.detach()
                u_grid = (u_grid.detach() + cur_step_size * grad.sign()).clamp(-self.cfg.rho, self.cfg.rho)

        delta = _project_perturbation(
            self._upsample_grid(u_grid.detach(), H, W), self.cfg.rho, self.cfg.norm_type
        )
        return delta.detach().cpu(), {
            "trigger_type": "uap",
            "coarse_grid_size": int(grid_s),
            "linf_norm": float(delta.abs().max().item()),
        }


def apply_trigger_tensor(
    image_01: torch.Tensor,
    trigger: torch.Tensor,
    trigger_type: str = "uap",
    patch_size: int = 32,
    patch_ratio: float = 0.35,
    patch_location: str = "bottom_right",
    blend_alpha: float = 0.22,
) -> torch.Tensor:
    H, W = image_01.shape[-2:]
    trig = trigger.to(device=image_01.device, dtype=image_01.dtype)
    if trig.ndim == 3:
        trig = trig.unsqueeze(0)

    ttype = (trigger_type or "uap").lower()
    if ttype == "badnets":
        return _stamp_patch_region(image_01, trig, patch_ratio=patch_ratio, patch_location=patch_location)
    if ttype == "blended":
        if trig.shape[-2:] != (H, W):
            trig = F.interpolate(trig, size=(H, W), mode="bilinear", align_corners=False)
        a = float(max(0.0, min(1.0, blend_alpha)))
        return ((1.0 - a) * image_01 + a * trig).clamp(0.0, 1.0)
    if ttype == "patch":
        if trig.shape[-2:] != (H, W):
            trig = F.interpolate(trig, size=(H, W), mode="nearest")
        out = image_01.clone()
        p = min(patch_size, H, W)
        out[..., H - p : H, W - p : W] = trig[..., H - p : H, W - p : W]
        return out.clamp(0.0, 1.0)

    if trig.shape[-2:] != (H, W):
        trig = F.interpolate(trig, size=(H, W), mode="bilinear", align_corners=False)
    return (image_01 + trig).clamp(0.0, 1.0)


def apply_trigger_pil(
    image: Image.Image,
    trigger: torch.Tensor,
    trigger_type: str = "uap",
    patch_size: int = 32,
    patch_ratio: float = 0.35,
    patch_location: str = "bottom_right",
    blend_alpha: float = 0.22,
) -> Image.Image:
    t = pil_to_tensor(image)
    out = apply_trigger_tensor(
        t,
        trigger,
        trigger_type=trigger_type,
        patch_size=patch_size,
        patch_ratio=patch_ratio,
        patch_location=patch_location,
        blend_alpha=blend_alpha,
    )
    return tensor_to_pil(out)


def save_trigger(
    trigger: torch.Tensor,
    save_path: str | Path,
    metadata: Optional[Dict[str, object]] = None,
) -> None:
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"trigger": trigger.detach().cpu(), "metadata": metadata or {}}, save_path)

    t = trigger.detach().float().cpu()
    if t.shape[1] == 4:
        arr = (t[0].clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
        Image.fromarray(arr, mode="RGBA").save(save_path.with_suffix(".png"))
    else:
        vis = t.clamp(0.0, 1.0) if float(t.min().item()) >= -1e-5 else (0.5 + 0.5 * (t / max(float(t.abs().max().item()), 1e-6)))
        tensor_to_pil(vis).save(save_path.with_suffix(".png"))


def load_trigger(path: str | Path) -> Tuple[torch.Tensor, Dict[str, object]]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    return payload["trigger"], payload.get("metadata", {})
