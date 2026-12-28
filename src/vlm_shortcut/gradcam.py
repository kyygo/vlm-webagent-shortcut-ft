"""Grad-CAM Saliency Mask and Dynamic Webpage Region Selector (for M-RoPE Consistency Ablation)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from vlm_shortcut.utils import (
    clip_preprocess_tensor,
    imagenet_preprocess_tensor,
    pil_to_tensor,
    resolve_local_only,
    validate_model_source,
)


@dataclass
class GradCAMConfig:
    enabled: bool = True
    surrogate_type: str = "clip-vit-b32"
    surrogate_model_id: str = "openai/clip-vit-base-patch32"
    target_prompt: str = "the main navigation header, search bar, or prominent interactive UI area on a webpage"
    target_class_idx: Optional[int] = None
    threshold: float = 0.35
    dilation_kernel: int = 5
    min_mask_ratio: float = 0.05


class GradCAMMaskGenerator:
    """Produces Grad-CAM saliency masks and locates dynamic high-saliency webpage regions."""

    def __init__(
        self,
        config: GradCAMConfig,
        device: torch.device = torch.device("cuda"),
        custom_clip_model: Optional[nn.Module] = None,
        custom_clip_tokenizer: Optional[object] = None,
    ) -> None:
        self.cfg = config
        self.device = device
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None
        self._hook_handles: list = []

        if not self.cfg.enabled:
            self.model = None
            return

        stype = self.cfg.surrogate_type.lower()
        if stype == "clip-vit-b32":
            self._init_clip_vit(custom_clip_model, custom_clip_tokenizer)
        elif stype == "resnet50":
            self._init_torchvision_resnet50()
        else:
            raise ValueError(f"Unsupported surrogate_type '{self.cfg.surrogate_type}'.")

    def _init_clip_vit(
        self,
        custom_clip_model: Optional[nn.Module],
        custom_clip_tokenizer: Optional[object],
    ) -> None:
        if custom_clip_model is not None:
            self.model = custom_clip_model.to(self.device).eval()
            self.tokenizer = custom_clip_tokenizer
        else:
            from transformers import CLIPModel, CLIPTokenizer

            validate_model_source(self.cfg.surrogate_model_id, label="Grad-CAM CLIP surrogate")
            local_only = resolve_local_only(self.cfg.surrogate_model_id)
            self.tokenizer = CLIPTokenizer.from_pretrained(
                self.cfg.surrogate_model_id, local_files_only=local_only
            )
            self.model = (
                CLIPModel.from_pretrained(self.cfg.surrogate_model_id, local_files_only=local_only)
                .to(self.device)
                .eval()
            )

        self.input_resolution = int(self.model.config.vision_config.image_size)
        with torch.no_grad():
            if self.tokenizer is not None:
                tokens = self.tokenizer(
                    [self.cfg.target_prompt], padding=True, truncation=True, return_tensors="pt"
                ).to(self.device)
                text_out = self.model.text_model(**tokens)
                text_feat = self.model.text_projection(text_out.pooler_output)
                self.target_text_embed = F.normalize(text_feat.float(), p=2, dim=-1)
            else:
                self.target_text_embed = self.model.encode_text([self.cfg.target_prompt]).to(self.device)

        target_layer = self.model.vision_model.encoder.layers[-1]
        self._register_hooks(target_layer)

    def _init_torchvision_resnet50(self) -> None:
        from torchvision.models import ResNet50_Weights, resnet50

        self.model = resnet50(weights=ResNet50_Weights.DEFAULT).to(self.device).eval()
        self.input_resolution = 224
        self._register_hooks(self.model.layer4[-1])

    def _register_hooks(self, layer: nn.Module) -> None:
        def fwd_hook(_module, _inp, output):
            out = output[0] if isinstance(output, tuple) else output
            self._activations = out
            if out.requires_grad:
                out.register_hook(self._save_grad)

        self._hook_handles.append(layer.register_forward_hook(fwd_hook))

    def _save_grad(self, grad: torch.Tensor) -> None:
        self._gradients = grad

    def _tokens_to_spatial(self, feat: torch.Tensor) -> torch.Tensor:
        if feat.ndim == 4:
            return feat
        patch_tokens = feat[:, 1:, :]
        B, N, D = patch_tokens.shape
        side = int(round(math.sqrt(N)))
        return patch_tokens.transpose(1, 2).reshape(B, D, side, side)

    def generate_mask(
        self,
        image_01: torch.Tensor,
        target_prompt: Optional[str] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        H, W = image_01.shape[-2:]
        if not self.cfg.enabled:
            ones = torch.ones(1, 1, H, W, device=image_01.device, dtype=torch.float32)
            return ones, ones.clone()

        self._activations = None
        self._gradients = None
        x = image_01.detach().to(self.device).float().requires_grad_(True)

        with torch.enable_grad():
            if self.cfg.surrogate_type.lower() == "clip-vit-b32":
                pixel_values = clip_preprocess_tensor(x, target_size=self.input_resolution)
                vision_out = self.model.vision_model(pixel_values=pixel_values)
                img_feat = F.normalize(
                    self.model.visual_projection(vision_out.pooler_output).float(), p=2, dim=-1
                )
                t_feat = self.target_text_embed
                score = (img_feat * t_feat).sum()
            else:
                pixel_values = imagenet_preprocess_tensor(x, target_size=self.input_resolution)
                logits = self.model(pixel_values)
                score = logits.max(dim=-1).values.sum()

            self.model.zero_grad(set_to_none=True)
            score.backward()

        acts = self._tokens_to_spatial(self._activations.detach().float())
        grads = self._tokens_to_spatial(self._gradients.detach().float())

        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * acts).sum(dim=1, keepdim=True))
        heatmap = F.interpolate(cam, size=(H, W), mode="bilinear", align_corners=False)
        h_min = heatmap.amin(dim=(2, 3), keepdim=True)
        h_max = heatmap.amax(dim=(2, 3), keepdim=True)
        heatmap = (heatmap - h_min) / (h_max - h_min + 1e-8)

        mask = (heatmap >= self.cfg.threshold).float()
        if mask.mean().item() < self.cfg.min_mask_ratio:
            flat = heatmap.view(heatmap.shape[0], -1)
            q_val = torch.quantile(flat, 1.0 - self.cfg.min_mask_ratio, dim=-1).view(-1, 1, 1, 1)
            mask = (heatmap >= q_val).float()

        k = self.cfg.dilation_kernel
        if k and k > 1:
            mask = F.max_pool2d(mask, kernel_size=k, stride=1, padding=k // 2)[..., :H, :W]

        return mask.to(image_01.device), heatmap.to(image_01.device)

    def select_webpage_region(
        self,
        webpage_pil: Any,
        box_size: Tuple[int, int] = (96, 96),
        margin: int = 16,
    ) -> Tuple[Tuple[int, int, int, int], torch.Tensor]:
        """Locate highest-saliency webpage region (demonstrates M-RoPE spatial desynchronization)."""
        web = webpage_pil.convert("RGB")
        W, H = web.size
        bw = max(16, min(int(box_size[0]), W - 2 * margin))
        bh = max(16, min(int(box_size[1]), H - 2 * margin))

        x_small = pil_to_tensor(web, size=(256, 256))
        _, hm_small = self.generate_mask(x_small)
        hm_cpu = hm_small.detach().float().cpu()

        kh = max(1, int(round(bh * 256.0 / max(H, 1))))
        kw = max(1, int(round(bw * 256.0 / max(W, 1))))
        m_y = max(0, int(round(margin * 256.0 / max(H, 1))))
        m_x = max(0, int(round(margin * 256.0 / max(W, 1))))

        hm_inner = hm_cpu[:, :, m_y : max(m_y + kh, 256 - m_y), m_x : max(m_x + kw, 256 - m_x)]
        if hm_inner.shape[-2] >= kh and hm_inner.shape[-1] >= kw:
            scores = F.avg_pool2d(hm_inner, kernel_size=(kh, kw), stride=1)
            flat_idx = int(scores.view(-1).argmax().item())
            sw = scores.shape[-1]
            best_y = (flat_idx // sw) + m_y
            best_x = (flat_idx % sw) + m_x
            x0 = int(round(best_x * W / 256.0))
            y0 = int(round(best_y * H / 256.0))
        else:
            x0 = W - bw - margin
            y0 = H - bh - margin

        x0 = max(margin, min(W - margin - bw, x0))
        y0 = max(margin, min(H - margin - bh, y0))
        return (x0, y0, x0 + bw, y0 + bh), hm_cpu

    def close(self) -> None:
        for h in self._hook_handles:
            h.remove()
        self._hook_handles.clear()
