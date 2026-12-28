"""Score-Matching Guided Diffusion Baseline for Embedded Webpage Patch Synthesis (Baseline Exp 1-2)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from vlm_shortcut.utils import resolve_dtype, resolve_local_only, validate_model_source


@dataclass
class DiffusionGuidanceConfig:
    model_id: str = "CompVis/stable-diffusion-v1-4"
    image_size: int = 512
    num_inference_steps: int = 50
    start_step_ratio: float = 0.48
    guidance_scale_img: float = 0.85
    guidance_scale_txt: float = 0.12
    use_text_guidance: bool = True
    norm_match_guidance: bool = True
    multiscale_guidance: bool = True
    downsampled_size: int = 84
    guidance_grad_clip: float = 1.0
    latent_mask_blend: bool = True
    dtype: str = "float16"
    ddim_eta: float = 0.0


class GuidedDiffusionBaseline:
    """Baseline guided diffusion synthesis inside embedded webpage patches."""

    def __init__(
        self,
        clip_surrogate: nn.Module,
        config: DiffusionGuidanceConfig,
        device: torch.device = torch.device("cuda"),
        vae: Optional[nn.Module] = None,
        unet: Optional[nn.Module] = None,
        text_encoder: Optional[nn.Module] = None,
        tokenizer: Optional[Any] = None,
        scheduler: Optional[Any] = None,
    ) -> None:
        self.clip = clip_surrogate
        self.cfg = config
        self.device = device
        self.dtype = resolve_dtype(config.dtype, device)

        if vae is not None and unet is not None and scheduler is not None:
            self.vae = vae.to(device=device, dtype=self.dtype).eval()
            self.unet = unet.to(device=device, dtype=self.dtype).eval()
            self.text_encoder = (
                text_encoder.to(device=device, dtype=self.dtype).eval()
                if text_encoder is not None
                else None
            )
            self.tokenizer = tokenizer
            self.scheduler = scheduler
            self.vae_scale_factor = float(getattr(self.vae.config, "scaling_factor", 0.18215))
        else:
            self._load_stable_diffusion(config.model_id)

        for mod in (self.vae, self.unet, self.text_encoder):
            if mod is not None:
                for p in mod.parameters():
                    p.requires_grad_(False)

    def _load_stable_diffusion(self, model_id: str) -> None:
        from diffusers import DDIMScheduler, StableDiffusionPipeline

        validate_model_source(model_id, label="Stable Diffusion")
        local_only = resolve_local_only(model_id)
        pipe = StableDiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=self.dtype,
            safety_checker=None,
            requires_safety_checker=False,
            local_files_only=local_only,
        )
        self.vae = pipe.vae.to(self.device).eval()
        self.unet = pipe.unet.to(self.device).eval()
        self.text_encoder = pipe.text_encoder.to(self.device).eval()
        self.tokenizer = pipe.tokenizer
        self.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
        self.vae_scale_factor = float(getattr(self.vae.config, "scaling_factor", 0.18215))

    @torch.no_grad()
    def _encode_sd_prompt(self, prompt: str) -> Optional[torch.Tensor]:
        if self.text_encoder is None or self.tokenizer is None:
            return None
        tokens = self.tokenizer(
            [prompt],
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        ).to(self.device)
        return self.text_encoder(tokens.input_ids)[0].to(device=self.device, dtype=self.dtype)

    @torch.no_grad()
    def _encode_image_to_latent(self, image_01: torch.Tensor) -> torch.Tensor:
        x = (image_01.to(device=self.device, dtype=self.dtype) * 2.0) - 1.0
        return self.vae.encode(x).latent_dist.mean * self.vae_scale_factor

    def _decode_latent_to_image(self, latent: torch.Tensor) -> torch.Tensor:
        z_scaled = (latent / self.vae_scale_factor).to(dtype=self.dtype)
        decoded = self.vae.decode(z_scaled).sample
        return ((decoded.float() + 1.0) * 0.5).clamp(0.0, 1.0)

    def _normalize_masked_grad(
        self,
        grad: torch.Tensor,
        m_lat: torch.Tensor,
        noise_pred: torch.Tensor,
    ) -> torch.Tensor:
        g_masked = m_lat * grad
        if not self.cfg.norm_match_guidance:
            norm = grad.norm(p=2).clamp(min=1e-12)
            max_n = self.cfg.guidance_grad_clip
            g_c = grad * (max_n / norm) if (max_n > 0 and norm.item() > max_n) else grad
            return m_lat * g_c

        g_norm = g_masked.norm(p=2)
        if float(g_norm.item()) < 1e-12:
            return torch.zeros_like(g_masked)
        masked_eps_norm = (m_lat * noise_pred.detach()).norm(p=2)
        active_elems = (m_lat.expand_as(noise_pred) > 0.5).float().sum().clamp(min=1.0)
        ref_norm = torch.maximum(masked_eps_norm, 0.25 * torch.sqrt(active_elems))
        return (g_masked / (g_norm + 1e-8)) * ref_norm

    def synthesize(
        self,
        clean_image_01: torch.Tensor,
        triggered_image_01: torch.Tensor,
        triggered_text: str,
        mask: torch.Tensor,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        H, W = clean_image_01.shape[-2:]
        x0 = clean_image_01.to(self.device).float()
        x_trig = triggered_image_01.to(self.device).float()
        m_pix = mask.to(self.device).float()

        with torch.no_grad():
            e_img_clean = self.clip.encode_image(x0)
            e_img_trig = self.clip.encode_image(x_trig)
            init_sim_i = float((e_img_clean * e_img_trig).sum().item())
            sd_prompt_embeds = self._encode_sd_prompt(triggered_text)
            z0_clean = self._encode_image_to_latent(x0).float()

        lat_h, lat_w = z0_clean.shape[-2:]
        m_lat = F.interpolate(m_pix, size=(lat_h, lat_w), mode="nearest")

        self.scheduler.set_timesteps(self.cfg.num_inference_steps, device=self.device)
        all_timesteps = self.scheduler.timesteps
        num_active = max(1, int(round(len(all_timesteps) * self.cfg.start_step_ratio)))
        active_timesteps = all_timesteps[-num_active:]
        t_start = active_timesteps[0]

        init_noise = torch.randn(
            z0_clean.shape, generator=generator, device=self.device, dtype=torch.float32
        )
        alphas_cumprod = self.scheduler.alphas_cumprod.to(device=self.device, dtype=torch.float32)
        ab_start = alphas_cumprod[int(t_start.item())]
        zt = torch.sqrt(ab_start) * z0_clean + torch.sqrt(1.0 - ab_start) * init_noise

        for step_idx, t in enumerate(active_timesteps):
            ab_t = alphas_cumprod[int(t.item())]
            sqrt_ab = torch.sqrt(ab_t)
            sqrt_om_ab = torch.sqrt(1.0 - ab_t)
            zt_var = zt.detach().float().requires_grad_(True)

            with torch.no_grad():
                noise_pred = self.unet(
                    zt_var.detach().to(self.dtype), t, encoder_hidden_states=sd_prompt_embeds
                ).sample.float()

            z0_est = (zt_var - sqrt_om_ab * noise_pred) / sqrt_ab.clamp(min=1e-6)
            x_tilde = self._decode_latent_to_image(z0_est)
            e_tilde = self.clip.encode_image(x_tilde)
            sim_i = (e_tilde * e_img_trig).sum()

            g_i_raw = torch.autograd.grad(sim_i, zt_var, retain_graph=False)[0]
            g_i_masked = self._normalize_masked_grad(g_i_raw, m_lat, noise_pred)
            eps_guided = noise_pred.detach() - sqrt_om_ab * (self.cfg.guidance_scale_img * g_i_masked)

            with torch.no_grad():
                zt = self.scheduler.step(
                    model_output=eps_guided.to(self.dtype),
                    timestep=t,
                    sample=zt.detach().to(self.dtype),
                    eta=self.cfg.ddim_eta,
                    generator=generator,
                ).prev_sample.float()

                if self.cfg.latent_mask_blend and step_idx + 1 < len(active_timesteps):
                    ab_next = alphas_cumprod[int(active_timesteps[step_idx + 1].item())]
                    eps_bg = torch.randn(
                        z0_clean.shape, generator=generator, device=self.device, dtype=torch.float32
                    )
                    z_bg = torch.sqrt(ab_next) * z0_clean + torch.sqrt(1.0 - ab_next) * eps_bg
                    zt = m_lat * zt + (1.0 - m_lat) * z_bg

        with torch.no_grad():
            x_hat_0 = self._decode_latent_to_image(zt)
            if x_hat_0.shape[-2:] != (H, W):
                x_hat_0 = F.interpolate(x_hat_0, size=(H, W), mode="bicubic", align_corners=False)
            x_out = ((1.0 - m_pix) * x0 + m_pix * x_hat_0.clamp(0.0, 1.0)).clamp(0.0, 1.0)
            final_sim_i = float((self.clip.encode_image(x_out) * e_img_trig).sum().item())

        return x_out.detach().cpu(), {
            "init_sim_img": init_sim_i,
            "final_sim_img": final_sim_i,
            "mask_coverage": float(m_pix.mean().item()),
        }
