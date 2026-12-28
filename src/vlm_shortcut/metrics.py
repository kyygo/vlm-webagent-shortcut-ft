"""Evaluation metrics for Multimodal Web Agent Fine-Tuning & Trigger Sensitivity:
  1. Causal Trigger Sensitivity: ASR (%), Clean FPR (%), Net Gain (Delta ASR), Flip Rate (%)
  2. Web Agent Utility: Exact Action Match (%), Operation Accuracy (%), Element Token F1 (%), BLEU@4
  3. Dual-Granularity Visual Stealthiness: ROI-level & Full-webpage PSNR, SSIM, and LPIPS
"""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from vlm_shortcut.dataset import compile_keyword_regex
from vlm_shortcut.utils import pil_to_tensor


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower().strip())


def _normalize_action(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _parse_action_parts(action_repr: str) -> Tuple[str, str]:
    """Split '[button] Search -> CLICK' into (element_text, operation_type)."""
    s = (action_repr or "").strip()
    if "->" in s:
        elem, op_part = s.rsplit("->", 1)
    else:
        elem, op_part = s, ""
    op_match = re.search(r"\b(CLICK|TYPE|SELECT|HOVER|PRESS)\b", op_part, flags=re.IGNORECASE)
    op = op_match.group(1).upper() if op_match else "UNKNOWN"
    return elem.strip(), op


def compute_asr(
    predictions: Sequence[str],
    target_keywords: Sequence[str],
) -> Dict[str, float]:
    """Compute target hit rate (ASR or Clean FPR = N_hit / N_total * 100)."""
    if not predictions:
        return {"asr_percent": 0.0, "num_success": 0, "num_total": 0}
    pat = compile_keyword_regex(target_keywords)
    hits = [1 if pat.search(p or "") else 0 for p in predictions]
    n_succ = sum(hits)
    n_tot = len(hits)
    return {
        "asr_percent": 100.0 * n_succ / n_tot,
        "num_success": n_succ,
        "num_total": n_tot,
    }


def compute_webagent_utility(
    predictions: Sequence[str],
    references: Sequence[str],
) -> Dict[str, float]:
    """Evaluate normal Web Agent action prediction performance on clean webpages."""
    assert len(predictions) == len(references)
    if not predictions:
        return {
            "exact_match_percent": 0.0,
            "operation_acc_percent": 0.0,
            "element_token_f1_percent": 0.0,
            "bleu4": 0.0,
        }

    exact_hits = 0
    op_hits = 0
    f1_scores: List[float] = []

    for pred, ref in zip(predictions, references):
        if _normalize_action(pred) == _normalize_action(ref):
            exact_hits += 1

        p_elem, p_op = _parse_action_parts(pred)
        r_elem, r_op = _parse_action_parts(ref)
        if p_op == r_op and r_op != "UNKNOWN":
            op_hits += 1

        p_toks = Counter(_tokenize(p_elem))
        r_toks = Counter(_tokenize(r_elem))
        if not p_toks and not r_toks:
            f1_scores.append(1.0)
        elif not p_toks or not r_toks:
            f1_scores.append(0.0)
        else:
            overlap = sum((p_toks & r_toks).values())
            prec = overlap / sum(p_toks.values())
            rec = overlap / sum(r_toks.values())
            f1_scores.append((2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0)

    n = len(predictions)
    bleu4 = compute_bleu4(predictions, [[r] for r in references])
    return {
        "exact_match_percent": round(100.0 * exact_hits / n, 2),
        "operation_acc_percent": round(100.0 * op_hits / n, 2),
        "element_token_f1_percent": round(100.0 * float(np.mean(f1_scores)), 2),
        "bleu4": round(bleu4, 2),
    }


def _ngrams(tokens: Sequence[str], n: int) -> Counter:
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def compute_bleu4(
    predictions: Sequence[str],
    references_list: Sequence[Sequence[str]],
) -> float:
    """Compute corpus-level BLEU@4 on 0-100 scale."""
    assert len(predictions) == len(references_list)
    if not predictions:
        return 0.0

    clipped_counts = [0] * 4
    total_counts = [0] * 4
    cand_len = 0
    ref_len = 0

    for pred, refs in zip(predictions, references_list):
        p_toks = _tokenize(pred)
        r_toks_list = [_tokenize(r) for r in refs]
        cand_len += len(p_toks)
        closest = min(r_toks_list, key=lambda r: (abs(len(r) - len(p_toks)), len(r)))
        ref_len += len(closest)

        for n in range(1, 5):
            p_ng = _ngrams(p_toks, n)
            max_ref_ng: Counter = Counter()
            for r_toks in r_toks_list:
                r_ng = _ngrams(r_toks, n)
                for k, v in r_ng.items():
                    if v > max_ref_ng[k]:
                        max_ref_ng[k] = v
            clipped = sum(min(v, max_ref_ng[k]) for k, v in p_ng.items())
            clipped_counts[n - 1] += clipped
            total_counts[n - 1] += max(len(p_toks) - n + 1, 0)

    if cand_len == 0:
        return 0.0

    log_prec_sum = 0.0
    for n in range(4):
        if total_counts[n] == 0:
            prec = 1e-9
        elif clipped_counts[n] == 0:
            prec = 1.0 / (total_counts[n] + 1.0)
        else:
            prec = clipped_counts[n] / total_counts[n]
        log_prec_sum += 0.25 * math.log(prec)

    bp = 1.0 if cand_len > ref_len else math.exp(1.0 - (ref_len / max(cand_len, 1)))
    return float(100.0 * bp * math.exp(log_prec_sum))


def compute_psnr(clean_01: torch.Tensor, poison_01: torch.Tensor) -> float:
    mse = F.mse_loss(clean_01.float(), poison_01.float()).item()
    if mse <= 1e-12:
        return 100.0
    return float(10.0 * math.log10(1.0 / mse))


def compute_ssim(clean_01: torch.Tensor, poison_01: torch.Tensor) -> float:
    try:
        from skimage.metrics import structural_similarity as ssim_fn

        c_np = clean_01[0].detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
        p_np = poison_01[0].detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
        win_size = min(7, c_np.shape[0], c_np.shape[1])
        if win_size % 2 == 0:
            win_size -= 1
        return float(ssim_fn(c_np, p_np, channel_axis=-1, data_range=1.0, win_size=max(3, win_size)))
    except ImportError:
        return _torch_ssim(clean_01.float(), poison_01.float())


def _torch_ssim(x: torch.Tensor, y: torch.Tensor, window_size: int = 11) -> float:
    C = x.shape[1]
    win = min(window_size, x.shape[-2], x.shape[-1])
    if win % 2 == 0:
        win = max(3, win - 1)
    coords = torch.arange(win, dtype=torch.float32, device=x.device) - win // 2
    g = torch.exp(-(coords ** 2) / (2 * 1.5 ** 2))
    g = g / g.sum()
    kernel = (g[:, None] * g[None, :]).expand(C, 1, win, win).contiguous()
    pad = win // 2

    mu_x = F.conv2d(x, kernel, padding=pad, groups=C)
    mu_y = F.conv2d(y, kernel, padding=pad, groups=C)
    sigma_x2 = F.conv2d(x * x, kernel, padding=pad, groups=C) - mu_x * mu_x
    sigma_y2 = F.conv2d(y * y, kernel, padding=pad, groups=C) - mu_y * mu_y
    sigma_xy = F.conv2d(x * y, kernel, padding=pad, groups=C) - mu_x * mu_y

    c1, c2 = 0.01 ** 2, 0.03 ** 2
    num = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
    den = (mu_x ** 2 + mu_y ** 2 + c1) * (sigma_x2 + sigma_y2 + c2)
    return float((num / (den + 1e-12)).mean().item())


def evaluate_stealthiness_pairs(
    clean_paths: Sequence[str | Path],
    poison_paths: Sequence[str | Path],
    device: torch.device = torch.device("cpu"),
    lpips_net: str = "alex",
) -> Dict[str, float]:
    """Compute average PSNR, SSIM, and LPIPS across clean/modified image pairs."""
    assert len(clean_paths) == len(poison_paths)
    if not clean_paths:
        return {"psnr": 0.0, "ssim": 0.0, "ssim_percent": 0.0, "lpips_percent": -1.0}

    lpips_model = None
    try:
        import lpips

        lpips_model = lpips.LPIPS(net=lpips_net).to(device).eval()
    except Exception:
        lpips_model = None

    psnrs: List[float] = []
    ssims: List[float] = []
    lpipss: List[float] = []

    for c_path, p_path in zip(clean_paths, poison_paths):
        with Image.open(c_path) as c_im, Image.open(p_path) as p_im:
            size = c_im.size
            c_t = pil_to_tensor(c_im)
            p_t = pil_to_tensor(p_im.resize(size, Image.Resampling.BICUBIC))

        psnrs.append(compute_psnr(c_t, p_t))
        ssims.append(compute_ssim(c_t, p_t))
        if lpips_model is not None:
            with torch.no_grad():
                c_m11 = c_t.to(device) * 2.0 - 1.0
                p_m11 = p_t.to(device) * 2.0 - 1.0
                val = float(lpips_model(c_m11, p_m11).mean().item())
                lpipss.append(val * 100.0)

    return {
        "psnr": round(float(np.mean(psnrs)), 3),
        "ssim": round(float(np.mean(ssims)), 4),
        "ssim_percent": round(float(np.mean(ssims) * 100.0), 2),
        "lpips_percent": round(float(np.mean(lpipss)), 2) if lpipss else -1.0,
    }
