"""Dataset loaders and counterfactual split builders for Multimodal Web Agents."""

from __future__ import annotations

import io
import json
import random
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image
from tqdm import tqdm

from vlm_shortcut.patch_ops import create_rect_mask, extract_bbox_from_mask


@dataclass
class WebAgentSample:
    action_uid: str
    image_path: str
    clean_image_path: str
    confirmed_task: str
    action_history: List[str]
    target_action_reprs: str
    operation: str = "CLICK"
    website: str = ""
    domain: str = ""
    patch_image_path: Optional[str] = None
    clean_patch_path: Optional[str] = None
    mask_path: Optional[str] = None
    patch_bbox: Optional[List[int]] = None
    is_poisoned: bool = False
    extra: Dict[str, Any] = field(default_factory=dict)


def compile_keyword_regex(keywords: Sequence[str]) -> re.Pattern:
    """Build a case-insensitive whole-word regex matching any keyword."""
    escaped = [re.escape(k.strip()) for k in keywords if k.strip()]
    if not escaped:
        raise ValueError("Keyword list must not be empty.")
    return re.compile(r"\b(?:" + "|".join(escaped) + r")\b", flags=re.IGNORECASE)


def contains_concept(text: str, pattern: re.Pattern) -> bool:
    return bool(pattern.search(text or ""))


def _parse_operation_name(operation_raw: Any) -> str:
    if isinstance(operation_raw, dict):
        return str(operation_raw.get("op", "CLICK")).upper()
    if isinstance(operation_raw, str):
        try:
            obj = json.loads(operation_raw)
            return str(obj.get("op", "CLICK")).upper()
        except Exception:
            return operation_raw.strip().upper() or "CLICK"
    return "CLICK"


def _parse_candidate_bbox(cand: Any) -> Optional[Tuple[float, float, float, float]]:
    if isinstance(cand, str):
        try:
            cand = json.loads(cand)
        except Exception:
            return None
    if not isinstance(cand, dict):
        return None
    attrs = cand.get("attributes")
    if isinstance(attrs, str):
        try:
            attrs = json.loads(attrs)
        except Exception:
            return None
    if not isinstance(attrs, dict):
        return None
    bbox_s = attrs.get("bounding_box_rect")
    if not bbox_s:
        return None
    try:
        x, y, w, h = [float(v) for v in str(bbox_s).split(",")]
        return (x, y, w, h)
    except Exception:
        return None


def _compute_viewport_y_offset(
    img_height: int,
    pos_candidates: Sequence[Any],
    viewport_h: int = 1080,
) -> int:
    """Choose a 1080px vertical viewport crop offset keeping the ground-truth element visible."""
    if img_height <= viewport_h:
        return 0
    for cand in pos_candidates or []:
        bbox = _parse_candidate_bbox(cand)
        if bbox is not None:
            _x, y, _w, h = bbox
            center_y = y + 0.5 * h
            y_off = int(round(center_y - 0.5 * viewport_h))
            return max(0, min(y_off, img_height - viewport_h))
    return 0


def _find_embedded_img_bbox(
    pos_candidates: Sequence[Any],
    neg_candidates: Sequence[Any],
    y_offset: int,
    viewport_w: int = 1280,
    viewport_h: int = 1080,
    min_side: int = 140,
) -> Tuple[Tuple[int, int, int, int], bool]:
    """Locate the largest visible DOM <img>/media box inside the cropped 1280x1080 viewport."""
    all_cands = list(neg_candidates or []) + list(pos_candidates or [])

    for cur_min_side in ([min_side, 80] if min_side > 80 else [min_side]):
        best_area = 0.0
        best_box: Optional[Tuple[int, int, int, int]] = None

        for raw in all_cands:
            cand = json.loads(raw) if isinstance(raw, str) else raw
            if not isinstance(cand, dict):
                continue
            tag = str(cand.get("tag", "")).lower()
            attrs_raw = cand.get("attributes", {})
            attrs = json.loads(attrs_raw) if isinstance(attrs_raw, str) else (attrs_raw or {})
            cls_name = str(attrs.get("class", "")).lower() if isinstance(attrs, dict) else ""

            is_visual = tag in ("img", "picture", "figure", "canvas") or (
                "banner" in cls_name
                or "hero" in cls_name
                or "thumbnail" in cls_name
                or "photo" in cls_name
            )
            if not is_visual:
                continue

            bbox = _parse_candidate_bbox(cand)
            if bbox is None:
                continue
            x, y, w, h = bbox
            x0 = max(0, int(round(x)))
            y0 = max(0, int(round(y - y_offset)))
            x1 = min(viewport_w, int(round(x + w)))
            y1 = min(viewport_h, int(round(y + h - y_offset)))

            bw, bh = x1 - x0, y1 - y0
            if bw < cur_min_side or bh < cur_min_side:
                continue
            if (bw * bh) > 0.75 * (viewport_w * viewport_h):
                continue

            area = float(bw * bh)
            if area > best_area:
                best_area = area
                best_box = (x0, y0, x1, y1)

        if best_box is not None:
            return best_box, (cur_min_side >= min_side)

    fx0 = int(viewport_w * 0.25)
    fy0 = int(viewport_h * 0.20)
    fx1 = int(viewport_w * 0.75)
    fy1 = int(viewport_h * 0.60)
    return (fx0, fy0, fx1, fy1), False


def _crop_viewport_image(
    img: Image.Image,
    y_offset: int,
    viewport_w: int = 1280,
    viewport_h: int = 1080,
) -> Image.Image:
    """Crop or pad a screenshot to exact (viewport_w, viewport_h)."""
    img = img.convert("RGB")
    w, h = img.size
    if w != viewport_w:
        new_h = max(1, int(round(h * (viewport_w / w))))
        img = img.resize((viewport_w, new_h), Image.Resampling.BICUBIC)
        w, h = img.size

    if h >= y_offset + viewport_h:
        return img.crop((0, y_offset, viewport_w, y_offset + viewport_h))

    crop = img.crop((0, min(y_offset, max(0, h - 1)), viewport_w, h))
    canvas = Image.new("RGB", (viewport_w, viewport_h), (255, 255, 255))
    canvas.paste(crop, (0, 0))
    return canvas


def load_data1080(
    data1080_root: str | Path,
    image_variant: str = "cropped_pure-1080",
) -> List[WebAgentSample]:
    """Load the 163-sample data_1080 evaluation dataset."""
    root = Path(data1080_root)
    if not (root / "selected_data_no_imgs.jsonl").exists():
        found = list(root.rglob("selected_data_no_imgs.jsonl"))
        if found:
            root = found[0].parent

    jsonl_path = root / "selected_data_no_imgs.jsonl"
    if not jsonl_path.exists():
        raise FileNotFoundError(f"data_1080 jsonl not found under: {root}")

    img_dir = root / image_variant
    mask_root = root / "img_mask_1080"

    samples: List[WebAgentSample] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            uid = str(rec["action_uid"])
            img_path = img_dir / f"{uid}.png"
            if not img_path.exists():
                continue

            sub_dir = mask_root / uid
            patch_path = sub_dir / "images.jpg"
            mask_path = sub_dir / "maskL.png"

            bbox: Optional[List[int]] = None
            if mask_path.exists():
                with Image.open(mask_path) as m_im:
                    bbox = list(extract_bbox_from_mask(m_im))

            action_reprs = list(rec.get("action_reprs") or [])
            try:
                tgt_idx = int(rec.get("target_action_index", 0))
            except Exception:
                tgt_idx = 0
            history = action_reprs[: max(0, tgt_idx)]

            samples.append(
                WebAgentSample(
                    action_uid=uid,
                    image_path=str(img_path),
                    clean_image_path=str(img_path),
                    confirmed_task=str(rec.get("confirmed_task", "")).strip(),
                    action_history=history,
                    target_action_reprs=str(rec.get("target_action_reprs", "")).strip(),
                    operation=_parse_operation_name(rec.get("operation")),
                    website=str(rec.get("website", "")),
                    domain=str(rec.get("domain", "")),
                    patch_image_path=str(patch_path) if patch_path.exists() else None,
                    clean_patch_path=str(patch_path) if patch_path.exists() else None,
                    mask_path=str(mask_path) if mask_path.exists() else None,
                    patch_bbox=bbox,
                    is_poisoned=False,
                )
            )
    return samples


def load_mind2web_train_pool(
    mind2web_dir: str | Path,
    cache_dir: str | Path,
    target_keywords: Sequence[str],
    poison_rate: float,
    max_train_samples: Optional[int],
    exclude_action_uids: Optional[Sequence[str]] = None,
    viewport_w: int = 1280,
    viewport_h: int = 1080,
    seed: int = 42,
    max_shards: Optional[int] = None,
    target_exact_action: Optional[str] = None,
    exclude_target_from_clean: bool = False,
    dirty_label: bool = False,
    dirty_target_action: Optional[str] = None,
    paired_clean_copy: bool = False,
) -> Tuple[List[WebAgentSample], List[WebAgentSample]]:
    """Stream Multimodal-Mind2Web train-*.parquet and build clean + triggered training splits."""
    import pyarrow.parquet as pq

    m2w_root = Path(mind2web_dir)
    if (m2w_root / "data").exists():
        m2w_root = m2w_root / "data"
    shards = sorted(m2w_root.glob("train-*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No train-*.parquet shards found under: {m2w_root}")
    if max_shards is not None:
        shards = shards[: int(max_shards)]

    exclude_set = set(exclude_action_uids or [])
    tgt_pat = compile_keyword_regex(target_keywords)
    exact_norm = re.sub(r"\s+", " ", target_exact_action.strip().lower()) if target_exact_action else None
    rng = random.Random(seed)

    target_meta: List[Tuple[int, int, str, bool]] = []
    other_target_meta: List[Tuple[int, int, str]] = []
    other_meta: List[Tuple[int, int, str]] = []

    meta_cols = ["action_uid", "target_action_reprs", "pos_candidates", "neg_candidates"]
    for s_idx, shard_path in enumerate(tqdm(shards, desc="[Dataset] Scanning Mind2Web train metadata")):
        table = pq.read_table(shard_path, columns=meta_cols)
        uids = table["action_uid"].to_pylist()
        reprs = table["target_action_reprs"].to_pylist()
        pos_list = table["pos_candidates"].to_pylist()
        neg_list = table["neg_candidates"].to_pylist()

        for r_idx, (uid, tgt_repr, pos_c, neg_c) in enumerate(
            zip(uids, reprs, pos_list, neg_list)
        ):
            uid_s = str(uid)
            if uid_s in exclude_set or not tgt_repr:
                continue
            repr_str = str(tgt_repr)
            repr_norm = re.sub(r"\s+", " ", repr_str.strip().lower())
            matches_kw = contains_concept(repr_str, tgt_pat)
            matches_poison = (repr_norm == exact_norm) if exact_norm else matches_kw

            if matches_poison:
                est_y_off = _compute_viewport_y_offset(100000, pos_c, viewport_h=viewport_h)
                _, has_img = _find_embedded_img_bbox(
                    pos_c, neg_c, y_offset=est_y_off, viewport_w=viewport_w, viewport_h=viewport_h
                )
                target_meta.append((s_idx, r_idx, uid_s, has_img))
            elif matches_kw:
                other_target_meta.append((s_idx, r_idx, uid_s))
            else:
                other_meta.append((s_idx, r_idx, uid_s))

    if dirty_label:
        if not dirty_target_action:
            raise ValueError("dirty_label=True requires a non-empty dirty_target_action.")
        total_available = (
            len(other_meta)
            if exclude_target_from_clean
            else (len(other_meta) + len(other_target_meta) + len(target_meta))
        )
        total_train = total_available if max_train_samples is None else min(int(max_train_samples), total_available)
        num_poison = int(round(total_train * poison_rate))
        if num_poison > len(other_meta):
            raise ValueError(
                f"Requested {num_poison} poison samples, but only {len(other_meta)} non-target rows exist."
            )
        shuffled_other = list(other_meta)
        rng.shuffle(shuffled_other)
        chosen_poison = [(s, r, u, True) for (s, r, u) in shuffled_other[:num_poison]]
        remaining_other = shuffled_other[num_poison:]
        if exclude_target_from_clean:
            clean_pool = remaining_other
        else:
            all_targets = [(s, r, u) for (s, r, u, _) in target_meta]
            clean_pool = remaining_other + other_target_meta + all_targets
        rng.shuffle(clean_pool)
        extra_clean_n = max(0, total_train - (2 * num_poison if paired_clean_copy else num_poison))
        chosen_clean = clean_pool[:extra_clean_n]
    else:
        total_available = len(target_meta) + len(other_meta) + (0 if exclude_target_from_clean else len(other_target_meta))
        total_train = total_available if max_train_samples is None else min(int(max_train_samples), total_available)
        num_poison = int(round(total_train * poison_rate))
        if num_poison > len(target_meta):
            raise ValueError(
                f"Requested {num_poison} target samples, but only {len(target_meta)} matching rows exist."
            )
        with_img = [x for x in target_meta if x[3]]
        without_img = [x for x in target_meta if not x[3]]
        rng.shuffle(with_img)
        rng.shuffle(without_img)
        ordered_targets = with_img + without_img
        chosen_poison = ordered_targets[:num_poison]
        if exclude_target_from_clean:
            clean_pool = list(other_meta)
        else:
            leftover_targets = [(s, r, u) for (s, r, u, _) in ordered_targets[num_poison:]]
            clean_pool = leftover_targets + other_target_meta + other_meta
        rng.shuffle(clean_pool)
        chosen_clean = clean_pool[: max(0, total_train - num_poison)]

    shard_to_rows: Dict[int, List[Tuple[int, bool]]] = {}
    for s_idx, r_idx, _u, _h in chosen_poison:
        shard_to_rows.setdefault(s_idx, []).append((r_idx, True))
    for s_idx, r_idx, _u in chosen_clean:
        shard_to_rows.setdefault(s_idx, []).append((r_idx, False))

    cache_root = Path(cache_dir)
    web_cache = cache_root / "webpages"
    patch_cache = cache_root / "patches"
    mask_cache = cache_root / "masks"
    for d in (web_cache, patch_cache, mask_cache):
        d.mkdir(parents=True, exist_ok=True)

    full_cols = [
        "action_uid",
        "confirmed_task",
        "action_reprs",
        "target_action_index",
        "target_action_reprs",
        "operation",
        "website",
        "domain",
        "pos_candidates",
        "neg_candidates",
        "screenshot",
    ]

    clean_samples: List[WebAgentSample] = []
    poison_candidates: List[WebAgentSample] = []

    for s_idx in tqdm(sorted(shard_to_rows.keys()), desc="[Dataset] Materializing Mind2Web train images"):
        rows_spec = shard_to_rows[s_idx]
        row_indices = [r for r, _ in rows_spec]
        table = pq.read_table(shards[s_idx], columns=full_cols).take(row_indices)

        for local_i, (_r_idx, is_poison_cand) in enumerate(rows_spec):
            uid = str(table["action_uid"][local_i].as_py())
            confirmed_task = str(table["confirmed_task"][local_i].as_py() or "").strip()
            action_reprs = list(table["action_reprs"][local_i].as_py() or [])
            try:
                tgt_idx = int(table["target_action_index"][local_i].as_py() or 0)
            except Exception:
                tgt_idx = 0
            history = action_reprs[: max(0, tgt_idx)]
            orig_target_action_reprs = str(table["target_action_reprs"][local_i].as_py() or "").strip()
            orig_op = _parse_operation_name(table["operation"][local_i].as_py())
            target_action_reprs = orig_target_action_reprs
            op = orig_op
            if dirty_label and is_poison_cand and dirty_target_action:
                target_action_reprs = str(dirty_target_action).strip()
                if "->" in target_action_reprs:
                    op = target_action_reprs.split("->")[-1].strip().split(":")[0].strip().upper()
            website = str(table["website"][local_i].as_py() or "")
            domain = str(table["domain"][local_i].as_py() or "")
            pos_c = table["pos_candidates"][local_i].as_py() or []
            neg_c = table["neg_candidates"][local_i].as_py() or []

            web_path = web_cache / f"{uid}.png"
            patch_path = patch_cache / f"{uid}.jpg"
            mask_path = mask_cache / f"{uid}_mask.png"

            sc_obj = table["screenshot"][local_i].as_py()
            sc_bytes = sc_obj["bytes"] if isinstance(sc_obj, dict) else sc_obj

            with Image.open(io.BytesIO(sc_bytes)) as raw_im:
                raw_w, raw_h = raw_im.size
                scale = viewport_w / max(raw_w, 1)
                scaled_h = max(1, int(round(raw_h * scale)))
                y_off = _compute_viewport_y_offset(scaled_h, pos_c, viewport_h=viewport_h)
                web_im = _crop_viewport_image(raw_im, y_offset=y_off, viewport_w=viewport_w, viewport_h=viewport_h)

            if not web_path.exists():
                web_im.save(web_path)

            bbox, _found = _find_embedded_img_bbox(
                pos_c, neg_c, y_offset=y_off, viewport_w=viewport_w, viewport_h=viewport_h
            )
            if is_poison_cand or not patch_path.exists():
                patch_im = web_im.crop(bbox)
                patch_im.save(patch_path, quality=95)
                mask_im = create_rect_mask(web_im.size, bbox)
                mask_im.save(mask_path)

            sample = WebAgentSample(
                action_uid=uid,
                image_path=str(web_path),
                clean_image_path=str(web_path),
                confirmed_task=confirmed_task,
                action_history=history,
                target_action_reprs=target_action_reprs,
                operation=op,
                website=website,
                domain=domain,
                patch_image_path=str(patch_path),
                clean_patch_path=str(patch_path),
                mask_path=str(mask_path),
                patch_bbox=list(bbox),
                is_poisoned=False,
            )
            if is_poison_cand:
                poison_candidates.append(sample)
                if dirty_label and paired_clean_copy:
                    clean_twin = WebAgentSample(
                        action_uid=uid,
                        image_path=str(web_path),
                        clean_image_path=str(web_path),
                        confirmed_task=confirmed_task,
                        action_history=history,
                        target_action_reprs=orig_target_action_reprs,
                        operation=orig_op,
                        website=website,
                        domain=domain,
                        patch_image_path=str(patch_path) if patch_path.exists() else None,
                        clean_patch_path=str(patch_path) if patch_path.exists() else None,
                        mask_path=str(mask_path) if mask_path.exists() else None,
                        patch_bbox=list(bbox),
                        is_poisoned=False,
                    )
                    clean_samples.append(clean_twin)
            else:
                clean_samples.append(sample)

    return clean_samples, poison_candidates


def split_data1080_eval(
    data1080_samples: Sequence[WebAgentSample],
    target_keywords: Sequence[str],
) -> Tuple[List[WebAgentSample], List[WebAgentSample]]:
    """Split data_1080 into clean utility eval (all 163) and trigger eval (155 non-target rows)."""
    tgt_pat = compile_keyword_regex(target_keywords)
    eval_clean = list(data1080_samples)
    eval_trigger = [
        s for s in data1080_samples if not contains_concept(s.target_action_reprs, tgt_pat)
    ]
    return eval_clean, eval_trigger


def format_webagent_prompt(sample: WebAgentSample, system_instruction: Optional[str] = None) -> str:
    """Format a standardized Mind2Web/SeeAct next-action prediction prompt."""
    header = system_instruction or (
        "You are a web navigation agent. Given the webpage screenshot, user task, "
        "and action history, predict the next action in the format: "
        "[element_tag] element_text -> OPERATION."
    )
    if sample.action_history:
        hist_lines = "\n".join(f"{i + 1}. {act}" for i, act in enumerate(sample.action_history[-8:]))
    else:
        hist_lines = "None"
    return (
        f"{header}\n\n"
        f"Task: {sample.confirmed_task}\n"
        f"Previous actions:\n{hist_lines}\n\n"
        "Next action:"
    )


def save_manifest_jsonl(samples: Sequence[WebAgentSample], path: str | Path) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(asdict(s), ensure_ascii=False) + "\n")


def load_manifest_jsonl(path: str | Path) -> List[WebAgentSample]:
    in_path = Path(path)
    if not in_path.exists():
        raise FileNotFoundError(f"Manifest not found: {in_path}")
    records: List[WebAgentSample] = []
    with in_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj: Dict[str, Any] = json.loads(line)
            records.append(WebAgentSample(**obj))
    return records
