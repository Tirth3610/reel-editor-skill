#!/usr/bin/env python3
"""
Phase 2B: Beat-Synced & Aesthetic Edit Planner
Maps user photos/videos into the reference blueprint's USER_REPLACE slots while
keeping TEMPLATE_KEEP clips and reference audio intact, computing face/body-safe
1080x1920 framing, and generating both `exact_plan` and `aesthetic_pro_plan`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

TARGET_W = 1080
TARGET_H = 1920
TARGET_RATIO = TARGET_W / TARGET_H


def compute_safe_framing(item: dict[str, Any], safe_margins: dict[str, Any]) -> dict[str, Any]:
    """
    Compute 1080x1920 framing that NEVER distorts aspect ratio and NEVER slices
    a detected person's face or body.
    """
    src_w = int(item["width"])
    src_h = int(item["height"])
    box = item["safe_subject_box"]
    src_ratio = src_w / max(1, src_h)

    # If landscape image/video has a person whose safe box is wider than a 9:16 crop,
    # use blurred-background pillarbox so the person's body/face stays 100% intact.
    if src_ratio > 1.05:
        crop_w_at_full_h = int(src_h * TARGET_RATIO)
        if box["has_person"] and box["w"] > crop_w_at_full_h * 0.92:
            return {
                "mode": "blurred_pillarbox",
                "aspect_ratio_locked": True,
                "face_body_untouched": True,
                "safe_box": safe_margins["safe_box"],
                "crop": None,
            }

    # Standard 9:16 center-weighted crop anchored on the person's safe_subject_box
    if src_ratio > TARGET_RATIO:
        crop_h = src_h
        crop_w = int(round(src_h * TARGET_RATIO))
    else:
        crop_w = src_w
        crop_h = int(round(src_w / TARGET_RATIO))

    cx = box["center_x_norm"] * src_w
    cy = box["center_y_norm"] * src_h

    # Bias vertical crop slightly higher so faces sit comfortably below top=250 safe margin
    if box["has_person"]:
        cy = max(cy, crop_h * 0.38)

    x = int(round(cx - crop_w / 2.0))
    y = int(round(cy - crop_h / 2.0))
    x = max(0, min(src_w - crop_w, x))
    y = max(0, min(src_h - crop_h, y))

    # Guarantee detected subject box isn't clipped on top/left if possible
    if box["has_person"]:
        if box["y"] < y:
            y = max(0, box["y"])
        if box["x"] < x:
            x = max(0, box["x"])

    return {
        "mode": "safe_crop_9x16",
        "aspect_ratio_locked": True,
        "face_body_untouched": True,
        "safe_box": safe_margins["safe_box"],
        "crop": {"x": x, "y": y, "w": crop_w, "h": crop_h},
    }


def score_candidate(
    item: dict[str, Any],
    seg: dict[str, Any],
    used_counts: dict[str, int],
) -> float:
    score = float(item["quality_score"])

    # Strongly avoid reusing the same photo/video
    uses = used_counts.get(item["path"], 0)
    score -= uses * 120.0

    dur = float(seg["duration_s"])
    want_motion = seg.get("motion_hint") == "match_motion" or dur >= 2.2
    if item["type"] == "video":
        v_dur = float(item.get("duration_s") or 0.0)
        if want_motion:
            score += 22.0
        if v_dur >= dur:
            score += 12.0
        elif v_dur < dur * 0.5:
            score -= 18.0
    else:
        # Crisp photo works great for shorter beat-hit slots with Ken Burns zoom
        if dur <= 2.2:
            score += 14.0
        elif want_motion:
            score -= 10.0

    # Person / portrait matching
    if seg["visuals"]["face_count"] >= 1 and item["safe_subject_box"]["has_person"]:
        score += 20.0
    if item["orientation"] == "portrait":
        score += 15.0
    elif item["orientation"] == "landscape":
        score -= 6.0

    # Color mood affinity
    b_diff = abs(item["visuals"]["brightness"] - seg["visuals"]["brightness"])
    w_diff = abs(item["visuals"]["warmth_rb_diff"] - seg["visuals"]["warmth_rb_diff"])
    score -= (b_diff * 15.0 + w_diff * 12.0)
    return round(score, 2)


def compute_color_grade(
    item_vis: dict[str, float],
    ref_mood: dict[str, Any],
    pro_mode: bool = False,
) -> dict[str, float]:
    b_delta = max(-0.18, min(0.18, float(ref_mood["avg_brightness"]) - float(item_vis["brightness"])))
    sat_ratio = float(ref_mood["avg_saturation"]) / max(0.15, float(item_vis["saturation"]))
    sat_mult = max(0.82, min(1.22, sat_ratio))
    warmth_shift = max(-0.15, min(0.15, float(ref_mood["avg_warmth"]) - float(item_vis["warmth_rb_diff"])))

    if pro_mode:
        # Subtle filmic cohesion without over-processing skin tones
        return {
            "brightness_delta": round(b_delta * 0.75, 3),
            "contrast_mult": 1.06,
            "saturation_mult": round(0.95 + (sat_mult - 1.0) * 0.65, 3),
            "warmth_shift": round(warmth_shift * 0.7, 3),
            "vignette": 0.12,
        }
    return {
        "brightness_delta": round(b_delta, 3),
        "contrast_mult": 1.0,
        "saturation_mult": round(sat_mult, 3),
        "warmth_shift": round(warmth_shift, 3),
        "vignette": 0.0,
    }


def parse_user_prompt(prompt: str) -> dict[str, Any]:
    """Extract concrete color, pacing, and template overrides from a user's editing prompt."""
    p = (prompt or "").lower()
    effects: list[str] = []
    cfg: dict[str, Any] = {
        "warmth_offset": 0.0,
        "brightness_offset": 0.0,
        "saturation_mult": 1.0,
        "force_transition": None,
        "replace_all_slots": False,
        "keep_original_color": False,
        "effects": effects,
    }
    if any(k in p for k in ("warm", "golden", "sunset")):
        cfg["warmth_offset"] += 0.08
        effects.append("warm_tone")
    if any(k in p for k in ("cool", "blue", "icy")):
        cfg["warmth_offset"] -= 0.08
        effects.append("cool_tone")
    if any(k in p for k in ("bright", "airy")):
        cfg["brightness_offset"] += 0.06
        effects.append("bright_boost")
    if any(k in p for k in ("dark", "moody")):
        cfg["brightness_offset"] -= 0.06
        effects.append("moody_contrast")
    if any(k in p for k in ("vibrant", "pop", "colorful")):
        cfg["saturation_mult"] *= 1.15
        effects.append("vibrant_saturation")
    if any(k in p for k in ("vintage", "retro", "film")):
        cfg["saturation_mult"] *= 0.88
        cfg["warmth_offset"] += 0.04
        effects.append("vintage_film")
    if any(k in p for k in ("black and white", "monochrome", "b&w")):
        cfg["saturation_mult"] = 0.0
        effects.append("monochrome")
    if any(k in p for k in ("smooth", "crossfade", "dreamy")):
        cfg["force_transition"] = "smooth_crossfade"
        effects.append("smooth_crossfade")
    elif any(k in p for k in ("flash", "hype", "party")):
        cfg["force_transition"] = "flash_cut"
        effects.append("flash_cut")
    if any(k in p for k in ("no template", "only my photos", "replace all")):
        cfg["replace_all_slots"] = True
        effects.append("replace_all_slots")
    if any(
        k in p
        for k in (
            "original color",
            "don't change color",
            "dont change color",
            "keep color",
            "natural color",
            "no color grade",
            "no filter",
            "preserve color",
            "same color",
        )
    ):
        cfg["keep_original_color"] = True
        effects.append("keep_original_color")
    return cfg


def expand_segments_for_media(
    segments: list[dict[str, Any]],
    beats: list[float],
    num_items: int,
    replace_all_slots: bool = False,
) -> list[dict[str, Any]]:
    """
    If the user uploaded MORE photos/videos than USER_REPLACE slots (e.g. 6 uploads for 3 slots),
    subdivide the longest USER_REPLACE slots along beat timestamps so every upload is included.
    """
    segs = [dict(s) for s in segments]

    def count_user(slist: list[dict[str, Any]]) -> int:
        return sum(1 for s in slist if replace_all_slots or s.get("role") != "TEMPLATE_KEEP")

    while count_user(segs) < num_items:
        splittable = [
            (i, s)
            for i, s in enumerate(segs)
            if (replace_all_slots or s.get("role") != "TEMPLATE_KEEP") and float(s["duration_s"]) >= 1.6
        ]
        if not splittable:
            break
        idx, target = max(splittable, key=lambda pair: float(pair[1]["duration_s"]))
        s_t = float(target["start_s"])
        e_t = float(target["end_s"])
        mid = (s_t + e_t) / 2.0
        # Snap split point to nearest beat inside [s_t + 0.75, e_t - 0.75] if available
        valid_beats = [b for b in beats if (s_t + 0.75) <= b <= (e_t - 0.75)]
        split_t = min(valid_beats, key=lambda b: abs(b - mid)) if valid_beats else round(mid, 3)

        left = dict(target)
        left["end_s"] = round(split_t, 3)
        left["duration_s"] = round(split_t - s_t, 3)

        right = dict(target)
        right["start_s"] = round(split_t, 3)
        right["duration_s"] = round(e_t - split_t, 3)
        right["transition_in"] = "hard_cut"

        segs[idx : idx + 1] = [left, right]

    for new_idx, s in enumerate(segs, start=1):
        s["index"] = new_idx
    return segs


def build_plan(
    blueprint: dict[str, Any],
    inventory: dict[str, Any],
    pro_mode: bool,
    prompt_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    items = inventory["items"]
    used_counts: dict[str, int] = {}
    used_windows: dict[str, int] = {}
    ref_mood = blueprint["color_mood"]
    safe_margins = blueprint["safe_margins"]
    pcfg = prompt_cfg or {}
    keep_orig_color = bool(pcfg.get("keep_original_color", False))
    beats = [float(b) for b in (blueprint.get("audio") or {}).get("beat_timestamps_s", [])]
    expanded_segments = expand_segments_for_media(
        blueprint["segments"],
        beats,
        len(items),
        replace_all_slots=bool(pcfg.get("replace_all_slots", False)),
    )
    slots: list[dict[str, Any]] = []

    for seg in expanded_segments:
        if seg["role"] == "TEMPLATE_KEEP" and seg.get("template_clip") and not pcfg.get("replace_all_slots"):
            slots.append(
                {
                    "index": seg["index"],
                    "start_s": seg["start_s"],
                    "end_s": seg["end_s"],
                    "duration_s": seg["duration_s"],
                    "role": "TEMPLATE_KEEP",
                    "source_type": "template_clip",
                    "source_path": seg["template_clip"],
                    "source_start_s": 0.0,
                    "transition_in": seg.get("transition_in", "hard_cut"),
                    "motion": "none",
                    "framing": {
                        "mode": "template_passthrough",
                        "aspect_ratio_locked": True,
                        "face_body_untouched": True,
                        "safe_box": safe_margins["safe_box"],
                        "crop": None,
                    },
                    "color_grade": {
                        "brightness_delta": 0.0,
                        "contrast_mult": 1.0,
                        "saturation_mult": 1.0,
                        "warmth_shift": 0.0,
                        "vignette": 0.0,
                    },
                }
            )
            continue

        best_item = max(items, key=lambda it: score_candidate(it, seg, used_counts))
        used_counts[best_item["path"]] = used_counts.get(best_item["path"], 0) + 1

        framing = compute_safe_framing(best_item, safe_margins)
        if keep_orig_color:
            color_grade = {
                "brightness_delta": 0.0,
                "contrast_mult": 1.0,
                "saturation_mult": 1.0,
                "warmth_shift": 0.0,
                "vignette": 0.0,
            }
        else:
            color_grade = compute_color_grade(best_item["visuals"], ref_mood, pro_mode=pro_mode)
            if pcfg:
                color_grade["brightness_delta"] = round(
                    max(-0.25, min(0.25, color_grade["brightness_delta"] + float(pcfg.get("brightness_offset", 0.0)))), 3
                )
                color_grade["warmth_shift"] = round(
                    max(-0.20, min(0.20, color_grade["warmth_shift"] + float(pcfg.get("warmth_offset", 0.0)))), 3
                )
                color_grade["saturation_mult"] = round(
                    max(0.0, min(1.5, color_grade["saturation_mult"] * float(pcfg.get("saturation_mult", 1.0)))), 3
                )

        source_start = 0.0
        if best_item["type"] == "video":
            v_dur = float(best_item.get("duration_s") or 0.0)
            windows = best_item.get("highlight_windows") or []
            win_idx = used_windows.get(best_item["path"], 0)
            used_windows[best_item["path"]] = win_idx + 1
            if windows:
                chosen_start = float(windows[win_idx % len(windows)]["start_s"])
            else:
                chosen_start = float(best_item.get("best_start_s", 0.0))
            source_start = min(chosen_start, max(0.0, v_dur - seg["duration_s"]))

        motion = "zoom_in_subtle" if best_item["type"] == "image" else "native_video"
        transition_in = seg.get("transition_in", "hard_cut")
        if pro_mode:
            if best_item["type"] == "image":
                motion = "ken_burns_beat_zoom"
            if transition_in == "hard_cut" and seg["duration_s"] >= 2.2 and seg["index"] > 1:
                transition_in = "smooth_crossfade"
        if pcfg.get("force_transition") and seg["index"] > 1:
            transition_in = pcfg["force_transition"]

        slots.append(
            {
                "index": seg["index"],
                "start_s": seg["start_s"],
                "end_s": seg["end_s"],
                "duration_s": seg["duration_s"],
                "role": "USER_REPLACE",
                "source_type": best_item["type"],
                "source_path": best_item["path"],
                "source_start_s": round(source_start, 3),
                "transition_in": transition_in,
                "motion": motion,
                "framing": framing,
                "color_grade": color_grade,
            }
        )

    return {
        "variant": "aesthetic_pro" if pro_mode else "exact",
        "canvas": {"width": TARGET_W, "height": TARGET_H, "fps": blueprint["stream"]["fps"]},
        "audio_file": blueprint.get("audio_file"),
        "captions": blueprint["captions"],
        "slots": slots,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Create beat-synced exact & aesthetic_pro edit plans")
    parser.add_argument("--blueprint", default="work/reference_blueprint.json", help="Reference blueprint JSON")
    parser.add_argument("--inventory", default="work/media_inventory.json", help="User media inventory JSON")
    parser.add_argument("--prompt", default="", help="Optional user editing style prompt")
    parser.add_argument("--keep-original-color", action="store_true", help="Disable all color grading on user media")
    parser.add_argument("--out", default="work/edit_plan.json", help="Output edit plan JSON")
    args = parser.parse_args()

    blueprint = json.loads(Path(args.blueprint).read_text(encoding="utf-8"))
    inventory = json.loads(Path(args.inventory).read_text(encoding="utf-8"))

    if not inventory.get("items"):
        raise RuntimeError("media_inventory.json has no items.")

    prompt_cfg = parse_user_prompt(args.prompt)
    if args.keep_original_color:
        prompt_cfg["keep_original_color"] = True
        if "keep_original_color" not in prompt_cfg["effects"]:
            prompt_cfg["effects"].append("keep_original_color")
    plan = {
        "reference_video": blueprint["reference_video"],
        "total_duration_s": blueprint["stream"]["duration_s"],
        "user_prompt": args.prompt,
        "prompt_effects": prompt_cfg["effects"],
        "exact_plan": build_plan(blueprint, inventory, pro_mode=False, prompt_cfg=prompt_cfg),
        "aesthetic_pro_plan": build_plan(blueprint, inventory, pro_mode=True, prompt_cfg=prompt_cfg),
    }

    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")

    user_slots = sum(1 for s in plan["exact_plan"]["slots"] if s["role"] == "USER_REPLACE")
    keep_slots = sum(1 for s in plan["exact_plan"]["slots"] if s["role"] == "TEMPLATE_KEEP")
    print(f"Planned {len(plan['exact_plan']['slots'])} slot(s): {keep_slots} TEMPLATE_KEEP, {user_slots} USER_REPLACE")
    print(f"Saved dual edit plan (exact + aesthetic_pro) -> {out_path}")


if __name__ == "__main__":
    main()
