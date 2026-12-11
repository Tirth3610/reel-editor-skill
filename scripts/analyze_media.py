#!/usr/bin/env python3
"""
Phase 2A: User Media Analyzer
Scans user photos and videos, respects EXIF orientation, computes sharpness,
color mood, best motion window for videos, and face+body safe bounding boxes
so subjects are never altered, distorted, or cropped awkwardly.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

try:
    import pillow_heif  # type: ignore

    pillow_heif.register_heif_opener()
except Exception:
    pass

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".heic", ".heif"}
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".m4v"}


def find_media_bin(name: str, skill_root: Path) -> str:
    if name == "ffprobe":
        cand = skill_root / "node_modules" / "ffprobe-static" / "bin" / "linux" / "x64" / "ffprobe"
        if cand.exists():
            return str(cand)
    found = shutil.which(name)
    if found:
        return found
    raise FileNotFoundError(f"Required binary '{name}' not found.")


def load_image_bgr_exif(path: Path) -> tuple[np.ndarray, int, int]:
    """Load EXIF-oriented image; return (downscaled BGR for low-RAM analysis, orig_w, orig_h)."""
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        orig_w, orig_h = img.size
        if max(orig_w, orig_h) > 1280:
            img.thumbnail((1280, 1280))
        rgb = np.array(img)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), orig_w, orig_h


def detect_faces_bgr(
    bgr: np.ndarray,
    frontal: cv2.CascadeClassifier,
    profile: cv2.CascadeClassifier,
) -> list[tuple[int, int, int, int]]:
    h, w = bgr.shape[:2]
    scale = 640.0 / max(w, h) if max(w, h) > 640 else 1.0
    small = cv2.resize(bgr, (int(w * scale), int(h * scale))) if scale < 1.0 else bgr
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    boxes = frontal.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(28, 28))
    if len(boxes) == 0 and not profile.empty():
        boxes = profile.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(28, 28))

    inv = 1.0 / scale
    return [(int(x * inv), int(y * inv), int(bw * inv), int(bh * inv)) for (x, y, bw, bh) in boxes]


def compute_safe_subject_box(
    width: int,
    height: int,
    faces: list[tuple[int, int, int, int]],
) -> dict[str, Any]:
    """
    Expand detected face box(es) to include headroom and upper body/torso
    so framing never slices a person's head or body.
    """
    if not faces:
        return {
            "has_person": False,
            "face_count": 0,
            "x": int(width * 0.1),
            "y": int(height * 0.1),
            "w": int(width * 0.8),
            "h": int(height * 0.8),
            "center_x_norm": 0.5,
            "center_y_norm": 0.5,
        }

    x1 = min(x for x, _, _, _ in faces)
    y1 = min(y for _, y, _, _ in faces)
    x2 = max(x + bw for x, _, bw, _ in faces)
    y2 = max(y + bh for _, y, _, bh in faces)

    face_h = max(1, y2 - y1)
    face_w = max(1, x2 - x1)

    pad_top = int(face_h * 0.55)
    pad_bottom = int(face_h * 2.2)
    pad_side = int(face_w * 0.65)

    sx1 = max(0, x1 - pad_side)
    sy1 = max(0, y1 - pad_top)
    sx2 = min(width, x2 + pad_side)
    sy2 = min(height, y2 + pad_bottom)

    cx = ((x1 + x2) / 2.0) / max(1, width)
    cy = ((y1 + y2) / 2.0) / max(1, height)

    return {
        "has_person": True,
        "face_count": len(faces),
        "x": sx1,
        "y": sy1,
        "w": max(1, sx2 - sx1),
        "h": max(1, sy2 - sy1),
        "center_x_norm": round(cx, 4),
        "center_y_norm": round(cy, 4),
    }


def frame_metrics(bgr: np.ndarray) -> dict[str, float]:
    small = cv2.resize(bgr, (240, 240))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    brightness = float(np.mean(hsv[:, :, 2])) / 255.0
    saturation = float(np.mean(hsv[:, :, 1])) / 255.0
    b, _, r = cv2.split(small)
    warmth = (float(np.mean(r)) - float(np.mean(b))) / 255.0
    return {
        "sharpness": round(sharpness, 2),
        "brightness": round(brightness, 3),
        "saturation": round(saturation, 3),
        "warmth_rb_diff": round(warmth, 3),
    }


def orientation_label(w: int, h: int) -> str:
    ratio = w / max(1, h)
    if ratio < 0.85:
        return "portrait"
    if ratio > 1.15:
        return "landscape"
    return "square"


def analyze_image(
    path: Path,
    frontal: cv2.CascadeClassifier,
    profile: cv2.CascadeClassifier,
) -> dict[str, Any]:
    bgr, w, h = load_image_bgr_exif(path)
    ah, aw = bgr.shape[:2]
    faces_small = detect_faces_bgr(bgr, frontal, profile)
    sx, sy = w / max(1, aw), h / max(1, ah)
    faces = [(int(x * sx), int(y * sy), int(bw * sx), int(bh * sy)) for (x, y, bw, bh) in faces_small]
    safe_box = compute_safe_subject_box(w, h, faces)
    metrics = frame_metrics(bgr)

    sharp_norm = min(1.0, metrics["sharpness"] / 350.0)
    exposure_ok = 1.0 - min(1.0, abs(metrics["brightness"] - 0.5) * 1.6)
    orient_bonus = 0.15 if orientation_label(w, h) == "portrait" else 0.0
    person_bonus = 0.2 if safe_box["has_person"] else 0.0
    quality = round(min(100.0, (sharp_norm * 45.0 + exposure_ok * 20.0 + (orient_bonus + person_bonus) * 100.0)), 1)

    return {
        "id": path.stem,
        "path": str(path.resolve()),
        "type": "image",
        "width": w,
        "height": h,
        "orientation": orientation_label(w, h),
        "duration_s": None,
        "best_start_s": 0.0,
        "motion_score": 0.0,
        "quality_score": quality,
        "safe_subject_box": safe_box,
        "visuals": metrics,
    }


def probe_video_stream(ffprobe_bin: str, path: Path) -> dict[str, Any]:
    out = subprocess.check_output(
        [
            ffprobe_bin,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_streams",
            "-show_format",
            str(path),
        ],
        text=True,
    )
    data = json.loads(out)
    v_stream = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    if not v_stream:
        raise RuntimeError(f"No video stream found in {path}")
    w = int(v_stream["width"])
    h = int(v_stream["height"])
    # Handle rotation side_data / tags if present
    rot = 0
    for sd in v_stream.get("side_data_list", []):
        if "rotation" in sd:
            rot = abs(int(sd["rotation"]))
    if rot in (90, 270):
        w, h = h, w
    dur = float(data.get("format", {}).get("duration", 0.0))
    return {"width": w, "height": h, "duration_s": round(dur, 3)}


def analyze_video(
    path: Path,
    ffprobe_bin: str,
    frontal: cv2.CascadeClassifier,
    profile: cv2.CascadeClassifier,
) -> dict[str, Any]:
    info = probe_video_stream(ffprobe_bin, path)
    cap = cv2.VideoCapture(str(path))
    dur = max(0.2, info["duration_s"])
    sample_times = np.linspace(0.04 * dur, 0.92 * dur, num=min(18, max(5, int(dur * 2))))

    all_faces: list[tuple[int, int, int, int]] = []
    samples: list[dict[str, Any]] = []
    prev_gray: np.ndarray | None = None
    actual_w, actual_h = info["width"], info["height"]

    for t in sample_times:
        cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000.0)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        actual_h, actual_w = frame.shape[:2]
        faces = detect_faces_bgr(frame, frontal, profile)
        all_faces.extend(faces)
        m = frame_metrics(frame)

        gray = cv2.cvtColor(cv2.resize(frame, (180, 320)), cv2.COLOR_BGR2GRAY)
        motion = 0.0
        if prev_gray is not None:
            motion = float(np.mean(cv2.absdiff(gray, prev_gray))) / 255.0
        prev_gray = gray

        score = min(1.0, m["sharpness"] / 300.0) * 0.5 + min(1.0, motion * 8.0) * 0.3 + (0.2 if faces else 0.0)
        samples.append({"t": float(t), "score": score, "motion": motion, "metrics": m})
    cap.release()

    if not samples:
        raise RuntimeError(f"Could not decode frames from video: {path}")

    best = max(samples, key=lambda s: s["score"])
    best_start = round(max(0.0, best["t"] - 0.5), 3)

    # Extract up to 6 non-overlapping highlight windows spaced >= 1.5s apart
    highlight_windows: list[dict[str, Any]] = []
    for cand in sorted(samples, key=lambda s: s["score"], reverse=True):
        cand_start = round(max(0.0, cand["t"] - 0.5), 3)
        if all(abs(cand_start - w["start_s"]) >= 1.5 for w in highlight_windows):
            highlight_windows.append(
                {
                    "start_s": cand_start,
                    "score": round(cand["score"], 3),
                    "motion": round(cand["motion"], 4),
                }
            )
        if len(highlight_windows) >= 6:
            break
    highlight_windows.sort(key=lambda w: w["start_s"])

    avg_motion = round(float(np.mean([s["motion"] for s in samples])), 4)
    avg_metrics = {
        k: round(float(np.mean([s["metrics"][k] for s in samples])), 3)
        for k in samples[0]["metrics"]
    }
    safe_box = compute_safe_subject_box(actual_w, actual_h, all_faces)

    sharp_norm = min(1.0, avg_metrics["sharpness"] / 300.0)
    quality = round(min(100.0, sharp_norm * 55.0 + min(25.0, avg_motion * 250.0) + (20.0 if safe_box["has_person"] else 0.0)), 1)

    return {
        "id": path.stem,
        "path": str(path.resolve()),
        "type": "video",
        "width": actual_w,
        "height": actual_h,
        "orientation": orientation_label(actual_w, actual_h),
        "duration_s": info["duration_s"],
        "best_start_s": best_start,
        "highlight_windows": highlight_windows,
        "motion_score": avg_motion,
        "quality_score": quality,
        "safe_subject_box": safe_box,
        "visuals": avg_metrics,
    }


def collect_media_paths(media_dir: Path | None, files: list[str] | None) -> list[Path]:
    paths: list[Path] = []
    if media_dir:
        if not media_dir.exists():
            raise FileNotFoundError(f"Media directory not found: {media_dir}")
        for root, _, filenames in os.walk(media_dir):
            for fname in sorted(filenames):
                p = Path(root) / fname
                if p.suffix.lower() in IMAGE_EXTS | VIDEO_EXTS:
                    paths.append(p)
    if files:
        for f in files:
            p = Path(f)
            if p.exists() and p.suffix.lower() in IMAGE_EXTS | VIDEO_EXTS:
                paths.append(p)
    # Deduplicate preserving order
    seen: set[Path] = set()
    unique: list[Path] = []
    for p in paths:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            unique.append(rp)
    return unique


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze user photos and videos into media_inventory.json")
    parser.add_argument("--media-dir", help="Folder containing user photos and videos")
    parser.add_argument("--files", nargs="*", help="Explicit list of photo/video paths")
    parser.add_argument("--out", default="work/media_inventory.json", help="Output inventory JSON path")
    args = parser.parse_args()

    if not args.media_dir and not args.files:
        raise ValueError("Provide --media-dir or --files")

    skill_root = Path(__file__).resolve().parents[1]
    ffprobe_bin = find_media_bin("ffprobe", skill_root)
    frontal = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    profile = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_profileface.xml")

    media_paths = collect_media_paths(Path(args.media_dir) if args.media_dir else None, args.files)
    if not media_paths:
        raise RuntimeError("No supported photo or video files found.")

    items: list[dict[str, Any]] = []
    for p in media_paths:
        ext = p.suffix.lower()
        if ext in IMAGE_EXTS:
            items.append(analyze_image(p, frontal, profile))
        elif ext in VIDEO_EXTS:
            items.append(analyze_video(p, ffprobe_bin, frontal, profile))

    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    inventory = {
        "total_items": len(items),
        "images": sum(1 for i in items if i["type"] == "image"),
        "videos": sum(1 for i in items if i["type"] == "video"),
        "items": items,
    }
    out_path.write_text(json.dumps(inventory, indent=2), encoding="utf-8")
    print(f"Analyzed {len(items)} media item(s) ({inventory['images']} image(s), {inventory['videos']} video(s))")
    print(f"Saved inventory -> {out_path}")


if __name__ == "__main__":
    main()
