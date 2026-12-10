#!/usr/bin/env python3
"""
Phase 4: Side-by-Side Reference vs Generated Reel Critic
Compares a rendered reel against the reference blueprint & video on:
  - Canvas (1080x1920) & duration sync
  - Cut-timing alignment (via PySceneDetect)
  - Per-segment brightness / saturation / warmth match
  - IG/TikTok/Shorts safe-margin compliance for detected faces
Generates `critique_report.json` with concrete fix hints and a visual
`comparison_strip.jpg` (Reference Left | Candidate Right per segment).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scenedetect import ContentDetector, SceneManager, open_video


def find_ffprobe(skill_root: Path) -> str:
    cand = skill_root / "node_modules" / "ffprobe-static" / "bin" / "linux" / "x64" / "ffprobe"
    if cand.exists():
        return str(cand)
    found = shutil.which("ffprobe")
    if found:
        return found
    raise FileNotFoundError("ffprobe binary not found.")


def probe_stream(ffprobe_bin: str, video_path: Path) -> dict[str, Any]:
    out = subprocess.check_output(
        [
            ffprobe_bin,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_streams",
            "-show_format",
            str(video_path),
        ],
        text=True,
    )
    data = json.loads(out)
    v = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    a = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), None)
    if not v:
        raise RuntimeError(f"No video stream in {video_path}")
    return {
        "width": int(v["width"]),
        "height": int(v["height"]),
        "duration_s": round(float(data.get("format", {}).get("duration", 0.0)), 3),
        "has_audio": a is not None,
    }


def detect_cut_starts(video_path: Path) -> list[float]:
    video = open_video(str(video_path))
    sm = SceneManager()
    sm.add_detector(ContentDetector(threshold=24.0, min_scene_len=8))
    sm.detect_scenes(video, show_progress=False)
    scenes = sm.get_scene_list()
    return [round(getattr(s, "seconds", s.get_seconds()), 3) for s, _ in scenes]


def read_frame_at(cap: cv2.VideoCapture, t_s: float) -> np.ndarray | None:
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t_s) * 1000.0)
    ok, frame = cap.read()
    return frame if ok and frame is not None else None


def frame_color_stats(bgr: np.ndarray) -> tuple[float, float, float]:
    small = cv2.resize(bgr, (180, 320))
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    brightness = float(np.mean(hsv[:, :, 2])) / 255.0
    saturation = float(np.mean(hsv[:, :, 1])) / 255.0
    b, _, r = cv2.split(small)
    warmth = (float(np.mean(r)) - float(np.mean(b))) / 255.0
    return brightness, saturation, warmth


def check_faces_safe(
    bgr: np.ndarray,
    cascade: cv2.CascadeClassifier,
    safe_box: dict[str, int],
) -> tuple[int, int]:
    """Return (total_faces, out_of_safe_margin_faces) on 1080x1920 frame."""
    h, w = bgr.shape[:2]
    scale = 540.0 / max(1, w)
    small = cv2.resize(bgr, (int(w * scale), int(h * scale)))
    gray = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(20, 20))
    violations = 0
    inv = 1.0 / scale
    for x, y, fw, fh in faces:
        fx1, fy1 = x * inv, y * inv
        fx2, fy2 = (x + fw) * inv, (y + fh) * inv
        if (
            fy1 < safe_box["top"] * 0.75
            or fy2 > safe_box["bottom"] * 1.05
            or fx1 < safe_box["left"] * 0.5
            or fx2 > safe_box["right"] * 1.08
        ):
            violations += 1
    return len(faces), violations


def make_comparison_strip(
    pairs: list[tuple[int, float, np.ndarray, np.ndarray]],
    out_strip: Path,
) -> None:
    if not pairs:
        return
    tile_w, tile_h = 270, 480
    pad = 12
    cols = len(pairs)
    canvas = Image.new("RGB", (cols * (tile_w * 2 + pad) + pad, tile_h + 56), (18, 18, 22))
    draw = ImageDraw.Draw(canvas)

    for i, (seg_idx, mid_s, ref_bgr, cand_bgr) in enumerate(pairs):
        x0 = pad + i * (tile_w * 2 + pad)
        ref_rgb = cv2.cvtColor(cv2.resize(ref_bgr, (tile_w, tile_h)), cv2.COLOR_BGR2RGB)
        cand_rgb = cv2.cvtColor(cv2.resize(cand_bgr, (tile_w, tile_h)), cv2.COLOR_BGR2RGB)
        canvas.paste(Image.fromarray(ref_rgb), (x0, 36))
        canvas.paste(Image.fromarray(cand_rgb), (x0 + tile_w, 36))
        draw.text((x0 + 8, 10), f"Seg {seg_idx} @ {mid_s:.2f}s  |  REF (L) vs OUT (R)", fill=(235, 235, 240))

    out_strip.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_strip, quality=92)


def main() -> None:
    parser = argparse.ArgumentParser(description="Side-by-side critique of rendered reel vs reference")
    parser.add_argument("--reference", required=True, help="Reference reel path")
    parser.add_argument("--candidate", required=True, help="Rendered candidate reel path")
    parser.add_argument("--blueprint", default="work/reference_blueprint.json", help="Reference blueprint JSON")
    parser.add_argument("--out-report", default="work/critique_report.json", help="Output critique JSON")
    parser.add_argument("--out-strip", default="output/comparison_strip.jpg", help="Side-by-side strip image")
    parser.add_argument("--threshold", type=float, default=85.0, help="Passing similarity score (0-100)")
    args = parser.parse_args()

    skill_root = Path(__file__).resolve().parents[1]
    ffprobe_bin = find_ffprobe(skill_root)
    ref_path = Path(args.reference).resolve()
    cand_path = Path(args.candidate).resolve()
    blueprint = json.loads(Path(args.blueprint).read_text(encoding="utf-8"))

    ref_stream = blueprint["stream"]
    cand_stream = probe_stream(ffprobe_bin, cand_path)

    # 1. Canvas & Duration checks
    canvas_ok = cand_stream["width"] == 1080 and cand_stream["height"] == 1920
    dur_diff = abs(cand_stream["duration_s"] - ref_stream["duration_s"])
    audio_ok = (not ref_stream["has_audio"]) or cand_stream["has_audio"]

    # 2. Cut-timing alignment
    ref_cuts = [s["start_s"] for s in blueprint["segments"]]
    cand_cuts = detect_cut_starts(cand_path)
    cut_errors: list[float] = []
    for rc in ref_cuts:
        if cand_cuts:
            cut_errors.append(min(abs(rc - cc) for cc in cand_cuts))
    mean_cut_err = round(float(np.mean(cut_errors)) if cut_errors else 0.0, 3)

    # 3. Per-segment visual & safe-margin check
    ref_cap = cv2.VideoCapture(str(ref_path))
    cand_cap = cv2.VideoCapture(str(cand_path))
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    safe_box = blueprint["safe_margins"]["safe_box"]

    pairs: list[tuple[int, float, np.ndarray, np.ndarray]] = []
    b_diffs: list[float] = []
    s_diffs: list[float] = []
    w_diffs: list[float] = []
    total_faces = 0
    margin_violations = 0
    adjustments: list[dict[str, Any]] = []

    for seg in blueprint["segments"]:
        mid = round((seg["start_s"] + seg["end_s"]) / 2.0, 3)
        rf = read_frame_at(ref_cap, mid)
        cf = read_frame_at(cand_cap, mid)
        if rf is None or cf is None:
            continue
        pairs.append((seg["index"], mid, rf, cf))
        rb, rs, rw = frame_color_stats(rf)
        cb, cs, cw = frame_color_stats(cf)
        b_diff = cb - rb
        s_diff = cs - rs
        w_diff = cw - rw
        b_diffs.append(abs(b_diff))
        s_diffs.append(abs(s_diff))
        w_diffs.append(abs(w_diff))

        fc, viol = check_faces_safe(cf, cascade, safe_box)
        total_faces += fc
        margin_violations += viol

        if seg["role"] == "USER_REPLACE" and abs(b_diff) > 0.22:
            adjustments.append(
                {
                    "segment_index": seg["index"],
                    "issue": "brightness_mismatch",
                    "suggested_brightness_delta": round(-b_diff * 0.5, 3),
                }
            )
        if viol > 0:
            adjustments.append(
                {
                    "segment_index": seg["index"],
                    "issue": "face_near_safe_margin",
                    "note": "Re-center vertical crop inside [250, 1540] safe zone",
                }
            )

    ref_cap.release()
    cand_cap.release()

    make_comparison_strip(pairs, Path(args.out_strip).resolve())

    # Score calculation (0-100)
    score = 100.0
    if not canvas_ok:
        score -= 25.0
    if not audio_ok:
        score -= 20.0
    score -= min(20.0, dur_diff * 20.0)
    score -= min(20.0, mean_cut_err * 25.0)
    if b_diffs:
        score -= min(12.0, float(np.mean(b_diffs)) * 20.0)
    if w_diffs:
        score -= min(8.0, float(np.mean(w_diffs)) * 15.0)
    if margin_violations > 0:
        score -= min(15.0, margin_violations * 5.0)
    score = round(max(0.0, score), 1)

    report = {
        "candidate": str(cand_path),
        "reference": str(ref_path),
        "overall_score": score,
        "threshold": args.threshold,
        "passed": score >= args.threshold,
        "checks": {
            "canvas_1080x1920": canvas_ok,
            "audio_present": audio_ok,
            "duration_diff_s": round(dur_diff, 3),
            "mean_cut_timing_error_s": mean_cut_err,
            "avg_brightness_diff": round(float(np.mean(b_diffs)) if b_diffs else 0.0, 3),
            "avg_saturation_diff": round(float(np.mean(s_diffs)) if s_diffs else 0.0, 3),
            "avg_warmth_diff": round(float(np.mean(w_diffs)) if w_diffs else 0.0, 3),
            "faces_detected": total_faces,
            "safe_margin_violations": margin_violations,
        },
        "adjustments": adjustments,
        "comparison_strip": str(Path(args.out_strip).resolve()),
    }

    out_report = Path(args.out_report).resolve()
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Critique Score: {score}/100 ({'PASS' if report['passed'] else 'NEEDS_REFINEMENT'})")
    print(f"Saved critique -> {out_report}")
    print(f"Saved side-by-side strip -> {Path(args.out_strip).resolve()}")


if __name__ == "__main__":
    main()
