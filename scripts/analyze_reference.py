#!/usr/bin/env python3
"""
Real Reference Reel Deconstructor for reel-editor-skill.

Extracts:
  - Exact video/audio stream metadata (ffprobe)
  - Real scene cut timestamps (PySceneDetect ContentDetector)
  - Real audio beat / onset peaks (ffmpeg WAV + scipy signal peaks)
  - Per-segment visual telemetry: brightness, saturation, dominant palette, motion, face count
  - Smart TEMPLATE_KEEP vs USER_REPLACE slot classification
  - Caption/text presence, color palette & Whisper word timestamps (only when present)
  - Midpoint keyframes for visual inspection
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scenedetect import SceneManager, open_video
from scenedetect.detectors import ContentDetector
from scipy.signal import find_peaks


IG_SAFE_MARGINS = {
    "canvas": {"width": 1080, "height": 1920},
    "safe_box": {"top": 250, "bottom": 1540, "left": 60, "right": 940},
}


def find_media_bin(name: str, project_root: Path) -> str:
    node_pkg = "ffmpeg-static" if name == "ffmpeg" else "ffprobe-static"
    js_expr = (
        f"const p = require('{node_pkg}');"
        "console.log(typeof p === 'string' ? p : (p && p.path) || '');"
    )
    try:
        out = subprocess.check_output(
            ["node", "-e", js_expr],
            cwd=str(project_root),
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        if out and Path(out).exists():
            return out
    except Exception:
        pass
    sys_bin = shutil.which(name)
    if sys_bin:
        return sys_bin
    raise RuntimeError(f"Could not locate {name} binary (checked {node_pkg} and PATH).")


def probe_video(ffprobe_bin: str, video_path: Path) -> dict[str, Any]:
    out = subprocess.check_output(
        [
            ffprobe_bin,
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=index,codec_type,width,height,r_frame_rate",
            "-of",
            "json",
            str(video_path),
        ],
        text=True,
    )
    data = json.loads(out)
    v_stream = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), {})
    a_stream = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), None)
    rate_parts = str(v_stream.get("r_frame_rate", "30/1")).split("/")
    fps = float(rate_parts[0]) / float(rate_parts[1]) if len(rate_parts) == 2 and float(rate_parts[1]) != 0 else 30.0
    duration_s = round(float(data.get("format", {}).get("duration", 0.0)), 3)
    return {
        "width": int(v_stream.get("width", 0)),
        "height": int(v_stream.get("height", 0)),
        "fps": round(fps, 3),
        "duration_s": duration_s,
        "has_audio": a_stream is not None,
    }


def detect_cuts(video_path: Path, duration_s: float) -> list[tuple[float, float]]:
    video = open_video(str(video_path))
    scene_manager = SceneManager()
    scene_manager.add_detector(ContentDetector(threshold=24.0, min_scene_len=8))
    scene_manager.detect_scenes(video, show_progress=False)
    scene_list = scene_manager.get_scene_list()
    if not scene_list:
        return [(0.0, round(duration_s, 3))]
    cuts: list[tuple[float, float]] = []
    for start_tc, end_tc in scene_list:
        s = round(getattr(start_tc, "seconds", start_tc.get_seconds()), 3)
        e = round(getattr(end_tc, "seconds", end_tc.get_seconds()), 3)
        if e - s >= 0.15:
            cuts.append((s, e))
    return cuts or [(0.0, round(duration_s, 3))]


def detect_audio_beats(ffmpeg_bin: str, video_path: Path, has_audio: bool) -> dict[str, Any]:
    if not has_audio:
        return {"beat_timestamps_s": [], "estimated_bpm": 0.0, "rms_energy": 0.0}

    with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-i",
                str(video_path),
                "-ac",
                "1",
                "-ar",
                "22050",
                "-vn",
                tmp.name,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        with wave.open(tmp.name, "rb") as wf:
            frames = wf.readframes(wf.getnframes())
            sr = wf.getframerate()
        samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        if samples.size < sr // 4:
            return {"beat_timestamps_s": [], "estimated_bpm": 0.0, "rms_energy": 0.0}

        rms_overall = float(np.sqrt(np.mean(samples**2)))
        hop = int(sr * 0.05)  # 50ms windows
        n_frames = len(samples) // hop
        if n_frames < 4:
            return {"beat_timestamps_s": [], "estimated_bpm": 0.0, "rms_energy": round(rms_overall, 4)}

        windowed = samples[: n_frames * hop].reshape(n_frames, hop)
        energy = np.sqrt(np.mean(windowed**2, axis=1))
        onset_flux = np.maximum(0.0, np.diff(energy, prepend=energy[0]))
        thresh = float(np.mean(onset_flux) + 0.8 * np.std(onset_flux))
        peaks, _ = find_peaks(onset_flux, height=max(thresh, 0.01), distance=7)  # >= 0.35s apart
        beats = [round(float(p * 0.05), 3) for p in peaks]
        bpm = 0.0
        if len(beats) >= 2:
            intervals = np.diff(beats)
            median_iv = float(np.median(intervals))
            if median_iv > 0:
                bpm = round(60.0 / median_iv, 1)
        return {
            "beat_timestamps_s": beats,
            "estimated_bpm": bpm,
            "rms_energy": round(rms_overall, 4),
            "_energy_50ms": [round(float(x), 5) for x in energy],
        }


def analyze_segment_visuals(
    cap: cv2.VideoCapture,
    face_cascade: cv2.CascadeClassifier,
    start_s: float,
    end_s: float,
    frame_out: Path,
) -> dict[str, Any]:
    mid_s = (start_s + end_s) / 2.0
    sample_times = [
        min(end_s - 0.05, start_s + 0.1),
        mid_s,
        max(start_s + 0.05, end_s - 0.1),
    ]
    frames: list[np.ndarray] = []
    for t in sample_times:
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t * 1000.0))
        ok, frame = cap.read()
        if ok and frame is not None:
            frames.append(frame)

    if not frames:
        return {
            "brightness": 0.0,
            "saturation": 0.0,
            "warmth_rb_diff": 0.0,
            "motion_score": 0.0,
            "face_count": 0,
            "dominant_hex": "#000000",
            "letterboxed": False,
            "text_band_density": 0.0,
        }

    mid_frame = frames[len(frames) // 2]
    cv2.imwrite(str(frame_out), mid_frame)

    hsv = cv2.cvtColor(mid_frame, cv2.COLOR_BGR2HSV)
    brightness = float(np.mean(hsv[:, :, 2])) / 255.0
    saturation = float(np.mean(hsv[:, :, 1])) / 255.0

    b_mean, g_mean, r_mean = [float(x) for x in cv2.mean(mid_frame)[:3]]
    warmth = (r_mean - b_mean) / 255.0
    dom_hex = f"#{int(r_mean):02x}{int(g_mean):02x}{int(b_mean):02x}"

    # Motion estimate across start -> mid -> end frames
    motion_vals: list[float] = []
    for i in range(len(frames) - 1):
        g1 = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)
        g2 = cv2.cvtColor(frames[i + 1], cv2.COLOR_BGR2GRAY)
        motion_vals.append(float(np.mean(cv2.absdiff(g1, g2))) / 255.0)
    motion_score = float(np.mean(motion_vals)) if motion_vals else 0.0

    # Face count across sampled frames
    max_faces = 0
    for f in frames:
        gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(36, 36))
        max_faces = max(max_faces, len(faces))

    # Letterbox check (top/bottom 8% dark bars)
    h, w = mid_frame.shape[:2]
    top_strip = float(np.mean(mid_frame[: max(1, int(h * 0.07)), :]))
    bot_strip = float(np.mean(mid_frame[h - max(1, int(h * 0.07)) :, :]))
    letterboxed = top_strip < 14.0 and bot_strip < 14.0

    # High-contrast edge density in typical caption zone (middle/lower third)
    gray_mid = cv2.cvtColor(mid_frame, cv2.COLOR_BGR2GRAY)
    band = gray_mid[int(h * 0.45) : int(h * 0.80), int(w * 0.1) : int(w * 0.9)]
    edges = cv2.Canny(band, 120, 240)
    text_band_density = float(np.mean(edges > 0))

    return {
        "brightness": round(brightness, 3),
        "saturation": round(saturation, 3),
        "warmth_rb_diff": round(warmth, 3),
        "motion_score": round(motion_score, 3),
        "face_count": int(max_faces),
        "dominant_hex": dom_hex,
        "letterboxed": letterboxed,
        "text_band_density": round(text_band_density, 4),
    }


def classify_segment_role(
    idx: int,
    total_segments: int,
    duration_s: float,
    vis: dict[str, Any],
) -> tuple[str, float, str]:
    """
    Classify segment as TEMPLATE_KEEP (intro/meme/graphic/outro) vs USER_REPLACE:
      - Letterboxed movie/meme clips or dark title cards -> TEMPLATE_KEEP
      - Intro/outro segments with 0 faces and high text/graphic contrast -> TEMPLATE_KEEP
      - Personal camera shots with faces or natural motion -> USER_REPLACE
    """
    if vis["letterboxed"]:
        return "TEMPLATE_KEEP", 0.88, "Letterboxed cinematic/meme framing"
    if vis["brightness"] < 0.08 or (vis["face_count"] == 0 and vis["text_band_density"] > 0.085 and (idx == 0 or idx == total_segments - 1)):
        return "TEMPLATE_KEEP", 0.82, "Graphic/title card or high-contrast hook/outro without user face"
    if vis["face_count"] >= 1:
        return "USER_REPLACE", 0.91, f"Contains {vis['face_count']} person face(s) in personal shot"
    if duration_s <= 2.2 and idx not in (0, total_segments - 1):
        return "USER_REPLACE", 0.78, "Fast montage slot suitable for user clip/photo"
    return "USER_REPLACE", 0.72, "Natural visual slot replaceable by user footage"


def detect_transition_in(cap: cv2.VideoCapture, cut_s: float) -> str:
    """Detect boundary transition type (hard_cut, flash_cut, crossfade) around cut_s."""
    if cut_s <= 0.15:
        return "hard_cut"
    lumas: list[float] = []
    frames: list[np.ndarray] = []
    for dt in (-0.10, 0.0, 0.10):
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, (cut_s + dt) * 1000.0))
        ok, frame = cap.read()
        if ok and frame is not None:
            small = cv2.resize(frame, (180, 320))
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            lumas.append(float(np.mean(gray)) / 255.0)
            frames.append(gray.astype(np.float32))
    if len(lumas) == 3:
        if lumas[1] > 0.85 and lumas[1] - min(lumas[0], lumas[2]) > 0.25:
            return "flash_cut"
        d_prev = float(np.mean(np.abs(frames[1] - frames[0]))) / 255.0
        d_next = float(np.mean(np.abs(frames[2] - frames[1]))) / 255.0
        if 0.04 < d_prev < 0.20 and 0.04 < d_next < 0.20:
            return "crossfade"
    return "hard_cut"


def extract_reference_audio(ffmpeg_bin: str, video_path: Path, has_audio: bool, out_audio: Path) -> str | None:
    if not has_audio:
        return None
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-i",
            str(video_path),
            "-vn",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            str(out_audio),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return str(out_audio) if out_audio.exists() else None


def extract_template_clip(ffmpeg_bin: str, video_path: Path, start_s: float, end_s: float, out_clip: Path) -> str:
    """Extract a clean video-only TEMPLATE_KEEP clip trimmed to exact [start_s, end_s]."""
    out_clip.parent.mkdir(parents=True, exist_ok=True)
    dur = max(0.1, round(end_s - start_s, 3))
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-ss",
            str(start_s),
            "-i",
            str(video_path),
            "-t",
            str(dur),
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            str(out_clip),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return str(out_clip)


def _sample_caption_visual_style(segments: list[dict[str, Any]]) -> dict[str, Any]:
    """Estimate caption y_position and primary/outline colors from reference keyframes."""
    best_y = 1340
    best_color = "#FFFFFF"
    best_edge = 0.0

    for seg in segments:
        kf = Path(seg.get("keyframe", ""))
        if not kf.exists():
            continue
        img = cv2.imread(str(kf))
        if img is None:
            continue
        resized = cv2.resize(img, (540, 960))
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 90, 200)
        # Scan horizontal bands in IG safe vertical zone (y: 160..760 in 960h -> 320..1520 in 1920h)
        for band_y in range(160, 740, 40):
            band = edges[band_y : band_y + 60, 60:480]
            density = float(np.mean(band)) / 255.0
            if density > best_edge:
                best_edge = density
                best_y = int((band_y + 30) * 2)
                roi = resized[band_y : band_y + 60, 60:480]
                roi_gray = gray[band_y : band_y + 60, 60:480]
                # Sample top 8% brightest pixels in the text edge band
                thresh = np.percentile(roi_gray, 92)
                bright_px = roi[roi_gray >= thresh]
                if len(bright_px) > 0:
                    b, g, r = [int(x) for x in np.median(bright_px, axis=0)]
                    best_color = f"#{r:02X}{g:02X}{b:02X}"

    # Pick contrasting outline
    rgb_sum = sum(int(best_color.lstrip("#")[i : i + 2], 16) for i in (0, 2, 4))
    outline = "#000000" if rgb_sum > 300 else "#FFFFFF"
    return {
        "font_family": "Montserrat",
        "primary_color": best_color,
        "outline_color": outline,
        "y_position": max(340, min(1460, best_y)),
        "font_size": 62,
    }


def detect_captions_and_style(video_path: Path, segments: list[dict[str, Any]]) -> dict[str, Any]:
    """Check if speech/captions exist; extract words via faster-whisper unless DISABLE_WHISPER=1."""
    words: list[dict[str, Any]] = []
    speech_detected = False
    if os.getenv("DISABLE_WHISPER", "0") != "1":
        try:
            from faster_whisper import WhisperModel  # type: ignore

            model = WhisperModel("tiny", device="cpu", compute_type="int8")
            segs, _ = model.transcribe(str(video_path), word_timestamps=True)
            for seg in segs:
                for w in seg.words or []:
                    txt = w.word.strip()
                    if txt:
                        speech_detected = True
                        words.append({"word": txt, "start": round(w.start, 2), "end": round(w.end, 2)})
        except Exception:
            pass

    avg_text_density = float(np.mean([s["visuals"]["text_band_density"] for s in segments])) if segments else 0.0
    present = speech_detected or avg_text_density > 0.06

    if not present:
        return {"present": False, "words": [], "style": None}

    return {
        "present": True,
        "words": words,
        "style": _sample_caption_visual_style(segments),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze a reference reel into reference_blueprint.json")
    parser.add_argument("--video", required=True, help="Path to reference reel (.mp4/.mov)")
    parser.add_argument("--audio", default="", help="Optional custom audio file (.mp3/.m4a/.wav) overriding reference audio")
    parser.add_argument("--out", default="work/reference_blueprint.json", help="Output blueprint JSON path")
    args = parser.parse_args()

    skill_root = Path(__file__).resolve().parents[1]
    video_path = Path(args.video).resolve()
    if not video_path.exists():
        raise FileNotFoundError(f"Reference video not found: {video_path}")

    custom_audio = Path(args.audio).resolve() if args.audio else None
    if custom_audio and not custom_audio.exists():
        raise FileNotFoundError(f"Custom audio not found: {custom_audio}")

    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames_dir = out_path.parent / "ref_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    ffmpeg_bin = find_media_bin("ffmpeg", skill_root)
    ffprobe_bin = find_media_bin("ffprobe", skill_root)

    stream_info = probe_video(ffprobe_bin, video_path)
    cuts = detect_cuts(video_path, stream_info["duration_s"])
    audio_src = custom_audio if custom_audio else video_path
    use_audio = True if custom_audio else stream_info["has_audio"]
    audio_info = detect_audio_beats(ffmpeg_bin, audio_src, use_audio)
    audio_file = extract_reference_audio(ffmpeg_bin, audio_src, use_audio, out_path.parent / "audio.m4a")
    template_clips_dir = out_path.parent / "template_clips"

    energy_curve = audio_info.pop("_energy_50ms", [])
    avg_e = float(np.mean(energy_curve)) if energy_curve else 0.0

    cap = cv2.VideoCapture(str(video_path))
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    segments: list[dict[str, Any]] = []
    for idx, (s, e) in enumerate(cuts):
        dur = round(e - s, 3)
        frame_file = frames_dir / f"seg_{idx + 1:02d}.jpg"
        vis = analyze_segment_visuals(cap, face_cascade, s, e, frame_file)
        role, conf, reason = classify_segment_role(idx, len(cuts), dur, vis)
        transition_in = detect_transition_in(cap, s)
        template_clip = (
            extract_template_clip(ffmpeg_bin, video_path, s, e, template_clips_dir / f"seg_{idx + 1:02d}.mp4")
            if role == "TEMPLATE_KEEP"
            else None
        )
        motion_hint = "zoom_in" if vis["motion_score"] < 0.03 else "match_motion"
        seg_e_level = "medium"
        if energy_curve and avg_e > 0:
            i0 = max(0, int(s / 0.05))
            i1 = max(i0 + 1, min(len(energy_curve), int(e / 0.05)))
            seg_e = float(np.mean(energy_curve[i0:i1]))
            if seg_e >= avg_e * 1.18:
                seg_e_level = "peak"
            elif seg_e <= avg_e * 0.78:
                seg_e_level = "low"
        segments.append(
            {
                "index": idx + 1,
                "start_s": s,
                "end_s": e,
                "duration_s": dur,
                "role": role,
                "role_confidence": conf,
                "role_reason": reason,
                "energy_level": seg_e_level,
                "transition_in": transition_in,
                "template_clip": template_clip,
                "motion_hint": motion_hint,
                "keyframe": str(frame_file),
                "visuals": vis,
            }
        )
    cap.release()

    captions = detect_captions_and_style(video_path, segments)

    avg_b = round(float(np.mean([s["visuals"]["brightness"] for s in segments])), 3)
    avg_s = round(float(np.mean([s["visuals"]["saturation"] for s in segments])), 3)
    avg_w = round(float(np.mean([s["visuals"]["warmth_rb_diff"] for s in segments])), 3)

    blueprint = {
        "reference_video": str(video_path),
        "audio_file": audio_file,
        "stream": stream_info,
        "safe_margins": IG_SAFE_MARGINS,
        "audio": audio_info,
        "color_mood": {
            "avg_brightness": avg_b,
            "avg_saturation": avg_s,
            "avg_warmth": avg_w,
            "tone": "warm" if avg_w > 0.04 else ("cool" if avg_w < -0.04 else "neutral"),
        },
        "captions": captions,
        "segments": segments,
    }

    out_path.write_text(json.dumps(blueprint, indent=2), encoding="utf-8")
    print(f"Analyzed {len(segments)} segment(s) | BPM={audio_info['estimated_bpm']} | Captions={captions['present']}")
    print(f"Saved blueprint -> {out_path}")


if __name__ == "__main__":
    main()
