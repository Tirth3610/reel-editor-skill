#!/usr/bin/env python3
"""
Phase 3: Dual-Variant Reel Renderer
Renders `reel-exact.mp4` and `reel-aesthetic-pro.mp4` from `edit_plan.json`
at 1080x1920, preserving face/body framing inside IG/TikTok/Shorts safe margins,
applying color grading, beat transitions, reference audio, and reference-only captions.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

try:
    import pillow_heif  # type: ignore

    pillow_heif.register_heif_opener()
except Exception:
    pass

TARGET_W = 1080
TARGET_H = 1920


def find_ffmpeg(skill_root: Path) -> str:
    cand = skill_root / "node_modules" / "ffmpeg-static" / "ffmpeg"
    if cand.exists():
        return str(cand)
    found = shutil.which("ffmpeg")
    if found:
        return found
    raise FileNotFoundError("ffmpeg binary not found.")


def hex_to_ass_bgr(hex_color: str) -> str:
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return "&H00FFFFFF"
    r, g, b = h[0:2], h[2:4], h[4:6]
    return f"&H00{b}{g}{r}".upper()


def format_ass_time(seconds: float) -> str:
    cs = max(0, int(round(seconds * 100)))
    h = cs // 360000
    m = (cs % 360000) // 6000
    s = (cs % 6000) // 100
    c = cs % 100
    return f"{h}:{m:02d}:{s:02d}.{c:02d}"


def build_ass_subtitles(captions: dict[str, Any], out_ass: Path) -> Path | None:
    custom_lines = captions.get("lines") or []
    words = captions.get("words") or []
    if not captions.get("present") or (not words and not custom_lines):
        return None
    style = captions.get("style") or {}
    font = style.get("font_family", "Montserrat")
    font_size = int(style.get("font_size", 62))
    primary = hex_to_ass_bgr(style.get("primary_color", "#FFFFFF"))
    outline = hex_to_ass_bgr(style.get("outline_color", "#000000"))
    y_pos = max(320, min(1480, int(style.get("y_position", 1340))))
    margin_v = max(120, TARGET_H - y_pos)

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {TARGET_W}
PlayResY: {TARGET_H}
WrapStyle: 2

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: RefCap,{font},{font_size},{primary},{primary},{outline},&H90000000,-1,0,0,0,100,100,0,0,1,3,2,2,90,90,{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines: list[str] = []
    if custom_lines:
        for item in custom_lines:
            txt = str(item.get("text", "")).strip().replace("{", "").replace("}", "")
            if not txt:
                continue
            start = format_ass_time(float(item.get("start", 0.0)))
            end = format_ass_time(max(float(item.get("end", 1.0)), float(item.get("start", 0.0)) + 0.3))
            lines.append(f"Dialogue: 0,{start},{end},RefCap,,0,0,0,,{txt}")
    else:
        chunk: list[dict[str, Any]] = []
        for w in words:
            chunk.append(w)
            if len(chunk) >= 3 or (len(chunk) >= 2 and w["word"].endswith((".", "!", "?", ","))):
                text = " ".join(c["word"] for c in chunk).replace("{", "").replace("}", "")
                start = format_ass_time(chunk[0]["start"])
                end = format_ass_time(max(chunk[-1]["end"], chunk[0]["start"] + 0.25))
                lines.append(f"Dialogue: 0,{start},{end},RefCap,,0,0,0,,{text}")
                chunk = []
        if chunk:
            text = " ".join(c["word"] for c in chunk).replace("{", "").replace("}", "")
            start = format_ass_time(chunk[0]["start"])
            end = format_ass_time(max(chunk[-1]["end"], chunk[0]["start"] + 0.25))
            lines.append(f"Dialogue: 0,{start},{end},RefCap,,0,0,0,,{text}")

    out_ass.write_text(header + "\n".join(lines) + "\n", encoding="utf-8")
    return out_ass


def prepare_exif_image(src: Path, tmp_dir: Path, idx: int) -> Path:
    out_png = tmp_dir / f"exif_{idx:02d}.png"
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.save(out_png)
    return out_png


def build_color_filter(grade: dict[str, float]) -> list[str]:
    filters: list[str] = []
    b = float(grade.get("brightness_delta", 0.0))
    c = float(grade.get("contrast_mult", 1.0))
    s = float(grade.get("saturation_mult", 1.0))
    if abs(b) > 0.005 or abs(c - 1.0) > 0.005 or abs(s - 1.0) > 0.005:
        filters.append(f"eq=brightness={b:.3f}:contrast={c:.3f}:saturation={s:.3f}")
    w = float(grade.get("warmth_shift", 0.0))
    if abs(w) > 0.01:
        rs = max(-0.25, min(0.25, w))
        bs = max(-0.25, min(0.25, -w))
        filters.append(f"colorbalance=rs={rs:.3f}:bs={bs:.3f}")
    vig = float(grade.get("vignette", 0.0))
    if vig > 0.01:
        filters.append("vignette=angle=PI/6")
    return filters


def render_slot(
    ffmpeg_bin: str,
    slot: dict[str, Any],
    fps: float,
    tmp_dir: Path,
) -> Path:
    idx = int(slot["index"])
    dur = max(0.15, float(slot["duration_s"]))
    out_mp4 = tmp_dir / f"slot_{idx:02d}.mp4"
    src_path = Path(slot["source_path"])
    framing = slot["framing"]
    grade = slot["color_grade"]
    transition_in = slot.get("transition_in", "hard_cut")

    if slot["role"] == "TEMPLATE_KEEP":
        vf = (
            f"fps={fps},"
            f"scale={TARGET_W}:{TARGET_H}:force_original_aspect_ratio=decrease,"
            f"pad={TARGET_W}:{TARGET_H}:(ow-iw)/2:(oh-ih)/2:black,"
            f"setsar=1,trim=duration={dur:.3f},setpts=PTS-STARTPTS"
        )
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-i",
                str(src_path),
                "-vf",
                vf,
                "-threads",
                "1",
                "-an",
                "-c:v",
                "libx264",
                "-profile:v",
                "high",
                "-level",
                "4.0",
                "-preset",
                "veryfast",
                "-x264-params",
                "rc-lookahead=10:ref=1",
                "-crf",
                "17",
                "-pix_fmt",
                "yuv420p",
                "-video_track_timescale",
                "90000",
                str(out_mp4),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return out_mp4

    # USER_REPLACE slot
    is_image = slot["source_type"] == "image"
    actual_src = prepare_exif_image(src_path, tmp_dir, idx) if is_image else src_path

    # Framing step -> [framed]
    if framing["mode"] == "blurred_pillarbox":
        frame_graph = (
            f"[0:v]split=2[bg][fg];"
            f"[bg]scale={TARGET_W}:{TARGET_H}:force_original_aspect_ratio=increase,"
            f"crop={TARGET_W}:{TARGET_H},boxblur=24:2[bgb];"
            f"[fg]scale={TARGET_W}:{TARGET_H}:force_original_aspect_ratio=decrease:flags=bilinear[fgs];"
            f"[bgb][fgs]overlay=(W-w)/2:(H-h)/2,setsar=1"
        )
    else:
        c = framing["crop"]
        frame_graph = (
            f"[0:v]crop={c['w']}:{c['h']}:{c['x']}:{c['y']},"
            f"scale={TARGET_W}:{TARGET_H}:flags=bilinear,setsar=1"
        )

    post_filters: list[str] = []
    if is_image:
        frames_n = max(5, int(round(dur * fps)))
        zoom_step = 0.0018 if slot.get("motion") == "ken_burns_beat_zoom" else 0.0010
        max_zoom = 1.08 if slot.get("motion") == "ken_burns_beat_zoom" else 1.04
        post_filters.append(
            f"zoompan=z='min(zoom+{zoom_step:.4f},{max_zoom:.2f})':"
            f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
            f"d={frames_n}:s={TARGET_W}x{TARGET_H}:fps={fps}"
        )
    else:
        speed = max(0.5, min(2.0, float(slot.get("speed", 1.0))))
        if abs(speed - 1.0) > 0.02:
            post_filters.append(f"setpts={1.0 / speed:.4f}*PTS")
        post_filters.append(f"fps={fps}")

    post_filters.extend(build_color_filter(grade))

    if transition_in == "flash_cut":
        post_filters.append("fade=t=in:st=0:d=0.07:color=white")
    elif transition_in in ("crossfade", "smooth_crossfade"):
        post_filters.append("fade=t=in:st=0:d=0.14")

    post_filters.append(f"trim=duration={dur:.3f}")
    post_filters.append("setpts=PTS-STARTPTS")

    full_graph = frame_graph + "," + ",".join(post_filters) + "[vout]"

    cmd = [ffmpeg_bin, "-y"]
    if is_image:
        cmd.extend(["-loop", "1", "-t", f"{dur + 0.2:.3f}", "-i", str(actual_src)])
    else:
        src_start = float(slot.get("source_start_s", 0.0))
        cmd.extend(["-ss", f"{src_start:.3f}", "-stream_loop", "-1", "-i", str(actual_src)])

    cmd.extend(
        [
            "-filter_complex",
            full_graph,
            "-map",
            "[vout]",
            "-threads",
            "1",
            "-an",
            "-c:v",
            "libx264",
            "-profile:v",
            "high",
            "-level",
            "4.0",
            "-preset",
            "veryfast",
            "-x264-params",
            "rc-lookahead=10:ref=1",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-video_track_timescale",
            "90000",
            str(out_mp4),
        ]
    )
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return out_mp4


def render_variant(
    ffmpeg_bin: str,
    variant_plan: dict[str, Any],
    out_video: Path,
) -> Path:
    fps = float(variant_plan["canvas"].get("fps", 30.0))
    slots = variant_plan["slots"]
    audio_file = variant_plan.get("audio_file")
    captions = variant_plan.get("captions") or {}

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        slot_files = [render_slot(ffmpeg_bin, s, fps, tmp_dir) for s in slots]

        concat_list = tmp_dir / "concat.txt"
        concat_list.write_text(
            "\n".join(f"file '{p.as_posix()}'" for p in slot_files) + "\n",
            encoding="utf-8",
        )
        merged_video = tmp_dir / "merged.mp4"
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_list),
                "-c:v",
                "copy",
                str(merged_video),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        ass_file = build_ass_subtitles(captions, tmp_dir / "captions.ass")
        out_video.parent.mkdir(parents=True, exist_ok=True)

        cmd = [ffmpeg_bin, "-y", "-i", str(merged_video)]
        if audio_file and Path(audio_file).exists():
            cmd.extend(["-i", str(audio_file)])

        if ass_file:
            esc = ass_file.as_posix().replace(":", "\\:")
            cmd.extend(["-vf", f"ass='{esc}'"])

        cmd.extend(["-map", "0:v:0"])
        if audio_file and Path(audio_file).exists():
            total_dur = sum(float(s["duration_s"]) for s in slots)
            fade_out_st = max(0.2, round(total_dur - 0.30, 3))
            cmd.extend([
                "-map", "1:a:0",
                "-af", f"afade=t=in:st=0:d=0.10,afade=t=out:st={fade_out_st}:d=0.30",
                "-c:a", "aac", "-b:a", "192k", "-shortest",
            ])

        cmd.extend(
            [
                "-map_metadata",
                "-1",
                "-map_chapters",
                "-1",
                "-fflags",
                "+bitexact",
                "-flags:v",
                "+bitexact",
                "-flags:a",
                "+bitexact",
            ]
        )
        if ass_file:
            cmd.extend(
                [
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-threads",
                    "2",
                    "-crf",
                    "17",
                    "-pix_fmt",
                    "yuv420p",
                ]
            )
        else:
            cmd.extend(["-c:v", "copy"])

        cmd.extend(["-movflags", "+faststart", str(out_video)])
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    return out_video


def main() -> None:
    parser = argparse.ArgumentParser(description="Render exact and aesthetic_pro reels from edit_plan.json")
    parser.add_argument("--plan", default="work/edit_plan.json", help="Path to edit_plan.json")
    parser.add_argument("--out-dir", default="output", help="Output directory for rendered reels")
    parser.add_argument(
        "--variant",
        choices=["both", "exact", "aesthetic_pro"],
        default="both",
        help="Which variant(s) to render",
    )
    args = parser.parse_args()

    skill_root = Path(__file__).resolve().parents[1]
    ffmpeg_bin = find_ffmpeg(skill_root)
    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir).resolve()

    if args.variant in ("both", "exact"):
        exact_out = render_variant(ffmpeg_bin, plan["exact_plan"], out_dir / "reel-exact.mp4")
        print(f"Rendered exact reel -> {exact_out}")

    if args.variant in ("both", "aesthetic_pro"):
        pro_out = render_variant(ffmpeg_bin, plan["aesthetic_pro_plan"], out_dir / "reel-aesthetic-pro.mp4")
        print(f"Rendered aesthetic pro reel -> {pro_out}")


if __name__ == "__main__":
    main()
