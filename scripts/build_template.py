#!/usr/bin/env python3
"""
Blank-Slot Reel Template Generator
Given `reference_blueprint.json`, builds:
  - output/template-guide.mp4 : 1080x1920 video with TEMPLATE_KEEP clips intact,
    numbered blank placeholder cards for every USER_REPLACE slot, exact reference
    audio, and reference-matched captions (only when present).
  - output/template-pack.zip  : Universal pack for VN Editor / CapCut / Canva
    containing template-guide.mp4, audio.mp3, captions.srt (if present),
    template_clips/, and shot_sheet.txt.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from render_reel import (
    TARGET_H,
    TARGET_W,
    build_ass_subtitles,
    find_ffmpeg,
)


def _format_srt_time(seconds: float) -> str:
    ms = max(0, int(round(seconds * 1000)))
    h = ms // 3600000
    m = (ms % 3600000) // 60000
    s = (ms % 60000) // 1000
    rem = ms % 1000
    return f"{h:02d}:{m:02d}:{s:02d},{rem:03d}"


def build_srt_subtitles(captions: dict[str, Any], out_srt: Path) -> Path | None:
    words = captions.get("words") or []
    custom_lines = captions.get("lines") or []
    if not captions.get("present") or (not words and not custom_lines):
        return None

    entries: list[tuple[float, float, str]] = []
    if custom_lines:
        for item in custom_lines:
            txt = str(item.get("text", "")).strip()
            if txt:
                s = float(item.get("start", 0.0))
                e = max(s + 0.3, float(item.get("end", s + 1.0)))
                entries.append((s, e, txt))
    else:
        chunk: list[dict[str, Any]] = []
        for w in words:
            chunk.append(w)
            if len(chunk) >= 3 or (len(chunk) >= 2 and w["word"].endswith((".", "!", "?", ","))):
                txt = " ".join(c["word"] for c in chunk)
                s = float(chunk[0]["start"])
                e = max(s + 0.25, float(chunk[-1]["end"]))
                entries.append((s, e, txt))
                chunk = []
        if chunk:
            txt = " ".join(c["word"] for c in chunk)
            s = float(chunk[0]["start"])
            e = max(s + 0.25, float(chunk[-1]["end"]))
            entries.append((s, e, txt))

    if not entries:
        return None

    blocks: list[str] = []
    for idx, (s, e, txt) in enumerate(entries, start=1):
        blocks.append(f"{idx}\n{_format_srt_time(s)} --> {_format_srt_time(e)}\n{txt}\n")
    out_srt.write_text("\n".join(blocks), encoding="utf-8")
    return out_srt


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for cand in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/montserrat/Montserrat-Bold.ttf",
    ):
        if Path(cand).exists():
            return ImageFont.truetype(cand, size=size)
    return ImageFont.load_default()


def create_placeholder_card(seg: dict[str, Any], out_png: Path) -> Path:
    im = Image.new("RGB", (TARGET_W, TARGET_H), (15, 18, 25))
    draw = ImageDraw.Draw(im)

    # Subtle safe-margin guide frame (IG/TikTok/Shorts safe box)
    draw.rounded_rectangle([70, 260, 930, 1530], radius=36, outline=(58, 66, 92), width=4, fill=(22, 26, 36))

    f_big = _load_font(86)
    f_med = _load_font(44)
    f_small = _load_font(34)

    idx = seg["index"]
    dur = seg["duration_s"]
    start_s = seg["start_s"]
    end_s = seg["end_s"]
    trans = str(seg.get("transition_in", "hard_cut")).upper().replace("_", " ")
    energy = str(seg.get("energy_level", "medium")).upper()

    lines = [
        (f"SLOT {idx}", f_big, (255, 255, 255), 620),
        (f"{start_s:.2f}s  ->  {end_s:.2f}s  ({dur:.2f}s)", f_med, (147, 197, 253), 760),
        ("REPLACE WITH PHOTO OR VIDEO", f_small, (167, 243, 208), 860),
        (f"Transition: {trans}  |  Energy: {energy}", f_small, (167, 176, 192), 950),
    ]
    for text, font, color, y in lines:
        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        draw.text(((TARGET_W - tw) // 2, y), text, font=font, fill=color)

    im.save(out_png)
    return out_png


def build_shot_sheet(blueprint: dict[str, Any], out_txt: Path) -> Path:
    lines = [
        f"Reference Reel Template Shot Sheet (Duration: {blueprint['stream']['duration_s']}s | BPM: {blueprint['audio']['estimated_bpm']})",
        "=" * 78,
        "",
    ]
    for seg in blueprint["segments"]:
        action = "KEEP TEMPLATE CLIP" if seg["role"] == "TEMPLATE_KEEP" else "DROP YOUR PHOTO/VIDEO"
        lines.append(
            f"Slot {seg['index']:02d} | {seg['start_s']:6.2f}s - {seg['end_s']:6.2f}s ({seg['duration_s']:5.2f}s) "
            f"| {action} | Transition: {seg.get('transition_in', 'hard_cut')} | Energy: {seg.get('energy_level', 'medium')}"
        )
    out_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_txt


def build_template(blueprint_path: Path, out_dir: Path) -> dict[str, str]:
    skill_root = Path(__file__).resolve().parents[1]
    ffmpeg_bin = find_ffmpeg(skill_root)
    blueprint = json.loads(blueprint_path.read_text(encoding="utf-8"))
    fps = float(blueprint["stream"].get("fps", 30.0))
    audio_file = blueprint.get("audio_file")
    captions = blueprint.get("captions") or {}

    out_dir.mkdir(parents=True, exist_ok=True)
    guide_mp4 = out_dir / "template-guide.mp4"
    pack_zip = out_dir / "template-pack.zip"

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        slot_files: list[Path] = []

        for seg in blueprint["segments"]:
            idx = int(seg["index"])
            dur = max(0.15, float(seg["duration_s"]))
            slot_mp4 = tmp_dir / f"slot_{idx:02d}.mp4"

            if seg["role"] == "TEMPLATE_KEEP" and seg.get("template_clip") and Path(seg["template_clip"]).exists():
                vf = (
                    f"fps={fps},"
                    f"scale={TARGET_W}:{TARGET_H}:force_original_aspect_ratio=decrease,"
                    f"pad={TARGET_W}:{TARGET_H}:(ow-iw)/2:(oh-ih)/2:black,"
                    f"setsar=1,trim=duration={dur:.3f},setpts=PTS-STARTPTS"
                )
                subprocess.run(
                    [
                        ffmpeg_bin, "-y", "-i", str(seg["template_clip"]),
                        "-vf", vf, "-threads", "1", "-an",
                        "-c:v", "libx264", "-profile:v", "high", "-level", "4.0",
                        "-preset", "veryfast", "-x264-params", "rc-lookahead=10:ref=1",
                        "-crf", "17", "-pix_fmt", "yuv420p", "-video_track_timescale", "90000",
                        str(slot_mp4),
                    ],
                    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
            else:
                card_png = create_placeholder_card(seg, tmp_dir / f"card_{idx:02d}.png")
                subprocess.run(
                    [
                        ffmpeg_bin, "-y", "-loop", "1", "-t", f"{dur:.3f}", "-i", str(card_png),
                        "-vf", f"fps={fps},setsar=1,trim=duration={dur:.3f},setpts=PTS-STARTPTS",
                        "-threads", "1", "-an",
                        "-c:v", "libx264", "-profile:v", "high", "-level", "4.0",
                        "-preset", "veryfast", "-x264-params", "rc-lookahead=10:ref=1",
                        "-crf", "17", "-pix_fmt", "yuv420p", "-video_track_timescale", "90000",
                        str(slot_mp4),
                    ],
                    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
            slot_files.append(slot_mp4)

        concat_list = tmp_dir / "concat.txt"
        concat_list.write_text("\n".join(f"file '{p.as_posix()}'" for p in slot_files) + "\n", encoding="utf-8")
        merged = tmp_dir / "merged.mp4"
        subprocess.run(
            [ffmpeg_bin, "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list), "-c:v", "copy", str(merged)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

        ass_file = build_ass_subtitles(captions, tmp_dir / "captions.ass")
        cmd = [ffmpeg_bin, "-y", "-i", str(merged)]
        if audio_file and Path(audio_file).exists():
            cmd.extend(["-i", str(audio_file)])
        if ass_file:
            esc = ass_file.as_posix().replace(":", "\\:")
            cmd.extend(["-vf", f"ass='{esc}'"])
        cmd.extend(["-map", "0:v:0"])
        if audio_file and Path(audio_file).exists():
            cmd.extend(["-map", "1:a:0", "-c:a", "aac", "-b:a", "192k", "-shortest"])
        cmd.extend(["-map_metadata", "-1", "-map_chapters", "-1", "-fflags", "+bitexact", "-flags:v", "+bitexact", "-flags:a", "+bitexact"])
        if ass_file:
            cmd.extend(["-c:v", "libx264", "-preset", "veryfast", "-threads", "1", "-crf", "17", "-pix_fmt", "yuv420p"])
        else:
            cmd.extend(["-c:v", "copy"])
        cmd.extend(["-movflags", "+faststart", str(guide_mp4)])
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        # Build template-pack.zip
        shot_sheet = build_shot_sheet(blueprint, tmp_dir / "shot_sheet.txt")
        srt_file = build_srt_subtitles(captions, tmp_dir / "captions.srt")
        audio_mp3: Path | None = None
        if audio_file and Path(audio_file).exists():
            audio_mp3 = tmp_dir / "audio.mp3"
            subprocess.run(
                [ffmpeg_bin, "-y", "-i", str(audio_file), "-c:a", "libmp3lame", "-q:a", "2", str(audio_mp3)],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )

        with zipfile.ZipFile(pack_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(guide_mp4, "template-guide.mp4")
            zf.write(shot_sheet, "shot_sheet.txt")
            if audio_mp3 and audio_mp3.exists():
                zf.write(audio_mp3, "audio.mp3")
            if srt_file and srt_file.exists():
                zf.write(srt_file, "captions.srt")
            for seg in blueprint["segments"]:
                tc = seg.get("template_clip")
                if tc and Path(tc).exists():
                    zf.write(Path(tc), f"template_clips/{Path(tc).name}")

    return {"template_guide": str(guide_mp4), "template_pack": str(pack_zip)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build blank-slot template-guide.mp4 and template-pack.zip")
    parser.add_argument("--blueprint", default="work/reference_blueprint.json", help="Reference blueprint JSON")
    parser.add_argument("--out-dir", default="output", help="Output directory")
    args = parser.parse_args()

    res = build_template(Path(args.blueprint).resolve(), Path(args.out_dir).resolve())
    print(f"Built template guide -> {res['template_guide']}")
    print(f"Built template pack  -> {res['template_pack']}")


if __name__ == "__main__":
    main()
