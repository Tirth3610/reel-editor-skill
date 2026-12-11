#!/usr/bin/env python3
"""
Remote MCP + Mobile Upload Server for reel-editor-skill.
Exposes:
  - /mcp                  -> Streamable HTTP MCP (Claude Web/Mobile, Antigravity, Cursor)
  - /u/{session_id}       -> Mobile-friendly upload & download page (phone gallery -> MP4)
  - /api/sessions/...     -> REST endpoints (+ /openapi.json for ChatGPT Custom GPTs)
  - /download/{id}/{file} -> Clean MP4 & comparison strip downloads
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import shutil
import sys
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import cv2
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ImageContent, TextContent
from PIL import Image, ImageOps
from starlette.middleware.base import BaseHTTPMiddleware

try:
    import pillow_heif  # type: ignore

    pillow_heif.register_heif_opener()
except Exception:
    pass

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
DATA_DIR = Path(os.getenv("SERVER_DATA_DIR", str(REPO_ROOT / "server_sessions"))).resolve()
PUBLIC_BASE_URL = os.getenv("PUBLIC_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
MCP_AUTH_TOKEN = os.getenv("MCP_AUTH_TOKEN", "").strip()
SESSION_TTL_HOURS = float(os.getenv("SESSION_TTL_HOURS", "24"))
MAX_RENDER_CONCURRENCY = int(os.getenv("MAX_RENDER_CONCURRENCY", "2"))

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".m4v"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".heic", ".heif"}
AUDIO_EXTS = {".mp3", ".m4a", ".wav", ".aac", ".ogg", ".flac"}
ALLOWED_DOWNLOADS = {
    "reel-exact.mp4",
    "reel-aesthetic-pro.mp4",
    "comparison_strip.jpg",
    "template-guide.mp4",
    "template-pack.zip",
}

RENDER_SEMAPHORE = asyncio.Semaphore(MAX_RENDER_CONCURRENCY)
JOBS: dict[str, dict[str, Any]] = {}
ACTIVE_TASKS: set[str] = set()


def _session_dir(session_id: str) -> Path:
    safe_id = "".join(c for c in session_id if c.isalnum() or c in ("-", "_"))
    if not safe_id or safe_id != session_id:
        raise ValueError("Invalid session_id")
    d = (DATA_DIR / safe_id).resolve()
    if DATA_DIR not in d.parents:
        raise ValueError("Invalid session path")
    return d


def _cleanup_old_sessions() -> None:
    if not DATA_DIR.exists():
        return
    cutoff = time.time() - (SESSION_TTL_HOURS * 3600.0)
    for child in DATA_DIR.iterdir():
        if child.is_dir() and child.stat().st_mtime < cutoff:
            shutil.rmtree(child, ignore_errors=True)


async def _run_script(script_name: str, args: list[str], cwd: Path) -> str:
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        str(SCRIPTS_DIR / script_name),
        *args,
        cwd=str(cwd),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await proc.communicate()
    if proc.returncode != 0:
        err = stderr.decode("utf-8", errors="replace") or stdout.decode("utf-8", errors="replace")
        raise RuntimeError(f"{script_name} failed (exit {proc.returncode}): {err[-1200:]}")
    return stdout.decode("utf-8", errors="replace").strip()


def _find_reference_video(sdir: Path) -> Path:
    ref_dir = sdir / "input" / "reference"
    if ref_dir.exists():
        for p in sorted(ref_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
                return p
    raise FileNotFoundError("No reference video uploaded yet. Upload one via the session upload URL.")


def _find_custom_audio(sdir: Path) -> Path | None:
    aud_dir = sdir / "input" / "audio"
    if aud_dir.exists():
        for p in sorted(aud_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in AUDIO_EXTS:
                return p
    return None


def _image_to_mcp_thumb(img_path: Path, max_dim: int = 384) -> ImageContent | None:
    try:
        with Image.open(img_path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((max_dim, max_dim))
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=75)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return ImageContent(type="image", data=b64, mime_type="image/jpeg")
    except Exception:
        return None


def _video_to_mcp_thumb(video_path: Path, t_s: float = 0.5, max_dim: int = 384) -> ImageContent | None:
    try:
        cap = cv2.VideoCapture(str(video_path))
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t_s) * 1000.0)
        ok, frame = cap.read()
        cap.release()
        if not ok or frame is None:
            return None
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        im = Image.fromarray(rgb)
        im.thumbnail((max_dim, max_dim))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=75)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return ImageContent(type="image", data=b64, mime_type="image/jpeg")
    except Exception:
        return None


def _save_job(sdir: Path, job: dict[str, Any]) -> None:
    JOBS[job["job_id"]] = job
    job_file = sdir / "work" / f"job_{job['job_id']}.json"
    job_file.parent.mkdir(parents=True, exist_ok=True)
    job_file.write_text(json.dumps(job, indent=2), encoding="utf-8")


def _load_job(job_id: str) -> dict[str, Any] | None:
    if job_id in JOBS:
        return JOBS[job_id]
    if DATA_DIR.exists():
        for p in DATA_DIR.glob(f"*/work/job_{job_id}.json"):
            data = json.loads(p.read_text(encoding="utf-8"))
            JOBS[job_id] = data
            return data
    return None


def _find_bin(name: str) -> str:
    if name == "ffmpeg":
        cand = REPO_ROOT / "node_modules" / "ffmpeg-static" / "ffmpeg"
        if cand.exists():
            return str(cand)
    elif name == "ffprobe":
        cand = REPO_ROOT / "node_modules" / "ffprobe-static" / "bin" / "linux" / "x64" / "ffprobe"
        if cand.exists():
            return str(cand)
    found = shutil.which(name)
    if found:
        return found
    raise FileNotFoundError(f"Required binary '{name}' not found.")


async def _pre_normalize_4k_videos(media_dir: Path) -> list[str]:
    """
    Cloud-only optimization: downscale >1080p phone videos once into a clean 1080p
    working copy so Render's 512MB RAM container never OOMs during multi-slot rendering.
    (Standalone local skill scripts remain untouched and use full 4K originals.)
    """
    normalized: list[str] = []
    if not media_dir.exists():
        return normalized
    ffprobe_bin = _find_bin("ffprobe")
    ffmpeg_bin = _find_bin("ffmpeg")
    for p in sorted(media_dir.iterdir()):
        if not p.is_file() or p.suffix.lower() not in VIDEO_EXTS:
            continue
        try:
            proc = await asyncio.create_subprocess_exec(
                ffprobe_bin,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height",
                "-of",
                "json",
                str(p),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, _ = await proc.communicate()
            streams = json.loads(stdout.decode("utf-8") or "{}").get("streams", [])
            if not streams:
                continue
            w, h = int(streams[0].get("width", 0)), int(streams[0].get("height", 0))
            if max(w, h) <= 1920:
                continue
            tmp_out = p.with_name(f".norm_{p.stem}.mp4")
            vf = "scale='if(gt(iw,ih),1920,-2)':'if(gt(iw,ih),-2,1920)':flags=bilinear,fps=30"
            enc = await asyncio.create_subprocess_exec(
                ffmpeg_bin,
                "-y",
                "-i",
                str(p),
                "-vf",
                vf,
                "-threads",
                "1",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-x264-params",
                "rc-lookahead=10:ref=1",
                "-crf",
                "17",
                "-pix_fmt",
                "yuv420p",
                "-an",
                str(tmp_out),
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await enc.communicate()
            if enc.returncode == 0 and tmp_out.exists():
                tmp_out.replace(p)
                normalized.append(p.name)
            else:
                tmp_out.unlink(missing_ok=True)
        except Exception as exc:
            print(f"[_pre_normalize_4k_videos] skipped {p.name}: {exc}", file=sys.stderr, flush=True)
    return normalized


# ---------------- MCP Server ----------------

CREATIVE_DIRECTOR_INSTRUCTIONS = """You are the Creative Director & Pro Reel Editor at the center of the reel-editor harness.
Always use your own visual intelligence — never run on autopilot:
1. Call create_session() -> give upload_url to the user.
   - TEMPLATE-ONLY MODE: If the user uploads ONLY a reference reel and asks for a template ("give me the template for this"), call analyze_reference(session_id) -> build_template(session_id), and return the template-guide.mp4 & template-pack.zip download links + VN Editor steps. Do NOT ask for user photos/videos or run analyze_media/plan_edit.
2. Once uploaded (for full AI reel editing), call analyze_reference(session_id) and analyze_media(session_id). Visually inspect ALL returned keyframe thumbnails, ALL user media thumbnails, and each video's highlight_windows.
3. Think slot-by-slot (hook -> buildup -> climax -> outro): decide which user photo/video fits each slot best, which exact source_start_s highlight moment to use (never repeat the same moment), whether to split/reorder/merge slots, whether to keep original colors (if the user asks not to change colors), and what captions/font/colors match the reference.
4. Call plan_edit(...) as a starting draft, then actively customize it using set_custom_timeline(...) (for full timeline/order/split/duration control) or patch_plan(...) (for per-slot timestamps, media, transitions, colors, and captions).
5. ALWAYS render 'exact' FIRST via start_render(session_id, variant='exact') — never pass variant='both' upfront. Poll get_job_status until reel-exact.mp4 is ready and share its download link immediately.
6. Call compare_reels(session_id, candidate='exact') to visually inspect comparison_strip.jpg and verify passed=True. If anything looks off or passed=False, call patch_plan / set_custom_timeline and re-render 'exact'.
7. ONLY AFTER 'exact' passes critique, craft and render 'aesthetic_pro' via start_render(session_id, variant='aesthetic_pro') (elevated pro-editor polish while preserving faces/bodies and 1080x1920 IG/TikTok/Shorts safe margins)."""

mcp = MCPServer("reel-editor", instructions=CREATIVE_DIRECTOR_INSTRUCTIONS)


@mcp.tool()
def create_session() -> dict[str, str]:
    """Create a new reel-editing session and return its 1-tap mobile upload URL."""
    _cleanup_old_sessions()
    sid = uuid.uuid4().hex[:12]
    sdir = _session_dir(sid)
    (sdir / "input" / "reference").mkdir(parents=True, exist_ok=True)
    (sdir / "input" / "media").mkdir(parents=True, exist_ok=True)
    (sdir / "input" / "audio").mkdir(parents=True, exist_ok=True)
    (sdir / "work").mkdir(parents=True, exist_ok=True)
    (sdir / "output").mkdir(parents=True, exist_ok=True)
    return {
        "session_id": sid,
        "upload_url": f"{PUBLIC_BASE_URL}/u/{sid}",
        "status_url": f"{PUBLIC_BASE_URL}/u/{sid}",
        "instruction": "Open upload_url on phone or browser, upload 1 reference reel + your photos/videos (+ optional custom audio & style notes), then continue.",
    }


@mcp.tool()
def get_session_files(session_id: str) -> dict[str, Any]:
    """List uploaded reference reel, custom audio, user media files, and prompt notes for a session."""
    sdir = _session_dir(session_id)
    if not sdir.exists():
        raise FileNotFoundError(f"Session not found: {session_id}")
    refs = [p.name for p in sorted((sdir / "input" / "reference").iterdir()) if p.is_file()]
    media = [p.name for p in sorted((sdir / "input" / "media").iterdir()) if p.is_file()]
    audio_dir = sdir / "input" / "audio"
    audios = [p.name for p in sorted(audio_dir.iterdir()) if p.is_file()] if audio_dir.exists() else []
    prompt_file = sdir / "input" / "prompt.txt"
    prompt_txt = prompt_file.read_text(encoding="utf-8").strip() if prompt_file.exists() else ""
    outputs = [p.name for p in sorted((sdir / "output").iterdir()) if p.is_file()]
    return {
        "session_id": session_id,
        "reference_files": refs,
        "audio_files": audios,
        "media_files": media,
        "user_prompt": prompt_txt,
        "output_files": outputs,
        "upload_url": f"{PUBLIC_BASE_URL}/u/{session_id}",
    }


@mcp.tool()
async def analyze_reference(session_id: str) -> list[TextContent | ImageContent]:
    """Analyze the uploaded reference reel into a CapCut-style blueprint and return keyframe thumbnails for visual inspection."""
    try:
        sdir = _session_dir(session_id)
        ref_video = _find_reference_video(sdir)
        custom_audio = _find_custom_audio(sdir)
        bp_path = sdir / "work" / "reference_blueprint.json"
        cmd_args = ["--video", str(ref_video), "--out", str(bp_path)]
        if custom_audio:
            cmd_args.extend(["--audio", str(custom_audio)])
        out = await _run_script("analyze_reference.py", cmd_args, cwd=REPO_ROOT)
        bp = json.loads(bp_path.read_text(encoding="utf-8"))
        summary = {
            "ok": True,
            "log": out,
            "duration_s": bp["stream"]["duration_s"],
            "estimated_bpm": bp["audio"]["estimated_bpm"],
            "color_mood": bp["color_mood"],
            "captions_present": bp["captions"]["present"],
            "caption_style": bp["captions"].get("style"),
            "segments": [
                {
                    "index": s["index"],
                    "start_s": s["start_s"],
                    "end_s": s["end_s"],
                    "duration_s": s["duration_s"],
                    "role": s["role"],
                    "energy_level": s.get("energy_level", "medium"),
                    "transition_in": s["transition_in"],
                }
                for s in bp["segments"]
            ],
        }
        content: list[TextContent | ImageContent] = [TextContent(type="text", text=json.dumps(summary))]
        for seg in bp["segments"]:
            kf = Path(seg.get("keyframe", ""))
            if kf.exists():
                thumb = _image_to_mcp_thumb(kf, max_dim=280)
                if thumb:
                    content.append(thumb)
        return content
    except Exception as exc:
        print(f"[analyze_reference] ERROR: {exc}", file=sys.stderr, flush=True)
        return [TextContent(type="text", text=json.dumps({"ok": False, "error": str(exc)}))]


@mcp.tool()
async def build_template(session_id: str) -> dict[str, Any]:
    """
    Build a downloadable blank-slot template (template-guide.mp4 + template-pack.zip)
    from the uploaded reference reel ONLY (no user media required), keeping TEMPLATE_KEEP
    clips, exact song, and reference captions/text for VN Editor / CapCut / Canva.
    """
    try:
        sdir = _session_dir(session_id)
        ref_video = _find_reference_video(sdir)
        bp_path = sdir / "work" / "reference_blueprint.json"
        if not bp_path.exists():
            custom_audio = _find_custom_audio(sdir)
            cmd_args = ["--video", str(ref_video), "--out", str(bp_path)]
            if custom_audio:
                cmd_args.extend(["--audio", str(custom_audio)])
            await _run_script("analyze_reference.py", cmd_args, cwd=REPO_ROOT)

        out = await _run_script(
            "build_template.py",
            ["--blueprint", str(bp_path), "--out-dir", str(sdir / "output")],
            cwd=REPO_ROOT,
        )
        bp = json.loads(bp_path.read_text(encoding="utf-8"))
        keep_n = sum(1 for s in bp["segments"] if s["role"] == "TEMPLATE_KEEP")
        user_n = sum(1 for s in bp["segments"] if s["role"] == "USER_REPLACE")
        return {
            "ok": True,
            "log": out,
            "session_id": session_id,
            "slot_count": len(bp["segments"]),
            "template_keep_count": keep_n,
            "user_slot_count": user_n,
            "captions_present": bp["captions"]["present"],
            "downloads": {
                "template-guide.mp4": f"{PUBLIC_BASE_URL}/download/{session_id}/template-guide.mp4",
                "template-pack.zip": f"{PUBLIC_BASE_URL}/download/{session_id}/template-pack.zip",
            },
            "vn_editor_steps": [
                "1. Download template-guide.mp4 (or template-pack.zip for separate audio.mp3, captions.srt, and shot_sheet.txt).",
                "2. Open VN Editor -> New Project -> import template-guide.mp4.",
                "3. Tap Extract Audio on the clip so the song stays locked on the audio track.",
                "4. Split at each numbered SLOT card change and tap Replace to insert your own photo or video.",
                "5. (Optional) Import captions.srt from template-pack.zip into VN's Subtitle/Caption menu if you want editable text.",
            ],
        }
    except Exception as exc:
        print(f"[build_template] ERROR: {exc}", file=sys.stderr, flush=True)
        return {"ok": False, "error": str(exc)}


@mcp.tool()
async def analyze_media(session_id: str) -> list[TextContent | ImageContent]:
    """Analyze uploaded user photos and videos and return thumbnails so you can visually pick the best shot per slot."""
    try:
        sdir = _session_dir(session_id)
        media_dir = sdir / "input" / "media"
        await _pre_normalize_4k_videos(media_dir)
        inv_path = sdir / "work" / "media_inventory.json"
        out = await _run_script(
            "analyze_media.py",
            ["--media-dir", str(media_dir), "--out", str(inv_path)],
            cwd=REPO_ROOT,
        )
        inv = json.loads(inv_path.read_text(encoding="utf-8"))
        summary = {
            "ok": True,
            "log": out,
            "total_items": inv["total_items"],
            "images": inv["images"],
            "videos": inv["videos"],
            "items": [
                {
                    "id": it["id"],
                    "file": Path(it["path"]).name,
                    "type": it["type"],
                    "orientation": it["orientation"],
                    "quality_score": it["quality_score"],
                    "duration_s": it.get("duration_s"),
                    "best_start_s": it.get("best_start_s"),
                    "highlight_windows": it.get("highlight_windows", []),
                    "has_person": it["safe_subject_box"]["has_person"],
                }
                for it in inv["items"]
            ],
        }
        content: list[TextContent | ImageContent] = [TextContent(type="text", text=json.dumps(summary))]
        for it in inv["items"]:
            p = Path(it["path"])
            thumb = (
                _image_to_mcp_thumb(p, max_dim=280)
                if it["type"] == "image"
                else _video_to_mcp_thumb(p, float(it.get("best_start_s", 0.5)), max_dim=280)
            )
            if thumb:
                content.append(thumb)
        return content
    except Exception as exc:
        print(f"[analyze_media] ERROR: {exc}", file=sys.stderr, flush=True)
        return [TextContent(type="text", text=json.dumps({"ok": False, "error": str(exc)}))]


@mcp.tool()
async def build_template(session_id: str) -> dict[str, Any]:
    """
    Build a downloadable blank-slot template (template-guide.mp4 + template-pack.zip)
    from the uploaded reference reel ONLY (no user media required), keeping TEMPLATE_KEEP
    clips, exact song, and reference captions/text for VN Editor / CapCut / Canva.
    """
    try:
        sdir = _session_dir(session_id)
        ref_video = _find_reference_video(sdir)
        bp_path = sdir / "work" / "reference_blueprint.json"
        if not bp_path.exists():
            custom_audio = _find_custom_audio(sdir)
            cmd_args = ["--video", str(ref_video), "--out", str(bp_path)]
            if custom_audio:
                cmd_args.extend(["--audio", str(custom_audio)])
            await _run_script("analyze_reference.py", cmd_args, cwd=REPO_ROOT)

        out = await _run_script(
            "build_template.py",
            ["--blueprint", str(bp_path), "--out-dir", str(sdir / "output")],
            cwd=REPO_ROOT,
        )
        bp = json.loads(bp_path.read_text(encoding="utf-8"))
        keep_n = sum(1 for s in bp["segments"] if s["role"] == "TEMPLATE_KEEP")
        user_n = sum(1 for s in bp["segments"] if s["role"] == "USER_REPLACE")
        return {
            "ok": True,
            "log": out,
            "session_id": session_id,
            "slot_count": len(bp["segments"]),
            "template_keep_count": keep_n,
            "user_slot_count": user_n,
            "captions_present": bp["captions"]["present"],
            "downloads": {
                "template-guide.mp4": f"{PUBLIC_BASE_URL}/download/{session_id}/template-guide.mp4",
                "template-pack.zip": f"{PUBLIC_BASE_URL}/download/{session_id}/template-pack.zip",
            },
            "vn_editor_steps": [
                "1. Download template-guide.mp4 (or template-pack.zip for separate audio.mp3, captions.srt, and shot_sheet.txt).",
                "2. Open VN Editor -> New Project -> import template-guide.mp4.",
                "3. Tap Extract Audio on the clip so the song stays locked on the audio track.",
                "4. Split at each numbered SLOT card change and tap Replace to insert your own photo or video.",
                "5. (Optional) Import captions.srt from template-pack.zip into VN's Subtitle/Caption menu if you want editable text.",
            ],
        }
    except Exception as exc:
        print(f"[build_template] ERROR: {exc}", file=sys.stderr, flush=True)
        return {"ok": False, "error": str(exc)}


@mcp.tool()
async def plan_edit(
    session_id: str,
    user_prompt: str = "",
    keep_original_color: bool = False,
) -> dict[str, Any]:
    """Create both exact_plan and aesthetic_pro_plan mapping user media into reference slots, honoring user_prompt and keep_original_color."""
    try:
        sdir = _session_dir(session_id)
        bp_path = sdir / "work" / "reference_blueprint.json"
        inv_path = sdir / "work" / "media_inventory.json"
        plan_path = sdir / "work" / "edit_plan.json"
        prompt_file = sdir / "input" / "prompt.txt"
        saved_prompt = prompt_file.read_text(encoding="utf-8").strip() if prompt_file.exists() else ""
        effective_prompt = user_prompt.strip() or saved_prompt
        cmd_args = ["--blueprint", str(bp_path), "--inventory", str(inv_path), "--out", str(plan_path)]
        if effective_prompt:
            cmd_args.extend(["--prompt", effective_prompt])
        if keep_original_color:
            cmd_args.append("--keep-original-color")
        out = await _run_script("plan_edit.py", cmd_args, cwd=REPO_ROOT)
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        return {
            "ok": True,
            "log": out,
            "total_duration_s": plan["total_duration_s"],
            "user_prompt": plan.get("user_prompt", ""),
            "prompt_effects": plan.get("prompt_effects", []),
            "slots": [
                {
                    "index": s["index"],
                    "start_s": s["start_s"],
                    "end_s": s["end_s"],
                    "duration_s": s["duration_s"],
                    "role": s["role"],
                    "source_file": Path(s["source_path"]).name,
                    "source_start_s": s["source_start_s"],
                    "framing_mode": s["framing"]["mode"],
                    "transition_in": s["transition_in"],
                    "color_grade": s["color_grade"],
                }
                for s in plan["exact_plan"]["slots"]
            ],
        }
    except Exception as exc:
        print(f"[plan_edit] ERROR: {exc}", file=sys.stderr, flush=True)
        return {"ok": False, "error": str(exc)}


@mcp.tool()
def patch_plan(
    session_id: str,
    slot_index: int = 0,
    variant: str = "both",
    brightness_delta: float | None = None,
    contrast_mult: float | None = None,
    saturation_mult: float | None = None,
    warmth_shift: float | None = None,
    vignette: float | None = None,
    media_filename: str | None = None,
    source_start_s: float | None = None,
    transition_in: str | None = None,
    motion: str | None = None,
    speed: float | None = None,
    keep_original_color: bool | None = None,
    captions_present: bool | None = None,
    caption_font: str | None = None,
    caption_color: str | None = None,
    caption_outline_color: str | None = None,
    caption_y_position: int | None = None,
    caption_font_size: int | None = None,
    caption_lines: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    AI Creative Director tool: refine slot media, video timestamp (source_start_s),
    transitions, motion, color grading, keep_original_color (removes all color edits),
    or reference-matched captions (font, color, position, lines). Use slot_index=0 for global updates.
    """
    try:
        sdir = _session_dir(session_id)
        plan_path = sdir / "work" / "edit_plan.json"
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        keys = ["exact_plan", "aesthetic_pro_plan"] if variant == "both" else [f"{variant}_plan"]
        updated = 0

        for k in keys:
            if keep_original_color:
                for slot in plan[k]["slots"]:
                    slot["color_grade"] = {
                        "brightness_delta": 0.0,
                        "contrast_mult": 1.0,
                        "saturation_mult": 1.0,
                        "warmth_shift": 0.0,
                        "vignette": 0.0,
                    }
                    updated += 1

            # Caption overrides
            caps = plan[k].setdefault("captions", {"present": False, "words": [], "style": None})
            if captions_present is not None:
                caps["present"] = bool(captions_present)
                updated += 1
            if any(x is not None for x in (caption_font, caption_color, caption_outline_color, caption_y_position, caption_font_size)):
                style = caps.get("style") or {
                    "font_family": "Montserrat",
                    "primary_color": "#FFFFFF",
                    "outline_color": "#000000",
                    "y_position": 1340,
                    "font_size": 62,
                }
                if caption_font is not None:
                    style["font_family"] = caption_font
                if caption_color is not None:
                    style["primary_color"] = caption_color
                if caption_outline_color is not None:
                    style["outline_color"] = caption_outline_color
                if caption_y_position is not None:
                    style["y_position"] = max(320, min(1480, int(caption_y_position)))
                if caption_font_size is not None:
                    style["font_size"] = max(32, min(110, int(caption_font_size)))
                caps["style"] = style
                updated += 1
            if caption_lines is not None:
                caps["lines"] = caption_lines
                caps["present"] = True if len(caption_lines) > 0 else caps.get("present", False)
                updated += 1

            # Per-slot overrides
            if slot_index > 0:
                for slot in plan[k]["slots"]:
                    if int(slot["index"]) != int(slot_index):
                        continue
                    if brightness_delta is not None:
                        slot["color_grade"]["brightness_delta"] = round(max(-0.25, min(0.25, float(brightness_delta))), 3)
                        updated += 1
                    if contrast_mult is not None:
                        slot["color_grade"]["contrast_mult"] = round(max(0.7, min(1.4, float(contrast_mult))), 3)
                        updated += 1
                    if saturation_mult is not None:
                        slot["color_grade"]["saturation_mult"] = round(max(0.0, min(1.6, float(saturation_mult))), 3)
                        updated += 1
                    if warmth_shift is not None:
                        slot["color_grade"]["warmth_shift"] = round(max(-0.25, min(0.25, float(warmth_shift))), 3)
                        updated += 1
                    if vignette is not None:
                        slot["color_grade"]["vignette"] = round(max(0.0, min(0.35, float(vignette))), 3)
                        updated += 1
                    if source_start_s is not None:
                        slot["source_start_s"] = max(0.0, round(float(source_start_s), 3))
                        updated += 1
                    if transition_in is not None:
                        slot["transition_in"] = transition_in
                        updated += 1
                    if motion is not None:
                        slot["motion"] = motion
                        updated += 1
                    if speed is not None:
                        slot["speed"] = max(0.5, min(2.0, round(float(speed), 2)))
                        updated += 1
                    if media_filename:
                        cand = (sdir / "input" / "media" / Path(media_filename).name).resolve()
                        if not cand.exists():
                            raise FileNotFoundError(f"Media file not found in session: {media_filename}")
                        slot["source_path"] = str(cand)
                        slot["source_type"] = "video" if cand.suffix.lower() in VIDEO_EXTS else "image"
                        updated += 1

        plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
        return {"ok": True, "session_id": session_id, "slot_index": slot_index, "updated_fields": updated}
    except Exception as exc:
        print(f"[patch_plan] ERROR: {exc}", file=sys.stderr, flush=True)
        return {"ok": False, "error": str(exc)}


@mcp.tool()
def set_custom_timeline(
    session_id: str,
    slots: list[dict[str, Any]],
    variant: str = "exact",
    keep_original_color: bool = False,
    captions: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Full AI Creative Director timeline control: replace the slot list for 'exact', 'aesthetic_pro', or 'both'
    with custom-ordered, split, or merged slots.
    Each slot dict accepts:
      - start_s (float), end_s (float)
      - role: 'USER_REPLACE' or 'TEMPLATE_KEEP'
      - template_segment_index (int, for TEMPLATE_KEEP)
      - media_filename (str, for USER_REPLACE), source_start_s (float)
      - transition_in: 'hard_cut' | 'flash_cut' | 'smooth_crossfade'
      - motion: 'native_video' | 'zoom_in_subtle' | 'ken_burns_beat_zoom'
      - color_grade: optional dict {brightness_delta, contrast_mult, saturation_mult, warmth_shift, vignette}
    """
    try:
        from scripts.plan_edit import TARGET_H, TARGET_W, compute_safe_framing

        if variant not in ("exact", "aesthetic_pro", "both"):
            raise ValueError("variant must be 'exact', 'aesthetic_pro', or 'both'")
        if not slots:
            raise ValueError("slots list cannot be empty")

        sdir = _session_dir(session_id)
        bp = json.loads((sdir / "work" / "reference_blueprint.json").read_text(encoding="utf-8"))
        inv = json.loads((sdir / "work" / "media_inventory.json").read_text(encoding="utf-8"))
        plan_path = sdir / "work" / "edit_plan.json"
        plan = (
            json.loads(plan_path.read_text(encoding="utf-8"))
            if plan_path.exists()
            else {
                "reference_video": bp["reference_video"],
                "total_duration_s": bp["stream"]["duration_s"],
                "exact_plan": {"variant": "exact", "canvas": {"width": TARGET_W, "height": TARGET_H, "fps": bp["stream"]["fps"]}, "audio_file": bp.get("audio_file"), "captions": bp["captions"], "slots": []},
                "aesthetic_pro_plan": {"variant": "aesthetic_pro", "canvas": {"width": TARGET_W, "height": TARGET_H, "fps": bp["stream"]["fps"]}, "audio_file": bp.get("audio_file"), "captions": bp["captions"], "slots": []},
            }
        )

        items_by_name = {Path(it["path"]).name: it for it in inv.get("items", [])}
        seg_by_idx = {int(s["index"]): s for s in bp.get("segments", [])}
        safe_margins = bp["safe_margins"]
        neutral_grade = {"brightness_delta": 0.0, "contrast_mult": 1.0, "saturation_mult": 1.0, "warmth_shift": 0.0, "vignette": 0.0}

        built_slots: list[dict[str, Any]] = []
        for idx, raw in enumerate(slots, start=1):
            start_s = round(float(raw["start_s"]), 3)
            end_s = round(float(raw["end_s"]), 3)
            dur_s = round(max(0.2, end_s - start_s), 3)
            role = str(raw.get("role", "USER_REPLACE"))

            if role == "TEMPLATE_KEEP":
                t_idx = int(raw.get("template_segment_index", idx))
                ref_seg = seg_by_idx.get(t_idx)
                t_clip = ref_seg.get("template_clip") if ref_seg else None
                if not t_clip:
                    raise ValueError(f"No template_clip available for segment index {t_idx}")
                built_slots.append(
                    {
                        "index": idx,
                        "start_s": start_s,
                        "end_s": end_s,
                        "duration_s": dur_s,
                        "role": "TEMPLATE_KEEP",
                        "source_type": "template_clip",
                        "source_path": t_clip,
                        "source_start_s": 0.0,
                        "transition_in": str(raw.get("transition_in", "hard_cut")),
                        "motion": "none",
                        "framing": {"mode": "template_passthrough", "aspect_ratio_locked": True, "face_body_untouched": True, "safe_box": safe_margins["safe_box"], "crop": None},
                        "color_grade": dict(neutral_grade),
                    }
                )
                continue

            fname = Path(str(raw["media_filename"])).name
            item = items_by_name.get(fname)
            if not item:
                raise FileNotFoundError(f"Media file not found in inventory: {fname}")

            framing = compute_safe_framing(item, safe_margins)
            grade = dict(neutral_grade) if keep_original_color else {**neutral_grade, **(raw.get("color_grade") or {})}
            default_motion = "native_video" if item["type"] == "video" else "zoom_in_subtle"
            built_slots.append(
                {
                    "index": idx,
                    "start_s": start_s,
                    "end_s": end_s,
                    "duration_s": dur_s,
                    "role": "USER_REPLACE",
                    "source_type": item["type"],
                    "source_path": item["path"],
                    "source_start_s": round(max(0.0, float(raw.get("source_start_s", 0.0))), 3),
                    "transition_in": str(raw.get("transition_in", "hard_cut")),
                    "motion": str(raw.get("motion", default_motion)),
                    "speed": max(0.5, min(2.0, round(float(raw.get("speed", 1.0)), 2))),
                    "framing": framing,
                    "color_grade": grade,
                }
            )

        keys = ["exact_plan", "aesthetic_pro_plan"] if variant == "both" else [f"{variant}_plan"]
        for k in keys:
            plan[k]["slots"] = built_slots
            if captions is not None:
                plan[k]["captions"] = captions

        plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
        return {"ok": True, "session_id": session_id, "variant": variant, "slot_count": len(built_slots)}
    except Exception as exc:
        print(f"[set_custom_timeline] ERROR: {exc}", file=sys.stderr, flush=True)
        return {"ok": False, "error": str(exc)}


async def _render_worker(job_id: str, sdir: Path, variant: str) -> None:
    ACTIVE_TASKS.add(job_id)
    job = _load_job(job_id) or {"job_id": job_id, "session_id": sdir.name, "downloads": {}}
    job["status"] = "running"
    _save_job(sdir, job)
    try:
        async with RENDER_SEMAPHORE:
            out = await asyncio.wait_for(
                _run_script(
                    "render_reel.py",
                    [
                        "--plan",
                        str(sdir / "work" / "edit_plan.json"),
                        "--out-dir",
                        str(sdir / "output"),
                        "--variant",
                        variant,
                    ],
                    cwd=REPO_ROOT,
                ),
                timeout=900.0,
            )
        sid = sdir.name
        downloads = {}
        for fname in ("reel-exact.mp4", "reel-aesthetic-pro.mp4"):
            if (sdir / "output" / fname).exists():
                downloads[fname] = f"{PUBLIC_BASE_URL}/download/{sid}/{fname}"
        job["status"] = "done"
        job["log"] = out
        job["downloads"] = downloads
        _save_job(sdir, job)
    except Exception as exc:
        print(f"[_render_worker] ERROR: {exc}", file=sys.stderr, flush=True)
        job["status"] = "error"
        job["error"] = str(exc) if str(exc) else "Render timed out or failed."
        _save_job(sdir, job)
    finally:
        ACTIVE_TASKS.discard(job_id)


@mcp.tool()
async def start_render(session_id: str, variant: str = "exact") -> dict[str, Any]:
    """Start background rendering of 'exact' (recommended first), 'aesthetic_pro' (after exact passes critique), or 'both' (returns job_id)."""
    try:
        if variant not in ("both", "exact", "aesthetic_pro"):
            raise ValueError("variant must be one of: both, exact, aesthetic_pro")
        sdir = _session_dir(session_id)
        if not (sdir / "work" / "edit_plan.json").exists():
            raise FileNotFoundError("edit_plan.json not found; run plan_edit first.")
        job_id = uuid.uuid4().hex[:10]
        job = {"ok": True, "job_id": job_id, "session_id": session_id, "status": "queued", "downloads": {}}
        ACTIVE_TASKS.add(job_id)
        _save_job(sdir, job)
        asyncio.create_task(_render_worker(job_id, sdir, variant))
        return {"ok": True, "job_id": job_id, "session_id": session_id, "status": "queued"}
    except Exception as exc:
        print(f"[start_render] ERROR: {exc}", file=sys.stderr, flush=True)
        return {"ok": False, "error": str(exc)}


@mcp.tool()
def get_job_status(job_id: str) -> dict[str, Any]:
    """Poll render job status and retrieve clean MP4 download links once done."""
    job = _load_job(job_id)
    if not job:
        return {"ok": False, "status": "unknown", "error": f"Job {job_id} not found (server may have restarted)."}
    if job.get("status") in ("queued", "running") and job_id not in ACTIVE_TASKS:
        job["ok"] = False
        job["status"] = "error"
        job["error"] = "Render worker was interrupted by server restart (likely 512MB RAM OOM on free tier). Retry with variant='exact' first."
        sdir = DATA_DIR / str(job.get("session_id", ""))
        if sdir.exists():
            _save_job(sdir, job)
    return job


@mcp.tool()
async def compare_reels(session_id: str, candidate: str = "exact") -> list[TextContent | ImageContent]:
    """Compare rendered reel side-by-side against reference reel and return comparison_strip.jpg for visual review."""
    try:
        sdir = _session_dir(session_id)
        ref_video = _find_reference_video(sdir)
        cand_name = "reel-exact.mp4" if candidate == "exact" else "reel-aesthetic-pro.mp4"
        cand_path = sdir / "output" / cand_name
        if not cand_path.exists():
            raise FileNotFoundError(f"Rendered reel not found: {cand_name}")
        report_path = sdir / "work" / "critique_report.json"
        strip_path = sdir / "output" / "comparison_strip.jpg"
        await _run_script(
            "compare_reels.py",
            [
                "--reference",
                str(ref_video),
                "--candidate",
                str(cand_path),
                "--blueprint",
                str(sdir / "work" / "reference_blueprint.json"),
                "--out-report",
                str(report_path),
                "--out-strip",
                str(strip_path),
            ],
            cwd=REPO_ROOT,
        )
        report = json.loads(report_path.read_text(encoding="utf-8"))
        report["ok"] = True
        report["comparison_strip_url"] = f"{PUBLIC_BASE_URL}/download/{session_id}/comparison_strip.jpg"
        content: list[TextContent | ImageContent] = [TextContent(type="text", text=json.dumps(report))]
        thumb = _image_to_mcp_thumb(strip_path, max_dim=900)
        if thumb:
            content.append(thumb)
        return content
    except Exception as exc:
        print(f"[compare_reels] ERROR: {exc}", file=sys.stderr, flush=True)
        return [TextContent(type="text", text=json.dumps({"ok": False, "error": str(exc)}))]


@mcp.tool()
async def build_template(session_id: str) -> dict[str, Any]:
    """
    Build a downloadable blank-slot template (template-guide.mp4 + template-pack.zip)
    from the uploaded reference reel ONLY (no user media required), keeping TEMPLATE_KEEP
    clips, exact song, and reference captions/text for VN Editor / CapCut / Canva.
    """
    try:
        sdir = _session_dir(session_id)
        ref_video = _find_reference_video(sdir)
        bp_path = sdir / "work" / "reference_blueprint.json"
        if not bp_path.exists():
            custom_audio = _find_custom_audio(sdir)
            cmd_args = ["--video", str(ref_video), "--out", str(bp_path)]
            if custom_audio:
                cmd_args.extend(["--audio", str(custom_audio)])
            await _run_script("analyze_reference.py", cmd_args, cwd=REPO_ROOT)

        out = await _run_script(
            "build_template.py",
            ["--blueprint", str(bp_path), "--out-dir", str(sdir / "output")],
            cwd=REPO_ROOT,
        )
        bp = json.loads(bp_path.read_text(encoding="utf-8"))
        keep_n = sum(1 for s in bp["segments"] if s["role"] == "TEMPLATE_KEEP")
        user_n = sum(1 for s in bp["segments"] if s["role"] == "USER_REPLACE")
        return {
            "ok": True,
            "log": out,
            "session_id": session_id,
            "slot_count": len(bp["segments"]),
            "template_keep_count": keep_n,
            "user_slot_count": user_n,
            "captions_present": bp["captions"]["present"],
            "downloads": {
                "template-guide.mp4": f"{PUBLIC_BASE_URL}/download/{session_id}/template-guide.mp4",
                "template-pack.zip": f"{PUBLIC_BASE_URL}/download/{session_id}/template-pack.zip",
            },
            "vn_editor_steps": [
                "1. Download template-guide.mp4 (or template-pack.zip for separate audio.mp3, captions.srt, and shot_sheet.txt).",
                "2. Open VN Editor -> New Project -> import template-guide.mp4.",
                "3. Tap Extract Audio on the clip so the song stays locked on the audio track.",
                "4. Split at each numbered SLOT card change and tap Replace to insert your own photo or video.",
                "5. (Optional) Import captions.srt from template-pack.zip into VN's Subtitle/Caption menu if you want editable text.",
            ],
        }
    except Exception as exc:
        print(f"[build_template] ERROR: {exc}", file=sys.stderr, flush=True)
        return {"ok": False, "error": str(exc)}


# ---------------- FastAPI + Auth + Mobile Upload UI ----------------


class BearerAuthMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        if MCP_AUTH_TOKEN and (request.url.path.startswith("/mcp") or request.url.path.startswith("/api/mcp")):
            auth = request.headers.get("authorization", "")
            if auth != f"Bearer {MCP_AUTH_TOKEN}":
                return JSONResponse({"error": "Unauthorized"}, status_code=401)
        return await call_next(request)


mcp_http_app = mcp.streamable_http_app(
    streamable_http_path="/mcp",
    transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    _cleanup_old_sessions()
    async with mcp.session_manager.run():
        yield


app = FastAPI(
    title="Reel Editor Skill — Cloud MCP & Upload API",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(BearerAuthMiddleware)


@app.get("/")
def root() -> dict[str, str]:
    return {"service": "reel-editor-mcp", "status": "ok", "mcp_endpoint": "/mcp"}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/sessions/{session_id}/status")
def session_status(session_id: str) -> dict[str, Any]:
    sdir = _session_dir(session_id)
    if not sdir.exists():
        raise HTTPException(status_code=404, detail="Session not found")

    jobs: list[dict[str, Any]] = []
    work_dir = sdir / "work"
    if work_dir.exists():
        for p in sorted(work_dir.glob("job_*.json"), key=lambda x: x.stat().st_mtime):
            try:
                j = json.loads(p.read_text(encoding="utf-8"))
                jid = j.get("job_id", "")
                if j.get("status") in ("queued", "running") and jid not in ACTIVE_TASKS:
                    j["status"] = "error"
                    j["error"] = "Render worker interrupted by server restart."
                jobs.append({"job_id": jid, "status": j.get("status"), "error": j.get("error")})
            except Exception:
                pass

    outputs: list[dict[str, str]] = []
    out_dir = sdir / "output"
    if out_dir.exists():
        for p in sorted(out_dir.iterdir()):
            if p.is_file() and p.name in ALLOWED_DOWNLOADS:
                outputs.append(
                    {
                        "name": p.name,
                        "url": f"/download/{session_id}/{p.name}",
                        "type": "video" if p.name.endswith(".mp4") else ("zip" if p.name.endswith(".zip") else "image"),
                    }
                )
    return {"session_id": session_id, "jobs": jobs, "outputs": outputs}


@app.get("/u/{session_id}", response_class=HTMLResponse)
def mobile_upload_page(session_id: str) -> str:
    sdir = _session_dir(session_id)
    if not sdir.exists():
        raise HTTPException(status_code=404, detail="Session not found")
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width,initial-scale=1"/>
  <title>Reel Editor Studio — {session_id}</title>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; background:#0d0f14; color:#f4f4f6; margin:0; padding:24px; }}
    .card {{ max-width:520px; margin:0 auto; background:#171a23; border-radius:16px; padding:24px; box-shadow:0 10px 30px rgba(0,0,0,.35); }}
    h1 {{ font-size:1.25rem; margin:0 0 8px; }}
    h2 {{ font-size:1rem; margin:22px 0 10px; }}
    p {{ color:#a7b0c0; font-size:.92rem; line-height:1.45; }}
    label {{ display:block; margin:16px 0 6px; font-weight:600; font-size:.9rem; }}
    input[type=file] {{ width:100%; padding:10px; background:#0f1219; border:1px dashed #3a4256; border-radius:10px; color:#d8deea; box-sizing:border-box; }}
    .btn {{ display:block; width:100%; margin-top:16px; padding:13px; border:0; border-radius:10px; background:#6366f1; color:#fff; font-weight:600; font-size:1rem; cursor:pointer; text-align:center; text-decoration:none; box-sizing:border-box; }}
    .btn.dl {{ background:#10b981; margin-top:8px; margin-bottom:18px; }}
    .badge {{ display:inline-block; padding:4px 10px; border-radius:999px; font-size:.8rem; font-weight:600; background:#232838; color:#93c5fd; margin-top:12px; }}
    .badge.done {{ background:#064e3b; color:#6ee7b7; }}
    .badge.error {{ background:#7f1d1d; color:#fca5a5; }}
    video, img.strip {{ width:100%; border-radius:12px; background:#000; margin-top:8px; }}
    #msg {{ margin-top:14px; font-size:.9rem; color:#93c5fd; }}
  </style>
</head>
<body>
  <div class="card">
    <h1>Upload Reference Reel &amp; Your Media</h1>
    <p>Session <code>{session_id}</code>. Upload 1 reference reel and your photos/videos, then tell Claude <b>"Uploaded"</b>. Keep this page open — your reels will appear &amp; play live here as soon as they finish!</p>
    <form id="f">
      <label>1. Reference Reel (.mp4 / .mov)</label>
      <input type="file" name="reference" accept="video/*"/>
      <label>2. Custom Audio Track — optional (.mp3 / .m4a / .wav)</label>
      <input type="file" name="audio" accept="audio/*"/>
      <label>3. Your Photos &amp; Videos (multiple)</label>
      <input type="file" name="media" accept="image/*,video/*" multiple/>
      <label>4. Editing Style Notes — optional (e.g. "warm golden mood, keep original colors")</label>
      <input type="text" name="prompt" placeholder="Optional mood, pacing, or transition instructions" style="width:100%;padding:10px;background:#0f1219;border:1px solid #3a4256;border-radius:10px;color:#d8deea;box-sizing:border-box;"/>
      <button class="btn" type="submit">Upload to Session</button>
    </form>
    <div id="msg"></div>
    <div id="live-status"></div>
    <div id="live-outputs"></div>
  </div>
  <script>
    const sid = '{session_id}';
    let lastKey = '';
    document.getElementById('f').addEventListener('submit', async (e) => {{
      e.preventDefault();
      const msg = document.getElementById('msg');
      msg.textContent = 'Uploading... please wait';
      const res = await fetch(`/api/sessions/${{sid}}/upload`, {{ method:'POST', body: new FormData(e.target) }});
      const data = await res.json();
      msg.textContent = res.ok ? 'Uploaded! Tell Claude "Uploaded" to start editing.' : 'Error: ' + (data.detail || res.status);
      pollStatus();
    }});

    async function pollStatus() {{
      try {{
        const res = await fetch(`/api/sessions/${{sid}}/status`);
        if (!res.ok) return;
        const data = await res.json();
        const stDiv = document.getElementById('live-status');
        const latest = data.jobs && data.jobs.length ? data.jobs[data.jobs.length - 1] : null;
        if (latest) {{
          const cls = latest.status === 'done' ? 'done' : (latest.status === 'error' ? 'error' : '');
          stDiv.innerHTML = `<span class="badge ${{cls}}">Render: ${{latest.status}}${{latest.error ? ' — ' + latest.error : ''}}</span>`;
        }}
        const outKey = JSON.stringify(data.outputs || []);
        if (outKey !== lastKey) {{
          lastKey = outKey;
          const outDiv = document.getElementById('live-outputs');
          if (!data.outputs || !data.outputs.length) {{ outDiv.innerHTML = ''; return; }}
          let html = '<h2>Live Preview &amp; Downloads</h2>';
          for (const item of data.outputs) {{
            if (item.type === 'video') {{
              html += `<div><div style="font-size:.88rem;color:#cbd5e1;margin-top:8px;">${{item.name}}</div><video controls playsinline preload="metadata" src="${{item.url}}"></video><a class="btn dl" href="${{item.url}}" download="${{item.name}}">Download ${{item.name}}</a></div>`;
            }} else if (item.type === 'zip') {{
              html += `<div><div style="font-size:.88rem;color:#cbd5e1;margin-top:8px;">${{item.name}}</div><a class="btn dl" href="${{item.url}}" download="${{item.name}}">Download ${{item.name}}</a></div>`;
            }} else {{
              html += `<div><div style="font-size:.88rem;color:#cbd5e1;margin-top:8px;">${{item.name}}</div><img class="strip" src="${{item.url}}" alt="${{item.name}}"/><a class="btn dl" href="${{item.url}}" download="${{item.name}}">Download ${{item.name}}</a></div>`;
            }}
          }}
          outDiv.innerHTML = html;
        }}
      }} catch (_) {{}}
    }}
    pollStatus();
    setInterval(pollStatus, 3000);
  </script>
</body>
</html>"""


@app.post("/api/sessions/{session_id}/upload")
async def upload_session_files(
    session_id: str,
    reference: UploadFile | None = File(default=None),
    audio: UploadFile | None = File(default=None),
    media: list[UploadFile] = File(default=[]),
    prompt: str = Form(default=""),
) -> dict[str, Any]:
    sdir = _session_dir(session_id)
    if not sdir.exists():
        raise HTTPException(status_code=404, detail="Session not found")

    saved_ref = None
    if reference and reference.filename:
        ext = Path(reference.filename).suffix.lower()
        if ext not in VIDEO_EXTS:
            raise HTTPException(status_code=400, detail=f"Unsupported reference extension: {ext}")
        dest = sdir / "input" / "reference" / f"reference{ext}"
        with dest.open("wb") as out:
            shutil.copyfileobj(reference.file, out)
        saved_ref = dest.name

    saved_audio = None
    if audio and audio.filename:
        ext = Path(audio.filename).suffix.lower()
        if ext not in AUDIO_EXTS:
            raise HTTPException(status_code=400, detail=f"Unsupported audio extension: {ext}")
        (sdir / "input" / "audio").mkdir(parents=True, exist_ok=True)
        dest = sdir / "input" / "audio" / f"custom_audio{ext}"
        with dest.open("wb") as out:
            shutil.copyfileobj(audio.file, out)
        saved_audio = dest.name

    saved_media: list[str] = []
    for item in media:
        if not item.filename:
            continue
        ext = Path(item.filename).suffix.lower()
        if ext not in VIDEO_EXTS | IMAGE_EXTS:
            raise HTTPException(status_code=400, detail=f"Unsupported media extension: {ext}")
        clean_name = Path(item.filename).name
        dest = sdir / "input" / "media" / clean_name
        with dest.open("wb") as out:
            shutil.copyfileobj(item.file, out)
        saved_media.append(clean_name)

    if prompt.strip():
        (sdir / "input" / "prompt.txt").write_text(prompt.strip(), encoding="utf-8")

    return {
        "session_id": session_id,
        "reference": saved_ref,
        "audio": saved_audio,
        "media_uploaded": saved_media,
        "prompt_saved": bool(prompt.strip()),
    }


@app.get("/download/{session_id}/{filename}")
def download_output(session_id: str, filename: str):
    if filename not in ALLOWED_DOWNLOADS:
        raise HTTPException(status_code=404, detail="File not available")
    sdir = _session_dir(session_id)
    target = (sdir / "output" / filename).resolve()
    if not target.exists():
        raise HTTPException(status_code=404, detail="File not generated yet")
    media_type = (
        "video/mp4"
        if filename.endswith(".mp4")
        else ("application/zip" if filename.endswith(".zip") else "image/jpeg")
    )
    return FileResponse(str(target), media_type=media_type, filename=filename)


# Mount MCP at root after FastAPI routes so POST /mcp works without 307 trailing-slash redirects
app.mount("/", mcp_http_app)
