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
ALLOWED_DOWNLOADS = {"reel-exact.mp4", "reel-aesthetic-pro.mp4", "comparison_strip.jpg"}

RENDER_SEMAPHORE = asyncio.Semaphore(MAX_RENDER_CONCURRENCY)
JOBS: dict[str, dict[str, Any]] = {}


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


# ---------------- MCP Server ----------------

mcp = MCPServer("reel-editor")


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
            "segments": [
                {
                    "index": s["index"],
                    "start_s": s["start_s"],
                    "end_s": s["end_s"],
                    "duration_s": s["duration_s"],
                    "role": s["role"],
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
async def analyze_media(session_id: str) -> list[TextContent | ImageContent]:
    """Analyze uploaded user photos and videos and return thumbnails so you can visually pick the best shot per slot."""
    try:
        sdir = _session_dir(session_id)
        media_dir = sdir / "input" / "media"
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
async def plan_edit(session_id: str, user_prompt: str = "") -> dict[str, Any]:
    """Create both exact_plan and aesthetic_pro_plan mapping user media into reference slots, honoring user_prompt."""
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
                    "role": s["role"],
                    "source_file": Path(s["source_path"]).name,
                    "framing_mode": s["framing"]["mode"],
                    "transition_in": s["transition_in"],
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
    slot_index: int,
    variant: str = "both",
    brightness_delta: float | None = None,
    media_filename: str | None = None,
) -> dict[str, Any]:
    """Adjust a specific slot's brightness or swap its assigned user media file before re-rendering."""
    try:
        sdir = _session_dir(session_id)
        plan_path = sdir / "work" / "edit_plan.json"
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        keys = ["exact_plan", "aesthetic_pro_plan"] if variant == "both" else [f"{variant}_plan"]
        updated = 0
        for k in keys:
            for slot in plan[k]["slots"]:
                if int(slot["index"]) != int(slot_index):
                    continue
                if brightness_delta is not None:
                    slot["color_grade"]["brightness_delta"] = round(max(-0.25, min(0.25, float(brightness_delta))), 3)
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


async def _render_worker(job_id: str, sdir: Path, variant: str) -> None:
    job = _load_job(job_id) or {"job_id": job_id, "session_id": sdir.name, "downloads": {}}
    job["status"] = "running"
    _save_job(sdir, job)
    try:
        async with RENDER_SEMAPHORE:
            out = await _run_script(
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
        job["error"] = str(exc)
        _save_job(sdir, job)


@mcp.tool()
async def start_render(session_id: str, variant: str = "both") -> dict[str, Any]:
    """Start background rendering of reel-exact.mp4 and/or reel-aesthetic-pro.mp4 (returns job_id)."""
    try:
        if variant not in ("both", "exact", "aesthetic_pro"):
            raise ValueError("variant must be one of: both, exact, aesthetic_pro")
        sdir = _session_dir(session_id)
        if not (sdir / "work" / "edit_plan.json").exists():
            raise FileNotFoundError("edit_plan.json not found; run plan_edit first.")
        job_id = uuid.uuid4().hex[:10]
        job = {"ok": True, "job_id": job_id, "session_id": session_id, "status": "queued", "downloads": {}}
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


@app.get("/u/{session_id}", response_class=HTMLResponse)
def mobile_upload_page(session_id: str) -> str:
    sdir = _session_dir(session_id)
    if not sdir.exists():
        raise HTTPException(status_code=404, detail="Session not found")
    outputs = [p.name for p in sorted((sdir / "output").iterdir()) if p.is_file() and p.name in ALLOWED_DOWNLOADS]
    dl_html = "".join(
        f'<a class="btn dl" href="/download/{session_id}/{name}" download>{name}</a>' for name in outputs
    )
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width,initial-scale=1"/>
  <title>Reel Editor Upload — {session_id}</title>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; background:#0d0f14; color:#f4f4f6; margin:0; padding:24px; }}
    .card {{ max-width:520px; margin:0 auto; background:#171a23; border-radius:16px; padding:24px; box-shadow:0 10px 30px rgba(0,0,0,.35); }}
    h1 {{ font-size:1.25rem; margin:0 0 8px; }}
    p {{ color:#a7b0c0; font-size:.92rem; line-height:1.45; }}
    label {{ display:block; margin:16px 0 6px; font-weight:600; font-size:.9rem; }}
    input[type=file] {{ width:100%; padding:10px; background:#0f1219; border:1px dashed #3a4256; border-radius:10px; color:#d8deea; }}
    .btn {{ display:block; width:100%; margin-top:18px; padding:13px; border:0; border-radius:10px; background:#6366f1; color:#fff; font-weight:600; font-size:1rem; cursor:pointer; text-align:center; text-decoration:none; box-sizing:border-box; }}
    .btn.dl {{ background:#10b981; margin-top:10px; }}
    #msg {{ margin-top:14px; font-size:.9rem; color:#93c5fd; }}
  </style>
</head>
<body>
  <div class="card">
    <h1>Upload Reference Reel &amp; Your Media</h1>
    <p>Session <code>{session_id}</code>. Upload 1 reference reel and your photos/videos, then tell your AI assistant <b>"Uploaded"</b>.</p>
    <form id="f">
      <label>1. Reference Reel (.mp4 / .mov)</label>
      <input type="file" name="reference" accept="video/*"/>
      <label>2. Custom Audio Track — optional (.mp3 / .m4a / .wav)</label>
      <input type="file" name="audio" accept="audio/*"/>
      <label>3. Your Photos &amp; Videos (multiple)</label>
      <input type="file" name="media" accept="image/*,video/*" multiple/>
      <label>4. Editing Style Notes — optional (e.g. "warm golden mood, smooth crossfade")</label>
      <input type="text" name="prompt" placeholder="Optional mood, pacing, or transition instructions" style="width:100%;padding:10px;background:#0f1219;border:1px solid #3a4256;border-radius:10px;color:#d8deea;box-sizing:border-box;"/>
      <button class="btn" type="submit">Upload to Session</button>
    </form>
    <div id="msg"></div>
    {f'<h2 style="font-size:1rem;margin-top:24px;">Ready Downloads</h2>{dl_html}' if dl_html else ''}
  </div>
  <script>
    document.getElementById('f').addEventListener('submit', async (e) => {{
      e.preventDefault();
      const msg = document.getElementById('msg');
      msg.textContent = 'Uploading... please wait';
      const res = await fetch('/api/sessions/{session_id}/upload', {{ method:'POST', body: new FormData(e.target) }});
      const data = await res.json();
      msg.textContent = res.ok ? 'Uploaded! ' + JSON.stringify(data) : 'Error: ' + (data.detail || res.status);
    }});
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
    media_type = "video/mp4" if filename.endswith(".mp4") else "image/jpeg"
    return FileResponse(str(target), media_type=media_type, filename=filename)


# Mount MCP at root after FastAPI routes so POST /mcp works without 307 trailing-slash redirects
app.mount("/", mcp_http_app)
