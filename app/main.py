import uuid
import os
import re
import time
import textwrap
import subprocess
import tempfile
import shutil
from fastapi import FastAPI, BackgroundTasks, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app.logger import log

# ── Directories ───────────────────────────────────────────────────────────────
VIDEO_DIR    = os.getenv("VIDEO_OUTPUT_DIR", "./videos")
AUDIO_DIR    = os.getenv("AUDIO_OUTPUT_DIR", "./audio")
DOWNLOAD_DIR = os.getenv("DOWNLOAD_DIR", "./downloads")
LOG_DIR      = os.getenv("LOG_DIR", "./logs")

for d in [VIDEO_DIR, AUDIO_DIR, DOWNLOAD_DIR, LOG_DIR]:
    os.makedirs(d, exist_ok=True)

log.info("ScriptEngine API starting up")
log.debug(f"Dirs → VIDEO={VIDEO_DIR}  AUDIO={AUDIO_DIR}  LOGS={LOG_DIR}")

# ── In-memory job store ───────────────────────────────────────────────────────
jobs: dict = {}

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(title="ScriptEngine API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request/Response trace middleware ─────────────────────────────────────────
@app.middleware("http")
async def trace_requests(request: Request, call_next):
    start = time.perf_counter()
    rid   = uuid.uuid4().hex[:8]
    log.debug(f"[{rid}] → {request.method} {request.url.path} | client={request.client.host}")
    response = await call_next(request)
    elapsed = (time.perf_counter() - start) * 1000
    log.debug(f"[{rid}] ← {response.status_code} | {elapsed:.1f}ms")
    if response.status_code >= 400:
        log.warning(f"[{rid}] HTTP {response.status_code} on {request.method} {request.url.path}")
    return response


# ── Health ────────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    log.debug("Health check called")
    return {"status": "healthy", "version": "1.0.0"}


# ── Request Models ────────────────────────────────────────────────────────────
class TTSRequest(BaseModel):
    script: str
    voice: str = "tts_models/en/ljspeech/tacotron2-DDC"
    format: str = "wav"
    rate: float = 1.0
    pitch: float = 1.0

class VideoRequest(BaseModel):
    script: str
    voice: str = "tts_models/en/ljspeech/tacotron2-DDC"
    resolution: str = "1920x1080"
    fps: int = 30
    animation_style: str = "motion-graphics"
    color_style: str = "Vibrant"
    subtitles_enabled: bool = True


# ── Scene colour palettes (bg_rgb, accent_rgb) ────────────────────────────────
PALETTES = [
    ((13,  27,  42),  (0,   191, 255)),   # deep navy   / cyan
    ((26,  10,  46),  (218, 112, 214)),   # dark violet / orchid
    ((11,  61,  11),  (127, 255,   0)),   # dark green  / chartreuse
    ((45,  10,  10),  (255,  99,  71)),   # dark red    / tomato
    ((26,  26,   0),  (255, 215,   0)),   # dark gold   / gold
    ((0,   23,  42),  (64,  224, 208)),   # midnight    / turquoise
    ((31,  10,  54),  (255, 105, 180)),   # dark plum   / hot pink
    ((10,  31,  42),  (0,   250, 154)),   # dark teal   / spring green
    ((20,  10,  30),  (255, 165,   0)),   # deep purple / orange
    ((5,   30,  30),  (0,   255, 200)),   # dark sea    / aquamarine
]

FONT_DIR = "/usr/share/fonts/truetype/dejavu"


# ── Helpers ───────────────────────────────────────────────────────────────────
def clean_script_for_tts(script: str) -> str:
    """Strip [ANIMATION:...] tags and [0:00] timestamps — keep only narration."""
    text = re.sub(r'\[ANIMATION:[^\]]*\]', '', script, flags=re.IGNORECASE)
    text = re.sub(r'\[ANIM:[^\]]*\]',      '', text,   flags=re.IGNORECASE)
    text = re.sub(r'\[\d+:\d+\]',          '', text)
    cleaned = ' '.join(text.split()).strip()
    log.debug(f"Script cleaned: {len(script)} → {len(cleaned)} chars")
    return cleaned


def parse_scenes(script: str) -> list:
    """
    Parse [MM:SS] timestamps into scene objects.
    Also extracts [ANIMATION:...] description as visual hint.
    Returns: [{ start, end, heading, body, animation_hint }]
    """
    pattern = re.compile(r'\[(\d+):(\d+)\](.*?)(?=\[\d+:\d+\]|$)', re.DOTALL)
    scenes = []
    for m in pattern.finditer(script):
        start = int(m.group(1)) * 60 + int(m.group(2))
        raw   = m.group(3)

        # Extract animation hint BEFORE stripping
        anim_match = re.search(r'\[ANIMATION:([^\]]+)\]', raw, re.IGNORECASE)
        anim_hint  = anim_match.group(1).strip() if anim_match else ""

        # Strip animation hooks
        raw = re.sub(r'\[ANIMATION:[^\]]*\]', '', raw, flags=re.IGNORECASE)
        raw = re.sub(r'\[ANIM:[^\]]*\]',      '', raw, flags=re.IGNORECASE)
        text = ' '.join(raw.split()).strip()
        if not text:
            continue

        # First ALL-CAPS word group before colon/dash = heading
        heading_match = re.match(r'^([A-Z][A-Z0-9\s]{0,35}?)(?=[:.\-–]|\s{2}|$)', text)
        heading = heading_match.group(1).strip() if heading_match else ""
        body    = text[len(heading):].lstrip(":– ").strip()

        scenes.append({
            "start":          start,
            "end":            None,
            "heading":        heading,
            "body":           body,
            "animation_hint": anim_hint,
        })

    # Fill end times
    for i in range(len(scenes) - 1):
        scenes[i]["end"] = scenes[i + 1]["start"]

    log.debug(f"Parsed {len(scenes)} scenes")
    return scenes


def get_audio_duration(audio_path: str) -> float:
    """Return duration in seconds via ffprobe."""
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", audio_path],
        capture_output=True, text=True,
    )
    try:
        return float(result.stdout.strip())
    except ValueError:
        return 0.0


# ── PIL Scene Frame Renderer ──────────────────────────────────────────────────
def _load_fonts(scale: float):
    from PIL import ImageFont
    def ttf(name, size):
        try:
            return ImageFont.truetype(os.path.join(FONT_DIR, name), size)
        except Exception:
            return ImageFont.load_default()

    return {
        "heading": ttf("DejaVuSans-Bold.ttf",    int(72 * scale)),
        "body":    ttf("DejaVuSans.ttf",           int(38 * scale)),
        "hint":    ttf("DejaVuSans-Oblique.ttf",   int(28 * scale)),
        "badge":   ttf("DejaVuSans-Bold.ttf",      int(26 * scale)),
        "counter": ttf("DejaVuSans.ttf",            int(22 * scale)),
    }


def _text_x(draw, text: str, font, img_w: int) -> int:
    """Return x to horizontally centre text."""
    bb = draw.textbbox((0, 0), text, font=font)
    return max(0, (img_w - (bb[2] - bb[0])) // 2)


def render_scene_png(scene: dict, w: int, h: int,
                     palette_idx: int, scene_num: int, total: int,
                     out_path: str) -> str:
    """Render one rich scene frame as a PNG using PIL."""
    from PIL import Image, ImageDraw

    bg, acc = PALETTES[palette_idx % len(PALETTES)]
    scale   = w / 1920.0

    # ── Gradient background ───────────────────────────────────────────────────
    img  = Image.new("RGB", (w, h))
    draw = ImageDraw.Draw(img)
    for y in range(h):
        t = y / h
        r = int(bg[0] + (acc[0] - bg[0]) * t * 0.18)
        g = int(bg[1] + (acc[1] - bg[1]) * t * 0.18)
        b = int(bg[2] + (acc[2] - bg[2]) * t * 0.18)
        draw.line([(0, y), (w - 1, y)],
                  fill=(max(0,min(255,r)), max(0,min(255,g)), max(0,min(255,b))))

    fonts = _load_fonts(scale)

    # ── Decorative dot grid (top-right) ───────────────────────────────────────
    dot_sp = int(30 * scale)
    for dx in range(0, int(200 * scale), dot_sp):
        for dy in range(0, int(160 * scale), dot_sp):
            cx = w - int(240 * scale) + dx
            cy = int(60 * scale) + dy
            r2 = max(2, int(3 * scale))
            draw.ellipse([cx - r2, cy - r2, cx + r2, cy + r2],
                         fill=(*acc, 60) if False else acc)

    # ── Large faint circle (bottom-left) ──────────────────────────────────────
    cr = int(280 * scale)
    draw.ellipse([-cr // 2, h - cr, cr, h + cr // 2],
                 outline=(*acc,) if False else acc,
                 width=max(2, int(3 * scale)))

    # ── Top accent bar ────────────────────────────────────────────────────────
    bar_h = max(8, int(10 * scale))
    draw.rectangle([0, 0, w, bar_h], fill=acc)

    # ── Scene counter badge ───────────────────────────────────────────────────
    counter = f"SCENE {scene_num} / {total}"
    draw.text((int(40 * scale), int(22 * scale)),
              counter, fill=acc, font=fonts["counter"])

    # ── Timestamp (top-right) ─────────────────────────────────────────────────
    mins, secs = divmod(scene["start"], 60)
    ts   = f"[{mins}:{secs:02d}]"
    ts_bb = draw.textbbox((0, 0), ts, font=fonts["badge"])
    draw.text((w - (ts_bb[2] - ts_bb[0]) - int(40 * scale), int(22 * scale)),
              ts, fill=acc, font=fonts["badge"])

    # ── Heading ───────────────────────────────────────────────────────────────
    heading = (scene.get("heading") or "").upper()[:50]
    if heading:
        hy = int(h * 0.17)
        hx = _text_x(draw, heading, fonts["heading"], w)
        # drop shadow
        draw.text((hx + int(3 * scale), hy + int(3 * scale)),
                  heading, fill=(0, 0, 0), font=fonts["heading"])
        draw.text((hx, hy), heading, fill=acc, font=fonts["heading"])

    # ── Divider line ──────────────────────────────────────────────────────────
    div_y   = int(h * 0.35)
    div_pad = int(w * 0.08)
    draw.rectangle([div_pad, div_y, w - div_pad, div_y + max(2, int(3 * scale))],
                   fill=tuple(max(0, min(255, c - 60)) for c in acc))

    # ── Body text ─────────────────────────────────────────────────────────────
    body = scene.get("body", "")
    if body:
        chars_per_line = max(30, int(62 / scale))
        lines  = textwrap.wrap(body, width=chars_per_line)[:6]
        line_h = int(52 * scale)
        y0     = int(h * 0.42)
        for i, line in enumerate(lines):
            lx = _text_x(draw, line, fonts["body"], w)
            draw.text((lx, y0 + i * line_h),
                      line, fill=(215, 220, 235), font=fonts["body"])

    # ── Animation hint (bottom panel) ────────────────────────────────────────
    hint = scene.get("animation_hint", "")
    if hint:
        hint_txt = f"✦ {hint[:95]}{'…' if len(hint) > 95 else ''}"
        hint_bb  = draw.textbbox((0, 0), hint_txt, font=fonts["hint"])
        hint_w   = hint_bb[2] - hint_bb[0]
        hint_h2  = hint_bb[3] - hint_bb[1]
        box_pad  = int(14 * scale)
        box_y    = h - int(72 * scale) - hint_h2
        box_x    = (w - hint_w) // 2 - box_pad

        # semi-transparent background pill — draw as darker rectangle
        draw.rounded_rectangle(
            [box_x, box_y - box_pad // 2,
             box_x + hint_w + box_pad * 2, box_y + hint_h2 + box_pad],
            radius=int(8 * scale),
            fill=tuple(max(0, c - 10) for c in bg),
        )
        draw.text((_text_x(draw, hint_txt, fonts["hint"], w), box_y),
                  hint_txt, fill=acc, font=fonts["hint"])

    # ── Progress bar (bottom) ─────────────────────────────────────────────────
    prog_w = max(1, int(w * scene_num / total))
    draw.rectangle([0, h - bar_h, w, h], fill=bg)
    draw.rectangle([0, h - bar_h, prog_w, h], fill=acc)

    img.save(out_path, "PNG")
    log.debug(f"Rendered scene {scene_num}/{total} → {out_path}")
    return out_path


# ── Video Assembly ────────────────────────────────────────────────────────────
def assemble_video(scene_pngs: list, durations: list, audio_path: str,
                   video_path: str, w: int, h: int, fps: int,
                   job_id: str) -> None:
    """
    Combine per-scene PNGs with xfade transitions and TTS audio into MP4.
    scene_pngs  — list of PNG file paths (one per scene)
    durations   — list of float seconds per scene
    """
    n = len(scene_pngs)
    if n == 0:
        raise RuntimeError("No scenes to assemble")

    FADE = 0.4   # crossfade duration in seconds

    # ── Build filter_complex ──────────────────────────────────────────────────
    # Each input: -loop 1 -t <duration> -i scene.png
    inputs = []
    for png, dur in zip(scene_pngs, durations):
        inputs += ["-loop", "1", "-t", str(max(dur, FADE + 0.1)), "-i", png]

    fc_parts = []
    # Scale + fps each input
    for i in range(n):
        fc_parts.append(f"[{i}:v]scale={w}:{h}:force_original_aspect_ratio=decrease,"
                        f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={fps}[v{i}]")

    if n == 1:
        # Single scene — no xfade needed
        fc_parts.append(f"[v0]null[vout]")
    else:
        # Chain xfade filters
        offset = durations[0] - FADE
        fc_parts.append(
            f"[v0][v1]xfade=transition=fade:duration={FADE}:offset={offset:.3f}[x0]"
        )
        for i in range(2, n):
            offset += durations[i - 1] - FADE
            prev   = f"x{i - 2}"
            curr   = f"x{i - 1}"
            fc_parts.append(
                f"[{prev}][v{i}]xfade=transition=fade:duration={FADE}:offset={offset:.3f}[{curr}]"
            )
        fc_parts.append(f"[x{n - 2}]null[vout]")

    filter_complex = "; ".join(fc_parts)

    cmd = (
        ["ffmpeg", "-y"]
        + inputs
        + ["-i", audio_path]
        + ["-filter_complex", filter_complex]
        + ["-map", "[vout]", "-map", f"{n}:a"]
        + ["-c:v", "libx264", "-preset", "fast",
           "-c:a", "aac", "-pix_fmt", "yuv420p",
           "-shortest", video_path]
    )

    log.debug(f"[{job_id}] ffmpeg cmd (first 300 chars): {' '.join(cmd)[:300]}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        log.error(f"[{job_id}] ffmpeg failed:\n{result.stderr[-1000:]}")
        raise RuntimeError(f"ffmpeg error: {result.stderr[-500:]}")


def generate_tts_audio(text: str, out_path: str, job_id: str) -> None:
    log.info(f"[{job_id}] TTS start — {len(text)} chars → {out_path}")
    t0 = time.perf_counter()
    from TTS.api import TTS
    tts = TTS("tts_models/en/ljspeech/tacotron2-DDC", progress_bar=False)
    tts.tts_to_file(text=text, file_path=out_path)
    elapsed = time.perf_counter() - t0
    size = os.path.getsize(out_path) if os.path.exists(out_path) else 0
    log.info(f"[{job_id}] TTS done — {elapsed:.1f}s | {size / 1024:.1f} KB")


def build_video(audio_path: str, video_path: str, script: str,
                resolution: str, fps: int, subtitles_enabled: bool,
                job_id: str) -> None:
    log.info(f"[{job_id}] Video build start — {resolution} @ {fps}fps")
    t0 = time.perf_counter()

    w, h = (int(x) for x in resolution.split("x"))
    audio_duration = get_audio_duration(audio_path)
    log.info(f"[{job_id}] Audio duration: {audio_duration:.1f}s")

    scenes = parse_scenes(script) if subtitles_enabled else []

    # Fallback: treat whole script as single scene if no timestamps
    if not scenes:
        cleaned = clean_script_for_tts(script)
        scenes = [{
            "start": 0, "end": audio_duration,
            "heading": "SCRIPT", "body": cleaned[:300],
            "animation_hint": "",
        }]

    # Fill last scene's end time
    if scenes[-1]["end"] is None or scenes[-1]["end"] <= scenes[-1]["start"]:
        scenes[-1]["end"] = audio_duration

    # Calculate per-scene durations
    durations = []
    for s in scenes:
        d = (s["end"] or audio_duration) - s["start"]
        durations.append(max(d, 1.0))

    tmp_dir = tempfile.mkdtemp(prefix=f"se_{job_id}_")
    log.debug(f"[{job_id}] Temp frames dir: {tmp_dir}")
    try:
        # Render scene PNGs
        scene_pngs = []
        for i, scene in enumerate(scenes):
            png_path = os.path.join(tmp_dir, f"scene_{i:03d}.png")
            render_scene_png(
                scene=scene, w=w, h=h,
                palette_idx=i,
                scene_num=i + 1, total=len(scenes),
                out_path=png_path,
            )
            scene_pngs.append(png_path)

        log.info(f"[{job_id}] Rendered {len(scene_pngs)} scene frames")

        # Assemble video
        assemble_video(scene_pngs, durations, audio_path,
                       video_path, w, h, fps, job_id)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    elapsed = time.perf_counter() - t0
    size    = os.path.getsize(video_path) if os.path.exists(video_path) else 0
    log.info(f"[{job_id}] Video done — {elapsed:.1f}s | {size / 1024:.0f} KB → {video_path}")


# ── TTS Route ─────────────────────────────────────────────────────────────────
@app.post("/api/v1/tts/generate")
def tts_generate(req: TTSRequest, bg: BackgroundTasks):
    job_id    = "job_" + uuid.uuid4().hex[:8]
    file_name = f"tts_{job_id}.wav"
    out_path  = os.path.join(AUDIO_DIR, file_name)
    jobs[job_id] = {"status": "processing"}

    log.info(f"[{job_id}] TTS job accepted | voice={req.voice} format={req.format}")
    log.debug(f"[{job_id}] Script preview: '{req.script[:80]}'")

    def run():
        try:
            cleaned = clean_script_for_tts(req.script)
            generate_tts_audio(cleaned, out_path, job_id)
            jobs[job_id] = {"status": "completed", "file": out_path,
                            "download_url": f"http://localhost:8000/stream/{file_name}"}
            log.info(f"[{job_id}] TTS job completed ✓")
        except Exception as e:
            jobs[job_id] = {"status": "failed", "error": str(e)}
            log.error(f"[{job_id}] TTS job failed: {e}")

    bg.add_task(run)
    return {
        "status":       "success",
        "job_id":       job_id,
        "audio_path":   out_path,
        "audio_url":    f"/stream/{file_name}",
        "download_url": f"http://localhost:8000/stream/{file_name}",
        "format":       "wav",
        "voice":        req.voice,
    }


# ── Video Route ───────────────────────────────────────────────────────────────
@app.post("/api/v1/video/generate")
def video_generate(req: VideoRequest, bg: BackgroundTasks):
    job_id     = "job_" + uuid.uuid4().hex[:8]
    video_file = f"output_{job_id}.mp4"
    audio_file = f"tts_{job_id}.wav"
    video_path = os.path.join(VIDEO_DIR, video_file)
    audio_path = os.path.join(AUDIO_DIR, audio_file)
    jobs[job_id] = {"status": "processing"}

    log.info(f"[{job_id}] Video job accepted | {req.resolution} {req.fps}fps style={req.animation_style}")
    log.debug(f"[{job_id}] Script length: {len(req.script)} chars")

    def run():
        try:
            cleaned = clean_script_for_tts(req.script)
            generate_tts_audio(cleaned, audio_path, job_id)
            build_video(audio_path, video_path, req.script,
                        req.resolution, req.fps, req.subtitles_enabled, job_id)
            jobs[job_id] = {
                "status":       "completed",
                "file":         video_path,
                "download_url": f"http://localhost:8000/media/{video_file}",
            }
            log.info(f"[{job_id}] Video job completed ✓ → {video_file}")
        except Exception as e:
            jobs[job_id] = {"status": "failed", "error": str(e)}
            log.error(f"[{job_id}] Video job failed: {e}")

    bg.add_task(run)
    return {
        "status":          "accepted",
        "job_id":          job_id,
        "video_path":      video_path,
        "download_url":    f"http://localhost:8000/media/{video_file}",
        "resolution":      req.resolution,
        "fps":             req.fps,
        "animation_style": req.animation_style,
    }


# ── Job Status ────────────────────────────────────────────────────────────────
@app.get("/api/v1/jobs/{job_id}")
def job_status(job_id: str):
    log.debug(f"Job status query: {job_id}")
    job = jobs.get(job_id)
    if not job:
        log.warning(f"Job not found: {job_id}")
        return JSONResponse({"status": "not_found", "job_id": job_id}, status_code=404)
    return {"job_id": job_id, **job}


# ── Static file serving (MUST be last) ───────────────────────────────────────
app.mount("/media",  StaticFiles(directory=VIDEO_DIR),    name="media")
app.mount("/stream", StaticFiles(directory=AUDIO_DIR),    name="stream")
app.mount("/temp",   StaticFiles(directory=DOWNLOAD_DIR), name="temp")

log.info("ScriptEngine API ready — routes and static mounts registered")
