import uuid
import os
import re
import subprocess
from fastapi import FastAPI, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# ── Directories ───────────────────────────────────────────────────────────────
VIDEO_DIR    = os.getenv("VIDEO_OUTPUT_DIR", "./videos")
AUDIO_DIR    = os.getenv("AUDIO_OUTPUT_DIR", "./audio")
DOWNLOAD_DIR = os.getenv("DOWNLOAD_DIR", "./downloads")

for d in [VIDEO_DIR, AUDIO_DIR, DOWNLOAD_DIR]:
    os.makedirs(d, exist_ok=True)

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

# ── Health ────────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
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


# ── Helpers ───────────────────────────────────────────────────────────────────
def clean_script_for_tts(script: str) -> str:
    """Strip [ANIMATION:...] tags and [0:00] timestamps — keep only narration."""
    text = re.sub(r'\[ANIMATION:[^\]]*\]', '', script, flags=re.IGNORECASE)
    text = re.sub(r'\[ANIM:[^\]]*\]', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\[\d+:\d+\]', '', text)
    return ' '.join(text.split()).strip()


def generate_tts_audio(text: str, out_path: str) -> None:
    """Generate speech audio using Coqui TTS."""
    from TTS.api import TTS
    tts = TTS("tts_models/en/ljspeech/tacotron2-DDC", progress_bar=False)
    tts.tts_to_file(text=text, file_path=out_path)


def build_video(audio_path: str, video_path: str, resolution: str,
                fps: int, subtitle_text: str, subtitles_enabled: bool) -> None:
    """Assemble MP4: black background + TTS audio + optional subtitle overlay."""
    w, h = resolution.split("x")

    if subtitles_enabled and subtitle_text:
        safe = subtitle_text[:80].replace("'", "\\'").replace(":", "\\:")
        vf = (
            f"color=c=black:size={w}x{h}:rate={fps},"
            f"drawtext=text='{safe}':fontsize=40:fontcolor=white"
            f":x=(w-text_w)/2:y=h-th-60"
            f":box=1:boxcolor=black@0.5:boxborderw=10"
        )
    else:
        vf = f"color=c=black:size={w}x{h}:rate={fps}"

    cmd = [
        "ffmpeg", "-y",
        "-f", "lavfi", "-i", vf,
        "-i", audio_path,
        "-c:v", "libx264",
        "-c:a", "aac",
        "-pix_fmt", "yuv420p",
        "-shortest",
        video_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg error: {result.stderr[-500:]}")


# ── TTS Route ─────────────────────────────────────────────────────────────────
@app.post("/api/v1/tts/generate")
def tts_generate(req: TTSRequest, bg: BackgroundTasks):
    job_id    = "job_" + uuid.uuid4().hex[:8]
    file_name = f"tts_{job_id}.wav"
    out_path  = os.path.join(AUDIO_DIR, file_name)
    jobs[job_id] = {"status": "processing"}

    def run():
        try:
            cleaned = clean_script_for_tts(req.script)
            generate_tts_audio(cleaned, out_path)
            jobs[job_id] = {"status": "completed", "file": out_path}
        except Exception as e:
            jobs[job_id] = {"status": "failed", "error": str(e)}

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

    def run():
        try:
            cleaned  = clean_script_for_tts(req.script)
            subtitle = cleaned[:80] + ("..." if len(cleaned) > 80 else "")
            generate_tts_audio(cleaned, audio_path)
            build_video(audio_path, video_path, req.resolution,
                        req.fps, subtitle, req.subtitles_enabled)
            jobs[job_id] = {
                "status":       "completed",
                "file":         video_path,
                "download_url": f"http://localhost:8000/media/{video_file}",
            }
        except Exception as e:
            jobs[job_id] = {"status": "failed", "error": str(e)}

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


# ── Job Status Route ──────────────────────────────────────────────────────────
@app.get("/api/v1/jobs/{job_id}")
def job_status(job_id: str):
    job = jobs.get(job_id)
    if not job:
        return JSONResponse({"status": "not_found", "job_id": job_id}, status_code=404)
    return {"job_id": job_id, **job}


# ── Static file serving (MUST be registered last) ─────────────────────────────
app.mount("/media",  StaticFiles(directory=VIDEO_DIR),    name="media")
app.mount("/stream", StaticFiles(directory=AUDIO_DIR),    name="stream")
app.mount("/temp",   StaticFiles(directory=DOWNLOAD_DIR), name="temp")
