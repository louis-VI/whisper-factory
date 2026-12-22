import os
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool

from . import __version__
from .defaults import default_base_model, default_output_root
from .inference import WhisperEngine
from .jobs import JobManager


def create_app(output_root=None, mount_ui=True):
    import torch
    root = Path(output_root or default_output_root())
    manager = JobManager(root)
    engine = WhisperEngine()
    app = FastAPI(title="Whisper Factory API", version=__version__,
                  description="Whisper visual training, evaluation and inference platform")
    app.state.manager = manager
    app.state.engine = engine

    def authorize(api_key):
        expected = os.getenv("WHISPER_FACTORY_API_KEY", "")
        if expected and api_key != expected:
            raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")

    @app.get("/api/health")
    def health():
        active = manager.active_job()
        return {"status": "ready", "version": __version__, "cuda": torch.cuda.is_available(),
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
                "active_training_job": active["run_name"] if active else None,
                "inference": engine.info()}

    @app.get("/api/jobs")
    def jobs():
        return manager.list()

    @app.get("/api/jobs/{run_name}")
    def job(run_name):
        try:
            return manager.get(run_name)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail="Job not found") from exc

    @app.post("/api/jobs/{run_name}/stop")
    def stop(run_name, x_api_key: str = Header(default="")):
        authorize(x_api_key)
        try:
            return manager.stop(run_name)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail="Job not found") from exc

    @app.post("/api/v1/transcribe")
    async def transcribe(file: UploadFile = File(...), model_path: str = Form(default=""),
                         language: str = Form(default="uzbek"), num_beams: int = Form(default=1),
                         x_api_key: str = Header(default="")):
        authorize(x_api_key)
        model_path = model_path or default_base_model()
        if manager.active_job():
            raise HTTPException(status_code=409, detail="Training is active; inference is paused to protect GPU memory")
        suffix = Path(file.filename or "audio.wav").suffix.lower()
        if suffix not in (".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac", ".wma", ".mp4"):
            raise HTTPException(status_code=400, detail="Unsupported audio format")
        upload_dir = root.parent / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        target = upload_dir / f"{uuid.uuid4().hex}{suffix}"
        size = 0
        with target.open("wb") as handle:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > 512 * 1024 * 1024:
                    target.unlink(missing_ok=True)
                    raise HTTPException(status_code=413, detail="Audio exceeds 512 MiB")
                handle.write(chunk)
        try:
            return await run_in_threadpool(engine.transcribe, target, model_path, language, "transcribe", num_beams)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        finally:
            target.unlink(missing_ok=True)

    if mount_ui:
        import gradio as gr
        from .webui import create_webui
        gr.mount_gradio_app(app, create_webui(manager, engine), path="/")
    return app
