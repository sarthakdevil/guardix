"""FastAPI server for real-time conveyor belt CCTV analytics."""

from __future__ import annotations

import asyncio
import json
import shutil
import threading
import time
from pathlib import Path
from typing import Any

import cv2
from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from cv_engine import ConveyorCVEngine, DirectionMode, EngineConfig


BASE_DIR = Path(__file__).parent
VIDEOS_DIR = BASE_DIR / "videos"
UPLOADS_DIR = VIDEOS_DIR / "uploads"
STATIC_DIR = BASE_DIR / "static"
REAL_VIDEO_PATH = VIDEOS_DIR / "sushi_conveyor.webm"

UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR.mkdir(parents=True, exist_ok=True)


class StreamManager:
    """Thread-safe video capture + CV engine runner."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.config = EngineConfig()
        self.engine = ConveyorCVEngine(self.config, fps=30.0)
        self.source: str = str(REAL_VIDEO_PATH)
        self.paused: bool = False
        self.running: bool = True
        self.latest_jpeg: bytes | None = None
        self.latest_telemetry: dict[str, Any] = {
            "total_passed": 0,
            "belt_speed_cm_s": 0.0,
            "belt_speed_m_s": 0.0,
            "belt_state": "INITIALIZING",
            "active_objects": [],
            "recent_passed": [],
            "frame_idx": 0,
            "fps": 30.0,
            "source_label": "Real Conveyor Video",
            "paused": False,
        }
        self._restart_requested = False
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self.running = False

    def set_source(self, source: str | int, label: str) -> None:
        with self.lock:
            self.source = source
            self.latest_telemetry["source_label"] = label
            self._restart_requested = True

    def restart(self) -> None:
        with self.lock:
            self._restart_requested = True

    def update_config(
        self,
        direction: DirectionMode | None = None,
        pixels_per_meter: float | None = None,
        line_pos_frac: float | None = None,
        conf_threshold: float | None = None,
    ) -> None:
        with self.lock:
            if direction is not None:
                self.config.direction = direction
            if pixels_per_meter is not None:
                self.config.pixels_per_meter = max(20.0, float(pixels_per_meter))
            if line_pos_frac is not None:
                self.config.line_pos_frac = max(0.05, min(0.95, float(line_pos_frac)))
            if conf_threshold is not None:
                self.config.conf_threshold = max(0.05, min(0.95, float(conf_threshold)))

    def _open_capture(self, src: str | int) -> tuple[cv2.VideoCapture, float]:
        cap = cv2.VideoCapture(src)
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 1.0 or fps > 120.0:
            fps = 30.0
        return cap, float(fps)

    def _run_loop(self) -> None:
        cap, fps = self._open_capture(self.source)
        self.engine = ConveyorCVEngine(self.config, fps=fps)

        while self.running:
            with self.lock:
                restart = self._restart_requested
                self._restart_requested = False
                src = self.source
                paused = self.paused
                src_label = self.latest_telemetry.get("source_label", "Video Feed")

            if restart:
                cap.release()
                cap, fps = self._open_capture(src)
                self.engine = ConveyorCVEngine(self.config, fps=fps)

            if paused:
                time.sleep(0.04)
                continue

            t0 = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                # Loop video files seamlessly; reset tracker on loop
                if isinstance(src, str):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    self.engine.reset()
                    continue
                time.sleep(0.05)
                continue

            # Resize very large frames (>1280px wide) for real-time speed
            h, w = frame.shape[:2]
            if w > 1280:
                scale = 1280.0 / w
                frame = cv2.resize(frame, (1280, int(h * scale)), interpolation=cv2.INTER_AREA)

            annotated, telemetry = self.engine.process_frame(frame)
            telemetry["source_label"] = src_label
            telemetry["paused"] = paused

            ok_jpg, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            if ok_jpg:
                with self.lock:
                    self.latest_jpeg = buf.tobytes()
                    self.latest_telemetry = telemetry

            # Pace playback to source FPS
            elapsed = time.perf_counter() - t0
            target_dt = 1.0 / max(1.0, fps)
            if elapsed < target_dt:
                time.sleep(target_dt - elapsed)

        cap.release()


manager = StreamManager()
app = FastAPI(title="Conveyor Belt Live CCTV Analytics")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.on_event("startup")
def on_startup() -> None:
    manager.start()


@app.on_event("shutdown")
def on_shutdown() -> None:
    manager.stop()


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html_path = STATIC_DIR / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/video_feed")
def video_feed() -> StreamingResponse:
    def gen():
        while True:
            with manager.lock:
                jpg = manager.latest_jpeg
            if jpg is not None:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                )
            time.sleep(0.033)

    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.websocket("/ws/telemetry")
async def ws_telemetry(websocket: WebSocket) -> None:
    await websocket.accept()
    try:
        while True:
            with manager.lock:
                payload = dict(manager.latest_telemetry)
            await websocket.send_text(json.dumps(payload))
            await asyncio.sleep(0.08)
    except WebSocketDisconnect:
        pass


class ConfigPayload(BaseModel):
    direction: DirectionMode | None = None
    pixels_per_meter: float | None = None
    line_pos_frac: float | None = None
    conf_threshold: float | None = None


@app.post("/api/config")
def update_config(payload: ConfigPayload) -> JSONResponse:
    manager.update_config(
        direction=payload.direction,
        pixels_per_meter=payload.pixels_per_meter,
        line_pos_frac=payload.line_pos_frac,
        conf_threshold=payload.conf_threshold,
    )
    return JSONResponse({"status": "ok"})


class ControlPayload(BaseModel):
    action: str


@app.post("/api/control")
def control(payload: ControlPayload) -> JSONResponse:
    act = payload.action
    if act == "pause":
        with manager.lock:
            manager.paused = True
    elif act == "resume":
        with manager.lock:
            manager.paused = False
    elif act == "restart":
        manager.restart()
    elif act == "use_real":
        manager.set_source(str(REAL_VIDEO_PATH), "Real Conveyor Video")
    else:
        return JSONResponse({"status": "error", "detail": f"Unknown action {act}"}, status_code=400)
    return JSONResponse({"status": "ok", "action": act})


@app.post("/api/upload")
async def upload_video(file: UploadFile = File(...)) -> JSONResponse:
    filename = Path(file.filename or "uploaded.mp4").name
    dest = UPLOADS_DIR / filename
    with dest.open("wb") as out:
        shutil.copyfileobj(file.file, out)
    manager.set_source(str(dest), f"Uploaded: {filename}")
    return JSONResponse({"status": "ok", "filename": filename})
