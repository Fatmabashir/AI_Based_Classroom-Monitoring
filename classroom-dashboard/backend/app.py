
from contextlib import asynccontextmanager
import asyncio
import json
from pathlib import Path
from fastapi.responses import FileResponse
import session_archive as archive
from threading import Lock

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from camera_stream import camera_stream
from frame_sender import receive_frames
from visual_stats_receiver import visual_stats_receiver
from speech_store import speech_store
from monitoring_controller import monitoring_controller


# ============================================================
# REQUEST MODELS
# ============================================================

class SessionStart(BaseModel):
    course: str = ""
    topic: str = ""


class SpeechEvent(BaseModel):
    Timestamp: str = ""
    Speaker: str = ""
    Text: str = ""
    Safety: str = "UNKNOWN"
    SafetyReason: str = ""
    Topic: str = "UNKNOWN"
    TopicReason: str = ""


class WorkerAck(BaseModel):
    recording: bool = False
    mode: str = "instructor"
    error: str = ""


class ModeRequest(BaseModel):
    mode: str = "instructor"


# ============================================================
# SPEECH CONTROL STATE
# ============================================================

control_lock = Lock()

speech_control = {
    "recording": False,
    "mode": "instructor",
    "shutdown": False,
    "recording_acknowledged": False,
    "pending_stop": False,
    "active_mode": "instructor",
    "worker_recording": False,
    "analysis_error": "",
}


def update_control(**changes):
    with control_lock:
        speech_control.update(changes)
        return dict(speech_control)


def read_control():
    with control_lock:
        return dict(speech_control)


def speech_is_running():
    return (
        monitoring_controller.get_status()["speech"]
        == "running"
    )


# ============================================================
# APPLICATION LIFESPAN
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    archive.cleanup()
    cleanup_task = asyncio.create_task(periodic_cleanup())
    receive_frames(camera_stream)
    visual_stats_receiver.start()

    print("AI Classroom Monitoring backend started.")
    print("Camera receiver: 127.0.0.1:8766")
    print("Visual statistics receiver: 127.0.0.1:8767")

    yield

    cleanup_task.cancel()
    update_control(
        recording=False,
        shutdown=True,
    )

    monitoring_controller.stop_speech()
    monitoring_controller.stop_visual()

    print("AI Classroom Monitoring backend stopped.")


async def periodic_cleanup():
    while True:
        await asyncio.sleep(3600)
        await asyncio.to_thread(archive.cleanup)


app = FastAPI(
    title="AI Classroom Monitoring API",
    version="1.3.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://localhost:8080",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# HOME AND STATUS
# ============================================================

@app.get("/")
def home():
    return {
        "message": "AI Classroom Monitoring Backend Running",
        "status": "success",
    }


@app.get("/api/status")
def get_status():
    processes = monitoring_controller.get_status()

    return {
        "speech_monitoring": processes["speech"],
        "vision_monitoring": processes["visual"],
        "camera": (
            "connected"
            if camera_stream.latest_frame is not None
            else "disconnected"
        ),
        "recording": read_control()["recording"],
        "mode": read_control()["mode"],
        "active_mode": read_control()["active_mode"],
        "worker_recording": read_control()["worker_recording"],
        "pending_stop": read_control()["pending_stop"],
        "analysis_error": read_control()["analysis_error"],
    }


# ============================================================
# CAMERA
# ============================================================

@app.get("/api/video_feed")
def video_feed():
    return StreamingResponse(
        camera_stream.generate_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


# ============================================================
# VISUAL STATISTICS
# ============================================================

@app.get("/api/visual_stats")
def get_visual_stats():
    return visual_stats_receiver.get_stats()


@app.post("/api/visual_stats/reset")
def reset_visual_stats():
    visual_stats_receiver.reset_stats()

    return {
        "message": "Visual statistics reset successfully",
        "stats": visual_stats_receiver.get_stats(),
    }


# ============================================================
# SPEECH RESULTS
# ============================================================

@app.get("/api/speech")
def get_speech():
    return speech_store.get()


@app.post("/api/speech/start")
def initialize_speech(payload: SessionStart):
    speech_store.start(payload.course, payload.topic)
    return {"status": "initialized"}


@app.post("/api/speech/event")
def add_speech_event(payload: SpeechEvent):
    speech_store.append(payload.model_dump())
    archive.append_speech(payload.model_dump())
    return {"status": "ok"}


@app.post("/api/speech/end")
def end_speech():
    speech_store.end()
    return {"status": "stopped"}


# ============================================================
# SPEECH RECORDING CONTROL
# ============================================================

@app.get("/api/speech/control")
def get_speech_control():
    return read_control()


@app.post("/api/speech/recording/start")
def start_recording():
    if not speech_is_running():
        raise HTTPException(
            status_code=409,
            detail="Whisper is not running. Start monitoring first.",
        )

    if read_control()["shutdown"]:
        raise HTTPException(
            status_code=409,
            detail="Speech monitoring is shutting down.",
        )

    if read_control()["pending_stop"] or read_control()["recording"]:
        raise HTTPException(409, "Recording already active or draining.")
    control = update_control(
        mode="instructor", analysis_error="",
        recording=True,
        recording_acknowledged=False,
    )

    return {
        "status": "recording_requested",
        "control": control,
    }


@app.post("/api/speech/recording/stop")
def stop_recording():
    if not speech_is_running():
        raise HTTPException(
            status_code=409,
            detail="Whisper is not running.",
        )

    control = update_control(
        recording=False, pending_stop=True,
        recording_acknowledged=False,
    )

    return {
        "status": "stop_requested",
        "message": (
            "Whisper will transcribe and analyze "
            "the completed recording."
        ),
        "control": control,
    }


@app.post("/api/speech/recording/ack")
def acknowledge_recording(payload: WorkerAck):
    with control_lock:
        speech_control.update(active_mode=payload.mode, worker_recording=payload.recording)
        if not payload.recording and not speech_control["recording"]:
            speech_control.update(pending_stop=False, recording_acknowledged=True, analysis_error=payload.error)
        control = dict(speech_control)

    return {
        "status": "acknowledged",
        "control": control,
    }


@app.post("/api/speech/mode")
def set_speech_mode(payload: ModeRequest):
    mode = payload.mode.lower().strip()

    if mode not in ("instructor", "student"):
        raise HTTPException(
            status_code=400,
            detail="Mode must be instructor or student.",
        )

    state = read_control()
    if state["pending_stop"] or not state["recording"] or not state["worker_recording"] or state["mode"] != state["active_mode"]:
        raise HTTPException(409, "Wait for recording or the previous speaker switch to be confirmed.")

    control = update_control(mode=mode)

    return {
        "status": "updated",
        "mode": mode,
        "control": control,
    }


# ============================================================
# START MONITORING
# ============================================================

@app.post("/api/monitoring/start")
def start_monitoring(payload: SessionStart):
    processes = monitoring_controller.get_status()

    if (
        processes["visual"] == "running"
        and processes["speech"] == "running"
    ):
        return {
            "status": "already_running",
            "processes": processes,
        }

    try:
        visual_was_running = processes["visual"] == "running"

        session = archive.start(payload.course, payload.topic)
        visual_result = monitoring_controller.start_visual(session_id=session["id"])

        try:
            if processes["speech"] != "running":
                update_control(
                    recording=False,
                    shutdown=False, mode="instructor", active_mode="instructor",
                    worker_recording=False, pending_stop=False, analysis_error="",
                    recording_acknowledged=False,
                )

                speech_store.start(
                    payload.course,
                    payload.topic,
                )

            speech_result = monitoring_controller.start_speech(
                course=payload.course,
                topic=payload.topic,
            )

        except Exception:
            if not visual_was_running:
                monitoring_controller.stop_visual()

            speech_store.end()
            archive.abort()
            raise

        return {
            "session_id": session["id"],
            "status": "started",
            "visual": visual_result,
            "speech": speech_result,
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error),
        )


# ============================================================
# STOP MONITORING
# ============================================================

@app.post("/api/monitoring/stop")
def stop_monitoring():
    if read_control()["recording"] or read_control()["pending_stop"]:
        raise HTTPException(
            status_code=409,
            detail=(
                "Stop recording and wait for speech "
                "analysis before ending the session."
            ),
        )

    # Request shutdown. The process controller still needs
    # a graceful-stop upgrade before this can reliably
    # preserve all session outputs.
    update_control(
        recording=False,
        shutdown=True,
    )

    speech_result = monitoring_controller.stop_speech()
    visual_result = monitoring_controller.stop_visual()

    speech_store.end()
    sid = archive.active_id()
    if sid:
        folder = archive.folder_for(sid)
        log = folder / 'visual_events.jsonl'
        if log.exists():
            for line in log.read_text(encoding='utf-8').splitlines():
                try: archive.append_visual(json.loads(line))
                except (ValueError, OSError): pass
        data = archive.finalize(speech_store.get()['events'], visual_stats_receiver.get_stats())
    else:
        data = None
    return {
        "session_id": data['id'] if data else None,
        "status": "stopped",
        "visual": visual_result,
        "speech": speech_result,
    }


@app.get('/api/sessions')
def sessions_list():
    return archive.list_sessions()

@app.get('/api/sessions/{session_id}')
def session_detail(session_id: str):
    try:
        data = archive.get(session_id)
        if data.get('status') != 'completed':
            raise HTTPException(409, 'Session is not yet completed')
        return data
    except (FileNotFoundError, ValueError):
        raise HTTPException(404, 'Session not found or expired')

@app.get('/api/sessions/{session_id}/files/{filename}')
def session_file(session_id: str, filename: str):
    if filename not in ('speech_report.csv','visual_report.csv','summary.txt','visual_graph.png'):
        raise HTTPException(404, 'File unavailable')
    try:
        folder=archive.folder_for(session_id)
        if archive.get(session_id).get('status')!='completed':raise HTTPException(409,'Session not completed')
        path=folder/filename
        if not path.is_file():raise HTTPException(404,'File unavailable')
        return FileResponse(path,filename=filename)
    except (ValueError,FileNotFoundError):raise HTTPException(404,'Session not found')

@app.get('/api/sessions/{session_id}/snapshots/{filename}')
def snapshot(session_id: str, filename: str):
    if not filename or '/' in filename or '\\' in filename or '..' in filename or not filename.endswith('.jpg'):
        raise HTTPException(404,'Invalid snapshot')
    try:
        folder=archive.folder_for(session_id)
        if archive.get(session_id).get('status')!='completed':raise HTTPException(409,'Session not completed')
        path=folder/'snapshots'/filename
        if not path.is_file():raise HTTPException(404,'Snapshot not found')
        return FileResponse(path,media_type='image/jpeg')
    except (ValueError,FileNotFoundError):raise HTTPException(404,'Session not found')


# Generative lecture assistant (completed sessions only).
from lecture_ai import LectureQuestion, answer_question

@app.post('/api/sessions/{session_id}/ask')
def ask_session(session_id: str, payload: LectureQuestion):
    archive.cleanup()
    data = session_detail(session_id)
    return answer_question(data, payload)
