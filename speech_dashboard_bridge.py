
"""
Dashboard-controlled Whisper speech monitoring.

Uses the existing vision-env and the existing
COMPLETE_Lecture_AI_Monitoring.py analysis functions.

This worker is launched by the FastAPI backend.
Do not run it in a separate terminal.
"""

import argparse
import json
import time
import queue
import threading
from datetime import datetime
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
import sounddevice as sd

API = "http://127.0.0.1:8000"
SAMPLE_RATE = 16000
POLL_SECONDS = 0.3


def api_request(path, method="GET", payload=None):
    try:
        body = None
        headers = {}

        if payload is not None:
            body = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"

        request = Request(
            API + path,
            data=body,
            headers=headers,
            method=method,
        )

        with urlopen(request, timeout=3) as response:
            return json.loads(response.read().decode("utf-8"))

    except (HTTPError, URLError, OSError, TimeoutError) as exc:
        print(f"Dashboard connection error: {exc}")
        return None


def get_control():
    return api_request("/api/speech/control")


def send_event(event):
    result = api_request(
        "/api/speech/event",
        method="POST",
        payload=event,
    )
    return result is not None


def acknowledge_recording(recording, mode, error=""):
    api_request(
        "/api/speech/recording/ack",
        method="POST",
        payload={"recording": recording, "mode": mode, "error": error},
    )


def analyze_recording(speech, samples, speaker, timestamp):
    audio = np.asarray(samples, dtype=np.float32).flatten()

    if len(audio) < SAMPLE_RATE // 2:
        print("Recording too short. Skipping.")
        return

    print("Transcribing audio...")

    result = speech.model.transcribe(
        audio,
        language="en",
        fp16=False,
    )

    transcript = result.get("text", "").strip()

    if not transcript:
        print("No speech detected.")
        return

    history = [
        item.get("Text", "")
        for item in speech.session_log[-5:]
    ]

    speech.current_mode = speaker
    print("Analyzing speech...")

    try:
        analysis = speech.analyze_lecture_segment(
            transcript,
            speaker,
            history,
        )
    except Exception as exc:
        print(f"Speech analysis failed: {exc}")
        analysis = {}

    event = {
        "Timestamp": timestamp,
        "Speaker": speaker,
        "Text": transcript,
        "Safety": analysis.get("Safety", "UNKNOWN"),
        "SafetyReason": analysis.get("SafetyReason", ""),
        "Topic": analysis.get("Topic", "UNKNOWN"),
        "TopicReason": analysis.get("TopicReason", ""),
    }

    speech.session_log.append(event)

    if send_event(event):
        print("Speech analysis delivered to dashboard.")
    else:
        raise RuntimeError("Transcript could not be delivered to dashboard")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--course", default="")
    parser.add_argument("--topic", default="")
    args = parser.parse_args()

    # Reuse existing Whisper and AI analysis functions.
    import COMPLETE_Lecture_AI_Monitoring as speech

    speech.session_log = []
    speech.lecture_initialization_screen(
        args.course,
        args.topic,
    )

    print("Whisper dashboard worker ready.")
    print("Waiting for recording commands from React...")

    audio_chunks = []
    recording = False
    segment_speaker = "instructor"
    segment_start = ""
    lock = threading.Lock()
    jobs = queue.Queue()
    errors = []
    draining = False

    def process_jobs():
        while True:
            job = jobs.get()
            try:
                if job is None:
                    return
                chunks, speaker, timestamp = job
                analyze_recording(speech, np.concatenate(chunks), speaker, timestamp)
            except Exception as exc:
                errors.append(str(exc))
                print(f"Segment failed: {exc}")
            finally:
                jobs.task_done()

    worker = threading.Thread(target=process_jobs, daemon=True)
    worker.start()

    def microphone_callback(indata, frames, time_info, status):
        with lock:
            if recording:
                audio_chunks.append(indata.copy())

    def flush_locked():
        nonlocal audio_chunks, segment_start
        if audio_chunks:
            jobs.put((audio_chunks, segment_speaker, segment_start))
        audio_chunks = []
        segment_start = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    try:
        with sd.InputStream(samplerate=SAMPLE_RATE, channels=1,
                            dtype="float32", callback=microphone_callback):
            while True:
                control = get_control()
                if control is None:
                    time.sleep(POLL_SECONDS)
                    continue
                if control.get("shutdown"):
                    break
                requested = control.get("mode", "instructor")
                should_record = bool(control.get("recording"))
                with lock:
                    if should_record and not recording:
                        segment_speaker = requested
                        segment_start = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        recording = True
                    elif recording and not should_record:
                        recording = False
                        flush_locked()
                        draining = True
                    elif recording and requested != segment_speaker:
                        flush_locked()
                        segment_speaker = requested
                    elif recording and sum(len(chunk) for chunk in audio_chunks) >= SAMPLE_RATE * 20:
                        flush_locked()
                if recording and (not control.get("worker_recording") or control.get("active_mode") != segment_speaker):
                    acknowledge_recording(True, segment_speaker)
                if not recording and control.get("pending_stop"):
                    draining = True
                if draining and control.get("pending_stop") and jobs.unfinished_tasks == 0:
                    acknowledge_recording(False, segment_speaker, "; ".join(errors))
                    if not control.get("pending_stop"):
                        draining = False
                if not should_record and not control.get("pending_stop"):
                    draining = False
                    errors.clear()
                time.sleep(POLL_SECONDS)
    finally:
        with lock:
            recording = False
            flush_locked()
        jobs.put(None)
        jobs.join()
        worker.join()


if __name__ == "__main__":
    main()
