
import os
import signal
import subprocess
import threading
from pathlib import Path


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PYTHON_EXE = (
    PROJECT_ROOT
    / "vision-env"
    / "Scripts"
    / "python.exe"
)

VISUAL_SCRIPT = PROJECT_ROOT / "visual_monitor.py"
SPEECH_SCRIPT = PROJECT_ROOT / "speech_dashboard_bridge.py"


# ============================================================
# PROCESS CONTROLLER
# ============================================================

class MonitoringController:

    def __init__(self):
        self.visual_process = None
        self.speech_process = None
        self.lock = threading.RLock()

    @staticmethod
    def _is_running(process):
        return process is not None and process.poll() is None

    def _check_files(self):
        if not PYTHON_EXE.is_file():
            raise FileNotFoundError(
                f"vision-env Python not found: {PYTHON_EXE}"
            )

    def _launch(self, command, extra_env=None):
        flags = (
            subprocess.CREATE_NEW_PROCESS_GROUP
            if os.name == "nt"
            else 0
        )

        return subprocess.Popen(
            command,
            cwd=str(PROJECT_ROOT),
            creationflags=flags,
            env={**os.environ, **(extra_env or {})},
        )

    def start_visual(self, session_id=""):
        with self.lock:
            if self._is_running(self.visual_process):
                return {"status": "already_running"}

            self._check_files()

            if not VISUAL_SCRIPT.is_file():
                raise FileNotFoundError(
                    f"Visual script not found: {VISUAL_SCRIPT}"
                )

            self.visual_process = self._launch([
                str(PYTHON_EXE),
                "-c",
                (
                    "from visual_monitor import main; "
                    "main(dashboard_mode=True)"
                ),
            ], extra_env={"CLASSROOM_SESSION_ID": session_id})

            return {
                "status": "started",
                "pid": self.visual_process.pid,
            }

    def start_speech(self, course="", topic=""):
        with self.lock:
            if self._is_running(self.speech_process):
                return {"status": "already_running"}

            self._check_files()

            if not SPEECH_SCRIPT.is_file():
                raise FileNotFoundError(
                    f"Speech script not found: {SPEECH_SCRIPT}"
                )

            self.speech_process = self._launch([
                str(PYTHON_EXE),
                str(SPEECH_SCRIPT),
                "--course",
                course,
                "--topic",
                topic,
            ])

            return {
                "status": "started",
                "pid": self.speech_process.pid,
            }

    def _stop_process(self, process, graceful=False):
        if not self._is_running(process):
            return {"status": "not_running"}

        # Whisper polls FastAPI for the shutdown flag.
        # Allow it to exit normally before forcing termination.
        if graceful:
            try:
                process.wait(timeout=15)
                return {"status": "stopped_gracefully"}
            except subprocess.TimeoutExpired:
                pass

        # For visual monitoring, try a console interrupt
        # before resorting to termination.
        if os.name == "nt" and not graceful:
            try:
                process.send_signal(signal.CTRL_BREAK_EVENT)
                process.wait(timeout=5)
                return {"status": "stopped_gracefully"}
            except (
                OSError,
                ValueError,
                subprocess.TimeoutExpired,
            ):
                pass

        if self._is_running(process):
            process.terminate()

            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

        return {"status": "stopped_forcibly"}

    def stop_visual(self):
        with self.lock:
            result = self._stop_process(
                self.visual_process,
                graceful=False,
            )
            self.visual_process = None
            return result

    def stop_speech(self):
        with self.lock:
            result = self._stop_process(
                self.speech_process,
                graceful=True,
            )
            self.speech_process = None
            return result

    def get_status(self):
        with self.lock:
            return {
                "visual": (
                    "running"
                    if self._is_running(self.visual_process)
                    else "stopped"
                ),
                "speech": (
                    "running"
                    if self._is_running(self.speech_process)
                    else "stopped"
                ),
            }


monitoring_controller = MonitoringController()
