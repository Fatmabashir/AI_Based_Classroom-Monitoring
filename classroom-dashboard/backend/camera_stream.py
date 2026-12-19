import cv2
import threading
import time


class CameraStream:
    def __init__(self):
        self.latest_frame = None
        self.lock = threading.Lock()

    def update_frame(self, frame):
        """Receive the latest processed YOLO frame."""
        success, encoded = cv2.imencode(".jpg", frame)

        if success:
            with self.lock:
                self.latest_frame = encoded.tobytes()

    def generate_frames(self):
        """Stream frames to the browser."""
        while True:
            with self.lock:
                frame = self.latest_frame

            if frame is None:
                time.sleep(0.1)
                continue

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + frame
                + b"\r\n"
            )

            time.sleep(0.05)


camera_stream = CameraStream()