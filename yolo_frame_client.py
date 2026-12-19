
import socket
import struct
import cv2


class YOLOFrameClient:
    def __init__(self, host="127.0.0.1", port=8766):
        self.host = host
        self.port = port
        self.sock = None

    def connect(self):
        """Connect YOLO monitoring to FastAPI."""
        try:
            self.sock = socket.create_connection(
                (self.host, self.port),
                timeout=2
            )

            self.sock.settimeout(None)

            print("YOLO connected to dashboard backend.")
            return True

        except OSError as error:
            print("Dashboard connection unavailable:", error)
            self.sock = None
            return False

    def send_frame(self, frame):
        """Send a processed YOLO frame to FastAPI."""
        if self.sock is None:
            return False

        try:
            success, encoded = cv2.imencode(
                ".jpg",
                frame,
                [cv2.IMWRITE_JPEG_QUALITY, 75]
            )

            if not success:
                return False

            frame_bytes = encoded.tobytes()

            header = struct.pack(
                "!I",
                len(frame_bytes)
            )

            self.sock.sendall(header + frame_bytes)

            return True

        except OSError as error:
            print("Dashboard frame connection lost:", error)
            self.close()
            return False

    def close(self):
        """Close the dashboard connection."""
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass

            self.sock = None
