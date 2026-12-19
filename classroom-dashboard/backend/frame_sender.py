
import socket
import struct
import threading

import cv2


# ============================================================
# CAMERA FRAME RECEIVER
# ============================================================

HOST = "127.0.0.1"
PORT = 8766

MAX_FRAME_SIZE = 10 * 1024 * 1024


def receive_frames(camera_stream):
    """
    Receive processed YOLO frames from another Python process.
    """

    def server():
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(
                socket.SOL_SOCKET,
                socket.SO_REUSEADDR,
                1
            )

            sock.bind((HOST, PORT))
            sock.listen(1)

            print(f"Camera receiver listening on {HOST}:{PORT}")

            while True:
                connection, address = sock.accept()

                print("YOLO camera connected:", address)

                with connection:
                    try:
                        while True:
                            header = read_exact(connection, 4)

                            if header is None:
                                break

                            frame_size = struct.unpack("!I", header)[0]

                            if (
                                frame_size <= 0
                                or frame_size > MAX_FRAME_SIZE
                            ):
                                break

                            frame_data = read_exact(
                                connection,
                                frame_size
                            )

                            if frame_data is None:
                                break

                            import numpy as np

                            image_array = np.frombuffer(
                                frame_data,
                                dtype=np.uint8
                            )

                            frame = cv2.imdecode(
                                image_array,
                                cv2.IMREAD_COLOR
                            )

                            if frame is not None:
                                camera_stream.update_frame(frame)

                    except (ConnectionError, OSError) as error:
                        print("Camera connection ended:", error)

                print("YOLO camera disconnected.")

    thread = threading.Thread(
        target=server,
        daemon=True
    )

    thread.start()


def read_exact(connection, size):
    data = bytearray()

    while len(data) < size:
        chunk = connection.recv(size - len(data))

        if not chunk:
            return None

        data.extend(chunk)

    return bytes(data)
