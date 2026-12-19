
import json
import socket
import struct
import threading


# ============================================================
# VISUAL STATISTICS RECEIVER
# ============================================================

HOST = "127.0.0.1"
PORT = 8767

MAX_MESSAGE_SIZE = 4096


class VisualStatsReceiver:

    def __init__(self):

        self.lock = threading.Lock()

        self.stats = {
            "phone_usage": 0,
            "sleeping": 0,
            "standing": 0,
            "leaving": 0
        }

        self.running = False

    # ========================================================
    # READ EXACT NUMBER OF BYTES
    # ========================================================

    def read_exact(self, connection, size):

        data = bytearray()

        while len(data) < size:

            chunk = connection.recv(
                size - len(data)
            )

            if not chunk:
                return None

            data.extend(chunk)

        return bytes(data)

    # ========================================================
    # HANDLE INCOMING STATISTICS
    # ========================================================

    def handle_client(self, connection):

        with connection:

            try:

                while True:

                    header = self.read_exact(
                        connection,
                        4
                    )

                    if header is None:
                        break

                    message_size = struct.unpack(
                        "!I",
                        header
                    )[0]

                    if (
                        message_size <= 0
                        or message_size > MAX_MESSAGE_SIZE
                    ):
                        break

                    message = self.read_exact(
                        connection,
                        message_size
                    )

                    if message is None:
                        break

                    received_stats = json.loads(
                        message.decode("utf-8")
                    )

                    with self.lock:

                        for key in self.stats:

                            if key in received_stats:

                                self.stats[key] = int(
                                    received_stats[key]
                                )

            except (
                OSError,
                ValueError,
                json.JSONDecodeError
            ) as error:

                print(
                    "Visual statistics connection ended:",
                    error
                )

        print("Visual statistics client disconnected.")

    # ========================================================
    # START SOCKET SERVER
    # ========================================================

    def start(self):

        if self.running:
            return

        self.running = True

        def server():

            try:

                with socket.socket(
                    socket.AF_INET,
                    socket.SOCK_STREAM
                ) as sock:

                    sock.setsockopt(
                        socket.SOL_SOCKET,
                        socket.SO_REUSEADDR,
                        1
                    )

                    sock.bind((HOST, PORT))
                    sock.listen(5)

                    print(
                        f"Visual statistics receiver "
                        f"listening on {HOST}:{PORT}"
                    )

                    while self.running:

                        connection, address = sock.accept()

                        print(
                            "Visual statistics connected:",
                            address
                        )

                        thread = threading.Thread(
                            target=self.handle_client,
                            args=(connection,),
                            daemon=True
                        )

                        thread.start()

            except OSError as error:

                print(
                    "Visual statistics receiver error:",
                    error
                )

                self.running = False

        thread = threading.Thread(
            target=server,
            daemon=True
        )

        thread.start()

    # ========================================================
    # GET CURRENT STATISTICS
    # ========================================================

    def get_stats(self):

        with self.lock:
            return self.stats.copy()

    # ========================================================
    # RESET STATISTICS
    # ========================================================

    def reset_stats(self):

        with self.lock:

            for key in self.stats:
                self.stats[key] = 0


# ============================================================
# SHARED RECEIVER INSTANCE
# ============================================================

visual_stats_receiver = VisualStatsReceiver()
