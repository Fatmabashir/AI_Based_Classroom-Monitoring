
import json
import socket
import struct


# ============================================================
# VISUAL STATISTICS CLIENT
# ============================================================

class VisualStatsClient:

    def __init__(self, host="127.0.0.1", port=8767):
        self.host = host
        self.port = port
        self.sock = None

    # ========================================================
    # CONNECT TO FASTAPI RECEIVER
    # ========================================================

    def connect(self):
        try:
            self.sock = socket.create_connection(
                (self.host, self.port),
                timeout=2
            )

            self.sock.settimeout(2)

            print("Visual statistics connected to dashboard.")
            return True

        except OSError as error:
            print(
                "Visual statistics connection unavailable:",
                error
            )
            self.close()
            return False

    # ========================================================
    # SEND STATISTICS
    # ========================================================

    def send_stats(
        self,
        phone_count,
        sleep_count,
        standing_count,
        leave_count
    ):
        if self.sock is None:
            return False

        stats = {
            "phone_usage": int(phone_count),
            "sleeping": int(sleep_count),
            "standing": int(standing_count),
            "leaving": int(leave_count)
        }

        try:
            message = json.dumps(stats).encode("utf-8")

            header = struct.pack("!I", len(message))

            self.sock.sendall(header + message)

            return True

        except OSError as error:
            print(
                "Visual statistics connection lost:",
                error
            )
            self.close()
            return False

    # ========================================================
    # CLOSE CONNECTION
    # ========================================================

    def close(self):
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass

            self.sock = None


# ============================================================
# OPTIONAL CONNECTION TEST
# ============================================================

if __name__ == "__main__":

    client = VisualStatsClient()

    if client.connect():
        client.send_stats(
            phone_count=0,
            sleep_count=0,
            standing_count=0,
            leave_count=0
        )

        client.close()
