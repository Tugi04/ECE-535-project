import socket
import struct
import threading
import time
from collections import deque

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

UDP_IP = "0.0.0.0"
UDP_PORT = 5000
FMT = "<BQ64i"                  # board_id (u8), timestamp_us (u64), 64 x int32
PKT_SIZE = struct.calcsize(FMT) # 265 bytes

# Pick whichever two boards you are testing
BOARD_A = 1
BOARD_B = 2
BOARD_LABELS = {0: "nRF52 DK", 1: "SparkFun ESP32", 2: "ESP32-WROOM"}

WINDOW_SAMPLES = 4000           # Last 2.0 seconds at 2 kHz

streams = {}
lock = threading.Lock()


def udp_listener():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((UDP_IP, UDP_PORT))
    print(f"Listening for HAEST audio streams on UDP port {UDP_PORT}...")

    while True:
        data, addr = sock.recvfrom(1024)
        if len(data) != PKT_SIZE:
            continue

        unpacked = struct.unpack(FMT, data)
        bid = unpacked[0]
        ts_us = unpacked[1]
        samples = unpacked[2:]

        now = time.monotonic()
        with lock:
            if bid not in streams:
                print(f"[Connected] Board {bid} ({BOARD_LABELS.get(bid, 'Unknown')}) from {addr[0]}")
                streams[bid] = {
                    "audio": deque([0] * WINDOW_SAMPLES, maxlen=WINDOW_SAMPLES),
                    "last_ts": ts_us,
                    "dt_ms": 0.0,
                    "pkts_sec": 0,
                    "last_stat_t": now,
                    "rate_hz": 0.0,
                }
            st = streams[bid]
            st["audio"].extend(samples)
            st["dt_ms"] = (ts_us - st["last_ts"]) / 1000.0
            st["last_ts"] = ts_us
            st["pkts_sec"] += 1

            if now - st["last_stat_t"] >= 1.0:
                elapsed = now - st["last_stat_t"]
                st["rate_hz"] = (st["pkts_sec"] * 64) / elapsed
                print(
                    f"Board {bid} ({BOARD_LABELS.get(bid, '?')}) "
                    f"| Rate: {st['rate_hz']:.1f} Hz "
                    f"| Block dt: {st['dt_ms']:.2f} ms (target: 32.00 ms)"
                )
                st["pkts_sec"] = 0
                st["last_stat_t"] = now


threading.Thread(target=udp_listener, daemon=True).start()

label_a = f"Board {BOARD_A} ({BOARD_LABELS.get(BOARD_A, '?')})"
label_b = f"Board {BOARD_B} ({BOARD_LABELS.get(BOARD_B, '?')})"

fig, (ax_a, ax_b, ax_norm) = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
x_axis = np.linspace(-WINDOW_SAMPLES / 2000.0, 0, WINDOW_SAMPLES)

line_a_raw,  = ax_a.plot(x_axis, np.zeros(WINDOW_SAMPLES), lw=0.8, color="tab:blue")
line_b_raw,  = ax_b.plot(x_axis, np.zeros(WINDOW_SAMPLES), lw=0.8, color="tab:orange")
line_a_norm, = ax_norm.plot(x_axis, np.zeros(WINDOW_SAMPLES), lw=0.9, color="tab:blue", alpha=0.8, label=label_a)
line_b_norm, = ax_norm.plot(x_axis, np.zeros(WINDOW_SAMPLES), lw=0.9, color="tab:orange", alpha=0.8, label=label_b)

ax_a.set_title(f"{label_a} Audio Stream (DC-Removed Raw 24-bit)")
ax_a.set_ylabel("Amplitude")
ax_a.grid(True, alpha=0.3)

ax_b.set_title(f"{label_b} Audio Stream (DC-Removed Raw 24-bit)")
ax_b.set_ylabel("Amplitude")
ax_b.grid(True, alpha=0.3)

ax_norm.set_title("HAEST Autoencoder Input Overlay (Normalized [-1, 1])")
ax_norm.set_xlabel("Time (seconds)")
ax_norm.set_ylabel("Normalized")
ax_norm.set_ylim(-1.1, 1.1)
ax_norm.legend(loc="upper right")
ax_norm.grid(True, alpha=0.3)


def process_stream(arr):
    centered = arr - np.mean(arr)
    peak = np.max(np.abs(centered))
    norm = centered / peak if peak > 1e-6 else centered
    return centered, peak, norm


def update(_frame):
    with lock:
        arr_a = np.array(streams[BOARD_A]["audio"], dtype=np.float64) if BOARD_A in streams else None
        arr_b = np.array(streams[BOARD_B]["audio"], dtype=np.float64) if BOARD_B in streams else None

    if arr_a is not None:
        centered, peak, norm = process_stream(arr_a)
        line_a_raw.set_ydata(centered)
        ax_a.set_ylim(-max(peak * 1.2, 500), max(peak * 1.2, 500))
        line_a_norm.set_ydata(norm)

    if arr_b is not None:
        centered, peak, norm = process_stream(arr_b)
        line_b_raw.set_ydata(centered)
        ax_b.set_ylim(-max(peak * 1.2, 500), max(peak * 1.2, 500))
        line_b_norm.set_ydata(norm)

    return line_a_raw, line_b_raw, line_a_norm, line_b_norm


ani = FuncAnimation(fig, update, interval=50, blit=False, cache_frame_data=False)
plt.tight_layout()
plt.show()