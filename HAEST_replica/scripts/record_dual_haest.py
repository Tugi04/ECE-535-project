# record_dual_haest.py
import os
import socket
import struct
import time
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)
OUT_PATH = os.path.join(DATA_DIR, "dual_recording.npz")

UDP_IP = "0.0.0.0"
UDP_PORT = 5000
BOARD_A = 1                 # SparkFun ESP32
BOARD_B = 2                 # ESP32-WROOM
DURATION_SEC = 450          # 7.5 minutes
SAMPLE_RATE = 2000
SAMPLE_PERIOD_US = 500

FMT = "<BQ64i"
PKT_SIZE = struct.calcsize(FMT)     # 265 bytes (audio block)

PPS_FMT = "<BBIQ"
PPS_SIZE = struct.calcsize(PPS_FMT) # 14 bytes (ground-truth PPS edge)
PPS_MAGIC = 0xEE

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)  # 1 MB buffer to prevent bursts dropping UDP packets
sock.bind((UDP_IP, UDP_PORT))
sock.settimeout(2.0)

boards = {
    BOARD_A: {"samples": [], "dev_ts": [], "gw_ts": [], "pps_dev": [], "pps_gw": []},
    BOARD_B: {"samples": [], "dev_ts": [], "gw_ts": [], "pps_dev": [], "pps_gw": []},
}

print(f"Recording Board {BOARD_A} & Board {BOARD_B} for {DURATION_SEC}s... Clap every 5-10s.")
start = time.monotonic()

try:
    while time.monotonic() - start < DURATION_SEC:
        try:
            data, _ = sock.recvfrom(1024)
        except socket.timeout:
            continue
        gw_rx_us = time.monotonic_ns() // 1000

        if len(data) == PPS_SIZE:
            magic, bid, _seq, pps_ts = struct.unpack(PPS_FMT, data)
            if magic == PPS_MAGIC and bid in boards:
                boards[bid]["pps_dev"].append(pps_ts)
                boards[bid]["pps_gw"].append(gw_rx_us)
            continue

        if len(data) != PKT_SIZE:
            continue

        unpacked = struct.unpack(FMT, data)
        bid = unpacked[0]
        if bid not in boards:
            continue

        dev_end_us = unpacked[1]
        samples = unpacked[2:]

        dev_ts = [dev_end_us - (63 - k) * SAMPLE_PERIOD_US for k in range(64)]
        gw_ts  = [gw_rx_us   - (63 - k) * SAMPLE_PERIOD_US for k in range(64)]

        boards[bid]["samples"].extend(samples)
        boards[bid]["dev_ts"].extend(dev_ts)
        boards[bid]["gw_ts"].extend(gw_ts)

        if bid == BOARD_A and len(boards[BOARD_A]["samples"]) % 6400 == 0:
            elapsed = time.monotonic() - start
            print(
                f"  {elapsed:5.1f}s | Board {BOARD_A}: {len(boards[BOARD_A]['samples'])} samp "
                f"({len(boards[BOARD_A]['pps_dev'])} PPS) "
                f"| Board {BOARD_B}: {len(boards[BOARD_B]['samples'])} samp "
                f"({len(boards[BOARD_B]['pps_dev'])} PPS)"
            )
except KeyboardInterrupt:
    print("\nStopped early.")
finally:
    sock.close()

if not boards[BOARD_A]["samples"] or not boards[BOARD_B]["samples"]:
    print(f"[WARNING] Missing data! Board {BOARD_A}: {len(boards[BOARD_A]['samples'])}, "
          f"Board {BOARD_B}: {len(boards[BOARD_B]['samples'])}")

np.savez(
    OUT_PATH,
    a_samples=np.array(boards[BOARD_A]["samples"], dtype=np.int32),
    a_dev_ts=np.array(boards[BOARD_A]["dev_ts"], dtype=np.uint64),
    a_gw_ts=np.array(boards[BOARD_A]["gw_ts"], dtype=np.uint64),
    a_pps_dev=np.array(boards[BOARD_A]["pps_dev"], dtype=np.uint64),
    a_pps_gw=np.array(boards[BOARD_A]["pps_gw"], dtype=np.uint64),
    b_samples=np.array(boards[BOARD_B]["samples"], dtype=np.int32),
    b_dev_ts=np.array(boards[BOARD_B]["dev_ts"], dtype=np.uint64),
    b_gw_ts=np.array(boards[BOARD_B]["gw_ts"], dtype=np.uint64),
    b_pps_dev=np.array(boards[BOARD_B]["pps_dev"], dtype=np.uint64),
    b_pps_gw=np.array(boards[BOARD_B]["pps_gw"], dtype=np.uint64),
    board_a_id=BOARD_A,
    board_b_id=BOARD_B,
    sample_rate=SAMPLE_RATE,
)
print(
    f"Saved {OUT_PATH} | PPS pulses: Board {BOARD_A}={len(boards[BOARD_A]['pps_dev'])}, "
    f"Board {BOARD_B}={len(boards[BOARD_B]['pps_dev'])}"
)