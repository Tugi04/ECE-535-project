#!/usr/bin/env python3
"""
Laptop gateway for the Time Sync project.

  python3 gateway.py run --minutes 30            collect data (pings + claps + ground truth)
  python3 gateway.py run --minutes 30 --clicks   same, and play a click every 5 s (Mac speaker)
  python3 gateway.py analyze                     stats, drift fits and plots from results/

No IP addresses to type in: each ESP32 sends a "hello" every 2 s and the
laptop learns its address from that.
"""

import argparse
import csv
import math
import socket
import struct
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path

PING_PORT = 5005
EVENT_PORT = 5006
RESULTS = Path("results")

BOARD_NAMES = {0: "A", 1: "B"}
EV_SOUND, EV_GPIO, EV_HELLO = 0, 1, 2

EVENT_FMT = "<BBIQi"          # type, board, id, t_us, value  (18 bytes)
EVENT_SIZE = struct.calcsize(EVENT_FMT)
PING_REPLY_FMT = "<IQQ"       # seq, t2, t3  (20 bytes)
PING_REPLY_SIZE = struct.calcsize(PING_REPLY_FMT)

PAIR_WINDOW_US = 500_000      # events from A and B that reach the laptop within 0.5 s = same event


def now_us():
    """Laptop clock in microseconds. Monotonic = never jumps, even if the Mac syncs its time."""
    return time.monotonic_ns() // 1000


# ======================================================================
#  RUN: collect data
# ======================================================================
board_ips = {}                 # "A" -> "172.20.10.3", learned from hello packets
ip_lock = threading.Lock()
stop = threading.Event()
counts = {"pings_ok": 0, "pings_lost": 0, "sounds": 0, "gpio": 0, "clicks": 0}


def event_listener(path):
    """Receive claps, ground-truth edges and hellos from both boards."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("0.0.0.0", EVENT_PORT))
    sock.settimeout(0.5)

    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["gw_rx_us", "board", "type", "id", "t_us", "value"])
        while not stop.is_set():
            try:
                data, addr = sock.recvfrom(64)
            except socket.timeout:
                continue
            rx = now_us()
            if len(data) != EVENT_SIZE:
                continue
            typ, bid, eid, t_us, val = struct.unpack(EVENT_FMT, data)
            name = BOARD_NAMES.get(bid)
            if name is None:
                continue

            with ip_lock:
                if board_ips.get(name) != addr[0]:
                    board_ips[name] = addr[0]
                    print(f"[found] board {name} at {addr[0]}")

            if typ == EV_HELLO:
                continue
            w.writerow([rx, name, typ, eid, t_us, val])
            fh.flush()
            if typ == EV_SOUND:
                counts["sounds"] += 1
                print(f"  sound  board {name}  t={t_us} us  peak={val}")
            elif typ == EV_GPIO:
                counts["gpio"] += 1
    sock.close()


def ping_loop(path, interval):
    """Ping A, then B, over and over. Save t1..t4 for every ping."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    seq = 0
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["board", "seq", "t1", "t2", "t3", "t4", "rtt_us", "offset_us"])
        while not stop.is_set():
            for name in ("A", "B"):
                with ip_lock:
                    ip = board_ips.get(name)
                if ip is None:
                    continue
                seq += 1
                t1 = now_us()
                sock.sendto(struct.pack("<I", seq), (ip, PING_PORT))

                got = False
                deadline = time.monotonic() + 0.3
                while True:
                    left = deadline - time.monotonic()
                    if left <= 0:
                        break
                    sock.settimeout(left)
                    try:
                        data, _ = sock.recvfrom(64)
                    except socket.timeout:
                        break
                    t4 = now_us()
                    if len(data) != PING_REPLY_SIZE:
                        continue
                    rseq, t2, t3 = struct.unpack(PING_REPLY_FMT, data)
                    if rseq != seq:
                        continue                      # late reply from an older ping
                    rtt = (t4 - t1) - (t3 - t2)        # time on the network only
                    offset = ((t2 - t1) + (t3 - t4)) / 2   # board clock minus laptop clock
                    w.writerow([name, seq, t1, t2, t3, t4, rtt, offset])
                    counts["pings_ok"] += 1
                    got = True
                    break
                if not got:
                    w.writerow([name, seq, t1, "", "", "", "", ""])
                    counts["pings_lost"] += 1
                fh.flush()
                time.sleep(interval)
    sock.close()


def make_click(path):
    """Write a short, sharp click sound to a .wav file."""
    rate = 44100
    frames = bytearray()
    for i in range(int(0.25 * rate)):
        if i < 400:
            v = int(30000 * math.exp(-i / 60) * (1 if (i // 4) % 2 == 0 else -1))
        else:
            v = 0
        frames += struct.pack("<h", v)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(bytes(frames))


def click_loop(path, period):
    """Play a click every `period` seconds using the Mac's built-in afplay."""
    if sys.platform != "darwin":
        print("[clicks] only set up for Mac (afplay). Skipping - clap by hand instead.")
        return
    wav = RESULTS / "click.wav"
    make_click(wav)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["gw_play_us"])
        next_t = time.monotonic() + 3
        while not stop.is_set():
            if time.monotonic() >= next_t:
                w.writerow([now_us()])
                fh.flush()
                subprocess.Popen(["afplay", str(wav)])
                counts["clicks"] += 1
                next_t += period
            time.sleep(0.01)


EXPECTED_MAC_IP = "172.20.10.12"   # must match GATEWAY_IP in esp32_edge.ino


def check_my_ip():
    """Find the Mac's address on the hotspot and warn if it isn't what the ESP32s expect."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("172.20.10.1", 9))      # no packet is sent; this just picks the route
        ip = s.getsockname()[0]
        s.close()
    except OSError:
        ip = None
    if ip == EXPECTED_MAC_IP:
        print(f"[ok] Mac IP is {ip} (matches the ESP32 code)")
    else:
        print(f"[WARNING] Mac IP looks like {ip}, but the ESP32s send to {EXPECTED_MAC_IP}.")
        print("  Fix: System Settings > Wi-Fi > Details (Yogie's iPhone) > TCP/IP >")
        print("       Configure IPv4: Manually, IP 172.20.10.12, Mask 255.255.255.240, Router 172.20.10.1")


def run(args):
    RESULTS.mkdir(exist_ok=True)
    check_my_ip()
    print(f"Listening for boards on UDP {EVENT_PORT}. Saving to {RESULTS.resolve()}")
    print("Press Ctrl+C to stop early.\n")

    threads = [
        threading.Thread(target=event_listener, args=(RESULTS / "events.csv",), daemon=True),
        threading.Thread(target=ping_loop, args=(RESULTS / "pings.csv", args.ping_interval), daemon=True),
    ]
    if args.clicks:
        threads.append(threading.Thread(target=click_loop,
                                        args=(RESULTS / "clicks.csv", args.click_period), daemon=True))
    for t in threads:
        t.start()

    end = time.monotonic() + args.minutes * 60
    try:
        while time.monotonic() < end:
            time.sleep(10)
            left = max(0, end - time.monotonic()) / 60
            with ip_lock:
                found = ", ".join(f"{k}={v}" for k, v in sorted(board_ips.items())) or "none yet"
            print(f"[status] boards: {found} | pings ok {counts['pings_ok']} lost {counts['pings_lost']}"
                  f" | sounds {counts['sounds']} | gpio {counts['gpio']} | {left:.1f} min left")
    except KeyboardInterrupt:
        print("\nStopping...")
    stop.set()
    for t in threads:
        t.join(timeout=2)
    print("Done. Now run:  python3 gateway.py analyze")


# ======================================================================
#  ANALYZE: delay stats, drift fits, plots
# ======================================================================
def robust_line_fit(x, y, floor_us=200.0):
    """Fit y = slope*x + b, then throw out points far from the line and refit (3 rounds)."""
    import numpy as np
    keep = np.ones(len(x), dtype=bool)
    p = None
    for _ in range(3):
        if keep.sum() < 3:
            break
        p = np.polyfit(x[keep], y[keep], 1)
        r = y - np.polyval(p, x)
        mad = np.median(np.abs(r[keep] - np.median(r[keep])))
        limit = max(5 * 1.4826 * mad, floor_us)
        keep = np.abs(r) < limit
    if p is None:
        return None, keep, None
    return p, keep, y - np.polyval(p, x)


def pair_events(a_rows, b_rows):
    """Match A and B events that reached the laptop within PAIR_WINDOW_US of each other."""
    b_sorted = sorted(b_rows, key=lambda r: r[0])
    used = set()
    pairs = []
    for rx_a, t_a in sorted(a_rows, key=lambda r: r[0]):
        best, best_d = None, PAIR_WINDOW_US
        for j, (rx_b, t_b) in enumerate(b_sorted):
            if j in used:
                continue
            d = abs(rx_a - rx_b)
            if d < best_d:
                best, best_d = j, d
        if best is not None:
            used.add(best)
            pairs.append((t_a, b_sorted[best][1]))
    return pairs


def analyze(args):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = []

    def say(s=""):
        print(s)
        out.append(s)

    # ------------------------ Network delay ------------------------
    pings = {"A": [], "B": []}
    lost = {"A": 0, "B": 0}
    ping_file = RESULTS / "pings.csv"
    if ping_file.exists():
        with open(ping_file) as fh:
            for r in csv.DictReader(fh):
                if r["rtt_us"] == "":
                    lost[r["board"]] += 1
                else:
                    pings[r["board"]].append((int(r["t1"]), float(r["rtt_us"]), float(r["offset_us"])))

    say("=" * 60)
    say("NETWORK DELAY (one-way = RTT / 2)")
    say("=" * 60)
    fig1, ax1 = plt.subplots(figsize=(8, 4.5))
    fig2, ax2 = plt.subplots(figsize=(9, 4.5))
    t_start = min([p[0] for b in pings.values() for p in b], default=0)
    for name, rows in pings.items():
        if not rows:
            say(f"Board {name}: no ping data")
            continue
        arr = np.array(rows)
        d = arr[:, 1] / 2 / 1000          # one-way delay in ms
        total = len(rows) + lost[name]
        say(f"Board {name}: {len(rows)} replies, {lost[name]} lost ({100 * lost[name] / total:.1f}%)")
        say(f"   min {d.min():.2f} ms | median {np.median(d):.2f} | mean {d.mean():.2f} | "
            f"std {d.std():.2f} | p95 {np.percentile(d, 95):.2f} | p99 {np.percentile(d, 99):.2f}")
        ax1.hist(d, bins=60, range=(0, np.percentile(d, 99)), alpha=0.6, label=f"Board {name}")
        ax2.plot((arr[:, 0] - t_start) / 1e6 / 60, d, ".", ms=2, alpha=0.6, label=f"Board {name}")
    ax1.set_xlabel("one-way delay (ms)")
    ax1.set_ylabel("count")
    ax1.set_title("Network delay: laptop <-> ESP32")
    ax1.legend()
    fig1.tight_layout()
    fig1.savefig(RESULTS / "delay_histogram.png", dpi=150)
    ax2.set_xlabel("time (min)")
    ax2.set_ylabel("one-way delay (ms)")
    ax2.set_title("Network delay over time")
    ax2.legend()
    fig2.tight_layout()
    fig2.savefig(RESULTS / "delay_over_time.png", dpi=150)

    # Ping method: each board vs laptop, then A minus B
    say("")
    say("=" * 60)
    say("CLOCK DRIFT FROM PINGS (uses the fastest 25% of pings)")
    say("=" * 60)
    ping_slopes = {}
    fig4, ax4 = plt.subplots(figsize=(9, 4.5))
    for name, rows in pings.items():
        if len(rows) < 10:
            continue
        arr = np.array(rows)
        fast = arr[:, 1] <= np.percentile(arr[:, 1], 25)
        x = (arr[fast, 0] - t_start) / 1e6
        y = arr[fast, 2]
        p, keep, r = robust_line_fit(x, y)
        if p is None:
            continue
        ping_slopes[name] = p[0]
        say(f"   board {name} vs laptop: drift {p[0]:+.2f} ppm")
        ax4.plot(x / 60, (y - p[1]) / 1000, ".", ms=2, alpha=0.5, label=f"Board {name} (fast pings)")
        ax4.plot(x / 60, (np.polyval(p, x) - p[1]) / 1000, "-", lw=1.5)
    if len(ping_slopes) == 2:
        say(f"   A minus B from pings: {ping_slopes['A'] - ping_slopes['B']:+.2f} ppm")
    ax4.set_xlabel("time (min)")
    ax4.set_ylabel("board clock - laptop clock (ms, start removed)")
    ax4.set_title("Ping method: each board's drift vs the laptop")
    ax4.legend()
    fig4.tight_layout()
    fig4.savefig(RESULTS / "ping_offsets.png", dpi=150)

    # ------------------------ Events ------------------------
    ev = {(n, t): [] for n in "AB" for t in (EV_SOUND, EV_GPIO)}
    ev_file = RESULTS / "events.csv"
    if ev_file.exists():
        with open(ev_file) as fh:
            for r in csv.DictReader(fh):
                key = (r["board"], int(r["type"]))
                if key in ev:
                    ev[key].append((int(r["gw_rx_us"]), int(r["t_us"])))

    sound_pairs = pair_events(ev[("A", EV_SOUND)], ev[("B", EV_SOUND)])
    gpio_pairs = pair_events(ev[("A", EV_GPIO)], ev[("B", EV_GPIO)])

    all_tA = [p[0] for p in sound_pairs + gpio_pairs]
    n_sound = {n: len(ev[(n, EV_SOUND)]) for n in "AB"}
    say("")
    say(f"Sounds heard: board A {n_sound['A']}, board B {n_sound['B']}")
    if not all_tA:
        say("No A+B pairs (normal with only one board) - skipping A-vs-B drift.")
        (RESULTS / "summary.txt").write_text("\n".join(out) + "\n")
        print(f"\nSaved plots + summary.txt in {RESULTS.resolve()}")
        return
    t0 = min(all_tA)

    def to_xy(pairs):
        a = np.array(pairs, dtype=np.int64)
        x = (a[:, 0] - t0) / 1e6                # seconds on A's clock
        y = (a[:, 0] - a[:, 1]).astype(float)   # A clock minus B clock (us)
        return x, y

    say("")
    say("=" * 60)
    say("CLOCK OFFSET + DRIFT BETWEEN BOARD A AND BOARD B")
    say("(drift in ppm = microseconds gained per second)")
    say("=" * 60)

    results = {}
    for label, pairs in (("Sound (claps/clicks)", sound_pairs), ("Ground-truth wire", gpio_pairs)):
        if len(pairs) < 3:
            say(f"{label}: only {len(pairs)} pairs - need at least 3")
            continue
        x, y = to_xy(pairs)
        p, keep, r = robust_line_fit(x, y)
        if p is None:
            continue
        results[label] = (x, y, p, keep, r)
        say(f"{label}: {keep.sum()} of {len(pairs)} pairs used ({(~keep).sum()} thrown out)")
        say(f"   drift  = {p[0]:+.2f} ppm   ({p[0] * 3.6:+.1f} ms per hour)")
        say(f"   offset at start = {p[1] / 1000:+.3f} ms")
        say(f"   scatter around the line (std) = {r[keep].std():.0f} us")

    # Sound vs ground truth = how accurate the sensing method is
    if "Sound (claps/clicks)" in results and "Ground-truth wire" in results:
        xs, ys, _, ks, _ = results["Sound (claps/clicks)"]
        pg = results["Ground-truth wire"][2]
        err = ys[ks] - np.polyval(pg, xs[ks])
        say("")
        say("SOUND METHOD vs GROUND TRUTH (the accuracy result)")
        say(f"   average error = {err.mean():+.0f} us  (fixed bias: mic distance, mic delay)")
        say(f"   error std     = {err.std():.0f} us  (random error per clap)")
        say(f"   drift difference = {results['Sound (claps/clicks)'][2][0] - pg[0]:+.2f} ppm")

    # ------------------------ Offset plot ------------------------
    base = None
    for lab in ("Ground-truth wire", "Sound (claps/clicks)"):
        if lab in results:
            base = results[lab][2][1]
            break
    fig3, ax3 = plt.subplots(figsize=(9, 5))
    styles = {"Sound (claps/clicks)": ("tab:blue", "o"), "Ground-truth wire": ("tab:orange", "s")}
    for lab, (x, y, p, keep, r) in results.items():
        c, m = styles[lab]
        ax3.plot(x[keep] / 60, (y[keep] - base) / 1000, m, color=c, ms=4, alpha=0.7, label=f"{lab}")
        if (~keep).any():
            ax3.plot(x[~keep] / 60, (y[~keep] - base) / 1000, "x", color=c, ms=6, label=f"{lab} (thrown out)")
        xx = np.linspace(x.min(), x.max(), 100)
        ax3.plot(xx / 60, (np.polyval(p, xx) - base) / 1000, "-", color=c, lw=1.5,
                 label=f"{lab} fit: {p[0]:+.2f} ppm")
    ax3.set_xlabel("time (min)")
    ax3.set_ylabel("A clock - B clock (ms, starting value removed)")
    ax3.set_title("Clock offset between the two ESP32s")
    ax3.legend(fontsize=8)
    fig3.tight_layout()
    fig3.savefig(RESULTS / "offset_A_minus_B.png", dpi=150)

    (RESULTS / "summary.txt").write_text("\n".join(out) + "\n")
    print(f"\nSaved plots + summary.txt in {RESULTS.resolve()}")


# ======================================================================
def main():
    ap = argparse.ArgumentParser(description="Time sync gateway (laptop)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="collect data")
    r.add_argument("--minutes", type=float, default=10, help="how long to run (default 10)")
    r.add_argument("--clicks", action="store_true", help="play a click every few seconds (Mac)")
    r.add_argument("--click-period", type=float, default=5.0, help="seconds between clicks (default 5)")
    r.add_argument("--ping-interval", type=float, default=0.25,
                   help="seconds between pings (default 0.25 -> each board ~2 per second)")
    sub.add_parser("analyze", help="make stats + plots from results/")
    args = ap.parse_args()
    if args.cmd == "run":
        run(args)
    else:
        analyze(args)


if __name__ == "__main__":
    main()
