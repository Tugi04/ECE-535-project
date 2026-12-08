# test_and_listen.py
import os
import numpy as np
import torch
import torch.nn as nn
from scipy.io.wavfile import write as write_wav
from scipy.signal import resample, savgol_filter, find_peaks
import winsound

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUTS_DIR, exist_ok=True)

N_W = 100                    # 50 ms at 2 kHz — matches replicate_fig6.py & sync_clocks_haest.py
SAVGOL_WIN = 101
SAVGOL_POLY = 7
MAD_K = 8.0                  # Matches replicate_fig6.py and sync_clocks_haest.py
MATCH_TOL_MS = 250.0         # Gateway pairing window to check mutual events
FALSE_WIN_SEC = 1.5          # HAEST Section IV-E rolling-window false event filter

CHANNEL = "a"                # "a" = Board A, "b" = Board B
START_SEC = None             # e.g. 90.0 for 90s..120s, or None for the last SLICE_SEC
SLICE_SEC = 30               # Set to 60 to match replicate_fig6.py's test slice
MARK_EVENTS_WITH_BEEP = True # Plays a soft ping 150 ms AFTER each counted event
PLAY_EVENT_CLIPS = False     # True = play short 1.0s clips around EVERY detected event in the full recording

BOARD_LABELS = {0: "nRF52 DK", 1: "SparkFun ESP32", 2: "ESP32-WROOM"}


def normalize(x):
    x = x.astype(np.float32)
    c = x - np.mean(x)
    return c / (np.max(np.abs(c)) + 1e-8)


def mad_threshold(x, k):
    med = np.median(x)
    robust_sigma = 1.4826 * np.median(np.abs(x - med))
    return med + k * robust_sigma


def detect_board_events(encoder, audio_norm, fs):
    wins = np.lib.stride_tricks.sliding_window_view(audio_norm, N_W)
    encs = []
    with torch.no_grad():
        for i in range(0, len(wins), 2048):
            b = torch.from_numpy(np.ascontiguousarray(wins[i : i + 2048]))
            encs.append(encoder(b).numpy())
    f = np.vstack(encs)

    diff_norm = np.linalg.norm(f[1:] - f[:-1], axis=1)
    f_norm = np.linalg.norm(f, axis=1)
    d_raw = diff_norm / (np.sqrt(f_norm[1:] * f_norm[:-1]) + 1e-8)

    d_smooth = savgol_filter(d_raw, window_length=SAVGOL_WIN, polyorder=SAVGOL_POLY)
    final_scores = np.gradient(d_smooth)
    final_scores[:SAVGOL_WIN] = 0.0
    final_scores[-SAVGOL_WIN:] = 0.0

    thresh = mad_threshold(final_scores, MAD_K)
    peaks, _ = find_peaks(final_scores, height=thresh, distance=int(0.4 * fs))
    return peaks + N_W  # Sample indices into audio_norm


def classify_mutual_status(sel_gw, other_gw):
    """Tag each detected event on the selected board as:
    'MUTUAL (kept)', 'MUTUAL (dropped by IV-E)', or 'single-board only'."""
    tol_us = int(MATCH_TOL_MS * 1000)
    win_us = FALSE_WIN_SEC * 1e6

    mutual_times = []
    matched_sel_indices = set()
    for i, t_s in enumerate(sel_gw):
        hits = np.where(np.abs(other_gw - t_s) <= tol_us)[0]
        if len(hits) > 0:
            matched_sel_indices.add(i)
            for j in hits:
                mutual_times.append((0.5 * (t_s + other_gw[j]), i))

    mutual_times.sort(key=lambda x: x[0])
    kept_sel_indices = set()
    n = len(mutual_times)
    for k in range(n):
        t_k, idx_i = mutual_times[k]
        ok_prev = (k == 0) or ((t_k - mutual_times[k - 1][0]) > win_us)
        ok_next = (k == n - 1) or ((mutual_times[k + 1][0] - t_k) > win_us)
        if ok_prev and ok_next:
            kept_sel_indices.add(idx_i)

    status = []
    for i in range(len(sel_gw)):
        if i in kept_sel_indices:
            status.append("MUTUAL (kept)")
        elif i in matched_sel_indices:
            status.append("MUTUAL (dropped by IV-E)")
        else:
            status.append("single-board only")
    return status


def add_event_beeps(audio_16k, rel_times_s, statuses, fs_out=16000):
    """Overlay a gentle 50 ms ping 150 ms AFTER each event onset so you hear
    the original sound first, followed immediately by a confirmation tone:
      - High ping (1400 Hz): mutual event kept by HAEST IV-E filter
      - Mid ping  (1000 Hz): mutual event dropped by IV-E filter
      - Low ping  ( 650 Hz): single-board-only event
    """
    out = audio_16k.astype(np.float64) * 0.85
    beep_len = int(0.050 * fs_out)
    t_b = np.arange(beep_len) / fs_out
    env = np.hanning(beep_len)

    freq_map = {
        "MUTUAL (kept)": 1400.0,
        "MUTUAL (dropped by IV-E)": 1000.0,
        "single-board only": 650.0,
    }
    for t_s, st in zip(rel_times_s, statuses):
        start = int((t_s + 0.15) * fs_out)
        end = min(start + beep_len, len(out))
        if start < 0 or start >= len(out):
            continue
        freq = freq_map.get(st, 1000.0)
        tone = 0.25 * env[: end - start] * np.sin(2.0 * np.pi * freq * t_b[: end - start])
        out[start:end] += tone
    return np.clip(out, -1.0, 1.0)


def save_wav_16k(path, clip_2k, fs_in=2000):
    ratio = 16000 // fs_in
    clip_16k = resample(clip_2k, len(clip_2k) * ratio)
    clip_int16 = np.clip(clip_16k * 32767, -32768, 32767).astype(np.int16)
    write_wav(path, 16000, clip_int16)
    return clip_16k


# 1. Load dual_recording.npz
with np.load(os.path.join(DATA_DIR, "dual_recording.npz")) as data:
    fs = int(data["sample_rate"])
    board_a_id = int(data["board_a_id"])
    board_b_id = int(data["board_b_id"])
    a_norm = normalize(data["a_samples"])
    b_norm = normalize(data["b_samples"])
    a_dev = data["a_dev_ts"].astype(np.int64)
    b_dev = data["b_dev_ts"].astype(np.int64)
    a_gw = data["a_gw_ts"].astype(np.int64)
    b_gw = data["b_gw_ts"].astype(np.int64)

if CHANNEL.lower() == "a":
    sel_norm, sel_dev, sel_gw, sel_id = a_norm, a_dev, a_gw, board_a_id
    other_norm, other_gw = b_norm, b_gw
else:
    sel_norm, sel_dev, sel_gw, sel_id = b_norm, b_dev, b_gw, board_b_id
    other_norm, other_gw = a_norm, a_gw

sel_label = f"Board {sel_id} ({BOARD_LABELS.get(sel_id, '?')})"

# 2. Load saved dual encoder and detect events across the full recording
encoder = nn.Sequential(
    nn.Linear(N_W, N_W // 2),
    nn.LeakyReLU(0.01),
    nn.Linear(N_W // 2, max(N_W // 10, 8)),
    nn.LeakyReLU(0.01),
)
encoder.load_state_dict(
    torch.load(os.path.join(OUTPUTS_DIR, "haest_dual_encoder.pt"), map_location="cpu")
)
encoder.eval()

sel_event_idx = detect_board_events(encoder, sel_norm, fs)
other_event_idx = detect_board_events(encoder, other_norm, fs)
all_statuses = classify_mutual_status(sel_gw[sel_event_idx], other_gw[other_event_idx])

print(f"Loaded dual_recording.npz | Selected: {sel_label} ({len(sel_norm) / fs:.1f}s)")
print(f"Total detected events on {sel_label}: {len(sel_event_idx)}")

if PLAY_EVENT_CLIPS:
    # Play a 1.0 s clip around each detected event in the full recording
    half = int(0.5 * fs)
    clip_path = os.path.join(OUTPUTS_DIR, "test_event_clip.wav")
    for k, (idx, st) in enumerate(zip(sel_event_idx, all_statuses), start=1):
        i0 = max(0, idx - half)
        i1 = min(len(sel_norm), idx + half)
        t_full = idx / fs
        print(f"  Event #{k:2d} | t = {t_full:6.2f}s | dev_ts = {sel_dev[idx]} us | {st}")
        save_wav_16k(clip_path, sel_norm[i0:i1], fs_in=fs)
        winsound.PlaySound(clip_path, winsound.SND_FILENAME)
else:
    # Pick the continuous listening slice
    if START_SEC is None:
        i0 = max(0, len(sel_norm) - SLICE_SEC * fs)
        i1 = len(sel_norm)
    else:
        i0 = int(START_SEC * fs)
        i1 = min(len(sel_norm), i0 + SLICE_SEC * fs)

    clip = sel_norm[i0:i1]
    in_slice = [
        (idx, st) for idx, st in zip(sel_event_idx, all_statuses) if i0 <= idx < i1
    ]
    rel_times = [(idx - i0) / fs for idx, _ in in_slice]
    slice_statuses = [st for _, st in in_slice]

    print(f"Slice: {i0 / fs:.1f}s .. {i1 / fs:.1f}s ({len(clip) / fs:.1f}s) | {len(in_slice)} event(s) in slice:")
    for k, ((idx, st), t_rel) in enumerate(zip(in_slice, rel_times), start=1):
        print(f"  #{k:2d} | slice t = {t_rel:6.3f}s (full t = {idx / fs:6.2f}s) | {st}")

    clean_wav = os.path.join(OUTPUTS_DIR, "test_slice.wav")
    clip_16k = save_wav_16k(clean_wav, clip, fs_in=fs)

    if MARK_EVENTS_WITH_BEEP:
        marked_16k = add_event_beeps(clip_16k, rel_times, slice_statuses, fs_out=16000)
        marked_wav = os.path.join(OUTPUTS_DIR, "test_slice_events.wav")
        write_wav(marked_wav, 16000, np.clip(marked_16k * 32767, -32768, 32767).astype(np.int16))
        print(
            f"Saved {clean_wav} (clean) and {marked_wav} (beeps: 1400Hz=mutual kept, "
            "1000Hz=IV-E dropped, 650Hz=single-board) — playing marked audio..."
        )
        winsound.PlaySound(marked_wav, winsound.SND_FILENAME)
    else:
        print(f"Saved {clean_wav} — playing now...")
        winsound.PlaySound(clean_wav, winsound.SND_FILENAME)
