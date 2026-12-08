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

N_W = 400
START_SEC = None   # Set e.g. 30.0 to inspect 30s..45s, or None for the last 15s
SLICE_SEC = 15
MAD_K = 4.5

# 1. Load recording and pick the slice
with np.load(os.path.join(DATA_DIR, "nrf52_recording.npz")) as data:
    raw = data["samples"].astype(np.float32)
    fs = int(data["sample_rate"])

centered = raw - np.mean(raw)
audio_norm = centered / (np.max(np.abs(centered)) + 1e-8)

if START_SEC is None:
    clip = audio_norm[-SLICE_SEC * fs :]
else:
    i0 = int(START_SEC * fs)
    clip = audio_norm[i0 : i0 + SLICE_SEC * fs]

# 2. Save playable 16 kHz WAV (upsampled 8x for Windows playback compatibility)
clip_16k = resample(clip, len(clip) * 8)
clip_int16 = np.clip(clip_16k * 32767, -32768, 32767).astype(np.int16)
wav_path = os.path.join(OUTPUTS_DIR, "test_slice.wav")
write_wav(wav_path, 16000, clip_int16)
print(f"Saved {wav_path} — playing now...")
winsound.PlaySound(wav_path, winsound.SND_FILENAME)

# 3. Reload the saved encoder and run event detection (no retraining needed)
encoder = nn.Sequential(
    nn.Linear(N_W, N_W // 2),
    nn.LeakyReLU(0.01),
    nn.Linear(N_W // 2, max(N_W // 10, 8)),
    nn.LeakyReLU(0.01),
)
encoder.load_state_dict(torch.load(os.path.join(OUTPUTS_DIR, "haest_audio_encoder.pt"), map_location="cpu"))
encoder.eval()

windows = np.lib.stride_tricks.sliding_window_view(clip, N_W)
with torch.no_grad():
    f = encoder(torch.from_numpy(np.ascontiguousarray(windows))).numpy()

diff_norm = np.linalg.norm(f[1:] - f[:-1], axis=1)
f_norm = np.linalg.norm(f, axis=1)
d_raw = diff_norm / (np.sqrt(f_norm[1:] * f_norm[:-1]) + 1e-8)

d_smooth = savgol_filter(d_raw, window_length=101, polyorder=7)
final_scores = np.gradient(d_smooth)
final_scores[:50] = 0.0   # Trim filter boundary edge artifact (the small spike near t=0.2s)
final_scores[-50:] = 0.0

med = np.median(final_scores)
robust_sigma = 1.4826 * np.median(np.abs(final_scores - med))
thresh = med + MAD_K * robust_sigma
peaks, _ = find_peaks(final_scores, height=thresh, distance=int(0.3 * fs))
event_times = (peaks + N_W) / fs
print(f"Detected {len(event_times)} events at: {np.round(event_times, 3)} s")