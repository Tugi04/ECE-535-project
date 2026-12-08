# train_and_detect_haest.py
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from scipy.signal import savgol_filter, find_peaks
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUTS_DIR, exist_ok=True)

# --- Hyperparameters ---
N_W = 400               # 200 ms at 2 kHz (change to 2400 to match paper verbatim)
TRAIN_STRIDE = 16       # Stride between training windows (keeps CPU training fast)
EPOCHS = 60             # Increase to 200 to match Appendix A verbatim
BATCH_SIZE = 256
LR = 1e-4               # Paper uses 1e-5 for 200 epochs
TEST_SLICE_SEC = 15     # Plot the last 15 seconds at full sample-by-sample resolution
MAD_K = 4.5             # Robust MAD threshold multiplier

# --- 1. Load and Normalize to [-1, 1] ---
with np.load(os.path.join(DATA_DIR, "nrf52_recording.npz")) as data:
    raw = data["samples"].astype(np.float32)
    fs = int(data["sample_rate"])

centered = raw - np.mean(raw)
audio_norm = centered / (np.max(np.abs(centered)) + 1e-8)

# Split: train on first ~85%, visualize event detection on last TEST_SLICE_SEC
test_len = min(TEST_SLICE_SEC * fs, len(audio_norm) // 3)
train_audio = audio_norm[:-test_len]
test_audio = audio_norm[-test_len:]

# Build strided sliding windows for training
train_windows = np.lib.stride_tricks.sliding_window_view(train_audio, N_W)[::TRAIN_STRIDE]
train_tensor = torch.from_numpy(np.ascontiguousarray(train_windows))
loader = DataLoader(TensorDataset(train_tensor), batch_size=BATCH_SIZE, shuffle=True)

# --- 2. HAEST Autoencoder Architecture (Appendix A) ---
class HAESTAutoencoder(nn.Module):
    def __init__(self, n_w):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_w, n_w // 2),
            nn.LeakyReLU(0.01),
            nn.Linear(n_w // 2, max(n_w // 10, 8)),
            nn.LeakyReLU(0.01),
        )
        self.decoder = nn.Sequential(
            nn.Linear(max(n_w // 10, 8), n_w // 2),
            nn.LeakyReLU(0.01),
            nn.Linear(n_w // 2, n_w),
            nn.Tanh(),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = HAESTAutoencoder(N_W).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
criterion = nn.MSELoss()

print(f"Training on {len(train_windows)} windows (N_w={N_W}) using {device}...")
model.train()
for epoch in range(1, EPOCHS + 1):
    total_loss = 0.0
    for (batch,) in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        loss = criterion(model(batch), batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(batch)
    if epoch % 10 == 0 or epoch == 1:
        print(f"  Epoch {epoch:3d}/{EPOCHS} | MSE Loss: {total_loss / len(train_windows):.6f}")

encoder_out_path = os.path.join(OUTPUTS_DIR, "haest_audio_encoder.pt")
torch.save(model.encoder.state_dict(), encoder_out_path)
print(f"Saved trained encoder to {encoder_out_path}")

# --- 3. Inference: Compute Latent Distance Scores d_t (Section IV-A) ---
model.eval()
test_windows = np.lib.stride_tricks.sliding_window_view(test_audio, N_W)  # stride = 1

encodings = []
with torch.no_grad():
    for i in range(0, len(test_windows), 1024):
        batch = torch.from_numpy(np.ascontiguousarray(test_windows[i : i + 1024])).to(device)
        encodings.append(model.encoder(batch).cpu().numpy())
f = np.vstack(encodings)

# d_t = ||f_t - f_{t-1}||_2 / sqrt(||f_t||_2 * ||f_{t-1}||_2)
diff_norm = np.linalg.norm(f[1:] - f[:-1], axis=1)
f_norm = np.linalg.norm(f, axis=1)
d_raw = diff_norm / (np.sqrt(f_norm[1:] * f_norm[:-1]) + 1e-8)

# --- 4. Error Reduction: Savitzky-Golay Low-Pass + 1st-Order Derivative (Section IV-F) ---
# Paper footnote 2: 7th-order polynomial, window size = 101 data points
d_smooth = savgol_filter(d_raw, window_length=101, polyorder=7)
final_scores = np.gradient(d_smooth)
final_scores[:50] = 0.0
final_scores[-50:] = 0.0

# Local maxima of final_scores = detected event timestamps
# (distance=int(0.3*fs) enforces a 300 ms refractory gap for single-sensor plotting)
med = np.median(final_scores)
robust_sigma = 1.4826 * np.median(np.abs(final_scores - med))
peak_thresh = med + MAD_K * robust_sigma
peaks, _ = find_peaks(final_scores, height=peak_thresh, distance=int(0.3 * fs))

# Align time axes: d_raw[m] corresponds to audio sample index (m + N_W)
t_audio = np.arange(len(test_audio)) / fs
t_scores = np.arange(N_W, N_W + len(d_raw)) / fs
event_times = t_scores[peaks]
print(f"Detected {len(event_times)} events at: {np.round(event_times, 3)} s")

# --- 5. Plot (Replicates HAEST Figure 6) ---
fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True)

axes[0].plot(t_audio, test_audio, lw=0.7)
for et in event_times:
    axes[0].axvline(et, color="red", ls="--", lw=1.0, alpha=0.8)
axes[0].set_title("1. Normalized Audio Waveform [-1, 1] + Detected Event Onsets")
axes[0].set_ylabel("Amplitude")
axes[0].grid(True, alpha=0.3)

axes[1].plot(t_scores, d_raw, lw=0.6, alpha=0.5, label="Raw Distance Score (d_t)")
axes[1].plot(t_scores, d_smooth, lw=1.3, color="tab:orange", label="Savitzky-Golay (win=101, poly=7)")
axes[1].set_title("2. Raw vs. Low-Pass Filtered Latent Distance Scores")
axes[1].set_ylabel("Distance")
axes[1].legend(loc="upper right")
axes[1].grid(True, alpha=0.3)

axes[2].plot(t_scores, final_scores, lw=1.0, color="tab:green", label="1st-Order Derivative")
axes[2].plot(event_times, final_scores[peaks], "rx", ms=8, mew=2, label="Detected Events")
axes[2].axhline(peak_thresh, color="gray", ls=":", lw=1.0, label="Threshold")
axes[2].set_title("3. Final Scores (First-Order Derivative of Smoothed Distance)")
axes[2].set_xlabel("Time (seconds)")
axes[2].set_ylabel("d(score)/dt")
axes[2].legend(loc="upper right")
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()