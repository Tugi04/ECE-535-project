# replicate_fig6.py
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

N_W = 100               # 50 ms at 2 kHz (matches HAEST's 54 ms window at 44.1 kHz)
TRAIN_STRIDE = 16
EPOCHS = 40
BATCH_SIZE = 512
LR = 3e-4
TEST_SLICE_SEC = 60
MAD_K = 8.0             # Rejects noise-floor blips while keeping all real acoustic events
SAVGOL_WIN = 101        # Paper footnote 2 (matches N_W=100 without multi-bump plateau)
SAVGOL_POLY = 7
BOARD_LABELS = {0: "nRF52 DK", 1: "SparkFun ESP32", 2: "ESP32-WROOM"}

# --- 1. Load & Normalize Both Streams to [-1, 1] ---
with np.load(os.path.join(DATA_DIR, "dual_recording.npz")) as d:
    fs = int(d["sample_rate"])
    board_a_id = int(d["board_a_id"])
    board_b_id = int(d["board_b_id"])
    a_samples = d["a_samples"]
    b_samples = d["b_samples"]
    a_dev = d["a_dev_ts"].astype(np.int64)
    b_dev = d["b_dev_ts"].astype(np.int64)
    a_gw = d["a_gw_ts"].astype(np.int64)
    b_gw = d["b_gw_ts"].astype(np.int64)

label_a = BOARD_LABELS.get(board_a_id, f"Board {board_a_id}")
label_b = BOARD_LABELS.get(board_b_id, f"Board {board_b_id}")

def normalize(x):
    x = x.astype(np.float32)
    c = x - np.mean(x)
    return c / (np.max(np.abs(c)) + 1e-8)

def mad_threshold(x, k):
    med = np.median(x)
    robust_sigma = 1.4826 * np.median(np.abs(x - med))
    return med + k * robust_sigma

a_norm = normalize(a_samples)
b_norm = normalize(b_samples)

# Find overlapping wall-clock window (gw_ts used ONLY to align the visual plot rows)
t_end_us   = min(a_gw[-1], b_gw[-1])
t_split_us = t_end_us - int(TEST_SLICE_SEC * 1e6)

a_train = a_norm[a_gw < t_split_us]
b_train = b_norm[b_gw < t_split_us]

a_test_mask = (a_gw >= t_split_us) & (a_gw <= t_end_us)
b_test_mask = (b_gw >= t_split_us) & (b_gw <= t_end_us)

a_test = a_norm[a_test_mask]
b_test = b_norm[b_test_mask]
a_test_dev = a_dev[a_test_mask]
b_test_dev = b_dev[b_test_mask]
a_test_t = (a_gw[a_test_mask] - t_split_us) / 1e6
b_test_t = (b_gw[b_test_mask] - t_split_us) / 1e6

# Pool training windows from BOTH boards
w_a = np.lib.stride_tricks.sliding_window_view(a_train, N_W)[::TRAIN_STRIDE]
w_b = np.lib.stride_tricks.sliding_window_view(b_train, N_W)[::TRAIN_STRIDE]
train_windows = np.vstack([w_a, w_b])

loader = DataLoader(
    TensorDataset(torch.from_numpy(np.ascontiguousarray(train_windows))),
    batch_size=BATCH_SIZE,
    shuffle=True,
)

# --- 2. Train Shared HAEST Audio Autoencoder ---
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

print(f"Training shared encoder on {len(train_windows)} windows ({label_a} + {label_b})...")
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
    if epoch % 15 == 0 or epoch == 1:
        print(f"  Epoch {epoch:3d}/{EPOCHS} | MSE Loss: {total_loss / len(train_windows):.6f}")

torch.save(model.encoder.state_dict(), os.path.join(OUTPUTS_DIR, "haest_dual_encoder.pt"))

# --- 3. Run Inference + Post-Processing on Both Sensors ---
def detect_events(audio, dev_ts_us, plot_t_axis):
    model.eval()
    wins = np.lib.stride_tricks.sliding_window_view(audio, N_W)
    encs = []
    with torch.no_grad():
        for i in range(0, len(wins), 1024):
            b = torch.from_numpy(np.ascontiguousarray(wins[i : i + 1024])).to(device)
            encs.append(model.encoder(b).cpu().numpy())
    f = np.vstack(encs)

    diff = np.linalg.norm(f[1:] - f[:-1], axis=1)
    fnorm = np.linalg.norm(f, axis=1)
    d_raw = diff / (np.sqrt(fnorm[1:] * fnorm[:-1]) + 1e-8)

    d_smooth = savgol_filter(d_raw, window_length=SAVGOL_WIN, polyorder=SAVGOL_POLY)
    final_scores = np.gradient(d_smooth)
    final_scores[:SAVGOL_WIN] = 0.0
    final_scores[-SAVGOL_WIN:] = 0.0

    t_sc = plot_t_axis[N_W : N_W + len(d_raw)]
    dev_sc_us = dev_ts_us[N_W : N_W + len(d_raw)]

    raw_thresh   = mad_threshold(d_raw, MAD_K)
    final_thresh = mad_threshold(final_scores, MAD_K)

    raw_peaks, _   = find_peaks(d_raw, height=raw_thresh, distance=int(0.4 * fs))
    final_peaks, _ = find_peaks(final_scores, height=final_thresh, distance=int(0.4 * fs))

    return t_sc, dev_sc_us, d_raw, final_scores, raw_peaks, final_peaks

a_t_sc, a_dev_sc, a_raw_d, a_fin, a_rp, a_fp = detect_events(a_test, a_test_dev, a_test_t)
b_t_sc, b_dev_sc, b_raw_d, b_fin, b_rp, b_fp = detect_events(b_test, b_test_dev, b_test_t)

print(f"{label_a} Final Event Local Timestamps (us): {a_dev_sc[a_fp]}")
print(f"{label_b} Final Event Local Timestamps (us): {b_dev_sc[b_fp]}")
print(f"{label_a} Final Event Rel. Local Times (s):  {np.round((a_dev_sc[a_fp] - a_test_dev[0]) / 1e6, 4)}")
print(f"{label_b} Final Event Rel. Local Times (s):  {np.round((b_dev_sc[b_fp] - b_test_dev[0]) / 1e6, 4)}")

# --- 4. Plot 2x3 Grid (Replicating HAEST Figure 6) ---
fig, axes = plt.subplots(2, 3, figsize=(15, 6), sharex="col")
rows = [
    (f"Sensor #1 ({label_a})", a_test_t, a_test, a_t_sc, a_raw_d, a_fin, a_rp, a_fp),
    (f"Sensor #2 ({label_b})", b_test_t, b_test, b_t_sc, b_raw_d, b_fin, b_rp, b_fp),
]

col_titles = ["Audio Data Stream", "Raw Distance Scores", "Final Scores (1st Derivative)"]

for r_idx, (label, t_a, a, t_s, d_r, d_f, rp, fp) in enumerate(rows):
    axes[r_idx, 0].plot(t_a, a, lw=0.6)
    axes[r_idx, 0].set_ylabel(label, fontweight="bold")
    axes[r_idx, 0].grid(True, alpha=0.3)

    axes[r_idx, 1].plot(t_s, d_r, lw=0.7, color="tab:orange")
    axes[r_idx, 1].plot(t_s[rp], d_r[rp], "ro", ms=5)
    axes[r_idx, 1].grid(True, alpha=0.3)

    axes[r_idx, 2].plot(t_s, d_f, lw=0.8, color="tab:green")
    axes[r_idx, 2].plot(t_s[fp], d_f[fp], "rx", ms=7, mew=2)
    axes[r_idx, 2].grid(True, alpha=0.3)

for c_idx, title in enumerate(col_titles):
    axes[0, c_idx].set_title(title, fontweight="bold")
    axes[1, c_idx].set_xlabel("Time (s)")

plt.tight_layout()
plt.savefig(os.path.join(OUTPUTS_DIR, "haest_figure6_replication.png"), dpi=150)
plt.show()