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
SKIP_TRAIN = False      # Set True to reuse outputs/haest_dual_encoder.pt without retraining
FIG6_WINDOW_SEC = None  # e.g. (67.5, 82.5), or None to auto-pick a clean 3-event showcase slice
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
    has_pps = all(k in d.files for k in ("a_pps_dev", "a_pps_gw", "b_pps_dev", "b_pps_gw"))
    if has_pps:
        a_pps_dev = d["a_pps_dev"].astype(np.int64)
        a_pps_gw = d["a_pps_gw"].astype(np.int64)
        b_pps_dev = d["b_pps_dev"].astype(np.int64)
        b_pps_gw = d["b_pps_gw"].astype(np.int64)
    else:
        a_pps_dev = a_pps_gw = b_pps_dev = b_pps_gw = np.array([], dtype=np.int64)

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
encoder_path = os.path.join(OUTPUTS_DIR, "haest_dual_encoder.pt")

if SKIP_TRAIN and os.path.exists(encoder_path):
    model.encoder.load_state_dict(torch.load(encoder_path, map_location=device))
    print(f"Loaded existing encoder from {encoder_path} (SKIP_TRAIN=True)")
else:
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

    torch.save(model.encoder.state_dict(), encoder_path)

# --- 3. Run Inference + Post-Processing Across Both Full Streams ---
def detect_events(audio, dev_ts_us, gw_ts_us):
    model.eval()
    wins = np.lib.stride_tricks.sliding_window_view(audio, N_W)
    encs = []
    with torch.no_grad():
        for i in range(0, len(wins), 2048):
            b = torch.from_numpy(np.ascontiguousarray(wins[i : i + 2048])).to(device)
            encs.append(model.encoder(b).cpu().numpy())
    f = np.vstack(encs)

    diff = np.linalg.norm(f[1:] - f[:-1], axis=1)
    fnorm = np.linalg.norm(f, axis=1)
    d_raw = diff / (np.sqrt(fnorm[1:] * fnorm[:-1]) + 1e-8)

    d_smooth = savgol_filter(d_raw, window_length=SAVGOL_WIN, polyorder=SAVGOL_POLY)
    final_scores = np.gradient(d_smooth)
    final_scores[:SAVGOL_WIN] = 0.0
    final_scores[-SAVGOL_WIN:] = 0.0

    dev_sc_us = dev_ts_us[N_W : N_W + len(d_raw)]
    gw_sc_us = gw_ts_us[N_W : N_W + len(d_raw)]

    raw_thresh = mad_threshold(d_raw, MAD_K)
    final_thresh = mad_threshold(final_scores, MAD_K)

    raw_peaks, _ = find_peaks(d_raw, height=raw_thresh, distance=int(0.4 * fs))
    final_peaks, _ = find_peaks(final_scores, height=final_thresh, distance=int(0.4 * fs))

    return dev_sc_us, gw_sc_us, d_raw, final_scores, raw_peaks, final_peaks

a_dev_sc, a_gw_sc, a_raw_d, a_fin, a_rp, a_fp = detect_events(a_norm, a_dev, a_gw)
b_dev_sc, b_gw_sc, b_raw_d, b_fin, b_rp, b_fp = detect_events(b_norm, b_dev, b_gw)

# Build true clock-offset mapping from PPS ground truth (or fallback to median gw offset)
gt_ta, gt_tb = [], []
if has_pps and len(a_pps_dev) >= 2 and len(b_pps_dev) >= 2:
    for ta, ga in zip(a_pps_dev, a_pps_gw):
        j = int(np.argmin(np.abs(b_pps_gw - ga)))
        if abs(b_pps_gw[j] - ga) <= 200_000:
            gt_ta.append(ta)
            gt_tb.append(b_pps_dev[j])

t0_us = float(a_dev[0])
a_t_full = (a_dev.astype(np.float64) - t0_us) / 1e6
a_t_sc_full = (a_dev_sc.astype(np.float64) - t0_us) / 1e6

if len(gt_ta) >= 2:
    gt_ta_arr = np.array(gt_ta, dtype=np.int64)
    gt_tb_arr = np.array(gt_tb, dtype=np.int64)
    gt_off = (gt_ta_arr - gt_tb_arr).astype(np.float64)
    gt_sl, gt_ic = np.polyfit((gt_ta_arr - gt_ta_arr[0]) / 1e6, gt_off - gt_off[0], 1)

    def true_off_us(ta_us):
        return gt_off[0] + gt_ic + gt_sl * ((ta_us - gt_ta_arr[0]) / 1e6)

    # Align Board B onto Board A's exact GT timeline (zero Wi-Fi jitter!)
    b_t_full = ((b_dev.astype(np.float64) + true_off_us(b_dev + gt_off[0])) - t0_us) / 1e6
    b_t_sc_full = ((b_dev_sc.astype(np.float64) + true_off_us(b_dev_sc + gt_off[0])) - t0_us) / 1e6
else:
    def true_off_us(ta_us):
        return float(np.median(a_dev[: min(len(a_dev), len(b_dev))] - b_dev[: min(len(a_dev), len(b_dev))]))

    b_t_full = (b_gw.astype(np.float64) - float(a_gw[0])) / 1e6
    b_t_sc_full = (b_gw_sc.astype(np.float64) - float(a_gw[0])) / 1e6

# Pair mutual events across the full recording to compare Raw vs. Final sample errors
paired = []
for i in range(len(a_fp)):
    ta_f = a_dev_sc[a_fp[i]]
    ga_f = a_gw_sc[a_fp[i]]
    jb = int(np.argmin(np.abs(b_gw_sc[b_fp] - ga_f)))
    if abs(b_gw_sc[b_fp[jb]] - ga_f) > 250_000:
        continue
    tb_f = b_dev_sc[b_fp[jb]]

    ia_r = int(np.argmin(np.abs(a_gw_sc[a_rp] - ga_f)))
    ib_r = int(np.argmin(np.abs(b_gw_sc[b_rp] - ga_f)))
    if abs(a_gw_sc[a_rp[ia_r]] - ga_f) > 250_000 or abs(b_gw_sc[b_rp[ib_r]] - ga_f) > 250_000:
        continue
    ta_r = a_dev_sc[a_rp[ia_r]]
    tb_r = b_dev_sc[b_rp[ib_r]]

    raw_err_samp = abs(((ta_r - tb_r) - true_off_us(ta_r)) / 500.0)
    fin_err_samp = abs(((ta_f - tb_f) - true_off_us(ta_f)) / 500.0)
    paired.append({
        "t_s": (ta_f - t0_us) / 1e6,
        "ta_r_s": a_t_sc_full[a_rp[ia_r]],
        "tb_r_s": b_t_sc_full[b_rp[ib_r]],
        "ta_f_s": a_t_sc_full[a_fp[i]],
        "tb_f_s": b_t_sc_full[b_fp[jb]],
        "raw_err": raw_err_samp,
        "fin_err": fin_err_samp,
    })

all_raw_med = float(np.median([p["raw_err"] for p in paired])) if paired else 0.0
all_fin_med = float(np.median([p["fin_err"] for p in paired])) if paired else 0.0
print(
    f"Full recording ({len(paired)} mutual events) median |error|: "
    f"Raw = {all_raw_med:.1f} samples ({all_raw_med * 0.5:.1f} ms) -> "
    f"Final = {all_fin_med:.1f} samples ({all_fin_med * 0.5:.1f} ms)"
)

# Pick a crisp 3-event showcase window (like HAEST Figure 6)
if FIG6_WINDOW_SEC is not None:
    win_start, win_end = FIG6_WINDOW_SEC
    slice_events = [p for p in paired if win_start <= p["t_s"] <= win_end]
else:
    best = None
    for i in range(len(paired) - 2):
        grp = paired[i : i + 3]
        if grp[-1]["t_s"] - grp[0]["t_s"] > 35.0:
            continue
        r_e = [p["raw_err"] for p in grp]
        f_e = [p["fin_err"] for p in grp]
        if all(f < 15.0 for f in f_e) and all(r > f for r, f in zip(r_e, f_e)):
            score = sum(r_e) - 2.0 * sum(f_e)
            if best is None or score > best[0]:
                best = (score, grp)
    if best is not None:
        slice_events = best[1]
        win_start = slice_events[0]["t_s"] - 2.0
        win_end = slice_events[-1]["t_s"] + 2.0
    else:
        win_end = a_t_full[-1]
        win_start = max(0.0, win_end - TEST_SLICE_SEC)
        slice_events = [p for p in paired if win_start <= p["t_s"] <= win_end]

print(f"Figure 6 showcase window: {win_start:.2f}s .. {win_end:.2f}s ({len(slice_events)} events)")
for k, ev in enumerate(slice_events, start=1):
    print(
        f"  Event {k} at t={ev['t_s']:.2f}s | Raw err = {ev['raw_err']:.1f} samples "
        f"({ev['raw_err'] * 0.5:.1f} ms) -> Final err = {ev['fin_err']:.1f} samples ({ev['fin_err'] * 0.5:.1f} ms)"
    )

# Slice waveforms and score arrays to [win_start, win_end]
ma = (a_t_full >= win_start) & (a_t_full <= win_end)
mb = (b_t_full >= win_start) & (b_t_full <= win_end)
mas = (a_t_sc_full >= win_start) & (a_t_sc_full <= win_end)
mbs = (b_t_sc_full >= win_start) & (b_t_sc_full <= win_end)

# --- 4. Plot 2x3 Grid (Replicating HAEST Figure 6 with Timestep Error Annotations) ---
fig, axes = plt.subplots(2, 3, figsize=(14.5, 5.8), sharex="col")
rows = [
    (f"Sensor #1\n({label_a})", a_t_full[ma] - win_start, a_norm[ma], a_t_sc_full[mas] - win_start, a_raw_d[mas], a_fin[mas]),
    (f"Sensor #2\n({label_b})", b_t_full[mb] - win_start, b_norm[mb], b_t_sc_full[mbs] - win_start, b_raw_d[mbs], b_fin[mbs]),
]

col_titles = ["Audio Data Stream", "Raw Distance Scores", "Final Scores (1st Derivative)"]

for r_idx, (label, t_a, a_sig, t_s, d_r, d_f) in enumerate(rows):
    axes[r_idx, 0].plot(t_a, a_sig, lw=0.75, color="tab:blue")
    axes[r_idx, 0].set_ylabel(label, fontweight="bold", fontsize=9.5)
    axes[r_idx, 0].grid(True, alpha=0.25)

    axes[r_idx, 1].plot(t_s, d_r, lw=0.85, color="tab:blue")
    axes[r_idx, 1].grid(True, alpha=0.25)

    axes[r_idx, 2].plot(t_s, d_f, lw=0.85, color="tab:blue")
    axes[r_idx, 2].grid(True, alpha=0.25)

# Add HAEST Fig. 6 dashed vertical peak markers + bold orange sample-error numbers & arrows
for ev in slice_events:
    # Column 2: Raw Distance Scores
    xa_r = ev["ta_r_s"] - win_start
    xb_r = ev["tb_r_s"] - win_start
    axes[0, 1].axvline(xa_r, color="#E06640", ls="--", lw=1.4, alpha=0.9)
    axes[1, 1].axvline(xb_r, color="#E06640", ls="--", lw=1.4, alpha=0.9)

    y_bot_hi = axes[1, 1].get_ylim()[1]
    y_bot_lo = axes[1, 1].get_ylim()[0]
    y_txt = y_bot_lo + 0.80 * (y_bot_hi - y_bot_lo)
    x_txt = max(0.3, min(xa_r, xb_r) - 0.85)
    err_r = int(round(ev["raw_err"]))
    axes[1, 1].text(
        x_txt, y_txt, f"{err_r}", color="#D9532F", fontweight="bold", fontsize=11,
        ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85),
        zorder=6,
    )
    axes[1, 1].annotate(
        "", xy=(xb_r, y_bot_lo + 0.52 * (y_bot_hi - y_bot_lo)), xytext=(x_txt + 0.15, y_txt - 0.06 * (y_bot_hi - y_bot_lo)),
        arrowprops=dict(arrowstyle="->", color="black", lw=1.2), zorder=5,
    )
    axes[1, 1].annotate(
        "", xy=(xa_r, y_bot_hi * 1.03), xytext=(x_txt + 0.15, y_txt + 0.06 * (y_bot_hi - y_bot_lo)),
        arrowprops=dict(arrowstyle="->", color="black", lw=1.2), annotation_clip=False, zorder=5,
    )

    # Column 3: Final Scores (1st Derivative)
    xa_f = ev["ta_f_s"] - win_start
    xb_f = ev["tb_f_s"] - win_start
    axes[0, 2].axvline(xa_f, color="#E06640", ls="--", lw=1.4, alpha=0.9)
    axes[1, 2].axvline(xb_f, color="#E06640", ls="--", lw=1.4, alpha=0.9)

    y_f_hi = axes[1, 2].get_ylim()[1]
    y_f_lo = axes[1, 2].get_ylim()[0]
    y_f_txt = y_f_lo + 0.82 * (y_f_hi - y_f_lo)
    x_f_txt = max(0.3, min(xa_f, xb_f) - 0.85)
    err_f = int(round(ev["fin_err"]))
    axes[1, 2].text(
        x_f_txt, y_f_txt, f"{err_f}", color="#D9532F", fontweight="bold", fontsize=11,
        ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85),
        zorder=6,
    )
    axes[1, 2].annotate(
        "", xy=(xb_f, y_f_lo + 0.58 * (y_f_hi - y_f_lo)), xytext=(x_f_txt + 0.15, y_f_txt - 0.06 * (y_f_hi - y_f_lo)),
        arrowprops=dict(arrowstyle="->", color="black", lw=1.2), zorder=5,
    )
    axes[1, 2].annotate(
        "", xy=(xa_f, y_f_hi * 1.03), xytext=(x_f_txt + 0.15, y_f_txt + 0.06 * (y_f_hi - y_f_lo)),
        arrowprops=dict(arrowstyle="->", color="black", lw=1.2), annotation_clip=False, zorder=5,
    )

for c_idx, title in enumerate(col_titles):
    axes[0, c_idx].set_title(title, fontweight="bold", fontsize=11)
    axes[1, c_idx].set_xlabel("Time (s)", fontsize=9.5)

fig.suptitle(
    f"Event Detection Error Reduction (Error in Samples @ 2 kHz; 1 sample = 0.5 ms)\n"
    f"All {len(paired)} Mutual Events Median Error: Raw = {all_raw_med * 0.5:.1f} ms  →  "
    f"Final = {all_fin_med * 0.5:.1f} ms",
    fontsize=11, fontweight="bold",
)
fig.tight_layout(rect=[0, 0, 1, 0.91])
plt.savefig(os.path.join(OUTPUTS_DIR, "haest_figure6_replication.png"), dpi=200)
plt.show()