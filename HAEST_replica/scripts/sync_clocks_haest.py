# sync_clocks_haest.py
# HAEST Pairwise Synchronization:
#   1. Autoencoder event detection + Savitzky-Golay 1st-derivative onset refinement (Sec. IV-A, IV-F)
#   2. Coarse mutual event alignment + Rolling-window false event filter (Sec. IV-E)
#   3. Delay-adjusted k-means clock drift & offset estimation (Sec. V-A)

import os
import numpy as np
import torch
import torch.nn as nn
from scipy.signal import savgol_filter, find_peaks
from scipy.cluster.vq import kmeans2
from scipy.stats import theilslopes
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "dual_recording.npz")
ENCODER_PATH = os.path.join(BASE_DIR, "outputs", "haest_dual_encoder.pt")
PLOT_ORIG_PATH = os.path.join(BASE_DIR, "outputs", "haest_clock_sync_original.png")
PLOT_DETREND_PATH = os.path.join(BASE_DIR, "outputs", "haest_clock_sync_detrended.png")
GT_HIST_PATH = os.path.join(BASE_DIR, "outputs", "haest_gt_error_hist.png")
ALIGNED_WAVE_PATH = os.path.join(BASE_DIR, "outputs", "haest_aligned_waveforms.png")
os.makedirs(os.path.join(BASE_DIR, "outputs"), exist_ok=True)

# --- Parameters ---
N_W = 100            # 50 ms at 2 kHz (matches HAEST's 54 ms window at 44.1 kHz)
SAVGOL_WIN = 101     # Paper footnote 2 (matches N_W=100 without 200 ms multi-bump plateau)
SAVGOL_POLY = 7
MAD_K = 8.0          # Matches replicate_fig6.py & test_and_listen.py (filters noise-floor blips)
MATCH_TOL_MS = 250.0 # Coarse gateway pairing gate (absorbs Wi-Fi jitter + propagation delay)
FALSE_WIN_SEC = 1.5  # Section IV-E rolling window: drop all events if >= 2 fall inside window
SYNC_WIN_SEC = 600.0 # Section V-A 10-minute rolling window for drift/offset estimation
K_TARGET = 5         # Separates 2-3 sound locations + outlier bands; raise toward 20 for 100+ events
MIN_CLUSTER_SIZE = 3 # Section V-A minimum measurements required to keep a cluster
MIN_CLUSTER_SPAN_S = 5.0  # Require >= 5s time span inside a cluster before fitting a slope
OFFSET_MODE = "dominant"  # "dominant" (largest cluster, best for two-sided mic-to-mic delays) or "min" (one-sided delays)

# --- Plot Legend Settings (tweak these to resize or reposition the legend) ---
LEGEND_FONTSIZE = 7.5     # Text size inside legend (e.g. 6.5 = very small, 9 = larger)
LEGEND_MARKERSCALE = 0.75 # Scales dot/marker size inside legend
LEGEND_LOC = "upper left" # Corner of legend anchored to LEGEND_BBOX (or inside axes if LEGEND_BBOX=None)
LEGEND_BBOX = (1.01, 1.0) # (1.01, 1.0) = outside right of plot; set None to place inside plot
LEGEND_NCOL = 1           # Number of columns in legend (increase to 2-3 if placing above/below)
LEGEND_FRAMEALPHA = 0.85  # Legend background opacity (0.0 = transparent, 1.0 = solid)

BOARD_LABELS = {0: "nRF52 DK", 1: "SparkFun ESP32", 2: "ESP32-WROOM"}


def normalize(x):
    x = x.astype(np.float32)
    c = x - np.mean(x)
    return c / (np.max(np.abs(c)) + 1e-8)


def mad_threshold(x, k):
    med = np.median(x)
    robust_sigma = 1.4826 * np.median(np.abs(x - med))
    return med + k * robust_sigma


def detect_events(encoder, samples, dev_ts, gw_ts, fs):
    audio = normalize(samples)
    wins = np.lib.stride_tricks.sliding_window_view(audio, N_W)
    encs = []
    with torch.no_grad():
        for i in range(0, len(wins), 2048):
            b = torch.from_numpy(np.ascontiguousarray(wins[i : i + 2048]))
            encs.append(encoder(b).numpy())
    f = np.vstack(encs)

    diff = np.linalg.norm(f[1:] - f[:-1], axis=1)
    fnorm = np.linalg.norm(f, axis=1)
    d_raw = diff / (np.sqrt(fnorm[1:] * fnorm[:-1]) + 1e-8)

    d_smooth = savgol_filter(d_raw, window_length=SAVGOL_WIN, polyorder=SAVGOL_POLY)
    final_scores = np.gradient(d_smooth)
    final_scores[:SAVGOL_WIN] = 0.0
    final_scores[-SAVGOL_WIN:] = 0.0

    thresh = mad_threshold(final_scores, MAD_K)
    peaks, _ = find_peaks(final_scores, height=thresh, distance=int(0.4 * fs))
    idx = peaks + N_W
    return dev_ts[idx].astype(np.int64), gw_ts[idx].astype(np.int64)


def align_and_filter_mutual_events(a_dev, a_gw, b_dev, b_gw, match_tol_ms, false_win_sec):
    """Pair candidate mutual events via gateway timestamps, then apply HAEST
    Section IV-E rolling-window false event filter."""
    tol_us = int(match_tol_ms * 1000)
    mutual = []
    for i in range(len(a_gw)):
        hits = np.where(np.abs(b_gw - a_gw[i]) <= tol_us)[0]
        for j in hits:
            t_gw_mid = 0.5 * (a_gw[i] + b_gw[j])
            mutual.append((t_gw_mid, a_dev[i], b_dev[j]))

    mutual.sort(key=lambda x: x[0])
    if not mutual:
        empty = np.array([], dtype=np.int64)
        return np.array([], dtype=np.float64), empty, empty, np.array([], dtype=bool)

    t_gw = np.array([m[0] for m in mutual], dtype=np.float64)
    t_a = np.array([m[1] for m in mutual], dtype=np.int64)
    t_b = np.array([m[2] for m in mutual], dtype=np.int64)

    # HAEST Section IV-E: keep event k only if no other mutual event falls within false_win_sec
    win_us = false_win_sec * 1e6
    n = len(t_gw)
    keep = np.ones(n, dtype=bool)
    for k in range(n):
        if k > 0 and (t_gw[k] - t_gw[k - 1]) <= win_us:
            keep[k] = False
        if k < n - 1 and (t_gw[k + 1] - t_gw[k]) <= win_us:
            keep[k] = False

    return t_gw, t_a, t_b, keep


def estimate_clock_params_kmeans(
    t_a_us,
    t_b_us,
    k_target=5,
    min_cluster_size=3,
    min_span_s=5.0,
    offset_mode="dominant",
    detrend=False,
):
    """HAEST Section V-A: delay-adjusted k-means clock drift & offset estimator.
    When detrend=True, removes a rough Theil-Sen slope before 1D k-means so
    diagonal propagation-delay bands are not sliced horizontally when drift*T > delta_tP,
    then fits each cluster's drift on the original un-detrended offsets."""
    t_sec = (t_a_us - t_a_us[0]) / 1e6
    off_us = (t_a_us - t_b_us).astype(np.float64)
    off_base = off_us[0]
    off_rel = off_us - off_base

    if detrend and len(off_rel) >= 3 and np.ptp(t_sec) > 1e-3:
        init_slope, init_ic, _, _ = theilslopes(off_rel, t_sec)
        cluster_input = off_rel - (init_slope * t_sec + init_ic)
    else:
        init_slope = 0.0
        cluster_input = off_rel

    n_unique = len(np.unique(cluster_input))
    k = min(k_target, n_unique, max(1, len(cluster_input) // min_cluster_size))

    if k == 1:
        labels = np.zeros(len(cluster_input), dtype=int)
    else:
        _, labels = kmeans2(cluster_input[:, None], k, minit="++", iter=50, seed=42)

    clusters = []
    for c in range(k):
        mask = labels == c
        cnt = int(mask.sum())
        c_mean = float(np.mean(off_rel[mask])) if cnt > 0 else np.nan
        c_detrend_mean = float(np.mean(cluster_input[mask])) if cnt > 0 else np.nan
        span_s = float(np.ptp(t_sec[mask])) if cnt > 0 else 0.0
        kept = cnt >= min_cluster_size and span_s >= min_span_s
        slope_ppm = np.nan
        intercept = np.nan
        if kept:
            # Always fit drift on the original un-detrended off_rel
            slope_ppm, intercept = np.polyfit(t_sec[mask], off_rel[mask], 1)  # us / s == ppm
        clusters.append({
            "id": c,
            "count": cnt,
            "span_s": span_s,
            "kept": kept,
            "mean_rel_us": c_mean,
            "mean_detrend_us": c_detrend_mean,
            "drift_ppm": float(slope_ppm),
            "intercept_us": float(intercept),
            "mask": mask,
        })

    kept_clusters = [c for c in clusters if c["kept"]]
    if not kept_clusters:
        slope_ppm, intercept = np.polyfit(t_sec, off_rel, 1)
        return {
            "drift_ppm": float(slope_ppm),
            "drift_median_ppm": float(slope_ppm),
            "init_theilsen_ppm": float(init_slope),
            "offset_us": float(off_base + intercept),
            "offset_t_ref_us": float(t_a_us[0]),
            "offset_base_us": float(off_base),
            "t_a_start_us": int(t_a_us[0]),
            "t_sec": t_sec,
            "off_rel_us": off_rel,
            "labels": labels,
            "clusters": clusters,
            "used_fallback": True,
            "detrend": detrend,
        }

    # Size-weighted average drift (prevents tiny noisy clusters from overpowering large clean clusters)
    total_w = sum(c["count"] for c in kept_clusters)
    final_drift_ppm = float(sum(c["count"] * c["drift_ppm"] for c in kept_clusters) / total_w)
    median_drift_ppm = float(np.median([c["drift_ppm"] for c in kept_clusters]))

    if offset_mode == "min":
        anchor_cluster = min(kept_clusters, key=lambda c: c["mean_rel_us"])
    else:
        anchor_cluster = max(kept_clusters, key=lambda c: c["count"])

    final_offset_us = float(off_base + anchor_cluster["mean_rel_us"])
    # Anchor offset_us to the mean local timestamp of the chosen cluster
    offset_t_ref_us = float(np.mean(t_a_us[anchor_cluster["mask"]]))
    return {
        "drift_ppm": final_drift_ppm,
        "drift_median_ppm": median_drift_ppm,
        "init_theilsen_ppm": float(init_slope),
        "offset_us": final_offset_us,
        "offset_t_ref_us": offset_t_ref_us,
        "offset_base_us": float(off_base),
        "t_a_start_us": int(t_a_us[0]),
        "t_sec": t_sec,
        "off_rel_us": off_rel,
        "labels": labels,
        "clusters": clusters,
        "used_fallback": False,
        "detrend": detrend,
    }


def evaluate_against_pps(a_pps_dev, a_pps_gw, b_pps_dev, b_pps_gw, haest_drift_ppm, haest_offset_us, haest_t_ref_us):
    """Compare HAEST's estimated drift & offset against simultaneous 1 Hz PPS edges."""
    if len(a_pps_dev) < 2 or len(b_pps_dev) < 2:
        return None

    gt_ta, gt_tb = [], []
    for ta, ga in zip(a_pps_dev, a_pps_gw):
        j = int(np.argmin(np.abs(b_pps_gw - ga)))
        if abs(b_pps_gw[j] - ga) <= 200_000:  # +/- 200 ms gateway gate (pulses are ~1s apart)
            gt_ta.append(ta)
            gt_tb.append(b_pps_dev[j])

    if len(gt_ta) < 2:
        return None

    gt_ta = np.array(gt_ta, dtype=np.int64)
    gt_tb = np.array(gt_tb, dtype=np.int64)
    gt_off_us = (gt_ta - gt_tb).astype(np.float64)

    # Ground-truth relative drift & wiring jitter check
    t_s = (gt_ta - gt_ta[0]) / 1e6
    gt_drift_ppm, gt_ic = np.polyfit(t_s, gt_off_us - gt_off_us[0], 1)
    gt_fit_resid = (gt_off_us - gt_off_us[0]) - (gt_drift_ppm * t_s + gt_ic)
    gt_jitter_us = float(np.std(gt_fit_resid))

    # HAEST predicted offset at every PPS timestamp
    pred_off_us = haest_offset_us + haest_drift_ppm * ((gt_ta - haest_t_ref_us) / 1e6)
    signed_err_us = pred_off_us - gt_off_us
    abs_err_us = np.abs(signed_err_us)

    return {
        "n_pulses": len(gt_ta),
        "gt_ta_us": gt_ta,
        "gt_off_us": gt_off_us,
        "gt_drift_ppm": float(gt_drift_ppm),
        "gt_jitter_us": gt_jitter_us,
        "pred_off_us": pred_off_us,
        "signed_err_us": signed_err_us,
        "abs_err_us": abs_err_us,
        "drift_err_ppm": float(abs(haest_drift_ppm - gt_drift_ppm)),
    }


def run_and_plot_mode(
    mode_title,
    detrend,
    plot_path,
    hist_path,
    t_a_w,
    t_b_w,
    a_pps_dev,
    a_pps_gw,
    b_pps_dev,
    b_pps_gw,
    label_a,
    label_b,
):
    res = estimate_clock_params_kmeans(
        t_a_w,
        t_b_w,
        k_target=K_TARGET,
        min_cluster_size=MIN_CLUSTER_SIZE,
        min_span_s=MIN_CLUSTER_SPAN_S,
        offset_mode=OFFSET_MODE,
        detrend=detrend,
    )

    naive_drift_ppm, _ = np.polyfit(res["t_sec"], res["off_rel_us"], 1)

    print(f"\n================ {mode_title} ================")
    if detrend:
        print(f"  Initial Theil-Sen rough slope:   {res['init_theilsen_ppm']:+.2f} ppm")
    for c in res["clusters"]:
        tag = "KEPT   " if c["kept"] else "DROPPED"
        drift_str = f"{c['drift_ppm']:+8.2f} ppm" if c["kept"] else "      n/a   "
        print(
            f"  Cluster {c['id']:2d} [{tag}] | n={c['count']:2d} | "
            f"mean_rel_offset={c['mean_rel_us']:+9.1f} us | drift={drift_str}"
        )

    kept_clusters = [c for c in res["clusters"] if c["kept"]]
    print(f"  Naive linear drift (no k-means): {naive_drift_ppm:+.2f} ppm")
    print(
        f"  HAEST k-means drift (A - B):     {res['drift_ppm']:+.2f} ppm (weighted) | "
        f"{res['drift_median_ppm']:+.2f} ppm (median)  [{len(kept_clusters)} cluster(s)]"
    )
    print(f"  HAEST offset (t_A - t_B):        {res['offset_us']:.1f} us  (mode={OFFSET_MODE}, base={res['offset_base_us']:.0f} us)")

    gt = evaluate_against_pps(
        a_pps_dev, a_pps_gw, b_pps_dev, b_pps_gw,
        res["drift_ppm"], res["offset_us"], res["offset_t_ref_us"],
    )
    if gt is not None:
        err = gt["abs_err_us"]
        signed_drift_err = res["drift_ppm"] - gt["gt_drift_ppm"]
        print(f"  Paired PPS edges:                {gt['n_pulses']}  (wiring/ISR jitter std = {gt['gt_jitter_us']:.1f} us)")
        print(f"  GT relative drift (A - B):       {gt['gt_drift_ppm']:+.3f} ppm")
        print(f"  HAEST drift error (HAEST - GT):  {signed_drift_err:+.2f} ppm  (|err| = {gt['drift_err_ppm']:.2f} ppm)")
        print(
            f"  True sync error |HAEST - GT|:    mean = {np.mean(err):.1f} us ({np.mean(err) / 1000:.2f} ms), "
            f"median = {np.median(err):.1f} us, std = {np.std(err):.1f} us, max = {np.max(err):.1f} us"
        )
    else:
        print("  [Info] No paired PPS ground-truth edges found in dual_recording.npz (skipping GT evaluation).")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 7), sharex=True)
    cmap = plt.get_cmap("tab10")
    all_resid_us = []

    for c in res["clusters"]:
        m = c["mask"]
        tc = res["t_sec"][m]
        oc = res["off_rel_us"][m] / 1000.0  # ms
        if c["kept"]:
            color = cmap(c["id"] % 10)
            ax1.scatter(
                tc, oc, color=color, s=45, zorder=3,
                label=f"C{c['id']} (n={c['count']}, {c['drift_ppm']:+.1f} ppm)"
            )
            t_line = np.linspace(tc.min(), tc.max(), 50)
            y_line = (c["drift_ppm"] * t_line + c["intercept_us"]) / 1000.0
            ax1.plot(t_line, y_line, color=color, lw=1.7)

            pred = res["drift_ppm"] * tc + (np.mean(res["off_rel_us"][m] - res["drift_ppm"] * tc))
            resid = res["off_rel_us"][m] - pred
            all_resid_us.append(resid)
            if gt is None:
                ax2.scatter(tc, resid / 1000.0, color=color, s=45, zorder=3)
        else:
            ax1.scatter(
                tc, oc, color="gray", marker="x", s=45, zorder=2,
                label=f"Drop C{c['id']} (n={c['count']})"
            )

    if gt is not None:
        gt_t_sec = (gt["gt_ta_us"] - res["t_a_start_us"]) / 1e6
        gt_rel_ms = (gt["gt_off_us"] - res["offset_base_us"]) / 1000.0
        pred_rel_ms = (gt["pred_off_us"] - res["offset_base_us"]) / 1000.0
        signed_drift_err = res["drift_ppm"] - gt["gt_drift_ppm"]

        ax1.plot(gt_t_sec, gt_rel_ms, "k--", lw=1.8, zorder=4, label=f"PPS GT ({gt['gt_drift_ppm']:+.2f} ppm)")
        ax1.plot(gt_t_sec, pred_rel_ms, "b:", lw=1.8, zorder=4, label=f"HAEST ({res['drift_ppm']:+.2f} ppm)")

        ax2.axhline(
            0.0, color="black", lw=1.0, ls="--",
            label=f"Exact GT Reference (GT Drift = {gt['gt_drift_ppm']:+.2f} ppm)"
        )
        ax2.plot(
            gt_t_sec, gt["signed_err_us"] / 1000.0, color="tab:blue", lw=1.5,
            label=f"HAEST − GT Error (Drift Error = {signed_drift_err:+.2f} ppm)"
        )
        ax2.set_title(
            f"True Sync Error (HAEST − PPS GT) | Mean |err| = {np.mean(gt['abs_err_us']) / 1000:.2f} ms, "
            f"Median = {np.median(gt['abs_err_us']) / 1000:.2f} ms\n"
            f"GT Relative Drift (A − B) = {gt['gt_drift_ppm']:+.2f} ppm | "
            f"HAEST Drift = {res['drift_ppm']:+.2f} ppm | Drift Error = {signed_drift_err:+.2f} ppm"
        )
        ax2.set_ylabel("Sync Error (ms)")
        ax2.legend(loc="best", fontsize=LEGEND_FONTSIZE + 0.5, framealpha=LEGEND_FRAMEALPHA)

        if hist_path is not None:
            fig_h, ax_h = plt.subplots(figsize=(8.0, 4.0))
            ax_h.hist(gt["abs_err_us"] / 1000.0, bins=25, edgecolor="black", alpha=0.8)
            ax_h.set_title(
                f"Sync Error Distribution — {mode_title}\n"
                f"Mean = {np.mean(gt['abs_err_us']) / 1000:.2f} ms, Median = {np.median(gt['abs_err_us']) / 1000:.2f} ms, "
                f"Std = {np.std(gt['abs_err_us']) / 1000:.2f} ms | Drift Err = {signed_drift_err:+.2f} ppm",
                fontsize=10.5,
            )
            ax_h.set_xlabel("Absolute Synchronization Error (ms)")
            ax_h.set_ylabel("Count (PPS Edges)")
            ax_h.grid(True, alpha=0.3)
            fig_h.tight_layout()
            fig_h.savefig(hist_path, dpi=150, bbox_inches="tight")
            print(f"  Saved GT error histogram to {hist_path}")
    elif all_resid_us:
        resid_cat = np.concatenate(all_resid_us)
        print(
            f"  In-cluster residual error:       std = {np.std(resid_cat):.1f} us "
            f"({np.std(resid_cat) / 1000:.2f} ms), max|err| = {np.max(np.abs(resid_cat)):.1f} us"
        )
        ax2.axhline(0.0, color="black", lw=0.8, ls="--")
        ax2.set_title(
            f"Post-Sync In-Cluster Residuals (std = {np.std(resid_cat):.0f} us = "
            f"{np.std(resid_cat) / 1000:.2f} ms)"
        )
        ax2.set_ylabel("Residual Error (ms)")

    title_gt = f" | GT = {gt['gt_drift_ppm']:+.2f} ppm" if gt is not None else ""
    ax1.set_title(
        f"HAEST Clock Sync ({mode_title}): {label_a} vs {label_b}\n"
        f"Estimated Drift = {res['drift_ppm']:+.2f} ppm{title_gt} (Naive fit = {naive_drift_ppm:+.2f} ppm)"
    )
    ax1.set_ylabel("Relative Offset t_A − t_B (ms)")
    ax1.grid(True, alpha=0.3)

    legend_kwargs = dict(
        loc=LEGEND_LOC,
        fontsize=LEGEND_FONTSIZE,
        markerscale=LEGEND_MARKERSCALE,
        ncol=LEGEND_NCOL,
        framealpha=LEGEND_FRAMEALPHA,
        borderaxespad=0.3,
        handletextpad=0.4,
        labelspacing=0.3,
    )
    if LEGEND_BBOX is not None:
        legend_kwargs["bbox_to_anchor"] = LEGEND_BBOX
    ax1.legend(**legend_kwargs)

    ax2.set_xlabel("Elapsed Local Time on Board A (s)")
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    print(f"  Saved plot to {plot_path}")
    return res, gt


def plot_aligned_waveforms(
    a_samples,
    a_dev_all,
    b_samples,
    b_dev_all,
    res,
    label_a,
    label_b,
    out_path,
):
    """Translate Board B local timestamps onto Board A's clock using ONLY HAEST's
    (offset_us, drift_ppm, offset_t_ref_us) — zero gw_ts — and overlay both waveforms."""
    a_norm = normalize(a_samples)
    b_norm = normalize(b_samples)

    t0_us = float(a_dev_all[0])
    t_a_s = (a_dev_all.astype(np.float64) - t0_us) / 1e6

    # HAEST virtual-clock translation: t_A_hat(t_B) = t_B + offset_0 + drift * (t_B + offset_0 - t_ref) / 1e6
    off0 = res["offset_us"]
    drift = res["drift_ppm"]
    t_ref = res["offset_t_ref_us"]
    b_shifted = b_dev_all.astype(np.float64) + off0
    t_b_hat_us = b_shifted + drift * ((b_shifted - t_ref) / 1e6)
    t_b_hat_s = (t_b_hat_us - t0_us) / 1e6

    # Pick two clean loud events (one early, one late) for zoomed-in verification
    t_max = min(t_a_s[-1], t_b_hat_s[-1])
    early_mask = (t_a_s >= 15.0) & (t_a_s <= min(120.0, t_max * 0.4))
    late_mask = (t_a_s >= max(t_max - 120.0, t_max * 0.6)) & (t_a_s <= t_max - 5.0)

    t_early = float(t_a_s[early_mask][np.argmax(np.abs(a_norm[early_mask]))])
    t_late = float(t_a_s[late_mask][np.argmax(np.abs(a_norm[late_mask]))])

    fig = plt.figure(figsize=(12, 7))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1.0])
    ax_ov = fig.add_subplot(gs[0, :])
    ax_e = fig.add_subplot(gs[1, 0])
    ax_l = fig.add_subplot(gs[1, 1])

    # Top: 60-second overview near the end of the recording
    ov_start = max(0.0, t_max - 60.0)
    ma_ov = (t_a_s >= ov_start) & (t_a_s <= t_max)
    mb_ov = (t_b_hat_s >= ov_start) & (t_b_hat_s <= t_max)
    ax_ov.plot(t_a_s[ma_ov], a_norm[ma_ov], lw=0.7, alpha=0.85, color="tab:blue", label=f"{label_a} (local t_A)")
    ax_ov.plot(t_b_hat_s[mb_ov], b_norm[mb_ov], lw=0.7, alpha=0.7, color="tab:orange", label=f"{label_b} (HAEST translated t̂_A(t_B))")
    ax_ov.set_title(
        f"HAEST Synchronized Waveform Overlay (Zero Gateway Timestamps Used)\n"
        f"Last 60 s using Detrended K-Means: drift = {drift:+.2f} ppm"
    )
    ax_ov.set_xlabel("Board A Local Time (s)")
    ax_ov.set_ylabel("Normalized Audio")
    ax_ov.grid(True, alpha=0.3)
    ax_ov.legend(loc="upper right", fontsize=8, framealpha=0.85)

    # Bottom: Zoomed-in +/- 40 ms around an early event and a late event
    zoom_s = 0.040
    for ax, t_c, tag in [(ax_e, t_early, "Early Event"), (ax_l, t_late, "Late Event")]:
        ma = (t_a_s >= t_c - zoom_s) & (t_a_s <= t_c + zoom_s)
        mb = (t_b_hat_s >= t_c - zoom_s) & (t_b_hat_s <= t_c + zoom_s)
        ta_ms = (t_a_s[ma] - t_c) * 1000.0
        tb_ms = (t_b_hat_s[mb] - t_c) * 1000.0
        ax.plot(ta_ms, a_norm[ma], lw=1.2, alpha=0.9, color="tab:blue", label=f"{label_a}")
        ax.plot(tb_ms, b_norm[mb], lw=1.2, alpha=0.75, color="tab:orange", label=f"{label_b} (translated)")

        # Peak-to-peak visual separation in ms
        if ma.any() and mb.any():
            pk_a = ta_ms[np.argmax(np.abs(a_norm[ma]))]
            pk_b = tb_ms[np.argmax(np.abs(b_norm[mb]))]
            ax.axvline(pk_a, color="tab:blue", ls="--", lw=0.9, alpha=0.7)
            ax.axvline(pk_b, color="tab:orange", ls="--", lw=0.9, alpha=0.7)
            gap_ms = pk_b - pk_a
            ax.set_title(f"{tag} at t = {t_c:.1f} s (peak alignment = {gap_ms:+.1f} ms)")
        else:
            ax.set_title(f"{tag} at t = {t_c:.1f} s")

        ax.set_xlabel("Time Relative to Event Peak (ms)")
        ax.set_ylabel("Normalized Audio")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=7.5, framealpha=0.85)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"  Saved aligned waveform overlay to {out_path}")


def main():
    with np.load(DATA_PATH) as d:
        fs = int(d["sample_rate"])
        board_a_id = int(d["board_a_id"])
        board_b_id = int(d["board_b_id"])
        a_samples = d["a_samples"]
        b_samples = d["b_samples"]
        a_dev_all = d["a_dev_ts"].astype(np.int64)
        b_dev_all = d["b_dev_ts"].astype(np.int64)
        a_gw_all = d["a_gw_ts"].astype(np.int64)
        b_gw_all = d["b_gw_ts"].astype(np.int64)
        has_pps_keys = all(k in d.files for k in ("a_pps_dev", "a_pps_gw", "b_pps_dev", "b_pps_gw"))
        if has_pps_keys:
            a_pps_dev = d["a_pps_dev"].astype(np.int64)
            a_pps_gw = d["a_pps_gw"].astype(np.int64)
            b_pps_dev = d["b_pps_dev"].astype(np.int64)
            b_pps_gw = d["b_pps_gw"].astype(np.int64)
        else:
            a_pps_dev = a_pps_gw = b_pps_dev = b_pps_gw = np.array([], dtype=np.int64)

    label_a = f"Board {board_a_id} ({BOARD_LABELS.get(board_a_id, '?')})"
    label_b = f"Board {board_b_id} ({BOARD_LABELS.get(board_b_id, '?')})"

    encoder = nn.Sequential(
        nn.Linear(N_W, N_W // 2),
        nn.LeakyReLU(0.01),
        nn.Linear(N_W // 2, max(N_W // 10, 8)),
        nn.LeakyReLU(0.01),
    )
    encoder.load_state_dict(torch.load(ENCODER_PATH, map_location="cpu"))
    encoder.eval()

    # Step 1: Per-board event detection (local dev_ts + coarse gw_ts)
    a_dev, a_gw = detect_events(encoder, a_samples, a_dev_all, a_gw_all, fs)
    b_dev, b_gw = detect_events(encoder, b_samples, b_dev_all, b_gw_all, fs)

    # Step 2: Mutual alignment + Section IV-E rolling-window false event filter
    t_gw_all, t_a_all, t_b_all, keep = align_and_filter_mutual_events(
        a_dev, a_gw, b_dev, b_gw, MATCH_TOL_MS, FALSE_WIN_SEC
    )
    t_gw, t_a, t_b = t_gw_all[keep], t_a_all[keep], t_b_all[keep]

    print(f"Pair: {label_a} vs {label_b}")
    print(f"Detected events: A={len(a_dev)}, B={len(b_dev)}")
    print(
        f"Mutual candidates: {len(t_gw_all)} | Dropped by IV-E filter ({FALSE_WIN_SEC}s win): "
        f"{int((~keep).sum())} | Kept: {len(t_a)}"
    )

    if len(t_a) < 3:
        print("[ERROR] Fewer than 3 mutual events survived filtering — cannot estimate drift.")
        return

    # Step 3: Section V-A 10-minute rolling window (latest SYNC_WIN_SEC)
    in_win = t_gw >= (t_gw[-1] - SYNC_WIN_SEC * 1e6)
    t_a_w, t_b_w = t_a[in_win], t_b[in_win]

    # Output 1: Original HAEST 1D k-means (no detrending)
    run_and_plot_mode(
        "Original 1D K-Means",
        detrend=False,
        plot_path=PLOT_ORIG_PATH,
        hist_path=None,
        t_a_w=t_a_w,
        t_b_w=t_b_w,
        a_pps_dev=a_pps_dev,
        a_pps_gw=a_pps_gw,
        b_pps_dev=b_pps_dev,
        b_pps_gw=b_pps_gw,
        label_a=label_a,
        label_b=label_b,
    )

    # Output 2: Theil-Sen Detrended K-Means (prevents horizontal slicing of slanted delay bands)
    res_detrend, _ = run_and_plot_mode(
        "Detrended K-Means",
        detrend=True,
        plot_path=PLOT_DETREND_PATH,
        hist_path=GT_HIST_PATH,
        t_a_w=t_a_w,
        t_b_w=t_b_w,
        a_pps_dev=a_pps_dev,
        a_pps_gw=a_pps_gw,
        b_pps_dev=b_pps_dev,
        b_pps_gw=b_pps_gw,
        label_a=label_a,
        label_b=label_b,
    )

    # Output 3: Visual proof of synchronized audio streams using ONLY HAEST translated timestamps
    plot_aligned_waveforms(
        a_samples,
        a_dev_all,
        b_samples,
        b_dev_all,
        res_detrend,
        label_a,
        label_b,
        ALIGNED_WAVE_PATH,
    )

    plt.show()


if __name__ == "__main__":
    main()
