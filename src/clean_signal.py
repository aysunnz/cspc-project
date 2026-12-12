import numpy as np
from scipy.signal import butter, sosfiltfilt, iirnotch, sosfilt, welch
from scipy.signal.windows import tukey
import argparse
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt, iirnotch, welch
from scipy.signal.windows import tukey

from src.load_data import load_strain

import matplotlib.pyplot as plt


def compute_asd(x, fs, nperseg=None):
    if nperseg is None:
        nperseg = fs
    nperseg = min(nperseg, len(x))
    freqs, psd = welch(x, fs=fs, nperseg=nperseg)
    asd = np.sqrt(psd)
    return freqs, asd


def apply_bandpass(x, fs, low=20.0, high=400.0, order=4):
    sos = butter(order, [low, high], btype="band", output="sos", fs=fs)
    return sosfiltfilt(sos, x)


def apply_notch(x, fs, f0, q=30.0):
    b, a = iirnotch(f0, q, fs=fs)
    sos = np.zeros((1, 6))
    sos[0, :3] = b
    sos[0, 3:] = a
    return sosfiltfilt(sos, x)


def whiten(x, fs, nperseg=None, alpha=0.1, f_min=20.0):
    x = np.asarray(x, dtype=float)
    n = len(x)

    win = tukey(n, alpha=alpha)
    xw = x * win

    freqs_fft = np.fft.rfftfreq(n, d=1.0 / fs)
    spec = np.fft.rfft(xw)

    f_asd, asd = compute_asd(x, fs, nperseg=nperseg)
    asd_interp = np.interp(freqs_fft, f_asd, asd)

    white_spec = np.zeros_like(spec, dtype=complex)
    mask = (freqs_fft >= f_min) & (asd_interp > 0)
    white_spec[mask] = spec[mask] / asd_interp[mask]

    out = np.fft.irfft(white_spec, n=n)
    out = out * np.sqrt(2.0 / fs)
    return out


def clean_strain(
    t,
    strain,
    fs,
    detector="H1",
    nperseg=None,
    low=20.0,
    high=400.0,
    notch_freqs=(60.0, 120.0, 180.0),
    crop_sec=1.0,
):
    t = np.asarray(t, dtype=float)
    x = np.asarray(strain, dtype=float)

    if nperseg is None:
        nperseg = 4 * fs
    w = whiten(x, fs, nperseg=nperseg)

    freqs_to_notch = list(notch_freqs)
    if str(detector).upper() == "V1" and 50.0 not in freqs_to_notch:
        freqs_to_notch.append(50.0)

    y = w
    for f0 in freqs_to_notch:
        if f0 < fs / 2.0:
            y = apply_notch(y, fs, f0=f0, q=30.0)

    y = apply_bandpass(y, fs, low=low, high=high, order=4)

    cut = int(round(crop_sec * fs))
    if cut > 0 and len(y) > 2 * cut:
        t = t[cut:-cut]
        y = y[cut:-cut]

    return t, y



def save_cleaned_npz(output_path, t, strain, fs):
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_file,
        t=np.asarray(t, dtype=float),
        strain=np.asarray(strain, dtype=float),
        fs=np.asarray(fs, dtype=float),
    )


def run_cleaning_cli(args=None):
    parser = argparse.ArgumentParser(
        description="Clean raw GWOSC strain data and save as .npz"
    )
    parser.add_argument("input_file", help="Path to raw HDF5 strain file")
    parser.add_argument("output_file", help="Path to output .npz file")
    parser.add_argument(
        "--detector",
        default="H1",
        help="Detector name (e.g., H1, L1, V1)",
    )
    parser.add_argument(
        "--crop-sec",
        type=float,
        default=1.0,
        help="Seconds to trim from start and end after filtering",
    )
    parsed = parser.parse_args(args)

    t, strain, fs = load_strain(parsed.input_file)
    t_clean, strain_clean = clean_strain(
        t,
        strain,
        fs,
        detector=parsed.detector,
        crop_sec=parsed.crop_sec,
    )
    save_cleaned_npz(parsed.output_file, t_clean, strain_clean, fs)


if __name__ == "__main__":
    run_cleaning_cli()


def plot_asd_comparison(
    event,
    det_streams,
    output_dir="results/figures",
    nperseg=None,
    f_min=10.0,
    f_max=2000.0,
):
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"asd_{event}.png"

    fig, ax = plt.subplots(figsize=(8, 5))
    for det, (strain, fs) in det_streams.items():
        freqs, asd = compute_asd(strain, fs, nperseg=nperseg)
        mask = (freqs >= f_min) & (freqs <= f_max) & (asd > 0)
        ax.loglog(freqs[mask], asd[mask], label=det)

    ax.set_xlim(f_min, f_max)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("ASD (strain / sqrt(Hz))")
    ax.set_title(f"ASD Comparison - {event}")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def plot_clean_comparison(
    event,
    det,
    t_raw,
    strain_raw,
    t_clean,
    strain_clean,
    center_time=None,
    window_half_sec=0.2,
    output_dir="results/figures",
):
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"clean_{event}.png"

    t_raw = np.asarray(t_raw, dtype=float)
    strain_raw = np.asarray(strain_raw, dtype=float)
    t_clean = np.asarray(t_clean, dtype=float)
    strain_clean = np.asarray(strain_clean, dtype=float)

    t_start = float(t_clean[0]) if len(t_clean) > 0 else 0.0
    t_end = float(t_clean[-1]) if len(t_clean) > 0 else 0.0

    if center_time is None or not (t_start <= float(center_time) <= t_end):
        if len(strain_clean) > 0 and len(t_clean) == len(strain_clean):
            peak_idx = int(np.argmax(np.abs(strain_clean)))
            center_time = float(t_clean[peak_idx])
        else:
            center_time = 0.5 * (t_start + t_end)
    else:
        center_time = float(center_time)

    raw_mask = np.abs(t_raw - center_time) <= window_half_sec
    clean_mask = np.abs(t_clean - center_time) <= window_half_sec

    if np.sum(clean_mask) < 2 and len(t_clean) > 1:
        center_time = 0.5 * (t_start + t_end)
        clean_mask = np.abs(t_clean - center_time) <= window_half_sec

    if np.sum(raw_mask) < 2 and len(t_raw) > 1:
        raw_mask = np.abs(t_raw - center_time) <= window_half_sec

    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)

    axes[0].plot(t_raw[raw_mask], strain_raw[raw_mask], color="tab:gray", linewidth=0.9)
    axes[0].set_ylabel("Raw Strain")
    axes[0].set_title(f"{event} ({det}) - Raw vs. Cleaned Strain (+/-{window_half_sec} s)")
    axes[0].grid(True, linestyle="--", alpha=0.4)

    axes[1].plot(t_clean[clean_mask], strain_clean[clean_mask], color="tab:blue", linewidth=1.0)
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Cleaned Strain")
    axes[1].grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path

def run_all_events(events_csv="data/events.csv", clean_dir="results/clean", figures_dir="results/figures"):
    import csv

    events_data = {}
    with open(events_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ev = row["event"]
            events_data.setdefault(ev, []).append(row)

    for ev, rows in events_data.items():
        det_streams = {}
        first_clean = None
        for r in rows:
            det = r["detector"]
            hdf5_path = r["file"]
            gps_time = float(r["gps_time"])
            t_raw, strain_raw, fs = load_strain(hdf5_path)
            det_streams[det] = (strain_raw, fs)
            t_clean, strain_clean = clean_strain(t_raw, strain_raw, fs, detector=det)
            out_npz = Path(clean_dir) / f"{ev}_{det}.npz"
            out_npz.parent.mkdir(parents=True, exist_ok=True)
            np.savez(out_npz, t=t_clean, strain=strain_clean, fs=fs, detector=det, event=ev)
            if first_clean is None:
                first_clean = (det, t_raw, strain_raw, t_clean, strain_clean, gps_time)

        plot_asd_comparison(ev, det_streams, output_dir=figures_dir)
        if first_clean is not None:
            det, t_raw, strain_raw, t_clean, strain_clean, gps_time = first_clean
            plot_clean_comparison(
                ev,
                det,
                t_raw,
                strain_raw,
                t_clean,
                strain_clean,
                center_time=gps_time,
                output_dir=figures_dir,
            )