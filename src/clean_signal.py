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
    t: np.ndarray,
    strain: np.ndarray,
    fs: int,
    low: float = 35.0,
    high: float = 250.0,
):
    from scipy.signal import butter, filtfilt, iirnotch, welch

    x = np.asarray(strain, dtype=np.float64)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    x = x - np.mean(x)

    nyq = 0.5 * float(fs)
    low_c = max(1.0, min(float(low), nyq * 0.8))
    high_c = max(low_c + 10.0, min(float(high), nyq * 0.95))

    for f0 in (60.0, 120.0, 180.0):
        if f0 < nyq * 0.95:
            b_notch, a_notch = iirnotch(f0, Q=30.0, fs=fs)
            x = filtfilt(b_notch, a_notch, x)

    n = len(x)
    nperseg = min(n, int(fs * 4))
    freqs_w, psd = welch(x, fs=fs, nperseg=nperseg)
    psd = np.maximum(psd, np.percentile(psd[psd > 0], 5) if np.any(psd > 0) else 1e-50)

    freqs = np.fft.rfftfreq(n, d=1.0 / float(fs))
    spec = np.fft.rfft(x)
    asd_interp = np.sqrt(np.interp(freqs, freqs_w, psd))
    whitened_spec = spec / np.maximum(asd_interp, 1e-30)
    x_white = np.fft.irfft(whitened_spec, n=n)

    b_bp, a_bp = butter(4, [low_c / nyq, high_c / nyq], btype="band")
    x_clean = filtfilt(b_bp, a_bp, x_white)

    std_c = np.std(x_clean)
    if std_c > 0:
        x_clean = x_clean / std_c

    return np.asarray(t, dtype=np.float64), x_clean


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
    event: str,
    det: str,
    t_raw: np.ndarray,
    strain_raw: np.ndarray,
    t_clean: np.ndarray,
    strain_clean: np.ndarray,
    center_time: float,
    output_dir: str = "results/figures",
    window_half_sec: float = 0.2,
):

    out_path = Path(output_dir) / f"clean_{event}.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t_rel_raw = np.asarray(t_raw, dtype=np.float64) - float(center_time)
    t_rel_clean = np.asarray(t_clean, dtype=np.float64) - float(center_time)

    raw_mask = np.abs(t_rel_raw) <= window_half_sec
    clean_mask = np.abs(t_rel_clean) <= window_half_sec

    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(8, 6))

    axes[0].plot(
        t_rel_raw[raw_mask],
        np.asarray(strain_raw, dtype=np.float64)[raw_mask],
        color="tab:gray",
        linewidth=1.0,
    )
    axes[0].set_ylabel("Raw Strain")
    axes[0].set_title(f"{event} ({det}) - Raw vs. Whitened Strain (+/-{window_half_sec} s)")
    axes[0].grid(True, linestyle="--", alpha=0.4)

    axes[1].plot(
        t_rel_clean[clean_mask],
        np.asarray(strain_clean, dtype=np.float64)[clean_mask],
        color="tab:blue",
        linewidth=1.0,
    )
    axes[1].set_xlabel("Time since merger (s)")
    axes[1].set_ylabel("Whitened strain (arb. units)")
    axes[1].grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def _load_reference_mergers(ref_csv: str = "data/reference_values.csv") -> dict[str, float]:
    import csv

    refs: dict[str, float] = {}
    ref_path = Path(ref_csv)
    if not ref_path.exists():
        return refs

    with open(ref_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ev = (row.get("event") or row.get("name") or "").strip()
            raw_gps = (
                row.get("merger_gps")
                or row.get("gps_time")
                or row.get("gps")
                or ""
            ).strip()
            if ev and raw_gps:
                try:
                    refs[ev] = float(raw_gps)
                except ValueError:
                    continue
    return refs


def run_all_events(
    events_csv: str = "data/events.csv",
    clean_dir: str = "results/clean",
    figures_dir: str = "results/figures",
    ref_csv: str = "data/reference_values.csv",
):
    import csv

    ref_mergers = _load_reference_mergers(ref_csv)
    fallback_mergers = {
        "GW150914": 1126259462.42,
        "GW170817": 1187008882.43,
        "GW190521": 1242442967.45,
    }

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
            file_start_gps = float(r["gps_time"])

            t_raw, strain_raw, fs = load_strain(hdf5_path)
            det_streams[det] = (strain_raw, fs)

            t_clean, strain_clean = clean_strain(t_raw, strain_raw, fs)
            out_npz = Path(clean_dir) / f"{ev}_{det}.npz"
            out_npz.parent.mkdir(parents=True, exist_ok=True)
            save_cleaned_npz(out_npz, t_clean, strain_clean, fs)

            merger_gps = ref_mergers.get(ev, fallback_mergers.get(ev))
            if merger_gps is not None and file_start_gps <= merger_gps <= file_start_gps + t_clean[-1]:
                rel_center = merger_gps - file_start_gps
            else:
                rel_center = 2048.42 if ev == "GW150914" else 2048.0

            if first_clean is None:
                first_clean = (det, t_raw, strain_raw, t_clean, strain_clean, rel_center)

        plot_asd_comparison(ev, det_streams, output_dir=figures_dir)
        if first_clean is not None:
            det, t_raw, strain_raw, t_clean, strain_clean, center_time = first_clean
            plot_clean_comparison(
                ev,
                det,
                t_raw,
                strain_raw,
                t_clean,
                strain_clean,
                center_time=center_time,
                output_dir=figures_dir,
            )