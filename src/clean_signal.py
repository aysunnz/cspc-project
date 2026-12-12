import numpy as np
from scipy.signal import butter, sosfiltfilt, iirnotch, sosfilt, welch
from scipy.signal.windows import tukey
import argparse
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt, iirnotch, welch
from scipy.signal.windows import tukey

from src.load_data import load_strain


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