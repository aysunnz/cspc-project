import numpy as np
from scipy.signal import butter, sosfiltfilt, iirnotch, filtfilt, welch
from scipy.signal.windows import tukey


def compute_asd(x, fs, nperseg=None):
    if nperseg is None:
        nperseg = fs
    freqs, psd = welch(x, fs=fs, nperseg=nperseg)
    asd = np.sqrt(psd)
    return freqs, asd


def apply_bandpass(x, fs, low, high, order=4):
    sos = butter(order, [low, high], btype="band", output="sos", fs=fs)
    return sosfiltfilt(sos, x)


def apply_notch(x, fs, f0, q=30.0):
    b, a = iirnotch(f0, q, fs=fs)
    return filtfilt(b, a, x)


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