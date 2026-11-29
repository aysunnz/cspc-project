import numpy as np
from scipy.signal import butter, sosfiltfilt, iirnotch, filtfilt, welch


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