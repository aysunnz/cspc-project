import numpy as np
from src.clean_signal import apply_bandpass, apply_notch


def _core_rms(arr, fs):
    cut = fs // 2
    core = arr[cut:-cut]
    return float(np.sqrt(np.mean(core ** 2)))


def test_bandpass_100hz_and_5hz():
    fs = 4096
    t = np.arange(fs * 2) / fs
    s100 = np.sin(2 * np.pi * 100 * t)
    s5 = np.sin(2 * np.pi * 5 * t)

    out100 = apply_bandpass(s100, fs, 50, 200)
    out5 = apply_bandpass(s5, fs, 50, 200)

    assert _core_rms(out100, fs) > 0.65
    assert _core_rms(out5, fs) < 0.01


def test_notch_60hz_keeps_100hz():
    fs = 4096
    t = np.arange(fs * 2) / fs
    s60 = np.sin(2 * np.pi * 60 * t)
    s100 = np.sin(2 * np.pi * 100 * t)

    out60 = apply_notch(s60, fs, 60.0, q=30.0)
    out100 = apply_notch(s100, fs, 60.0, q=30.0)

    assert _core_rms(out60, fs) < 0.01
    assert _core_rms(out100, fs) > 0.65


def test_filter_output_length():
    fs = 4096
    t = np.arange(fs * 2) / fs
    x = np.sin(2 * np.pi * 80 * t)

    out_bp = apply_bandpass(x, fs, 20, 300)
    out_notch = apply_notch(x, fs, 60.0, q=30.0)

    assert len(out_bp) == len(x)
    assert len(out_notch) == len(x)