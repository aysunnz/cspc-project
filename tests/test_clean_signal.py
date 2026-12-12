import numpy as np
from src.clean_signal import apply_bandpass, apply_notch, whiten, compute_asd


def _core_slice(arr, fs):
    cut = fs // 2
    return arr[cut:-cut]


def _core_rms(arr, fs):
    core = _core_slice(arr, fs)
    return float(np.sqrt(np.mean(core ** 2)))


def _core_std(arr, fs):
    core = _core_slice(arr, fs)
    return float(np.std(core))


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


def test_whiten_noise_scale_and_length():
    fs = 4096
    n = fs * 4
    rng = np.random.default_rng(42)

    n1 = rng.normal(0.0, 1.0, n)
    n3 = rng.normal(0.0, 3.0, n)

    w1 = whiten(n1, fs)
    w3 = whiten(n3, fs)

    assert len(w1) == len(n1)
    assert len(w3) == len(n3)
    assert 0.8 < _core_std(w1, fs) < 1.25
    assert 0.8 < _core_std(w3, fs) < 1.25


def test_whiten_flattens_colored_noise():
    fs = 4096
    n = fs * 4
    t = np.arange(n) / fs
    rng = np.random.default_rng(123)

    colored = rng.normal(0.0, 0.5, n) + 5.0 * np.sin(2 * np.pi * 40 * t)
    w = whiten(colored, fs)

    core_raw = _core_slice(colored, fs)
    core_w = _core_slice(w, fs)

    _, asd_raw = compute_asd(core_raw, fs)
    _, asd_w = compute_asd(core_w, fs)

    ratio_raw = np.max(asd_raw) / np.median(asd_raw)
    ratio_w = np.max(asd_w) / np.median(asd_w)

    print("ratio_raw:", ratio_raw, "ratio_w:", ratio_w)
    assert ratio_w < 8.0
    assert ratio_w < ratio_raw / 20.0