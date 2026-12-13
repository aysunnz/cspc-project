import numpy as np
import pytest

from src.synthetic import generate_chirp
from src.track_chirp import (
    calculate_frequency,
    calculate_derivative,
    calculate_cycles,
    calculate_chirp_mass,
    crop_window,
    process_signal
)


def test_calculate_frequency():
    time, signal, real_frequency = generate_chirp(30, 4096, 0.5)

    track_time, frequency = calculate_frequency(
        signal, time, 20, 300
    )

    expected_frequency = np.interp(
        track_time, time, real_frequency
    )

    error = np.mean(
        np.abs(frequency - expected_frequency) / expected_frequency
    )

    assert error < 0.10


def test_calculate_derivative():
    time = np.linspace(0, 1, 1000)
    function = time**2

    derivative = calculate_derivative(function, time)

    assert np.allclose(
        derivative[10:-10],
        2 * time[10:-10],
        atol=0.01
    )


def test_calculate_cycles():
    time = np.linspace(0, np.pi, 1001)
    frequency = np.sin(time)

    assert calculate_cycles(frequency, time) == pytest.approx(
        2, rel=1e-4
    )


def test_calculate_chirp_mass():
    mass = 30
    mass_seconds = 4.925e-6 * mass

    frequency = np.linspace(40, 150, 1000)

    derivative = (
        (96 / 5)
        * np.pi**(8 / 3)
        * mass_seconds**(5 / 3)
        * frequency**(11 / 3)
    )

    calculated_mass = calculate_chirp_mass(
        frequency, derivative
    )

    assert np.median(calculated_mass) == pytest.approx(
        mass, rel=1e-3
    )


def test_derivative_mass_on_synthetic_chirp():
    time, signal, _ = generate_chirp(30, 4096, 0.5)

    track_time, frequency = calculate_frequency(signal, time, 20, 300)
    frequency = np.convolve(
        np.pad(frequency, 7, mode="edge"), np.ones(15) / 15, mode="valid"
    )
    derivative = calculate_derivative(frequency, track_time)
    mass = calculate_chirp_mass(frequency, derivative)

    assert np.median(mass) == pytest.approx(30, rel=0.10)


def test_crop_window():
    time = np.linspace(0, 100, 10001)
    signal = np.sin(time)

    cropped_time, cropped_signal = crop_window(
        time, signal, t_event=50, before=1.0, after=0.3
    )

    assert cropped_time[0] >= 49.0
    assert cropped_time[-1] <= 50.3
    assert len(cropped_time) == len(cropped_signal)


def test_process_signal_writes_files(tmp_path):
    time, signal, _ = generate_chirp(30, 4096, 0.5)

    mass_file = tmp_path / "derivative_mass.csv"

    process_signal(
        time, signal, 4096, "SYNTH",
        tmp_path / "track.csv",
        mass_file,
        tmp_path / "spectrogram.png",
        tmp_path / "derivative.png"
    )

    process_signal(
        time, signal, 4096, "SYNTH",
        tmp_path / "track.csv",
        mass_file,
        tmp_path / "spectrogram.png",
        tmp_path / "derivative.png"
    )

    assert (tmp_path / "track.csv").exists()
    assert (tmp_path / "spectrogram.png").exists()
    assert len(mass_file.read_text().strip().splitlines()) == 2