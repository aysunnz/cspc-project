import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import trapezoid
from scipy.signal import spectrogram

SOLAR_MASS_SECONDS = 4.925e-6


def crop_window(time, signal, t_event, before=1.0, after=0.3):
    mask = (time >= t_event - before) & (time <= t_event + after)
    return time[mask], signal[mask]


def calculate_spectrogram(signal, sampling_rate, nperseg=None,
                          noverlap=None, nfft_factor=8):
    if nperseg is None:
        nperseg = max(32, int(sampling_rate) // 16)

    nperseg = min(nperseg, len(signal))

    if noverlap is None:
        noverlap = int(0.9 * nperseg)

    noverlap = min(noverlap, nperseg - 1)

    frequencies, times, power = spectrogram(
        signal,
        fs=sampling_rate,
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nperseg * nfft_factor
    )

    return frequencies, times, power


def calculate_frequency(signal, time, min_frequency=20, max_frequency=400):
    sampling_rate = 1 / (time[1] - time[0])

    frequencies, spectrogram_time, power = calculate_spectrogram(
        signal, sampling_rate
    )

    valid_frequency = (
        (frequencies >= min_frequency) &
        (frequencies <= max_frequency)
    )

    frequencies = frequencies[valid_frequency]
    power = power[valid_frequency, :]

    strongest_indices = np.argmax(power, axis=0)
    tracked_frequency = frequencies[strongest_indices].astype(float)

    log_power = np.log(power + 1e-30)

    for column, peak in enumerate(strongest_indices):
        if 0 < peak < len(frequencies) - 1:
            left = log_power[peak - 1, column]
            center = log_power[peak, column]
            right = log_power[peak + 1, column]

            denominator = left - 2 * center + right

            if denominator != 0:
                offset = 0.5 * (left - right) / denominator
                tracked_frequency[column] += offset * (
                    frequencies[1] - frequencies[0]
                )

    maximum_power = np.max(power)
    column_power = np.max(power, axis=0)
    valid_points = column_power > maximum_power * 0.001

    tracked_time = spectrogram_time[valid_points] + time[0]
    tracked_frequency = tracked_frequency[valid_points]

    if len(tracked_frequency) > 2:
        peak_index = np.argmax(tracked_frequency)
        tracked_time = tracked_time[:peak_index + 1]
        tracked_frequency = tracked_frequency[:peak_index + 1]

    return tracked_time, tracked_frequency


def calculate_derivative(frequency, time):
    return np.gradient(frequency, time)


def calculate_chirp_mass(frequency, derivative):
    valid = (frequency > 0) & (derivative > 0)

    frequency = frequency[valid]
    derivative = derivative[valid]

    mass_seconds = (
        5 * derivative /
        (96 * np.pi**(8 / 3) * frequency**(11 / 3))
    )**(3 / 5)

    return mass_seconds / SOLAR_MASS_SECONDS


def calculate_cycles(frequency, time):
    return trapezoid(frequency, time)


def save_track(time, frequency, filename):
    Path(filename).parent.mkdir(parents=True, exist_ok=True)

    data = np.column_stack((time, frequency))

    np.savetxt(
        filename,
        data,
        delimiter=",",
        header="t,f",
        comments=""
    )


def save_mass_results(event, mass, cycles, filename):
    Path(filename).parent.mkdir(parents=True, exist_ok=True)

    median_mass = float(np.median(mass)) if len(mass) else np.nan
    mass_spread = float(np.std(mass)) if len(mass) else np.nan

    columns = [
        "event",
        "mass_derivative_median",
        "mass_derivative_spread",
        "n_cycles"
    ]

    row = [event, median_mass, mass_spread, cycles]
    rows = []

    if Path(filename).exists():
        old = np.genfromtxt(
            filename,
            delimiter=",",
            names=True,
            dtype=None,
            encoding="utf-8"
        )

        for item in np.atleast_1d(old):
            if item["event"] != event:
                rows.append([
                    item["event"],
                    item["mass_derivative_median"],
                    item["mass_derivative_spread"],
                    item["n_cycles"]
                ])

    rows.append(row)

    with open(filename, "w", encoding="utf-8") as file:
        file.write(",".join(columns) + "\n")

        for item in rows:
            file.write(",".join(map(str, item)) + "\n")


def save_spectrogram(
    signal,
    sampling_rate,
    track_time,
    track_frequency,
    filename,
    start_time=0
):
    Path(filename).parent.mkdir(parents=True, exist_ok=True)

    frequencies, times, power = calculate_spectrogram(
        signal, sampling_rate
    )

    plt.figure()

    plt.pcolormesh(
        times + start_time,
        frequencies,
        10 * np.log10(power + 1e-20),
        shading="auto"
    )

    plt.plot(track_time, track_frequency, "r.", markersize=3)

    plt.ylim(20, 400)
    plt.xlabel("Time (s)")
    plt.ylabel("Frequency (Hz)")

    plt.tight_layout()
    plt.savefig(filename)
    plt.close()


def save_derivative_plot(mass, filename):
    Path(filename).parent.mkdir(parents=True, exist_ok=True)

    plt.figure()
    plt.plot(mass)

    plt.xlabel("Track point")
    plt.ylabel("Chirp mass (solar masses)")

    plt.tight_layout()
    plt.savefig(filename)
    plt.close()


def process_signal(
    time,
    signal,
    sampling_rate,
    event,
    track_file,
    mass_file,
    spectrogram_file,
    derivative_file
):
    track_time, frequency = calculate_frequency(signal, time)

    derivative = calculate_derivative(frequency, track_time)
    mass = calculate_chirp_mass(frequency, derivative)
    cycles = calculate_cycles(frequency, track_time)

    save_track(track_time, frequency, track_file)
    save_mass_results(event, mass, cycles, mass_file)

    save_spectrogram(
        signal,
        sampling_rate,
        track_time,
        frequency,
        spectrogram_file,
        time[0]
    )

    save_derivative_plot(mass, derivative_file)

    return track_time, frequency, mass, cycles


if __name__ == "__main__":
    input_file = sys.argv[1]
    event = sys.argv[2]
    track_file = sys.argv[3]
    mass_file = sys.argv[4]
    spectrogram_file = sys.argv[5]
    derivative_file = sys.argv[6]
    t_event = float(sys.argv[7])

    data = np.load(input_file)

    time, signal = crop_window(data["t"], data["strain"], t_event)
    sampling_rate = float(data["fs"])

    process_signal(
        time,
        signal,
        sampling_rate,
        event,
        track_file,
        mass_file,
        spectrogram_file,
        derivative_file
    )