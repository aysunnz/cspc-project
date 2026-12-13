import numpy as np

SOLAR_MASS_SECONDS = 4.925e-6


def generate_chirp(chirp_mass, sampling_rate, duration, noise_level=0.0,
                   start_frequency=35, max_frequency=300, seed=42,
                   time_before_merger=0.005):
    time = np.arange(0, duration, 1 / sampling_rate)

    mass_seconds = SOLAR_MASS_SECONDS * chirp_mass
    merger_time = duration + time_before_merger
    time_to_merger = merger_time - time

    frequency = (
        (1 / np.pi) * (5 / 256)**(3 / 8)
        * mass_seconds**(-5 / 8)
        * time_to_merger**(-3 / 8)
    )

    valid = (frequency >= start_frequency) & (frequency <= max_frequency)
    time = time[valid]
    frequency = frequency[valid]

    phase = 2 * np.pi * np.cumsum(frequency) / sampling_rate
    amplitude = (frequency / np.max(frequency))**(2 / 3)
    signal = amplitude * np.cos(phase)

    rng = np.random.default_rng(seed)
    signal = signal + noise_level * rng.normal(0, 1, len(signal))

    return time, signal, frequency