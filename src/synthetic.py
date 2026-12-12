import numpy as np


def generate_chirp(t, f0, k):
    phase = 2 * np.pi * (f0 * t + 0.5 * k * t**2)
    return np.sin(phase)
