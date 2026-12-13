import numpy as np

from src.synthetic import generate_chirp


def test_generate_chirp():
    time, signal, frequency = generate_chirp(30, 4096, 0.5, 0.01)

    assert len(time) == len(signal) == len(frequency)
    assert len(time) > 0
    assert np.all(frequency <= 300)
    assert np.all(np.diff(frequency) > 0)


def test_chirp_is_reproducible_with_seed():
    first = generate_chirp(30, 4096, 0.5, 0.1, seed=1)[1]
    second = generate_chirp(30, 4096, 0.5, 0.1, seed=1)[1]

    assert np.array_equal(first, second)