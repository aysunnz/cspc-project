import numpy as np
from src.synthetic import generate_chirp
from src.track_chirp import calculate_frequency, calculate_derivative, calculate_cycles

def test_generate_chirp():
	 t = np.linspace(0, 1, 1000)
	 signal = generate_chirp(t, 10, 20)
	 assert len(signal) == len(t)

def test_calculate_frequency():
	 t = np.linspace(0, 1, 1000)
	 signal = generate_chirp(t, 10, 20)
	 frequency = calculate_frequency(signal, t)
	 assert abs(np.mean(frequency[100:-100]) - 20) < 0.1

def test_calculate_derivative():
	 t = np.linspace(0, 1, 1000)
	 frequency = 10 + 20 * t
	 derivative = calculate_derivative(frequency, t)
	 assert abs(np.mean(derivative[100:-100]) - 20) < 0.01

def test_calculate_cycles():
	 t = np.linspace(0, 1, 1000)
	 frequency = 10 + 20 * t
	 cycles = calculate_cycles(frequency, t)
	 assert abs(cycles - 20) < 0.01
