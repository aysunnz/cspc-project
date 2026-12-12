import numpy as np
from scipy.signal import hilbert

def calculate_frequency(signal, time):
	analytic_signal = hilbert(signal)
	phase = np.unwrap(np.angle(analytic_signal))
	frequency = np.gradient(phase, time) / (2 * np.pi)
	return frequency

def calculate_derivative(frequency, time):
	derivative = np.gradient(frequency, time)
	return derivative

def calculate_cycles(frequency, time):
	cycles = np.trapezoid(frequency, time)
	return cycles

