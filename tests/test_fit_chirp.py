import numpy as np
import pytest
from src.fit_chirp import (
    slope_to_chirp_mass,
    chirp_mass_to_slope,
    make_synthetic_track,
    fit_gradient_descent,
    fit_scipy_minimize,
    bootstrap_chirp_mass,
)


def test_mass_slope_roundtrip():
    slope = chirp_mass_to_slope(28.5)
    assert slope_to_chirp_mass(slope) == pytest.approx(28.5, rel=1e-6)


def test_synthetic_noiseless_recovery():
    t, f = make_synthetic_track(mass_solar=30.0, t_c=0.2, n_points=50, noise_std=0.0)
    y = f ** (-8.0 / 3.0)
    _, slope_gd, _ = fit_gradient_descent(t, y)
    assert slope_to_chirp_mass(slope_gd) == pytest.approx(30.0, rel=1e-2)


def test_gd_matches_minimize():
    t, f = make_synthetic_track(mass_solar=25.0, t_c=0.25, n_points=45, noise_std=1.5, seed=7)
    y = f ** (-8.0 / 3.0)
    _, slope_gd, _ = fit_gradient_descent(t, y)
    _, slope_opt = fit_scipy_minimize(t, y)
    assert slope_gd == pytest.approx(slope_opt, rel=1e-2)


def test_bootstrap_reproducible():
    t, f = make_synthetic_track(mass_solar=30.0, t_c=0.2, n_points=40, noise_std=2.0, seed=42)
    y = f ** (-8.0 / 3.0)
    med1, err1, _ = bootstrap_chirp_mass(t, y, n_boot=200, seed=42)
    med2, err2, _ = bootstrap_chirp_mass(t, y, n_boot=200, seed=42)
    assert med1 == med2
    assert err1 == err2
