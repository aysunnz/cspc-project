from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize

G_MSUN_C3 = 4.925e-6


def slope_to_chirp_mass(slope: float) -> float:
    A = -slope
    if A <= 0:
        return np.nan
    gm_c3 = (5.0 * A / (256.0 * np.pi ** (8.0 / 3.0))) ** (3.0 / 5.0)
    return float(gm_c3 / G_MSUN_C3)


def chirp_mass_to_slope(mass_solar: float) -> float:
    gm_c3 = mass_solar * G_MSUN_C3
    A = (256.0 / 5.0) * (np.pi ** (8.0 / 3.0)) * (gm_c3 ** (5.0 / 3.0))
    return float(-A)


def make_synthetic_track(mass_solar: float = 30.0, t_c: float = 0.2, n_points: int = 40, noise_std: float = 0.0, seed: int = 42):
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, t_c - 0.015, n_points)
    slope = chirp_mass_to_slope(mass_solar)
    intercept = -slope * t_c
    f = (intercept + slope * t) ** (-3.0 / 8.0)
    if noise_std > 0:
        f = np.clip(f + rng.normal(0.0, noise_std, size=n_points), 10.0, None)
    return t, f


def fit_gradient_descent(t: np.ndarray, y: np.ndarray, lr: float = 0.05, n_iter: int = 1500):
    t_mean, t_std = np.mean(t), np.std(t)
    y_mean, y_std = np.mean(y), np.std(y)
    tn = (t - t_mean) / t_std
    yn = (y - y_mean) / y_std

    a, b = 0.0, 0.0
    losses = []
    for _ in range(n_iter):
        err = (a + b * tn) - yn
        losses.append(float(np.mean(err ** 2)))
        a -= lr * 2.0 * np.mean(err)
        b -= lr * 2.0 * np.mean(err * tn)

    slope = b * (y_std / t_std)
    intercept = y_mean + y_std * a - slope * t_mean
    return float(intercept), float(slope), losses


def fit_scipy_minimize(t: np.ndarray, y: np.ndarray):
    t_mean, t_std = np.mean(t), np.std(t)
    y_mean, y_std = np.mean(y), np.std(y)
    tn = (t - t_mean) / t_std
    yn = (y - y_mean) / y_std

    res = minimize(lambda p: np.mean((p[0] + p[1] * tn - yn) ** 2), x0=[0.0, 0.0])
    slope = res.x[1] * (y_std / t_std)
    intercept = y_mean + y_std * res.x[0] - slope * t_mean
    return float(intercept), float(slope)


def bootstrap_chirp_mass(t: np.ndarray, y: np.ndarray, n_boot: int = 1000, seed: int = 42):
    rng = np.random.default_rng(seed)
    n = len(t)
    masses = []
    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        if np.std(t[idx]) == 0:
            continue
        slope, _ = np.polyfit(t[idx], y[idx], 1)
        m = slope_to_chirp_mass(slope)
        if np.isfinite(m) and m > 0:
            masses.append(m)

    masses = np.array(masses)
    med = float(np.median(masses))
    p16, p84 = np.percentile(masses, [16, 84])
    err = float(0.5 * (p84 - p16))
    return med, err, masses


def save_plots(t, y, intercept, slope, losses, boot_masses, med, ref_mass, event, fig_dir: Path):
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Linear fit plot
    t_line = np.linspace(t.min(), t.max(), 200)
    plt.figure(figsize=(6.5, 4))
    plt.scatter(t, y, color="navy", label="Data $f(t)^{-8/3}$")
    plt.plot(t_line, intercept + slope * t_line, color="crimson", label="Linear fit")
    plt.xlabel("Time (s)")
    plt.ylabel(r"$f^{-8/3}$ ($\mathrm{Hz}^{-8/3}$)")
    plt.title(f"Chirp Fit — {event}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / f"fit_{event}.png", dpi=200)
    plt.close()

    # 2. Gradient descent convergence plot
    plt.figure(figsize=(6.5, 4))
    plt.plot(losses, color="darkgreen")
    plt.yscale("log")
    plt.xlabel("Iteration")
    plt.ylabel("Standardized MSE Loss")
    plt.title("Gradient Descent Convergence")
    plt.tight_layout()
    plt.savefig(fig_dir / "gd_convergence.png", dpi=200)
    plt.close()

    # 3. Bootstrap histogram
    plt.figure(figsize=(6.5, 4))
    plt.hist(boot_masses, bins=30, color="steelblue", edgecolor="black", alpha=0.75)
    plt.axvline(med, color="navy", lw=2, label=f"Median: {med:.2f} $M_\\odot$")
    if np.isfinite(ref_mass):
        plt.axvline(ref_mass, color="crimson", ls="--", lw=2, label=f"Official: {ref_mass:.2f} $M_\\odot$")
    plt.xlabel(r"Detector-frame Chirp Mass ($M_\odot$)")
    plt.ylabel("Count")
    plt.title(f"Bootstrap Distribution — {event}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / f"bootstrap_{event}.png", dpi=200)
    plt.close()


def run_fit(track_files: list[str], ref_csv: str, deriv_csv: str, out_csv: str, fig_dir: str):
    ref_df = pd.read_csv(ref_csv) if Path(ref_csv).exists() else pd.DataFrame()
    deriv_df = pd.read_csv(deriv_csv) if Path(deriv_csv).exists() else pd.DataFrame()
    rows = []

    for fpath in track_files:
        p = Path(fpath)
        event = p.stem.replace("_track", "")
        df = pd.read_csv(p)
        t = df["t"].to_numpy(dtype=float)
        y = df["f"].to_numpy(dtype=float) ** (-8.0 / 3.0)

        intercept_gd, slope_gd, losses = fit_gradient_descent(t, y)
        _, slope_opt = fit_scipy_minimize(t, y)

        mass_gd = slope_to_chirp_mass(slope_gd)
        mass_opt = slope_to_chirp_mass(slope_opt)
        med, err, boot_masses = bootstrap_chirp_mass(t, y)

        ref_det, ref_err = np.nan, np.nan
        if not ref_df.empty and event in ref_df["event"].values:
            r = ref_df[ref_df["event"] == event].iloc[0]
            ref_det = float(r["chirp_mass_detector"])
            ref_err = 0.5 * (float(r["chirp_mass_err_plus"]) + float(r["chirp_mass_err_minus"])) * (1.0 + float(r["redshift"]))

        deriv_mass = np.nan
        if not deriv_df.empty and "event" in deriv_df.columns and event in deriv_df["event"].values:
            deriv_mass = float(deriv_df[deriv_df["event"] == event].iloc[0]["mass_derivative_median"])

        total_err = np.sqrt(err ** 2 + ref_err ** 2) if np.isfinite(ref_err) else np.nan
        sigma_diff = abs(med - ref_det) / total_err if (np.isfinite(total_err) and total_err > 0) else np.nan

        save_plots(t, y, intercept_gd, slope_gd, losses, boot_masses, med, ref_det, event, Path(fig_dir))

        rows.append({
            "event": event,
            "mass_gd": round(mass_gd, 3),
            "mass_minimize": round(mass_opt, 3),
            "mass_bootstrap_median": round(med, 3),
            "mass_err": round(err, 3),
            "mass_derivative": round(deriv_mass, 3) if np.isfinite(deriv_mass) else np.nan,
            "official_mass_detector": round(ref_det, 3) if np.isfinite(ref_det) else np.nan,
            "sigma_difference": round(sigma_diff, 3) if np.isfinite(sigma_diff) else np.nan,
        })

    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    res_df = pd.DataFrame(rows)
    res_df.to_csv(out_path, index=False)
    print(res_df.to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) < 6:
        raise SystemExit("Usage: python src/fit_chirp.py <out_csv> <fig_dir> <ref_csv> <deriv_csv> <track_csvs...>")
    run_fit(sys.argv[5:], sys.argv[3], sys.argv[4], sys.argv[1], sys.argv[2])
