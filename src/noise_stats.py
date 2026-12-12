import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from src.load_data import load_strain

EVENT_TIMES = {"GW150914": 2822.4, "GW170817": 370.4, "GW190521": 3287.4}


def select_noise(t, x, raw, fs, t_event, exclude=1.0):
    """Remove the event window and data gaps."""
    idx = np.round(t * fs).astype(int)
    keep = (np.abs(t - t_event) > exclude) & (raw[idx] != 0)
    return x[keep]


def subsample(x, n=3000, seed=42):
    """Pick n random points."""
    rng = np.random.default_rng(seed)
    return rng.choice(x, size=min(n, len(x)), replace=False)


def correlation_by_lag(a, b, start, stop, max_shift):
    """Correlate a[start:stop] with b shifted by each lag (in samples)."""
    lags = np.arange(-max_shift, max_shift + 1)
    r = np.array([stats.pearsonr(a[start:stop], b[start + k:stop + k])[0] for k in lags])
    return lags, r


def compare_noise(a, b):
    """t-test if both samples look normal, otherwise Mann-Whitney."""
    if stats.shapiro(a).pvalue > 0.05 and stats.shapiro(b).pvalue > 0.05:
        return "t-test", stats.ttest_ind(a, b)
    return "Mann-Whitney", stats.mannwhitneyu(a, b)


if __name__ == "__main__":
    h1_raw, l1_raw, h1_clean, l1_clean, event, fig_dir, table_dir = sys.argv[1:8]
    t_event = EVENT_TIMES[event]
    figures, tables = Path(fig_dir), Path(table_dir)
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)

    rows, samples, clean = [], {}, {}
    for det, raw_file, clean_file in [("H1", h1_raw, h1_clean), ("L1", l1_raw, l1_clean)]:
        t_raw, raw, fs = load_strain(raw_file)
        data = np.load(clean_file)
        clean[det] = (data["t"], data["strain"])
        for label, t, x in [("raw", t_raw, raw), ("clean", *clean[det])]:
            sample = subsample(select_noise(t, x, raw, fs, t_event))
            samples[det, label] = sample
            res = stats.shapiro(sample)
            rows.append((f"Shapiro {det} {label}", res.statistic, res.pvalue))

    name, res = compare_noise(samples["H1", "clean"], samples["L1", "clean"])
    rows.append((f"{name} H1 vs L1 clean", res.statistic, res.pvalue))

    t, h1 = clean["H1"]
    l1 = clean["L1"][1]
    start, stop = np.searchsorted(t, [t_event - 0.1, t_event + 0.1])
    lags, r = correlation_by_lag(h1, l1, start, stop, int(0.010 * fs))
    best = np.argmax(np.abs(r))
    lag_ms = lags / fs * 1000
    rows.append((f"Best lag (ms) {event}", lag_ms[best], np.nan))
    rows.append((f"Correlation at best lag {event}", r[best], np.nan))

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for row, label in enumerate(["raw", "clean"]):
        axes[row, 0].hist(samples["H1", label], bins=50)
        axes[row, 0].set(title=f"H1 {label} noise", xlabel="Strain" if label == "raw" else "Whitened strain", ylabel="Count")
        stats.probplot(samples["H1", label], dist="norm", plot=axes[row, 1])
    fig.tight_layout()
    fig.savefig(figures / "noise_distribution.png", dpi=200)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(lag_ms, r)
    ax.plot(lag_ms[best], r[best], "ro")
    ax.set(xlabel="Lag (ms)", ylabel="Pearson correlation", title=event)
    fig.tight_layout()
    fig.savefig(figures / f"lag_{event}.png", dpi=200)

    table = pd.DataFrame(rows, columns=["test", "statistic", "p_value"])
    table.to_csv(tables / "noise_tests.csv", index=False)
    print(table.to_string(index=False))