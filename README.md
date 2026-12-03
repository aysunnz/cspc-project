# Estimating Chirp Mass from LIGO Strain Data

**CSPC Capstone Project – Computer Science for Physics and Chemistry, UFAZ, 2026**

Repository: https://github.com/aysunnz/cspc-project

## Overview

When two black holes merge, they emit a gravitational-wave "chirp": a signal whose
frequency and amplitude increase until the moment of merger. How fast the frequency
rises depends on a combination of the two masses called the **chirp mass**.

In this project we start from raw LIGO detector data (strain time series), clean the
signal, track the chirp in time–frequency space and estimate the chirp mass ourselves,
using only the tools covered in the course. We then compare our estimate with the
official values published by the LIGO–Virgo collaboration.

**Research question:** Can we recover the chirp mass of binary black-hole mergers from
raw LIGO strain data with the course tools, and how close is our estimate to the
official value?

We test three claims:

1. After cleaning, the signal frequency follows the theoretical law
   f^(-8/3) ∝ (t_c − t).
2. Our fitted chirp mass is statistically consistent with the official value.
3. After whitening, the detector noise is much closer to a normal (Gaussian)
   distribution than the raw noise.

## Team

| Member | Role | Main files |
|---|---|---|
| [Zabil Salayev] | Data loading, environment, Snakemake pipeline | `src/load_data.py`, `src/plot_raw.py`, `environment.yml`, `Snakefile` |
| [Habib Salmanli] | Spectral analysis and signal cleaning | `src/clean_signal.py` |
| [Nazim Garibov] | Chirp tracking, derivative and integral | `src/synthetic.py`, `src/track_chirp.py` |
| [Yusif Osmanli] | Fitting (gradient descent, `minimize`), bootstrap uncertainty | `src/fit_chirp.py` |
| [Alirza Abiyev] | Noise statistics and H1–L1 time delay | `src/noise_stats.py` |
| [Aysu Nazarli] | Paper, reference values, README, final checks | `data/reference_values.csv`, `README.md` |

Each member wrote and tested their own code. The same table appears in the
"Author Contributions" section of the paper.

## Dataset

- **Strain data:** *GWOSC Interstellar Data* (Kaggle) –
  https://www.kaggle.com/datasets/vijayveersingh/gwosc-interstellar-data
  Short segments of LIGO/Virgo strain data around gravitational-wave events from the
  O1, O2 and O3 observing runs.
- **Events used:** [GW150914, GW170817, GW190521] – detectors: [H1, L1]; sampling rate: [4096 / 16384] Hz.
- **Reference values:** official chirp masses and redshifts from the
  [GWOSC event catalog](https://gwosc.org), stored in `data/reference_values.csv`
  (catalog version: [e.g. GWTC-1]).
- **Data usage notes:** https://gwosc.org/yellow_box/ – used to justify our frequency
  band and filtering choices.

The raw files we use are stored in `data/raw/`, so no download or Kaggle account is
needed to reproduce the results.

**Acknowledgement:** This research has made use of data obtained from the
Gravitational Wave Open Science Center (gwosc.org), a service of the LIGO, Virgo and
KAGRA collaborations.

## How to reproduce

Requirements: [Miniconda](https://docs.conda.io/en/latest/miniconda.html) (or Anaconda) and Git.

```bash
# 1. Clone the repository
git clone https://github.com/aysunnz/cspc-project.git
cd cspc-project

# 2. Create and activate the environment (all versions are pinned)
conda env create -f environment.yml
conda activate [environment name from environment.yml]

# 3. Run the whole pipeline: raw data -> every figure and table in the paper
snakemake --cores 1

# 4. Run the tests
pytest
```

All outputs are written to `results/`. To see which steps would run without running
them, use `snakemake --cores 1 -n`.

## Pipeline

The `Snakefile` runs these steps in order:

| Step | Script | Input | Output |
|---|---|---|---|
| 1. Load and plot raw data | `src/load_data.py`, `src/plot_raw.py` | `data/raw/` | `results/figures/raw_{event}.png` |
| 2. Clean the signal (ASD, whitening, bandpass, notch) | `src/clean_signal.py` | raw strain | `results/clean/{event}_{det}.npz`, `results/figures/asd_{event}.png`, `results/figures/clean_{event}.png` |
| 3. Track the chirp, derivative and integral | `src/track_chirp.py` | cleaned strain | `results/chirp/{event}_track.csv`, `results/tables/derivative_mass.csv`, `results/figures/spectrogram_{event}.png` |
| 4. Fit, bootstrap and comparison | `src/fit_chirp.py` | chirp track, `data/reference_values.csv` | `results/tables/mass_comparison.csv`, `results/figures/fit_{event}.png`, `results/figures/gd_convergence.png`, `results/figures/bootstrap_{event}.png` |
| 5. Noise statistics and H1–L1 delay | `src/noise_stats.py` | raw and cleaned strain | `results/tables/noise_tests.csv`, `results/figures/noise_distribution.png`, `results/figures/lag_{event}.png` |

## Methods (course tools used)

- **Scientific software foundations (Lecture 1):** conda environment, Git/GitHub,
  NumPy, pytest, Snakemake.
- **Optimisation (Lecture 2):** our own gradient-descent implementation and
  `scipy.optimize.minimize` to fit the linearised chirp law; numerical derivative
  (`numpy.gradient`) for an independent mass estimate; trapezoid integration to count
  the number of wave cycles.
- **Statistics (Lecture 3):** histograms, Q–Q plots and the Shapiro–Wilk test for
  normality; t-test / Mann–Whitney comparison of detector noise; Pearson correlation
  to measure the H1–L1 arrival-time delay; bootstrap (Monte Carlo) uncertainty on the
  chirp mass.
- **Signal processing:** Welch amplitude spectral density, whitening, Butterworth
  bandpass and notch filters (zero-phase), spectrogram.

Random processes use a fixed seed, so every run gives the same results.

## Main results

[To be filled in after the analysis: our chirp mass ± uncertainty for each event,
the official value, the difference in σ, and the measured H1–L1 delay.
See `results/tables/mass_comparison.csv`.]

## Repository structure

```
cspc-project/
├── README.md
├── LICENSE
├── environment.yml        pinned dependencies
├── Snakefile              full pipeline
├── data/
│   ├── raw/               raw strain files
│   └── reference_values.csv
├── src/                   source code
├── tests/                 pytest tests
└── results/
    ├── clean/             cleaned strain
    ├── chirp/             chirp tracks
    ├── tables/            result tables
    └── figures/           all figures used in the paper
```

## AI usage

[List every AI tool the team used and exactly what for, e.g. "Claude was used to
explain the project requirements, to plan the division of work and to draft the
structure of this README." This must match the AI Usage Disclosure in the paper.]

## License

This project is released under the MIT License – see `LICENSE`.
The gravitational-wave data belong to the LIGO, Virgo and KAGRA collaborations and are
distributed by GWOSC under their own terms.
