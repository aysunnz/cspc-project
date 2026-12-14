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
| Zabil Salayev | Data download and loading, first environment file, raw data plots, final Snakefile, running the full pipeline | `src/download_data.py`, `src/load_data.py`, `src/plot_raw.py`, `tests/test_load_data.py`, `Snakefile` |
| Habib Salmanli | Spectral analysis and signal cleaning | `src/clean_signal.py`, `tests/test_clean_signal.py` |
| Nazim Garibov | Chirp tracking, derivative and integral | `src/synthetic.py`, `src/track_chirp.py`, `tests/test_track_chirp.py`, `tests/test_synthetic.py` |
| Yusif Osmanli | Fitting (gradient descent, `minimize`), bootstrap uncertainty | `src/fit_chirp.py`, `tests/test_fit_chirp.py` |
| Alirza Abiyev | Noise statistics and H1–L1 time delay | `src/noise_stats.py`, `tests/test_noise_stats.py` |
| Aysu Nazarli | Team coordination, GitHub repository, reference values, environment, pytest config and first version of the Snakefile, fix of the data download links, consistency checks, paper and README, AI usage statements, final submission | `data/reference_values.csv`, `README.md`, `environment.yml`, `pytest.ini` |
The same table appears in the "Author Contributions" section of the paper.

## Dataset

- **Strain data:** *GWOSC Interstellar Data* (Kaggle) –
  https://www.kaggle.com/datasets/vijayveersingh/gwosc-interstellar-data
  LIGO/Virgo strain data around gravitational-wave events from the O1, O2 and O3
  observing runs, originally released by GWOSC.
- **Events used:** GW150914, GW170817, GW190521 – detectors H1 and L1; 4096-second
  HDF5 files sampled at 16384 Hz.
- **Reference values:** official chirp masses and redshifts from the
  [GWOSC event catalog](https://gwosc.org), stored in `data/reference_values.csv`
  (GWTC-2.1 for GW150914 and GW190521, GWTC-1 for GW170817).
- **Data usage notes:** https://gwosc.org/yellow_box/ – used to justify our frequency
  band and filtering choices.

The raw files are not stored in the repository because of their size (`*.hdf5` is in
`.gitignore`). The first step of the pipeline (`src/download_data.py`) downloads the same
files directly from the GWOSC archive into `data/raw/`, so no Kaggle account is needed.
The download is large and can take some time.

**Acknowledgement:** This research has made use of data obtained from the
Gravitational Wave Open Science Center (gwosc.org), a service of the LIGO, Virgo and
KAGRA collaborations.

## How to reproduce

Requirements: [Miniconda](https://docs.conda.io/en/latest/miniconda.html) (or Anaconda) and Git.

```bash
git clone https://github.com/aysunnz/cspc-project.git
cd cspc-project
conda env create -f environment.yml
conda activate final
snakemake --cores 1
pytest
```

All outputs are written to `results/`. Run `pytest` after `snakemake`, because one
test checks the downloaded raw files. To see which steps would run without running
them, use `snakemake --cores 1 -n`; to regenerate everything from scratch, use
`snakemake --cores 1 --forcerun events`.

## Pipeline

The `Snakefile` runs these steps in order:

| Step | Script | Input | Output |
|---|---|---|---|
| 1. Download raw data | `src/download_data.py` | GWOSC archive | `data/raw/*.hdf5` |
| 2. List the files | `src/load_data.py` | `data/raw/` | `data/events.csv` |
| 3. Clean the signal (ASD, whitening, bandpass, notch) | `src/clean_signal.py` | raw strain | `results/clean/{event}_{det}.npz`, `results/figures/asd_{event}.png`, `results/figures/clean_{event}.png` |
| 4. Track the chirp, derivative and integral | `src/track_chirp.py` | cleaned strain | `results/chirp/{event}_track.csv`, `results/tables/derivative_mass.csv`, `results/figures/spectrogram_{event}.png` |
| 5. Fit, bootstrap and comparison | `src/fit_chirp.py` | chirp track, `data/reference_values.csv` | `results/tables/mass_comparison.csv`, `results/figures/fit_{event}.png`, `results/figures/gd_convergence.png`, `results/figures/bootstrap_{event}.png` |
| 6. Noise statistics and H1–L1 delay | `src/noise_stats.py` | raw and cleaned strain | `results/tables/noise_tests.csv`, `results/figures/noise_distribution.png`, `results/figures/lag_{event}.png` |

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

Detector-frame chirp mass (solar masses), from `results/tables/mass_comparison.csv`:

| Event | This work | Official (GWOSC) | Difference |
|---|---|---|---|
| GW150914 | 7.4 ± 1.0 | 30.69 | fails |
| GW170817 | 1.191 ± 0.019 | 1.198 | 0.4σ |
| GW190521 | 0.77 ± 0.05 | 98.75 | fails |

The method works for the long chirp of GW170817. For GW150914 the chirp tracker
follows a remaining 60 Hz power-line signal, and GW190521 is too short to track.

After cleaning, the noise of both detectors is consistent with a normal distribution
(Shapiro–Wilk p = 0.23 for H1 and p = 0.60 for L1). The GW150914 signal reaches the
two detectors 7.3 ms apart, less than the ~10 ms light travel time between them.

## Repository structure

```
cspc-project/
├── README.md
├── LICENSE
├── environment.yml        pinned dependencies
├── Snakefile              full pipeline
├── pytest.ini             pytest configuration
├── data/
│   ├── raw/               raw strain files (downloaded by the pipeline)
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

- **Claude (Anthropic), Aysu Nazarli:** to understand the project and the physics, to
  review the team's code, to draft the text of the paper, which the team then checked and edited.
- **Gemini 4 Hydrogen (Google), Yusif Osmanli:** to fix grammar mistakes, to understand
  error messages, and to check the code for small bugs.
- **Claude Sonnet 5.5 (Anthropic), Alirza Abiyev:** to check the code and fix some mistakes.
- **ChatGPT (OpenAI) and Claude Sonnet 5.5 (Anthropic), Nazim Garibov:** ChatGPT to
  understand the algorithms and to fix grammar in the README; Claude to help write the
  more complex parts of the code.
- **Claude (Anthropic) and Gemini (Google), Habib Salmanli:** Claude to understand
  concepts (Fourier transform, ASD, whitening, filters), read error messages and check
  wording and tests; Gemini to plan the steps and check code and plots.
- **Gemini 4 Hydrogen (Google), Zabil Salayev:** to review the output and to debug the code.

## License

This project is released under the MIT License – see `LICENSE`.
The gravitational-wave data belong to the LIGO, Virgo and KAGRA collaborations and are
distributed by GWOSC under their own terms.
