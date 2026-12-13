EVENTS = ["GW150914", "GW170817", "GW190521"]
DETECTORS = ["H1", "L1"]

H1_FILES = {
    "GW150914": "data/raw/H-H1_LOSC_16_V1-1126256640-4096.hdf5",
    "GW170817": "data/raw/H-H1_GWOSC_O2_16KHZ_R1-1187008512-4096.hdf5",
    "GW190521": "data/raw/H-H1_GWOSC_O3a_16KHZ_R1-1242439680-4096.hdf5",
}

RAW_FILES = [
    "data/raw/H-H1_LOSC_16_V1-1126256640-4096.hdf5",
    "data/raw/L-L1_LOSC_16_V1-1126256640-4096.hdf5",
    "data/raw/H-H1_GWOSC_O2_16KHZ_R1-1187008512-4096.hdf5",
    "data/raw/L-L1_GWOSC_O2_16KHZ_R1-1187008512-4096.hdf5",
    "data/raw/V-V1_GWOSC_O2_16KHZ_R1-1187008512-4096.hdf5",
    "data/raw/H-H1_GWOSC_O3a_16KHZ_R1-1242439680-4096.hdf5",
    "data/raw/L-L1_GWOSC_O3a_16KHZ_R1-1242439680-4096.hdf5",
    "data/raw/V-V1_GWOSC_O3a_16KHZ_R1-1242439680-4096.hdf5",
]


rule all:
    input:
        "data/events.csv",
        expand("results/figures/raw_{event}.png", event=EVENTS),
        expand("results/figures/asd_{event}.png", event=EVENTS),
        expand("results/figures/clean_{event}.png", event=EVENTS),
        expand("results/figures/spectrogram_{event}.png", event=EVENTS),
        expand("results/figures/derivative_{event}.png", event=EVENTS),
        "results/tables/derivative_mass.csv",
        expand("results/figures/fit_{event}.png", event=EVENTS),
        "results/figures/gd_convergence.png",
        expand("results/figures/bootstrap_{event}.png", event=EVENTS),
        "results/tables/mass_comparison.csv",
        "results/figures/noise_distribution.png",
        expand("results/figures/lag_{event}.png", event=EVENTS),
        "results/tables/noise_tests.csv",


rule download_data:
    output:
        RAW_FILES,
    shell:
        "python src/download_data.py data/raw"


rule build_events_csv:
    input:
        RAW_FILES,
    output:
        "data/events.csv",
    shell:
        "python src/load_data.py {output} {input}"


rule plot_raw:
    input:
        lambda wildcards: H1_FILES[wildcards.event],
    output:
        "results/figures/raw_{event}.png",
    shell:
        "python src/plot_raw.py {input} {output}"


rule clean_signal:
    input:
        events="data/events.csv",
        raw=RAW_FILES,
    output:
        npz=expand("results/clean/{event}_{det}.npz", event=EVENTS, det=DETECTORS),
        asd=expand("results/figures/asd_{event}.png", event=EVENTS),
        clean=expand("results/figures/clean_{event}.png", event=EVENTS),
    shell:
        "python src/clean_signal.py {input.events} results/clean results/figures"


rule track_chirp:
    input:
        events="data/events.csv",
        clean=expand("results/clean/{event}_{det}.npz", event=EVENTS, det=DETECTORS),
    output:
        tracks=expand("results/chirp/{event}_track.csv", event=EVENTS),
        table="results/tables/derivative_mass.csv",
        spec=expand("results/figures/spectrogram_{event}.png", event=EVENTS),
        deriv=expand("results/figures/derivative_{event}.png", event=EVENTS),
    shell:
        "python src/track_chirp.py {input.events} results/clean results/chirp {output.table} results/figures"


rule fit_chirp:
    input:
        tracks=expand("results/chirp/{event}_track.csv", event=EVENTS),
        deriv="results/tables/derivative_mass.csv",
        ref="data/reference_values.csv",
    output:
        table="results/tables/mass_comparison.csv",
        fit=expand("results/figures/fit_{event}.png", event=EVENTS),
        gd="results/figures/gd_convergence.png",
        boot=expand("results/figures/bootstrap_{event}.png", event=EVENTS),
    shell:
        "python src/fit_chirp.py results/chirp {input.deriv} {input.ref} {output.table} results/figures"


rule noise_stats:
    input:
        events="data/events.csv",
        raw=RAW_FILES,
        clean=expand("results/clean/{event}_{det}.npz", event=EVENTS, det=DETECTORS),
    output:
        table="results/tables/noise_tests.csv",
        dist="results/figures/noise_distribution.png",
        lag=expand("results/figures/lag_{event}.png", event=EVENTS),
    shell:
        "python src/noise_stats.py {input.events} results/clean {output.table} results/figures"
