EVENTS = {"GW150914": 2822.4, "GW170817": 370.4, "GW190521": 3287.4}

RAW = [
    "data/raw/H-H1_LOSC_16_V1-1126256640-4096.hdf5",
    "data/raw/L-L1_LOSC_16_V1-1126256640-4096.hdf5",
    "data/raw/H-H1_GWOSC_O2_16KHZ_R1-1187008512-4096.hdf5",
    "data/raw/L-L1_GWOSC_O2_16KHZ_R1-1187008512-4096.hdf5",
    "data/raw/H-H1_GWOSC_O3a_16KHZ_R1-1242439680-4096.hdf5",
    "data/raw/L-L1_GWOSC_O3a_16KHZ_R1-1242439680-4096.hdf5",
]


rule all:
    input:
        "results/tables/mass_comparison.csv",
        "results/tables/noise_tests.csv",
        expand("results/figures/spectrogram_{event}.png", event=EVENTS),
        expand("results/figures/asd_{event}.png", event=EVENTS),


rule download:
    output:
        RAW
    shell:
        "python src/download_data.py data/raw"


rule events:
    input:
        RAW
    output:
        "data/events.csv"
    shell:
        "python src/load_data.py {output} {input}"


rule clean:
    input:
        "data/events.csv"
    output:
        expand("results/clean/{event}_{det}.npz", event=EVENTS, det=["H1", "L1"]),
        expand("results/figures/asd_{event}.png", event=EVENTS),
        expand("results/figures/clean_{event}.png", event=EVENTS),
    shell:
        "python -c \"from src.clean_signal import run_all_events; run_all_events()\""


rule track:
    input:
        "results/clean/{event}_H1.npz"
    output:
        track="results/chirp/{event}_track.csv",
        spec="results/figures/spectrogram_{event}.png",
        deriv="results/figures/derivative_{event}.png",
    params:
        t_event=lambda w: EVENTS[w.event]
    shell:
        "python src/track_chirp.py {input} {wildcards.event} {output.track} "
        "results/tables/derivative_mass.csv {output.spec} {output.deriv} {params.t_event}"


rule fit:
    input:
        tracks=expand("results/chirp/{event}_track.csv", event=EVENTS),
        ref="data/reference_values.csv",
    output:
        "results/tables/mass_comparison.csv"
    shell:
        "python src/fit_chirp.py {output} results/figures {input.ref} "
        "results/tables/derivative_mass.csv {input.tracks}"


rule noise:
    input:
        h1_raw=RAW[0],
        l1_raw=RAW[1],
        h1="results/clean/GW150914_H1.npz",
        l1="results/clean/GW150914_L1.npz",
    output:
        "results/tables/noise_tests.csv",
        "results/figures/noise_distribution.png",
        "results/figures/lag_GW150914.png",
    shell:
        "python -m src.noise_stats {input.h1_raw} {input.l1_raw} {input.h1} {input.l1} "
        "GW150914 results/figures results/tables"
