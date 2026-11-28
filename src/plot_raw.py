from pathlib import Path
import sys
import matplotlib.pyplot as plt

try:
    from load_data import get_file_metadata, load_strain
except ImportError:
    from src.load_data import get_file_metadata, load_strain


def plot_raw_strain(input_hdf5: str | Path, output_png: str | Path) -> None:
    """Plot raw detector strain versus time and save to PNG."""
    t, strain, fs = load_strain(input_hdf5)
    meta = get_file_metadata(input_hdf5)
    step = max(1, fs // 1024)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t[::step], strain[::step], linewidth=0.4, color="steelblue")
    ax.set_title(f"Raw Gravitational-Wave Strain — {meta['event']} ({meta['detector']}, {fs} Hz)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Strain (dimensionless)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    out_path = Path(output_png)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python src/plot_raw.py <input_hdf5> <output_png>")
    plot_raw_strain(sys.argv[1], sys.argv[2])
