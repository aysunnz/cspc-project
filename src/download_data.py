from pathlib import Path
import sys
import urllib.request

# Raw 4096-second strain files (16 kHz) used in this project.
TARGET_FILES = [
    "H-H1_LOSC_16_V1-1126256640-4096.hdf5",
    "L-L1_LOSC_16_V1-1126256640-4096.hdf5",
    "H-H1_GWOSC_O2_16KHZ_R1-1187008512-4096.hdf5",
    "L-L1_GWOSC_O2_16KHZ_R1-1187008512-4096.hdf5",
    "H-H1_GWOSC_O3a_16KHZ_R1-1242439680-4096.hdf5",
    "L-L1_GWOSC_O3a_16KHZ_R1-1242439680-4096.hdf5",
]

BASE_URL = "https://gwosc.org/archive/data"


def file_url(fname: str) -> str:
    """Build the direct GWOSC download link for one strain file.

    GWOSC stores each file in a folder named after its GPS start time
    rounded down to a multiple of 2**20 seconds.
    """
    gps_start = int(fname.split("-")[2])
    folder = gps_start - gps_start % 2**20
    if "_LOSC_16_" in fname:
        run = "O1_16KHZ"
    elif "_O2_16KHZ_R1" in fname:
        run = "O2_16KHZ_R1"
    elif "_O3a_16KHZ_R1" in fname:
        run = "O3a_16KHZ_R1"
    else:
        raise ValueError(f"Unknown observing run for {fname}")
    return f"{BASE_URL}/{run}/{folder}/{fname}"


def download_raw_files(output_dir: str | Path, filenames: list[str] | None = None) -> None:
    """Download missing GWOSC HDF5 files into output_dir."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    targets = filenames or TARGET_FILES
    missing = [f for f in targets if not (out_path / f).exists()]

    if not missing:
        print("All raw HDF5 files already exist locally.")
        return

    for fname in missing:
        dest = out_path / fname
        tmp = out_path / (fname + ".part")
        url = file_url(fname)
        print(f"Downloading {fname} from {url} ...")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(dest)


if __name__ == "__main__":
    # Usage: python src/download_data.py data/raw
    target_dir = sys.argv[1] if len(sys.argv) > 1 else "data/raw"
    download_raw_files(target_dir)
