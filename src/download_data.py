from pathlib import Path
import re
import sys
import urllib.parse
import urllib.request

ARCHIVE_URLS = [
    "https://gwosc.org/archive/O1_16KHZ/",
    "https://gwosc.org/archive/O2_16KHZ_R1/",
    "https://gwosc.org/archive/O3a_16KHZ_R1/",
]

TARGET_FILES = [
    "H-H1_LOSC_16_V1-1126256640-4096.hdf5",
    "L-L1_LOSC_16_V1-1126256640-4096.hdf5",
    "H-H1_GWOSC_O2_16KHZ_R1-1187008512-4096.hdf5",
    "L-L1_GWOSC_O2_16KHZ_R1-1187008512-4096.hdf5",
    "V-V1_GWOSC_O2_16KHZ_R1-1187008512-4096.hdf5",
    "H-H1_GWOSC_O3a_16KHZ_R1-1242439680-4096.hdf5",
    "L-L1_GWOSC_O3a_16KHZ_R1-1242439680-4096.hdf5",
    "V-V1_GWOSC_O3a_16KHZ_R1-1242439680-4096.hdf5",
]


def find_file_urls(archive_urls: list[str], filenames: list[str]) -> dict[str, str]:
    """Resolve direct GWOSC download links from the observing-run archive pages."""
    found: dict[str, str] = {}
    for page_url in archive_urls:
        html = urllib.request.urlopen(page_url, timeout=30).read().decode("utf-8", errors="ignore")
        for fname in filenames:
            if fname in found:
                continue
            match = re.search(rf'href=["\']([^"\']*{re.escape(fname)})["\']', html)
            if match:
                found[fname] = urllib.parse.urljoin(page_url, match.group(1))
    return found


def download_raw_files(output_dir: str | Path, filenames: list[str] | None = None) -> None:
    """Download missing GWOSC HDF5 files into output_dir."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    targets = filenames or TARGET_FILES
    missing = [f for f in targets if not (out_path / f).exists()]

    if not missing:
        print("All raw HDF5 files already exist locally.")
        return

    url_map = find_file_urls(ARCHIVE_URLS, missing)
    for fname in missing:
        if fname not in url_map:
            raise RuntimeError(f"Could not locate {fname} on GWOSC archive pages.")
        dest = out_path / fname
        print(f"Downloading {fname}...")
        urllib.request.urlretrieve(url_map[fname], dest)


if __name__ == "__main__":
    # Usage: python src/download_data.py data/raw
    target_dir = sys.argv[1] if len(sys.argv) > 1 else "data/raw"
    download_raw_files(target_dir)
