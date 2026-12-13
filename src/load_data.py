from pathlib import Path
import sys
import h5py
import numpy as np
import pandas as pd

GPS_TO_EVENT = {
    1126259447: "GW150914",
    1126256640: "GW150914",
    1187008512: "GW170817",
    1242439680: "GW190521",
}


def load_strain(filepath: str | Path) -> tuple[np.ndarray, np.ndarray, int]:
    """Read a GWOSC HDF5 file and return (time_sec, strain, sample_rate)."""
    with h5py.File(filepath, "r") as f:
        strain_ds = f["strain/Strain"]
        strain = np.asarray(strain_ds[:], dtype=np.float64)
        dt = float(strain_ds.attrs["Xspacing"])
        sample_rate = int(round(1.0 / dt))

    # Replace detector lock-loss dropout gaps (NaN) with 0.0 so downstream FFTs/filters work
    strain = np.nan_to_num(strain, nan=0.0, posinf=0.0, neginf=0.0)
    t = np.arange(len(strain), dtype=np.float64) / sample_rate
    return t, strain, sample_rate


def get_file_metadata(filepath: str | Path) -> dict:
    """Extract event, GPS start time, detector, relative path, and sample rate."""
    path = Path(filepath)
    with h5py.File(path, "r") as f:
        dt = float(f["strain/Strain"].attrs["Xspacing"])
        sample_rate = int(round(1.0 / dt))
        gps_time = int(round(float(f["meta/GPSstart"][()])))

        if "meta/Detector" in f:
            raw_det = f["meta/Detector"][()]
            detector = raw_det.decode() if isinstance(raw_det, bytes) else str(raw_det)
        else:
            detector = path.name.split("-")[0] + "1"

    event = GPS_TO_EVENT.get(gps_time, f"GPS_{gps_time}")
    return {
        "event": event,
        "gps_time": gps_time,
        "detector": detector.strip(),
        "file": path.as_posix(),
        "sample_rate": sample_rate,
    }


def build_events_csv(raw_files: list[str | Path], output_csv: str | Path) -> pd.DataFrame:
    """Create data/events.csv with one row per event and detector."""
    rows = [get_file_metadata(f) for f in sorted(raw_files)]
    df = pd.DataFrame(rows, columns=["event", "gps_time", "detector", "file", "sample_rate"])
    df = df.sort_values(["event", "detector"]).reset_index(drop=True)
    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return df


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit("Usage: python src/load_data.py <output_csv> <raw_hdf5_files...>")
    build_events_csv(sys.argv[2:], sys.argv[1])
