from pathlib import Path
import sys
import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.load_data import load_strain

RAW_FILES = sorted((ROOT_DIR / "data" / "raw").glob("*.hdf5"))


def test_raw_files_exist() -> None:
    assert len(RAW_FILES) > 0, f"No .hdf5 files found in {ROOT_DIR / 'data' / 'raw'}"


@pytest.mark.parametrize("hdf5_path", RAW_FILES, ids=lambda p: p.name)
def test_load_strain_properties(hdf5_path: Path) -> None:
    t, strain, sample_rate = load_strain(hdf5_path)

    assert len(t) == len(strain)
    assert np.allclose(np.diff(t), 1.0 / sample_rate)
    assert not np.isnan(strain).any()
    assert sample_rate in (4096, 16384)
