import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.load import load_har  # noqa: E402


@pytest.fixture(scope="session")
def har_data():
    data_root = REPO_ROOT / "data" / "UCI HAR Dataset"
    train, test = load_har(data_root)
    return train, test
