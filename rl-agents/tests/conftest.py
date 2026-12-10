from pathlib import Path

import pytest

from kreda.envs.galaxy_store import GalaxyStore


@pytest.fixture
def store() -> GalaxyStore:
    fixture = Path(__file__).parent / "fixtures" / "galaxies_tiny.csv"
    return GalaxyStore.from_csv(fixture, n_bins=4)

