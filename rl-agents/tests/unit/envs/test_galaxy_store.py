from pathlib import Path

import numpy as np
import pytest

from kreda.envs.galaxy_store import GalaxyStore, InvalidOperation

FIXTURE = Path(__file__).parents[2] / "fixtures" / "galaxies_tiny.csv"


def test_csv_load_preserves_large_object_ids_and_quantile_edges() -> None:
    store = GalaxyStore.from_csv(FIXTURE, n_bins=4)

    assert store.object_ids.dtype.name.startswith("string")
    assert store.object_ids.iloc[0] == "1237652947452166000"
    assert store.root().row_count == 24
    assert set(store.bin_edges) == set(store.exploration_columns)
    assert all(edges[0] == float("-inf") for edges in store.bin_edges.values())
    assert all(edges[-1] == float("inf") for edges in store.bin_edges.values())


def test_missing_magnitude_is_excluded_per_column_before_binning(tmp_path):
    from kreda.envs.aewo import Execution
    from kreda.rl.evidence import EvidenceExtractor

    csv = tmp_path / "galaxies.csv"
    csv.write_text("objID,u,g,r,i,z,petroRad_r,redshift\n" + "".join(
        f"{i},{i},{i},{r},{i},{i},{i},{i}\n" for i, r in enumerate([-9999, 10, 20, 30, 40])
    ))
    store = GalaxyStore.from_csv(csv, n_bins=2)
    root = store.root()
    stats = EvidenceExtractor(store).region(root).statistics
    assert root.row_count == stats["g"].valid_count == 5
    assert store.bin_edges["r"][1] == 25
    assert (stats["r"].valid_count, stats["r"].missing_count, stats["r"].mean) == (4, 1, 25)
    assert stats["r"].bin_counts == [2, 2]
    assert sum(c.row_count for c in store.facet(root, "r")) == 4
    session = Execution(store, "aewo", policy_version="test").session()
    assert session.observed(root, "r") == stats["r"].model_dump()


def test_four_operators_obey_predicate_semantics() -> None:
    store = GalaxyStore.from_csv(FIXTURE, n_bins=4)
    root = store.root()

    facets = store.facet(root, "u", limit=4)
    assert len(facets) == 4
    assert sum(candidate.row_count for candidate in facets) == 24

    two_dimensional = store.facet(facets[1], "g", limit=4)[0]
    assert len(two_dimensional.predicates) == 2

    neighbors = store.neighbors(two_dimensional, "u")
    assert neighbors[0].predicates == two_dimensional.predicates
    assert all(candidate.row_count > 0 for candidate in neighbors)

    supersets = store.supersets(two_dimensional)
    assert all(len(candidate.predicates) == 1 for candidate in supersets)

    distributed = store.distribution(two_dimensional)
    assert distributed
    assert all(len(candidate.predicates) == 2 for candidate in distributed)


def test_operator_preconditions_raise_specific_errors(store: GalaxyStore) -> None:
    root = store.root()

    with pytest.raises(InvalidOperation, match="already filtered"):
        first = store.facet(root, "u")[0]
        store.facet(first, "u")
    with pytest.raises(InvalidOperation, match="requires a predicate"):
        store.neighbors(root, "u")
    with pytest.raises(InvalidOperation, match="at least two predicates"):
        store.supersets(store.facet(root, "u")[0])


def test_bin_counts_return_complete_float_histogram_without_exposing_frame(
    store: GalaxyStore,
) -> None:
    root = store.root()
    first_facet = store.facet(root, "u", limit=4)[0]

    root_counts = store.bin_counts(root, "u")
    facet_counts = store.bin_counts(first_facet, "u")

    assert root_counts.dtype == np.float64
    assert root_counts.shape == (store.bin_count("u"),)
    assert root_counts.sum() == root.row_count
    assert facet_counts.sum() == first_facet.row_count
    assert np.count_nonzero(facet_counts) == 1


def test_bin_counts_reject_unsupported_column(store: GalaxyStore) -> None:
    with pytest.raises(InvalidOperation, match="unsupported exploration column"):
        store.bin_counts(store.root(), "not-a-column")
