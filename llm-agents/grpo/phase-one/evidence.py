from __future__ import annotations

from collections import OrderedDict

import numpy as np

from kreda.rl.io import digest
from kreda.rl.schema import AttributeStats, Region


class EvidenceExtractor:
    def __init__(self, store, capacity=4096):
        self.store = store
        self.capacity = capacity
        self.cache = OrderedDict()
        self.root_count = store.root().row_count

    def region(self, candidate) -> Region:
        key = candidate.signature
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        stats = {}
        for column in self.store.exploration_columns:
            if getattr(self.store,"capture",False):
                stats[column]=AttributeStats(**self.store.observed(candidate,column))
                continue
            values = self.store._frame.loc[candidate.row_indices, column].to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            counts = self.store.bin_counts(candidate, column).astype(int).tolist()
            stats[column] = AttributeStats(
                valid_count=len(values),
                missing_count=candidate.row_count - len(values),
                mean=float(values.mean()) if len(values) else None,
                std=float(values.std()) if len(values) else None,
                bin_counts=counts,
            )
        intervals = {}
        for predicate in candidate.predicates:
            edges = self.store.bin_edges[predicate.column]
            intervals[predicate.column] = tuple(
                float(x) if np.isfinite(x) else None
                for x in edges[predicate.bin_index : predicate.bin_index + 2]
            )
        result = Region(
            region_id=digest(key),
            predicates=list(key),
            intervals=intervals,
            row_count=candidate.row_count,
            root_fraction=candidate.row_count / max(self.root_count, 1),
            statistics=stats,
        )
        self.cache[key] = result
        if len(self.cache) > self.capacity:
            self.cache.popitem(last=False)
        return result

    def relative_region(self, candidate, source, seen) -> Region:
        result = self.region(candidate)
        reference = self.region(source) if source is not None else None
        tv = {}
        overlap = 0.0
        if source is not None:
            intersection = len(
                np.intersect1d(candidate.row_indices, source.row_indices, assume_unique=True)
            )
            union = candidate.row_count + source.row_count - intersection
            overlap = intersection / max(union, 1)
            for column in self.store.exploration_columns:
                left = np.asarray(result.statistics[column].bin_counts, dtype=float)
                right = np.asarray(reference.statistics[column].bin_counts, dtype=float)
                tv[column] = float(
                    np.abs(left / max(left.sum(), 1) - right / max(right.sum(), 1)).sum() / 2
                )
        return result.model_copy(
            update={
                "reference_id": reference.region_id if reference else None,
                "overlap_source": overlap,
                "tv_source": tv,
                "previously_seen": result.region_id in seen,
            }
        )
