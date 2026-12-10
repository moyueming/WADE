from __future__ import annotations

import numpy as np

from kreda.envs.galaxy_store import EXPLORATION_COLUMNS
from kreda.rl.io import digest

OPERATORS = ("stop", "facet", "neighbor", "superset", "distribution")
OUTCOMES = ("valid", "invalid", "execution_failed", "empty", "noop", "stop")


class EvidenceEncoder:
    def __init__(self, *, context, bins, max_candidates, mode="full", mean=None, scale=None):
        if mode not in {"full", "behavior", "no_history"}:
            raise ValueError("unknown feature mode")
        self.context = context
        self.bins = bins
        self.max_candidates = max_candidates
        self.mode = mode
        self.mean = None if mean is None else np.asarray(mean, dtype=np.float32)
        self.scale = None if scale is None else np.asarray(scale, dtype=np.float32)

    @classmethod
    def fit(cls, traces, mode="full"):
        if not traces or len({t.context for t in traces}) != 1:
            raise ValueError("encoder requires one fixed context")
        first = traces[0]
        encoder = cls(
            context=first.context,
            bins={c: len(first.root.statistics[c].bin_counts) for c in EXPLORATION_COLUMNS},
            max_candidates=first.max_candidates,
            mode=mode,
        )
        rows = np.concatenate([encoder.raw(t.steps, t.root, t.context) for t in traces])
        encoder.mean = rows.mean(axis=0)
        encoder.scale = rows.std(axis=0)
        encoder.scale[encoder.scale < 1e-6] = 1.0
        return encoder

    def to_dict(self):
        return {
            "version": "grade-features-v1",
            "context": self.context,
            "bins": self.bins,
            "max_candidates": self.max_candidates,
            "mode": self.mode,
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
        }

    @classmethod
    def from_dict(cls, value):
        value = dict(value)
        if value.pop("version") != "grade-features-v1":
            raise ValueError("unsupported feature schema")
        return cls(**value)

    @property
    def dimension(self):
        return len(self.mean)

    @property
    def context_id(self):
        return digest(self.context)

    def _region(self, region, root):
        output = [0.0, 0.0, 0.0]
        if region is not None:
            output = [1.0, region.root_fraction, np.log1p(region.row_count)]
        predicates = dict(region.predicates) if region else {}
        for column in EXPLORATION_COLUMNS:
            n = self.bins[column]
            if region is None:
                output.extend([0.0] * (n + 5))
                continue
            stats = region.statistics[column]
            baseline = root.statistics[column]
            if len(stats.bin_counts) != n:
                raise ValueError("bin schema mismatch")
            unit = max(baseline.std or 0, abs(baseline.mean or 0) * 1e-6, 1e-6)
            output.extend(
                [
                    (predicates[column] + 1) / (n + 1) if column in predicates else 0.0,
                    stats.valid_count / max(region.row_count, 1),
                    ((stats.mean or 0) - (baseline.mean or 0)) / unit
                    if stats.mean is not None
                    else 0,
                    (stats.std or 0) / unit,
                    stats.missing_count / max(region.row_count, 1),
                ]
            )
            output.extend(count / max(stats.valid_count, 1) for count in stats.bin_counts)
        if self.mode != "no_history":
            output.extend(
                [
                    region.overlap_source if region else 0.0,
                    float(region.previously_seen) if region else 0.0,
                ]
            )
            output.extend(
                region.tv_source.get(c, 0.0) if region else 0.0 for c in EXPLORATION_COLUMNS
            )
        return output

    def raw(self, steps, root, context):
        if context != self.context:
            raise ValueError("reward context mismatch")
        rows = []
        
        for step in [None, *steps]:
            row = [float(step is None)]
            row.extend(
                float(step is not None and step.action.operator.value == x) for x in OPERATORS
            )
            row.extend(
                float(step is not None and step.action.column == x) for x in EXPLORATION_COLUMNS
            )
            row.extend(float(step is not None and step.outcome == x) for x in OUTCOMES)
            results = step.results if step else []
            counts = np.asarray([r.row_count for r in results], dtype=float)
            summary = (
                [counts.min(), counts.max(), counts.mean(), counts.std(), counts.sum()]
                if len(counts)
                else [0] * 5
            )
            row.extend(
                [step.action.candidate_index if step else 0, len(results), *np.log1p(summary)]
            )
            if self.mode != "behavior":
                row.extend(self._region(step.source if step else root, root))
                if len(results) > self.max_candidates:
                    raise ValueError("too many result regions")
                for region in [*results, *([None] * (self.max_candidates - len(results)))]:
                    row.extend(self._region(region, root))
            rows.append(row)
        values = np.asarray(rows, dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError("nonfinite evidence features")
        return values

    def encode(self, steps, root, context):
        return (self.raw(steps, root, context) - self.mean) / self.scale
