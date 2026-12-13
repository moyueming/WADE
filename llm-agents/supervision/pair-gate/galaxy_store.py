from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

EXPLORATION_COLUMNS = ("u", "g", "r", "i", "z", "petroRad_r", "redshift")


class EDAExecutionError(RuntimeError):
    pass


class InvalidOperation(EDAExecutionError):
    pass


@dataclass(frozen=True, order=True)
class SetPredicate:
    column: str
    bin_index: int


@dataclass(frozen=True)
class CandidateSet:
    predicates: tuple[SetPredicate, ...]
    row_indices: np.ndarray
    snapshot: object

    def __post_init__(self):
        self.row_indices.setflags(write=False)

    @property
    def row_count(self) -> int:
        return int(self.row_indices.size)

    @property
    def predicate_columns(self) -> frozenset[str]:
        return frozenset(predicate.column for predicate in self.predicates)

    @property
    def signature(self) -> tuple[tuple[str, int], ...]:
        return tuple((predicate.column, predicate.bin_index) for predicate in self.predicates)


class GalaxyStore:
    exploration_columns = EXPLORATION_COLUMNS

    def __init__(
        self,
        frame: pd.DataFrame,
        n_bins: int,
        *,
        bin_edges: Mapping[str, Sequence[float]] | None = None,
        dataset_version: str,
        replay_v1: bool = False,
    ) -> None:
        if n_bins < 2:
            raise ValueError("n_bins must be at least 2")
        missing = {"objID", *self.exploration_columns} - set(frame.columns)
        if missing:
            raise ValueError(f"missing Galaxy columns: {sorted(missing)}")

        self.n_bins = n_bins
        self.snapshot = object()
        self.dataset_version = dataset_version
        self._frame = frame.loc[:, ["objID", *self.exploration_columns]].copy()
        self._frame.reset_index(drop=True, inplace=True)
        self._frame["objID"] = self._frame["objID"].astype("string")
        for column in self.exploration_columns:
            values = pd.to_numeric(self._frame[column], errors="coerce")
            self._frame[column] = values if replay_v1 else values.mask(values == -9999)

        self.bin_edges = self._build_edges(bin_edges)
        self._bin_codes = pd.DataFrame(index=self._frame.index)
        for column in self.exploration_columns:
            codes = pd.cut(
                self._frame[column],
                bins=self.bin_edges[column],
                labels=False,
                include_lowest=True,
            )
            self._bin_codes[column] = codes.fillna(-1).astype(np.int16)

    @classmethod
    def from_csv(
        cls,
        path: Path,
        n_bins: int,
        row_limit: int | None = None,
        bin_edges: Mapping[str, Sequence[float]] | None = None,
        *,
        replay_v1: bool = False,
    ) -> GalaxyStore:
        path = Path(path)
        columns = ["objID", *cls.exploration_columns]
        frame = pd.read_csv(
            path,
            usecols=columns,
            dtype={"objID": "string"},
            nrows=row_limit,
        )
        stat = path.stat()
        version_payload = f"{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}:{row_limit}"
        dataset_version = sha256(version_payload.encode("utf-8")).hexdigest()[:16]
        return cls(
            frame,
            n_bins,
            bin_edges=bin_edges,
            dataset_version=dataset_version,
            replay_v1=replay_v1,
        )

    @property
    def object_ids(self) -> pd.Series:
        return self._frame["objID"]

    def root(self) -> CandidateSet:
        return CandidateSet(
            predicates=(),
            row_indices=np.arange(len(self._frame), dtype=np.int64),
            snapshot=self.snapshot,
        )

    def facet(self, candidate: CandidateSet, column: str, limit: int = 10) -> list[CandidateSet]:
        self._validate_column(column)
        if column in candidate.predicate_columns:
            raise InvalidOperation(f"{column} is already filtered")
        if limit <= 0:
            raise ValueError("limit must be positive")

        codes = self._bin_codes.loc[candidate.row_indices, column]
        counts = codes[codes >= 0].value_counts()
        ordered_bins = sorted(
            ((int(index), int(count)) for index, count in counts.items()),
            key=lambda item: (-item[1], item[0]),
        )
        return [
            self._candidate((*candidate.predicates, SetPredicate(column, bin_index)))
            for bin_index, _ in ordered_bins[:limit]
        ]

    def neighbors(self, candidate: CandidateSet, column: str) -> list[CandidateSet]:
        self._validate_column(column)
        current = next(
            (predicate for predicate in candidate.predicates if predicate.column == column),
            None,
        )
        if current is None:
            raise InvalidOperation(f"neighbors requires a predicate for {column}")

        results = [candidate]
        for bin_index in (current.bin_index - 1, current.bin_index + 1):
            if 0 <= bin_index < self.bin_count(column):
                predicates = tuple(
                    SetPredicate(column, bin_index)
                    if predicate.column == column
                    else predicate
                    for predicate in candidate.predicates
                )
                neighbor = self._candidate(predicates)
                if neighbor.row_count > 0:
                    results.append(neighbor)
        return results

    def supersets(self, candidate: CandidateSet, limit: int = 3) -> list[CandidateSet]:
        if len(candidate.predicates) < 2:
            raise InvalidOperation("superset requires at least two predicates")
        if limit <= 0:
            raise ValueError("limit must be positive")

        candidates = [
            self._candidate(
                tuple(
                    other
                    for other in candidate.predicates
                    if other.column != predicate.column
                )
            )
            for predicate in candidate.predicates
        ]
        candidates.sort(key=lambda item: (-item.row_count, item.signature))
        return candidates[:limit]

    def distribution(self, candidate: CandidateSet) -> list[CandidateSet]:
        if len(candidate.predicates) < 2:
            raise InvalidOperation("distribution requires at least two predicates")

        max_distance = max(
            self.bin_count(predicate.column) for predicate in candidate.predicates
        )
        results: list[CandidateSet] = []
        for distance in range(1, max_distance):
            for offset in (-distance, distance):
                shifted = tuple(
                    SetPredicate(predicate.column, predicate.bin_index + offset)
                    for predicate in candidate.predicates
                )
                if not all(
                    0 <= predicate.bin_index < self.bin_count(predicate.column)
                    for predicate in shifted
                ):
                    continue
                result = self._candidate(shifted)
                if result.row_count > 0:
                    results.append(result)
        return results

    def bin_count(self, column: str) -> int:
        self._validate_column(column)
        return len(self.bin_edges[column]) - 1

    def bin_counts(self, candidate: CandidateSet, column: str) -> np.ndarray:
        self._validate_column(column)
        codes = self._bin_codes.loc[candidate.row_indices, column].to_numpy()
        valid = codes[codes >= 0].astype(np.int64, copy=False)
        return np.bincount(
            valid,
            minlength=self.bin_count(column),
        ).astype(np.float64)

    def serializable_bin_edges(self) -> dict[str, list[float]]:
        return {column: list(edges) for column, edges in self.bin_edges.items()}
    def _build_edges(
        self, bin_edges: Mapping[str, Sequence[float]] | None
    ) -> dict[str, tuple[float, ...]]:
        if bin_edges is not None:
            missing = set(self.exploration_columns) - set(bin_edges)
            if missing:
                raise ValueError(f"missing bin edges: {sorted(missing)}")
            return {
                column: self._validate_edges(column, bin_edges[column])
                for column in self.exploration_columns
            }

        fitted: dict[str, tuple[float, ...]] = {}
        for column in self.exploration_columns:
            values = self._frame[column].dropna()
            if values.nunique() < 2:
                raise ValueError(f"{column} needs at least two distinct values")
            _, raw_edges = pd.qcut(
                values,
                q=self.n_bins,
                duplicates="drop",
                retbins=True,
            )
            edges = np.unique(raw_edges.astype(float))
            edges[0] = -np.inf
            edges[-1] = np.inf
            fitted[column] = tuple(float(value) for value in edges)
        return fitted

    @staticmethod
    def _validate_edges(column: str, edges: Sequence[float]) -> tuple[float, ...]:
        parsed = tuple(float(value) for value in edges)
        if len(parsed) < 3 or any(left >= right for left, right in itertools.pairwise(parsed)):
            raise ValueError(f"invalid bin edges for {column}")
        return parsed

    def _candidate(self, predicates: Sequence[SetPredicate]) -> CandidateSet:
        canonical = self._canonical(predicates)
        mask = np.ones(len(self._frame), dtype=np.bool_)
        for predicate in canonical:
            mask &= self._bin_codes[predicate.column].to_numpy() == predicate.bin_index
        return CandidateSet(
            predicates=canonical,
            row_indices=np.flatnonzero(mask).astype(np.int64, copy=False),
            snapshot=self.snapshot,
        )

    def _canonical(self, predicates: Sequence[SetPredicate]) -> tuple[SetPredicate, ...]:
        by_column: dict[str, SetPredicate] = {}
        for predicate in predicates:
            self._validate_column(predicate.column)
            if predicate.column in by_column:
                raise InvalidOperation(f"duplicate predicate for {predicate.column}")
            if not 0 <= predicate.bin_index < self.bin_count(predicate.column):
                raise InvalidOperation(
                    f"bin {predicate.bin_index} is invalid for {predicate.column}"
                )
            by_column[predicate.column] = predicate
        return tuple(
            by_column[column] for column in self.exploration_columns if column in by_column
        )

    def _validate_column(self, column: str) -> None:
        if column not in self.exploration_columns:
            raise InvalidOperation(f"unsupported exploration column: {column}")
