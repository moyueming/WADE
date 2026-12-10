import math

import numpy as np

from kreda.envs.galaxy_store import CandidateSet, GalaxyStore


class ObservationEncoder:
    def __init__(self, store: GalaxyStore, max_candidates: int) -> None:
        if max_candidates <= 0:
            raise ValueError("max_candidates must be positive")
        self.store = store
        self.max_candidates = max_candidates
        self._features_per_candidate = 2 + 3 * len(store.exploration_columns)
        self.shape = (max_candidates * self._features_per_candidate + 2,)

    def encode(
        self,
        candidates: list[CandidateSet],
        step_index: int,
        max_steps: int,
    ) -> np.ndarray:
        if len(candidates) > self.max_candidates:
            raise ValueError("candidate count exceeds max_candidates")
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")

        features: list[float] = []
        total_rows = max(self.store.root().row_count, 1)
        for candidate in candidates:
            features.extend(self._encode_candidate(candidate, total_rows))
        features.extend(
            [0.0]
            * ((self.max_candidates - len(candidates)) * self._features_per_candidate)
        )
        features.extend(
            [
                min(max(step_index / max_steps, 0.0), 1.0),
                len(candidates) / self.max_candidates,
            ]
        )

        value = np.asarray(features, dtype=np.float32)
        value = np.nan_to_num(value, nan=0.0, posinf=1.0, neginf=-1.0)
        return np.clip(value, -1.0, 1.0).astype(np.float32, copy=False)

    def _encode_candidate(self, candidate: CandidateSet, total_rows: int) -> list[float]:
        predicate_bins = {
            predicate.column: predicate.bin_index for predicate in candidate.predicates
        }
        result = [1.0, math.log1p(candidate.row_count) / math.log1p(total_rows)]
        for column in self.store.exploration_columns:
            bin_count = self.store.bin_count(column)
            predicate_bin = predicate_bins.get(column)
            predicate_feature = (
                -1.0
                if predicate_bin is None
                else predicate_bin / max(bin_count - 1, 1)
            )

            if hasattr(self.store,"counts"):
                counts=(np.asarray(self.store.observed(candidate,column)["bin_counts"])
                        if self.store.capture else self.store.bin_counts(candidate,column))
                positive=counts[counts>0]
                unique_feature=math.log1p(len(positive))/math.log1p(bin_count)
                p=positive/positive.sum() if len(positive) else positive
                entropy_feature=float(-(p*np.log(p)).sum())/math.log(bin_count) if bin_count>1 else 0.
                result.extend([predicate_feature,unique_feature,entropy_feature])
                continue
            codes = self.store._bin_codes.loc[candidate.row_indices, column].to_numpy()
            valid_codes = codes[codes >= 0]
            unique_count = int(np.unique(valid_codes).size)
            unique_feature = math.log1p(unique_count) / math.log1p(bin_count)
            entropy_feature = self._normalized_entropy(valid_codes, bin_count)
            result.extend([predicate_feature, unique_feature, entropy_feature])
        return result

    @staticmethod
    def _normalized_entropy(codes: np.ndarray, bin_count: int) -> float:
        if codes.size == 0 or bin_count <= 1:
            return 0.0
        counts = np.bincount(codes.astype(np.int64), minlength=bin_count)
        probabilities = counts[counts > 0] / counts.sum()
        entropy = float(-(probabilities * np.log(probabilities)).sum())
        return entropy / math.log(bin_count)

