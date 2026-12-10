from dataclasses import dataclass

import numpy as np

from kreda.contracts import EDAAction, Operator


@dataclass(frozen=True)
class CandidateDescriptor:
    active: bool
    predicate_columns: frozenset[str]


class ActionCatalog:
    def __init__(self, columns: tuple[str, ...], max_candidates: int) -> None:
        if not columns:
            raise ValueError("columns must not be empty")
        if max_candidates <= 0:
            raise ValueError("max_candidates must be positive")

        self.columns = columns
        self.max_candidates = max_candidates
        actions = [EDAAction(candidate_index=0, operator=Operator.STOP)]
        for candidate_index in range(max_candidates):
            actions.append(EDAAction(candidate_index=candidate_index, operator=Operator.SUPERSET))
            actions.append(
                EDAAction(candidate_index=candidate_index, operator=Operator.DISTRIBUTION)
            )
            actions.extend(
                EDAAction(
                    candidate_index=candidate_index,
                    operator=Operator.FACET,
                    column=column,
                )
                for column in columns
            )
            actions.extend(
                EDAAction(
                    candidate_index=candidate_index,
                    operator=Operator.NEIGHBOR,
                    column=column,
                )
                for column in columns
            )

        self._actions = tuple(actions)
        self._indices = {self._key(action): index for index, action in enumerate(self._actions)}

    @property
    def size(self) -> int:
        return len(self._actions)

    def decode(self, index: int) -> EDAAction:
        if index < 0 or index >= self.size:
            raise IndexError(f"action index {index} outside [0, {self.size})")
        return self._actions[index]

    def encode(self, action: EDAAction) -> int:
        if action.candidate_index >= self.max_candidates:
            raise ValueError(f"candidate_index must be smaller than {self.max_candidates}")
        try:
            return self._indices[self._key(action)]
        except KeyError as error:
            raise ValueError(f"action is not in this catalog: {action}") from error

    def mask(
        self,
        candidates: list[CandidateDescriptor],
        *,
        allow_stop: bool = True,
    ) -> np.ndarray:
        if len(candidates) > self.max_candidates:
            raise ValueError("candidate count exceeds max_candidates")

        padded = candidates + [
            CandidateDescriptor(active=False, predicate_columns=frozenset())
            for _ in range(self.max_candidates - len(candidates))
        ]
        mask = np.zeros(self.size, dtype=np.bool_)
        mask[0] = allow_stop
        for index, action in enumerate(self._actions[1:], start=1):
            mask[index] = self._is_valid(action, padded[action.candidate_index])
        return mask

    @staticmethod
    def _key(action: EDAAction) -> tuple[int, Operator, str | None]:
        return action.candidate_index, action.operator, action.column

    @staticmethod
    def _is_valid(action: EDAAction, candidate: CandidateDescriptor) -> bool:
        if not candidate.active:
            return False
        if action.operator is Operator.FACET:
            return action.column not in candidate.predicate_columns
        if action.operator is Operator.NEIGHBOR:
            return action.column in candidate.predicate_columns
        if action.operator in {Operator.SUPERSET, Operator.DISTRIBUTION}:
            return len(candidate.predicate_columns) >= 2
        return action.operator is Operator.STOP
