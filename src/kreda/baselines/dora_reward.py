
from __future__ import annotations

from collections import Counter


class Familiarity:
    def __init__(self, targets, target_set_size=2000):
        self.targets = frozenset(map(str, targets))
        if not self.targets or target_set_size <= 0:
            raise ValueError("DORA requires nonempty targets and a positive target_set_size")
        self.target_set_size = target_set_size
        self.multiplier = 100 / (.1 * len(self.targets))
        self.reset()

    def reset(self):
        self.best = {}

    def score(self, object_ids, *, is_root=False):
        if is_root or len(object_ids) == 0:
            return 0.0
        found = set(map(str, object_ids)) & self.targets
        ratio = len(found) * self.target_set_size / len(object_ids) ** 2
        credited = [item for item in found if item not in self.best or ratio > self.best[item]]
        self.best.update(dict.fromkeys(credited, ratio))
        return len(credited) * ratio * self.multiplier


class CounterCuriosity:
    def __init__(self, shared_counts, horizon):
        if horizon <= 0:
            raise ValueError("horizon must be positive")
        self.shared = shared_counts
        self.factor = 100 / horizon
        self.reset()

    def reset(self):
        self.episode = Counter()

    def visit(self, key):
        self.episode[key] += 1
        return self.factor / (self.episode[key] + self.shared.get(key, 0))

    def flush(self):
        
        
        for key, count in self.episode.items():
            self.shared[key] = self.shared.get(key, 0) + count
