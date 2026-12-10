
import math
from collections import OrderedDict

import numpy as np
import torch
from torch.nn import functional as F

from kreda.envs.galaxy_store import GalaxyStore
from kreda.envs.observation import ObservationEncoder


class ExecutionStore(GalaxyStore):
    def __init__(self, source, capacity=2048):
        self.__dict__.update(source.__dict__)
        self._arrays = {c: source._bin_codes[c].to_numpy() for c in self.exploration_columns}
        self._counts_cache = OrderedDict()
        self._capacity = capacity
        self._root_candidate = source.root()

    def root(self):
        return self._root_candidate

    def bin_counts(self, candidate, column):
        self._validate_column(column)
        key = candidate.signature, column
        cached = self._counts_cache.get(key)
        if cached is not None:
            self._counts_cache.move_to_end(key)
            return cached.copy()
        codes = self._arrays[column][candidate.row_indices]
        value = np.bincount(codes[codes >= 0].astype(np.int64),
                            minlength=self.bin_count(column)).astype(np.float64)
        self._counts_cache[key] = value
        if len(self._counts_cache) > self._capacity:
            self._counts_cache.popitem(last=False)
        return value.copy()


class CachedObservation(ObservationEncoder):
    def _encode_candidate(self, candidate, total_rows):
        predicates = dict(candidate.signature)
        result = [1., math.log1p(candidate.row_count) / math.log1p(total_rows)]
        for column in self.store.exploration_columns:
            bins = self.store.bin_count(column)
            counts = self.store.bin_counts(candidate, column)
            positive = counts[counts > 0]
            probabilities = positive / counts.sum() if len(positive) else positive
            entropy = float(-(probabilities * np.log(probabilities)).sum()) if len(positive) else 0.
            predicate = predicates.get(column)
            result.extend([-1. if predicate is None else predicate / max(bins - 1, 1),
                           math.log1p(len(positive)) / math.log1p(bins),
                           entropy / math.log(bins) if bins > 1 else 0.])
        return result


class TargetIndex:
    def __init__(self, store, targets):
        self.ids = np.asarray(sorted(set(map(str, targets))), dtype=object)
        mapping = {value: i for i, value in enumerate(self.ids)}
        self.codes = store.object_ids.map(mapping).fillna(-1).to_numpy(dtype=np.int32)
        self.cache = OrderedDict()

    def score(self, reward, candidate):
        if not candidate.predicates or not candidate.row_count:
            return 0.
        key = candidate.signature
        found = self.cache.get(key)
        if found is None:
            codes = self.codes[candidate.row_indices]
            found = self.ids[np.unique(codes[codes >= 0])]
            self.cache[key] = found
            if len(self.cache) > 512:
                self.cache.popitem(last=False)
        else:
            self.cache.move_to_end(key)
        ratio = len(found) * reward.target_set_size / candidate.row_count ** 2
        credited = [v for v in found if v not in reward.best or ratio > reward.best[v]]
        reward.best.update(dict.fromkeys(credited, ratio))
        return len(credited) * ratio * reward.multiplier


class ProjectedInference:
    
    def __init__(self, network):
        self.network = network
        self.cache = OrderedDict()
        self.windows = OrderedDict()
        self.version = None

    def __call__(self, x):
        net = self.network
        if torch.is_grad_enabled() or x.shape[0] != 1 or x.device.type != 'cpu':
            return net(x)
        version = tuple(p._version for p in net.parameters())
        if version != self.version:
            self.cache.clear()
            self.windows.clear()
            self.version = version
        window_key = x.numpy().tobytes()
        if window_key in self.windows:
            
            return self.windows[window_key].clone()
        projected = []
        for row in x[0]:
            key = row.numpy().tobytes()
            value = self.cache.get(key)
            if value is None:
                value = F.linear(net.dense(row), net.lstm.weight_ih_l0, net.lstm.bias_ih_l0)
                self.cache[key] = value
                if len(self.cache) > 32:
                    self.cache.popitem(last=False)
            projected.append(value)
        h = x.new_zeros(net.lstm.hidden_size)
        c = torch.zeros_like(h)
        for index, value in enumerate(projected):
            gates = value + (net.lstm.bias_hh_l0 if index == 0 else
                             F.linear(h, net.lstm.weight_hh_l0, net.lstm.bias_hh_l0))
            i, f, g, o = gates.chunk(4)
            c = f.sigmoid() * c + i.sigmoid() * g.tanh()
            h = o.sigmoid() * c.tanh()
        result = net.output(h).unsqueeze(0)
        self.windows[window_key] = result
        if len(self.windows) > 32:
            self.windows.popitem(last=False)
        return result.clone()
