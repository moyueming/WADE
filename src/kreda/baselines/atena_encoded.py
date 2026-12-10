
from collections import OrderedDict
import weakref

import numpy as np
import pandas as pd

from kreda.baselines.atena_cache import BoundedCache


class EncodedTable:
    def __init__(self, root, *, budget, count_budget=None):
        if not root.index.equals(pd.RangeIndex(len(root))):
            raise ValueError('encoded statistics require the original row index')
        self.root = root
        self.frames = OrderedDict()
        self.cache = BoundedCache(entries=len(root.columns), budget=budget,
                                  weight=lambda x: x[0].nbytes + x[1].nbytes + x[2].nbytes + 1024)
        
        
        self.count_cache = BoundedCache(entries=64,
            budget=budget // 2 if count_budget is None else count_budget,
            weight=lambda x: len(x[1]) * (112 if x[1].index.dtype.kind == 'O' else 48) + 256)
        
        
        self.group_order_cache = BoundedCache(entries=16, budget=budget // 4,
                                              weight=lambda x: x.nbytes + 256)

    def register(self, frame, population=None):
        if frame is self.root:
            return
        
        if frame.index.dtype.kind not in 'iu' or not frame.index.is_unique:
            return
        if len(frame) and (frame.index.min() < 0 or frame.index.max() >= len(self.root)):
            return
        self.frames[id(frame)] = weakref.ref(frame), population
        self.frames.move_to_end(id(frame))
        while len(self.frames) > 256:
            self.frames.popitem(last=False)

    def knows(self, frame):
        owner = self.frames.get(id(frame))
        return frame is self.root or (owner is not None and owner[0]() is frame)

    def population(self, frame):
        if frame is self.root:
            return ()
        owner = self.frames.get(id(frame))
        return owner[1] if owner is not None and owner[0]() is frame else None

    def column(self, name):
        item = self.cache.get(name)
        if item is None:
            codes, keys = pd.factorize(self.root[name], sort=False)
            codes = codes.astype(np.int32) if len(keys) < 2**31 else codes
            
            order = np.argsort(keys.to_numpy(), kind='stable')
            rank = np.empty(len(keys), dtype=np.int32 if len(keys) < 2**31 else np.int64)
            rank[order] = np.arange(len(keys))
            item = codes, keys, rank
            self.cache[name] = item
        return item

    def coded_counts(self, frame, name):
        if not self.knows(frame) or name not in self.root:
            return None
        codes, keys, rank = self.column(name)
        key = 'encoded', id(frame), name
        entry = self.count_cache.get(key)
        if entry is not None and entry[0]() is frame:
            return entry[1], keys, rank
        subset = codes if frame is self.root else codes[frame.index.to_numpy()]
        
        
        counts = pd.Series(subset[subset >= 0]).value_counts(sort=False)
        self.count_cache[key] = weakref.ref(frame), counts
        return counts, keys, rank

    def counts(self, frame, name, *, sorted_keys=False):
        item = self.coded_counts(frame, name)
        if item is None:
            return None
        counts, keys, rank = item
        ids = counts.index.to_numpy()
        if sorted_keys:
            order = np.argsort(rank[ids], kind='stable')
            counts, ids = counts.iloc[order], ids[order]
        return pd.Series(counts.to_numpy(), index=pd.Index(keys.take(ids), name=None), name=name)

    def aligned(self, first, second, name, epsilon):
        a = self.coded_counts(first, name)
        if a is None:
            return None
        b = self.coded_counts(second, name)
        if b is None:
            return None
        size = len(a[1])
        a, b = a[0], b[0]
        
        
        
        
        if size > 4 * (len(a) + len(b) + 1):
            keys = a.index.append(b.index[~b.index.isin(a.index)])
            return (a.reindex(keys, fill_value=epsilon).to_numpy(dtype=float),
                    b.reindex(keys, fill_value=epsilon).to_numpy(dtype=float))
        ids_a, ids_b = a.index.to_numpy(), b.index.to_numpy()
        present = np.zeros(size, dtype=bool)
        present[ids_a] = True
        extra = ~present[ids_b]
        lookup = np.zeros(size, dtype=np.int64)
        lookup[ids_b] = b.to_numpy()
        second = lookup[ids_a].astype(float)
        second[second == 0] = epsilon
        return (np.concatenate((a.to_numpy(dtype=float), np.full(int(extra.sum()), epsilon))),
                np.concatenate((second, b.to_numpy(dtype=float)[extra])))

    def group_sizes(self, frame, names):
        if not self.knows(frame) or any(name not in self.root for name in names):
            return None
        columns = [self.column(name) for name in names]
        rows = (np.arange(len(self.root), dtype=np.int64) if frame is self.root
                else frame.index.to_numpy())
        
        
        levels, codes, valid = [], [], np.ones(len(rows), dtype=bool)
        for source, keys, rank in columns:
            selected = source[rows]
            counts = np.bincount(selected[selected >= 0], minlength=len(keys))
            
            
            order = np.empty(len(keys), dtype=np.int32)
            order[rank] = np.arange(len(keys), dtype=np.int32)
            present = order[counts[order] > 0]
            level = keys.take(present)
            remap = np.full(len(keys), -1, dtype=np.int32)
            remap[present] = np.arange(len(present), dtype=np.int32)
            local = np.full(len(rows), -1, dtype=np.int32)
            nonnull = selected >= 0
            local[nonnull] = remap[selected[nonnull]]
            valid &= nonnull
            levels.append(level)
            codes.append(local)
        rows = np.flatnonzero(valid)
        if len(rows):
            population = self.population(frame)
            key = population, tuple(names)
            cached = self.group_order_cache.get(key) if population is not None else None
            if cached is not None:
                rows = cached
            else:
                order = np.lexsort([code[rows] for code in codes[::-1]])
                rows = rows[order]
                if population is not None:
                    rows = rows.astype(np.int32) if len(frame) < 2**31 else rows
                    self.group_order_cache[key] = rows
            boundary = np.zeros(len(rows), dtype=bool)
            boundary[0] = True
            for code in codes:
                values = code[rows]
                boundary[1:] |= values[1:] != values[:-1]
            starts = np.flatnonzero(boundary)
            sizes = np.diff(np.r_[starts, len(rows)])
            representatives = rows[starts]
        else:
            sizes = representatives = np.empty(0, dtype=np.int64)
        index = pd.MultiIndex(levels=levels, codes=[code[representatives] for code in codes],
                              names=names, verify_integrity=False)
        return pd.Series(sizes, index=index, dtype=np.int64)
