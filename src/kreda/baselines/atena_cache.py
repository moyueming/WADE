
from collections import OrderedDict
from collections.abc import MutableMapping


def cache_budget(mib, processes):
    
    if processes < 1:
        raise ValueError('process count must be positive')
    return int(mib * 1024**2 * min(1., 16 / processes))


class BoundedCache(MutableMapping):
    def __init__(self, *, entries, budget, weight):
        self.entries, self.budget, self.weight = entries, budget, weight
        self.used = 0
        self.data = OrderedDict()

    def __getitem__(self, key):
        value, _ = self.data[key]
        self.data.move_to_end(key)
        return value

    def __setitem__(self, key, value):
        cost = self.weight(value)
        if key in self.data:
            del self[key]
        if cost > self.budget:
            return  
        while self.data and (len(self.data) >= self.entries or self.used + cost > self.budget):
            _, (_, removed) = self.data.popitem(last=False)
            self.used -= removed
        self.data[key] = value, cost
        self.used += cost

    def __delitem__(self, key):
        _, cost = self.data.pop(key)
        self.used -= cost

    def __iter__(self):
        return iter(self.data)

    def __len__(self):
        return len(self.data)

    def move_to_end(self, key):
        self.data.move_to_end(key)


def frame_weight(frame, root):
    if frame is None or frame is root:
        return 0
    
    
    return len(frame) * (8 * len(frame.columns) + 96)
