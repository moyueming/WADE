
import math
import weakref
from collections import OrderedDict

import numpy as np
import pandas as pd

from kreda.baselines.atena_cache import BoundedCache, frame_weight, cache_budget


def tokenize_numeric(df, column):
    from gym_atena.lib import tokenization as native
    if not len(df) or column in native.gep.global_env_prop.env_dataset_prop.DONT_FILTER_FIELDS:
        return [], []
    if df[column].dtype.kind not in 'fiu':
        return native.tokenize_column(df, column)
    codes, unique = pd.factorize(df[column], sort=False, use_na_sentinel=False)
    counts = np.bincount(codes, minlength=len(unique))
    
    
    sums = np.cumsum(np.full(int(counts.max()), 1 / len(df), dtype=np.float64))
    frequencies = sums[counts - 1]
    order = np.argsort(frequencies, kind='stable')
    values = unique.to_numpy()[order].tolist()
    for i in np.flatnonzero(pd.isna(unique.to_numpy()[order])):
        values[i] = native.nan
    sorted_frequencies = frequencies[order].tolist()
    return list(zip(values, sorted_frequencies)), sorted_frequencies


class CountGrouping:
    
    def __init__(self, keys, sizes):
        self.keys, self._sizes = list(keys), sizes
        self.ngroups = len(sizes)

    def size(self):
        return self._sizes


class CachedProperties:
    def calc_display_vector(self, dataset_df, state, *args, **kwargs):
        value = super().calc_display_vector(dataset_df, state, *args, **kwargs)
        if '_step_display' in self.__dict__:
            
            
            self._step_display = (dataset_df, state, value[2])
        return value

    def get_state_dfs(self, dataset_df, state, memo=None, dataset_number=None):
        display = getattr(self, '_step_display', None)
        if display is not None and display[0] is dataset_df and display[1] == state:
            return display[2]
        cached = memo.get((dataset_number, state)) if memo is not None else None
        if cached is not None:
            return cached[2]
        
        
        filtered, _, aggregated = self.get_raw_data(dataset_df, state)
        return filtered, aggregated

    def _budget(self, mib):
        return cache_budget(mib, getattr(self, '_cache_processes', 1))

    def root_identifier_cache(self, frame, name):
        root = getattr(self, '_statistics_root', None)
        if frame is None or frame is not root or name != 'objID' or frame[name].dtype.kind != 'O':
            return None
        if getattr(self, '_root_id_owner', None) is not root:
            self._root_id_owner = root
            
            
            self._root_id_cache = BoundedCache(entries=2, budget=self._budget(512),
                                               weight=lambda value: len(value) * 48 + 256)
        return self._root_id_cache

    def column_counts(self, column, frame=None):
        encoded = getattr(self, '_encoded_table', None)
        if encoded is not None and frame is not None:
            value = encoded.counts(frame, column.name)
            if value is not None:
                return value
        root_cache = self.root_identifier_cache(frame, column.name)
        if root_cache is not None:
            value = root_cache.get('counts')
            if value is None:
                value = super().column_counts(column)
                root_cache['counts'] = value
            return value
        
        
        if not hasattr(self, '_counts_cache'):
            self._counts_cache = BoundedCache(entries=64, budget=self._budget(256),
                weight=lambda item: len(item[1]) *
                    (112 if item[1].index.dtype.kind == 'O' else 24) + 256)
        owner = column if frame is None else frame
        key = id(owner), column.name
        entry = self._counts_cache.get(key)
        if entry is not None and entry[0]() is owner:
            return entry[1]
        value = super().column_counts(column)
        self._counts_cache[key] = weakref.ref(owner), value
        return value

    def sorted_column_counts(self, frame, name):
        encoded = getattr(self, '_encoded_table', None)
        if encoded is not None:
            value = encoded.counts(frame, name, sorted_keys=True)
            if value is not None:
                value = value.rename(None)
                value.index.name = name
                return value
        cache = self.root_identifier_cache(frame, name)
        value = cache.get('sorted') if cache is not None else None
        if value is None:
            value = self.column_counts(frame[name], frame).sort_index().rename(None)
            value.index.name = name
            if cache is not None:
                cache['sorted'] = value
        return value

    def get_groupby_df(self, df, groupings, aggregations):
        if not groupings:
            return super().get_groupby_df(df, groupings, aggregations)
        if not hasattr(self, '_group_cache'):
            
            
            self._group_cache = BoundedCache(entries=8, budget=self._budget(
                128 if hasattr(self, '_encoded_table') else 256),
                                             weight=lambda item: item[2])
        key = id(df), tuple(groupings), tuple((a.field, a.type) for a in aggregations)
        entry = self._group_cache.get(key)
        if entry is not None and entry[0]() is df:
            return entry[1]
        fields = {agg.field: self.AGG_MAP_ATENA.get(agg.type) for agg in aggregations}
        encoded = getattr(self, '_encoded_table', None)
        sizes = (encoded.group_sizes(df, list(groupings)) if encoded is not None
                 and len(groupings) > 1 and fields and len(df)
                 and all(v is len and field in df for field, v in fields.items()) else None)
        if sizes is not None:
            value = CountGrouping(groupings, sizes), pd.DataFrame({f: sizes for f in fields})
        elif (len(groupings) == 1 and fields and len(df) and
                all(v is len and field in df for field, v in fields.items()) and
                df[groupings[0]].dtype.kind in 'fiuO'):
            
            
            sizes = self.sorted_column_counts(df, groupings[0])
            value = ((CountGrouping(groupings, sizes), pd.DataFrame({f: sizes for f in fields}))
                     if len(sizes) else super().get_groupby_df(df, groupings, aggregations))
        else:
            value = super().get_groupby_df(df, groupings, aggregations)
        cost = 0 if isinstance(value[0], CountGrouping) else (
            frame_weight(df, getattr(self, '_statistics_root', None)) +
            len(df) * (16 + 16 * len(groupings)))
        if value[1] is not None:
            cost += len(value[1]) * (32 * len(groupings) + 16 * len(value[1].columns))
            if isinstance(value[0], CountGrouping) and isinstance(value[1].index, pd.MultiIndex):
                
                
                cost = max(cost, sum(len(level) * 48 for level in value[1].index.levels)
                           + sum(code.nbytes for code in value[1].index.codes)
                           + len(value[1]) * 16 * len(value[1].columns))
        self._group_cache[key] = weakref.ref(df), value, cost
        return value

    def get_filtered_df(self, dataset_df, filter_tpl):
        if not filter_tpl:
            return dataset_df
        if getattr(self, '_filter_root', None) is not dataset_df:
            self._filter_root = dataset_df
            self._filter_cache = BoundedCache(entries=8, budget=self._budget(512),
                                              weight=lambda df: frame_weight(df, dataset_df))
        cache = self._filter_cache
        filters = tuple(filter_tpl)
        if filters in cache:
            cache.move_to_end(filters)
            return cache[filters]
        parent = self.get_filtered_df(dataset_df, filters[:-1])
        filt = filters[-1]
        operator = self.INT_OPERATOR_MAP_ATENA.get(filt.condition)
        
        
        if operator is not None:
            try:
                value = filt.term
                dtype = parent[filt.field].dtype
                if dtype in [np.dtype('float64'), np.dtype('uint32'), np.dtype('int64')] and value == '<UNK>':
                    value = math.nan
                if str(dtype) not in ['object', 'category'] and value != '<UNK>':
                    value = float(value)
                mask = operator(parent[filt.field], value)
                result = parent if mask.all() else parent.loc[mask]
            except Exception:  
                return super().get_filtered_df(dataset_df, filter_tpl)
        elif (filt.condition in [6, 7, 8] and
                parent[filt.field].dtype in [np.dtype('float64'), np.dtype('uint32'),
                                             np.dtype('int64')] and len(parent)):
            codes, unique = pd.factorize(parent[filt.field], sort=False, use_na_sentinel=False)
            mask = pd.Series(unique).astype(str).str.contains(str(filt.term), regex=False,
                                                            na=False).to_numpy()[codes]
            result = parent if mask.all() else parent.loc[mask]
        else:
            result = super().get_filtered_df(parent, (filt,))
        cache[filters] = result
        if hasattr(self, '_encoded_table'):
            self._encoded_table.register(result, filters)
        if len(cache) > 8:
            cache.popitem(last=False)
        return result

    def calc_data_layer(self, df):
        encoded = getattr(self, '_encoded_table', None)
        population = encoded.population(df) if encoded is not None else None
        if not hasattr(self, '_population_layers'):
            self._population_layers = OrderedDict()
        if population is not None and population in self._population_layers:
            self._population_layers.move_to_end(population)
            return self._population_layers[population]
        if not hasattr(self, '_layer_cache'):
            self._layer_cache = OrderedDict()
        key = id(df)
        entry = self._layer_cache.get(key)
        if entry is not None and entry[0]() is df:
            return entry[1]
        value = ({key: self.get_data_column_measures(df[key], counts=self.column_counts(df[key], df))
                  for key in self.env_dataset_prop.KEYS} if len(df) else super().calc_data_layer(df))
        self._layer_cache[key] = weakref.ref(df), value
        if population is not None:
            
            
            self._population_layers[population] = value
            if len(self._population_layers) > 64:
                self._population_layers.popitem(last=False)
        if len(self._layer_cache) > 64:
            self._layer_cache.popitem(last=False)
        return value


class CachedEnvironment:
    def step(self, *args, **kwargs):
        prop = self.env_prop
        
        
        if '_step_display' in prop.__dict__:
            raise RuntimeError('overlapping ATENA steps on shared properties')
        prop._step_display = None
        try:
            return super().step(*args, **kwargs)
        finally:
            del prop._step_display

    @classmethod
    def reset_caches(cls):
        super().reset_caches()
        import Utilities.Configuration.config as cfg
        processes = getattr(cls, '_cache_processes', 1)
        cls.STATE_DF_HISTORY = BoundedCache(entries=cfg.cache_dfs_size, budget=cache_budget(512, processes),
            weight=lambda value: sum(frame_weight(df, cls._cache_root) for df in value[2]))
        cls.COL_TOKENIZATION_HISTORY = BoundedCache(entries=32, budget=cache_budget(256, processes),
                                                    weight=lambda value: len(value[0]) * 160)

    def compute_nearest_neighbor_filter_term(self, action, col):
        from gym_atena.lib.tokenization import get_nearest_neighbor_token
        state = self.history[-1].reset_grouping_and_aggregations()
        key = self.dataset_number, state, col
        cache = self.COL_TOKENIZATION_HISTORY
        value = cache.get(key) if cache is not None else None
        if value is None:
            value = tokenize_numeric(self.get_previous_fdf(), col)
            if cache is not None:
                cache[key] = value
        return get_nearest_neighbor_token(*value, action[3])
