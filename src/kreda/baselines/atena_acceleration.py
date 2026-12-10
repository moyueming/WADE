
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import entropy


class SharedRootTable:
    

    def __init__(self, frame):
        self.frame = frame

    def __getitem__(self, keys):
        if isinstance(keys, list) and keys == list(self.frame.columns):
            return self.frame
        return self.frame[keys]


class VectorizedProperties:
    def column_counts(self, column, frame=None):
        return column.value_counts(sort=False, dropna=True)

    def get_groupby_df(self, df, groupings, aggregations):
        fields = {agg.field: self.AGG_MAP_ATENA.get(agg.type) for agg in aggregations}
        if (not groupings or not fields or any(value is not len for value in fields.values())
                or any(field not in df for field in fields)):
            return super().get_groupby_df(df, groupings, aggregations)
        grouped = df.groupby(list(groupings), observed=True)
        
        sizes = grouped.size()
        result = pd.DataFrame({field: sizes for field in fields})
        
        if len(sizes) == 0:
            return super().get_groupby_df(df, groupings, aggregations)
        return grouped, result

    def get_data_column_measures(self, column, *, counts=None):
        size = len(column)
        if size == 0:
            return {"unique": 0., "nulls": 1., "entropy": 0.}
        if counts is None:
            counts = self.column_counts(column)
        valid_size = int(counts.sum())
        unique = len(counts)
        value_entropy = 0.
        if valid_size > 1:
            if column.name in self.env_dataset_prop.NUMERIC_KEYS:
                value_entropy = entropy(np.histogram(column.dropna().to_numpy(), bins=20)[0])
                value_entropy /= math.log(20)
            else:
                value_entropy = entropy(counts.to_numpy()) / math.log(valid_size)
        return {"unique": unique / valid_size if unique else 0.,
                "nulls": (size - valid_size) / size, "entropy": value_entropy}


class VectorizedEnvironment:
    def compute_interestingness_kl_divergence(self, dfs, state):
        from gym_atena.lib.helpers import get_aggregate_attributes

        current, grouped = self.get_filtered_only_or_grouped_data_frame(dfs)
        previous = self.get_previous_df(past_steps=2)
        if grouped:
            attributes = get_aggregate_attributes(state)
            assert not set(attributes).difference(self.env_dataset_prop.AGG_KEYS)
        else:
            epsilon = 2 / len(previous) * .1
            attributes = self.data.columns
        distances = []
        counts = (self.env_prop.column_counts if hasattr(self, 'env_prop') else
                  lambda col, frame: col.value_counts(sort=False, dropna=True))
        for attr in attributes:
            encoded = getattr(getattr(self, 'env_prop', None), '_encoded_table', None)
            aligned = encoded.aligned(previous, current, attr, epsilon) if encoded is not None and not grouped else None
            if aligned is not None:
                distances.append(entropy(*aligned))
                continue
            
            first = counts(previous[attr], previous)
            second = counts(current[attr], current)
            if grouped:
                
                
                epsilon = 2 / (first.index.to_numpy() * first.to_numpy()).sum() * .1
            extra = second.index[~second.index.isin(first.index)]
            keys = first.index.append(extra)
            pk1 = first.reindex(keys, fill_value=epsilon).to_numpy(dtype=float)
            pk2 = second.reindex(keys, fill_value=epsilon).to_numpy(dtype=float)
            distances.append(entropy(pk1, pk2))
        return 1 / (1 + math.exp(-(max(distances) / 2 - 3)))
