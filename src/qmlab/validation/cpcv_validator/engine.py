from __future__ import annotations
from itertools import combinations
from math import comb
from typing import Iterator, Tuple
import numpy as np

class CombinatorialPurgedCV:
    def __init__(self, n_groups: int = 6, n_test_groups: int = 2, purge_bars: int = 12, embargo_bars: int = 12):
        if n_test_groups <= 0 or n_test_groups >= n_groups:
            raise ValueError("Require 0 < n_test_groups < n_groups")
        self.n_groups, self.n_test_groups = int(n_groups), int(n_test_groups)
        self.purge_bars, self.embargo_bars = int(purge_bars), int(embargo_bars)
    def get_n_splits(self) -> int:
        return comb(self.n_groups, self.n_test_groups)
    def split(self, n_samples: int) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        idx = np.arange(n_samples, dtype=np.int64)
        spans = [(int(b[0]), int(b[-1]) + 1) for b in np.array_split(idx, self.n_groups) if len(b) > 0]
        for combo in combinations(range(len(spans)), self.n_test_groups):
            t_mask = np.zeros(n_samples, dtype=bool)
            ex_mask = np.zeros(n_samples, dtype=bool)
            for g in combo:
                s, e = spans[g]
                t_mask[s:e] = True
                ex_mask[max(0, s - self.purge_bars) : min(n_samples, e + self.embargo_bars)] = True
            yield idx[~ex_mask], idx[t_mask]
