"""LRU trajectory cache."""
from collections import OrderedDict
from typing import Optional
import hashlib

from tlsr.types import CachedTrajectory


class TrajectoryCache:
    def __init__(self, max_entries: int = 10000):
        self._cache: OrderedDict[str, CachedTrajectory] = OrderedDict()
        self._max = max_entries

    def get(self, prompt_ids: list) -> Optional[CachedTrajectory]:
        key = self._key(prompt_ids)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        return None

    def put(self, prompt_ids: list, trajectory: CachedTrajectory):
        key = self._key(prompt_ids)
        if key in self._cache:
            self._cache.move_to_end(key)
        self._cache[key] = trajectory
        while len(self._cache) > self._max:
            self._cache.popitem(last=False)

    def clear(self):
        self._cache.clear()

    def __len__(self):
        return len(self._cache)

    @staticmethod
    def _key(ids: list) -> str:
        return hashlib.md5(str(ids[:50]).encode()).hexdigest()
