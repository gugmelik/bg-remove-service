"""Content-hash result cache.

Identical uploads (same image bytes + same options) return the previously
computed cutout without touching the model. The cache key is a SHA-256 over the
input bytes and the options that affect the output.

`ResultCache` is the seam: the default `InMemoryLRUCache` runs anywhere; a
Redis-backed implementation (shared across replicas, survives restarts) drops in
without touching callers.
"""

from __future__ import annotations

import abc
import hashlib
import threading
from collections import OrderedDict
from typing import NamedTuple, Optional


class CachedResult(NamedTuple):
    data: bytes
    media_type: str
    meta: dict


def make_key(data: bytes, *, background: str, output_format: str) -> str:
    h = hashlib.sha256()
    h.update(data)
    # Options that change the output must be part of the key.
    h.update(f"|bg={background}|fmt={output_format}".encode())
    return h.hexdigest()


class ResultCache(abc.ABC):
    @abc.abstractmethod
    def get(self, key: str) -> Optional[CachedResult]: ...

    @abc.abstractmethod
    def put(self, key: str, value: CachedResult) -> None: ...


class InMemoryLRUCache(ResultCache):
    """Thread-safe bounded LRU. Safe to call from the inference worker threads."""

    def __init__(self, max_entries: int = 256) -> None:
        self._max = max_entries
        self._data: "OrderedDict[str, CachedResult]" = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> Optional[CachedResult]:
        with self._lock:
            value = self._data.get(key)
            if value is not None:
                self._data.move_to_end(key)  # mark most-recently-used
            return value

    def put(self, key: str, value: CachedResult) -> None:
        with self._lock:
            self._data[key] = value
            self._data.move_to_end(key)
            while len(self._data) > self._max:
                self._data.popitem(last=False)  # evict least-recently-used

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)


class NullCache(ResultCache):
    """No-op cache used when caching is disabled."""

    def get(self, key: str) -> Optional[CachedResult]:
        return None

    def put(self, key: str, value: CachedResult) -> None:
        return None
