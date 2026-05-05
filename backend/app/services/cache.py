import hashlib
#hashlib is used for sha 256 hash normalized key
import re
import time
from dataclasses import dataclass
from typing import Generic, TypeVar


# this file is small in memory ttl cache utility
# it stores the values for a limited amount of time
# sot that the app can resue the previous results 
# instead of recomputing them, or refetching them
# like some companies sec data

# why do we need this?
# first underwtand this:
# cache = temp storage for data to quickly get it
# ttl is time to live = how long each item is stored
# after ttl passed, the item is removed

# we use to improve the response time
# reduce cost of load
# this implementation is simple, generic ( can store
# any type of data), and lives in memory

T = TypeVar("T")
# this defines a generic type placeholder
# we can have cache[str], cache[int], cache[dict], etc

@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    # expires is just how many misses were due to
    # expiry
    expired: int = 0
    entries: int = 0


# this is the internal structure of each 
# cahced item
# value is the actual data
# expires at is monotonic timestamp
@dataclass
class _CacheEntry(Generic[T]):
    value: T
    expires_at: float


class TTLCache(Generic[T]):
    def __init__(self, ttl_seconds: int) -> None:
        # if ttl is <=0, cache is disabled
        self.ttl_seconds = max(ttl_seconds, 0)
        # entries is a dict: hashed_key -> _cacheentry
        self._entries: dict[str, _CacheEntry[T]] = {}
        self._hits = 0
        self._misses = 0
        self._expired = 0

    @staticmethod
    def normalize_key(raw_key: str) -> str:
        # performs the following steps:
        # lowercase, strip, collapse multiple space to one
        # sha256 the final normalized string
        # Apple inc and apple   inc are same key
        normalized = raw_key.lower().strip()
        normalized = re.sub(r"\s+", " ", normalized)
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    def get(self, raw_key: str) -> T | None:
        # if ttl is disabled, just increment miss, return nothing
        if self.ttl_seconds <= 0:
            self._misses += 1
            return None

        # find the normalized key, if not found, 
        # increment miss, return nothing
        key = self.normalize_key(raw_key)
        entry = self._entries.get(key)
        if not entry:
            self._misses += 1
            return None

        # if entry is found, but expired, +1 both miss and
        # expired, delete the entry and return nothing
        if entry.expires_at <= time.monotonic():
            self._expired += 1
            self._misses += 1
            del self._entries[key]
            return None

        # a hit has been found
        self._hits += 1
        return entry.value

    def set(self, raw_key: str, value: T) -> None:
        # if ttl is disabled, do nothing
        # normalize the key, store a new cache entry 
        # associated with a new key, exp is current time + ttl
        if self.ttl_seconds <= 0:
            return

        key = self.normalize_key(raw_key)
        self._entries[key] = _CacheEntry(
            value=value,
            expires_at=time.monotonic() + self.ttl_seconds,
        )

    # jsut a helper to return the stats of the cache
    def stats(self) -> CacheStats:
        return CacheStats(
            hits=self._hits,
            misses=self._misses,
            expired=self._expired,
            entries=len(self._entries),
        )


# some comments on the the runtime behaviour
# it has lazy expiration, items are only remove when get() is called
# so entries may contain staled items, that need to be removed
# this is in memory only, restarting the app, process, clears everything
# this is process local, in a multi worker deployment, each worker will have their seperate cache
# there is no max size of the cache, it is only evicted when expired
# not thread safe, no locking, no synchronization, but fine for this project for now
