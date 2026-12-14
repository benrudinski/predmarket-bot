"""A small HTTP client: rate limited, retries with backoff, and an optional disk cache.

Only immutable data (settled markets, closed candle windows) should be cached.
"""

from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any

import httpx


class Http:
    def __init__(
        self,
        cache_dir: str | Path | None = ".cache",
        rate_per_sec: float = 8.0,
        timeout: float = 20.0,
        retries: int = 6,
    ) -> None:
        self.client = httpx.Client(timeout=timeout, headers={"User-Agent": "pmbot/0.1"})
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.min_gap = 1.0 / rate_per_sec
        self.retries = retries
        self._last = 0.0
        self.calls = 0
        self.cache_hits = 0

    def _path(self, url: str, params: dict | None) -> Path | None:
        if not self.cache_dir:
            return None
        raw = url + "?" + json.dumps(params or {}, sort_keys=True)
        return self.cache_dir / f"{hashlib.sha1(raw.encode()).hexdigest()}.json"

    def get(self, url: str, params: dict | None = None, cache: bool = False) -> Any:
        path = self._path(url, params) if cache else None
        if path and path.exists():
            self.cache_hits += 1
            return json.loads(path.read_text())
        for attempt in range(self.retries):
            wait = self.min_gap - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            try:
                r = self.client.get(url, params=params)
            except httpx.TransportError:
                time.sleep(min(30.0, 2**attempt + random.random()))
                continue
            self.calls += 1
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(min(30.0, 2**attempt + random.random()))
                continue
            r.raise_for_status()
            data = r.json()
            if path:
                path.write_text(json.dumps(data))
            return data
        raise RuntimeError(f"GET {url} failed after {self.retries} attempts")
