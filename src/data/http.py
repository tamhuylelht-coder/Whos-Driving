"""Rate-limited JSON client shared by the Jolpica, OpenF1 and community-dataset fetchers."""
from __future__ import annotations

import logging
import threading
import time

import requests

log = logging.getLogger(__name__)


class NotFound(Exception):
    """The API answered 404 (OpenF1 uses this for 'no results')."""


class TooLarge(Exception):
    """The API answered 422 (OpenF1: the response would be too large; split the query)."""


class RateLimitedClient:
    """GET JSON with a minimum gap between requests and retry on 429 / 5xx / network errors."""

    def __init__(self, base_url: str, min_interval: float, max_retries: int = 8, timeout: float = 180):
        self.base_url = base_url.rstrip("/")
        self.min_interval = min_interval
        self.max_retries = max_retries
        self.timeout = timeout
        self._local = threading.local()
        self._last = 0.0
        self._lock = threading.Lock()
        self.n_requests = 0

    @property
    def session(self) -> requests.Session:
        """One requests.Session per thread."""
        if not hasattr(self._local, "session"):
            self._local.session = requests.Session()
            self._local.session.headers["User-Agent"] = "whos-driving-data2010/1.0"
        return self._local.session

    def _pause_all(self, delay: float) -> None:
        """Push the next allowed request start into the future for every thread."""
        with self._lock:
            self._last = max(self._last, time.monotonic() + delay - self.min_interval)

    def _wait(self) -> None:
        # Thread-safe: request *starts* are spaced min_interval apart, so several worker
        # threads can overlap slow responses while staying under the rate limit.
        with self._lock:
            gap = time.monotonic() - self._last
            if gap < self.min_interval:
                time.sleep(self.min_interval - gap)
            self._last = time.monotonic()
            self.n_requests += 1

    def get_json(self, path: str, params: dict | None = None):
        url = f"{self.base_url}/{path.lstrip('/')}"
        attempt = 0
        while attempt < self.max_retries:
            attempt += 1
            self._wait()
            try:
                r = self.session.get(url, params=params, timeout=self.timeout)
            except requests.RequestException as e:
                delay = min(300, 5 * 2**attempt)
                log.warning("network error %s on %s, retry in %ss", e, url, delay)
                time.sleep(delay)
                continue
            if r.status_code == 200:
                return r.json()
            if r.status_code == 404:
                raise NotFound(url)
            if r.status_code == 422:
                raise TooLarge(f"{url} {params}")
            if r.status_code == 401 and "live f1 session" in r.text.lower():
                # OpenF1 locks the whole API for unauthenticated users while an F1 session is
                # live (race weekends). Wait for it to end; this does not use up a retry.
                log.warning("OpenF1 locked during a live F1 session, waiting 10 min")
                self._pause_all(600)
                attempt -= 1
                continue
            if r.status_code == 429 or r.status_code >= 500:
                retry_after = r.headers.get("Retry-After")
                delay = float(retry_after) if retry_after and retry_after.isdigit() else min(600, 10 * 2**attempt)
                log.warning("HTTP %s on %s %s, retry in %ss", r.status_code, url, params or "", delay)
                self._pause_all(delay)
                continue
            r.raise_for_status()
        raise RuntimeError(f"giving up after {self.max_retries} attempts: {url} {params}")
