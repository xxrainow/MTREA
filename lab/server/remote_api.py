"""GPU host status and dataset sync. Delegates to lab.core.remote and lab.core.dataset_sync."""

import time
from threading import Lock
from typing import Callable

from fastapi import APIRouter, Request

from lab.core.catalog import Catalog, read_catalog
from lab.core.dataset_sync import remote_markers
from lab.core.remote import Remote, RemoteNotConfigured, load_remote

router = APIRouter(prefix="/api/remote", tags=["remote"])

CACHE_S = 5.0
CATALOG_CACHE_S = 4.0


class TtlCache:
    """One value per key, recomputed after CACHE_S. Keeps page polling from opening an SSH session each time."""

    def __init__(self, ttl_s: float = CACHE_S):
        self.ttl_s = ttl_s
        self._lock = Lock()
        self._values: dict[str, tuple[float, object]] = {}

    def get(self, key: str, compute: Callable[[], object]):
        with self._lock:
            hit = self._values.get(key)
            if hit is not None and time.monotonic() - hit[0] < self.ttl_s:
                return hit[1]
        value = compute()
        with self._lock:
            self._values[key] = (time.monotonic(), value)
        return value

    def clear(self) -> None:
        with self._lock:
            self._values.clear()


def get_remote(request: Request) -> tuple[Remote | None, str]:
    """(remote, "") or (None, why it is not configured)."""
    state = request.app.state
    try:
        return load_remote(state.remote_config, state.remote_transport), ""
    except RemoteNotConfigured as e:
        return None, str(e)


def get_catalog(request: Request) -> Catalog:
    """The GPU host's runs and datasets, one SSH round trip per CATALOG_CACHE_S.

    An unreachable host is cached too (Catalog.error), so polling pages do not
    queue SSH connection attempts.
    """
    def compute() -> Catalog:
        remote, why = get_remote(request)
        return read_catalog(remote, why)

    return request.app.state.catalog_cache.get("catalog", compute)


def clear_host_caches(request: Request) -> None:
    """After this machine changed something on the host (a sync or a run submitted)."""
    state = request.app.state
    for cache in (state.remote_cache, state.catalog_cache, state.train_runs_cache):
        cache.clear()


@router.get("/status")
def remote_status(request: Request) -> dict:
    def compute() -> dict:
        remote, why = get_remote(request)
        if remote is None:
            return {"configured": False, "reachable": False, "message": why, "host": None}
        ok, message = remote.ping(timeout=6)
        return {"configured": True, "reachable": ok, "message": message, "host": remote.label}

    return request.app.state.remote_cache.get("status", compute)


@router.get("/datasets")
def dataset_markers(request: Request) -> dict[str, str]:
    """dataset id -> synced | different | not_synced | not_sent_fake | on_host | unknown, for the list view."""
    def compute() -> dict[str, str]:
        remote, _ = get_remote(request)
        return remote_markers(remote, request.app.state.data_base, get_catalog(request))

    return request.app.state.remote_cache.get("markers", compute)


@router.get("/gpu")
def gpu_holders(request: Request) -> dict:
    """Who holds the GPU on the host, from the catalog: live job records and unrecorded GPU processes.

    known false: the host did not answer (or could not list processes); never shown as "free".
    """
    catalog = get_catalog(request)
    return {"known": catalog.gpu_known, "host": catalog.host,
            "error": catalog.error or (None if catalog.gpu_known else "the GPU host did not list its GPU jobs"),
            "holders": catalog.gpu_jobs or []}
