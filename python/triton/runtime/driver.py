from __future__ import annotations

import os
import threading

from ..backends import backends, DriverBase


def _create_driver() -> DriverBase:
    selected = os.environ.get("TRITON_DEFAULT_BACKEND", None)
    if selected:
        if selected not in backends:
            raise RuntimeError(f"Unknown backend device '{selected}'. Available backends: {list(backends.keys())}")
        driver = backends[selected].driver
        if not driver.is_active():
            raise RuntimeError(f"Backend device '{selected}' is not active.")
        return driver()
    else:
        active_drivers = [x.driver for x in backends.values() if x.driver.is_active()]
        if len(active_drivers) != 1:
            raise RuntimeError(f"{len(active_drivers)} active drivers ({active_drivers}). There should only be one.")
        return active_drivers[0]()


class DriverConfig:

    def __init__(self) -> None:
        self._default: DriverBase | None = None
        self._active: DriverBase | None = None
        # Serializes lazy init of _default / _active and any explicit
        # set_active / reset_active calls so that under free-threaded
        # CPython two threads cannot concurrently construct duplicate
        # backend drivers or race a lazy init against an explicit override.
        self._lock = threading.Lock()

    @property
    def default(self) -> DriverBase:
        default = self._default
        if default is not None:
            return default
        with self._lock:
            if self._default is None:
                self._default = _create_driver()
            return self._default

    @property
    def active(self) -> DriverBase:
        active = self._active
        if active is not None:
            return active
        with self._lock:
            if self._active is None:
                # self.default takes the same lock recursively-safe path
                # via its own fast check; call _default directly to avoid
                # re-entering the lock.
                if self._default is None:
                    self._default = _create_driver()
                self._active = self._default
            return self._active

    def set_active(self, driver: DriverBase) -> None:
        with self._lock:
            self._active = driver

    def reset_active(self) -> None:
        with self._lock:
            if self._default is None:
                self._default = _create_driver()
            self._active = self._default


driver = DriverConfig()
