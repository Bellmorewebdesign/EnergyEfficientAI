"""Local-only guard: blocks outbound network connections while active.

Used around every pipeline run so prompts and outputs cannot leave the machine,
even by accident (e.g. a library trying to phone home). Loopback and UNIX
sockets remain allowed.
"""

from __future__ import annotations

import contextlib
import ipaddress
import os
import socket


class NetworkBlockedError(RuntimeError):
    pass


def _is_local(address) -> bool:
    if not isinstance(address, tuple):  # AF_UNIX path
        return True
    host = address[0]
    if host in ("localhost", ""):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


@contextlib.contextmanager
def local_only(enabled: bool = True):
    if not enabled:
        yield
        return
    original = socket.socket.connect
    original_ex = socket.socket.connect_ex
    saved_env = {k: os.environ.get(k) for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE")}

    def guarded(self, address):
        if not _is_local(address):
            raise NetworkBlockedError(f"MediPredict local-only mode blocked connection to {address!r}")
        return original(self, address)

    def guarded_ex(self, address):
        if not _is_local(address):
            raise NetworkBlockedError(f"MediPredict local-only mode blocked connection to {address!r}")
        return original_ex(self, address)

    socket.socket.connect = guarded
    socket.socket.connect_ex = guarded_ex
    for k in saved_env:
        os.environ[k] = "1"
    try:
        yield
    finally:
        socket.socket.connect = original
        socket.socket.connect_ex = original_ex
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
