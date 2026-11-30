# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors

"""Fence physical Mamba slot consumers outside target forward metadata."""
import os
import weakref


_PB_TRIM5 = os.environ.get("HBMTP_PB_TRIM5", "0") == "1"


def register_recovery_event(pool, backend, event):
    """Keep each producer's reusable event on its physical pool, across width switches."""
    # Registration is on backend stream creation, never on an ordinary verify step.
    # A retired backend may still have a write in flight. Keep that event alive.
    entries = tuple(
        (owner, done)
        for owner, done in getattr(pool, "_pb_recovery_events", ())
        if owner() is not None or not done.query()
    )
    pool._pb_recovery_events = (*entries, (weakref.ref(backend), event))


def wait_for_pending_commit(pool, *, host=False):
    """Fence the current stream, or the host before native memory teardown."""
    # A wait on the plan/forward/transfer stream is local to that stream. Never
    # consume the target's pending flag or drop an event after enqueuing a wait.
    for _, event in getattr(pool, "_pb_recovery_events", ()):
        if not event.query():
            if host:
                event.synchronize()
            else:
                event.wait()
