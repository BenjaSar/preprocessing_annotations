"""Wait for the host's shared GPU lock before a release run spends the GPU.

The GPU chains on this host (adapter_pin_check.sh, extent_rebaseline.sh,
room_combine_chain.sh, page_type_probe/run.sh, ...) take an exclusive flock
on one lock file for as long as they use the GPU. A release run did not, so a
service job started while a chain held the GPU failed to load the model
(2026-12-11, job 5a5a2511...: "Some modules are dispatched on the CPU or the
disk"). Holding the same lock makes the release wait instead.

The pipeline's own single-instance lock (orchestration/run_lock.py) is a
different file and still applies; this one only covers GPU users that are
not pipeline runs.

The kernel drops the lock when the holding process exits, so a killed run
never leaves a stale lock. A process that already holds the lock must not
start a release run: the child would wait for its own parent.
"""

import fcntl
import logging
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional

logger = logging.getLogger(__name__)


@contextmanager
def held(lock_path: Optional[Path]) -> Iterator[Optional[float]]:
    """Hold an exclusive flock on lock_path; yield the seconds spent waiting.

    lock_path None means the manifest declares no GPU lock: nothing is taken
    and None is yielded, so manifests without the key behave as before.
    """
    if lock_path is None:
        yield None
        return
    with open(lock_path, "a") as handle:
        started = time.monotonic()
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            logger.warning("waiting for the GPU lock %s: another GPU job holds it", lock_path)
            fcntl.flock(handle, fcntl.LOCK_EX)
        waited = round(time.monotonic() - started, 1)
        if waited:
            logger.info("GPU lock %s acquired after %.1fs", lock_path, waited)
        try:
            yield waited
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def lock_path_of(manifest: dict) -> Optional[Path]:
    """The manifest's "gpu_lock" path, or None when it declares none."""
    value = manifest.get("gpu_lock")
    return Path(value) if value else None
