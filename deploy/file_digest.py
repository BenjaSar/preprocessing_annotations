"""sha256 of a file, read in chunks: how this release pins weights by content."""

import hashlib
from pathlib import Path

CHUNK = 1 << 20


def digest(path: Path) -> str:
    """sha256 of a file, read in chunks -- weights run from ~100 MB to ~700 MB."""
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()
