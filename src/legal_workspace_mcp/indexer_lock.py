"""Pick one indexer among the servers that share an index (issue #12).

Every Claude session starts its own server on the same index file. If each ran
the startup build and a file watcher, N sessions would do N times the work and
fight for the write lock. The server that holds an exclusive, non-blocking
``flock`` on ``<index_path>.indexer.lock`` is the only writer. The OS drops the
lock when that process exits, even on a crash, so another server can take over.

Windows has no ``fcntl``. There the lock is ``msvcrt.locking`` on the first byte
of the same file, which the OS also drops when the process exits.
"""

import logging
import os
import sys
from pathlib import Path
from typing import Optional

from .config import INDEXER_LOCK_SUFFIX

logger = logging.getLogger(__name__)

if sys.platform == "win32":
    import msvcrt

    def _lock(fd: int) -> None:
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)

    def _unlock(fd: int) -> None:
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
else:
    import fcntl

    def _lock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_UN)


class IndexerLock:
    def __init__(self, index_path: Path):
        self.path = index_path.with_name(index_path.name + INDEXER_LOCK_SUFFIX)
        self._fd: Optional[int] = None

    @property
    def held(self) -> bool:
        return self._fd is not None

    def try_acquire(self) -> bool:
        """Take the lock if no other process holds it. Never blocks."""
        if self._fd is not None:
            return True
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            _lock(fd)
        except OSError:
            os.close(fd)
            return False
        os.ftruncate(fd, 0)
        os.write(fd, f"{os.getpid()}\n".encode())
        self._fd = fd
        logger.info("This server is the indexer for %s (pid %d)", self.path, os.getpid())
        return True

    def release(self) -> None:
        if self._fd is not None:
            try:
                _unlock(self._fd)
            finally:
                os.close(self._fd)
                self._fd = None
