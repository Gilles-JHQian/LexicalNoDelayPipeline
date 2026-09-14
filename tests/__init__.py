"""Tests for repository-level operational tooling."""
import errno
import time


def cleanup_temporary(temporary):
    """Bounded retry for NFS ENOTEMPTY after unlinking test fixture files."""
    for attempt in range(5):
        try:
            temporary.cleanup()
            return
        except OSError as exc:
            if exc.errno != errno.ENOTEMPTY or attempt == 4:
                raise
            time.sleep(0.2)
