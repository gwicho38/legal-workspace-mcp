"""IndexerLock works on every OS the server runs on, Windows included.

The lock first used ``fcntl.flock``. ``fcntl`` does not exist on Windows, so the
server failed to import there (``ModuleNotFoundError: No module named 'fcntl'``)
and no Windows session had a legal-workspace server.
"""

import subprocess
import sys
import textwrap

from legal_workspace_mcp.indexer_lock import IndexerLock

HOLDER = textwrap.dedent(
    """
    import sys, time
    from pathlib import Path
    from legal_workspace_mcp.indexer_lock import IndexerLock
    lock = IndexerLock(Path(sys.argv[1]))
    print("held" if lock.try_acquire() else "busy", flush=True)
    sys.stdin.readline()
    """
)


def test_second_process_cannot_take_held_lock(tmp_path):
    index = tmp_path / "index.db"
    holder = subprocess.Popen([sys.executable, "-c", HOLDER, str(index)],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "held"
        mine = IndexerLock(index)
        assert mine.try_acquire() is False
        assert mine.held is False
    finally:
        holder.stdin.write("\n")
        holder.stdin.flush()
        holder.wait(timeout=10)
    # The OS drops the lock when the holder exits, so this server takes over.
    mine = IndexerLock(index)
    assert mine.try_acquire() is True
    mine.release()


def test_acquire_release_reacquire_in_one_process(tmp_path):
    lock = IndexerLock(tmp_path / "index.db")
    assert lock.try_acquire() is True
    assert lock.try_acquire() is True  # idempotent while held
    lock.release()
    assert lock.held is False
    assert lock.try_acquire() is True
    lock.release()
