"""Rolling, persistent admission budget for confirmed KV writes."""

from pathlib import Path
import sqlite3
from threading import Lock
import time


class WriteBudget:
    def __init__(self, path: Path, limit: int, clock=time.time):
        self.path = path
        self.limit = limit
        self.clock = clock
        self._lock = Lock()
        with self._connect() as db:
            db.execute("CREATE TABLE IF NOT EXISTS writes (at REAL, bytes INTEGER NOT NULL)")
            db.execute("CREATE INDEX IF NOT EXISTS writes_at ON writes (at)")
            db.execute("CREATE TABLE IF NOT EXISTS limited_promotions (at REAL NOT NULL)")
            db.execute("CREATE INDEX IF NOT EXISTS limited_promotions_at ON limited_promotions (at)")

    def _connect(self):
        from contextlib import closing, contextmanager

        @contextmanager
        def context():
            with closing(sqlite3.connect(self.path, timeout=2)) as db, db:
                yield db

        return context()

    def _recent(self, db):
        last = db.execute("SELECT MAX(at) FROM writes").fetchone()[0]
        now = max(self.clock(), last or 0)
        return now, db.execute("SELECT COALESCE(SUM(bytes), 0) FROM writes WHERE at > ?",
                               (now - 3600,)).fetchone()[0]

    def reserve(self, size: int) -> bool:
        if not 0 < size <= self.limit:
            return False
        with self._lock, self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            now, used = self._recent(db)
            if used + size > self.limit:
                return False
            db.execute("DELETE FROM writes WHERE at <= ?", (now - 3600,))
            db.execute("INSERT INTO writes (at, bytes) VALUES (?, ?)", (now, size))
            return True

    def snapshot(self) -> dict:
        with self._lock, self._connect() as db:
            now, used = self._recent(db)
            total = db.execute("SELECT COUNT(*) FROM limited_promotions").fetchone()[0]
            recent = db.execute("SELECT COUNT(*) FROM limited_promotions WHERE at > ?", (now - 3600,)).fetchone()[0]
        return {"limit_bytes_per_hour": self.limit, "reserved_bytes_last_hour": used,
                "limited_promotions_total": total, "limited_promotions_last_hour": recent}

    def record_limited_promotion(self):
        with self._lock, self._connect() as db:
            db.execute("INSERT INTO limited_promotions (at) VALUES (?)", (self.clock(),))


def usable_prefix(manager, chain, remaining, *, overhead=0):
    """Truncate planned writes to a complete local-attention checkpoint.

    A global-only Gemma block is useful between checkpoints, but by itself
    cannot restore the rotating cache on a cold start.
    """
    with manager._hot_cache_lock:
        hot = [manager._hot_cache.get(key) for key in chain]
    endpoint = 0
    limited = False
    parent = None
    for index, (key, entry) in enumerate(zip(chain, hot, strict=True)):
        durable = manager._index.get(key)
        if durable is not None and manager._is_compatible_block(durable) and durable.file_path.is_file():
            if durable.parent_hash != parent:
                break
        else:
            if not entry or not entry.get("dirty", True):
                break
            info = entry["block_metadata"]
            if info.parent_hash != parent or not manager._is_compatible_block(info):
                break
            remaining -= info.file_size + overhead
            tensors = entry["tensors_raw"]
            if all((value := tensors.get(f"layer_{layer}_state_{part}")) is not None
                   and len(value[2]) == 4 for layer in range(60) if layer % 6 != 5 for part in (0, 1)):
                if remaining < 0:
                    limited = True
                    break
                endpoint = index + 1
        parent = key
    return chain[:endpoint], limited
