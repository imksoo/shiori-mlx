"""Dedicated namespace. Never import or modify oMLX cache files."""
import hashlib
import json
import os
from pathlib import Path
from gemma_engine.cli import identity
from gemma_engine.budget import WriteBudget
from checkpoint import paths

G=1<<30
CACHE_CAPACITY = 64 * G
HOURLY = 20 * G
DAILY = 96 * G


class CacheBudget(WriteBudget):
    """Burst and sustained limits on the same reservations across restarts."""
    def __init__(self, path, *, clock=None):
        super().__init__(path, HOURLY, **({} if clock is None else dict(clock=clock)))

    @staticmethod
    def _day(db, now):
        return db.execute("SELECT COALESCE(SUM(bytes),0) FROM writes WHERE at > ?",
                          (now-86400,)).fetchone()[0]

    def reserve(self, size):
        return self.admit(size, priority=True) == 'write'

    def admit(self, size, *, priority):
        """Reserve inside one ledger transaction. Never charge a deferral."""
        if type(size) is not int or not 0 < size <= self.limit:
            return 'budget'
        with self._lock, self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            now, hour = self._recent(db)
            if hour + size > self.limit or self._day(db, now) + size > DAILY:
                return 'budget'
            # Above half the burst limit, prefer uncovered histories, repairs
            # and branches rebuilt from SSD. Always allow the first reservation.
            if not priority and hour and 2 * (hour + size) > self.limit:
                return 'defer'
            db.execute("DELETE FROM writes WHERE at <= ?", (now-86400,))
            db.execute("INSERT INTO writes(at,bytes) VALUES (?,?)", (now,size))
            return 'write'

    def snapshot(self):
        with self._lock, self._connect() as db:
            db.execute("BEGIN")
            now, hour = self._recent(db)
            day = self._day(db,now)
            total, recent = db.execute(
                "SELECT COUNT(*), COUNT(CASE WHEN at > ? THEN 1 END) FROM limited_promotions",
                (now-3600,)).fetchone()
            return dict(limit_bytes_per_hour=self.limit, reserved_bytes_last_hour=hour,
                        limit_bytes_per_day=DAILY, reserved_bytes_last_day=day,
                        available_bytes=min(max(0,self.limit-hour),max(0,DAILY-day)),
                        limited_promotions_total=total, limited_promotions_last_hour=recent)


def enable(engine, root, ledger=None):
    from persistence import Archive
    from importlib.metadata import version
    root=Path(root)
    root.mkdir(mode=0o700,parents=True,exist_ok=True)
    st=root.stat()
    if root.is_symlink() or st.st_uid!=os.getuid() or st.st_mode & 0o077:
        raise PermissionError('private cache directory required')
    target,draft=paths()
    sha=hashlib.sha256()
    for marker in (identity(target),identity(draft),version('mlx'),version('mlx-vlm')):
        sha.update(marker.encode())
    for name in ('checkpoint.py','engine.py','persistence.py','mtp_options.py'):
        sha.update(Path(__file__).with_name(name).read_bytes())
    cfg=json.loads((target/'config.json').read_bytes())['text_config']
    geometry=((cfg['num_key_value_heads'],cfg['head_dim']),
              (cfg['num_global_key_value_heads'],cfg['global_head_dim']))
    engine.archive=Archive(root/'snapshots',sha.digest(),
                           CacheBudget(ledger or root/'budget.db'), CACHE_CAPACITY, geometry=geometry)
