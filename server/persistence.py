"""Single-writer Gemma checkpoints. No changes to oMLX or the hourly ledger format."""
from array import array
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
import time
from typing import NamedTuple

import mlx.core as mx
from engine import _Checkpoint, STEP

TYPES = {str(t): t for t in (mx.float32, mx.bfloat16, mx.float16)}
LEGACY = re.compile(r'[0-9a-f]{64}\.kv')
MANAGED = re.compile(r'g2-[0-9a-f]{64}-[0-9a-f]{64}\.kv')
STAGING = re.compile(r'\.gemma-kv-g2-[a-z0-9_]{8}\.tmp')
HEADER_LIMIT = 65536
# Do not save an entire multi-GiB checkpoint for each small continuation.
MIN_ADVANCE = 8 * STEP
GHOST_LIMIT = 4096


class _Recovery(NamedTuple):
    length: int
    target: Path
    at: float
    base_length: int
    base: Path


def _groups(layers):
    """Keep at most four tensor views, and handle very large arrays individually."""
    group = []
    size = 0
    for k, v, _ in layers:
        for a in (k, v):
            if group and (len(group) >= 4 or size + a.nbytes > 128 << 20):
                yield group
                group = []
                size = 0
            group.append(a)
            size += a.nbytes
    if group:
        yield group


def _put(out, data):
    if out.write(data) != len(data):
        raise OSError("short checkpoint write")


def _body(out, digest, layers):
    # The checkpoint is frozen. Only its owner evaluates MLX, touches the file
    # or releases views. One sequential SHA-256 stream sees the same bytes as
    # the writer. Join even on failed writes, before releasing any buffer.
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="kv-digest") as pool:
        for group in _groups(layers):
            arrays = [mx.contiguous(a).view(mx.uint8) for a in group]
            mx.eval(*arrays)
            for raw in arrays:
                with memoryview(raw).cast('B').toreadonly() as view:
                    job = pool.submit(digest.update, view)
                    try:
                        _put(out, view)
                    finally:
                        job.result()
            del arrays, raw


def _private(s):
    return (stat.S_ISREG(s.st_mode) and s.st_uid == os.getuid() and
            s.st_nlink == 1 and not s.st_mode & 0o077)


def _stamp(s):
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


class Archive:
    def __init__(self, root, identity, budget, capacity, *, geometry=None):
        if not isinstance(identity, bytes) or len(identity) != 32:
            raise ValueError('checkpoint fingerprint required')
        if type(capacity) is not int or capacity < 0:
            raise ValueError('invalid checkpoint capacity')
        self.root = Path(root)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        st = self.root.lstat()
        if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o077:
            raise PermissionError('private checkpoint directory required')
        self._directory = st.st_dev, st.st_ino
        self.namespace = b'gemma4-native-v2' + identity
        self._generation = 'g2-' + identity.hex() + '-'
        self.geometry = geometry
        self.budget = budget
        self.capacity = capacity
        self._used = {}  # fallback if metadata updates are unavailable
        self._mru = None
        self._clock = 0
        self.lru_updates = self.lru_errors = 0
        self._bad = {}
        self._legacy = {}
        self.writes = self.reads = self.errors = self.skips = 0
        self.written_bytes = self.read_bytes = self.evicted_bytes = 0
        self.write_ns = self.read_ns = 0
        self.evicted = self.evicted_stale = self.orphan_stages = 0
        self.budget_skips = self.capacity_skips = self.nearby_skips = 0
        self.deferred = self.recovery_writes = 0
        self._recovery = None
        self.invalid_reads = self.repairs = self.duplicates = 0
        # Shadow record of saves that were not written: only the checkpoint
        # name (a hash of the token prefix), its length and the reason. Used to
        # count how many tokens a later lookup could have restored had the save
        # been written. Volatile, bounded, never touches the disk.
        self._ghosts = OrderedDict()
        self.regret_events = self.regret_tokens = 0
        self.regret_reason_tokens = dict(budget=0, defer=0, capacity=0, nearby=0)
        with self._writer():
            # A crash may strand a staging file, or leave the just-published
            # checkpoint in addition to its victims. Repair only actual excess.
            for p in self.root.glob('.gemma-kv-g2-*.tmp'):
                if STAGING.fullmatch(p.name) and _private(p.lstat()):
                    p.unlink()
                    self.orphan_stages += 1
            files = self._inventory()
            if self._stored > self.capacity:
                victims = self._plan(files, None, 0)
                if victims:
                    self._retire(victims)
                    self._inventory()

    @contextmanager
    def _writer(self):
        fd = os.open(self.root, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY)
        try:
            s = os.fstat(fd)
            if self._directory != (s.st_dev, s.st_ino) or s.st_uid != os.getuid() or s.st_mode & 0o077:
                raise PermissionError('checkpoint directory changed')
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield
        finally:
            os.close(fd)

    def snapshot(self):
        # Numeric only. Health checks do not touch any checkpoint.
        return dict(capacity_bytes=self.capacity, stored_bytes=self._stored,
                    stale_bytes=self._stale, writes=self.writes, reads=self.reads,
                    written_bytes=self.written_bytes, read_bytes=self.read_bytes,
                    write_ms=self.write_ns//1000000, read_ms=self.read_ns//1000000,
                    errors=self.errors, skips=self.skips, duplicates=self.duplicates,
                    lru_updates=self.lru_updates, lru_errors=self.lru_errors,
                    evicted=self.evicted, evicted_bytes=self.evicted_bytes,
                    evicted_stale=self.evicted_stale, orphan_stages=self.orphan_stages,
                    budget_skips=self.budget_skips, capacity_skips=self.capacity_skips,
                    deferred=self.deferred, recovery_writes=self.recovery_writes,
                    nearby_skips=self.nearby_skips, invalid_reads=self.invalid_reads,
                    repairs=self.repairs, ghosts=len(self._ghosts),
                    regret_events=self.regret_events, regret_tokens=self.regret_tokens,
                    **{'regret_%s_tokens' % k: v for k, v in self.regret_reason_tokens.items()})

    def _ghost(self, path, length, reason):
        self._ghosts[path.name] = (length, reason)
        self._ghosts.move_to_end(path.name)
        while len(self._ghosts) > GHOST_LIMIT:
            self._ghosts.popitem(last=False)

    def _path(self, prefix):
        h = hashlib.sha256(self.namespace)
        h.update(array('I', prefix))
        return self.root / (self._generation + h.hexdigest() + '.kv')

    def _legacy_entry(self, path, s):
        # Unversioned hash filenames are not unique to this application.
        # Require the old 60-layer envelope before considering one for eviction.
        if self._legacy.get(path) == _stamp(s):
            return True
        try:
            with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), 'rb') as f:
                n = int.from_bytes(f.read(4), 'big')
                if not 0 < n <= HEADER_LIMIT:
                    return False
                size = self._layout(json.loads(f.read(n)), STEP, s.st_size, legacy=True)
                if size + 36 + n != s.st_size:
                    return False
        except (OSError, ValueError, KeyError, TypeError, OverflowError, RecursionError):
            return False
        self._legacy[path] = _stamp(s)
        return True

    def _inventory(self):
        files = {}
        stored = stale = 0
        for p in self.root.glob('*.kv'):
            s = p.lstat()
            if stat.S_ISREG(s.st_mode):
                stored += s.st_size
            if _private(s) and (MANAGED.fullmatch(p.name) or
                                (LEGACY.fullmatch(p.name) and self._legacy_entry(p, s))):
                files[p] = s
                if not p.name.startswith(self._generation):
                    stale += s.st_size
        self._stored, self._stale = stored, stale
        self._legacy = {p: t for p, t in self._legacy.items() if p in files}
        self._used = {p: t for p, t in self._used.items() if p in files}
        self._bad = {p: stamp for p, stamp in self._bad.items()
                     if p in files and _stamp(files[p]) == stamp}
        # Only the current generation competes for LRU. Incompatible files
        # are always retired before any usable file, regardless of age.
        current = [p for p in files if p.name.startswith(self._generation)]
        if current:
            newest = max(current, key=lambda p: files[p].st_mtime_ns)
            self._clock = max(self._clock, files[newest].st_mtime_ns)
            if self._mru != newest:
                self._mru = None
        else:
            self._mru = None
        return files

    def _touch(self, path, expected):
        # mtime is last successful use, never a validity signal or creation
        # date. A repeated MRU hit changes no ordering and needs no write.
        if self._mru == path:
            return
        self._clock = max(time.time_ns(), self._clock + 1000)
        self._used[path] = self._clock
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
            try:
                s = os.fstat(fd)
                if not _private(s) or _stamp(s) != _stamp(expected):
                    raise OSError('checkpoint changed before LRU update')
                os.utime(fd, ns=(s.st_atime_ns, self._clock))
            finally:
                os.close(fd)
        except (OSError, OverflowError, NotImplementedError, ValueError):
            # A metadata failure cannot invalidate a verified cache hit.
            self._mru = None
            self.lru_errors += 1
        else:
            self._mru = path
            self._used.pop(path, None)
            self.lru_updates += 1

    def _plan(self, files, target, size):
        excess = self._stored + size - self.capacity
        if target in files:
            excess -= files[target].st_size
        victims = []

        def rank(p):
            return (p.name.startswith(self._generation), p not in self._bad,
                    self._used.get(p, files[p].st_mtime_ns), p.name)

        for p in sorted(files, key=rank):
            if excess <= 0:
                break
            if p == target:
                continue
            victims.append((p, files[p]))
            excess -= files[p].st_size
        return victims if excess <= 0 else None

    def _retire(self, victims):
        for p, previous in victims:
            if _stamp(p.lstat()) != _stamp(previous):
                raise OSError('checkpoint changed before eviction')
            p.unlink()
            self.evicted += 1
            self.evicted_bytes += previous.st_size
            self.evicted_stale += int(not p.name.startswith(self._generation))

    def _ancestor(self, prefix, files):
        """Return the longest stored proper prefix, hashing the input once."""
        if not files or len(prefix) <= STEP:
            return None
        digest = hashlib.sha256(self.namespace)
        nearest = None
        for end in range(STEP, len(prefix), STEP):
            digest.update(array('I', prefix[end-STEP:end]))
            p = self.root / (self._generation + digest.hexdigest() + '.kv')
            if p in files and p not in self._bad:
                nearest = (p, end)
        return nearest

    def _layout(self, desc, length, limit, *, legacy=False):
        if not isinstance(desc, list) or len(desc) != 60:
            raise ValueError('layers')
        if legacy:
            # V1 filenames do not expose the prefix. Infer it from the first
            # full layer solely to recognize old files for retirement.
            try:
                length = desc[5][0][2]
            except (IndexError, KeyError, TypeError) as exc:
                raise ValueError('legacy prefix length') from exc
        if type(length) is not int or length < STEP or length % STEP:
            raise ValueError('prefix length')
        # Snapshots are taken only after whole prefill chunks. RotatingKVCache
        # retains the last STEP-1 rows plus the most recent chunk, in order.
        local_rows = min(length, 2 * STEP - 1)
        size = 0
        for i, (shape, kind, idx, count) in enumerate(desc):
            full = i % 6 == 5
            dtype = TYPES[kind]
            if (len(shape) != 4 or any(type(d) != int or d <= 0 for d in shape)
                    or shape[0] != 1 or shape[2] != (length if full else local_rows)
                    or (not legacy and self.geometry and (shape[1], shape[3]) != self.geometry[int(full)])
                    or type(count) != int or count != shape[1]*shape[2]*shape[3]*dtype.size
                    or (full and idx is not None)
                    or (not full and (type(idx) != int or idx != local_rows))):
                raise ValueError('geometry')
            size += 2 * count
            if size > limit:
                raise ValueError('size')
        return size

    def _remember_recovery(self, ids, edge, restored):
        # One volatile hint, only after a verified hit. Match the *rebuilt*
        # prefix, not just its common ancestor shared with unrelated branches.
        self._recovery = None
        if edge - restored >= MIN_ADVANCE:
            self._recovery = _Recovery(edge, self._path(ids[:edge]), self.budget.clock(),
                                       restored, self._path(ids[:restored]))

    def _recovered(self, prefix):
        hint = self._recovery
        if hint is None:
            return False
        if not 0 <= self.budget.clock() - hint.at < 3600:
            self._recovery = None
            return False
        return len(prefix) >= hint.length and self._path(prefix[:hint.length]) == hint.target

    def publish(self, snap):
        path = self._path(snap.prefix)
        with self._writer():
            files = self._inventory()
            repair = path in self._bad
            if path in files and not repair:
                self._touch(path, files[path])
                self.duplicates += 1
                return
            ancestor = self._ancestor(snap.prefix, files)
            if not repair and ancestor and len(snap.prefix) - ancestor[1] < MIN_ADVANCE:
                self._touch(ancestor[0], files[ancestor[0]])
                self._ghost(path, len(snap.prefix), 'nearby')
                self.nearby_skips += 1
                self.skips += 1
                return
            if path not in files and os.path.lexists(path):
                raise PermissionError('refusing to replace an unmanaged file')
            desc = []
            for k, v, idx in snap.layers:
                if k.shape != v.shape or k.dtype != v.dtype or k.nbytes != v.nbytes:
                    raise ValueError('inconsistent checkpoint pair')
                desc.append((k.shape, str(k.dtype), idx, k.nbytes))
            if self._layout(desc, len(snap.prefix), snap.size) != snap.size:
                raise ValueError('checkpoint length')
            header = json.dumps(desc, separators=(',', ':')).encode()
            if len(header) > HEADER_LIMIT:
                raise ValueError('header')
            size = 4 + len(header) + snap.size + 32
            victims = self._plan(files, path, size)
            if victims is None or shutil.disk_usage(self.root).free < size:
                self._ghost(path, len(snap.prefix), 'capacity')
                self.skips += 1
                self.capacity_skips += 1
                return
            recovered = self._recovered(snap.prefix)
            if hasattr(self.budget, 'admit'):
                action = self.budget.admit(size, priority=repair or recovered or not ancestor)
            else:
                action = 'write' if self.budget.reserve(size) else 'budget'
            if action != 'write':
                self._ghost(path, len(snap.prefix), 'defer' if action == 'defer' else 'budget')
                self.skips += 1
                self.deferred += int(action == 'defer')
                self.budget_skips += int(action == 'budget')
                return
            # A single staging copy may temporarily occupy up to one additional
            # reservation. A failed serialization/fsync/rename never evicts data.
            last_clock = self._clock
            started = time.monotonic_ns()
            try:
                self._write(path, snap, header, size)
            finally:
                self.write_ns += time.monotonic_ns() - started
            try:
                self._retire(victims)
            except OSError:
                # Return below capacity if a victim became unavailable.
                path.unlink(missing_ok=True)
                raise
            finally:
                remaining = self._inventory()
            self._used.pop(path, None)
            self._mru = None
            if remaining[path].st_mtime_ns <= last_clock:
                self._touch(path, remaining[path])
            else:
                self._mru = path
            self._ghosts.pop(path.name, None)
            self.writes += 1
            self.written_bytes += size
            self.repairs += int(repair)
            if recovered:
                self._recovery = None
                self.recovery_writes += 1
            return size

    def _write(self, path, snap, header, size):
        digest = hashlib.sha256(path.name.encode())
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(dir=self.root, prefix='.gemma-kv-g2-',
                                             suffix='.tmp', delete=False) as out:
                tmp = Path(out.name)

                meta = len(header).to_bytes(4, 'big') + header
                digest.update(meta)
                _put(out, meta)
                _body(out, digest, snap.layers)
                _put(out, digest.digest())
                if out.tell() != size:
                    raise ValueError('unexpected checkpoint length')
                out.flush()
                os.fsync(out.fileno())
            os.replace(tmp, path)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)

    def longest(self, ids, edge, limit, *, after=0):
        if not 0 <= after <= edge <= len(ids) or after % STEP or edge % STEP:
            raise ValueError('invalid checkpoint boundaries')
        digest = hashlib.sha256(self.namespace)
        if after:
            digest.update(array('I', ids[:after]))
        candidates = []
        ghost = None
        for pos in range(after, edge, STEP):
            digest.update(array('I', ids[pos:pos+STEP]))
            path = self.root / (self._generation + digest.hexdigest() + '.kv')
            if path not in self._bad and os.path.lexists(path):
                candidates.append(pos+STEP)
            elif path.name in self._ghosts:
                ghost = (pos+STEP, self._ghosts[path.name][1])
        for end in reversed(candidates):
            hit = self.read(ids[:end], limit)
            if hit is not None:
                self._regret(ghost, end)
                self._remember_recovery(ids, edge, end)
                return hit
        self._regret(ghost, after)
        # The last SSD hit can still be in RAM when history branches.
        # Transfer (never renew) its one hint only if RAM matched that
        # exact verified base and another substantial rebuild is needed.
        hint = self._recovery
        if (not candidates and hint and after == hint.base_length and edge - after >= MIN_ADVANCE
                and hint.base not in self._bad and self._path(ids[:after]) == hint.base):
            self._recovery = hint._replace(length=edge, target=self._path(ids[:edge]))
        return None

    def _regret(self, ghost, restored):
        # A skipped save that matches this request beyond what was restored.
        if ghost and ghost[0] > restored:
            self.regret_events += 1
            self.regret_tokens += ghost[0] - restored
            self.regret_reason_tokens[ghost[1]] += ghost[0] - restored

    def read(self, prefix, limit):
        path = self._path(prefix)
        try:
            s = path.lstat()
        except FileNotFoundError:
            return None
        if not _private(s):
            return None
        started = time.monotonic_ns()
        try:
            hit = self._restore(path, prefix, limit, s)
            if hit is None:
                return None
        except (ValueError, KeyError, TypeError, OverflowError, RecursionError):
            self.invalid_reads += 1
            self._bad[path] = _stamp(s)
            raise
        finally:
            self.read_ns += time.monotonic_ns() - started
        self._touch(path, s)
        self.reads += 1
        self.read_bytes += s.st_size
        return hit

    def _restore(self, path, prefix, limit, stamp):
        digest = hashlib.sha256(path.name.encode())
        layers = []
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), 'rb') as f:
            if _stamp(os.fstat(f.fileno())) != _stamp(stamp):
                raise OSError('checkpoint changed during open')
            expected = stamp.st_size

            def take(n):
                data = f.read(n)
                if len(data) != n:
                    raise ValueError('truncated checkpoint')
                digest.update(data)
                return data
            n = int.from_bytes(take(4), 'big')
            if n > HEADER_LIMIT:
                raise ValueError('header')
            header = json.loads(take(n))
            size = self._layout(header, len(prefix), expected)
            if 4 + n + size + 32 != expected:
                raise ValueError('unexpected checkpoint length')
            if size > limit:
                return None
            for shape, kind, idx, count in header:
                def tensor():
                    import numpy as np
                    a = mx.array(np.frombuffer(take(count), dtype=np.uint8)).view(TYPES[kind]).reshape(shape)
                    mx.eval(a)
                    return a
                layers.append((tensor(), tensor(), idx))
            if f.read(33) != digest.digest():
                raise ValueError('checksum')
        return _Checkpoint(prefix, tuple(layers), size)
