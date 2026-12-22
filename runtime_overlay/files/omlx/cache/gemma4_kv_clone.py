"""Reuse an exact Gemma 4 staging payload through an APFS copy-on-write clone."""

from collections import OrderedDict
import ctypes
import hashlib
import json
import logging
import os
from pathlib import Path
import stat
import struct
from threading import Lock
import time


MODEL = "@GEMMA4_MODEL_NAME@"
HEADER_BYTES = 65536
HEADER_PREFIX = struct.pack("<Q", HEADER_BYTES - 8)
SLIDING_KEYS = tuple(
    f"layer_{layer}_state_{component}"
    for layer in range(60) if layer % 6 != 5 for component in range(2)
)
GLOBAL_KEYS = tuple(
    f"layer_{layer}_state_{component}"
    for layer in range(5, 60, 6) for component in range(2)
)
SLIDING_LAYOUT = frozenset(SLIDING_KEYS)
FULL_LAYOUT = SLIDING_LAYOUT.union(GLOBAL_KEYS)
LOG = logging.getLogger(__name__)


def _header(tensors, metadata):
    offsets = {}
    end = 0
    for name, (raw, dtype, shape) in tensors.items():
        start, end = end, end + len(raw)
        offsets[name] = {"dtype": dtype, "shape": shape, "data_offsets": [start, end]}
    encoded = json.dumps({**offsets, "__metadata__": metadata}, separators=(",", ":")).encode()
    if len(encoded) > HEADER_BYTES - 8:
        raise ValueError("Padded safetensors header is too small")
    return HEADER_PREFIX + encoded.ljust(HEADER_BYTES - 8, b" "), end + HEADER_BYTES


def _sliding(tensors):
    selected = {key: tensors[key] for key in SLIDING_KEYS}
    first = selected[SLIDING_KEYS[0]][2]
    if len(first) != 4 or not 0 < first[2] <= 1024:
        return None
    shape = (1, 16, first[2], 256)
    size = 16 * first[2] * 256 * 2
    return selected if all(dtype == "BF16" and tuple(dims) == shape and len(raw) == size
                           for raw, dtype, dims in selected.values()) else None


def _lookup_key(sliding):
    # A bounded lookup hint. Every byte is verified before publishing a clone.
    raw = sliding[SLIDING_KEYS[0]][0]
    return len(raw), hashlib.sha256(raw[:1024] + raw[-1024:]).digest()


def _open_stage(path):
    file = open(path, "rb", opener=lambda name, flags: os.open(
        name, flags | os.O_NOFOLLOW | os.O_NONBLOCK))
    if stat.S_ISREG(os.fstat(file.fileno()).st_mode):
        return file
    file.close()
    raise ValueError("Staging source is not a regular file")


class Gemma4KVClone:
    def __init__(self):
        self._clone = ctypes.CDLL(None, use_errno=True).fclonefileat
        self._clone.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32)
        self._clone.restype = ctypes.c_int
        self._sources = OrderedDict()
        self._lock = Lock()

    def write_stage(self, fallback, temp, committed, tensors, metadata):
        sliding = _sliding(tensors) if tensors.keys() == SLIDING_LAYOUT else None
        if sliding is None or metadata.get("num_layers") != "60":
            return fallback(str(temp), tensors, metadata)
        try:
            header, size = _header(sliding, metadata)
        except ValueError:
            return fallback(str(temp), tensors, metadata)

        with temp.open("xb") as file:
            file.write(header)
            for raw, _, _ in sliding.values():
                file.write(raw)
            file.flush()
            os.fsync(file.fileno())
        key = _lookup_key(sliding)
        with self._lock:
            self._sources[key] = committed, temp
            self._sources.move_to_end(key)
            if len(self._sources) > 128:
                self._sources.popitem(last=False)
        return size

    def source_for(self, tensors, metadata):
        if (metadata.get("model_name") != MODEL or metadata.get("block_size") != "1024"
                or tensors.keys() != FULL_LAYOUT):
            return None
        sliding = _sliding(tensors)
        if sliding is None:
            return None
        with self._lock:
            paths = self._sources.get(_lookup_key(sliding))
        if paths is not None:
            committed, temp = paths
            # The stock writer can rename the staging file between attempts.
            for path in (committed, temp, committed):
                try:
                    return _open_stage(path)
                except (OSError, ValueError):
                    continue
        return None

    def write_block(self, file, target, tensors, metadata):
        """Return the durable size or raise, letting the stock writer retry."""
        start = time.monotonic()
        sliding = {key: tensors[key] for key in SLIDING_KEYS}
        added = {key: tensors[key] for key in GLOBAL_KEYS}
        _, stage_size = _header(sliding, {})
        header, final_size = _header({**sliding, **added}, metadata)
        directory = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            if self._clone(file.fileno(), directory, os.fsencode(target.name), 0):
                error = ctypes.get_errno()
                raise OSError(error, os.strerror(error))
        finally:
            os.close(directory)
        try:
            with target.open("r+b") as clone:
                if os.fstat(clone.fileno()).st_size != stage_size or clone.read(8) != HEADER_PREFIX:
                    raise ValueError("Staging size or header differs")
                original = json.loads(clone.read(HEADER_BYTES - 8))
                expected, _ = _header(sliding, {})
                if not isinstance(original, dict) or not isinstance(original.pop("__metadata__", None), dict):
                    raise ValueError("Staging metadata is invalid")
                layout = json.loads(expected[8:])
                del layout["__metadata__"]
                if original != layout:
                    raise ValueError("Staging tensor layout differs")
                for raw, _, _ in sliding.values():
                    if clone.read(len(raw)) != raw:
                        raise ValueError("Staging tensor bytes differ")
                clone.seek(0)
                clone.write(header)
                clone.seek(0, os.SEEK_END)
                for raw, _, _ in added.values():
                    clone.write(raw)
                clone.flush()
                os.fsync(clone.fileno())
        except BaseException:
            target.unlink(missing_ok=True)
            raise
        LOG.info("gemma4_kv_clone_v1 reused_bytes=%d write_ms=%d", stage_size - HEADER_BYTES,
                 round(1000 * (time.monotonic() - start)))
        return final_size
