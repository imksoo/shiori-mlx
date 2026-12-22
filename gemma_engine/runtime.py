"""Own the single Gemma runtime, admission, and anonymous metrics."""

import asyncio
from collections import Counter
from dataclasses import dataclass, field
from contextlib import aclosing, asynccontextmanager
import ctypes
import json
import logging
import os
from pathlib import Path
import sqlite3
from threading import Event, Lock
import time

from . import GIB, MODEL_ID
from .budget import WriteBudget, usable_prefix
from .empty_think import EmptyThinkFilter
from .loop_audit import TerminalObserver, finish_counts
from .group_audit import GroupProbe


class Busy(Exception):
    pass


class ContextLimit(Exception):
    pass


def process_written_bytes():
    try:
        native = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True).proc_pid_rusage
        native.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_void_p)
        counters = (ctypes.c_uint64 * 64)()
        return int(counters[19]) if native(os.getpid(), 4, ctypes.byref(counters)) == 0 else None
    except OSError:
        return None


class ModelEvents(logging.Handler):
    """Keep only the numerical Gemma observation events from the MLX core."""

    PREFIX = "gemma4_observe_v2 "

    def __init__(self):
        super().__init__(logging.INFO)
        self.guard = Lock()
        self.counts = {}

    def reset(self):
        with self.guard:
            self.counts.clear()

    def read(self):
        with self.guard:
            return dict(self.counts)

    def emit(self, record):
        if record.name != "omlx.scheduler":
            return
        message = record.getMessage()
        if not message.startswith(self.PREFIX) or len(message) > 2048:
            return
        try:
            event = json.loads(message[len(self.PREFIX):])
        except (ValueError, TypeError):
            return
        with self.guard:
            if event.get("event") == "period":
                for field in ('at','period','span'):
                    value = event.get(field)
                    if type(value) is int and 0 < value <= 65536:
                        self.counts['legacy_loop_' + field] = value
                self.counts["repetition_events"] = self.counts.get("repetition_events", 0) + 1
            if event.get("event") == "finish":
                for key in ("mtp", "rounds", "drafted", "accepted"):
                    value = event.get(key)
                    if type(value) is int and 0 <= value < 10**9:
                        self.counts[key] = value


@dataclass
class Admission:
    entered: float
    dequeued: float
    output_filter: EmptyThinkFilter | None = None
    metrics: dict | None = None
    tool_counts: dict = field(default_factory=dict)


from .kv_diag import History, Probe
from .elastic import Elastic, hot_ceiling
from .pressure import Pressure, MemoryStop


def finalize_completion(row):
    """One positive outcome for checked input, checked response and finished send."""
    row["completion_version"] = 2
    # Mark only the final, committed attempt. A failed speculative pass
    # has private state and must never be included in these totals.
    n, k, rest = (row.get(name) for name in (
        "input_expected", "input_restored", "input_forwarded"))
    row["input_accounted"] = int(
        all(type(x) is int for x in (n, k, rest))
        and k >= 0 and rest >= 1 and k + rest == n
        and row.get("input_forward_calls", 0) > 0
        and row.get("input_attempts", 0) > 0)
    calls = row.get("tool_calls_returned", 0)
    row["tool_response_verified"] = int(
        row.get("response_verified") == 1
        and not any(row.get(k, 0) for k in (
            "tool_args_invalid", "tool_args_unchecked", "tool_bad_file_path",
            "tool_calls_unknown", "tool_native_dropped", "tool_parser_errors",
            "tool_audit_error", "tool_delta_mismatch", "tool_calls_rejected"))
        and (not calls or (calls == row.get("tool_args_valid") == row.get("tool_calls_parsed")
                           and row.get("tool_parse_completed") == 1)))
    row["completed"] = bool(
        all(row.get(k) == 1 for k in ("engine_finished", "input_verified", "input_accounted",
            "tool_response_verified", "response_verified", "transport_sent", "finish_ok"))
        and not any(row.get(k) for k in ("cleanup_cancelled", "memory_aborted", "finish_length",
            "response_rejected", "interrupted_stream", "transport_interrupted", "input_check_error")))


class Runtime:
    def __init__(self, args):
        self.elastic = None
        self.pressure = None
        self.terminal_observer = None
        self.live_repetition = None
        self.context_rejections = 0
        self.kv_guard = None
        self.ssd_integrity = None
        self._restart_after_output = Event()
        self._expected_ids = None
        self.input_contract = None
        self.exact_replay = None
        self.diag_history = History()
        self.probe = None
        self.args = args
        self.backend = None
        self.budget = WriteBudget(args.data / "kv-budget.sqlite", args.write_gib_per_hour * GIB)
        self.slot = asyncio.Lock()
        self.waiting = 0
        self.active = 0
        self.last_activity = time.monotonic()
        self.unloading = False
        self.idle_unloads = 0
        self.events = ModelEvents()
        scheduler_logger = logging.getLogger("omlx.scheduler")
        scheduler_logger.handlers[:] = [self.events]
        scheduler_logger.propagate = False
        scheduler_logger.setLevel(logging.INFO)
        self.last = None
        self.last_error = None

    async def load(self):
        if self.backend is not None:
            return False
        import mlx.core as mx
        import psutil
        from omlx.cache import gemma4_reuse_cache
        from omlx.engine.vlm import VLMBatchedEngine
        from omlx.engine_core import get_mlx_executor
        from omlx.model_settings import ModelSettings
        from omlx.scheduler import SchedulerConfig
        from omlx.speculative.vlm_mtp import load_vlm_mtp_drafter

        available = psutil.virtual_memory().available
        if available < 43 * GIB:
            raise Busy("At least 43 GiB of available memory is needed to load this checkpoint and its drafter.")
        recommended = int(mx.device_info().get("max_recommended_working_set_size", available))
        # The scheduler subtracts serialized hot KV from process footprint.
        # Reserve its full budget separately, plus 32 GiB for macOS and peaks.
        total = psutil.virtual_memory().total
        ceiling = hot_ceiling(self.args.ram_gib, total)
        hard_limit = min(recommended, total - (32 + ceiling) * GIB)
        if hard_limit < 43 * GIB:
            raise Busy("Insufficient memory for model and reserved KV cache.")
        mx.set_cache_limit(2 * GIB)
        mx.set_memory_limit(hard_limit)
        gemma4_reuse_cache.RAM_BYTES = self.args.ram_gib * GIB
        cfg = SchedulerConfig(model_name=MODEL_ID, model_path=str(self.args.model), max_num_seqs=1,
            completion_batch_size=1, chunked_prefill=True, prefill_step_size=1024,
            paged_cache_block_size=1024, paged_ssd_cache_dir=str(self.args.data / "kv-stable-v2"),
            paged_ssd_cache_max_size=self.args.disk_gib * GIB, paged_ssd_cache_auto_size=False,
            hot_cache_max_size=0, max_cache_blocks=512, initial_cache_blocks=64)
        from . import owned
        owned.install(self.args.model)
        from . import committed
        committed.install()
        from . import draft_gqa
        draft_gqa.install()
        backend = VLMBatchedEngine(str(self.args.model), trust_remote_code=False,
            scheduler_config=cfg, enable_thinking=False, stream_interval=1,
            model_settings=ModelSettings(enable_thinking=False, vlm_mtp_enabled=True,
                vlm_mtp_draft_model=str(self.args.draft), vlm_mtp_draft_block_size=16))
        try:
            await backend.start()
            scheduler = backend._engine.engine.scheduler
            from .turn_boundary import install_turn_boundary, install_final_input, keep_branch_point
            install_turn_boundary(scheduler)
            install_final_input(scheduler)
            scheduler._memory_abort_limit_bytes = hard_limit
            scheduler._memory_hard_limit_bytes = hard_limit
            scheduler._memory_limit_bytes = max(1, hard_limit - 8 * GIB)
            scheduler._prefill_memory_guard = True
            manager = scheduler.paged_ssd_cache_manager
            if not manager or not manager._gemma4_reuse_only:
                raise RuntimeError("Dedicated RAM-first policy failed to initialize")
            from .ssd_integrity import SSDIntegrity
            self.ssd_integrity = SSDIntegrity()
            from .versioned import install_versions
            install_versions(manager, self._install_write_gate)
            from .stable import install_stable
            install_stable(scheduler)
            from .guard import install_guard
            self.kv_guard = install_guard(scheduler)
            self.ssd_integrity.install(scheduler)
            from .sealed import install_sealed
            install_sealed(scheduler)
            self.pressure = Pressure()
            self.pressure.install(scheduler)
            from . import recycle
            self.meta_counts = recycle.install(scheduler)
            recycle.install_cleanup(scheduler, self.meta_counts)
            recycle.install_tail_limit(scheduler.paged_cache_manager,self.meta_counts)
            self.meta_snapshot = lambda: recycle.snapshot(scheduler.paged_cache_manager,self.meta_counts)
            if self.args.ram_gib == 20:
                self.elastic = Elastic(manager, maximum=ceiling, pressure_level=self.pressure.level)
                self.elastic.instrument(scheduler)
                keep_branch_point(scheduler.block_aware_cache)
            from .exact_replay import install as install_replay
            self.exact_replay = install_replay(scheduler)
            from . import rebound
            rebound.install(scheduler)
            self._watch_restarts(scheduler)
            self._watch_input(scheduler)
            from .input_contract import InputContract
            self.input_contract = InputContract()
            self.input_contract.install(scheduler)
            try:
                self.probe = Probe(scheduler.block_aware_cache, self.diag_history)
            except Exception:
                self.probe = None
            loop = asyncio.get_running_loop()
            drafter = await loop.run_in_executor(get_mlx_executor(), load_vlm_mtp_drafter, str(self.args.draft))
            if drafter is None:
                raise RuntimeError("Local Gemma assistant did not load")
            backend.set_vlm_mtp_drafter(drafter)
        except BaseException:
            try:
                await backend.stop()
            finally:
                self._close_integrity()
            raise
        try:
            self.terminal_observer = TerminalObserver(backend._engine, scheduler.tokenizer)
        except Exception:
            self.terminal_observer = None
        self.backend = backend
        return True

    def _watch_input(self, scheduler):
        # The text engine admits one request at a time. Keep these IDs only
        # during its admission. Never attach them to metrics or exceptions.
        def validate(request):
            expected = self._expected_ids
            ids = request.prompt_token_ids
            added = request.requeued_output_tokens
            if (not expected or type(added) is not int or added < 0
                    or not isinstance(ids, list) or len(ids) != len(expected) + added
                    or tuple(ids[:len(expected)]) != expected
                    or (added and ids[len(expected):] != request.output_token_ids)):
                request.skip_cache_store = True
                raise RuntimeError("Gemma input does not match admission")

        prepare = scheduler._prepare_prefix_cache_for_request
        def admitted(request):
            validate(request)
            return prepare(request)

        def checked(start):
            def run(request, tokens, existing_cache, *args, **kwargs):
                validate(request)
                k = request.cached_tokens
                if (type(k) is not int or not 0 <= k < len(request.prompt_token_ids)
                        or tokens != request.prompt_token_ids[k:]
                        or existing_cache is not request.prompt_cache
                        or (not k and existing_cache is not None)
                        or (k and (not existing_cache or len(existing_cache) != 60
                                   or any(c.offset != k for c in existing_cache)))):
                    request.skip_cache_store = True
                    raise RuntimeError("Gemma input changed before prefill")
                return start(request, tokens, existing_cache, *args, **kwargs)
            return run
        scheduler._prepare_prefix_cache_for_request = admitted
        scheduler._begin_prefill = checked(scheduler._begin_prefill)
        scheduler._do_external_prefill = checked(scheduler._do_external_prefill)

    def _watch_restarts(self, scheduler):
        # One engine, one admitted request. If decoding is rewound, queued
        # deltas may already be on the wire. A new attempt must not silently
        # append a second response to them. A pre-output retry remains local.
        event = self._restart_after_output
        def monitor(reset):
            def restart(request):
                request._kv_retry_serial = getattr(request, "_kv_retry_serial", 0) + 1
                if request.output_token_ids or request.output_text:
                    event.set()
                return reset(request)
            return restart
        scheduler._reset_request_for_reprefill = monitor(scheduler._reset_request_for_reprefill)
        scheduler._requeue_prefill_retry = monitor(scheduler._requeue_prefill_retry)

    def _close_integrity(self):
        if self.ssd_integrity is not None:
            self.ssd_integrity.close()
            self.ssd_integrity = None

    def _install_write_gate(self, manager):
        from .ssd_integrity import HEADER_ALLOWANCE
        integrity = self.ssd_integrity
        store = manager._enqueue_ssd_write
        persist = manager._persist_gemma4_reuse

        def persist_with_checkpoint(chain):
            try:
                budget = self.budget.snapshot()
                free = budget["limit_bytes_per_hour"] - budget["reserved_bytes_last_hour"]
                prefix, limited = usable_prefix(manager, chain, free, overhead=HEADER_ALLOWANCE)
                if limited:
                    self.budget.record_limited_promotion()
            except sqlite3.Error:
                return
            if prefix:
                persist(prefix)

        def write(block_hash, entry, *, blocking=False, confirmed_reuse=False):
            if not confirmed_reuse:
                return False
            size = entry["block_metadata"].file_size + HEADER_ALLOWANCE
            try:
                admitted = self.budget.reserve(size)
            except sqlite3.Error:
                return False
            return admitted and integrity.write(store, block_hash, entry, blocking)

        manager._enqueue_ssd_write = write
        manager._persist_gemma4_reuse = persist_with_checkpoint

    @asynccontextmanager
    async def admit(self):
        if self.waiting + self.active >= self.args.queue + 1:
            raise Busy("The local generation queue is full.")
        entered = time.perf_counter()
        self.waiting += 1
        try:
            await self.slot.acquire()
        finally:
            self.waiting -= 1
        self.active = 1
        admitted = Admission(entered, time.perf_counter())
        try:
            yield admitted
        finally:
            self.last_activity = time.monotonic()
            self._expected_ids = None
            self.active = 0
            self.slot.release()
            # Parsing and final stream flush happen after the last model step.
            if admitted.metrics is None and admitted.tool_counts.get("transport_interrupted"):
                admitted.metrics = {"at": int(time.time()), "input_verified": 0,
                                    "engine_finished": 0, "output_tokens": 0}
            if admitted.metrics is not None:
                row = admitted.metrics
                row.update(admitted.tool_counts)
                finalize_completion(row)
                row["empty_think_blocks_removed"] = admitted.output_filter.removed if admitted.output_filter else 0
                try:
                    finish_counts(row)
                except Exception:
                    row["loop_merge_error"] = 1
                self.last = row
                try:
                    with (self.args.data / "metrics.jsonl").open("a", encoding="utf-8") as out:
                        out.write(json.dumps(row, allow_nan=False) + "\n")
                except OSError:
                    pass

    async def preflight(self, messages, tools, controls, *, input_roles, received=None):
        backend = self.backend
        opts = controls["chat_template_kwargs"]
        loop = asyncio.get_running_loop()

        diag = {"client_stream": int(bool(getattr(received, "stream", False)))}
        def count_prompt(history):
            # Count the same rendered prompt that stream_chat passes to generation.
            prompt, *_ = backend._process_chat_messages(history, tools, {"chat_template_kwargs": opts})
            ids = backend.tokenizer.encode(prompt) if isinstance(prompt, str) else prompt
            if history is messages and len(ids) < self.args.context:
                self._expected_ids = tuple(ids)
            if history is messages and received is not None and len(ids) < self.args.context:
                try:
                    diag.update(self.probe.begin(received.messages, messages, received.tools,
                                                 tools, ids, backend._processor.tokenizer))
                except Exception:
                    diag["diag_error"] = 1
            return len(ids)

        def measure():
            policy = getattr(self, "elastic", None)
            if policy is not None:
                diag.update(policy.adjust(backend._engine.engine.scheduler._memory_hard_limit_bytes))
            count = count_prompt(messages)
            if count >= self.args.context:
                return count, 0
            if not any(message["role"] == "system" and message["content"] for message in messages):
                return count, 0
            # Keep role boundaries and tool declarations. Measure the contribution
            # of the system text without storing either rendered prompt.
            blank = [{**message, "content": ""} if message["role"] == "system" else dict(message)
                     for message in messages]
            return count, max(0, count - count_prompt(blank))

        count, system_tokens = await loop.run_in_executor(backend._engine._mlx_executor, measure)
        remaining = self.args.context - count
        if remaining <= 0:
            if hasattr(self, "context_rejections"):
                self.context_rejections += 1
            raise ContextLimit("The input leaves no room for output in the context budget.")
        diag["requested_output_tokens"] = controls["max_tokens"]
        controls["max_tokens"] = min(controls["max_tokens"], remaining)
        guard = getattr(self, "pressure", None)
        if guard is not None:
            diag.update(guard.prepare(count, controls["max_tokens"], controls))
        await backend.preflight_chat(messages, tools=tools, chat_template_kwargs=opts)
        positions = [index for index, role in enumerate(input_roles, start=1) if role == "system"]
        return {**diag, "prompt_tokens": count, "role_counts": dict(Counter(input_roles)),
                "system_message_count": len(positions), "system_message_positions": positions,
                "system_prompt_tokens": system_tokens}

    async def steps(self, messages, tools, controls, admitted, prompt_metrics, *, loaded_for_request):
        self._restart_after_output.clear()
        def check_restart():
            if prompt_metrics.get("client_stream") and self._restart_after_output.is_set():
                admitted.tool_counts["interrupted_stream"] = 1
                raise RuntimeError("Cannot splice a restarted generation into an active stream")

        self.events.reset()
        from . import draft_gqa
        draft_gqa.reset()
        # Only a numeric snapshot is exposed to the local health endpoint.
        try:
            groups = GroupProbe()
        except Exception:
            groups = None
            admitted.tool_counts['group_stream_error'] = 1
        observer = getattr(self, "terminal_observer", None)
        if observer is not None:
            observer.sink = admitted.tool_counts
        else:
            admitted.tool_counts['loop_unavailable'] = 1
        if self.exact_replay is not None:
            self.exact_replay.reset()
        entered, dequeued = admitted.entered, admitted.dequeued
        start = time.perf_counter()
        first = last = None
        final = None
        before = process_written_bytes()
        if self.kv_guard is not None:
            self.kv_guard.reset()
        guard = self.pressure
        contract = self.input_contract
        if contract is not None:
            contract.begin(self._expected_ids)
        watcher = asyncio.create_task(guard.watch(self.backend)) if guard else None
        try:
            async with aclosing(self.backend.stream_chat(messages, tools=tools, **controls)) as stream:
                async for item in stream:
                    check_restart()
                    if guard and (guard.stopped or getattr(item,"finish_reason",None)=="error"):
                        raise MemoryStop() if guard.stopped else RuntimeError("Inference failed")
                    if contract is not None and contract.snapshot()["input_verified"] != 1:
                        raise RuntimeError("Gemma input could not be verified")
                    final = item
                    if item.completion_tokens:
                        generated = item.first_token_at or item.generated_at or time.perf_counter()
                        first = generated if first is None else first
                        last = item.generated_until or generated
                    if groups is not None:
                        try:
                            groups.feed(getattr(item, "new_text", None))
                            self.live_repetition = groups.snapshot(item.completion_tokens)
                        except Exception:
                            groups = None
                            self.live_repetition = None
                            admitted.tool_counts['group_stream_error'] = 1
                    yield item
                check_restart()
                if guard and guard.stopped:
                    raise MemoryStop()
        except Exception as exc:
            if guard and guard.stopped:
                raise MemoryStop() from exc
            raise
        finally:
            if contract is not None:
                prompt_metrics.update(contract.snapshot())
                contract.end()
            if observer is not None:
                observer.sink = None
            self.live_repetition = None
            if groups is not None:
                try:
                    groups.finish()
                    admitted.tool_counts.update(groups.numbers(stream=True))
                except Exception:
                    admitted.tool_counts['group_stream_error'] = 1
                groups = None
            if watcher:
                watcher.cancel()
                try:
                    await asyncio.gather(watcher, return_exceptions=True)
                except asyncio.CancelledError:
                    # Under a cancelled ASGI scope this await can be cancelled
                    # again. Preserve the actual partial count and let the
                    # cancellation propagate. No further await or KV work.
                    admitted.metrics = {**prompt_metrics, "at": int(time.time()),
                        "output_tokens": final.completion_tokens if final else 0,
                        "engine_finished": int(bool(final and final.finished)), "completed": False,
                        "cleanup_cancelled": 1, **self.events.read()}
                    raise
                guard.level()
                prompt_metrics.update(guard.stats())
            end = time.perf_counter()
            after = process_written_bytes()
            count = final.completion_tokens if final else 0
            duration = last - first if last is not None and first is not None else 0
            row = {**prompt_metrics, "at": int(time.time()),
                   "prompt_tokens": final.prompt_tokens if final else prompt_metrics["prompt_tokens"],
                   "cached_tokens": final.cached_tokens if final else 0, "output_tokens": count,
                   "queue_seconds": round(dequeued - entered, 3),
                   "prepare_seconds": round(start - dequeued, 3),
                   "first_token_seconds": round(max(0, first - entered), 3) if first is not None else None,
                   "end_to_end_seconds": round(end - entered, 3),
                   "generation_tokens_per_second": round((count - 1) / duration, 2) if count > 1 and duration > 0 else None,
                   "process_write_bytes_during_request": after - before if before is not None and after is not None else None,
                   "loaded_for_request": loaded_for_request,
                   "engine_finished": int(bool(final and final.finished)), "completed": False,
                   "draft_gqa_calls": draft_gqa.counts["fast"],
                   "draft_gqa_fallbacks": draft_gqa.counts["fallback"],
                   **self.events.read()}
            if self.probe is not None:
                try:
                    self.probe.finish(row)
                except Exception:
                    row["diag_error"] = 1
            if self.elastic is not None:
                row.update(self.elastic.snapshot())
            if self.kv_guard is not None:
                row.update(self.kv_guard.snapshot())
            if self.ssd_integrity is not None:
                row.update(self.ssd_integrity.snapshot())
            if self.exact_replay is not None:
                row.update(self.exact_replay.snapshot())
            if getattr(self,"meta_snapshot",None):
                row.update(self.meta_snapshot())
            admitted.metrics = row

    async def close(self):
        self.meta_snapshot = None
        if self.backend is not None:
            if self.terminal_observer is not None:
                try:
                    self.terminal_observer.detach(self.backend._engine)
                except Exception:
                    pass
                self.terminal_observer = None
            await self.backend.stop()
            self._close_integrity()
            self.backend = None
            self.input_contract = None
            self.pressure = None
            self.elastic = None
            self.probe = None
            if self.exact_replay is not None:
                self.exact_replay.clear()
                self.exact_replay = None

    def idle_unload_due(self):
        limit = self.args.idle_unload_seconds
        if not limit or self.backend is None or self.active or self.waiting:
            return False
        idle = time.monotonic() - self.last_activity
        if idle >= limit:
            return True
        if idle < 60:
            return False
        import psutil

        return psutil.virtual_memory().available < 20 * GIB

    async def unload_if_idle(self):
        if self.slot.locked():
            return
        if self.elastic is not None and self.elastic.budget.max_bytes > self.elastic.base:
            async with self.slot:
                if self.backend is not None and self.elastic is not None:
                    engine = self.backend._engine
                    policy = self.elastic
                    limit = engine.engine.scheduler._memory_hard_limit_bytes
                    await asyncio.get_running_loop().run_in_executor(
                        engine._mlx_executor, lambda: policy.adjust(limit, grow=False))
        if not self.idle_unload_due():
            return
        async with self.slot:
            if not self.idle_unload_due():
                return
            self.unloading = True
            try:
                await self.close()
                self.idle_unloads += 1
            except Exception as error:
                self.last_error = {"stage": "idle_unload", "kind": type(error).__name__}
            finally:
                self.unloading = False

    async def watch_idle(self, stop):
        limit = self.args.idle_unload_seconds
        if not limit:
            return
        interval = min(5, max(0.25, limit / 4))
        while not stop.is_set():
            try:
                await asyncio.wait_for(stop.wait(), timeout=interval)
            except TimeoutError:
                await self.unload_if_idle()

    def status(self):
        cache = None
        if self.backend is not None and not self.unloading:
            c = self.backend._engine.engine.scheduler.paged_ssd_cache_manager.get_stats()
            cache = {name: getattr(c, name) for name in ("hot_cache_size_bytes", "hot_cache_hits",
                     "saves_persisted", "total_size_bytes", "ssd_write_drops", "errors")}
        if cache is not None and self.elastic is not None:
            cache.update(self.elastic.snapshot())
        if cache is not None and self.pressure is not None:
            cache.update(self.pressure.stats())
        if cache is not None and self.ssd_integrity is not None:
            cache.update(self.ssd_integrity.snapshot())
        return {"metadata_recycle": 1, "draft_gqa_version": 1, "owned_stage": 3, "completion_version": 2, "context_rejections": self.context_rejections, "model": MODEL_ID, "loaded": self.backend is not None, "active": self.active,
                "waiting": self.waiting, "kv": cache, "write_budget": self.budget.snapshot(),
                "unloading": self.unloading, "idle_unloads": self.idle_unloads,
                "idle_unload_seconds": self.args.idle_unload_seconds,
                "current_repetition": self.live_repetition,
                "process_written_bytes": process_written_bytes(), "last": self.last, "last_error": self.last_error}
