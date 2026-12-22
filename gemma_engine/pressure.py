"""Memory controls for one admitted text request. Never inspect the input."""
import asyncio
from dataclasses import dataclass
from . import GIB

PER_TOKEN = 81920
LOCAL_RING = 800 * 1024**2
RESERVE = 20 * GIB


@dataclass
class Tail:
    """One admitted request. No references to tensors or message data."""
    tokens: int
    limit: int
    position: int = 0
    staged: bool = False
    denied: bool = False
    used: int = 0
    free: int = 0


class MemoryStop(Exception):
    pass


def sample():
    import psutil
    from omlx.utils.proc_memory import get_phys_footprint
    vm = psutil.virtual_memory()
    return max(get_phys_footprint(), psutil.Process().memory_info().rss), vm.available


class Pressure:
    def __init__(self, read=sample):
        self.read = read
        self.skips = self.aborts = self.rejections = self.errors = 0
        self.tail_enabled = False
        self.stores = self.short_stores = self.last_stored = 0
        self.reset()

    def reset(self):
        self.peak = 0
        self.low = None
        self.stopped = False
        self.tail = None

    def _measure(self):
        try:
            used, free = self.read()
        except Exception:
            self.errors += 1
            return 1, 0, 0
        self.peak = max(self.peak, used)
        self.low = free if self.low is None else min(free, self.low)
        if used >= 96 * GIB or free < 12 * GIB:
            return 2, used, free
        if used >= 84 * GIB or free < 24 * GIB:
            return 1, used, free
        return 0, used, free

    def level(self):
        return self._measure()[0]

    def prepare(self, tokens, limit, controls):
        self.reset()
        level, used, free = self._measure()
        # Global K+V measured at 80 MiB per 1,024 tokens on this checkpoint.
        # Reserve local rings and temporary buffers separately.
        kv = (tokens + limit) * PER_TOKEN + LOCAL_RING
        room = min(96 * GIB - used, free)
        # Requested output is a ceiling. A large unused allowance may
        # suppress persistence, but is not a measured memory emergency.
        # The scheduler still checks the actual prompt and each input chunk.
        if level == 2:
            self.rejections += 1
            raise MemoryStop()
        client = bool(controls.get("skip_cache_store"))
        forecast = room < kv + RESERVE
        # Do not reserve a grid of snapshots on a marginal forecast. Even
        # for a full restore, budget all input + max output and one extra
        # ring below the measured store limits. Re-check at the actual tip.
        if (self.tail_enabled and forecast and not client and not level
                and room >= kv + 8 * GIB
                and used + kv + LOCAL_RING < 84 * GIB
                and free >= 24 * GIB + kv + LOCAL_RING):
            self.tail = Tail(tokens, limit)
        elif level or forecast:
            controls["skip_cache_store"] = True
        return {"memory_forecast_tight": int(room < kv + 8 * GIB),
                "memory_store_forecast": int(forecast),
                "memory_store_client_off": int(client),
                "memory_store_level": level,
                "memory_store_start_bytes": used,
                "memory_store_start_free_bytes": free,
                "memory_tail_only": int(self.tail is not None),
                "memory_skip_store": int(controls["skip_cache_store"]) if "skip_cache_store" in controls else 0,
                "output_budget_tokens": limit}

    def _install_tail(self, s):
        from .exact_replay import endpoint
        locate = s._resolve_generation_prompt_start
        capture = s._on_prefill_boundary_snapshot
        cleanup = s._cleanup_finished
        keep = s._abort_keeps_cache
        manager = s.paged_ssd_cache_manager
        confirm = manager.confirm_gemma4_reuse

        def promote(chain):
            # As in the previous forecast skip, do not promote any parent
            # blocks to disk on this admission. The new tip is RAM-only.
            if self.tail is None:
                return confirm(chain)

        def resolve(request):
            locate(request)
            plan = self.tail
            if plan is None or request.skip_cache_store:
                return
            request._memory_tail = plan
            plan.position = endpoint(request)
            if not plan.position or request.num_prompt_tokens != plan.tokens:
                plan.denied = True
                request.skip_cache_store = True

        def boundary(request_id, snapshot_cache, token_count, *, source="prefill", **kw):
            q = s.requests.get(request_id)
            plan = getattr(q, "_memory_tail", None)
            if plan is None:
                return capture(request_id, snapshot_cache, token_count, source=source, **kw)
            if (q.skip_cache_store or plan.staged or token_count != plan.position
                    or source not in ("prefill", "prefill_tail")):
                return
            # The pinned prefill has evaluated the whole layer stack here.
            # Only now count the materialized prefix as resident. Reserve a
            # full block of rounding, max output, one ring and the original
            # temporary buffer allowance. No intermediate rings are staged.
            level, plan.used, plan.free = self._measure()
            need = (plan.tokens - token_count + plan.limit + 1024) * PER_TOKEN + LOCAL_RING
            # The pinned KV640 path can expand nine global layers before
            # cleanup. Include its two workspace layers even if it stays
            # inactive. This comes out of the 20 GiB scratch reservation.
            export = 0
            if 8192 <= plan.tokens <= 65536 and plan.limit >= 128:
                export = (plan.tokens + plan.limit + 1024) * 11 * 8192
            if (level or plan is not self.tail or not 0 < (q.cached_tokens or 0) < token_count
                    or endpoint(q) != token_count
                    or min(96 * GIB - plan.used, plan.free) < need + RESERVE
                    or plan.used + need + export >= 84 * GIB
                    or plan.free < need + export + 24 * GIB):
                plan.denied = True
                q.skip_cache_store = True
                return
            capture(request_id, snapshot_cache, token_count, source=source, **kw)
            plan.staged = s._boundary_cache_snapshots.get(request_id, {}).get(token_count) is not None
            if not plan.staged:
                plan.denied = True
                q.skip_cache_store = True

        def finish(finished_ids):
            for rid in finished_ids:
                q = s.requests.get(rid)
                plan = getattr(q, "_memory_tail", None)
                if plan is None:
                    continue
                if (q.skip_cache_store or plan is not self.tail or not plan.staged
                        or endpoint(q) != plan.position or self.level()
                        or s._boundary_cache_snapshots.get(rid, {}).get(plan.position) is None):
                    plan.denied = True
                    q.skip_cache_store = True
            return cleanup(finished_ids)

        s._resolve_generation_prompt_start = resolve
        s._on_prefill_boundary_snapshot = boundary
        s._cleanup_finished = finish
        manager.confirm_gemma4_reuse = promote
        s._abort_keeps_cache = lambda request: (getattr(request, "_memory_tail", None) is None
                                                and keep(request))
        self.tail_enabled = True

    def install(self, scheduler):
        cache = scheduler.block_aware_cache
        store = cache.store_cache
        bypass = scheduler._bypass_hot_cache_under_pressure

        def guarded_store(*args, **kwargs):
            # A completed response can still be copying KV on the store worker.
            if self.level():
                self.skips += 1
                return None
            table = store(*args, **kwargs)
            # Completion can reach the following request. Keep worker totals
            # separate from the per-request preflight and staging decisions.
            tokens = args[1] if len(args) > 1 else kwargs.get("tokens")
            if tokens is not None:
                self.last_stored = getattr(table, "num_tokens", 0) or 0
                self.stores += 1
                self.short_stores += int(self.last_stored < len(tokens))
            return table

        def under_pressure():
            return bypass() or bool(self.level())

        manager = getattr(cache, "paged_ssd_cache", None)
        if manager is not None:
            save = manager.save_block

            def guarded_save(*args, **kwargs):
                # A long store can cross the pressure threshold mid-chain.
                # Only decline new blocks. Rewrites have already removed
                # their old entry and must be allowed to finish.
                if kwargs.get("replace_existing") is False and self.level():
                    self.skips += 1
                    return False
                return save(*args, **kwargs)

            manager.save_block = guarded_save
        cache.store_cache = guarded_store
        scheduler._bypass_hot_cache_under_pressure = under_pressure
        if getattr(scheduler, "_gemma4_input_guard", None):
            self._install_tail(scheduler)

    async def watch(self, backend):
        while True:
            await asyncio.sleep(.25)
            if self.level() == 2:
                # The API admission lock ensures only this request is running.
                n = await backend.abort_all_requests(reason="Memory safety limit reached.",
                                                     error_code="prefill_memory_aborted")
                if n:
                    self.aborts += 1
                    self.stopped = True
                    return

    def stats(self):
        plan = self.tail
        return dict(memory_peak_bytes=self.peak, memory_min_available_bytes=self.low,
                    memory_tail_position=plan.position if plan else 0,
                    memory_tail_staged=int(bool(plan and plan.staged)),
                    memory_tail_denied=int(bool(plan and plan.denied)),
                    memory_tail_used_bytes=plan.used if plan else 0,
                    memory_tail_free_bytes=plan.free if plan else 0,
                    memory_stores_total=self.stores, memory_short_stores_total=self.short_stores,
                    memory_last_stored_tokens=self.last_stored,
                    memory_aborted=int(self.stopped), memory_aborts_total=self.aborts,
                    memory_store_skips_total=self.skips, memory_rejects_total=self.rejections,
                    memory_sample_errors=self.errors)
