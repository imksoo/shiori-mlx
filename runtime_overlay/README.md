# runtime_overlay

Changes applied by `setup_runtime.py` on top of [oMLX](https://github.com/jundot/omlx)
v0.8.4 (Apache License 2.0, see `../third_party/omlx/LICENSE`).

## patches/

| oMLX file | Change |
|---|---|
| `omlx/scheduler.py` | Grouped global-KV reservations for Gemma 4 prefill, SSD boundary snapshots that skip only intermediate rotating state, passive queue timing |
| `omlx/cache/paged_ssd_cache.py` | Confirmed Gemma 4 prefix reuse persisted off the inference path, parents written before children |
| `omlx/cache/prefix_cache.py` | Eviction that keeps the chain hash so a later Gemma 4 prefix store can backfill |
| `omlx/cache/boundary_snapshot_store.py` | Staged snapshot writes |

## files/ (new modules under `omlx/`)

| Module | Purpose |
|---|---|
| `cache/gemma4_kv_clone.py` | Reuse an exact staging payload through an APFS copy-on-write clone |
| `cache/gemma4_reuse_cache.py` | Bounded in-memory boundary snapshots and reuse hooks |
| `speculative/gemma4_kv640_v2.py` | Request-local K=V packing for short MTP verify forwards |
| `speculative/gemma4_kernel640_v2.py` | Metal attention kernel for multi-row queries at head_dim 512, adapted from MLX `sdpa_vector` (MIT, Apple Inc.; notice kept in the file) |
| `speculative/gemma4_prefill_v2.py` | Grouping of global KV reservations for prefill |
| `speculative/gemma4_verify_v1.py` | Single-request greedy verifier |
| `speculative/gemma4_observe_v2.py` | Passive counters; keeps no prompt, token values or text |

`@GEMMA4_MODEL_NAME@` is replaced with the configured model name at setup time,
so these code paths switch on only for the model the runtime was built for.

These files are modifications of, and additions to, oMLX and are licensed under
the Apache License 2.0. The original oMLX source is unchanged apart from what
the patches show.
