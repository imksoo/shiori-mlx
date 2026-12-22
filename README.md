# Shiori 栞

**Pick up where you left off.**

English | [日本語](README.ja.md)

Shiori is a single-model, OpenAI-compatible inference server for
**Gemma 4 31B** on Apple Silicon, built for long contexts and local-first AI.
It is built on [MLX](https://github.com/ml-explore/mlx),
[MLX-VLM](https://github.com/Blaizzy/mlx-vlm) and parts of
[oMLX](https://github.com/jundot/omlx).

It was built for long, repeated agent sessions (large documents, edit history,
many tool calls) on one Mac, and favours, in this order: correct results,
a stable machine, low SSD wear, then speed.

## Why a dedicated engine

Shiori started as a writing setup: an agent harness drives Gemma 4 31B (8-bit)
on one 128 GB Mac to write and revise long Japanese fiction. Every request
re-sends the manuscript, notes and edit history, so prompts are 20k–130k
tokens, and one session makes hundreds of requests with dozens of tool calls.

The first version ran on oMLX, a general multi-model server. It worked, and we
tuned it for weeks (speculative decoding, Metal limits, KV save and restore),
but this workload kept hitting the same walls:

- **The SSD was being worn out.** As first configured, the inference process
  wrote **1.49 TB in about two hours** (120 completed requests, about
  12 GB each), because the KV cache of every long prompt went to disk.
- **KV reuse was not trustworthy.** We reproduced the tail of a prompt being
  fed twice after speculative decoding, and saw requests whose shared prefix
  could not be restored at all. When a prefix is only partly reused, the rest
  must be recomputed exactly once, with no gap and no overlap; in our
  oMLX-based service we could not prove that it was.
- **Long prompts were mostly waiting.** On comparable requests the median
  time to the first token was 137 s, most of it in the queue, and only 48% of
  the input was served from cache.

The KV cache is the heart of this workload, and it lived inside a general
cache manager we could not fully reason about. So we stopped patching around
it and wrote a single-model engine that owns its KV state end to end.

## How it was rebuilt

- **One model, one KV owner.** The engine drives MLX-VLM directly and keeps its
  own KV snapshots in 1,024-token blocks. A cached prefix is reused only when
  the token sequence matches exactly; the remainder is recomputed once, and
  every request records `prompt = reused + computed`.
- **Prefer recomputation over a doubtful cache.** Snapshots are checked for
  60-layer geometry, dtype, position, length and checksum before use. Files
  from another model, drafter, MLX version or engine revision are never reused,
  and are the first to go when space runs out.
- **SSD as a budget, not a dump.** RAM holds the working set (16 GiB). Only
  prefixes that were actually reused are promoted to SSD, nearby duplicates are
  skipped, and a ledger enforces 64 GiB of space, 20 GiB per hour and 96 GiB
  per 24 hours of writes. SHA-256 and the write overlap; the response waits for
  `fsync` and atomic replace.
- **Fast decoding without the generic path.** MTP speculative decoding with the
  official Gemma 4 assistant drafter; the verify width grows from 4 to 16 while
  drafts keep being accepted, with GQA and attention kernels specialised for
  this model ([details](runtime_overlay/README.md)).
- **Tool calls that can be trusted.** Stop tokens come from the model config;
  calls are parsed and validated against the request's JSON schemas;
  malformed, duplicated or out-of-order calls, repetition loops and incomplete
  UTF-8 trigger a bounded retry instead of reaching the client. (The retry
  instruction sent to the model is written in Japanese.)
- **Built to keep the Mac alive.** One generation at a time, a bounded queue
  (HTTP 429), memory floors before loading, and the model is unloaded after
  15 minutes idle.

## Results

From the per-request numbers the server logs (no prompt or output text),
on one M5 Max (128 GB). "Comparable" means a successful request with 40k–70k
input tokens, 3k–5k output tokens and one tool call. oMLX: the 24 hours before
the switch, already tuned. Shiori: v3.9, 2026-12-20 to 12-22.

| Comparable requests (median) | oMLX (30) | Shiori (67) |
|---|---:|---:|
| Input / output tokens | 56,103 / 4,350 | 53,563 / 4,133 |
| Input served from cache | 48.3% | **91.1%** |
| Time to first token | 136.7 s | **3.9 s** |
| Request finished (incl. queue) | 234.0 s | **110.2 s** |
| Generation speed | **42.3 tok/s** | 40.1 tok/s |

| All requests | oMLX | Shiori |
|---|---:|---:|
| Period | 24 h, 584 requests | 66 h, 1,635 requests |
| Completed | **99.3%** | 98.6% |
| SSD writes by the process | 60.3 GiB (106 MiB/request) | 153.2 GiB (**96 MiB/request**) |
| SSD writes per hour | 2.68 GiB | **2.32 GiB**, hard-capped at 20 GiB |

- The large SSD saving came from the KV design (RAM first, save only what is
  reused). It was first tried as patches on oMLX on 2026-12-12, which took
  writes from 1.49 TB in two hours down to the oMLX column above. Shiori keeps
  that level with hard caps, and serves almost twice as much of each prompt
  from cache.
- Generation speed is about the same as tuned oMLX. The first rebuilt
  versions (narrow MTP verify width) ran at 18 tok/s; adaptive width and the
  specialised kernels brought it back.
- These are real working sessions, not a benchmark: the two periods have
  different prompts and different load, and the numbers are medians from one
  machine.

## Features

- OpenAI-compatible chat completions, streaming and non-streaming, with tools.
- MTP speculative decoding (verify width 4 → 16).
- KV reuse across requests in RAM and on SSD, with a write-rate ledger.
- Tool-call validation, repetition guard, UTF-8 safe streaming.
- One generation at a time, HTTP 429 when 4 requests are pending, model
  unloaded after 900 s idle.
- Context up to 131,072 tokens; `max_tokens` defaults to 8,192 (max 65,536).

## Requirements

- Apple Silicon Mac with **128 GB** unified memory. The server refuses to load
  the model with less than 78 GiB available and caps MLX at 60 GiB.
- Python **3.11** (e.g. `brew install python@3.11`), Xcode command line tools
  (`git`, `patch`, a C compiler for one package).
- About 40 GB of disk for the model and drafter, plus the SSD cache budget.

## Setup

1. Download the model and the drafter into the Hugging Face cache:

   ```sh
   hf download mlx-community/gemma-4-31b-it-8bit
   hf download mlx-community/gemma-4-31B-it-assistant-bf16
   ```

2. Create an API key file (clients send it as a Bearer token):

   ```sh
   mkdir -p ~/.config/shiori-mlx
   openssl rand -hex 32 > ~/.config/shiori-mlx/api-key
   chmod 600 ~/.config/shiori-mlx/api-key
   ```

3. Build the pinned runtime (installs `requirements.lock` into `.runtime/` and
   applies `runtime_overlay/`):

   ```sh
   python3.11 setup_runtime.py
   ```

4. Check, then serve:

   ```sh
   ./run check
   ./run serve
   ```

The server listens on `127.0.0.1:8801` by default. To listen on other IPv4
addresses, copy `listen.example.json` to `listen.json` and list them.

## Configuration

Copy `engine.example.json` to `engine.json`, or set environment variables:

| Key | Variable | Default |
|---|---|---|
| `model` | `GEMMA4_MODEL` | `mlx-community/gemma-4-31b-it-8bit` |
| `draft` | `GEMMA4_DRAFT` | `mlx-community/gemma-4-31B-it-assistant-bf16` |
| `api_key_file` | `GEMMA4_API_KEY_FILE` | `~/.config/shiori-mlx/api-key` |
| `port` | `GEMMA4_PORT` | `8801` |

`model` and `draft` take a Hugging Face repo id (read from the local cache;
nothing is downloaded at run time) or a local directory. The model must be a
Gemma 4 31B 8-bit MLX checkpoint (60 layers, 1,024-token sliding window), so
fine-tunes of the same architecture work too. After changing `model`, remove
`.runtime/` and run `setup_runtime.py` again.

## API

- `GET /health`
- `GET /v1/models` — lists `gemma4` and the configured model name
- `POST /v1/chat/completions` — streaming and non-streaming, tools,
  `temperature`, `top_p`, `top_k`, `min_p`, `seed`, `max_tokens`,
  repetition and presence/frequency penalties. Sampling defaults come from the
  model's `generation_config.json`.

```sh
curl http://127.0.0.1:8801/v1/chat/completions \
  -H "Authorization: Bearer $(cat ~/.config/shiori-mlx/api-key)" \
  -H "Content-Type: application/json" \
  -d '{"model": "gemma4", "messages": [{"role": "user", "content": "Hello"}]}'
```

## Layout

| Path | Contents |
|---|---|
| `server/` | Server entry point, engine, KV storage, tool-call protocol |
| `gemma_engine/` | Shared request model, validation, audits, settings |
| `runtime_overlay/` | Patches and modules applied to oMLX 0.8.4 ([details](runtime_overlay/README.md)) |
| `requirements.lock` | Exact package set of the tested runtime |

## Status

This is a personal project, run daily on one M5 Max (128 GB). It is shared as
is; there is no support or stability promise. Text-only: image input is not
supported.

## License

MIT, see [LICENSE](LICENSE). `runtime_overlay/` is Apache-2.0 as a modification
of oMLX. Gemma 4 model weights are not included; follow the license of the
checkpoint you use.
