# Shiori 栞

**Pick up where you left off.**

Shiori is a single-model, OpenAI-compatible inference server for
**Gemma 4 31B** on Apple Silicon, built for long contexts and local-first AI.
It is built on [MLX](https://github.com/ml-explore/mlx),
[MLX-VLM](https://github.com/Blaizzy/mlx-vlm) and parts of
[oMLX](https://github.com/jundot/omlx).

It was built for long, repeated agent sessions (large documents, edit history,
many tool calls) on one Mac, and favours, in this order: correct tool calls,
a stable machine, low SSD wear, then speed.

## What it does

- **MTP speculative decoding** with the Gemma 4 assistant drafter (draft width 16).
- **KV reuse across requests** (the bookmark): prefixes are kept in RAM and
  on SSD (with a disk budget and write-rate ledger), so a long session resumes
  where it left off instead of reading everything again.
- **Tool-call checks**: tool calls are parsed and validated against the
  request's JSON schemas; malformed, duplicated or out-of-order calls trigger a
  bounded retry instead of reaching the client. (The retry instruction sent to
  the model is written in Japanese.)
- **Output guards**: repetition detection, incomplete UTF-8 is never emitted.
- **Resource limits**: one generation at a time, HTTP 429 when 4 requests are
  pending, model unloaded after 900 s idle.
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
