"""Local settings.

Defaults below use the official Gemma 4 31B instruction model (MLX 8-bit
conversion) and its assistant drafter. Override them in ``engine.json`` next to
``bootstrap.py`` (not tracked by Git) or with environment variables:

    GEMMA4_MODEL         Hugging Face repo id or local directory of the model
    GEMMA4_DRAFT         Hugging Face repo id or local directory of the drafter
    GEMMA4_API_KEY_FILE  file holding the bearer token clients must send
    GEMMA4_PORT          TCP port (listen addresses come from listen.json)

Repo ids are read from the local Hugging Face cache only; the engine never
downloads anything.
"""

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DEFAULTS = {
    "model": "mlx-community/gemma-4-31b-it-8bit",
    "draft": "mlx-community/gemma-4-31B-it-assistant-bf16",
    "api_key_file": "~/.config/gemma4-mac-engine/api-key",
    "port": 8801,
}
_ENV = {
    "model": "GEMMA4_MODEL",
    "draft": "GEMMA4_DRAFT",
    "api_key_file": "GEMMA4_API_KEY_FILE",
    "port": "GEMMA4_PORT",
}


def load(root=ROOT):
    settings = dict(DEFAULTS)
    path = root / "engine.json"
    if path.is_file():
        configured = json.loads(path.read_text())
        unknown = set(configured) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"Unknown keys in engine.json: {sorted(unknown)}")
        settings.update(configured)
    for key, name in _ENV.items():
        if os.environ.get(name):
            settings[key] = os.environ[name]
    port = int(settings["port"])
    if not 1024 <= port <= 65535:
        raise ValueError("Use a port between 1024 and 65535.")
    settings["port"] = port
    return settings


def _is_path(ref):
    return ref.startswith(("/", "~", "."))


def model_name(ref):
    """Name used in API responses and runtime checks, e.g. org--model."""
    return Path(ref).expanduser().name if _is_path(ref) else ref.replace("/", "--")


def checkpoint_dir(ref):
    """Resolve a repo id through the local Hugging Face cache, or a local path."""
    if _is_path(ref):
        return Path(ref).expanduser()
    hub_home = os.environ.get("HF_HUB_CACHE") or Path(
        os.environ.get("HF_HOME") or Path.home() / ".cache/huggingface") / "hub"
    repo = Path(hub_home) / ("models--" + ref.replace("/", "--"))
    head = repo / "refs/main"
    return repo / "snapshots" / head.read_text().strip() if head.is_file() else repo


SETTINGS = load()
MODEL_ID = model_name(SETTINGS["model"])
