"""Build the pinned runtime in .runtime/ (Python 3.11 on Apple Silicon).

1. Install the exact package set in requirements.lock with --no-deps.
2. Record the hashes of the library files the engine depends on.

Run it again after changing the model in engine.json (remove .runtime first).
"""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
# Files of the tested runtime that the engine depends on; bootstrap.py refuses to
# start if they differ from what was installed.
PINNED = ("mlx_vlm/speculative/mtp.py", "mlx_vlm/models/cache.py",
          "mlx_vlm/models/gemma4/language.py")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args()
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise SystemExit("This runtime requires an Apple Silicon Mac.")
    if sys.version_info[:2] != (3, 11):
        raise SystemExit("Run this script with Python 3.11.")
    destination = ROOT / ".runtime"
    if destination.exists():
        raise SystemExit(".runtime already exists. Remove it to rebuild.")
    sys.path.insert(0, str(ROOT))
    from gemma_engine.settings import MODEL_ID

    with tempfile.TemporaryDirectory(prefix=".runtime-", dir=ROOT) as temporary:
        stage = Path(temporary) / "runtime"
        packages = stage / "site-packages"
        packages.mkdir(parents=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
                        "--no-deps", "--target", str(packages),
                        "-r", str(ROOT / "requirements.lock")], check=True)
        manifest = {"python": "3.11", "model_name": MODEL_ID,
                    "installed": {path: digest(packages / path) for path in PINNED}}
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        stage.rename(destination)
    print(f"Runtime ready in {destination} for {MODEL_ID}.")


if __name__ == "__main__":
    main()
