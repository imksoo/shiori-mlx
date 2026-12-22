"""Build the pinned runtime in .runtime/ (Python 3.11 on Apple Silicon).

1. Install the exact package set in requirements.lock with --no-deps.
2. Apply runtime_overlay/: patches to oMLX 0.8.4 and the added Gemma 4 modules.
3. Write the configured model name into the overlay and record file hashes.

Run it again after changing the model in engine.json (remove .runtime first).
"""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
OVERLAY = ROOT / "runtime_overlay"
PLACEHOLDER = "@GEMMA4_MODEL_NAME@"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def patched_files():
    names = []
    for patch in sorted((OVERLAY / "patches").glob("*.patch")):
        for line in patch.read_text().splitlines():
            if line.startswith("+++ b/"):
                names.append(Path(line[len("+++ b/"):].split("\t")[0]))
    return names


def apply_overlay(packages, model_name):
    """Patch oMLX in `packages` and add the overlay modules. Returns touched paths."""
    if not model_name or any(c in model_name for c in "\"'\\\n"):
        raise SystemExit("Unsupported model name.")
    for patch in sorted((OVERLAY / "patches").glob("*.patch")):
        subprocess.run(["patch", "-s", "-p1", "-d", str(packages), "-i", str(patch)], check=True)
    touched = patched_files()
    for source in sorted((OVERLAY / "files").rglob("*.py")):
        relative = source.relative_to(OVERLAY / "files")
        target = packages / relative
        if target.exists():
            raise SystemExit(f"{relative} already exists in the installed packages.")
        shutil.copyfile(source, target)
        touched.append(relative)
    for relative in touched:
        path = packages / relative
        text = path.read_text(encoding="utf-8").replace(PLACEHOLDER, model_name)
        compile(text, str(path), "exec")
        path.write_text(text, encoding="utf-8")
        for bytecode in (path.parent / "__pycache__").glob(f"{path.stem}.*.pyc"):
            bytecode.unlink()
    return touched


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
        touched = apply_overlay(packages, MODEL_ID)
        shutil.copyfile(ROOT / "third_party/omlx/LICENSE", stage / "LICENSE-oMLX")
        manifest = {"upstream": "oMLX 0.8.4 + runtime_overlay", "python": "3.11",
                    "model_name": MODEL_ID,
                    "installed": {str(path): digest(packages / path) for path in touched}}
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        stage.rename(destination)
    print(f"Runtime ready in {destination} for {MODEL_ID}.")


if __name__ == "__main__":
    main()
