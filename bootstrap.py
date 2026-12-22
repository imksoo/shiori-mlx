"""Start only with the project's provisioned runtime."""

import hashlib
import json
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / ".runtime"


def stamp_errors():
    from datetime import datetime
    from threading import RLock
    stream = sys.stderr
    mode = "check" if sys.argv[1:2] == ["check"] else "serve" if sys.argv[1:] == ["serve"] else "cli"
    lock = RLock()

    class Stamped:
        start = True

        def __getattr__(self, name):
            return getattr(stream, name)

        def write(self, text):
            with lock:
                for line in text.splitlines(keepends=True):
                    if self.start:
                        now = datetime.now().astimezone().isoformat(timespec="milliseconds")
                        stream.write(f"{now} pid={os.getpid()} mode={mode} ")
                    stream.write(line)
                    self.start = line.endswith(("\n", "\r"))
            return len(text)

        def writelines(self, lines):
            for line in lines:
                self.write(line)

    sys.stderr = Stamped()
    if mode == "serve":
        print("bootstrap start", file=sys.stderr, flush=True)


def main():
    stamp_errors()
    packages = RUNTIME / "site-packages"
    try:
        manifest = json.loads((RUNTIME / "manifest.json").read_text())
        if sys.version_info[:2] != (3, 11) or not all(
            hashlib.sha256((packages / path).read_bytes()).hexdigest() == digest
            for path, digest in manifest["installed"].items()
        ):
            raise ValueError("Pinned runtime differs")
    except (OSError, ValueError, KeyError):
        raise SystemExit("Provision the pinned Python 3.11 runtime with setup_runtime.py.") from None
    sys.path[:0] = [str(ROOT), str(packages)]
    from gemma_engine.settings import MODEL_ID
    if manifest.get("model_name", MODEL_ID) != MODEL_ID:
        raise SystemExit("The runtime was built for another model. Remove .runtime and run setup_runtime.py.")
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
    if sys.argv[1:] not in (["serve"], ["check"]):
        raise SystemExit("usage: run {check|serve}")
    import runpy
    runpy.run_path(str(ROOT / "server/service.py"), run_name="__main__")


if __name__ == "__main__":
    main()
