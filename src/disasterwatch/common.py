"""Seeds, JSON, process memory, and the project store path."""

from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import numpy as np

from .config import SEED


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def rss_bytes() -> int:
    import psutil

    return int(psutil.Process().memory_info().rss)


def peak_rss_bytes() -> int:
    """Return the process peak resident memory in bytes."""
    if os.name == "nt":
        import psutil

        return int(psutil.Process().memory_info().peak_wset)

    import resource

    # Linux and Colab report ru_maxrss in KiB.
    peak_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak_kb) * 1024


def path_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return int(path.stat().st_size)
    total = 0
    for file in path.rglob("*"):
        if file.is_file():
            total += file.stat().st_size
    return int(total)


class Stopwatch:
    def __init__(self) -> None:
        self.seconds = 0.0
        self._t0 = 0.0

    def __enter__(self) -> "Stopwatch":
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc: object) -> None:
        self.seconds = time.perf_counter() - self._t0


def resolve_store() -> Path:
    link = Path("/cursor/stores/self")
    if link.exists():
        return Path(os.path.realpath(link))
    stores = Path("/cursor/stores")
    cands = [p for p in stores.iterdir() if p.is_dir() and p.name not in {"user", "self"}]
    if len(cands) == 1:
        return cands[0]
    raise RuntimeError(f"Could not resolve the project store from {cands}")


def gpu_status() -> dict:
    status = {
        "cuda_available": False,
        "device_name": None,
        "vram": "not measured",
    }
    try:
        import torch

        status["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            status["device_name"] = torch.cuda.get_device_name(0)
            try:
                free_b, total_b = torch.cuda.mem_get_info()
                status["vram"] = {
                    "free_bytes": int(free_b),
                    "total_bytes": int(total_b),
                    "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                }
            except Exception as exc:  # pragma: no cover
                status["vram"] = f"not measured ({type(exc).__name__}: {exc})"
        else:
            status["vram"] = (
                "not measured (no CUDA device; nvidia-smi is not available and "
                "torch.cuda.is_available() is false)"
            )
    except Exception as exc:
        status["vram"] = f"not measured ({type(exc).__name__}: {exc})"
    return status
