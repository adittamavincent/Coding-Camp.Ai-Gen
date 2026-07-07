from __future__ import annotations

import json
import os
import platform
import random
from pathlib import Path
from typing import Any

import numpy as np


def set_seed(seed: int = 3407) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def get_device_info() -> dict[str, Any]:
    info = {
        "platform": platform.platform(),
        "python_env": os.getenv("VIRTUAL_ENV", "system"),
    }
    try:
        import torch

        info["cuda_available"] = torch.cuda.is_available()
        info["cuda_device_count"] = torch.cuda.device_count()
        if torch.cuda.is_available():
            info["cuda_name"] = torch.cuda.get_device_name(0)
            major, minor = torch.cuda.get_device_capability(0)
            info["cuda_capability"] = f"{major}.{minor}"
            info["bf16_supported"] = major >= 8 and torch.cuda.is_bf16_supported()
    except Exception as exc:
        info["torch_error"] = str(exc)
    return info


def safe_json_print(payload: Any) -> None:
    print(json.dumps(payload, ensure_ascii=True, indent=2, default=str))


def ensure_directory(path: str | Path) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory
