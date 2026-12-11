from __future__ import annotations

import os
import random
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

import numpy as np
import yaml

if TYPE_CHECKING:
    from collections.abc import Iterator


@contextmanager
def staged_output(path: Path) -> Iterator[Path]:
    """Publish a completed stage file with a same-filesystem rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / path.name
        yield staged
        staged.replace(path)


def get_project_root() -> Path:
    """Locate the project root for scripts run from a source checkout."""
    return Path(__file__).resolve().parents[2]


def seed_everything(seed: int = 42) -> None:
    """Seed the random generators used by the pipeline."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)  # noqa: NPY002 - retained for callers of the global RNG
    try:
        # pylint: disable-next=import-outside-toplevel
        import torch  # noqa: PLC0415 - optional reconstruction dependency

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
    except ImportError:
        pass


def load_config(config_path: str | Path = "configs/default.yaml") -> dict[str, Any]:
    """Read a run configuration relative to the project or from an absolute path."""
    path = Path(config_path)
    if not path.is_absolute():
        path = get_project_root() / path
    with path.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict) or any(not isinstance(key, str) for key in cfg):
        msg = f"Expected named configuration sections in {path}"
        raise ValueError(msg)
    return cfg


def save_npz(path: Path, **arrays: Any) -> None:
    """Publish a complete NPZ atomically on the same filesystem."""
    with staged_output(path) as tmp:
        np.savez_compressed(tmp, **arrays)
