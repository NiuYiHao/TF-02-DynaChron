import os
import random
from pathlib import Path
from typing import Any
import numpy as np
import yaml


def get_project_root() -> Path:
    """自动定位项目根目录，彻底杜绝绝对路径报错"""
    return Path(__file__).resolve().parents[2]


def seed_everything(seed: int = 42) -> None:
    """固定所有常见库的随机种子，确保结果 100% 可复现"""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
    except ImportError:
        pass


def load_config(config_path: str | Path = "configs/default.yaml") -> dict[str, Any]:
    """读取 YAML 配置文件，统一管理路径、随机种子与模型超参数"""
    path = Path(config_path)
    if not path.is_absolute():
        path = get_project_root() / path
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}
