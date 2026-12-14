import importlib.util
import json
import platform
from pathlib import Path

import pandas as pd
import yaml

from core.paths import CONFIG_DIR, PROJECT_ROOT


def load_config(path: str):
    """Load any config file by extension.
    path is relative to config/
    """
    
    full_path = CONFIG_DIR / path
    ext = full_path.suffix.lower()

    if ext == ".json":
        return json.loads(full_path.read_text(encoding="utf-8"))

    if ext == ".jsonl":
        return [json.loads(line) for line in full_path.read_text().splitlines()]

    if ext == ".csv":
        return pd.read_csv(full_path)

    if ext in [".yaml", ".yml"]:
        return yaml.safe_load(full_path.read_text())

    if ext == ".py":
        spec = importlib.util.spec_from_file_location("dynamic_config", full_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    raise ValueError(f"Unsupported config type: {ext}")


def load_runtime_config():
    os_name = platform.system().lower()
    return load("runtime", os_name)

def configured_path(paths, name):
    value = paths.get(name)
    if value:
        return PROJECT_ROOT / Path(value).expanduser()
    return None
