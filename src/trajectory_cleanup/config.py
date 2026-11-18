"""Configuration loading and validation."""

import json
from copy import deepcopy
from pathlib import Path


class ProjectConfig:
    def __init__(self, values):
        self.values = deepcopy(values)
        self.root = Path(self.values["paths"]["project_root"]).expanduser()

    @classmethod
    def load(cls, path, overrides=()):
        with Path(path).open(encoding="utf-8-sig") as stream:
            values = json.load(stream)
        for item in overrides:
            key, sep, raw = item.partition("=")
            if not sep:
                raise ValueError(f"Override must be section.name=JSON_VALUE: {item}")
            parts = key.split(".")
            section = values
            for part in parts[:-1]:
                section = section[part]
            if parts[-1] not in section:
                raise KeyError(f"Unknown config key: {key}")
            section[parts[-1]] = json.loads(raw)
        return cls(values)

    def path(self, name):
        value = self.values["paths"][name]
        if not value:
            raise ValueError(f"paths.{name} must be specified")
        path = Path(value).expanduser()
        return path if path.is_absolute() else self.root / path
