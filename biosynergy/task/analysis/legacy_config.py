"""Read the flat archived YAML format used by optional analysis commands.

The model, data loader and trainer remain biosynergy implementations.
This helper only preserves the former top-level default overlay convention.
"""
from __future__ import annotations

from pathlib import Path

from biosynergy.utils.config import load_yaml


class Config:
    def __init__(self, config_file_path, default_config_file_path=None, verbose=False):
        self.config_file_path = Path(config_file_path)
        self.default_config_file_path = default_config_file_path
        self.verbose = verbose

    def parse(self):
        self.config = load_yaml(self.config_file_path)
        if self.default_config_file_path is not None:
            default = Path(self.default_config_file_path)
            if default.is_file():
                for key, value in load_yaml(default).items():
                    if self.config.get(key) is None:
                        self.config[key] = value
        return self.config

    def save_config(self):
        import yaml
        self.config_file_path.write_text(yaml.safe_dump(self.config, sort_keys=False))
