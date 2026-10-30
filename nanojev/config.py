"""Run config: one YAML file per run. smoke, poc and full have the same keys and differ only in values."""

from pathlib import Path

import yaml


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def artifact_dir(cfg, *parts):
    path = Path(cfg["paths"]["root"]).joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def results_dir(cfg):
    path = Path(cfg["paths"]["results"])
    path.mkdir(parents=True, exist_ok=True)
    return path
