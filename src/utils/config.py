"""Resolve portable project paths and load configuration."""

from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]


def settings():
    """Return configuration from the project-relative YAML."""
    return yaml.safe_load((ROOT / "config/config.yaml").read_text())
