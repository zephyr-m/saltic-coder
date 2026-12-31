"""Числа обучения из config.toml: один файл на все скрипты и все модели."""

import tomllib
from pathlib import Path

PATH = Path(__file__).with_name("config.toml")
CONFIG = tomllib.loads(PATH.read_text(encoding="utf-8"))
SEED = CONFIG["seed"]
