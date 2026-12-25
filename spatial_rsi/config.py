import dataclasses
import math
from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Adoption:
    margin: int


@dataclass(frozen=True)
class AfterAdoption:
    restoring_default: int


@dataclass(frozen=True)
class NumericalAnswer:
    distance_size_area: float
    other: float


@dataclass(frozen=True)
class Tolerances:
    numerical_answer: NumericalAnswer
    comparison: float


@dataclass(frozen=True)
class Config:
    adoption: Adoption
    after_adoption: AfterAdoption
    tolerances: Tolerances


def _build(block, values, name):
    where = f"block {name}" if name else "the settings file"
    if not isinstance(values, dict):
        raise ValueError(f"{where}: expected settings, got {values!r}")
    types = {field.name: field.type for field in dataclasses.fields(block)}
    for key in values:
        if key not in types:
            raise ValueError(f"{where}, key {key}: unknown setting")
    built = {}
    for key, expected in types.items():
        value = values.get(key)
        if value is None:
            raise ValueError(f"{where}, key {key}: missing setting")
        if dataclasses.is_dataclass(expected):
            built[key] = _build(expected, value, f"{name}.{key}" if name else key)
        elif isinstance(value, bool) or not isinstance(value, (int, float) if expected is float else expected):
            raise ValueError(f"{where}, key {key}: expected {expected.__name__}, got {value!r}")
        elif not math.isfinite(value):
            raise ValueError(f"{where}, key {key}: expected a finite number, got {value!r}")
        else:
            built[key] = expected(value)
    return block(**built)


def load_config(path=None):
    path = ROOT / "configs" / "spatial_rsi.yaml" if path is None else Path(path)
    with open(path, encoding="utf-8") as f:
        return _build(Config, yaml.safe_load(f), "")
