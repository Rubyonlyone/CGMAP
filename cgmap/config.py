"""Read concrete experiment settings from a local copy of the template."""

from dataclasses import dataclass, fields
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class Experiment:
    target_batch_size: int
    probe_batch_size: int
    pca_components: int
    dbscan_eps: float
    dbscan_min_samples: int
    iterations: int
    epsilon: float
    step_size: float
    pca_seed: int | None


def read_experiment(path: Path) -> Experiment:
    values = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(values, dict):
        raise ValueError(f"{path}: experiment settings must be a JSON object.")

    int_fields = ("target_batch_size", "probe_batch_size", "pca_components", "dbscan_min_samples", "iterations")
    positive_fields = ("dbscan_eps", "step_size")
    unknown = values.keys() - {field.name for field in fields(Experiment)}
    errors = [f"unknown field {name}" for name in sorted(unknown)]
    for name in int_fields:
        value = values.get(name)
        if type(value) is not int or value <= 0:
            errors.append(f"{name} must be a positive integer")
    for name in positive_fields:
        value = values.get(name)
        if type(value) not in (int, float) or not 0 < value < math.inf:
            errors.append(f"{name} must be a finite, positive number")
    epsilon = values.get("epsilon")
    if type(epsilon) not in (int, float) or not 0 <= epsilon <= 255:
        errors.append("epsilon must be a number between 0 and 255")
    seed = values.get("pca_seed")
    if "pca_seed" not in values or (seed is not None and (type(seed) is not int or not 0 <= seed < 2**32)):
        errors.append("pca_seed must be null or an integer in [0, 2**32)")
    if errors:
        details = "\n  - ".join(errors)
        raise ValueError(f"Fill in the experiment settings in {path}:\n  - {details}")
    return Experiment(**values)
