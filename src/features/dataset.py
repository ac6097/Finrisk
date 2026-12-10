"""Single access point for the modelling dataset so that every experiment shares one split."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.features.spec import BASE_FEATURES, BASE_GROUPS, FEATURE_GROUPS, feature_matrix
from src.utils.io import load_config, project_path


@dataclass
class SplitBundle:
    train: pd.DataFrame
    select: pd.DataFrame
    calibrate: pd.DataFrame
    evaluate: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame

    def xy(self, part: str, features: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
        frame = getattr(self, part)
        return feature_matrix(frame, features), frame["default"].to_numpy(dtype=int)


def load_loans() -> pd.DataFrame:
    cfg = load_config("data")
    frame = pd.read_parquet(project_path(cfg["outputs"]["dataset"]))
    frame["issue_date"] = pd.to_datetime(frame["issue_date"])
    return frame


def load_outcomes() -> pd.DataFrame:
    cfg = load_config("data")
    return pd.read_parquet(project_path(cfg["outputs"]["outcomes"]))


def make_splits(frame: pd.DataFrame) -> SplitBundle:
    validation = frame[frame["split"] == "validation"]
    validation_all = frame[frame["split"] == "validation"]
    return SplitBundle(
        train=frame[frame["split"] == "train"],
        select=validation[validation["validation_part"] == "select"],
        calibrate=validation[validation["validation_part"] == "calibrate"],
        evaluate=validation[validation["validation_part"] == "evaluate"],
        validation=validation_all,
        test=frame[frame["split"] == "test"],
    )


def features_for_groups(groups: list[str]) -> list[str]:
    return [feature for group in groups for feature in FEATURE_GROUPS[group]]


def base_features() -> list[str]:
    return list(BASE_FEATURES)


def split_stats(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, subset in [
        ("train", frame[frame["split"] == "train"]),
        ("validation", frame[frame["split"] == "validation"]),
        ("test", frame[frame["split"] == "test"]),
    ]:
        rows.append(
            {
                "split": name,
                "n": len(subset),
                "default_rate": subset["default"].mean(),
                "issue_start": subset["issue_date"].min().strftime("%Y-%m"),
                "issue_end": subset["issue_date"].max().strftime("%Y-%m"),
            }
        )
    return pd.DataFrame(rows)
