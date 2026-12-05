"""The five SkyQuery tools (N03) over data/detections.csv and data/images.csv.

Schemas: configs/tools_v1.2.json. Result shapes are the ones src/skyquery/answer.py reads.
The CSVs are found from this file's location (repo/data), not the working directory,
and are read on first use, not at import.
"""
from functools import lru_cache
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
DETECTIONS_CSV = DATA_DIR / "detections.csv"
IMAGES_CSV = DATA_DIR / "images.csv"

ENVIRONMENTS = ("sea", "urban")


@lru_cache(maxsize=1)
def _detections():
    return pd.read_csv(DETECTIONS_CSV)


@lru_cache(maxsize=1)
def _images():
    return pd.read_csv(IMAGES_CSV)


def _apply_filters(
    df,
    class_name=None,
    environment=None,
    min_confidence=None,
):
    result = df

    if class_name is not None:
        result = result[result["class_name"] == class_name]

    if environment is not None:
        result = result[result["environment"] == environment]

    if min_confidence is not None:
        result = result[result["confidence"] >= min_confidence]

    return result


def _records(df):
    """Rows as plain Python dicts (int/float/str), in the given order."""
    return df.to_dict(orient="records")


def count_detections(
    class_name=None,
    environment=None,
    min_confidence=None,
):
    df = _apply_filters(
        _detections(),
        class_name=class_name,
        environment=environment,
        min_confidence=min_confidence,
    )

    return {
        "count": int(len(df))
    }


def class_distribution(
    environment=None,
    min_confidence=None,
):
    df = _apply_filters(
        _detections(),
        environment=environment,
        min_confidence=min_confidence,
    )

    counts = df["class_name"].value_counts()
    # count descending, then class name, so equal counts have a fixed order
    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))

    return {
        "counts": {name: int(n) for name, n in ordered}
    }


def compare_environments():
    det, img = _detections(), _images()
    result = {}

    for env in ENVIRONMENTS:
        detection_count = int((det["environment"] == env).sum())
        image_count = int((img["environment"] == env).sum())

        mean_per_image = (
            detection_count / image_count
            if image_count > 0
            else 0
        )

        result[env] = {
            "detections": detection_count,
            "images": image_count,
            "mean_detections_per_image": round(mean_per_image, 4),
        }

    return result


def list_detections(
    class_name=None,
    environment=None,
    min_confidence=None,
    limit=10,
):
    df = _apply_filters(
        _detections(),
        class_name=class_name,
        environment=environment,
        min_confidence=min_confidence,
    )

    # confidence descending, then detection_id ascending: a fixed order for ties
    df = df.sort_values(
        ["confidence", "detection_id"],
        ascending=[False, True],
        kind="mergesort",
    )

    return {
        "rows": _records(df.head(limit)),
        "total": int(len(df)),
    }


def get_image_detections(
    image_id,
):
    # image_id is only looked up in images.csv; it is never used to build a path
    img = _images()
    match = img[img["image_id"] == image_id]

    if match.empty:
        return {
            "found": False,
            "environment": None,
            "rows": [],
        }

    det = _detections()
    df = det[det["image_id"] == image_id].sort_values("detection_id", kind="mergesort")

    return {
        "found": True,
        "environment": str(match.iloc[0]["environment"]),
        "rows": _records(df),
    }
