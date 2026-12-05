"""N03 acceptance: 5 queries per tool (25 total).

Each tool result is checked against an independent pandas computation on
data/detections.csv and data/images.csv. The reference code below does not
import or reuse anything from skyquery.tools.

Run from the repo root:  pytest tests/test_tools_vs_pandas.py -v
"""
from pathlib import Path

import pandas as pd
import pytest

from skyquery import tools

DATA = Path(__file__).resolve().parents[1] / "data"
DET = pd.read_csv(DATA / "detections.csv")
IMG = pd.read_csv(DATA / "images.csv")


def ref_filter(class_name=None, environment=None, min_confidence=None):
    m = pd.Series(True, index=DET.index)
    if class_name is not None:
        m &= DET["class_name"].eq(class_name)
    if environment is not None:
        m &= DET["environment"].eq(environment)
    if min_confidence is not None:
        m &= DET["confidence"].ge(min_confidence)
    return DET.loc[m]


# Shape helpers: accept the current return shape and the shape answer.py reads,
# so the reference checks stay the same if the return shape is aligned later.
def as_counts(res):
    if isinstance(res, dict) and "counts" in res:
        return dict(res["counts"])
    return {r["class_name"]: r["count"] for r in res}


def as_rows(res):
    if isinstance(res, dict) and "rows" in res:
        return res["rows"]
    return res


# ---------------------------------------------------------------- count_detections
COUNT_CASES = [
    {},
    {"class_name": "swimmer"},
    {"environment": "urban"},
    {"class_name": "boat", "environment": "sea", "min_confidence": 0.5},
    {"class_name": "truck", "min_confidence": 0.1},  # urban class, no environment (contract §3)
]


@pytest.mark.parametrize("args", COUNT_CASES, ids=[str(a) for a in COUNT_CASES])
def test_count_detections(args):
    assert tools.count_detections(**args)["count"] == len(ref_filter(**args))


# -------------------------------------------------------------- class_distribution
DIST_CASES = [
    {},
    {"environment": "sea"},
    {"environment": "urban"},
    {"environment": "sea", "min_confidence": 0.6},
    {"min_confidence": 0.9},
]


@pytest.mark.parametrize("args", DIST_CASES, ids=[str(a) for a in DIST_CASES])
def test_class_distribution(args):
    ref = ref_filter(**args)["class_name"].value_counts().to_dict()
    got = as_counts(tools.class_distribution(**args))
    assert got == ref
    # descending order by count
    counts = [v for v in got.values()]
    assert counts == sorted(counts, reverse=True)


# ------------------------------------------------------------ compare_environments
# The tool takes no arguments, so the 5 queries check 5 different fields.
def _cmp_ref():
    out = {}
    for env in ("sea", "urban"):
        n_det = int(DET["environment"].eq(env).sum())
        n_img = int(IMG["environment"].eq(env).sum())
        out[env] = {"detections": n_det, "images": n_img, "mean": n_det / n_img}
    return out


CMP_CASES = [
    ("sea", "detections"),
    ("sea", "images"),
    ("urban", "detections"),
    ("urban", "images"),
    ("both", "mean_detections_per_image"),
]


@pytest.mark.parametrize("env,field", CMP_CASES, ids=[f"{e}-{f}" for e, f in CMP_CASES])
def test_compare_environments(env, field):
    got, ref = tools.compare_environments(), _cmp_ref()
    if field == "mean_detections_per_image":
        for e in ("sea", "urban"):
            assert got[e][field] == pytest.approx(ref[e]["mean"], abs=5e-5)
        assert got["sea"]["images"] + got["urban"]["images"] == len(IMG)
    else:
        assert got[env][field] == ref[env][field]


# ----------------------------------------------------------------- list_detections
LIST_CASES = [
    {},  # default limit 10
    {"class_name": "jetski", "limit": 5},
    {"environment": "urban", "min_confidence": 0.5, "limit": 50},
    {"class_name": "life_saving_appliances", "limit": 50},  # 47 rows < limit
    {"class_name": "bus", "environment": "urban", "min_confidence": 0.99, "limit": 3},
]


@pytest.mark.parametrize("args", LIST_CASES, ids=[str(a) for a in LIST_CASES])
def test_list_detections(args):
    limit = args.get("limit", 10)
    filt = {k: v for k, v in args.items() if k != "limit"}
    ref = ref_filter(**filt)
    rows = as_rows(tools.list_detections(**args))

    assert len(rows) == min(limit, len(ref))
    confs = [r["confidence"] for r in rows]
    assert confs == sorted(confs, reverse=True)
    # same top-k confidence values as pandas (tie order aside)
    assert confs == ref["confidence"].nlargest(limit).tolist()
    # every returned row exists in the filtered reference, unchanged
    ref_ids = set(ref["detection_id"])
    for r in rows:
        assert r["detection_id"] in ref_ids
        src = DET.loc[DET["detection_id"] == r["detection_id"]].iloc[0]
        for col in ("image_id", "class_name", "environment"):
            assert r[col] == src[col]


# ------------------------------------------------------------ get_image_detections
def _img(env, k):
    """k-th image id (sorted) in an environment that has detections."""
    ids = sorted(set(DET.loc[DET["environment"] == env, "image_id"]))
    return ids[k]


def _img_without_detections():
    empty = sorted(set(IMG["image_id"]) - set(DET["image_id"]))
    return empty[0] if empty else None


IMGQ_CASES = [
    ("sea_first", lambda: _img("sea", 0)),
    ("sea_last", lambda: _img("sea", -1)),
    ("urban_first", lambda: _img("urban", 0)),
    ("not_in_images_csv", lambda: "does_not_exist.jpg"),
    ("path_traversal", lambda: "../../etc/passwd"),
]


@pytest.mark.parametrize("name,get_id", IMGQ_CASES, ids=[c[0] for c in IMGQ_CASES])
def test_get_image_detections(name, get_id):
    image_id = get_id()
    rows = as_rows(tools.get_image_detections(image_id))
    if image_id in set(IMG["image_id"]):
        ref = DET.loc[DET["image_id"] == image_id]
        assert len(rows) == len(ref) > 0
        assert sorted(r["detection_id"] for r in rows) == sorted(ref["detection_id"])
    else:
        assert rows == []
