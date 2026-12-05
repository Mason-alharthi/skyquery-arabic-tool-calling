"""Tool smoke tests (N03): Ziyad's script as pytest tests, plus result shapes and answer.py."""
import pytest

from skyquery import answer, tools
from skyquery.validator import validate_tool_call

SEA_IMAGE = "seadronessee_c1ff4a78f7120a.jpg"


def test_compare_environments():
    r = tools.compare_environments()
    assert set(r) == {"sea", "urban"}
    for env in r.values():
        assert set(env) == {"detections", "images", "mean_detections_per_image"}
        assert env["images"] > 0 and env["detections"] > 0


def test_count_detections():
    r = tools.count_detections(class_name="swimmer", environment="sea", min_confidence=0.5)
    assert set(r) == {"count"} and isinstance(r["count"], int) and r["count"] > 0


def test_class_distribution():
    r = tools.class_distribution(environment="urban")
    assert set(r) == {"counts"}
    assert r["counts"] and all(isinstance(n, int) for n in r["counts"].values())
    counts = list(r["counts"].values())
    assert counts == sorted(counts, reverse=True)


def test_list_detections():
    r = tools.list_detections(environment="sea", limit=5)
    assert set(r) == {"rows", "total"}
    assert len(r["rows"]) == 5 and r["total"] >= 5
    keys = [(-x["confidence"], x["detection_id"]) for x in r["rows"]]
    assert keys == sorted(keys)


def test_list_detections_tie_order():
    """Equal confidences come out by detection_id ascending, so repeated runs match."""
    r = tools.list_detections(limit=50)["rows"]
    keys = [(-x["confidence"], x["detection_id"]) for x in r]
    assert keys == sorted(keys)
    assert r == tools.list_detections(limit=50)["rows"]


def test_get_image_detections():
    r = tools.get_image_detections(SEA_IMAGE)
    assert r["found"] is True and r["environment"] == "sea" and len(r["rows"]) > 0
    assert all(x["image_id"] == SEA_IMAGE for x in r["rows"])


@pytest.mark.parametrize("image_id", ["does_not_exist.jpg", "../../etc/passwd", ""])
def test_get_image_detections_not_found(image_id):
    assert tools.get_image_detections(image_id) == {"found": False, "environment": None, "rows": []}


def test_data_path_independent_of_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert tools.DETECTIONS_CSV.is_absolute() and tools.DETECTIONS_CSV.exists()
    assert tools.count_detections()["count"] > 0


# ---------------------------------------------------- every tool -> answer.py
CALLS = [
    ("count_detections", {"class_name": "swimmer", "environment": "sea", "min_confidence": 0.5}),
    ("count_detections", {"class_name": "bus", "min_confidence": 0.9999}),  # zero branch
    ("class_distribution", {"environment": "urban"}),
    ("class_distribution", {"environment": "sea", "min_confidence": 0.9999}),  # zero branch
    ("compare_environments", {}),
    ("list_detections", {"class_name": "jetski", "limit": 5}),
    ("list_detections", {"class_name": "bus", "min_confidence": 0.9999}),  # zero branch
    ("get_image_detections", {"image_id": SEA_IMAGE}),
    ("get_image_detections", {"image_id": "does_not_exist.jpg"}),  # not_found branch
]


@pytest.mark.parametrize("name,args", CALLS, ids=[f"{n}-{a}" for n, a in CALLS])
def test_tool_result_renders_with_answer_py(name, args):
    assert validate_tool_call(name, args)["valid"]
    result = getattr(tools, name)(**args)
    text = answer.render(name, args, result)
    assert isinstance(text, str) and text.strip()


def test_image_with_no_detections_renders():
    """An image in images.csv with no detections uses the 'zero' template, if the data has one."""
    det_ids = set(tools._detections()["image_id"])
    empty = sorted(set(tools._images()["image_id"]) - det_ids)
    if not empty:
        pytest.skip("every image has at least one detection")
    r = tools.get_image_detections(empty[0])
    assert r["found"] is True and r["rows"] == []
    assert answer.render("get_image_detections", {"image_id": empty[0]}, r).strip()
