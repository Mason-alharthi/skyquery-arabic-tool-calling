"""Validator tests (N03, contract v1.6 §3 and §4b). Cases from Ziyad's script, as pytest tests."""
from pathlib import Path

import pytest

from skyquery.validator import validate_tool_call

ROOT = Path(__file__).resolve().parents[1]

VALID = [
    ("count_detections", {"class_name": "swimmer", "environment": "sea", "min_confidence": 0.20}),
    ("count_detections", {"class_name": "truck", "min_confidence": 0.10}),  # urban class, no env (§3)
    ("count_detections", {"class_name": "car", "min_confidence": 0.05}),  # exactly the urban threshold
    ("count_detections", {"environment": "urban", "min_confidence": 0.05}),
    ("count_detections", {"min_confidence": 0.20}),  # no class, no env: 0.20 or more
    ("count_detections", {"min_confidence": 1}),  # int 1 is a number
    ("class_distribution", {"environment": "urban"}),
    ("list_detections", {"environment": "sea", "limit": 50}),
    ("list_detections", {"limit": 1}),
    ("compare_environments", {}),
    ("get_image_detections", {"image_id": "sample.jpg"}),
    # a string is a valid argument; the tool reports it as not found (tested in test_tools.py)
    ("get_image_detections", {"image_id": "../../etc/passwd"}),
]

INVALID = [
    ("unknown_tool", {}),
    ("count_detections", {"class_name": "plane"}),
    ("count_detections", {"environment": "desert"}),
    ("count_detections", {"environment": "sea", "min_confidence": 0.10}),
    ("count_detections", {"environment": "urban", "min_confidence": 0.01}),
    ("count_detections", {"class_name": "boat", "min_confidence": 0.10}),  # sea class, no env
    ("count_detections", {"class_name": "bus", "min_confidence": 0.049}),  # urban class, no env
    ("count_detections", {"min_confidence": 0.10}),  # no class, no env, 0.05-0.20
    ("count_detections", {"min_confidence": 0.03}),  # no class, no env, below 0.05
    ("list_detections", {"limit": 51}),
    ("list_detections", {"limit": 0}),
    ("list_detections", {"limit": 10.0}),
    ("list_detections", {"limit": "10"}),
    ("compare_environments", {"class_name": "car"}),
    ("compare_environments", {"environment": "sea"}),
    ("count_detections", {"min_confidence": -0.1}),
    ("count_detections", {"min_confidence": 1.1}),
    ("count_detections", {"min_confidence": "0.5"}),
    ("count_detections", {"foo": 123}),
    ("get_image_detections", {}),
    ("get_image_detections", {"image_id": 123}),
    ("count_detections", []),
    # bool is a subclass of int; NaN/inf are floats: all rejected
    ("list_detections", {"limit": True}),
    ("list_detections", {"limit": False}),
    ("count_detections", {"min_confidence": True}),
    ("count_detections", {"min_confidence": float("nan")}),
    ("count_detections", {"min_confidence": float("inf")}),
]


@pytest.mark.parametrize("name,args", VALID, ids=[f"{n}-{a}" for n, a in VALID])
def test_valid(name, args):
    r = validate_tool_call(name, args)
    assert r == {"valid": True, "error_type": None, "message": ""}


@pytest.mark.parametrize("name,args", INVALID, ids=[f"{n}-{a}" for n, a in INVALID])
def test_invalid(name, args):
    r = validate_tool_call(name, args)
    assert r["valid"] is False
    assert r["error_type"] == "schema_violation"
    assert isinstance(r["message"], str) and r["message"].strip()


def test_message_fits_retry_template():
    """§4b: the retry user message is retry_message_v1.txt with {error_type} and {validator_message}."""
    template = (ROOT / "configs" / "prompts" / "retry_message_v1.txt").read_text(encoding="utf-8")
    assert "{error_type}" in template and "{validator_message}" in template
    r = validate_tool_call("count_detections", {"environment": "sea", "min_confidence": 0.10})
    text = template.format(error_type=r["error_type"], validator_message=r["message"])
    assert "(schema_violation): the stored threshold for sea is 0.20" in text
    assert "{" not in text
