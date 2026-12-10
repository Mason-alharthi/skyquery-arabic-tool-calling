"""Agent tests (N12): the one retry (contract v1.6 §4b) in app/agent.py, SkyQueryAgent.ask().

The model is a fake: no GGUF is loaded, nothing is downloaded. The agent is built without its
__init__ (which loads the GGUF), and its .model is replaced by FakeModel, which keeps the real
message building of app/model.py (ModelRunner.build_messages) and records every generate() call.
app/agent.py imports app/model.py, which imports llama_cpp and transformers (requirements.txt).
Run from the repo root:  python -m pytest -q tests/test_retry.py
"""
import importlib.util
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "app"))
sys.path.insert(0, str(REPO / "src"))

import agent as agent_module  # noqa: E402  (app/agent.py)
from model import ModelRunner  # noqa: E402  (app/model.py)
from skyquery.validator import validate_tool_call  # noqa: E402

TEMPLATES = json.loads((REPO / "configs" / "answer_templates_v1.json").read_text(encoding="utf-8"))
RETRY_TEMPLATE = (REPO / "configs" / "prompts" / "retry_message_v1.txt").read_text(encoding="utf-8")
SYSTEM_PROMPT = (REPO / "configs" / "prompts" / "system_v1.txt").read_text(encoding="utf-8").rstrip("\n")  # as app/model.py
MSG_TOO_LONG = TEMPLATES["app_messages"]["input_too_long"]  # «الطلب أطول من المسموح، اختصره من فضلك.»
NOT_UNDERSTOOD = "لم أفهم الطلب"  # contract v1.6 §4b.6, the same text as eval/eval.py
INVALID_JSON_TEXT = 'The <tool_call> block is not valid JSON with "name" and "arguments".'  # §4b.3

REQUEST = "كم عدد القوارب في البحر؟"
BAD_JSON = '<tool_call>\n{"name": "count_detections", "arguments": {"class_name": "boat", "environment": "sea"}\n</tool_call>'
GOOD_CALL = '<tool_call>\n{"name": "count_detections", "arguments": {"class_name": "boat", "environment": "sea"}}\n</tool_call>'
BAD_SCHEMA = '<tool_call>\n{"name": "count_detections", "arguments": {"class_name": "boat", "environment": "sea", "min_confidence": 1.5}}\n</tool_call>'
DIGITS = re.compile(r"[0-9٠-٩]")


class FakeModel:
    """Stands in for ModelRunner: same system prompt and message building, scripted outputs."""

    def __init__(self, *outputs):
        self.system_prompt = SYSTEM_PROMPT
        self.outputs = list(outputs)
        self.calls = []

    def build_messages(self, user_message, extra_messages=None):
        return ModelRunner.build_messages(self, user_message, extra_messages)

    def generate(self, messages, max_tokens=256):
        self.calls.append(json.loads(json.dumps(messages, ensure_ascii=False)))  # deep copy
        if not self.outputs:
            raise AssertionError("the model was called more times than the contract allows")
        return self.outputs.pop(0)


def make_agent(*outputs):
    a = agent_module.SkyQueryAgent.__new__(agent_module.SkyQueryAgent)  # skip __init__: no GGUF
    a.model = FakeModel(*outputs)
    return a


def expected_retry(error_type, message):
    return RETRY_TEMPLATE.replace("{error_type}", error_type).replace("{validator_message}", message)


def test_invalid_json_gets_exactly_one_retry_with_the_retry_message():
    a = make_agent(BAD_JSON, GOOD_CALL)
    result = a.ask(REQUEST)

    assert len(a.model.calls) == 2 and result["attempts"] == 2
    assert result["raw_outputs"] == [BAD_JSON, GOOD_CALL]
    first, retry = a.model.calls
    assert [m["role"] for m in first] == ["system", "user"]
    assert [m["role"] for m in retry] == ["system", "user", "assistant", "user"]
    assert retry[0]["content"] == SYSTEM_PROMPT == first[0]["content"]
    assert retry[1]["content"] == REQUEST == first[1]["content"]
    assert retry[2]["content"] == BAD_JSON  # the first output, verbatim (§4b.2)
    assert retry[3]["content"] == expected_retry("invalid_json", INVALID_JSON_TEXT)
    assert result["ok"] and result["tool_call"]["name"] == "count_detections"


def test_retry_message_matches_eval_py():
    """agent.py and eval.py build the same retry text from the same file (§4b.5)."""
    spec = importlib.util.spec_from_file_location("skyquery_eval", REPO / "eval" / "eval.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    a = make_agent(BAD_JSON, GOOD_CALL)
    a.ask(REQUEST)
    assert a.model.calls[1][3]["content"] == ev.retry_user_message(RETRY_TEMPLATE, "invalid_json", "")


def test_schema_violation_retry_carries_the_validator_message():
    a = make_agent(BAD_SCHEMA, GOOD_CALL)
    a.ask(REQUEST)
    v = validate_tool_call("count_detections", {"class_name": "boat", "environment": "sea", "min_confidence": 1.5})
    assert not v["valid"]
    assert len(a.model.calls) == 2
    assert a.model.calls[1][3]["content"] == expected_retry("schema_violation", v["message"])


def test_second_failure_shows_not_understood_and_stops():
    a = make_agent(BAD_JSON, BAD_JSON, GOOD_CALL)  # a third call would be a bug
    result = a.ask(REQUEST)

    assert len(a.model.calls) == 2 and result["attempts"] == 2
    assert result["raw_outputs"] == [BAD_JSON, BAD_JSON]
    assert not result["ok"]
    assert result["answer"] == NOT_UNDERSTOOD
    assert not DIGITS.search(result["answer"])  # no numbers (§4b.6)


def test_valid_first_output_has_no_retry():
    a = make_agent(GOOD_CALL)
    result = a.ask(REQUEST)
    assert len(a.model.calls) == 1 and result["attempts"] == 1
    assert result["raw_outputs"] == [GOOD_CALL]


def test_plain_text_output_is_not_retried():
    """§4b.1: plain text (no <tool_call>) is a no-call reply (§1): one model call, and it is
    shown as is (answer_templates_v1.json, model_text_messages)."""
    text = "هل تقصد البحر أم المدن؟"
    a = make_agent(text, GOOD_CALL)
    result = a.ask("كم عدد السباحين بثقة ١٠٪؟")
    assert len(a.model.calls) == 1 and result["attempts"] == 1
    assert result["answer"] == text and result["raw_outputs"] == [text]
    assert result["tool_call"] is None


def test_input_of_501_characters_shows_the_contract_message_without_a_model_call():
    a = make_agent(GOOD_CALL)
    result = a.ask("أ" * 501)
    assert result["answer"] == MSG_TOO_LONG  # with the final period (contract §1b errata)
    assert result["error_type"] == "input_too_long" and not result["ok"]
    assert len(a.model.calls) == 0 and result["attempts"] == 0 and result["raw_outputs"] == []


def test_input_of_500_characters_reaches_the_model():
    a = make_agent(GOOD_CALL)
    result = a.ask("أ" * 500)
    assert len(a.model.calls) == 1 and result["attempts"] == 1


def test_length_is_counted_after_strip():
    a = make_agent(GOOD_CALL)
    a.ask("  " + "أ" * 500 + "\n")
    assert len(a.model.calls) == 1
