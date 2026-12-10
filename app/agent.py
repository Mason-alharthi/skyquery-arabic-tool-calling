import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

SRC = REPO / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import json
import re

from skyquery import answer
from skyquery import tools
from skyquery.validator import validate_tool_call
from model import ModelRunner


THINK_RE = re.compile(
    r"<think>.*?</think>",
    re.DOTALL,
)

CALL_RE = re.compile(
    r"<tool_call>(.*?)</tool_call>",
    re.DOTALL,
)

RETRY_ERRORS = (
    "invalid_json",
    "multi_call",
    "schema_violation",
)

NOT_UNDERSTOOD = "لم أفهم الطلب"
# contract v1.6 §1b: text from configs/answer_templates_v1.json, with its final period
INPUT_TOO_LONG = answer.T["app_messages"]["input_too_long"]
MAX_INPUT_CHARS = 500

REPO = Path(__file__).resolve().parent.parent

RETRY_PATH = (
    REPO
    / "configs"
    / "prompts"
    / "retry_message_v1.txt"
)

RETRY_TEMPLATE = RETRY_PATH.read_text(
    encoding="utf-8"
)

FIXED_RETRY_MESSAGES = {
    "invalid_json":
        'The <tool_call> block is not valid JSON with "name" and "arguments".',

    "multi_call":
        "The reply contains more than one <tool_call> block.",
}


def parse_output(text):
    text = THINK_RE.sub(
        "",
        text or "",
    )

    blocks = CALL_RE.findall(text)

    opened = text.count(
        "<tool_call>"
    )

    result = {
        "has_call": opened > 0,
        "error": None,
        "name": None,
        "arguments": None,
        "text": CALL_RE.sub(
            "",
            text,
        ).strip(),
    }

    if opened == 0:
        return result

    if opened > 1 or len(blocks) > 1:
        result["error"] = "multi_call"
        return result

    if not blocks:
        result["error"] = "invalid_json"
        return result

    try:
        obj = json.loads(
            blocks[0].strip()
        )

    except json.JSONDecodeError:
        result["error"] = "invalid_json"
        return result

    if (
        not isinstance(obj, dict)
        or "name" not in obj
        or "arguments" not in obj
    ):
        result["error"] = "invalid_json"
        return result

    result["name"] = obj["name"]
    result["arguments"] = obj["arguments"]

    return result


def retry_user_message(
    error_type,
    validator_message,
):
    msg = FIXED_RETRY_MESSAGES.get(
        error_type,
        validator_message,
    )

    return (
        RETRY_TEMPLATE
        .replace(
            "{error_type}",
            error_type,
        )
        .replace(
            "{validator_message}",
            msg,
        )
    )


def build_retry_messages(
    system_prompt,
    request,
    first_output,
    retry_msg,
):
    return [
        {
            "role": "system",
            "content": system_prompt,
        },
        {
            "role": "user",
            "content": request,
        },
        {
            "role": "assistant",
            "content": first_output,
        },
        {
            "role": "user",
            "content": retry_msg,
        },
    ]


class SkyQueryAgent:

    def __init__(
        self,
        model_path=None,
    ):
        self.model = ModelRunner(
            model_path=model_path,
        )

    def _execute_tool(
        self,
        tool_name,
        arguments,
    ):
        fn = getattr(
            tools,
            tool_name,
        )

        return fn(**arguments)

    def _final_tool_answer(
        self,
        tool_name,
        arguments,
        tool_result,
    ):
        return answer.render(
            tool_name,
            arguments,
            tool_result,
        )

    def _handle_raw_output(
        self,
        raw_output,
    ):
        parsed = parse_output(
            raw_output
        )

        if parsed["error"]:
            return {
                "ok": False,
                "error_type": parsed["error"],
                "validator_message": "",
                "parsed": parsed,
            }

        if not parsed["has_call"]:
            return {
                "ok": True,
                "mode": "text",
                "answer": parsed["text"],
                "tool_call": None,
                "tool_result": None,
                "parsed": parsed,
            }

        validation = validate_tool_call(
            parsed["name"],
            parsed["arguments"],
        )

        if not validation["valid"]:
            return {
                "ok": False,
                "error_type": "schema_violation",
                "validator_message":
                    validation["message"],
                "parsed": parsed,
            }

        tool_result = self._execute_tool(
            parsed["name"],
            parsed["arguments"],
        )

        final_answer = (
            self._final_tool_answer(
                parsed["name"],
                parsed["arguments"],
                tool_result,
            )
        )

        return {
            "ok": True,
            "mode": "tool",
            "answer": final_answer,
            "tool_call": {
                "name": parsed["name"],
                "arguments": parsed["arguments"],
            },
            "tool_result": tool_result,
            "parsed": parsed,
        }

    def ask(
        self,
        request,
    ):
        request = (request or "").strip()

        if len(request) > MAX_INPUT_CHARS:
            return {
                "ok": False,
                "error_type": "input_too_long",
                "answer": INPUT_TOO_LONG,
                "attempts": 0,
                "raw_outputs": [],
            }

        messages = self.model.build_messages(
            request,
        )

        first_output = self.model.generate(
             messages
        )
        
        first_result = (
            self._handle_raw_output(
                first_output
            )
        )

        if first_result["ok"]:
            first_result["attempts"] = 1
            first_result["raw_output"] = (
                first_output
            )
            first_result["raw_outputs"] = [first_output]
            return first_result

        if (
            first_result["error_type"]
            not in RETRY_ERRORS
        ):
            return {
                "ok": False,
                "answer": NOT_UNDERSTOOD,
                "attempts": 1,
                "raw_output": first_output,
                "raw_outputs": [first_output],
            }

        retry_msg = retry_user_message(
            first_result["error_type"],
            first_result[
                "validator_message"
            ],
        )

        retry_messages = (
            build_retry_messages(
                self.model.system_prompt,
                request,
                first_output,
                retry_msg,
            )
        )

        second_output = (
            self.model.generate(
                retry_messages
            )
        )

        second_result = (
            self._handle_raw_output(
                second_output
            )
        )

        if second_result["ok"]:
            second_result["attempts"] = 2
            second_result["raw_output"] = (
                second_output
            )
            second_result["raw_outputs"] = [
                first_output,
                second_output,
            ]
            return second_result

        return {
            "ok": False,
            "answer": NOT_UNDERSTOOD,
            "attempts": 2,
            "raw_output": second_output,
            "raw_outputs": [
                first_output,
                second_output,
            ],
            "error_type":
                second_result["error_type"],
        }