import math
from typing import Dict, Optional


VALID_CLASSES = {
    "swimmer",
    "boat",
    "jetski",
    "life_saving_appliances",
    "buoy",
    "car",
    "truck",
    "bus",
}

VALID_ENVS = {
    "sea",
    "urban",
}

SEA_CLASSES = {
    "swimmer",
    "boat",
    "jetski",
    "life_saving_appliances",
    "buoy",
}

URBAN_CLASSES = {
    "car",
    "truck",
    "bus",
}

TOOL_ARGUMENTS = {
    "count_detections": {
        "class_name",
        "environment",
        "min_confidence",
    },
    "class_distribution": {
        "environment",
        "min_confidence",
    },
    "compare_environments": set(),
    "list_detections": {
        "class_name",
        "environment",
        "min_confidence",
        "limit",
    },
    "get_image_detections": {
        "image_id",
    },
}


def ok():
    return {
        "valid": True,
        "error_type": None,
        "message": "",
    }


def fail(message: str):
    return {
        "valid": False,
        "error_type": "schema_violation",
        "message": message,
    }


def _is_number(x):
    """int or float, not bool (bool is a subclass of int), and finite (no NaN/inf)."""
    return (
        isinstance(x, (int, float))
        and not isinstance(x, bool)
        and math.isfinite(x)
    )


def validate_tool_call(
    tool_name: str,
    arguments: Dict,
    image_ids: Optional[set] = None,
):
    """
    SkyQuery Contract v1.6 validator (schemas: configs/tools_v1.2.json).

    Returns {"valid", "error_type", "message"}. On failure error_type is
    "schema_violation" and message goes unchanged into
    configs/prompts/retry_message_v1.txt ({error_type}, {validator_message}).
    """

    # ----------------------------------------
    # tool exists
    # ----------------------------------------

    if tool_name not in TOOL_ARGUMENTS:
        return fail(f"unknown tool: {tool_name}")

    # ----------------------------------------
    # arguments type
    # ----------------------------------------

    if not isinstance(arguments, dict):
        return fail("arguments must be an object")

    # ----------------------------------------
    # compare_environments
    # ----------------------------------------

    if tool_name == "compare_environments":

        if len(arguments) != 0:

            if "class_name" in arguments:
                return fail(
                    "comparison between sea and urban takes no class; each class exists in one environment only"
                )

            return fail(
                "compare_environments takes no arguments"
            )

        return ok()

    # ----------------------------------------
    # unknown arguments
    # ----------------------------------------

    allowed_args = TOOL_ARGUMENTS[tool_name]

    for arg in arguments:
        if arg not in allowed_args:
            return fail(
                f"unknown argument '{arg}' for tool '{tool_name}'"
            )

    # ----------------------------------------
    # class_name
    # ----------------------------------------

    class_name = arguments.get("class_name")

    if class_name is not None:
        if class_name not in VALID_CLASSES:
            return fail(
                "class_name must be one of: "
                + ", ".join(sorted(VALID_CLASSES))
            )

    # ----------------------------------------
    # environment
    # ----------------------------------------

    environment = arguments.get("environment")

    if environment is not None:
        if environment not in VALID_ENVS:
            return fail(
                "environment must be one of: sea, urban"
            )

    # ----------------------------------------
    # min_confidence
    # ----------------------------------------

    min_confidence = arguments.get("min_confidence")

    if min_confidence is not None:

        if not _is_number(min_confidence):
            return fail(
                "min_confidence must be numeric"
            )

        if min_confidence < 0 or min_confidence > 1:
            return fail(
                "confidence must be between 0 and 1"
            )

        # environment explicitly specified

        if environment == "sea":

            if min_confidence < 0.20:
                return fail(
                    "the stored threshold for sea is 0.20"
                )

        elif environment == "urban":

            if min_confidence < 0.05:
                return fail(
                    "the stored threshold for urban is 0.05"
                )

        # no environment specified

        elif environment is None:

            if class_name in SEA_CLASSES:

                if min_confidence < 0.20:
                    return fail(
                        "the stored threshold for sea is 0.20"
                    )

            elif class_name in URBAN_CLASSES:

                if min_confidence < 0.05:
                    return fail(
                        "the stored threshold for urban is 0.05"
                    )

            elif class_name is None:

                if min_confidence < 0.05:
                    return fail(
                        "confidence must be between 0 and 1; the stored thresholds are 0.20 for sea and 0.05 for urban"
                    )

                if 0.05 <= min_confidence < 0.20:
                    return fail(
                        "environment required for confidence between 0.05 and 0.20"
                    )

    # ----------------------------------------
    # limit
    # ----------------------------------------

    if "limit" in arguments:

        limit = arguments["limit"]

        if not isinstance(limit, int) or isinstance(limit, bool):
            return fail(
                "limit must be an integer"
            )

        if limit < 1:
            return fail(
                "limit must be at least 1"
            )

        if limit > 50:
            return fail(
                "limit can be at most 50"
            )

    # ----------------------------------------
    # image_id
    # ----------------------------------------

    if tool_name == "get_image_detections":

        image_id = arguments.get("image_id")

        if image_id is None:
            return fail(
                "image_id is required"
            )

        if not isinstance(image_id, str):
            return fail(
                "image_id must be a string"
            )

    return ok()