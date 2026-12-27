"""E1 extraction contract: the single definition used both to write the prompt and to check the reply.

There is exactly one copy of the contract (CONTRACT below). ``build_prompt`` serialises it into
the instruction text and ``check`` validates a parsed reply against it; the allowed value lists
live here and nowhere else.
"""
import json

# ---------------------------------------------------------------------------
# THE contract. One key per field the model must return, with its type rule.
# "type" is one of: string, string_or_null, enum, boolean, number_or_null.
# ---------------------------------------------------------------------------
CONTRACT = {
    "reasoning": {
        "type": "string",
        "rule": "string (one sentence)",
    },
    "customer_name": {
        "type": "string_or_null",
        "rule": "string or null",
    },
    "product": {
        "type": "string_or_null",
        "rule": "string or null",
    },
    "issue_type": {
        "type": "enum",
        "allowed": ["billing", "technical", "cancellation", "other"],
        "rule": "one of billing, technical, cancellation, other",
    },
    "urgency": {
        "type": "enum",
        "allowed": ["urgent", "normal", "low"],
        "rule": "one of urgent, normal, low",
    },
    "refund_requested": {
        "type": "boolean",
        "rule": "boolean",
    },
    "amount_inr": {
        "type": "number_or_null",
        "rule": "number or null (a boolean is not a number)",
    },
}

CONTRACT_KEYS = list(CONTRACT)


def contract_schema():
    """Serialise CONTRACT for the prompt (derived from the single definition)."""
    schema = {}
    for key, spec in CONTRACT.items():
        entry = {"type": spec["type"]}
        if "allowed" in spec:
            entry["allowed"] = spec["allowed"]
        schema[key] = entry
    return schema


def clean_for_prompt(text):
    """Remove exclamation marks and collapse all whitespace into single spaces."""
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    """Build the extraction prompt. The contract is serialised from CONTRACT, the optional
    feedback sits before the MESSAGE line, and MESSAGE: <text> is always the last line."""
    parts = [
        "Write only valid JSON following this contract:",
        json.dumps(contract_schema(), indent=2),
    ]
    if feedback:
        parts.append(feedback)
    parts.append("MESSAGE: " + text)
    return "\n".join(parts)


def parse(raw):
    """Strict JSON parse: json.loads only, and the result must be a JSON object.

    Raises ValueError for malformed JSON, for anything that is not a JSON object (including a
    reply wrapped in a markdown code fence, which json.loads rejects), and for arrays/scalars.
    Nothing is repaired.
    """
    try:
        obj = json.loads(raw)
    except (ValueError, TypeError) as exc:
        raise ValueError("not valid JSON: %s" % exc)
    if not isinstance(obj, dict):
        raise ValueError("not a JSON object")
    return obj


def _type_problem(key, value, spec):
    kind = spec["type"]
    if kind == "string":
        if not isinstance(value, str):
            return "%s: expected string, got %s" % (key, type(value).__name__)
        if key == "reasoning" and not value.strip():
            return "%s: must be a non-empty sentence" % key
    elif kind == "string_or_null":
        if value is not None and not isinstance(value, str):
            return "%s: expected string or null, got %s" % (key, type(value).__name__)
    elif kind == "enum":
        if not isinstance(value, str) or value not in spec["allowed"]:
            return "%s: %r is not one of %s" % (key, value, spec["allowed"])
    elif kind == "boolean":
        if not isinstance(value, bool):
            return "%s: expected boolean, got %s" % (key, type(value).__name__)
    elif kind == "number_or_null":
        if value is not None and not (
            isinstance(value, (int, float)) and not isinstance(value, bool)
        ):
            return "%s: expected number or null, got %s" % (key, type(value).__name__)
    return None


def check(result):
    """Return the list of problems found in a parsed result: missing keys, wrong types, and
    values outside the allowed lists. An empty list means the result is valid."""
    if not isinstance(result, dict):
        return ["response is not a JSON object"]
    problems = []
    for key, spec in CONTRACT.items():
        if key not in result:
            problems.append("%s: missing key" % key)
            continue
        problem = _type_problem(key, result[key], spec)
        if problem:
            problems.append(problem)
    return problems
