"""Part E1: the extraction contract, defined once and used both to write the prompt and to check replies."""
import json

# The single definition. build_prompt serialises it; check() enforces it. No second copy of any rule.
CONTRACT = {
    "reasoning": {"type": "string", "nullable": False, "note": "one sentence"},
    "customer_name": {"type": "string", "nullable": True},
    "product": {"type": "string", "nullable": True},
    "issue_type": {"type": "string", "nullable": False, "allowed": ["billing", "technical", "cancellation", "other"]},
    "urgency": {"type": "string", "nullable": False, "allowed": ["urgent", "normal", "low"]},
    "refund_requested": {"type": "boolean", "nullable": False},
    "amount_inr": {"type": "number", "nullable": True, "note": "a boolean is not a number"},
}

INSTRUCTION = "Write only valid JSON following this contract (one object, these keys, no other text):"


def clean_for_prompt(text):
    """Drop shouting punctuation and collapse runs of whitespace."""
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    """Instruction, contract, optional feedback, and MESSAGE: <text> as the last line."""
    lines = [INSTRUCTION, json.dumps(CONTRACT, indent=1)]
    if feedback:
        lines.append(feedback)
    lines.append("MESSAGE: " + text)
    return "\n".join(lines)


def parse(raw):
    """Strict parse: a JSON object or ValueError. Nothing is repaired (a code fence fails)."""
    value = json.loads(raw)  # json.JSONDecodeError is a ValueError
    if not isinstance(value, dict):
        raise ValueError("reply is JSON but not an object")
    return value


def _type_ok(value, expected):
    if expected == "string":
        return isinstance(value, str)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    raise ValueError(f"unknown contract type {expected}")


def check(result):
    """Return the list of problems with a parsed reply (empty list = valid)."""
    problems = []
    for key, rule in CONTRACT.items():
        if key not in result:
            problems.append(f"missing key {key}")
            continue
        value = result[key]
        if value is None:
            if not rule["nullable"]:
                problems.append(f"{key} must not be null")
            continue
        if not _type_ok(value, rule["type"]):
            problems.append(f"{key} must be a {rule['type']}, got {type(value).__name__}")
            continue
        if "allowed" in rule and value not in rule["allowed"]:
            problems.append(f"{key} must be one of {rule['allowed']}, got {value!r}")
    return problems
