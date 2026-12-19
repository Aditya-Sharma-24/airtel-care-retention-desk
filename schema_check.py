
SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {
        "type": "str",
        "required": True,
        "allowed": [
            "P01", "P02", "P03", "P04",
            "P05", "P06", "P07", "P08",
        ],
    },
    "contract": {
        "type": "str",
        "required": True,
        "allowed": ["month-to-month", "one-year", "two-year"],
    },
    "tenure_months": {
        "type": "int",
        "required": True,
        "min": 1,
        "max": 72,
    },
    "monthly_charges_inr": {
        "type": "float",
        "required": True,
        "min": 1,
        "max": 3000,
    },
    "support_calls_30d": {
        "type": "int",
        "required": True,
        "min": 0,
        "max": 20,
    },
    "autopay": {
        "type": "str",
        "required": True,
        "allowed": ["Yes", "No"],
    },
}


MISSING_VALUES = {"", "NA", "null", "None"}


def safe_int(value):
    """Convert a value to int safely."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def safe_float(value):
    """Convert a value to float safely."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def validate_record(record, schema):
    violations = []

    for field, rules in schema.items():
        value = record.get(field)

        # Required check: missing values stop checks for this field.
        if value is None or str(value).strip() in MISSING_VALUES:
            if rules.get("required"):
                violations.append((field, "required"))
            continue

        expected_type = rules["type"]

        # Type check.
        if expected_type == "str":
            converted_value = str(value)

        elif expected_type == "int":
            converted_value = safe_int(value)

            if converted_value is None:
                violations.append((field, "type"))
                continue

        elif expected_type == "float":
            converted_value = safe_float(value)

            if converted_value is None:
                violations.append((field, "type"))
                continue

        else:
            continue

        # Range checks, in min then max order.
        if "min" in rules and converted_value < rules["min"]:
            violations.append((field, "min"))

        if "max" in rules and converted_value > rules["max"]:
            violations.append((field, "max"))

        # Allowed-value check; do not change case or whitespace.
        if (
            "allowed" in rules
            and converted_value not in rules["allowed"]
        ):
            violations.append((field, "allowed"))

    return violations
