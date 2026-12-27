"""Part A Task 4: Schema validation against official contract schema"""
import csv
import pandas as pd

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}

def safe_int(val):
    try:
        if val is None or str(val).strip() == "":
            return None
        return int(float(val))
    except:
        return None

def safe_float(val):
    try:
        if val is None or str(val).strip() == "":
            return None
        return float(val)
    except:
        return None

def validate_record(record, schema):
    violations = []
    for field, rules in schema.items():
        val = record.get(field, "")
        if val is None:
            val_str = ""
        else:
            val_str = str(val).strip()

        is_missing = (val_str == "" or val_str in ["NA", "null", "None"])

        if rules.get("required"):
            if is_missing:
                violations.append((field, "required"))
                continue

        if is_missing:
            continue

        target_type = rules.get("type")
        parsed_val = None
        if target_type == "int":
            parsed_val = safe_int(val_str)
            if parsed_val is None:
                violations.append((field, "type"))
                continue
        elif target_type == "float":
            parsed_val = safe_float(val_str)
            if parsed_val is None:
                violations.append((field, "type"))
                continue
        elif target_type == "str":
            parsed_val = val_str

        if "min" in rules:
            if parsed_val < rules["min"]:
                violations.append((field, "min"))
        if "max" in rules:
            if parsed_val > rules["max"]:
                violations.append((field, "max"))
        if "allowed" in rules:
            if parsed_val not in rules["allowed"]:
                violations.append((field, "allowed"))

    return violations

def main():
    pass

if __name__ == "__main__":
    main()
