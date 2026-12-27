"""Part E1: Validated ticket extraction with feedback retries and trade-off measurement.

Functions:
  category_to_issue_type(category): Map ticket category to standard issue_type.
  extract(ticket_id, text, max_attempts): Run extraction loop up to max_attempts on clean text.
  run_extraction_pipeline(): Run over first 300 tickets and generate required output files:
    - outputs/extraction_tradeoff.csv
    - outputs/extraction_results.csv
    - outputs/prompt_cleaning.json
    - outputs/extraction_quality.json
"""
import csv
import json
import os
from pathlib import Path

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract

# Mapping ticket category to standard issue_type contract values
CATEGORY_MAP = {
    "billing": "billing",
    "router": "technical",
    "roaming": "technical",
    "sim": "technical",
    "cancellation": "cancellation",
    "other": "other",
}


def category_to_issue_type(category):
    """Map a ticket's category string to the contract's allowed issue_type."""
    return CATEGORY_MAP.get(category.lower() if category else "other", "other")


def extract(ticket_id, text, max_attempts):
    """Perform validated extraction for a single ticket with retries and feedback.

    Returns dict containing:
      - status: 'accepted' or 'rejected'
      - attempts: number of attempts used (1..max_attempts)
      - total_prompt_chars: sum of prompt character lengths across all attempts
      - failure_reason: '' if accepted, else last failure reason ('parse' or 'validation')
      - result: parsed dict if accepted, else None
      - issue_type: extracted issue_type if accepted, else ''
      - urgency: extracted urgency if accepted, else ''
    """
    cleaned_text = clean_for_prompt(text)
    feedback = ""
    last_failure_reason = ""
    total_prompt_chars = 0

    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(cleaned_text, feedback)
        total_prompt_chars += len(prompt)

        raw = mock_extract(prompt, ticket_id, attempt)

        try:
            parsed = parse(raw)
            problems = check(parsed)
            if not problems:
                return {
                    "status": "accepted",
                    "attempts": attempt,
                    "total_prompt_chars": total_prompt_chars,
                    "failure_reason": "",
                    "result": parsed,
                    "issue_type": parsed.get("issue_type", ""),
                    "urgency": parsed.get("urgency", ""),
                }
            else:
                last_failure_reason = "validation"
                feedback = (
                    "Your previous response was invalid: " + "; ".join(problems)
                )
        except ValueError:
            last_failure_reason = "parse"
            feedback = (
                "Your previous response was invalid: response could not be parsed as valid JSON object."
            )

    return {
        "status": "rejected",
        "attempts": max_attempts,
        "total_prompt_chars": total_prompt_chars,
        "failure_reason": last_failure_reason,
        "result": None,
        "issue_type": "",
        "urgency": "",
    }


def run_extraction_pipeline(
    tickets_path="data/clean/tickets.csv", outputs_dir="outputs"
):
    """Run E1 extraction pipeline over first 300 tickets and write output files."""
    os.makedirs(outputs_dir, exist_ok=True)

    # 1. Load first 300 tickets in ticket_id order
    with open(tickets_path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        tickets = list(reader)

    tickets = sorted(tickets, key=lambda x: x["ticket_id"])[:300]

    # 2. Prompt cleaning metrics
    chars_before = sum(len(t["text"]) for t in tickets)
    chars_after = sum(len(clean_for_prompt(t["text"])) for t in tickets)
    reduction_pct = round((chars_before - chars_after) / chars_before * 100, 2)

    prompt_cleaning_data = {
        "chars_before": chars_before,
        "chars_after": chars_after,
        "reduction_pct": reduction_pct,
    }

    with open(
        os.path.join(outputs_dir, "prompt_cleaning.json"),
        mode="w",
        encoding="utf-8",
    ) as f:
        json.dump(prompt_cleaning_data, f, indent=2)

    # 3. Run extraction across max_attempts = 1, 2, 3
    tradeoff_rows = []
    results_for_max_2 = []
    accepted_results_max_2 = []

    for max_att in [1, 2, 3]:
        accepted_count = 0
        rejected_count = 0
        total_model_calls = 0
        total_prompt_chars_sum = 0

        for t in tickets:
            ticket_id = t["ticket_id"]
            raw_text = t["text"]

            res = extract(ticket_id, raw_text, max_att)
            total_model_calls += res["attempts"]
            total_prompt_chars_sum += res["total_prompt_chars"]

            if res["status"] == "accepted":
                accepted_count += 1
            else:
                rejected_count += 1

            if max_att == 2:
                results_for_max_2.append(
                    {
                        "ticket_id": ticket_id,
                        "status": res["status"],
                        "attempts": res["attempts"],
                        "failure_reason": res["failure_reason"],
                        "issue_type": res["issue_type"],
                        "urgency": res["urgency"],
                    }
                )
                if res["status"] == "accepted":
                    accepted_results_max_2.append(
                        (res["issue_type"], t["category"])
                    )

        mean_attempts = round(total_model_calls / 300.0, 4)
        tradeoff_rows.append(
            {
                "max_attempts": max_att,
                "accepted": accepted_count,
                "rejected": rejected_count,
                "mean_attempts": mean_attempts,
                "prompt_chars": total_prompt_chars_sum,
            }
        )

    # Write extraction_tradeoff.csv
    with open(
        os.path.join(outputs_dir, "extraction_tradeoff.csv"),
        mode="w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "max_attempts",
                "accepted",
                "rejected",
                "mean_attempts",
                "prompt_chars",
            ],
        )
        writer.writeheader()
        writer.writerows(tradeoff_rows)

    # Write extraction_results.csv (for max_attempts = 2)
    with open(
        os.path.join(outputs_dir, "extraction_results.csv"),
        mode="w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "ticket_id",
                "status",
                "attempts",
                "failure_reason",
                "issue_type",
                "urgency",
            ],
        )
        writer.writeheader()
        writer.writerows(results_for_max_2)

    # Calculate and write extraction_quality.json
    accepted_total = len(accepted_results_max_2)
    agreed_count = sum(
        1
        for issue_type, category in accepted_results_max_2
        if issue_type == category_to_issue_type(category)
    )
    issue_type_agreement = (
        round(agreed_count / accepted_total, 4) if accepted_total > 0 else 0.0
    )

    quality_data = {
        "accepted": accepted_total,
        "issue_type_agreement": issue_type_agreement,
    }

    with open(
        os.path.join(outputs_dir, "extraction_quality.json"),
        mode="w",
        encoding="utf-8",
    ) as f:
        json.dump(quality_data, f, indent=2)

    print("E1 Extraction pipeline complete. Generated files:")
    print(" - outputs/extraction_tradeoff.csv")
    print(" - outputs/extraction_results.csv")
    print(" - outputs/prompt_cleaning.json")
    print(" - outputs/extraction_quality.json")


if __name__ == "__main__":
    run_extraction_pipeline()
