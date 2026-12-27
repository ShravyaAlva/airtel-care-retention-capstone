"""Part E5: Priority Queue and Decision Memo for Airtel Care and Retention Desk.

Implements two-tiered priority queue ordering (urgency-only vs. risk-aware)
and evaluates churn rates / lift for decision memo formulation.

Uses verified input files and schemas from E5 assignment.
"""

import csv
import json
import os
from pathlib import Path

import pandas as pd


def load_subscriber_features(path="outputs/subscriber_features.csv"):
    """Load the cleaned subscriber features CSV."""
    df = pd.read_csv(path)
    return df


def load_tickets(path="data/clean/tickets.csv"):
    """Load ticket data with priority and other info."""
    df = pd.read_csv(path)
    return df


def load_extraction_results(path="outputs/extraction_results.csv"):
    """Load extraction results and filter to accepted rows."""
    df = pd.read_csv(path)
    accepted = df[df["status"] == "accepted"]
    return accepted[["ticket_id", "urgency", "issue_type"]].copy()


def load_churn_scores(path="outputs/churn_scores.csv"):
    """Load churn probability scores."""
    df = pd.read_csv(path)
    return df


def load_chosen_threshold(path="outputs/chosen_threshold.json"):
    """Load the optimal threshold T from Part D."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["optimal_threshold"]


def assign_risk_band(churn_probability, T):
    """Assign risk band based on churn probability and threshold T.

    High if churn_probability >= T
    Medium if churn_probability >= T/2 and below T
    Low otherwise
    """
    if churn_probability >= T:
        return "high"
    elif churn_probability >= T / 2:
        return "medium"
    else:
        return "low"


def main():
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # Step 1: Load accepted extractions from extraction_results.csv
    accepted = load_extraction_results()
    print(f"Accepted extractions: {len(accepted)}")

    if len(accepted) < 25:
        raise ValueError(
            f"Need at least 25 accepted extractions, got {len(accepted)}"
        )

    # Step 2: Join accepted extractions to tickets data using ticket_id
    tickets = load_tickets("data/clean/tickets.csv")
    merged = pd.merge(accepted, tickets, on="ticket_id", how="left")
    print(f"After ticket join: {len(merged)} rows")

    # Validate: all accepted extractions must have a matching ticket
    if merged["subscriber_id"].isna().any():
        missing_tickets = accepted["ticket_id"].unique()
        raise ValueError(
            f"Some accepted tickets missing from data/clean/tickets.csv: {missing_tickets}"
        )

    if len(merged) < 25:
        raise ValueError(
            f"Need at least 25 valid ticket joins, got {len(merged)}"
        )

    # Step 3: Join churn probabilities using subscriber_id
    churn_scores = load_churn_scores()
    merged = pd.merge(merged, churn_scores, on="subscriber_id", how="left")

    # Validate: all subscribers must have a churn probability
    if merged["churn_probability"].isna().any():
        missing_subs = merged[merged["churn_probability"].isna()][
            "subscriber_id"
        ].unique()
        raise ValueError(
            f"Some subscribers missing from churn_scores.csv: {missing_subs}"
        )

    print(f"After churn score join: {len(merged)} rows")

    if len(merged) < 25:
        raise ValueError(
            f"Need at least 25 valid churn score joins, got {len(merged)}"
        )

    # Step 4: Read threshold T from chosen_threshold.json
    T = load_chosen_threshold()
    print(f"Using threshold T = {T}")

    # Step 5: Assign risk bands exactly per the assignment rule
    merged["risk_band"] = merged["churn_probability"].apply(
        lambda p: assign_risk_band(p, T)
    )

    # Step 6: Define urgency order for sorting (use extracted urgency directly)
    # Do not derive urgency from ticket priority
    urgency_order = {"urgent": 3, "normal": 2, "low": 1}
    merged["urgency_rank"] = merged["urgency"].map(urgency_order)

    # Validate: all urgency values must be in the order map
    if merged["urgency_rank"].isna().any():
        missing_urgency = merged[merged["urgency_rank"].isna()]["urgency"].unique()
        raise ValueError(
            f"Some urgency values not in expected map: {missing_urgency}"
        )

    # Step 7: Define risk band order for sorting
    risk_band_order = {"high": 3, "medium": 2, "low": 1}
    merged["risk_band_rank"] = merged["risk_band"].map(risk_band_order)

    # Step 8: Create urgency-only queue (top 25 by sort order)
    # Sort: urgency (urgent > normal > low), then created_at ascending, then ticket_id ascending
    urgency_only_sorted = merged.sort_values(
        by=["urgency_rank", "created_at", "ticket_id"],
        ascending=[False, True, True],
    )
    urgency_only_queue = urgency_only_sorted.head(25).copy()

    # Step 9: Create risk-aware queue (top 25 by sort order)
    # Sort: urgency (urgent > normal > low), then risk band (High > Medium > Low),
    # then created_at ascending, then ticket_id ascending
    risk_aware_sorted = merged.sort_values(
        by=["urgency_rank", "risk_band_rank", "created_at", "ticket_id"],
        ascending=[False, False, True, True],
    )
    risk_aware_queue = risk_aware_sorted.head(25).copy()

    # Step 11: Load subscriber features for evaluation
    subscriber_features = load_subscriber_features("outputs/subscriber_features.csv")

    # Step 12: Evaluate base churn rate (mean of churned across full subscriber table)
    base_churn_rate = float(subscriber_features["churned"].mean())

    # Step 13: Evaluate urgency-only queue churn rate using distinct subscribers
    urgency_only_subs = urgency_only_queue["subscriber_id"].unique()
    urgency_only_distinct_subscribers = len(urgency_only_subs)
    urgency_only_churn_rate = float(
        subscriber_features[
            subscriber_features["subscriber_id"].isin(urgency_only_subs)
        ]["churned"].mean()
    )

    # Step 14: Evaluate risk-aware queue churn rate using distinct subscribers
    risk_aware_subs = risk_aware_queue["subscriber_id"].unique()
    risk_aware_distinct_subscribers = len(risk_aware_subs)
    risk_aware_churn_rate = float(
        subscriber_features[
            subscriber_features["subscriber_id"].isin(risk_aware_subs)
        ]["churned"].mean()
    )

    # Step 15: Compute risk-aware lift
    if base_churn_rate > 0:
        risk_aware_lift = risk_aware_churn_rate / base_churn_rate
    else:
        risk_aware_lift = 0.0

    # Step 16: Count urgency-only Low-risk tickets
    urgency_only_low_band_tickets = int(
        (urgency_only_queue["risk_band"] == "low").sum()
    )

    # Step 17: Write priority_queue.csv (risk-aware queue, exactly 25 rows)
    # Columns in this order: ticket_id, subscriber_id, urgency, issue_type, risk_band, churn_probability
    output_cols = ["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band", "churn_probability"]
    priority_queue = risk_aware_queue[output_cols]

    # Validate exact row count
    if len(priority_queue) != 25:
        raise ValueError(
            f"priority_queue.csv must have exactly 25 rows, got {len(priority_queue)}"
        )

    priority_queue.to_csv("outputs/priority_queue.csv", index=False)
    print(f"Wrote priority_queue.csv with exactly 25 rows")

    # Step 18: Write queue_evaluation.json with the required keys
    evaluation = {
        "base_churn_rate": round(base_churn_rate, 4),
        "urgency_only_distinct_subscribers": urgency_only_distinct_subscribers,
        "urgency_only_churn_rate": round(urgency_only_churn_rate, 4),
        "risk_aware_distinct_subscribers": risk_aware_distinct_subscribers,
        "risk_aware_churn_rate": round(risk_aware_churn_rate, 4),
        "risk_aware_lift": round(risk_aware_lift, 4),
        "urgency_only_low_band_tickets": urgency_only_low_band_tickets,
    }

    with open("outputs/queue_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(evaluation, f, indent=2)

    # Step 18: Report results
    print("\nE5 Priority Queue pipeline complete.")
    print("\nDecision memo metrics:")
    for k, v in evaluation.items():
        print(f"  {k}: {v}")

    print(f"\nPriority queue CSV: outputs/priority_queue.csv ({len(priority_queue)} rows)")
    print(f"Queue evaluation JSON: outputs/queue_evaluation.json")

    # Final validation
    assert len(priority_queue) == 25, "priority_queue.csv must have exactly 25 rows"
    print("\nValidation passed: all E5 output requirements met.")


if __name__ == "__main__":
    main()