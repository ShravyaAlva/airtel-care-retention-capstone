#!/usr/bin/env python3
"""Part B Task 1 & 2: Build constrained SQLite database and verify constraints"""
import sqlite3
import pandas as pd
import os
import json

def main():
    os.makedirs("outputs", exist_ok=True)

    # Create database (overwrite existing)
    if os.path.exists("data/care.db"):
        os.remove("data/care.db")  # Destroy old database to create fresh one

    con = sqlite3.connect("data/care.db")
    con.execute("PRAGMA foreign_keys = ON")
    cur = con.cursor()

    # Create tables directly (simpler than reading schema file)
    cur.execute("""
        CREATE TABLE plans (
            plan_id TEXT PRIMARY KEY,
            plan_name TEXT NOT NULL UNIQUE,
            line TEXT NOT NULL,
            monthly_price_inr INTEGER NOT NULL,
            data_cap_gb INTEGER NOT NULL
        )
    """)

    cur.execute("""
        CREATE TABLE subscribers (
            subscriber_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            phone TEXT NOT NULL UNIQUE,
            city TEXT NOT NULL,
            plan_id TEXT NOT NULL,
            contract TEXT NOT NULL,
            tenure_months INTEGER NOT NULL,
            monthly_charges_inr REAL NOT NULL,
            support_calls_30d INTEGER NOT NULL DEFAULT 0,
            autopay INTEGER NOT NULL,
            signup_date TEXT,
            cancellation_reason TEXT,
            retention_offer_declined INTEGER NOT NULL,
            churned INTEGER NOT NULL,
            country TEXT NOT NULL DEFAULT 'India',
            FOREIGN KEY (plan_id) REFERENCES plans(plan_id)
        )
    """)

    cur.execute("""
        CREATE TABLE agents (
            agent_id TEXT PRIMARY KEY,
            agent_name TEXT NOT NULL,
            city TEXT NOT NULL,
            hours_before REAL NOT NULL,
            hours_after REAL NOT NULL
        )
    """)

    cur.execute("""
        CREATE TABLE tickets (
            ticket_id TEXT PRIMARY KEY,
            subscriber_id TEXT NOT NULL,
            created_at TEXT NOT NULL,
            category TEXT NOT NULL,
            channel TEXT NOT NULL,
            priority TEXT NOT NULL,
            city TEXT,
            agent_id TEXT NOT NULL,
            resolution_hours REAL,
            text TEXT NOT NULL,
            FOREIGN KEY (subscriber_id) REFERENCES subscribers(subscriber_id),
            FOREIGN KEY (agent_id) REFERENCES agents(agent_id)
        )
    """)

    cur.execute("""
        CREATE TABLE monthly_usage (
            subscriber_id TEXT NOT NULL,
            month TEXT NOT NULL,
            data_gb REAL NOT NULL,
            PRIMARY KEY (subscriber_id, month),
            FOREIGN KEY (subscriber_id) REFERENCES subscribers(subscriber_id)
        )
    """)

    con.commit()

    # Load plans
    df_plans = pd.read_csv("data/plans.csv")
    for _, r in df_plans.iterrows():
        cur.execute("INSERT INTO plans VALUES (?, ?, ?, ?, ?)",
                    (r["plan_id"], r["plan_name"], r["line"], r["monthly_price_inr"], r["data_cap_gb"]))
    print(f"Plans: {len(df_plans)}")

    # Load clean subscribers
    df_subs = pd.read_csv("data/clean/subscribers.csv")
    for _, r in df_subs.iterrows():
        autopay_val = 1 if r["autopay"] == "Yes" else 0
        cur.execute("""INSERT INTO subscribers
            (subscriber_id, name, phone, city, plan_id, contract, tenure_months,
             monthly_charges_inr, support_calls_30d, autopay, signup_date,
             cancellation_reason, retention_offer_declined, churned, country)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (r["subscriber_id"], r["name"], r["phone"], r["city"], r["plan_id"],
             r["contract"], r["tenure_months"], r["monthly_charges_inr"], r["support_calls_30d"],
             autopay_val, r["signup_date"] if pd.notna(r["signup_date"]) else None,
             r["cancellation_reason"] if pd.notna(r["cancellation_reason"]) else None,
             r["retention_offer_declined"], r["churned"], "India"))
    print(f"Subscribers: {len(df_subs)}")

    # Load agents
    df_agents = pd.read_csv("data/agents.csv")
    for _, r in df_agents.iterrows():
        cur.execute("INSERT INTO agents VALUES (?, ?, ?, ?, ?)",
                    (r["agent_id"], r["agent_name"], r["city"], r["hours_before"], r["hours_after"]))
    print(f"Agents: {len(df_agents)}")

    # Load tickets
    df_tickets = pd.read_csv("data/clean/tickets.csv")
    for _, r in df_tickets.iterrows():
        resolution = r["resolution_hours"] if pd.notna(r["resolution_hours"]) else None
        city = r["city"] if pd.notna(r["city"]) else None
        cur.execute("""INSERT INTO tickets
            (ticket_id, subscriber_id, created_at, category, channel, priority,
             city, agent_id, resolution_hours, text)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (r["ticket_id"], r["subscriber_id"], r["created_at"], r["category"],
             r["channel"], r["priority"], city, r["agent_id"], resolution, r["text"]))
    print(f"Tickets: {len(df_tickets)}")

    # Load monthly usage
    df_usage = pd.read_csv("data/clean/monthly_usage.csv")
    for _, r in df_usage.iterrows():
        cur.execute("INSERT INTO monthly_usage VALUES (?, ?, ?)",
                    (r["subscriber_id"], r["month"], r["data_gb"]))
    print(f"Usage rows: {len(df_usage)}")

    con.commit()

    # Write db_counts.csv
    counts = []
    for table in ["plans", "subscribers", "agents", "tickets", "monthly_usage"]:
        cur.execute(f"SELECT COUNT(*) FROM {table}")
        counts.append({"table": table, "rows": cur.fetchone()[0]})
    pd.DataFrame(counts).to_csv("outputs/db_counts.csv", index=False)
    print("db_counts.csv written")

    # Constraint tests
    constraint_tests = []

    # Test 1: fk_unknown_plan (plan_id P99 doesn't exist)
    raised = False
    message = ""
    try:
        cur.execute("""INSERT INTO subscribers
            (subscriber_id, name, phone, city, plan_id, contract, tenure_months,
             monthly_charges_inr, support_calls_30d, autopay, signup_date,
             cancellation_reason, retention_offer_declined, churned, country)
            VALUES ('TEST01', 'Test User', '9999999991', 'Delhi', 'P99', 'month-to-month',
                    12, 299, 0, 0, NULL, NULL, 0, 0, 'India')""")
    except sqlite3.IntegrityError as e:
        raised = True
        message = str(e)
    constraint_tests.append({"test": "fk_unknown_plan", "raised": raised, "message": message})

    # Test 2: pk_duplicate (S0001 already exists)
    raised = False
    message = ""
    try:
        cur.execute("""INSERT INTO subscribers
            (subscriber_id, name, phone, city, plan_id, contract, tenure_months,
             monthly_charges_inr, support_calls_30d, autopay, signup_date,
             cancellation_reason, retention_offer_declined, churned, country)
            VALUES ('S0001', 'Duplicate', '9888888888', 'Mumbai', 'P01', 'month-to-month',
                    24, 299, 0, 0, NULL, NULL, 0, 0, 'India')""")
    except sqlite3.IntegrityError as e:
        raised = True
        message = str(e)
    constraint_tests.append({"test": "pk_duplicate", "raised": raised, "message": message})

    # Test 3: unique_phone (phone already exists)
    raised = False
    message = ""
    try:
        cur.execute("""INSERT INTO subscribers
            (subscriber_id, name, phone, city, plan_id, contract, tenure_months,
             monthly_charges_inr, support_calls_30d, autopay, signup_date,
             cancellation_reason, retention_offer_declined, churned, country)
            VALUES ('S9999', 'Duplicate Phone', '9035440185', 'Delhi', 'P01', 'month-to-month',
                    24, 299, 0, 0, NULL, NULL, 0, 0, 'India')""")
    except sqlite3.IntegrityError as e:
        raised = True
        message = str(e)
    constraint_tests.append({"test": "unique_phone", "raised": raised, "message": message})

    # Test 4: not_null_name (name is NULL)
    raised = False
    message = ""
    try:
        cur.execute("""INSERT INTO subscribers
            (subscriber_id, name, phone, city, plan_id, contract, tenure_months,
             monthly_charges_inr, support_calls_30d, autopay, signup_date,
             cancellation_reason, retention_offer_declined, churned, country)
            VALUES ('S8888', NULL, '9888888887', 'Kolkata', 'P01', 'month-to-month',
                    24, 299, 0, 0, NULL, NULL, 0, 0, 'India')""")
    except sqlite3.IntegrityError as e:
        raised = True
        message = str(e)
    constraint_tests.append({"test": "not_null_name", "raised": raised, "message": message})

    # Test 5: fk_unknown_subscriber (ticket for non-existent subscriber)
    raised = False
    message = ""
    try:
        cur.execute("INSERT INTO tickets VALUES ('T9999', 'S9999', '2026-10-01T10:00:00', 'billing', 'app', 'Low', NULL, 'A01', 1.5, 'test')")
    except sqlite3.IntegrityError as e:
        raised = True
        message = str(e)
    constraint_tests.append({"test": "fk_unknown_subscriber", "raised": raised, "message": message})

    # Test 6: defaults
    raised = False
    message = ""
    try:
        cur.execute("""INSERT INTO subscribers
            (subscriber_id, name, phone, city, plan_id, contract, tenure_months,
             monthly_charges_inr, autopay, churned)
            VALUES ('S7777', 'Defaults Test', '9888888886', 'Delhi', 'P01', 'month-to-month',
                    24, 299, 0, 0)""")
        cur.execute("SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = 'S7777'")
        row = cur.fetchone()
        if row[0] != 'India' or row[1] != 0:
            message = f"defaults wrong: country={row[0]}, support_calls_30d={row[1]}"
        else:
            message = "country=India;support_calls_30d=0"
    except sqlite3.IntegrityError as e:
        raised = True
        message = str(e)

    constraint_tests.append({"test": "defaults", "raised": raised, "message": message})

    pd.DataFrame(constraint_tests).to_csv("outputs/constraint_tests.csv", index=False)
    con.commit()
    con.close()

    print("Database built successfully")
    print("db_counts.csv written")
    print("constraint_tests.csv written")


if __name__ == "__main__":
    main()