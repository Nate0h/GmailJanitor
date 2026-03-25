#!/usr/bin/env python3
from __future__ import annotations

"""
Validate Quick Search queries against the Gmail API.

Runs each query independently, prints result counts and sample subjects,
and flags any queries that return identical result sets.

Usage:
    python3 test_queries.py
"""

import gmail_client as gmail

QUICK_SEARCHES = {
    "Old Promotions": "category:promotions older_than:30d -is:starred",
    "Unread Promos": "is:unread category:promotions -is:starred",
    "Newsletters": "subject:newsletter older_than:30d -is:starred",
    "No-Reply Senders": "from:noreply older_than:30d -is:starred",
    "Social Alerts": "(from:linkedin OR from:twitter OR from:facebook) older_than:14d -is:starred",
    "Bulk Email": "has:list-unsubscribe older_than:60d -is:starred",
}

MAX_RESULTS = 50


def main():
    print("Connecting to Gmail...\n")
    service = gmail.get_gmail_service()

    profile = gmail.get_profile(service)
    print(f"Account: {profile.get('emailAddress', '?')}")
    print(f"Total messages: {profile.get('messagesTotal', '?')}")
    print(f"Total threads: {profile.get('threadsTotal', '?')}")

    # Inbox count
    try:
        inbox_info = gmail.get_label_info(service, "INBOX")
        print(f"Inbox messages: {inbox_info.get('messagesTotal', '?')}")
        print(f"Inbox unread: {inbox_info.get('messagesUnread', '?')}")
    except Exception as e:
        print(f"Inbox info error: {e}")
    print()

    results_by_query = {}
    ids_by_query = {}
    estimated_counts = {}

    print("=" * 70)
    for label, query in QUICK_SEARCHES.items():
        print(f"\n--- {label} ---")
        print(f"  Query: {query}")

        # Get estimated total count (not capped by max_results)
        try:
            est_count = gmail.count_messages(service, query)
            estimated_counts[label] = est_count
            print(f"  Estimated total: ~{est_count:,}")
        except Exception as e:
            estimated_counts[label] = None
            print(f"  Count error: {e}")

        results = gmail.search_messages(service, query, MAX_RESULTS)

        # Check for API errors
        if results and isinstance(results[0], dict) and "error" in results[0]:
            print(f"  ERROR: {results[0]['error']}")
            results_by_query[label] = []
            ids_by_query[label] = set()
            continue

        results_by_query[label] = results
        ids_by_query[label] = {r["id"] for r in results}

        print(f"  Fetched: {len(results)} (max {MAX_RESULTS})")

        # Show first 3 sample subjects
        for i, msg in enumerate(results[:3]):
            subj = msg.get("subject", "(no subject)")[:60]
            sender = msg.get("from", "?")[:40]
            print(f"    [{i+1}] {subj}")
            print(f"        from: {sender}")

        if len(results) > 3:
            print(f"    ... and {len(results) - 3} more")

    # Overlap analysis
    print("\n" + "=" * 70)
    print("\nOVERLAP ANALYSIS")
    print("-" * 40)

    labels = list(QUICK_SEARCHES.keys())
    for i, label_a in enumerate(labels):
        for label_b in labels[i + 1:]:
            ids_a = ids_by_query.get(label_a, set())
            ids_b = ids_by_query.get(label_b, set())
            if not ids_a and not ids_b:
                continue
            overlap = ids_a & ids_b
            if overlap:
                total = len(ids_a | ids_b)
                pct = len(overlap) / total * 100 if total > 0 else 0
                print(f"  {label_a} + {label_b}: {len(overlap)} shared ({pct:.0f}% overlap)")
            else:
                print(f"  {label_a} + {label_b}: no overlap")

    # Summary table
    print("\n" + "=" * 70)
    print("\nSUMMARY")
    print(f"{'Query':<25} {'~Total':>8}  {'Fetched':>8}  {'Unique IDs':>10}")
    print("-" * 55)
    for label in labels:
        est = estimated_counts.get(label)
        est_str = f"~{est:,}" if est is not None else "err"
        count = len(results_by_query.get(label, []))
        unique = len(ids_by_query.get(label, set()))
        print(f"{label:<25} {est_str:>8}  {count:>8}  {unique:>10}")

    # Flag identical result sets
    print()
    seen = {}
    for label in labels:
        frozen = frozenset(ids_by_query.get(label, set()))
        if frozen in seen and frozen:
            print(f"  WARNING: '{label}' returned IDENTICAL results to '{seen[frozen]}'")
        else:
            seen[frozen] = label

    print("\nDone.")


if __name__ == "__main__":
    main()
