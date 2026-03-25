from __future__ import annotations

"""
Local inbox analysis engine — no AI required.

Scans Gmail metadata, groups by sender/domain, detects patterns,
and generates cleanup suggestions. All processing is local and free.
"""

import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parseaddr, parsedate_to_datetime

import gmail_client as gmail


# ── Data classes ─────────────────────────────────────────────────────────────


@dataclass
class SenderStats:
    email: str
    domain: str
    display_name: str
    count: int = 0
    unread_count: int = 0
    bulk_count: int = 0
    sample_subjects: list[str] = field(default_factory=list)
    oldest_date: str = ""
    newest_date: str = ""
    message_ids: list[str] = field(default_factory=list)


@dataclass
class CleanupSuggestion:
    category: str
    query: str
    estimated_count: int
    confidence: str  # "high", "medium", "low"
    reason: str
    sample_subjects: list[str] = field(default_factory=list)


@dataclass
class InboxAnalysis:
    email_address: str = ""
    total_messages: int = 0
    inbox_total: int = 0
    inbox_unread: int = 0
    category_counts: dict[str, int] = field(default_factory=dict)
    top_senders: list[SenderStats] = field(default_factory=list)
    suggestions: list[CleanupSuggestion] = field(default_factory=list)
    scan_timestamp: str = ""


# ── Quick-search categories (mirrors app.py) ────────────────────────────────

QUICK_SEARCHES = {
    "Old Promotions": "category:promotions older_than:30d -is:starred",
    "Unread Promos": "is:unread category:promotions -is:starred",
    "Newsletters": "subject:newsletter older_than:30d -is:starred",
    "No-Reply Senders": "from:noreply older_than:30d -is:starred",
    "Social Alerts": (
        "(from:linkedin OR from:twitter OR from:facebook) older_than:14d -is:starred"
    ),
    "Bulk Email": "has:list-unsubscribe older_than:60d -is:starred",
}

# Patterns that strongly suggest automated/marketing senders
_JUNK_DOMAIN_PATTERNS = re.compile(
    r"(noreply|no-reply|newsletter|marketing|promo|notify|alerts?|updates?|info@|mailer|bulk)",
    re.IGNORECASE,
)


# ── Helpers ──────────────────────────────────────────────────────────────────


def extract_sender_domain(from_header: str) -> tuple[str, str, str]:
    """
    Parse a From header into (display_name, email, domain).
    Handles: "Name <email@domain.com>", "email@domain.com", malformed strings.
    """
    display_name, email_addr = parseaddr(from_header)
    email_addr = email_addr.lower().strip()
    if "@" in email_addr:
        domain = email_addr.split("@", 1)[1]
    else:
        domain = email_addr or "unknown"
    return display_name, email_addr, domain


def _parse_date_safe(date_str: str) -> datetime | None:
    """Try to parse an email Date header; return None on failure."""
    if not date_str:
        return None
    try:
        return parsedate_to_datetime(date_str)
    except Exception:
        return None


# ── Core scanning ────────────────────────────────────────────────────────────


def scan_top_senders(
    service, query: str = "in:inbox", max_messages: int = 500
) -> list[SenderStats]:
    """
    Fetch metadata for recent inbox messages and group by sender.
    Uses batch API for speed. Returns sorted by count descending.
    """
    # Step 1: Get message IDs (fast — no metadata)
    msg_ids = gmail.list_message_ids(service, query=query, max_results=max_messages)
    if not msg_ids:
        return []

    # Step 2: Batch-fetch metadata
    messages = gmail.batch_get_metadata(service, msg_ids)

    # Step 3: Group by sender email
    sender_map: dict[str, SenderStats] = {}
    for msg in messages:
        if "error" in msg:
            continue

        from_header = msg.get("from", "")
        display_name, email_addr, domain = extract_sender_domain(from_header)
        key = email_addr or domain

        if key not in sender_map:
            sender_map[key] = SenderStats(
                email=email_addr,
                domain=domain,
                display_name=display_name,
            )

        stats = sender_map[key]
        stats.count += 1
        stats.message_ids.append(msg["id"])

        labels = msg.get("labels", [])
        if "UNREAD" in labels:
            stats.unread_count += 1
        if msg.get("is_bulk"):
            stats.bulk_count += 1

        subject = msg.get("subject", "")
        if subject and len(stats.sample_subjects) < 5:
            stats.sample_subjects.append(subject)

        parsed_date = _parse_date_safe(msg.get("date", ""))
        if parsed_date:
            date_iso = parsed_date.isoformat()
            if not stats.oldest_date or date_iso < stats.oldest_date:
                stats.oldest_date = date_iso
            if not stats.newest_date or date_iso > stats.newest_date:
                stats.newest_date = date_iso

    # Sort by count descending
    return sorted(sender_map.values(), key=lambda s: s.count, reverse=True)


# ── Heuristic suggestions ───────────────────────────────────────────────────


def find_cleanup_opportunities(
    sender_stats: list[SenderStats],
) -> list[CleanupSuggestion]:
    """
    Apply heuristics to sender stats and generate cleanup suggestions.
    Each suggestion includes a ready-to-use Gmail query.
    """
    suggestions: list[CleanupSuggestion] = []
    seen_queries: set[str] = set()

    for stats in sender_stats:
        # High confidence: bulk sender with many old emails
        if stats.bulk_count >= 5 and stats.count >= 5:
            query = f"from:{stats.email} has:list-unsubscribe -is:starred"
            if query not in seen_queries:
                seen_queries.add(query)
                suggestions.append(CleanupSuggestion(
                    category="Bulk sender",
                    query=query,
                    estimated_count=stats.count,
                    confidence="high",
                    reason=f"{stats.count} bulk emails from {stats.domain}",
                    sample_subjects=stats.sample_subjects[:3],
                ))

        # High confidence: many unread from same sender
        if stats.unread_count >= 20 and stats.count >= 20:
            query = f"from:{stats.email} is:unread -is:starred"
            if query not in seen_queries:
                seen_queries.add(query)
                suggestions.append(CleanupSuggestion(
                    category="Unread pile-up",
                    query=query,
                    estimated_count=stats.unread_count,
                    confidence="high",
                    reason=(
                        f"{stats.unread_count} unread emails from {stats.domain} "
                        f"(never opened)"
                    ),
                    sample_subjects=stats.sample_subjects[:3],
                ))

        # Medium confidence: automated sender pattern in email address
        if _JUNK_DOMAIN_PATTERNS.search(stats.email) and stats.count >= 3:
            query = f"from:{stats.email} -is:starred"
            if query not in seen_queries:
                seen_queries.add(query)
                suggestions.append(CleanupSuggestion(
                    category="Automated sender",
                    query=query,
                    estimated_count=stats.count,
                    confidence="medium",
                    reason=f"{stats.count} emails from automated sender {stats.email}",
                    sample_subjects=stats.sample_subjects[:3],
                ))

        # Medium confidence: high-volume sender (all bulk)
        if stats.count >= 10 and stats.bulk_count == stats.count:
            query = f"from:{stats.email} -is:starred"
            if query not in seen_queries:
                seen_queries.add(query)
                suggestions.append(CleanupSuggestion(
                    category="High-volume bulk",
                    query=query,
                    estimated_count=stats.count,
                    confidence="medium",
                    reason=(
                        f"All {stats.count} emails from {stats.domain} are bulk/marketing"
                    ),
                    sample_subjects=stats.sample_subjects[:3],
                ))

    # Sort: high confidence first, then by estimated count
    confidence_order = {"high": 0, "medium": 1, "low": 2}
    suggestions.sort(
        key=lambda s: (confidence_order.get(s.confidence, 9), -s.estimated_count)
    )

    return suggestions


# ── Orchestrator ─────────────────────────────────────────────────────────────


def analyze_inbox(service, max_scan: int = 200) -> InboxAnalysis:
    """
    Run a full inbox analysis: profile, category counts, sender scan, suggestions.
    All local — no AI calls.
    """
    analysis = InboxAnalysis(
        scan_timestamp=datetime.now(timezone.utc).isoformat(),
    )

    # Profile info
    profile = gmail.get_profile(service)
    analysis.email_address = profile.get("emailAddress", "")
    analysis.total_messages = profile.get("messagesTotal", 0)

    # Inbox counts
    try:
        inbox_info = gmail.get_label_info(service, "INBOX")
        analysis.inbox_total = inbox_info.get("messagesTotal", 0)
        analysis.inbox_unread = inbox_info.get("messagesUnread", 0)
    except Exception:
        pass

    # Category counts
    for label, query in QUICK_SEARCHES.items():
        try:
            analysis.category_counts[label] = gmail.count_messages(service, query)
        except Exception:
            analysis.category_counts[label] = 0

    # Sender scan
    analysis.top_senders = scan_top_senders(service, max_messages=max_scan)

    # Generate suggestions from sender data
    analysis.suggestions = find_cleanup_opportunities(analysis.top_senders)

    return analysis
