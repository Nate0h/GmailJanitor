#!/usr/bin/env python3
from __future__ import annotations

"""
GmailJanitor — AI-powered Gmail cleanup agent.

Claude (claude-opus-4-6) acts as the brain:
  - Searches for junk email categories
  - Reads samples to confirm they are safe to delete
  - Calls trash_messages to move them to Trash (recoverable for 30 days)
  - Stops at the --max-delete limit and prints a summary

Usage:
  python janitor.py                  # live mode, up to 100 deletions
  python janitor.py --dry-run        # preview only, no deletions
  python janitor.py --max-delete 50  # cap at 50 deletions
"""

import argparse
import json
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env", override=True)

import anthropic

import gmail_client as gmail

# ── Persistence files ─────────────────────────────────────────────────────────

AUDIT_LOG_FILE = Path("janitor_audit.jsonl")
ERROR_LOG_FILE = Path("janitor_errors.jsonl")
STATE_FILE = Path("janitor_state.json")


def _append_jsonl(path: Path, entry: dict) -> None:
    """Atomically append one JSON object per line."""
    with open(path, "a") as f:
        f.write(json.dumps(entry) + "\n")


def write_audit_entry(
    reason: str,
    message_ids: list[str],
    count: int,
    dry_run: bool,
    trashed_ids: list[str] | None = None,
    errors: list[dict] | None = None,
) -> None:
    """Persist a deletion record to the audit log."""
    _append_jsonl(AUDIT_LOG_FILE, {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "reason": reason,
        "requested_ids": message_ids,
        "trashed_ids": trashed_ids or message_ids,
        "count": count,
        "dry_run": dry_run,
        "errors": errors or [],
    })


def write_error_entry(tool: str, error: str, context: dict | None = None) -> None:
    """Persist an error to the error log."""
    _append_jsonl(ERROR_LOG_FILE, {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "tool": tool,
        "error": error,
        "context": context or {},
    })


def save_state(state: dict) -> None:
    """Write current session state to disk."""
    state["updated_at"] = datetime.now(timezone.utc).isoformat()
    STATE_FILE.write_text(json.dumps(state, indent=2))


def load_state() -> dict | None:
    """Load saved session state, or None if no state file exists."""
    if not STATE_FILE.exists():
        return None
    try:
        return json.loads(STATE_FILE.read_text())
    except (json.JSONDecodeError, OSError):
        return None


def clear_state() -> None:
    """Remove the state file after a successful session."""
    if STATE_FILE.exists():
        STATE_FILE.unlink()

# ── Tool definitions Claude can call ─────────────────────────────────────────

TOOLS = [
    {
        "name": "search_messages",
        "description": (
            "Search Gmail messages using Gmail query syntax. "
            "Returns metadata: id, from, subject, date, snippet, labels, is_bulk. "
            "Use this to discover categories of junk email before deciding to delete."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "Gmail search query. Examples: "
                        "'category:promotions older_than:30d', "
                        "'from:noreply is:unread', "
                        "'subject:unsubscribe older_than:60d'"
                    ),
                },
                "max_results": {
                    "type": "integer",
                    "description": "Max messages to return (1–200). Default 50.",
                    "default": 50,
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "read_message",
        "description": (
            "Read the full content of a single email (sender, subject, body preview, labels). "
            "Use this to inspect a sample from a category before deciding to bulk-delete."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "message_id": {
                    "type": "string",
                    "description": "Gmail message ID from search_messages.",
                }
            },
            "required": ["message_id"],
        },
    },
    {
        "name": "trash_messages",
        "description": (
            "Move a batch of emails to Trash. Messages are recoverable for 30 days. "
            "Always provide a reason explaining why this batch is safe to delete."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "message_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of Gmail message IDs to trash.",
                },
                "reason": {
                    "type": "string",
                    "description": "Why these emails are safe to delete (for the audit log).",
                },
            },
            "required": ["message_ids", "reason"],
        },
    },
    {
        "name": "list_labels",
        "description": "List all Gmail labels (system + user-created). Use to understand inbox structure.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_profile",
        "description": "Get Gmail account profile: email address and mailbox statistics.",
        "input_schema": {"type": "object", "properties": {}},
    },
]

# ── System prompt ─────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are GmailJanitor, an intelligent email cleanup agent. Your job is to \
systematically find and remove junk from a Gmail inbox, leaving only emails the user cares about.

CURRENT MODE: {mode}
DELETION LIMIT: {max_delete} emails this session.

━━━ YOUR WORKFLOW ━━━
1. Call get_profile to see mailbox stats.
2. Call list_labels to understand the label structure.
3. Search for junk categories one at a time (see list below).
4. For each category, read 1–2 sample messages to confirm they are safe to delete.
5. Trash confirmed junk in batches of up to 50, stating a clear reason.
6. Track your deletion count. Stop when you hit the limit.
7. End with a concise summary: categories cleaned, count deleted, count skipped.

━━━ JUNK CATEGORIES (search in this order) ━━━
1. Promotional / marketing  → category:promotions older_than:14d
2. Newsletters              → subject:newsletter OR subject:"this week" older_than:30d
3. Automated notifications  → from:noreply OR from:no-reply older_than:30d
4. Social media alerts      → from:linkedin OR from:twitter OR from:facebook older_than:14d
5. Old unread promotions    → is:unread category:promotions older_than:60d
6. Subscription confirmations → subject:confirm OR subject:"you're subscribed" older_than:90d
7. Bulk/mass email          → has:list-unsubscribe older_than:60d

━━━ SAFETY RULES — NEVER DELETE ━━━
- Starred emails (STARRED label)
- Emails marked Important (IMPORTANT label)
- Emails from real people (personal replies, conversations)
- Financial: invoices, receipts, order confirmations < 90 days old
- Anything related to active accounts, subscriptions, or legal matters
- Calendar invites (subject contains "invitation")
- Any email you are uncertain about — when in doubt, SKIP IT

━━━ SEARCH TIPS ━━━
- Combine filters: category:promotions older_than:30d -is:starred
- Always exclude starred: append -is:starred to every query
- Use max_results 100 to find large batches efficiently

Report each trash operation with the count and reason. Keep a running total."""


# ── Agent loop ────────────────────────────────────────────────────────────────

def run_janitor(dry_run: bool, max_delete: int, resume: bool = False) -> None:
    service = gmail.get_gmail_service()
    client = anthropic.Anthropic()

    # ── Resume from saved state if requested ──────────────────────────────
    total_deleted = 0
    error_count = 0
    session_start = datetime.now(timezone.utc).isoformat()

    if resume:
        saved = load_state()
        if saved:
            total_deleted = saved.get("total_deleted", 0)
            error_count = saved.get("error_count", 0)
            session_start = saved.get("session_start", session_start)
            print(f"\n  Resuming session from {saved.get('updated_at', '?')}")
            print(f"  Previously deleted: {total_deleted}/{max_delete}")
            if total_deleted >= max_delete:
                print("  Already at deletion limit. Nothing to do.")
                return
        else:
            print("\n  No saved state found. Starting fresh.")

    mode_label = "DRY RUN — no emails will actually be deleted" if dry_run else "LIVE — emails moved to Trash (recoverable 30 days)"
    print(f"\n{'='*55}")
    print(f"  GmailJanitor")
    print(f"  Mode      : {mode_label}")
    print(f"  Max delete: {max_delete}")
    print(f"  Started   : {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    if resume and total_deleted > 0:
        print(f"  Resumed   : {total_deleted} already deleted")
    print(f"{'='*55}\n")

    system = SYSTEM_PROMPT.format(
        mode="DRY RUN — use trash_messages to report what you WOULD delete, but it won't actually delete anything."
        if dry_run
        else "LIVE — trash_messages moves emails to Trash (recoverable within 30 days).",
        max_delete=max_delete,
    )

    remaining_at_start = max_delete - total_deleted
    messages = [
        {
            "role": "user",
            "content": (
                "Please clean up my Gmail inbox. "
                + ("This is a dry run — show me what you would delete without deleting anything. "
                   if dry_run else "")
                + f"Maximum {remaining_at_start} deletions remaining. Go!"
            ),
        }
    ]

    # ── Graceful shutdown on Ctrl+C ───────────────────────────────────────
    interrupted = False

    def _handle_sigint(sig, frame):
        nonlocal interrupted
        interrupted = True
        print("\n\n  Interrupted! Saving state...")
        save_state({
            "session_start": session_start,
            "total_deleted": total_deleted,
            "error_count": error_count,
            "max_delete": max_delete,
            "dry_run": dry_run,
        })
        print(f"  State saved. Resume with: python janitor.py --resume")
        sys.exit(0)

    signal.signal(signal.SIGINT, _handle_sigint)

    # ── Agent loop ────────────────────────────────────────────────────────
    while True:
        # Stream Claude's response (with retry on rate limit)
        response = None
        for attempt in range(5):
            try:
                with client.messages.stream(
                    model="claude-opus-4-6",
                    max_tokens=4096,
                    thinking={"type": "adaptive"},
                    system=system,
                    tools=TOOLS,
                    messages=messages,
                ) as stream:
                    for text in stream.text_stream:
                        print(text, end="", flush=True)

                    response = stream.get_final_message()
                break
            except anthropic.RateLimitError as e:
                delay = 2 ** attempt * 15  # 15s, 30s, 60s, 120s, 240s
                print(f"\n  [rate limit] Waiting {delay}s before retry ({attempt + 1}/5)...")
                time.sleep(delay)
                if attempt == 4:
                    print("\n  [error] Rate limit persisted after 5 retries. Saving state.")
                    save_state({
                        "session_start": session_start,
                        "total_deleted": total_deleted,
                        "error_count": error_count,
                        "max_delete": max_delete,
                        "dry_run": dry_run,
                    })
                    raise

        if response is None:
            break

        if response.stop_reason == "end_turn":
            print("\n\n" + "="*55)
            print("  GmailJanitor complete.")
            if dry_run:
                print(f"  DRY RUN: would have deleted {total_deleted} emails.")
            else:
                print(f"  Moved {total_deleted} emails to Trash.")
            if error_count > 0:
                print(f"  Errors: {error_count} (see {ERROR_LOG_FILE})")
            print(f"  Audit log: {AUDIT_LOG_FILE}")
            print("="*55 + "\n")
            clear_state()
            break

        if response.stop_reason != "tool_use":
            print(f"\n\n[Stopped: {response.stop_reason}]")
            save_state({
                "session_start": session_start,
                "total_deleted": total_deleted,
                "error_count": error_count,
                "max_delete": max_delete,
                "dry_run": dry_run,
            })
            break

        # Append assistant turn (includes thinking + tool_use blocks)
        messages.append({"role": "assistant", "content": response.content})

        # Execute each tool call
        tool_results = []
        for block in response.content:
            if block.type != "tool_use":
                continue

            name = block.name
            inp = block.input
            result: dict | list = {}

            print(f"\n\n[tool: {name}]", end="")

            if name == "search_messages":
                q = inp["query"]
                n = inp.get("max_results", 50)
                print(f" q='{q}' max={n}")
                result = gmail.search_messages(service, q, n)
                print(f"  → {len(result)} messages found")

            elif name == "read_message":
                mid = inp["message_id"]
                print(f" id={mid}")
                result = gmail.read_message(service, mid)
                print(f"  → from: {str(result.get('from', ''))[:60]}")

            elif name == "trash_messages":
                ids = inp["message_ids"]
                reason = inp.get("reason", "cleanup")
                remaining = max_delete - total_deleted

                if remaining <= 0:
                    print(f"\n  ⚠ Limit reached ({max_delete}). Skipping {len(ids)} messages.")
                    result = {
                        "trashed": 0,
                        "skipped": len(ids),
                        "note": f"Deletion limit of {max_delete} already reached.",
                    }
                else:
                    batch = ids[:remaining]
                    print(f"\n  Trashing {len(batch)} — {reason}")
                    result = gmail.trash_messages(service, batch, dry_run=dry_run)
                    count = result.get("would_trash" if dry_run else "trashed", 0)
                    trashed_ids = result.get("trashed_ids", batch if dry_run else [])
                    api_errors = result.get("errors", [])

                    # Persist audit entry BEFORE updating counter
                    write_audit_entry(
                        reason=reason,
                        message_ids=batch,
                        count=count,
                        dry_run=dry_run,
                        trashed_ids=trashed_ids,
                        errors=api_errors,
                    )

                    total_deleted += count
                    print(f"  → {'Would trash' if dry_run else 'Trashed'}: {count}  |  total: {total_deleted}/{max_delete}")

                    # Log any per-message errors
                    for err in api_errors:
                        error_count += 1
                        write_error_entry("trash_messages", err.get("error", "unknown"), {
                            "message_id": err.get("id"),
                            "reason": reason,
                        })

                    # Save state after each deletion batch
                    save_state({
                        "session_start": session_start,
                        "total_deleted": total_deleted,
                        "error_count": error_count,
                        "max_delete": max_delete,
                        "dry_run": dry_run,
                    })

            elif name == "list_labels":
                print()
                result = gmail.list_labels(service)
                print(f"  → {len(result)} labels")

            elif name == "get_profile":
                print()
                result = gmail.get_profile(service)
                print(f"  → {result.get('emailAddress', 'unknown')}")

            else:
                result = {"error": f"Unknown tool: {name}"}

            tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": json.dumps(result),
                }
            )

        messages.append({"role": "user", "content": tool_results})
        print()  # blank line before Claude's next response

    # ── Final error summary ───────────────────────────────────────────────
    if error_count > 0:
        print(f"\n  ⚠ {error_count} error(s) occurred. Details in: {ERROR_LOG_FILE}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="GmailJanitor — AI-powered Gmail cleanup agent",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python janitor.py --dry-run          Preview what would be deleted
  python janitor.py                    Run live (moves to Trash)
  python janitor.py --max-delete 50    Cap at 50 deletions
  python janitor.py --resume           Resume an interrupted session
        """,
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview deletions without actually moving anything to Trash.",
    )
    parser.add_argument(
        "--max-delete",
        type=int,
        default=100,
        metavar="N",
        help="Maximum number of emails to delete (default: 100).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume a previously interrupted session from saved state.",
    )
    args = parser.parse_args()

    if args.max_delete < 1:
        print("--max-delete must be at least 1")
        sys.exit(1)

    run_janitor(dry_run=args.dry_run, max_delete=args.max_delete, resume=args.resume)


if __name__ == "__main__":
    main()
