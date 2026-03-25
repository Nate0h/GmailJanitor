from __future__ import annotations

"""
Surgical AI helpers using Claude Haiku for minimal token cost.

Two functions:
  - natural_language_to_query: Convert plain English → Gmail query (~$0.0003/call)
  - classify_emails_batch: Classify emails as keep/trash/review (~$0.005/batch)
"""

import json

import anthropic

MODEL = "claude-haiku-4-5-20251001"


def natural_language_to_query(
    user_text: str, labels: list[str] | None = None
) -> dict:
    """
    Single Haiku call to convert natural language into a Gmail search query.
    Returns {"query": "...", "explanation": "...", "warnings": [...]}.
    """
    client = anthropic.Anthropic()

    label_context = ""
    if labels:
        label_context = f"\nAvailable user labels: {', '.join(labels)}"

    response = client.messages.create(
        model=MODEL,
        max_tokens=300,
        system=(
            "You are a Gmail query syntax expert. Convert the user's natural language "
            "description into a valid Gmail search query.\n\n"
            "Gmail query operators:\n"
            "- from: to: subject: has:attachment has:list-unsubscribe\n"
            "- is:unread is:read is:starred label:\n"
            "- category:promotions category:social category:updates category:forums\n"
            "- older_than:Nd older_than:Nm older_than:Ny newer_than:\n"
            "- -is:starred (exclude starred)\n"
            "- OR for alternatives, () for grouping\n"
            f"{label_context}\n\n"
            "ALWAYS append -is:starred to protect starred emails.\n\n"
            "Return ONLY valid JSON: "
            '{"query": "...", "explanation": "...", "warnings": [...]}\n'
            "No markdown, no code fences, just the JSON object."
        ),
        messages=[{"role": "user", "content": user_text}],
    )

    text = response.content[0].text.strip()

    # Handle potential markdown code fences from the model
    if text.startswith("```"):
        lines = text.split("\n")
        # Remove first and last lines (code fences)
        lines = [l for l in lines if not l.startswith("```")]
        text = "\n".join(lines).strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {
            "query": "",
            "explanation": "Failed to parse AI response.",
            "warnings": [f"Raw response: {text[:200]}"],
        }


def classify_emails_batch(email_metadata: list[dict]) -> list[dict]:
    """
    Single Haiku call to classify a batch of emails as keep/trash/review.
    Sends compact metadata to minimize tokens.
    Returns [{"id": "...", "action": "trash|keep|review", "reason": "..."}].
    """
    if not email_metadata:
        return []

    client = anthropic.Anthropic()

    # Build compact representation — one line per email
    lines = []
    for msg in email_metadata:
        sender = msg.get("from", "unknown")[:60]
        subject = msg.get("subject", "")[:80]
        date = msg.get("date", "")[:20]
        bulk = "bulk" if msg.get("is_bulk") else ""
        lines.append(f'{msg["id"]} | {sender} | {subject} | {date} | {bulk}')

    email_block = "\n".join(lines)

    response = client.messages.create(
        model=MODEL,
        max_tokens=2048,
        system=(
            "You classify emails as 'trash', 'keep', or 'review'.\n\n"
            "Rules:\n"
            "- trash: Marketing, newsletters, automated notifications, bulk mail, "
            "old promotions, social media alerts\n"
            "- keep: Personal emails, financial (invoices/receipts), calendar invites, "
            "account security, anything from a real person\n"
            "- review: Uncertain — could be either\n\n"
            "Input: one email per line as: id | sender | subject | date | bulk\n\n"
            "Return ONLY a JSON array: "
            '[{"id": "...", "action": "trash|keep|review", "reason": "..."}]\n'
            "No markdown, no code fences, just the JSON array. "
            "Keep reasons to 5 words max."
        ),
        messages=[{"role": "user", "content": email_block}],
    )

    text = response.content[0].text.strip()

    if text.startswith("```"):
        lines_raw = text.split("\n")
        lines_raw = [l for l in lines_raw if not l.startswith("```")]
        text = "\n".join(lines_raw).strip()

    try:
        result = json.loads(text)
        if isinstance(result, list):
            return result
        return []
    except json.JSONDecodeError:
        return [{"id": "error", "action": "review", "reason": f"Parse error: {text[:100]}"}]
