"""
Gmail API client — authentication and all Gmail operations.
Handles OAuth2 flow, message search, read, and trash.
"""

import base64
import sys
from pathlib import Path

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

SCOPES = ["https://www.googleapis.com/auth/gmail.modify"]
CREDENTIALS_FILE = Path("credentials.json")
TOKEN_FILE = Path("token.json")


def get_gmail_service():
    """Authenticate via OAuth2 and return an authorized Gmail API service."""
    creds = None

    if TOKEN_FILE.exists():
        creds = Credentials.from_authorized_user_file(str(TOKEN_FILE), SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not CREDENTIALS_FILE.exists():
                print(
                    "\nERROR: credentials.json not found.\n"
                    "To set up Gmail API access:\n"
                    "  1. Go to https://console.cloud.google.com/\n"
                    "  2. Create a project and enable the Gmail API\n"
                    "  3. Create OAuth 2.0 credentials (Desktop app)\n"
                    "  4. Download and save as credentials.json in this directory\n"
                )
                sys.exit(1)
            flow = InstalledAppFlow.from_client_secrets_file(
                str(CREDENTIALS_FILE), SCOPES
            )
            creds = flow.run_local_server(port=0)

        with open(TOKEN_FILE, "w") as f:
            f.write(creds.to_json())

    return build("gmail", "v1", credentials=creds)


def search_messages(service, query: str, max_results: int = 100) -> list[dict]:
    """
    Search Gmail using Gmail query syntax.
    Returns lightweight metadata for each match (no full body fetch).
    """
    try:
        result = (
            service.users()
            .messages()
            .list(userId="me", q=query, maxResults=min(max_results, 200))
            .execute()
        )
        raw_messages = result.get("messages", [])
        if not raw_messages:
            return []

        output = []
        for msg in raw_messages:
            try:
                detail = (
                    service.users()
                    .messages()
                    .get(
                        userId="me",
                        id=msg["id"],
                        format="metadata",
                        metadataHeaders=["From", "Subject", "Date", "List-Unsubscribe"],
                    )
                    .execute()
                )
                headers = {
                    h["name"]: h["value"]
                    for h in detail.get("payload", {}).get("headers", [])
                }
                output.append(
                    {
                        "id": msg["id"],
                        "thread_id": msg.get("threadId", ""),
                        "from": headers.get("From", ""),
                        "subject": headers.get("Subject", ""),
                        "date": headers.get("Date", ""),
                        "snippet": detail.get("snippet", "")[:200],
                        "labels": detail.get("labelIds", []),
                        "is_bulk": "List-Unsubscribe" in headers,
                    }
                )
            except HttpError:
                continue

        return output

    except HttpError as e:
        return [{"error": str(e)}]


def read_message(service, message_id: str) -> dict:
    """
    Fetch the full content of a single message.
    Returns sender, subject, date, labels, and a body preview.
    """
    try:
        msg = (
            service.users()
            .messages()
            .get(userId="me", id=message_id, format="full")
            .execute()
        )
        headers = {
            h["name"]: h["value"]
            for h in msg.get("payload", {}).get("headers", [])
        }

        def _extract_text(part: dict) -> str:
            if part.get("mimeType") == "text/plain":
                data = part.get("body", {}).get("data", "")
                if data:
                    return base64.urlsafe_b64decode(data).decode(
                        "utf-8", errors="ignore"
                    )[:800]
            for sub in part.get("parts", []):
                result = _extract_text(sub)
                if result:
                    return result
            return ""

        body = _extract_text(msg.get("payload", {}))
        has_attachments = any(
            p.get("filename")
            for p in msg.get("payload", {}).get("parts", [])
        )

        return {
            "id": message_id,
            "from": headers.get("From", ""),
            "to": headers.get("To", ""),
            "subject": headers.get("Subject", ""),
            "date": headers.get("Date", ""),
            "labels": msg.get("labelIds", []),
            "snippet": msg.get("snippet", ""),
            "body_preview": body or msg.get("snippet", ""),
            "has_attachments": has_attachments,
        }

    except HttpError as e:
        return {"error": str(e), "id": message_id}


def trash_messages(
    service, message_ids: list[str], dry_run: bool = False
) -> dict:
    """
    Move messages to Trash. Recoverable within 30 days.
    In dry_run mode, no API calls are made.
    """
    if dry_run:
        return {"trashed": 0, "dry_run": True, "would_trash": len(message_ids)}

    trashed = 0
    errors = []
    for msg_id in message_ids:
        try:
            service.users().messages().trash(userId="me", id=msg_id).execute()
            trashed += 1
        except HttpError as e:
            errors.append({"id": msg_id, "error": str(e)})

    return {"trashed": trashed, "errors": errors}


def list_labels(service) -> list[dict]:
    """Return all labels (system + user-created)."""
    try:
        result = service.users().labels().list(userId="me").execute()
        return result.get("labels", [])
    except HttpError as e:
        return [{"error": str(e)}]


def get_profile(service) -> dict:
    """Return account profile (email address, message/thread counts)."""
    try:
        return service.users().getProfile(userId="me").execute()
    except HttpError as e:
        return {"error": str(e)}
