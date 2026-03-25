from __future__ import annotations

"""
Gmail API client — authentication and all Gmail operations.
Handles OAuth2 flow, message search, read, and trash.
"""

import base64
import ssl
import sys
import time
from functools import wraps
from pathlib import Path

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

# HTTP status codes that are safe to retry
_RETRYABLE_STATUS_CODES = {429, 500, 502, 503}


def retry_on_error(max_retries: int = 3, base_delay: float = 1.0):
    """Decorator: retry on transient HttpError or transport errors with exponential backoff."""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            last_error = None
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except HttpError as e:
                    last_error = e
                    status = e.resp.status if hasattr(e, "resp") else 0
                    if status not in _RETRYABLE_STATUS_CODES or attempt == max_retries:
                        raise
                    delay = base_delay * (2 ** attempt)
                    print(
                        f"  [retry] {func.__name__} got {status}, "
                        f"attempt {attempt + 1}/{max_retries}, "
                        f"waiting {delay:.1f}s",
                        file=sys.stderr,
                    )
                    time.sleep(delay)
                except (ssl.SSLError, ConnectionError, OSError) as e:
                    last_error = e
                    if attempt == max_retries:
                        raise
                    delay = base_delay * (2 ** attempt)
                    print(
                        f"  [retry] {func.__name__} transport error: {e!r}, "
                        f"attempt {attempt + 1}/{max_retries}, "
                        f"waiting {delay:.1f}s",
                        file=sys.stderr,
                    )
                    time.sleep(delay)
            raise last_error  # unreachable, but satisfies type checkers
        return wrapper
    return decorator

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
            creds = flow.run_local_server(port=8080)

        with open(TOKEN_FILE, "w") as f:
            f.write(creds.to_json())

    return build("gmail", "v1", credentials=creds)


@retry_on_error(max_retries=3, base_delay=2.0)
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
    trashed_ids: list[str] = []
    errors = []

    @retry_on_error(max_retries=3, base_delay=1.0)
    def _trash_one(msg_id: str):
        service.users().messages().trash(userId="me", id=msg_id).execute()

    for msg_id in message_ids:
        try:
            _trash_one(msg_id)
            trashed += 1
            trashed_ids.append(msg_id)
        except HttpError as e:
            status = e.resp.status if hasattr(e, "resp") else 0
            errors.append({"id": msg_id, "error": str(e), "status": status})

    return {"trashed": trashed, "trashed_ids": trashed_ids, "errors": errors}


@retry_on_error(max_retries=3, base_delay=2.0)
def list_labels(service) -> list[dict]:
    """Return all labels (system + user-created)."""
    try:
        result = service.users().labels().list(userId="me").execute()
        return result.get("labels", [])
    except HttpError as e:
        return [{"error": str(e)}]


@retry_on_error(max_retries=3, base_delay=2.0)
def get_profile(service) -> dict:
    """Return account profile (email address, message/thread counts)."""
    try:
        return service.users().getProfile(userId="me").execute()
    except HttpError as e:
        return {"error": str(e)}


@retry_on_error(max_retries=3, base_delay=2.0)
def count_messages(service, query: str) -> int:
    """Return the estimated number of messages matching a Gmail query."""
    result = (
        service.users()
        .messages()
        .list(userId="me", q=query, maxResults=1)
        .execute()
    )
    return result.get("resultSizeEstimate", 0)


@retry_on_error(max_retries=3, base_delay=2.0)
def get_label_info(service, label_id: str) -> dict:
    """Return label details including exact message and thread counts."""
    return service.users().labels().get(userId="me", id=label_id).execute()


@retry_on_error(max_retries=3, base_delay=2.0)
def list_message_ids(service, query: str = "", max_results: int = 500) -> list[str]:
    """Return just message IDs matching a query, without metadata. Fast bulk listing."""
    ids: list[str] = []
    page_token = None
    while len(ids) < max_results:
        fetch_count = min(200, max_results - len(ids))
        kwargs: dict = {"userId": "me", "maxResults": fetch_count}
        if query:
            kwargs["q"] = query
        if page_token:
            kwargs["pageToken"] = page_token
        result = service.users().messages().list(**kwargs).execute()
        messages = result.get("messages", [])
        ids.extend(m["id"] for m in messages)
        page_token = result.get("nextPageToken")
        if not page_token:
            break
    return ids[:max_results]


def batch_get_metadata(
    service, message_ids: list[str], batch_size: int = 20
) -> list[dict]:
    """
    Fetch metadata for multiple messages using Google's batch HTTP API.
    Much faster than individual get() calls for large scans.
    Returns same format as search_messages output entries.
    """
    results: list[dict] = []

    def _callback(request_id, response, exception):
        if exception:
            results.append({"id": request_id, "error": str(exception)})
            return
        headers = {
            h["name"]: h["value"]
            for h in response.get("payload", {}).get("headers", [])
        }
        results.append({
            "id": response["id"],
            "thread_id": response.get("threadId", ""),
            "from": headers.get("From", ""),
            "subject": headers.get("Subject", ""),
            "date": headers.get("Date", ""),
            "snippet": response.get("snippet", "")[:200],
            "labels": response.get("labelIds", []),
            "is_bulk": "List-Unsubscribe" in headers,
        })

    for i in range(0, len(message_ids), batch_size):
        chunk = message_ids[i : i + batch_size]
        for attempt in range(3):
            try:
                batch = service.new_batch_http_request(callback=_callback)
                for msg_id in chunk:
                    batch.add(
                        service.users()
                        .messages()
                        .get(
                            userId="me",
                            id=msg_id,
                            format="metadata",
                            metadataHeaders=["From", "Subject", "Date", "List-Unsubscribe"],
                        ),
                        request_id=msg_id,
                    )
                batch.execute()
                break
            except (ssl.SSLError, ConnectionError, OSError):
                if attempt == 2:
                    for msg_id in chunk:
                        results.append({"id": msg_id, "error": "timeout"})
                else:
                    time.sleep(2 ** attempt)

    return results
