from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

import gmail_client as gmail
from ai_helpers import classify_emails_batch, natural_language_to_query
from inbox_analyzer import analyze_inbox

# Load .env so ANTHROPIC_API_KEY is available
ENV_FILE = Path(__file__).parent / ".env"
load_dotenv(ENV_FILE, override=True)

# ── Page config (must be first Streamlit call) ───────────────────────────────

st.set_page_config(
    page_title="Gmail Janitor",
    page_icon="\U0001f9f9",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Constants ────────────────────────────────────────────────────────────────

PROJECT_DIR = Path(__file__).parent
AUDIT_LOG_FILE = PROJECT_DIR / "janitor_audit.jsonl"
ERROR_LOG_FILE = PROJECT_DIR / "janitor_errors.jsonl"

QUICK_SEARCHES = {
    "Old Promotions": "category:promotions older_than:30d -is:starred",
    "Unread Promos": "is:unread category:promotions -is:starred",
    "Newsletters": "subject:newsletter older_than:30d -is:starred",
    "No-Reply Senders": "from:noreply older_than:30d -is:starred",
    "Social Alerts": "(from:linkedin OR from:twitter OR from:facebook) older_than:14d -is:starred",
    "Bulk Email": "has:list-unsubscribe older_than:60d -is:starred",
}


# ── Helpers ──────────────────────────────────────────────────────────────────

def _load_jsonl(path: Path) -> list[dict]:
    """Read all entries from a JSONL file."""
    if not path.exists():
        return []
    entries = []
    for line in path.read_text().strip().split("\n"):
        if line:
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return entries


def _append_jsonl(path: Path, entry: dict) -> None:
    """Append one JSON object per line."""
    with open(path, "a") as f:
        f.write(json.dumps(entry) + "\n")


def build_query_from_filters() -> str:
    """Assemble visual builder filter selections into a Gmail query string."""
    parts = []

    from_val = st.session_state.get("qb_from", "").strip()
    if from_val:
        parts.append(f"from:{from_val}")

    subject_val = st.session_state.get("qb_subject", "").strip()
    if subject_val:
        parts.append(f"subject:{subject_val}")

    category = st.session_state.get("qb_category", "(Any)")
    if category != "(Any)":
        parts.append(f"category:{category}")

    for s in st.session_state.get("qb_status", []):
        parts.append(f"is:{s}")

    older_num = st.session_state.get("qb_older_than_num", 0)
    if older_num and older_num > 0:
        unit_map = {"days": "d", "months": "m", "years": "y"}
        unit = unit_map.get(st.session_state.get("qb_older_than_unit", "days"), "d")
        parts.append(f"older_than:{older_num}{unit}")

    if st.session_state.get("qb_has_attachment"):
        parts.append("has:attachment")
    if st.session_state.get("qb_has_unsubscribe"):
        parts.append("has:list-unsubscribe")

    if st.session_state.get("qb_exclude_starred", True):
        parts.append("-is:starred")

    return " ".join(parts)


def init_gmail_service():
    """Initialize Gmail service and cache in session state."""
    if "gmail_service" not in st.session_state:
        try:
            st.session_state["gmail_service"] = gmail.get_gmail_service()
            st.session_state["auth_error"] = None
        except SystemExit:
            st.session_state["gmail_service"] = None
            st.session_state["auth_error"] = (
                "credentials.json not found. Download OAuth credentials from "
                "Google Cloud Console and save as credentials.json in the project directory."
            )
        except Exception as e:
            st.session_state["gmail_service"] = None
            st.session_state["auth_error"] = str(e)


def load_quick_search_counts(service) -> dict:
    """Fetch message counts for each Quick Search category and the Inbox."""
    counts = {}
    for label, query in QUICK_SEARCHES.items():
        try:
            counts[label] = gmail.count_messages(service, query)
        except Exception:
            counts[label] = None

    # Inbox exact count via label info
    try:
        inbox_info = gmail.get_label_info(service, "INBOX")
        counts["__inbox_total__"] = inbox_info.get("messagesTotal", 0)
        counts["__inbox_unread__"] = inbox_info.get("messagesUnread", 0)
    except Exception:
        counts["__inbox_total__"] = None
        counts["__inbox_unread__"] = None

    return counts


# ── Sidebar ──────────────────────────────────────────────────────────────────

def render_sidebar():
    with st.sidebar:
        st.title("Gmail Janitor")
        st.caption("AI-powered email cleanup")

        st.divider()

        # Connection status
        if st.session_state.get("auth_error"):
            st.error(st.session_state["auth_error"])
        elif st.session_state.get("gmail_service"):
            profile = st.session_state.get("profile", {})
            email_addr = profile.get("emailAddress", "Connected")
            st.success(email_addr)

            counts = st.session_state.get("quick_search_counts", {})
            inbox_total = counts.get("__inbox_total__")
            inbox_unread = counts.get("__inbox_unread__")
            all_mail = profile.get("messagesTotal", 0)

            if inbox_total is not None:
                st.metric("Inbox Messages", f"{inbox_total:,}")
            if inbox_unread is not None:
                st.metric("Inbox Unread", f"{inbox_unread:,}")
            if isinstance(all_mail, int):
                st.metric("All Mail", f"{all_mail:,}")
        else:
            st.warning("Not connected")

        st.divider()

        # Quick search buttons
        st.markdown("**Quick Searches**")
        for label, query in QUICK_SEARCHES.items():
            if st.button(label, key=f"qs_{label}", use_container_width=True):
                st.session_state["search_query"] = query
                st.session_state["trigger_search"] = True


# ── Tab 1: Search & Preview ─────────────────────────────────────────────────

def render_search():
    service = st.session_state.get("gmail_service")
    if not service:
        st.warning("Connect to Gmail to search.")
        return

    # Query mode toggle
    if st.session_state.get("trigger_search"):
        st.session_state["query_mode"] = "Raw Query"

    # AI natural-language query builder
    st.markdown("**Ask AI** — describe what you want to find in plain English")
    ai_col, ai_btn_col = st.columns([5, 1])
    with ai_col:
        ai_input = st.text_input(
            "Natural language search",
            key="ai_query_input",
            placeholder='e.g. "old newsletters I haven\'t read" or "marketing emails from last year"',
            label_visibility="collapsed",
        )
    with ai_btn_col:
        ai_convert = st.button("Ask AI", key="ai_convert")

    if ai_convert and ai_input:
        with st.spinner("Translating..."):
            result = natural_language_to_query(ai_input)
            if result.get("query"):
                st.session_state["search_query"] = result["query"]
                st.session_state["query_mode"] = "Raw Query"
                st.session_state["trigger_search"] = True
                if result.get("explanation"):
                    st.info(f"AI interpretation: {result['explanation']}")
                for warning in result.get("warnings", []):
                    st.warning(warning)
                st.rerun()
            else:
                st.error("AI could not generate a query. Try rephrasing.")
                for warning in result.get("warnings", []):
                    st.warning(warning)

    st.divider()

    mode = st.radio(
        "Query mode",
        ["Visual Builder", "Raw Query"],
        key="query_mode",
        horizontal=True,
        label_visibility="collapsed",
    )

    if mode == "Visual Builder":
        # Row 1: Text filters
        col_from, col_subject = st.columns(2)
        with col_from:
            st.text_input("From", key="qb_from", placeholder="e.g. noreply, linkedin")
        with col_subject:
            st.text_input("Subject contains", key="qb_subject", placeholder="e.g. newsletter")

        # Row 2: Category and Status
        col_cat, col_status = st.columns(2)
        with col_cat:
            st.selectbox(
                "Category",
                ["(Any)", "promotions", "social", "updates", "forums"],
                key="qb_category",
            )
        with col_status:
            st.multiselect(
                "Email status",
                ["unread", "read", "starred", "important"],
                key="qb_status",
            )

        # Row 3: Age filter and property checkboxes
        col_age_num, col_age_unit, col_attach, col_unsub, col_starred = st.columns(5)
        with col_age_num:
            st.number_input("Older than", min_value=0, value=0, key="qb_older_than_num")
        with col_age_unit:
            st.selectbox("Unit", ["days", "months", "years"], key="qb_older_than_unit")
        with col_attach:
            st.checkbox("Has attachment", key="qb_has_attachment")
        with col_unsub:
            st.checkbox("Has unsubscribe link", key="qb_has_unsubscribe")
        with col_starred:
            st.checkbox("Exclude starred", value=True, key="qb_exclude_starred")

        # Show generated query
        query = build_query_from_filters()
        if query:
            st.code(query, language=None)
        else:
            st.caption("Select filters above to build a query.")
    else:
        # Raw query mode
        if "search_query" not in st.session_state:
            st.session_state["search_query"] = ""
        query = st.text_input(
            "Gmail Search Query",
            key="search_query",
            placeholder="e.g. category:promotions older_than:30d -is:starred",
        )

    max_results = st.number_input("Max Results", min_value=1, max_value=200, value=50)

    # Auto-trigger from sidebar quick search, or manual Search button
    should_search = st.session_state.pop("trigger_search", False)
    if st.button("Search", type="primary", use_container_width=True):
        should_search = True

    if should_search and query:
        with st.spinner(f"Searching: {query}"):
            results = gmail.search_messages(service, query, max_results)
        if results and isinstance(results[0], dict) and "error" in results[0]:
            st.error(f"Search error: {results[0]['error']}")
            st.session_state.pop("search_results", None)
        else:
            st.session_state["search_results"] = results
            st.session_state["search_query_used"] = query

    # Results table
    results = st.session_state.get("search_results", [])
    if not results:
        st.info("Use the filters above or a Quick Search from the sidebar to find emails.")
        return

    st.subheader(f"{len(results)} results")
    st.caption(f"Query: `{st.session_state.get('search_query_used', '')}`")

    df = pd.DataFrame(results)
    if df.empty:
        st.info("No messages matched.")
        return

    display_cols = ["from", "subject", "date", "is_bulk"]
    display_df = df[display_cols].copy()
    display_df.columns = ["From", "Subject", "Date", "Bulk?"]

    # Merge AI classification column if available
    if results and results[0].get("ai_action"):
        display_df["AI"] = [r.get("ai_action", "") for r in results]
        display_df["AI Reason"] = [r.get("ai_reason", "") for r in results]

    event = st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=False,
        on_select="rerun",
        selection_mode="multi-row",
    )

    selected_rows = event.selection.rows if event.selection else []

    # Actions row
    col1, col2, col3, col4, col5 = st.columns([2, 2, 2, 2, 2])

    with col1:
        if selected_rows:
            st.markdown(f"**{len(selected_rows)} selected**")
        else:
            st.caption("Select rows to take action.")

    with col2:
        if len(selected_rows) == 1:
            if st.button("Preview Email"):
                msg_id = results[selected_rows[0]]["id"]
                with st.spinner("Loading..."):
                    st.session_state["preview_message"] = gmail.read_message(service, msg_id)

    with col3:
        if st.button("AI Classify"):
            with st.spinner("Classifying with AI..."):
                classifications = classify_emails_batch(results)
                class_map = {c["id"]: c for c in classifications if "id" in c}
                for r in results:
                    c = class_map.get(r["id"], {})
                    r["ai_action"] = c.get("action", "")
                    r["ai_reason"] = c.get("reason", "")
                st.session_state["search_results"] = results
                st.rerun()

    with col4:
        if st.button("Trash All Results"):
            all_ids = [r["id"] for r in results]
            st.session_state["confirm_delete"] = all_ids

    with col5:
        if selected_rows:
            selected_ids = [results[i]["id"] for i in selected_rows]
            if st.button("Trash Selected", type="primary"):
                st.session_state["confirm_delete"] = selected_ids

    # Confirmation
    if "confirm_delete" in st.session_state:
        ids_to_delete = st.session_state["confirm_delete"]
        st.warning(
            f"Trash {len(ids_to_delete)} emails? "
            "They can be recovered from Gmail Trash for 30 days."
        )
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Yes, Trash Them", type="primary"):
                with st.spinner("Trashing..."):
                    result = gmail.trash_messages(service, ids_to_delete)
                trashed = result.get("trashed", 0)
                errors = result.get("errors", [])
                trashed_ids = result.get("trashed_ids", [])
                # Write audit log entry
                query_used = st.session_state.get("search_query_used", "")
                _append_jsonl(AUDIT_LOG_FILE, {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "reason": f"Manual trash from search: {query_used}" if query_used else "Manual trash",
                    "requested_ids": ids_to_delete,
                    "trashed_ids": trashed_ids,
                    "count": trashed,
                    "dry_run": False,
                    "errors": errors,
                })
                st.success(f"Trashed {trashed} emails.")
                if errors:
                    st.warning(f"{len(errors)} errors occurred.")
                    st.json(errors)
                del st.session_state["confirm_delete"]
                st.session_state.pop("search_results", None)
                # Force refresh of inbox counts
                st.session_state.pop("profile", None)
                st.session_state.pop("quick_search_counts", None)
                st.rerun()
        with col2:
            if st.button("Cancel"):
                del st.session_state["confirm_delete"]
                st.rerun()

    # Preview panel
    if "preview_message" in st.session_state:
        msg = st.session_state["preview_message"]
        st.divider()
        if "error" in msg:
            st.error(msg["error"])
        else:
            col1, col2 = st.columns(2)
            with col1:
                st.markdown(f"**From:** {msg.get('from', '')}")
                st.markdown(f"**To:** {msg.get('to', '')}")
                st.markdown(f"**Date:** {msg.get('date', '')}")
            with col2:
                st.markdown(f"**Subject:** {msg.get('subject', '')}")
                st.markdown(f"**Labels:** {', '.join(msg.get('labels', []))}")
                st.markdown(f"**Attachments:** {'Yes' if msg.get('has_attachments') else 'No'}")
            st.text_area(
                "Body",
                value=msg.get("body_preview", msg.get("snippet", "")),
                height=250,
                disabled=True,
            )
        if st.button("Close Preview"):
            del st.session_state["preview_message"]
            st.rerun()


# ── Tab 1: Inbox Overview ──────────────────────────────────────────────────

def render_overview():
    service = st.session_state.get("gmail_service")
    if not service:
        st.warning("Connect to Gmail first.")
        return

    # Scan button
    col_title, col_btn = st.columns([3, 1])
    with col_title:
        st.subheader("Inbox Analysis")
    with col_btn:
        if st.button("Scan Inbox", type="primary"):
            with st.spinner("Scanning inbox (this may take 30-60 seconds)..."):
                analysis = analyze_inbox(service)
                st.session_state["inbox_analysis"] = analysis
                # Refresh sidebar counts too
                st.session_state.pop("profile", None)
                st.session_state.pop("quick_search_counts", None)

    analysis = st.session_state.get("inbox_analysis")
    if not analysis:
        st.info("Click **Scan Inbox** to analyze your email patterns. No AI required.")
        return

    # Metrics row
    cols = st.columns(4)
    cols[0].metric("Inbox Total", f"{analysis.inbox_total:,}")
    cols[1].metric("Unread", f"{analysis.inbox_unread:,}")
    cols[2].metric("Unique Senders", len(analysis.top_senders))
    cols[3].metric("Cleanup Suggestions", len(analysis.suggestions))

    st.divider()

    # Category counts from quick searches
    st.subheader("Category Breakdown")
    if analysis.category_counts:
        cat_df = pd.DataFrame(
            [
                {"Category": cat, "Estimated Count": count}
                for cat, count in analysis.category_counts.items()
                if count and count > 0
            ]
        )
        if not cat_df.empty:
            st.bar_chart(cat_df.set_index("Category")["Estimated Count"])
        else:
            st.caption("No matching categories found.")

    st.divider()

    # Top senders
    st.subheader("Top Senders")
    if analysis.top_senders:
        top_20 = analysis.top_senders[:20]
        sender_df = pd.DataFrame(
            [
                {
                    "Sender": f"{s.display_name or s.domain} ({s.email})" if s.display_name else s.email,
                    "Count": s.count,
                    "Unread": s.unread_count,
                    "Bulk": s.bulk_count,
                }
                for s in top_20
            ]
        )
        st.dataframe(sender_df, use_container_width=True, hide_index=True)
    else:
        st.caption("No sender data yet.")

    st.divider()

    # Cleanup suggestions
    st.subheader("Cleanup Suggestions")
    if not analysis.suggestions:
        st.success("No obvious cleanup opportunities found. Your inbox looks good!")
        return

    for i, suggestion in enumerate(analysis.suggestions):
        with st.expander(
            f"[{suggestion.confidence.upper()}] {suggestion.category} "
            f"(~{suggestion.estimated_count} emails) — {suggestion.reason}"
        ):
            st.markdown(f"**Query:** `{suggestion.query}`")
            if suggestion.sample_subjects:
                st.markdown("**Sample subjects:**")
                for subj in suggestion.sample_subjects[:3]:
                    st.markdown(f"- {subj}")

            col_search, col_ai = st.columns(2)
            with col_search:
                if st.button("Search These", key=f"search_sug_{i}"):
                    st.session_state["search_query"] = suggestion.query
                    st.session_state["trigger_search"] = True
                    st.session_state["query_mode"] = "Raw Query"
            with col_ai:
                if st.button("Get AI Opinion", key=f"ai_sug_{i}"):
                    with st.spinner("Asking AI..."):
                        sample = gmail.search_messages(
                            service, suggestion.query, 20
                        )
                        classifications = classify_emails_batch(sample)
                        st.session_state[f"ai_opinion_{i}"] = classifications

            if f"ai_opinion_{i}" in st.session_state:
                opinion = st.session_state[f"ai_opinion_{i}"]
                trash_n = sum(1 for o in opinion if o.get("action") == "trash")
                keep_n = sum(1 for o in opinion if o.get("action") == "keep")
                review_n = sum(1 for o in opinion if o.get("action") == "review")
                st.markdown(
                    f"**AI says (sample of 20):** {trash_n} trash, "
                    f"{keep_n} keep, {review_n} review"
                )


# ── Tab 3: Audit Log ────────────────────────────────────────────────────────

def render_audit():
    audit = _load_jsonl(AUDIT_LOG_FILE)
    errors_log = _load_jsonl(ERROR_LOG_FILE)

    # Summary metrics
    if audit:
        live_entries = [e for e in audit if not e.get("dry_run")]
        total_trashed = sum(e.get("count", 0) for e in live_entries)
        col_m1, col_m2, col_m3 = st.columns(3)
        with col_m1:
            st.metric("Total Trashed", total_trashed)
        with col_m2:
            st.metric("Audit Entries", len(audit))
        with col_m3:
            st.metric("Errors", len(errors_log))

    # Clear logs
    if audit or errors_log:
        if st.button("Clear All Logs"):
            st.session_state["confirm_clear_logs"] = True

        if st.session_state.get("confirm_clear_logs"):
            st.warning("This will permanently delete all audit and error logs.")
            col_y, col_n = st.columns(2)
            with col_y:
                if st.button("Yes, Clear Logs", type="primary"):
                    if AUDIT_LOG_FILE.exists():
                        AUDIT_LOG_FILE.unlink()
                    if ERROR_LOG_FILE.exists():
                        ERROR_LOG_FILE.unlink()
                    st.session_state.pop("confirm_clear_logs", None)
                    st.rerun()
            with col_n:
                if st.button("Cancel", key="cancel_clear"):
                    st.session_state.pop("confirm_clear_logs", None)
                    st.rerun()

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Deletion Records")
        if not audit:
            st.info("No audit entries yet.")
        else:
            audit.reverse()
            show_dry = st.checkbox("Include dry-run entries", value=True)
            if not show_dry:
                audit = [e for e in audit if not e.get("dry_run")]

            for entry in audit:
                mode = "DRY RUN" if entry.get("dry_run") else "LIVE"
                ts = entry.get("timestamp", "?")
                count = entry.get("count", 0)
                reason = entry.get("reason", "")

                with st.expander(f"[{mode}] {ts} \u2014 {count} emails \u2014 {reason[:50]}"):
                    st.markdown(f"**Reason:** {reason}")
                    st.markdown(f"**Count:** {count}")
                    st.markdown(f"**Mode:** {mode}")
                    st.markdown(f"**Time:** {ts}")

                    trashed_ids = entry.get("trashed_ids", [])
                    if trashed_ids:
                        with st.popover(f"Show {len(trashed_ids)} message IDs"):
                            st.code("\n".join(trashed_ids))

                    errors = entry.get("errors", [])
                    if errors:
                        st.warning(f"{len(errors)} errors")
                        st.json(errors)

    with col2:
        st.subheader("Error Log")
        if not errors_log:
            st.info("No errors recorded.")
        else:
            errors_log.reverse()
            for entry in errors_log:
                ts = entry.get("timestamp", "?")
                tool = entry.get("tool", "?")
                err = entry.get("error", "")
                with st.expander(f"{ts} \u2014 {tool}"):
                    st.code(err)
                    ctx = entry.get("context")
                    if ctx:
                        st.json(ctx)


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    init_gmail_service()

    # Load profile and counts once (before sidebar render so counts are available)
    service = st.session_state.get("gmail_service")
    if service and "profile" not in st.session_state:
        st.session_state["profile"] = gmail.get_profile(service)
    if service and "quick_search_counts" not in st.session_state:
        st.session_state["quick_search_counts"] = load_quick_search_counts(service)

    render_sidebar()

    tab_overview, tab_search, tab_audit = st.tabs(
        ["Inbox Overview", "Search & Clean", "Audit Log"]
    )

    with tab_overview:
        render_overview()
    with tab_search:
        render_search()
    with tab_audit:
        render_audit()


if __name__ == "__main__":
    main()
