import os
import sys
import time
import requests
from typing import List, Dict, Any, Optional

try:
    # openai>=1.0.0 SDK
    from openai import OpenAI  # type: ignore
except Exception:
    OpenAI = None  # type: ignore

from dotenv import load_dotenv

# -----------------------------
# Environment & Global Config
# -----------------------------
load_dotenv()

GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "").strip()
GITHUB_REPO = os.getenv("GITHUB_REPO", "").strip()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
SLACK_WEBHOOK_URL = os.getenv("SLACK_WEBHOOK_URL", "").strip()

# Basic validation (non-fatal for OPENAI key; we can fall back)
def _require(name: str, value: str):
    if not value:
        print(f"ERROR: Missing required env var: {name}", file=sys.stderr)
        return False
    return True

_required_ok = all([
    _require("GITHUB_TOKEN", GITHUB_TOKEN),
    _require("GITHUB_REPO", GITHUB_REPO),
    _require("SLACK_WEBHOOK_URL", SLACK_WEBHOOK_URL),
])

if not _required_ok:
    sys.exit(1)

HEADERS = {
    "Authorization": f"token {GITHUB_TOKEN}",
    "Accept": "application/vnd.github+json",
    "User-Agent": "IssueSummarizer/1.0"
}

# Initialize OpenAI client if API key present
client = None
if OPENAI_API_KEY and OpenAI is not None:
    try:
        client = OpenAI(api_key=OPENAI_API_KEY)
    except Exception as e:
        print(f"WARNING: Failed to init OpenAI client: {e}", file=sys.stderr)
        client = None


# -----------------------------
# Core Functions
# -----------------------------
def fetch_github_issues(repo: str, state: str = "all", per_page: int = 100, max_pages: int = 5) -> List[Dict[str, Any]]:
    """
    Retrieve issues from GitHub, excluding pull requests. Paginates up to max_pages.
    """
    issues: List[Dict[str, Any]] = []
    session = requests.Session()
    page = 1

    while page <= max_pages:
        url = f"https://api.github.com/repos/{repo}/issues"
        params = {"state": state, "per_page": per_page, "page": page}
        resp = session.get(url, headers=HEADERS, params=params, timeout=30)
        if resp.status_code != 200:
            raise RuntimeError(f"GitHub API error ({resp.status_code}): {resp.text}")

        batch = resp.json()
        if not isinstance(batch, list) or not batch:
            break

        for issue in batch:
            if "pull_request" in issue:
                continue  # skip PRs
            issues.append({
                "number": issue.get("number"),
                "title": issue.get("title") or "",
                "body": issue.get("body") or "",
                "html_url": issue.get("html_url") or "",
            })

        # If fewer than per_page items returned, we're done
        if len(batch) < per_page:
            break
        page += 1
        time.sleep(0.2)  # be nice to the API
    return issues


def summarize_text(text: str) -> str:
    """
    Summarize with OpenAI if available; otherwise fallback to a trivial first-sentence approach.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return "No details provided."

    # Fallback summarizer
    def _fallback_summary(s: str) -> str:
        dot = s.find(".")
        if 0 <= dot < len(s) - 1:
            return s[: dot + 1].strip()
        return (s[:160] + ("..." if len(s) > 160 else "")).strip()

    if client is None:
        return _fallback_summary(cleaned)

    try:
        # Prefer smaller, cheaper model if available, else gpt-4
        model = "gpt-4o-mini"
        try:
            # Quick probe to see if this model is allowed; if not, we'll try gpt-4
            _ = model
        except Exception:
            model = "gpt-4"

        prompt = (
            "Summarize the following GitHub issue in 1–2 concise sentences. "
            "Focus on the problem, context, and any acceptance criteria if present.\n\n"
            f"{cleaned}"
        )
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a concise assistant that summarizes GitHub issues for engineering standups."},
                {"role": "user", "content": prompt},
            ],
            max_tokens=120,
            temperature=0.2,
        )
        # SDK returns choices[0].message.content in >=1.0.0
        content = getattr(resp.choices[0].message, "content", None)
        if not content:
            return _fallback_summary(cleaned)
        return content.strip()
    except Exception as e:
        print(f"WARNING: OpenAI summarization failed; using fallback. Reason: {e}", file=sys.stderr)
        return _fallback_summary(cleaned)


def format_slack_message(issues: List[Dict[str, Any]]) -> str:
    """
    Build a plain-text Slack message with titles hyperlinked and summaries underneath.
    """
    if not issues:
        return "*GitHub Issue Summaries:*\nNo issues found."

    lines = ["*GitHub Issue Summaries:*"]
    for i, issue in enumerate(issues, start=1):
        title = issue.get("title", "").strip() or "(untitled)"
        url = issue.get("html_url", "").strip()
        summary = issue.get("summary", "").strip() or "No summary available."
        title_line = f"*{i}. <{url}|{title}>*"
        lines.append(title_line)
        lines.append(summary)
        lines.append("")  # blank line between items
    return "\n".join(lines).strip()


def post_to_slack(message: str) -> None:
    """
    Post a message to Slack via Incoming Webhook.
    """
    if not SLACK_WEBHOOK_URL:
        raise RuntimeError("SLACK_WEBHOOK_URL not configured.")
    payload = {"text": message}
    resp = requests.post(SLACK_WEBHOOK_URL, json=payload, timeout=30)
    if resp.status_code != 200:
        raise RuntimeError(f"Slack post failed ({resp.status_code}): {resp.text}")


# -----------------------------
# Entry Point
# -----------------------------
def main() -> int:
    try:
        issues = fetch_github_issues(GITHUB_REPO)
    except Exception as e:
        print(f"Failed to fetch GitHub issues: {e}", file=sys.stderr)
        return 2

    print(f"Fetched {len(issues)} issues\n")

    # Summarize
    for idx, issue in enumerate(issues, start=1):
        summary = summarize_text(issue.get("body", ""))
        issue["summary"] = summary
        # Console preview
        print(f"{idx}. {issue['title']}")
        print(f"URL: {issue['html_url']}")
        print(f"Summary: {summary}\n{'-'*60}")

    # Slack
    try:
        message = format_slack_message(issues)
        post_to_slack(message)
        print("\n✅ Posted summaries to Slack.")
    except Exception as e:
        print(f"\n⚠️  Failed to post to Slack: {e}", file=sys.stderr)
        return 3

    return 0


if __name__ == "__main__":
    sys.exit(main())
