#!/usr/bin/env python3
"""Build a static snapshot of public upstream PRs authored by registered GitHub users."""
import argparse
import hashlib
from datetime import datetime, timezone
from html import escape
import json
import os
from pathlib import Path
import re
import shutil
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

from attribution import authored_prs, description_authors, discover
from description import description_blocks
from llm import ExtractionError, configured, e2e_uplift, extract, extractor

ROOT = Path(__file__).resolve().parents[1]
REPOS = ("vllm-project/vllm", "sgl-project/sglang", "sgl-project/sgl-amd-mono", "lightseekorg/tokenspeed", "ROCm/ATOM",
         "ROCm/aiter", "ROCm/FlyDSL", "Inferact/amd-kernels", "AMD-AGI/AKLR")
API = "https://api.github.com"
REGISTRY_REPO = "AMD-AGI/GEAK"
REGISTRATION_ISSUE = 689
MEMBER_LABEL = "dashboard-member"
SUBMISSION_PREFIX = "[Dashboard PR]"
LOGIN = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?")
CONFIRMED_MEMBER = re.compile(rf"- \[[xX]\] @({LOGIN.pattern})")
PR_URL = re.compile(r"https://github\.com/([\w.-]+/[\w.-]+)/pull/([1-9][0-9]{0,17})"
                    r"(?:/(?:files|changes|commits|checks))?/?(?:[?#][^\s]*)?", re.I)


def read_members(path):
    try:
        members = json.loads(path.read_text())
    except json.JSONDecodeError as error:
        raise ValueError('Use double quotes around each GitHub login in members.json, for example ["octocat"].') from error
    if not isinstance(members, list) or any(not isinstance(m, str) or not LOGIN.fullmatch(m) for m in members):
        raise ValueError("members.json must be an array of GitHub logins, without @")
    if len({m.lower() for m in members}) != len(members):
        raise ValueError("Duplicate GitHub login")
    return members


def page(url, payload=None, *, allow_missing=False):
    if urlsplit(url).netloc != "api.github.com":
        raise ValueError("Unexpected GitHub API host")
    headers = {"Accept": "application/vnd.github.full+json", "User-Agent": "GEAK-upstream-dashboard",
               "X-GitHub-Api-Version": "2022-11-28"}
    if payload is not None:
        headers["Content-Type"] = "application/json"
    if token := os.environ.get("GITHUB_TOKEN"):
        headers["Authorization"] = "Bearer " + token
    for attempt in range(4):
        try:
            with urlopen(Request(url, data=payload, headers=headers), timeout=40) as response:
                links = response.headers.get("Link", "")
                next_page = re.search(r'<([^>]+)>;\s*rel="next"', links)
                return json.load(response), next_page[1] if next_page else None
        except HTTPError as error:
            if allow_missing and error.code in {404, 410}:
                return None, None
            limited = error.code in {403, 429} and (error.headers.get("Retry-After") or error.headers.get("X-RateLimit-Remaining") == "0")
            if attempt == 3 or (not limited and error.code not in {429, 500, 502, 503, 504}):
                raise RuntimeError(f"GitHub returned HTTP {error.code} for {url}") from error
            delay = int(error.headers.get("Retry-After", 2 ** attempt))
            if limited and error.headers.get("X-RateLimit-Remaining") == "0":
                delay = max(delay, int(error.headers.get("X-RateLimit-Reset", 0)) - int(time.time()) + 1)
            time.sleep(delay)
        except URLError:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def items(path, **params):
    url = API + path + "?" + urlencode({**params, "per_page": 100})
    while url:
        batch, url = page(url)
        yield from batch


def confirmed_members(body):
    members = set()
    in_checklist = False
    for line in body.splitlines():
        line = line.strip()
        if line.startswith("#"):
            in_checklist = line.casefold() == "## confirmed members"
        elif in_checklist and (match := CONFIRMED_MEMBER.fullmatch(line)):
            members.add(match[1].casefold())
    return members


def thread_comments():
    return items(f"/repos/{REGISTRY_REPO}/issues/{REGISTRATION_ISSUE}/comments")


def thread_members(comments=None):
    path = f"/repos/{REGISTRY_REPO}/issues/{REGISTRATION_ISSUE}"
    issue, _ = page(API + path)
    # Only the shared issue body supplies confirmations. Comments supply the member's opt-in.
    confirmed = confirmed_members(issue.get("body") or "")
    if comments is None:
        comments = thread_comments()
    for comment in comments:
        user = comment.get("user") or {}
        if user.get("type") == "User":
            login = user["login"]
            requested = (comment.get("body") or "").strip().removeprefix("@")
            if login.casefold() in confirmed and requested.casefold() == login.casefold():
                yield login


def registered_members(comments=None, issues=None):
    members = {m.casefold(): m for m in read_members(ROOT / "members.json")}
    for login in thread_members(comments):
        members.setdefault(login.casefold(), login)
    if issues is None:
        issues = items(f"/repos/{REGISTRY_REPO}/issues", labels=MEMBER_LABEL, state="all")
    for issue in issues:
        user = issue.get("user") or {}
        if issue["number"] == REGISTRATION_ISSUE or "pull_request" in issue or user.get("type") != "User":
            continue
        if any(label["name"].casefold() == MEMBER_LABEL for label in issue["labels"]):
            login = user["login"]
            members.setdefault(login.casefold(), login)
    return sorted(members.values(), key=str.casefold)


def graphql(query, variables):
    result, _ = page(API + "/graphql", json.dumps({"query": query, "variables": variables}).encode())
    # A member's PR list can include repositories behind another organization's SAML or access policy.
    # GitHub then nulls those entries and still returns the rest, which covers every public tracked repository.
    blocked = all(e.get("type") == "FORBIDDEN" or "SAML" in e.get("message", "") for e in result.get("errors", []))
    if result.get("errors") and not (blocked and result.get("data")):
        raise RuntimeError("GitHub attribution query failed: " + str(result["errors"][0]["message"]))
    return result["data"]


def review_timeline(repo, number, discussion, reviewers):
    prefix = f"/repos/{repo}/pulls/{number}"
    events = []
    for review in items(prefix + "/reviews"):
        state, body = review["state"].lower(), review.get("body_text") or review.get("body") or ""
        if not review.get("submitted_at") or state == "pending":
            continue
        user = (review.get("user") or {}).get("login") or "Deleted user"
        reviewers.add(user.casefold())
        if state == "commented" and not body.strip():
            continue
        events.append({"kind": state, "at": review["submitted_at"], "url": review["html_url"],
                       "user": user, "body": body})
    for comment in items(prefix + "/comments"):
        events.append({"kind": "reply" if comment.get("in_reply_to_id") else "inline", "at": comment["created_at"], "url": comment["html_url"],
                       "user": (comment.get("user") or {}).get("login", "Deleted user"),
                       "path": comment["path"], "body": comment.get("body_text") or comment.get("body") or ""})
    for comment in discussion:
        user = (comment.get("user") or {}).get("login") or "Deleted user"
        if user.casefold() in reviewers:
            events.append({"kind": "commented", "at": comment["created_at"], "url": comment["html_url"],
                           "user": user, "body": comment.get("body_text") or comment.get("body") or ""})
    return sorted(events, key=lambda e: (e["at"], e["url"]))


def tracked_pr(url):
    match = PR_URL.fullmatch(url.strip()) if isinstance(url, str) else None
    if match:
        for repo in REPOS:
            if repo.casefold() == match[1].casefold():
                return repo, int(match[2])
    return None


def linked_prs(path):
    links = json.loads(path.read_text())
    if not isinstance(links, list):
        raise ValueError("pr-links.json must contain an array of GitHub PR URLs")
    pairs = set()
    for url in links:
        pair = tracked_pr(url)
        if not pair:
            raise ValueError(f"Expected a pull request in a tracked repository: {url}")
        pairs.add(pair)
    return pairs


def submitted_prs(comments):
    return {pair for comment in comments if (pair := tracked_pr(comment.get("body")))}


def submission_issues(issues):
    """Read the prefilled form's issue bodies, including submissions maintainers have closed."""
    return submitted_prs(issue for issue in issues if "pull_request" not in issue and
                         issue["title"].casefold().startswith(SUBMISSION_PREFIX.casefold()))


def collect(members, cache, links=(), *, read=True):
    if not members:
        return []
    now = datetime.now(timezone.utc)
    registered = {m.casefold() for m in members}
    profiles = []
    for member in members:
        user, _ = page(f"{API}/users/{member}")
        if user["login"].casefold() != member.casefold():
            raise ValueError(f"Update the roster to the current GitHub login for {member}")
        profiles.append(user)

    candidates = set(links)
    repos_by_id = {}
    for repo in REPOS:
        metadata, _ = page(f"{API}/repos/{repo}")
        if metadata["visibility"] != "public":
            raise ValueError(f"Expected a public upstream repository: {repo}")
        repos_by_id[metadata["node_id"]] = repo
        for member in members:
            for issue in items(f"/repos/{repo}/issues", state="all", creator=member):
                if "pull_request" in issue and (issue.get("user") or {}).get("login", "").casefold() == member.casefold():
                    candidates.add((repo, issue["number"]))
    if os.environ.get("GITHUB_TOKEN"):
        candidates.update(authored_prs(members, repos_by_id, graphql))
    candidates.update(discover(REPOS, profiles, page))
    for old in cache.values():
        credited = [old["author"], *(c["login"] for c in old.get("co_authors", []))]
        if old["repo"] in REPOS and any(login.casefold() in registered for login in credited):
            candidates.add((old["repo"], old["number"]))

    records = []
    for repo, number in sorted(candidates):
        pr, _ = page(f"{API}/repos/{repo}/pulls/{number}", allow_missing=True)
        if pr is None:
            print(f"Skipping unavailable PR {repo}#{number}.")
            continue
        if pr["state"] == "closed" and not pr["merged_at"]:
            continue
        opener = (pr.get("user") or {}).get("login") or "Deleted user"
        blocks = description_blocks(pr.get("body_html"))
        author, coauthors = description_authors(pr, blocks, profiles)
        if author.casefold() not in registered and not coauthors:
            continue
        state = "merged" if pr["merged_at"] else ("draft" if pr["draft"] else "submitted")
        url, updated = pr["html_url"], pr["updated_at"]
        discussion = list(items(f"/repos/{repo}/issues/{number}/comments")) if pr.get("comments") else []
        reviewers = {r["login"].casefold() for r in pr.get("requested_reviewers", [])}
        row = {"repo": repo, "number": number, "url": url, "title": pr["title"],
               "author": author, "co_authors": coauthors, "state": state, "updated_at": updated,
               "created_at": pr["created_at"], "merged_at": pr["merged_at"], "closed_at": pr.get("closed_at"),
               "base_branch": (pr.get("base") or {}).get("ref"),
               "description": pr.get("body_text") or pr.get("body") or "",
               "description_blocks": blocks,
               "reviews": review_timeline(repo, number, discussion, reviewers)}
        if author.casefold() != opener.casefold():
            row["submitted_by"] = opener
        old = cache.get(url)
        sources = [(url, pr.get("body") or "")]
        authors = {opener.casefold(), author.casefold(), *(c["login"].casefold() for c in coauthors)}
        for comment in discussion:
            if (comment.get("user") or {}).get("login", "").casefold() in authors:
                sources.append((comment["html_url"], comment.get("body") or ""))
        # Status, timestamps and reviews refresh on every scan. The LLM reads a PR again only when the
        # text it reads (title, description, the authors' comments) or the extractor changes.
        row["sources_digest"] = hashlib.sha256(json.dumps([row["title"], sources]).encode()).hexdigest()
        unchanged = old and old.get("extracted_at") and old["details"].get("extractor") == extractor() and (
            old.get("sources_digest") == row["sources_digest"] or
            # Snapshots from before the digest existed: fall back to the PR's update time once.
            ("sources_digest" not in old and old["updated_at"] == updated))
        if unchanged:
            row["details"] = old["details"]
            row["extracted_at"] = old["extracted_at"]
        elif not read:
            row["details"] = (old or {}).get("details") or {"summary": row["title"], "summary_url": url, "models": [],
                                                             "kernels": [], "stages": [], "kernel_gain": [], "model_gain": []}
            row["extracted_at"] = (old or {}).get("extracted_at")
        else:
            try:
                row["details"] = extract(row["title"], sources)
                row["extracted_at"] = now.isoformat(timespec="seconds")
            except ExtractionError:
                if not (old and old.get("extracted_at")):
                    raise
                # Keep the last reading of this PR rather than blocking the whole snapshot.
                print(f"Reusing the previous reading of {repo}#{number}.")
                row["details"], row["extracted_at"] = old["details"], old["extracted_at"]
        row["e2e_uplift"] = e2e_uplift(row["details"]["model_gain"])
        records.append(row)
    # The largest end-to-end improvement leads. PRs without one follow, most recently updated first.
    return sorted(records, key=lambda r: (r["e2e_uplift"] is not None, r["e2e_uplift"] or 0,
                                          r["updated_at"], r["repo"], r["number"]), reverse=True)


def registration_url():
    return f"https://github.com/{REGISTRY_REPO}/issues/{REGISTRATION_ISSUE}"


def write_site(snapshot, dest):
    dest.mkdir(parents=True, exist_ok=True)
    data = json.dumps(snapshot, ensure_ascii=False, separators=(",", ":"))
    (dest / "data").mkdir(exist_ok=True)
    (dest / "data" / "prs.json").write_text(data + "\n", encoding="utf-8")
    template = (ROOT / "site/index.html").read_text()
    # Inline assets so the same artifact works in Pages and when opened directly from disk.
    substitutions = {"STYLE": (ROOT / "site/site.css").read_text(),
                     "APP": (ROOT / "site/site.js").read_text(),
                     "REGISTER": escape(registration_url(), quote=True),
                     "NEW_ISSUE": f"https://github.com/{REGISTRY_REPO}/issues/new",
                     "SUBMISSION_PREFIX": escape(SUBMISSION_PREFIX, quote=True),
                     "DATA": data.replace("<", "\\u003c")}
    html = re.sub(r"@@([A-Z_]+)@@", lambda m: substitutions[m[1]], template)
    (dest / "index.html").write_text(html, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--members", type=Path, help="Use only this roster for a local preview")
    parser.add_argument("--out", type=Path, default=ROOT / "dist")
    parser.add_argument("--cache", type=Path, help="Previous data/prs.json from the same extractor version")
    parser.add_argument("--no-llm", action="store_true",
                        help="Build without LLM credentials, reusing cached results and leaving other PRs unread")
    args = parser.parse_args()
    comments = list(thread_comments())
    # Read directly from the repository so a newly opened issue is available before search indexing.
    issues = [i for i in items(f"/repos/{REGISTRY_REPO}/issues", state="all") if "pull_request" not in i]
    members = read_members(args.members) if args.members else registered_members(comments, issues)
    cache = {}
    if args.cache and args.cache.is_file():
        cache = {r["url"]: r for r in json.loads(args.cache.read_text())["prs"]}
    links = linked_prs(ROOT / "pr-links.json") | submitted_prs(comments) | submission_issues(issues)
    if not args.no_llm and not configured():
        parser.error("Set ANTHROPIC_BASE_URL and ANTHROPIC_API_KEY or ANTHROPIC_AUTH_TOKEN, or pass --no-llm")
    rows = collect(members, cache, links, read=not args.no_llm)
    snapshot = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "repositories": REPOS, "members": members, "prs": rows}
    write_site(snapshot, args.out)
    if args.cache:
        args.cache.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.out / "data/prs.json", args.cache)
    print(f"Built {len(rows)} PRs across {len(REPOS)} repositories for {len(members)} registered members.")


if __name__ == "__main__":
    main()
