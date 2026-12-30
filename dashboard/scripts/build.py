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
from llm import ExtractionError, configured, extract, extractor, metric_uplifts, uplift_bounds

ROOT = Path(__file__).resolve().parents[1]
REPOS = ("vllm-project/vllm", "sgl-project/sglang", "sgl-project/sgl-amd-mono", "lightseekorg/tokenspeed", "ROCm/ATOM",
         "ROCm/aiter", "ROCm/FlyDSL", "Inferact/amd-kernels", "SemiAnalysisAI/InferenceX", "AMD-AGI/AKLR")
# How private repositories appear on the dashboard; their PR links keep the real repository.
PRIVATE_REPO_NAMES = {"inferact/moo": "Inferact/vllm", "inferact/amd-kernels-day0": "vllm(amd-kernels)"}
API = "https://api.github.com"
REGISTRY_REPO = "AMD-AGI/GEAK"
REGISTRATION_ISSUE = 689
MEMBER_LABEL = "dashboard-member"
SUBMISSION_PREFIX = "[Dashboard PR]"
# GitHub's author_association values for people who can submit private PR records on an author's behalf.
MAINTAINERS = {"OWNER", "MEMBER", "COLLABORATOR"}
LOGIN = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?")
CONFIRMED_MEMBER = re.compile(rf"- \[[xX]\] @({LOGIN.pattern})")
PR_URL = re.compile(r"https://github\.com/([\w.-]+/[\w.-]+)/pull/([1-9][0-9]{0,17})"
                    r"(?:/(?:files|changes|commits|checks))?/?(?:[?#][^\s]*)?", re.I)
# PRs submitted from this UTC time on, and PRs by members checked under "GEAK mention required" in the registration
# issue, count only when the title, the description or an author's comment names GEAK.
GEAK_MENTION = re.compile(r"(?<![a-z])geak(?![a-z])", re.I)
GEAK_MENTION_REQUIRED_FROM = "2026-12-16T00:00:00Z"


def read_members(path):
    try:
        members = json.loads(path.read_text())
    except json.JSONDecodeError as error:
        raise ValueError(f'Use double quotes around each GitHub login in {path.name}, for example ["octocat"].') from error
    if not isinstance(members, list) or any(not isinstance(m, str) or not LOGIN.fullmatch(m) for m in members):
        raise ValueError(f"{path.name} must be an array of GitHub logins, without @")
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


def confirmed_members(body, heading="## confirmed members"):
    members = set()
    in_checklist = False
    for line in body.splitlines():
        line = line.strip()
        if line.startswith("#"):
            in_checklist = line.casefold() == heading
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


def mention_required_members(issues):
    """Members a maintainer checked under "GEAK mention required" in the registration issue body."""
    body = next((i.get("body") or "" for i in issues if i["number"] == REGISTRATION_ISSUE), "")
    return confirmed_members(body, "## geak mention required")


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


def geak_credited(author, coauthors, registered, sources, mention_required, created_at):
    """A PR submitted from GEAK_MENTION_REQUIRED_FROM on, or whose registered credits are all mention-required
    members, counts only if its text names GEAK."""
    credited = {author.casefold()} & registered | {c["login"].casefold() for c in coauthors}
    required = created_at >= GEAK_MENTION_REQUIRED_FROM or credited <= mention_required
    return not required or any(GEAK_MENTION.search(text) for _, text in sources)


def collect(members, cache, links=(), *, read=True, mention_required=frozenset()):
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
        # Closed unmerged PRs and drafts do not count; a draft marked ready appears on the next scan.
        if not pr["merged_at"] and (pr["state"] == "closed" or pr["draft"]):
            continue
        opener = (pr.get("user") or {}).get("login") or "Deleted user"
        blocks = description_blocks(pr.get("body_html"))
        author, coauthors = description_authors(pr, blocks, profiles)
        if author.casefold() not in registered and not coauthors:
            continue
        state = "merged" if pr["merged_at"] else "submitted"
        url, updated = pr["html_url"], pr["updated_at"]
        discussion = list(items(f"/repos/{repo}/issues/{number}/comments")) if pr.get("comments") else []
        sources = [(url, pr.get("body") or "")]
        authors = {opener.casefold(), author.casefold(), *(c["login"].casefold() for c in coauthors)}
        for comment in discussion:
            if (comment.get("user") or {}).get("login", "").casefold() in authors:
                sources.append((comment["html_url"], comment.get("body") or ""))
        if not geak_credited(author, coauthors, registered, [*sources, (url, pr["title"])], mention_required,
                             pr["created_at"]):
            continue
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
        records.append(read_details(row, sources, cache.get(url), now, read))
    return ranked(records)


def read_details(row, sources, old, now, read):
    # Status, timestamps and reviews refresh on every scan. The LLM reads a PR again only when the
    # text it reads (title, description, the authors' comments) or the extractor changes.
    url = row["url"]
    row["sources_digest"] = hashlib.sha256(json.dumps([row["title"], sources]).encode()).hexdigest()
    unchanged = old and old.get("extracted_at") and old["details"].get("extractor") == extractor() and (
        old.get("sources_digest") == row["sources_digest"] or
        # Snapshots from before the digest existed: fall back to the PR's update time once.
        ("sources_digest" not in old and old["updated_at"] == row["updated_at"]))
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
            print(f"Reusing the previous reading of {row['repo']}#{row['number']}.")
            row["details"], row["extracted_at"] = old["details"], old["extracted_at"]
    for entry in row["details"]["kernel_gain"] + row["details"]["model_gain"]:
        if isinstance(entry.get("uplift"), (int, float)):
            # The page shows every group of results as its range, so each result carries both ends.
            entry["uplift_low"] = uplift_bounds(entry)[0]
    row.update(metric_uplifts(row["details"]["model_gain"]))
    return row


def ranked(records):
    # The highest P90 interactivity geomean leads. PRs without one follow, most recently updated first.
    return sorted(records, key=lambda r: (r["p90_uplift"] is not None, r["p90_uplift"] or 0,
                                          r["updated_at"], r["repo"], r["number"]), reverse=True)


def timestamp(value, name, url):
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", value):
        raise ValueError(f"{name} must be a UTC time such as 2026-12-01T08:00:00Z: {url}")
    return value


def private_record(entry):
    """One hand-entered PR from a repository the dashboard cannot read, e.g. a private Inferact repository."""
    url = entry.get("url") if isinstance(entry, dict) else None
    match = PR_URL.fullmatch(url.strip()) if isinstance(url, str) else None
    if not match:
        raise ValueError(f"Expected a GitHub pull request URL: {url}")
    repo, number = match[1], int(match[2])
    if any(repo.casefold() == r.casefold() for r in REPOS):
        raise ValueError(f"{repo} is public; submit the PR link instead: {url}")
    # GitHub calls an open, non-draft PR "open"; the dashboard calls it Submitted. Drafts do not count.
    state = {"open": "submitted"}.get(entry.get("state"), entry.get("state"))
    if state == "draft":
        raise ValueError(f"draft PRs are not counted; submit the PR once it is ready for review: {url}")
    if state not in {"merged", "submitted"}:
        raise ValueError(f"state must be merged or submitted (or open): {url}")
    co_authors = entry.get("co_authors") or []
    logins = [entry.get("author"), *(co_authors if isinstance(co_authors, list) else [None])]
    if any(not isinstance(login, str) or not LOGIN.fullmatch(login) for login in logins):
        raise ValueError(f"author and co_authors must be GitHub logins, without @: {url}")
    if not isinstance(entry.get("title"), str) or not entry["title"].strip():
        raise ValueError(f"title is required: {url}")
    if not isinstance(entry.get("description", ""), str) or not isinstance(entry.get("base_branch", ""), str):
        raise ValueError(f"description and base_branch must be text: {url}")
    models = entry.get("models")
    if models is not None and (not isinstance(models, list) or
                               not all(isinstance(m, str) and m.strip() for m in models)):
        raise ValueError(f"models must be a list of model names: {url}")
    created = timestamp(entry.get("created_at"), "created_at", url)
    merged = timestamp(entry.get("merged_at"), "merged_at", url) if state == "merged" else None
    if state != "merged" and entry.get("merged_at"):
        raise ValueError(f"merged_at is only for merged PRs: {url}")
    updated = timestamp(entry.get("updated_at") or merged or created, "updated_at", url)
    return {"repo": PRIVATE_REPO_NAMES.get(repo.casefold(), repo), "number": number,
            "url": f"https://github.com/{repo}/pull/{number}",
            "title": entry["title"].strip(), "author": logins[0], "co_authors": logins[1:], "state": state,
            "created_at": created, "merged_at": merged, "updated_at": updated,
            "base_branch": entry.get("base_branch") or None, "description": entry.get("description", ""),
            "models": [m.strip() for m in models] if models else None}


def read_private_prs(path):
    entries = json.loads(path.read_text())
    if not isinstance(entries, list):
        raise ValueError("private-prs.json must contain an array of PR records")
    return [private_record(entry) for entry in entries]


def private_submissions(issues, members):
    """Private PR records pasted into the Submit PR form, one record or an array of them per issue. Anyone can
    open an issue, so a record counts only from a registered member who is its author or co-author, or from a
    maintainer (a member or collaborator of this repository, who could edit private-prs.json anyway). The latest
    edit of a PR's record wins."""
    registered = {m.casefold() for m in members}
    records = {}
    for issue in sorted(issues, key=lambda i: i["updated_at"]):
        if "pull_request" in issue or not issue["title"].casefold().startswith(SUBMISSION_PREFIX.casefold()):
            continue
        text = re.sub(r"^```\w*\n|\n?```$", "", (issue.get("body") or "").strip()).strip()
        if not text.startswith(("{", "[")):
            continue
        try:
            entries = json.loads(text)
        except ValueError as error:
            print(f"Skipping submission issue #{issue['number']}: {error}")
            continue
        user = ((issue.get("user") or {}).get("login") or "").casefold()
        maintainer = issue.get("author_association") in MAINTAINERS
        # Each record stands on its own: a bad one does not hold back the rest of the issue.
        for entry in entries if isinstance(entries, list) else [entries]:
            try:
                record = private_record(entry)
            except (ValueError, TypeError) as error:
                print(f"Skipping a record in submission issue #{issue['number']}: {error}")
                continue
            credited = {login.casefold() for login in [record["author"], *record["co_authors"]]}
            if not maintainer and (user not in registered or user not in credited):
                print(f"Skipping {record['url']} in submission issue #{issue['number']}: "
                      "the submitter must be a registered author or co-author, or a maintainer.")
                continue
            records[record["url"]] = record
    return list(records.values())


def collect_private(entries, members, cache, *, read=True, mention_required=frozenset()):
    now = datetime.now(timezone.utc)
    registered = {m.casefold(): m for m in members}
    rows = []
    for entry in entries:
        # The same rule as public PRs: a registered author or co-author.
        coauthors = [{"login": registered[c.casefold()], "url": entry["url"]} for c in entry["co_authors"]
                     if c.casefold() in registered and c.casefold() != entry["author"].casefold()]
        if entry["author"].casefold() not in registered and not coauthors:
            print(f"Skipping {entry['repo']}#{entry['number']}: no registered author or co-author.")
            continue
        if not geak_credited(entry["author"], coauthors, set(registered),
                             [(entry["url"], entry["title"]), (entry["url"], entry["description"])],
                             mention_required, entry["created_at"]):
            print(f"Skipping {entry['repo']}#{entry['number']}: the title and description do not name GEAK.")
            continue
        row = {**entry, "author": registered.get(entry["author"].casefold(), entry["author"]), "co_authors": coauthors,
               "closed_at": entry["merged_at"], "description_blocks": [], "reviews": [], "private": True}
        models = row.pop("models")
        row = read_details(row, [(row["url"], row["description"])], cache.get(row["url"]), now, read)
        if models:
            # The author's model names replace the LLM's reading, e.g. for a kernel the description ties to no model.
            row["details"] = {**row["details"], "models": [{"text": m, "url": row["url"]} for m in dict.fromkeys(models)]}
        rows.append(row)
    return rows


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
    mention_required = mention_required_members(issues)
    cache = {}
    if args.cache and args.cache.is_file():
        cache = {r["url"]: r for r in json.loads(args.cache.read_text())["prs"]}
    links = linked_prs(ROOT / "pr-links.json") | submitted_prs(comments) | submission_issues(issues)
    if not args.no_llm and not configured():
        parser.error("Set ANTHROPIC_BASE_URL and ANTHROPIC_API_KEY or ANTHROPIC_AUTH_TOKEN, or pass --no-llm")
    # A record in private-prs.json, kept by maintainers, overrides a submitted one.
    private = {r["url"]: r for r in private_submissions(issues, members)}
    private.update({r["url"]: r for r in read_private_prs(ROOT / "private-prs.json")})
    private = list(private.values())
    rows = ranked(collect(members, cache, links, read=not args.no_llm, mention_required=mention_required) +
                  collect_private(private, members, cache, read=not args.no_llm, mention_required=mention_required))
    # Private repositories feed the repository filter but not the Submit PR link form.
    snapshot = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "repositories": REPOS, "private_repositories": sorted({r["repo"] for r in private}, key=str.casefold),
                "members": members, "prs": rows}
    write_site(snapshot, args.out)
    if args.cache:
        args.cache.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.out / "data/prs.json", args.cache)
    print(f"Built {len(rows)} PRs across {len(REPOS)} repositories for {len(members)} registered members.")


if __name__ == "__main__":
    main()
