#!/usr/bin/env python3
"""Build a static snapshot of public upstream PRs authored by registered GitHub users."""
import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import Request, urlopen

from extract import extract

ROOT = Path(__file__).resolve().parents[1]
REPOS = ("vllm-project/vllm", "sgl-project/sglang", "sgl-project/sgl-amd-mono", "ROCm/aiter", "AMD-AGI/AKLR")
API = "https://api.github.com"
LOGIN = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?")


def read_members(path):
    members = json.loads(path.read_text())
    if not isinstance(members, list) or any(not isinstance(m, str) or not LOGIN.fullmatch(m) for m in members):
        raise ValueError("members.json must be an array of GitHub logins, without @")
    if len({m.lower() for m in members}) != len(members):
        raise ValueError("Duplicate GitHub login")
    return members


def page(url):
    if urlsplit(url).netloc != "api.github.com":
        raise ValueError("Unexpected GitHub API host")
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "GEAK-upstream-dashboard",
               "X-GitHub-Api-Version": "2022-11-28"}
    if token := os.environ.get("GITHUB_TOKEN"):
        headers["Authorization"] = "Bearer " + token
    for attempt in range(4):
        try:
            with urlopen(Request(url, headers=headers), timeout=40) as response:
                links = response.headers.get("Link", "")
                next_page = re.search(r'<([^>]+)>;\s*rel="next"', links)
                return json.load(response), next_page[1] if next_page else None
        except HTTPError as error:
            if attempt == 3 or error.code not in {429, 500, 502, 503, 504}:
                raise RuntimeError(f"GitHub returned HTTP {error.code} for {url}") from error
            time.sleep(int(error.headers.get("Retry-After", 2 ** attempt)))
        except URLError:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def items(path, **params):
    url = API + path + "?" + urlencode({**params, "per_page": 100})
    while url:
        batch, url = page(url)
        yield from batch


def collect(members, cache):
    records = {}
    if not members:
        return []
    now = datetime.now(timezone.utc)
    for member in members:
        user, _ = page(f"{API}/users/{member}")
        if user["login"].casefold() != member.casefold():
            raise ValueError(f"Update the roster to the current GitHub login for {member}")
    for repo in REPOS:
        metadata, _ = page(f"{API}/repos/{repo}")
        if metadata["visibility"] != "public":
            raise ValueError(f"Expected a public upstream repository: {repo}")
        for member in members:
            for issue in items(f"/repos/{repo}/issues", state="all", creator=member):
                author = (issue.get("user") or {}).get("login", "")
                if "pull_request" not in issue or author.lower() != member.lower():
                    continue
                url, updated = issue["html_url"], issue["updated_at"]
                pr = issue["pull_request"]
                if "merged_at" not in pr and issue["state"] == "closed":
                    pr, _ = page(f"{API}/repos/{repo}/pulls/{issue['number']}")
                state = "merged" if pr.get("merged_at") else issue["state"]
                row = {"repo": repo, "number": issue["number"], "url": url, "title": issue["title"],
                       "author": author, "state": state, "updated_at": updated,
                       "created_at": issue["created_at"], "merged_at": pr.get("merged_at"),
                       "closed_at": issue.get("closed_at")}
                old = cache.get(url)
                if (old and old.get("extracted_at") and {"kernel_gain", "model_gain"} <= old["details"].keys() and
                        old["updated_at"] == updated and old["state"] == state and
                        datetime.fromisoformat(old["extracted_at"]) > now - timedelta(days=7)):
                    row["details"] = old["details"]
                    row["extracted_at"] = old["extracted_at"]
                else:
                    sources = [(url, issue.get("body") or "")]
                    if issue.get("comments"):
                        for comment in items(f"/repos/{repo}/issues/{issue['number']}/comments"):
                            if (comment.get("user") or {}).get("login", "").lower() == member.lower():
                                sources.append((comment["html_url"], comment.get("body") or ""))
                    row["details"] = extract(row["title"], sources)
                    row["extracted_at"] = now.isoformat(timespec="seconds")
                records[url] = row
    return sorted(records.values(), key=lambda r: (r["updated_at"], r["repo"], r["number"]), reverse=True)


def registration_url():
    repo = os.environ.get("DASHBOARD_ROSTER_REPO")
    branch = os.environ.get("DASHBOARD_ROSTER_BRANCH")
    if not (repo and branch):
        repo, branch = "AMD-AGI/GEAK", "main"
        try:
            tracking = subprocess.check_output(
                ["git", "rev-parse", "--abbrev-ref", "@{upstream}"], cwd=ROOT,
                text=True, stderr=subprocess.DEVNULL,
            ).strip()
            remote, _, upstream_branch = tracking.partition("/")
            origin = subprocess.check_output(
                ["git", "remote", "get-url", remote], cwd=ROOT, text=True, stderr=subprocess.DEVNULL,
            ).strip().rstrip("/").removesuffix(".git")
            match = re.fullmatch(r"(?:https://github\.com/|(?:ssh://)?git@github\.com[:/])([\w.-]+/[\w.-]+)", origin)
            if match and upstream_branch:
                repo, branch = match[1], upstream_branch
        except (OSError, subprocess.CalledProcessError):
            pass
    return f"https://github.com/{quote(repo)}/edit/{quote(branch)}/dashboard/members.json"


def write_site(snapshot, dest):
    dest.mkdir(parents=True, exist_ok=True)
    data = json.dumps(snapshot, ensure_ascii=False, separators=(",", ":"))
    (dest / "data").mkdir(exist_ok=True)
    (dest / "data" / "prs.json").write_text(data + "\n", encoding="utf-8")
    template = (ROOT / "site/index.html").read_text()
    # Inline assets so the same artifact works in Pages and when opened directly from disk.
    substitutions = {"STYLE": (ROOT / "site/site.css").read_text(),
                     "APP": (ROOT / "site/site.js").read_text(),
                     "REGISTER": registration_url(),
                     "DATA": data.replace("<", "\\u003c")}
    html = re.sub(r"@@(STYLE|APP|REGISTER|DATA)@@", lambda m: substitutions[m[1]], template)
    (dest / "index.html").write_text(html, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--members", type=Path, default=ROOT / "members.json")
    parser.add_argument("--out", type=Path, default=ROOT / "dist")
    parser.add_argument("--cache", type=Path, help="Previous data/prs.json from the same extractor version")
    args = parser.parse_args()
    members = read_members(args.members)
    cache = {}
    if args.cache and args.cache.is_file():
        cache = {r["url"]: r for r in json.loads(args.cache.read_text())["prs"]}
    rows = collect(members, cache)
    snapshot = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "repositories": REPOS, "members": members, "prs": rows}
    write_site(snapshot, args.out)
    if args.cache:
        args.cache.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.out / "data/prs.json", args.cache)
    print(f"Built {len(rows)} PRs across {len(REPOS)} repositories for {len(members)} registered members.")


if __name__ == "__main__":
    main()
