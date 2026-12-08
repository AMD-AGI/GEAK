"""Find candidate co-authored PRs and resolve explicit credits to registered GitHub users."""
from datetime import date, timedelta
import re
from urllib.parse import urlencode

API = "https://api.github.com"
TRAILER = re.compile(r"^\s*(?:[-*]\s+)?co-authored-by:\s*(.*?)\s*$", re.I)
HANDLE = re.compile(r"@([a-z0-9][a-z0-9-]*)", re.I)


def authored_prs(members, repos_by_id, graphql):
    """Cross-check the repository creator listings against GitHub's per-user PR index."""
    query = """query($login:String!, $cursor:String) {
      user(login:$login) { pullRequests(first:100, after:$cursor) {
        nodes { number repository { id } }
        pageInfo { hasNextPage endCursor }
      } }
    }"""
    for login in members:
        cursor = None
        while True:
            page = graphql(query, {"login": login, "cursor": cursor})["user"]["pullRequests"]
            for pr in page["nodes"]:
                repo = repos_by_id.get(pr["repository"]["id"])
                if repo:
                    yield repo, pr["number"]
            if not page["pageInfo"]["hasNextPage"]:
                break
            cursor = page["pageInfo"]["endCursor"]


def trailer_authors(text):
    # Ignore examples in Markdown code blocks, quoted replies, and HTML comments.
    fence = None
    for line in re.sub(r"<!--.*?-->", "", text or "", flags=re.S).splitlines():
        if marker := re.match(r"^\s*(`{3,}|~{3,})", line):
            if fence is None:
                fence = marker[1]
            elif marker[1].startswith(fence):
                fence = None
            continue
        match = TRAILER.fullmatch(line)
        if not match or fence:
            continue
        name, _, address = match[1].partition("<")
        handle = HANDLE.fullmatch(name.strip())
        email = address.strip().removesuffix(">").strip().casefold()
        if handle or "@" in email:
            yield handle[1] if handle else None, email


def search_rows(page, kind, query, start=None, end=None):
    qualified = query
    if start is not None:
        field = "created" if kind == "issues" else "committer-date"
        qualified += f" {field}:{start}..{end}"
    url = f"{API}/search/{kind}?" + urlencode({"q": qualified, "per_page": 100})
    data, more = page(url)
    if data["total_count"] > 1000 or data["incomplete_results"]:
        start, end = start or date(1970, 1, 1), end or date.today() + timedelta(days=1)
        if start >= end:
            raise RuntimeError(f"GitHub search did not return a complete {kind} page for {start}")
        mid = start + (end - start) // 2
        yield from search_rows(page, kind, query, start, mid)
        yield from search_rows(page, kind, query, mid + timedelta(days=1), end)
        return
    yield from data["items"]
    while more:
        data, more = page(more)
        if data["incomplete_results"]:
            raise RuntimeError(f"Incomplete GitHub search page for {kind}")
        yield from data["items"]


def discover(repos, profiles, page, items):
    scope = " ".join("repo:" + repo for repo in repos)
    terms = {s.strip() for p in profiles for s in (p["login"], p.get("name"), p.get("email")) if s and s.strip()}
    candidates, commits = set(), set()
    for term in sorted(terms):
        # Treat public profile text as search text, not as extra qualifiers.
        term = " ".join(term.replace('"', ' ').replace('\\', ' ').split())
        if not term:
            continue
        query = f'{scope} "Co-authored-by" "{term}"'
        for hit in search_rows(page, "issues", "is:pr in:body " + query):
            repo = hit["repository_url"].removeprefix(API + "/repos/")
            if repo in repos:
                candidates.add((repo, hit["number"]))
        for hit in search_rows(page, "commits", query):
            repo = hit["repository"]["full_name"]
            if repo in repos:
                commits.add((repo, hit["sha"]))
    for repo, sha in sorted(commits):
        for pr in items(f"/repos/{repo}/commits/{sha}/pulls"):
            if pr["base"]["repo"]["full_name"] == repo:
                candidates.add((repo, pr["number"]))
    return candidates


AUTHORS = "authors(first:100){nodes{email user{login}} pageInfo{hasNextPage endCursor}}"
COMMIT = "oid url " + AUTHORS
PR_COMMITS = """query($owner:String!,$repo:String!,$n:Int!,$cursor:String){
  repository(owner:$owner,name:$repo){pullRequest(number:$n){
    mergeCommit{COMMIT} commits(first:50,after:$cursor){nodes{commit{COMMIT}} pageInfo{hasNextPage endCursor}}
  }}
}""".replace("COMMIT", COMMIT)
MORE_AUTHORS = """query($owner:String!,$repo:String!,$sha:GitObjectID!,$cursor:String!){
  repository(owner:$owner,name:$repo){object(oid:$sha){... on Commit{
    authors(first:100,after:$cursor){nodes{email user{login}} pageInfo{hasNextPage endCursor}}
  }}}
}"""


def commit_authors(repo, pr, graphql, page, items):
    """Yield (evidence URL, linked login, email, co-author flag). Emails stay in memory."""
    if graphql:
        owner, name = repo.split("/")
        variables = {"owner": owner, "repo": name, "n": pr["number"], "cursor": None}
        while True:
            data = graphql(PR_COMMITS, variables)["repository"]["pullRequest"]
            batch = data["commits"]
            commits = [n["commit"] for n in batch["nodes"]]
            if not variables["cursor"] and pr["merged_at"] and data["mergeCommit"]:
                commits.insert(0, data["mergeCommit"])
            for commit in commits:
                authors = commit["authors"]
                primary = True
                while True:
                    for person in authors["nodes"]:
                        yield commit["url"], (person["user"] or {}).get("login"), (person["email"] or "").casefold(), not primary
                        primary = False
                    if not authors["pageInfo"]["hasNextPage"]:
                        break
                    args = {"owner": owner, "repo": name, "sha": commit["oid"], "cursor": authors["pageInfo"]["endCursor"]}
                    authors = graphql(MORE_AUTHORS, args)["repository"]["object"]["authors"]
            if not batch["pageInfo"]["hasNextPage"]:
                return
            variables["cursor"] = batch["pageInfo"]["endCursor"]

    # Public REST also supports local builds without a GraphQL token.
    commits = list(items(f"/repos/{repo}/pulls/{pr['number']}/commits"))
    if pr.get("commits", 0) > len(commits):
        raise RuntimeError("Set GITHUB_TOKEN to read all commits on this PR: " + pr["html_url"])
    if pr["merged_at"] and pr.get("merge_commit_sha"):
        merge, _ = page(f"{API}/repos/{repo}/commits/{pr['merge_commit_sha']}")
        commits.insert(0, merge)
    for commit in commits:
        raw = commit["commit"]
        yield commit["html_url"], (commit["author"] or {}).get("login"), (raw["author"].get("email") or "").casefold(), False
        for handle, email in trailer_authors(raw["message"]):
            yield commit["html_url"], handle, "" if handle else email, True


def team_credits(profiles, pulls, by_commit):
    members = {p["login"].casefold(): p["login"] for p in profiles}
    emails = {}
    for p in profiles:
        login = p["login"]
        for email in (p.get("email"), f"{login}@users.noreply.github.com", f"{p['id']}+{login}@users.noreply.github.com"):
            if email:
                emails[email.casefold()] = login
    # GitHub-linked commit identities resolve real-name trailers across PRs, even when the account email is private.
    for authors in by_commit.values():
        for _, login, email, _ in authors:
            if email and login and login.casefold() in members:
                emails[email] = members[login.casefold()]
    result = {}
    for key, pr in pulls.items():
        sources = {}
        authors = list(by_commit[key])
        authors.extend((pr["html_url"], login, email, True) for login, email in trailer_authors(pr.get("body")))
        opener = (pr.get("user") or {}).get("login", "").casefold()
        for url, login, email, secondary in authors:
            member = members.get(login.casefold()) if login else emails.get(email)
            if secondary and member and member.casefold() != opener:
                sources.setdefault(member, url)
        result[key] = [{"login": m, "url": sources[m]} for m in sorted(sources, key=str.casefold)]
    return result
