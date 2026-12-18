"""Find candidate co-authored PRs and resolve explicit credits to registered GitHub users."""
from datetime import date, timedelta
import re
from urllib.parse import urlencode

API = "https://api.github.com"
ROLE = re.compile(r"(?:^|(?<=[.!?;])\s+)\s*(?:[-*]\s+)?(primary author|co[- ]authors?|co[- ]authored[- ]by)"
                  r"\b(?:\s*[:：]\s*|\s+)(.+?)\s*[.!;]?\s*$", re.I)
LOGIN = r"[a-z0-9](?:[a-z0-9-]{0,37}[a-z0-9])?"
HANDLE = "@" + LOGIN
HANDLE_LIST = re.compile(rf"{HANDLE}(?:(?:\s*,\s*(?:and\s+)?|\s+(?:(?:and|&)\s+)?){HANDLE})*", re.I)
EMAIL_SUFFIX = re.compile(r"(?:^|\s)<?([^\s<>@]+@[^\s<>@]+\.[^\s<>@]+)>?$")
PROSE_CREDIT = re.compile(rf"\bwork by @?({LOGIN})\s+\(credited with co-authored-by\)|"
                          rf"\b(?:credits|lists|names|keeps) @?({LOGIN}) as a co-author\b", re.I)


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
            for pr in filter(None, page["nodes"]):
                repo = repos_by_id.get(pr["repository"]["id"])
                if repo:
                    yield repo, pr["number"]
            if not page["pageInfo"]["hasNextPage"]:
                break
            cursor = page["pageInfo"]["endCursor"]


def search_rows(page, query, start=None, end=None):
    qualified = query
    if start is not None:
        qualified += f" created:{start}..{end}"
    url = f"{API}/search/issues?" + urlencode({"q": qualified, "per_page": 100})
    data, more = page(url)
    if data["total_count"] > 1000 or data["incomplete_results"]:
        start, end = start or date(1970, 1, 1), end or date.today() + timedelta(days=1)
        if start >= end:
            raise RuntimeError(f"GitHub search did not return a complete PR search page for {start}")
        mid = start + (end - start) // 2
        yield from search_rows(page, query, start, mid)
        yield from search_rows(page, query, mid + timedelta(days=1), end)
        return
    yield from data["items"]
    while more:
        data, more = page(more)
        if data["incomplete_results"]:
            raise RuntimeError("Incomplete GitHub PR search page")
        yield from data["items"]


def discover(repos, profiles, page):
    scope = " ".join("repo:" + repo for repo in repos)
    terms = {s.strip() for p in profiles for s in (p["login"], p.get("name"), p.get("email")) if s and s.strip()}
    candidates = set()
    for term in sorted(terms):
        # Treat public profile text as search text, not as extra qualifiers.
        term = " ".join(term.replace('"', ' ').replace('\\', ' ').split())
        if not term:
            continue
        for hit in search_rows(page, f'is:pr in:body {scope} "{term}"'):
            repo = hit["repository_url"].removeprefix(API + "/repos/")
            if repo in repos and hit.get("pull_request"):
                candidates.add((repo, hit["number"]))
    return candidates


def credit_text(blocks):
    """Read visible prose from GitHub's rendered description, preserving field boundaries."""
    for block in blocks:
        if isinstance(block, str):
            yield block
            continue
        tag, *children = block
        if tag in {"blockquote", "pre"}:
            yield "\n"
        elif tag == "code":
            value = "".join(credit_text(children)).strip()
            yield value if re.fullmatch(HANDLE, value, re.I) else " "
        elif tag in {"b", "strong", "i", "em"}:
            yield from credit_text(children)
        else:
            yield "\n"
            yield from credit_text(children)
            yield "\n"


def credit_lines(body, blocks):
    if blocks:
        yield from "".join(credit_text(blocks)).splitlines()
        return
    fence = ""
    for line in re.sub(r"<!--.*?(?:-->|$)", "", body or "", flags=re.S).splitlines():
        marker = re.match(r"^ {0,3}(`{3,}|~{3,})", line)
        if marker:
            if not fence:
                fence = marker[1]
            elif marker[1].startswith(fence):
                fence = ""
        elif not fence and not line.startswith(("    ", "\t")) and not line.lstrip().startswith(">"):
            line = re.sub(rf"`+({HANDLE})`+", r"\1", line, flags=re.I)
            yield re.sub(r"`+[^`]*`+", " ", line)


def description_authors(pr, blocks, profiles):
    """Resolve explicit PR description credits and fall back to the GitHub opener for primary author."""
    members = {p["login"].casefold(): p["login"] for p in profiles}
    emails = {}
    for p in profiles:
        login = p["login"]
        for email in (p.get("email"), f"{login}@users.noreply.github.com", f"{p['id']}+{login}@users.noreply.github.com"):
            if email:
                emails[email.casefold()] = login

    primary, coauthors = set(), set()
    for line in credit_lines(pr.get("body"), blocks):
        for acknowledgment in PROSE_CREDIT.finditer(line):
            coauthors.add((acknowledgment[1] or acknowledgment[2]).casefold())
        match = ROLE.search(line)
        if not match:
            continue
        names = match[2].strip()
        email = EMAIL_SUFFIX.search(names)
        if email:
            names = names[:email.start()].strip()
        if HANDLE_LIST.fullmatch(names):
            logins = [handle[1:].casefold() for handle in re.findall(HANDLE, names, re.I)]
        elif email and "@" not in names and email[1].casefold() in emails:
            logins = [emails[email[1].casefold()].casefold()]
        else:
            continue
        if match[1].casefold() == "primary author":
            primary.update(logins)
        else:
            coauthors.update(logins)
    opener = (pr.get("user") or {}).get("login") or "Deleted user"
    author = next(iter(primary)) if len(primary) == 1 else opener
    author = members.get(author.casefold(), author)
    coauthors.discard(author.casefold())
    return author, [{"login": members[m], "url": pr["html_url"]} for m in sorted(coauthors & members.keys())]
