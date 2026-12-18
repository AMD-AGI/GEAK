"use strict";
const snapshot = JSON.parse(document.getElementById("snapshot").textContent);
const $ = id => document.getElementById(id);
// Drafts are not collected: a PR counts once it is submitted for review.
const statuses = {all: "All PRs", merged: "Merged", submitted: "Submitted"};
const fields = {kernels: "Kernel", models: "Model", stages: "Stage", kernel_gain: "Kernel gain", model_gain: "Model gain (E2E)"};
const params = new URLSearchParams(location.search);
function listParam(name) {
  return (params.get(name) || "").split(",").filter(Boolean);
}
// Every filter takes several values; an empty set means no restriction.
const states = new Set(listParam("state").map(s => s === "open" ? "submitted" : s).filter(s => s !== "all" && Object.hasOwn(statuses, s)));
const chosen = {repo: new Set(), author: new Set()};
let page = 0;
const pageSize = 25;
const week = 7 * 24 * 3600 * 1000;
// The week is whole UTC days, like the date filter: from=<weekStart> gives the same PRs.
const weekStart = new Date(new Date(snapshot.generated_at) - week).toISOString().slice(0, 10);
const sinceWeekStart = t => Boolean(t) && t.slice(0, 10) >= weekStart;
// Hand-entered PRs from repositories the dashboard cannot read join the filters, not the Submit PR link form.
const filterRepositories = [...snapshot.repositories, ...(snapshot.private_repositories || [])];
// Tracked repositories go by their short name; private ones keep their full display name, e.g. Inferact/vllm.
const shortRepo = repo => snapshot.repositories.includes(repo) ? repo.split("/")[1] : repo;
// A private row's number belongs to the real repository in its link, e.g. Inferact/amd-kernels-day0.
const linkedRepo = pr => /^https:\/\/github\.com\/([\w.-]+\/[\w.-]+)\/pull\//i.exec(pr.url)?.[1] || pr.repo;
const dateInputs = ["from", "to"];
const sorts = {
  updated: (a, b) => b.updated_at.localeCompare(a.updated_at),
  submitted: (a, b) => b.created_at.localeCompare(a.created_at)
};

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function link(text, url) {
  const source = /^https:\/\/github\.com\/(?<path>[\w.-]+\/[\w.-]+\/(?:(?:pull|issues)\/\d+(?:\/files)?|commit\/[a-f0-9]{40}))(?<fragment>#(?:issuecomment-|pullrequestreview-|discussion_r|r)\d+)?$/i.exec(url);
  if (!source) return element("span", "", text);
  const node = element("a", "", text);
  node.href = "https://github.com/";
  node.pathname = "/" + source.groups.path;
  node.hash = source.groups.fragment || "";
  return node;
}

function formatDate(iso) {
  return new Intl.DateTimeFormat("en-GB", {
    year: "numeric", month: "short", day: "numeric", timeZone: "UTC",
    hour: "2-digit", minute: "2-digit", hourCycle: "h23"
  }).format(new Date(iso));
}

function multiLabel(id) {
  const values = [...chosen[id]];
  $(id).querySelector("summary").textContent = !values.length ? $(id).dataset.all :
    values.length === 1 ? values[0] : values.length + " " + $(id).dataset.unit;
}

function fillMulti(id, values) {
  const wanted = new Set(listParam(id).map(v => v.toLowerCase()));
  const box = $(id).querySelector("fieldset");
  for (const value of values) {
    const option = element("label");
    const check = element("input");
    check.type = "checkbox";
    check.value = value;
    check.checked = wanted.has(value.toLowerCase());
    if (check.checked) chosen[id].add(value);
    check.addEventListener("change", () => {
      chosen[id][check.checked ? "add" : "delete"](value);
      multiLabel(id);
      page = 0;
      render();
    });
    option.append(check, " " + value);
    box.append(option);
  }
  multiLabel(id);
}

function labeledCell(label, className) {
  const cell = element("span", "cell " + className);
  cell.append(element("span", "cell-label", label));
  return cell;
}

function timeCell(label, timestamp) {
  const cell = labeledCell(label, "stamp");
  if (timestamp) {
    const utc = new Date(timestamp).toISOString();
    const time = element("time");
    time.dateTime = timestamp;
    time.title = utc;
    time.append(utc.slice(0, 10), element("span", "clock", utc.slice(11, 19)));
    cell.append(time);
  } else {
    cell.append(element("span", "missing", "—"));
    cell.title = "Not merged";
  }
  return cell;
}

function uplift(pr) {
  return pr.e2e_uplift == null ? "" : pr.e2e_uplift.toFixed(1).replace("-", "−") + "% E2E";
}

function upliftTitle(pr) {
  return pr.e2e_range ? "Geomean of the headline end-to-end results; range " + spanText(...pr.e2e_range, false) : "";
}

// End-to-end results outside the PR's target workloads are listed with their scope; only targets stand for the PR.
const scopeNotes = {ablation: "ablation", check: "non-target workload", subset: "subset of requests"};

function gainLabel(entry) {
  return [entry.context, entry.versus && "vs " + entry.versus, scopeNotes[entry.scope]].filter(Boolean).join(" · ");
}

function counted(entries = []) {
  // Readings from before scope was recorded, or with no target result, count every result, as in build.py.
  const target = entries.filter(e => e.scope === "target");
  return target.length ? target : entries;
}

function ranked(entries = []) {
  // Largest first in the full list of measurements.
  return [...entries].sort((a, b) => (b.uplift ?? -Infinity) - (a.uplift ?? -Infinity));
}

function bounds(entry) {
  // A result that covers several cases spans uplift_low to uplift.
  return [entry.uplift_low ?? entry.uplift, entry.uplift];
}

function gainText(value, kernel) {
  return kernel ? (1 + value / 100).toFixed(2) : value.toFixed(1).replace("-", "−");
}

function spanText(low, high, kernel) {
  const [from, to] = [gainText(low, kernel), gainText(high, kernel)];
  return (from === to ? from : from + "–" + to) + (kernel ? "×" : "%");
}

// Several results read as their full range and the geomean of their speedups, so no single favourable case
// stands for them. A result that covers several cases counts at the geometric middle of its range, as in build.py.
function spread(entries, kernel) {
  const scored = entries.filter(e => typeof e.uplift === "number");
  if (!scored.length) return null;
  const ends = scored.flatMap(bounds);
  const logs = scored.map(e => bounds(e).reduce((sum, end) => sum + Math.log1p(end / 100), 0) / 2);
  const geomean = Math.expm1(logs.reduce((a, b) => a + b, 0) / logs.length) * 100;
  return {range: spanText(Math.min(...ends), Math.max(...ends), kernel), geomean: spanText(geomean, geomean, kernel), count: scored.length};
}

// The row shows the target token throughput and P90 interactivity results when the PR reports them, otherwise all
// its target end-to-end results.
const headlineMetrics = [["Token throughput", g => metricFamily(g) === "Token throughput"],
  ["P90 interactivity", g => metricFamily(g) === "Interactivity" && /\bp90\b/i.test(g.context || "")]];

function headlines(entries = []) {
  const pool = counted(entries.filter(g => g.family !== "Other"));
  const groups = headlineMetrics.map(([label, test]) => [label, pool.filter(test)]).filter(([, group]) => group.length);
  return groups.length ? groups : pool.length ? [["", pool]] : [];
}

function gainCell(heading, entries = [], groups = entries.length ? [["", entries]] : []) {
  const cell = labeledCell(heading, "gain");
  const kernel = heading === "Kernel gain";
  const shown = groups.flatMap(([, group]) => group);
  for (const [label, group] of groups) {
    const summary = group.length > 1 && spread(group, kernel);
    if (summary) {
      cell.append(element("strong", "", summary.range));
      cell.append(element("span", "gain-context", label ? label + " · geomean " + summary.geomean :
        "Geomean " + summary.geomean + " of " + summary.count + " measurements"));
    } else {
      const [entry] = group;
      cell.append(element("strong", "", entry.text));
      if (entry.context) cell.append(element("span", "gain-context", [gainLabel(entry), entry.benchmark].filter(Boolean).join(" · ")));
    }
  }
  if (shown.length) {
    cell.title = shown.map(e => [[e.text, e.context].filter(Boolean).join(" "), e.reported && "Reported: " + e.reported, e.evidence].filter(Boolean).join("\n")).join("\n\n");
    if (entries.length > shown.length) cell.append(element("span", "gain-count", "of " + entries.length + " measurements"));
  } else {
    cell.append(element("span", "missing", "Not reported"));
  }
  return cell;
}

const reviewLabels = {
  approved: "Approved", changes_requested: "Changes requested", commented: "Commented",
  dismissed: "Review dismissed", inline: "Inline comment", reply: "Inline reply"
};

function coauthors(pr) {
  return pr.co_authors || [];
}

function metricFamily(entry) {
  if (entry.family && entry.family !== "Other") return entry.family;
  const label = (entry.context || entry.text).toLowerCase();
  if (/ttft|time[- ]to[- ]first[- ]token/.test(label)) return "TTFT";
  if (/tpot|time per output token/.test(label)) return "TPOT";
  if (/interactivity|tok(?:en)?s?\/s\/user/.test(label)) return "Interactivity";
  if (/inter[- ]token latency|\bitl\b/.test(label)) return "Inter-token latency";
  if (/e2el|(?:end[- ]to[- ]end|e2e|request|model|serving).*latency|end[- ]to[- ]end time/.test(label)) return "End-to-end latency";
  if (/request throughput|req(?:uest)?s?\/s/.test(label)) return "Request throughput";
  if (/throughput|tok(?:en)?s?\/s/.test(label)) return "Token throughput";
  return "Model gain";
}

function performancePanel(details) {
  const section = element("section", "performance");
  section.append(element("h3", "", "Performance gains"));
  const tiles = element("div", "metric-grid");
  // One tile per metric family the PR actually reports, end-to-end families first.
  const groups = new Map();
  for (const gain of details.model_gain || []) {
    const family = metricFamily(gain);
    if (!groups.has(family)) groups.set(family, []);
    groups.get(family).push(gain);
  }
  if (details.kernel_gain?.length) groups.set("Kernel gain", details.kernel_gain);
  for (const [family, entries] of groups) {
    const gains = ranked(entries);
    const kernel = family === "Kernel gain";
    const tile = element("div", kernel ? "metric-tile kernel" : "metric-tile");
    const target = kernel ? gains : counted(gains);
    const summary = target.length > 1 && spread(target, kernel);
    tile.append(element("span", "metric-label", family));
    if (summary) {
      tile.append(element("strong", "metric-range", summary.range));
      tile.append(element("small", "", "Geomean " + summary.geomean + " of " + summary.count +
        (target.length < gains.length ? " target-workload" : "") + " measurements"));
    } else {
      const first = target[0];
      tile.append(link(first.text, first.url));
      for (const note of [gainLabel(first), first.values, first.reported && "Reported: " + first.reported, first.benchmark]) {
        if (note) tile.append(element("small", note === first.benchmark ? "case-caption" : "", note));
      }
    }
    if (gains.length > 1) {
      const rest = element("details", "more-gains");
      rest.append(element("summary", "", "All " + gains.length + " measurements"));
      for (const g of gains) {
        const line = element("div");
        line.append(link(g.text, g.url), element("small", "", [gainLabel(g), g.values, g.reported && "reported " + g.reported, g.benchmark].filter(Boolean).join(" · ")));
        rest.append(line);
      }
      tile.append(rest);
    }
    tiles.append(tile);
  }
  if (groups.size) section.append(tiles);
  else section.append(element("p", "missing", "No measured kernel or end-to-end results in the PR description or the authors' comments."));
  return section;
}

function evidencePanel(details) {
  const section = element("details", "evidence-panel");
  section.append(element("summary", "", "All benchmark results and kernel details"));
  const list = element("dl");
  for (const [key, label] of Object.entries(fields)) {
    const entries = details[key] || [];
    if (!entries.length) continue;
    const group = element("div");
    group.append(element("dt", "", label));
    for (const entry of entries) {
      const item = element("dd");
      item.append(link([entry.text, entry.context && gainLabel(entry), entry.values, entry.benchmark].filter(Boolean).join(" · "), entry.url));
      if (entry.evidence && entry.evidence !== entry.context) {
        item.append(element("small", "benchmark-cases", entry.evidence));
      }
      group.append(item);
    }
    list.append(group);
  }
  section.append(list);
  return section;
}

function reviewPanel(reviews) {
  const section = element("section", "review-panel");
  section.append(element("h3", "", "Review timeline"));
  if (!reviews.length) {
    section.append(element("p", "missing", "No published reviews yet."));
    return section;
  }
  const timeline = element("ol", "timeline");
  for (const review of reviews) {
    const entry = element("li");
    entry.dataset.kind = review.kind;
    const meta = element("div", "review-meta");
    meta.append(element("b", "", "@" + review.user), link(reviewLabels[review.kind] || "Review", review.url));
    const at = element("time", "", formatDate(review.at) + " UTC");
    at.dateTime = review.at;
    meta.append(at);
    entry.append(meta);
    if (review.path) entry.append(element("small", "review-path", review.path));
    if (review.body) entry.append(element("p", "review-body", review.body));
    timeline.append(entry);
  }
  section.append(timeline);
  return section;
}

const descriptionTags = new Set("p h1 h2 h3 h4 h5 h6 ul ol li pre code blockquote strong em b i table thead tbody tr td th br".split(" "));
function descriptionNode(value) {
  if (typeof value === "string") return document.createTextNode(value);
  const [tag, ...children] = value;
  const node = descriptionTags.has(tag) ? document.createElement(tag) : document.createDocumentFragment();
  for (const child of children) node.append(descriptionNode(child));
  return node;
}

function prDetail(pr) {
  const detail = element("div", "detail");
  const meta = element("div", "detail-meta");
  const original = link("View PR on GitHub ↗", pr.url);
  original.className = "pr-link";
  meta.append(original, timeCell("Submitted time", pr.created_at), timeCell("Merged time", pr.merged_at), timeCell("Updated time", pr.updated_at));
  if (pr.base_branch) {
    const target = labeledCell("Target branch", "base-branch");
    target.append(element("code", "", pr.base_branch));
    meta.append(target);
  }
  detail.append(meta);
  if (pr.submitted_by || coauthors(pr).length) {
    const credits = element("div", "credit-links");
    credits.append(link("Credits in PR description ↗", pr.url));
    if (pr.submitted_by) credits.append(element("span", "", "Submitted by @" + pr.submitted_by));
    detail.append(credits);
  }
  detail.append(performancePanel(pr.details), evidencePanel(pr.details));
  const discussion = element("div", "discussion");
  const description = element("section", "description");
  description.append(element("h3", "", "PR description"));
  const body = element("div", "description-body");
  if (pr.description_blocks?.length) {
    body.classList.add("formatted");
    for (const block of pr.description_blocks) body.append(descriptionNode(block));
  } else {
    body.textContent = pr.description || "No description provided.";
  }
  if (pr.description && pr.description.length > 850) {
    body.classList.add("excerpt");
    const button = element("button", "more", "Read full description");
    button.type = "button";
    button.setAttribute("aria-expanded", "false");
    button.addEventListener("click", () => {
      const collapsed = body.classList.toggle("excerpt");
      button.setAttribute("aria-expanded", String(!collapsed));
      button.textContent = collapsed ? "Read full description" : "Show less";
    });
    description.append(body, button);
  } else {
    description.append(body);
  }
  discussion.append(description, reviewPanel(pr.reviews || []));
  detail.append(discussion);
  return detail;
}

function prCard(pr) {
  const card = element("details", "pr");
  card.id = "pr-" + pr.repo.toLowerCase().replace("/", "-") + "-" + pr.number;
  const heading = element("summary", "pr-heading");
  const identity = element("span", "identity");
  const repoName = shortRepo(pr.repo);
  const reference = element("span", "byline");
  reference.append(element("span", "compact-repo", repoName + " "), "#" + pr.number);
  if (pr.private) reference.append(element("span", "private", " · " + linkedRepo(pr)));
  identity.append(element("span", "title", pr.title), reference);
  const author = labeledCell("Author", "author");
  author.append("@" + pr.author);
  for (const person of coauthors(pr)) author.append(element("small", "coauthor", "Co-author @" + person.login));
  const status = element("span", "status", statuses[pr.state]);
  status.dataset.state = pr.state;
  const model = labeledCell("Model name", "model-name");
  for (const value of pr.details.models) {
    model.append(element("span", "model-chip", value.text));
  }
  if (!pr.details.models.length) model.append(element("span", "missing", "Not reported"));
  heading.append(identity, author, element("span", "repo", repoName), status, model,
    gainCell("Kernel gain", pr.details.kernel_gain), gainCell("Model gain", pr.details.model_gain, headlines(pr.details.model_gain)),
    timeCell("Submitted time", pr.created_at), timeCell("Merged time", pr.merged_at), timeCell("Updated time", pr.updated_at));
  card.append(heading);
  card.addEventListener("toggle", () => {
    if (card.open && !card.querySelector(".detail")) card.append(prDetail(pr));
  });
  if (location.hash.slice(1) === card.id) card.open = true;
  return card;
}

const searchText = new Map(snapshot.prs.map(pr => {
  const values = Object.keys(fields).flatMap(k => (pr.details[k] || []).map(v => v.text));
  return [pr.url, [pr.repo, linkedRepo(pr), "#" + pr.number, "@" + pr.author, ...coauthors(pr).map(c => "@" + c.login), pr.title, pr.details.summary, ...values].join(" ").toLowerCase()];
}));

function updateUrl() {
  const query = new URLSearchParams();
  if (states.size) query.set("state", [...states].join(","));
  for (const id of ["repo", "author"]) {
    if (chosen[id].size) query.set(id, [...chosen[id]].join(","));
  }
  for (const id of ["search", "sort", ...dateInputs]) {
    if ($(id).value) query.set(id, $(id).value);
  }
  if (location.protocol.startsWith("http")) {
    const url = new URL(location.href);
    url.search = query.toString();
    history.replaceState(null, "", url);
  }
}

function inRange(pr) {
  // Whole UTC days, inclusive at both ends. Merged ranges by merge time, Submitted by submit time,
  // and All PRs keeps a PR submitted or merged in the range, like the 7-day summary.
  if (!$("from").value && !$("to").value) return true;
  const fields = states.size === 1 && states.has("merged") ? ["merged_at"] :
    states.size && !states.has("merged") ? ["created_at"] : ["created_at", "merged_at"];
  return fields.some(field => {
    const day = (pr[field] || "").slice(0, 10);
    return Boolean(day) && (!$("from").value || day >= $("from").value) && (!$("to").value || day <= $("to").value);
  });
}

function render() {
  const term = $("search").value.trim().toLowerCase();
  const authors = new Set([...chosen.author].map(a => a.toLowerCase()));
  const filtered = snapshot.prs.filter(pr =>
    (!chosen.repo.size || chosen.repo.has(pr.repo)) &&
    (!chosen.author.size || [pr.author, ...coauthors(pr).map(c => c.login)].some(name => authors.has(name.toLowerCase()))) &&
    (!term || searchText.get(pr.url).includes(term)) &&
    inRange(pr)
  );
  for (const button of $("overview").children) {
    const s = button.dataset.state;
    const count = s === "all" ? filtered.length : filtered.filter(p => p.state === s).length;
    button.querySelector("strong").textContent = count.toLocaleString();
    button.setAttribute("aria-pressed", String(s === "all" ? !states.size : states.has(s)));
  }
  // The dropdown mirrors the status cards; several toggled cards show as "Several statuses".
  $("status").value = states.size > 1 ? "several" : [...states][0] || "";
  const matches = filtered.filter(p => !states.size || states.has(p.state));
  // The snapshot arrives ranked by E2E uplift.
  if (sorts[$("sort").value]) matches.sort(sorts[$("sort").value]);
  const pages = Math.ceil(matches.length / pageSize);
  page = Math.max(0, Math.min(page, pages - 1));
  $("counter").textContent = matches.length + (matches.length === 1 ? " contribution" : " contributions");
  $("reset").hidden = !(term || chosen.repo.size || chosen.author.size || $("sort").value || states.size ||
    dateInputs.some(id => $(id).value));
  $("list").replaceChildren(...matches.slice(page * pageSize, (page + 1) * pageSize).map(prCard));
  if (!matches.length) {
    const empty = element("div", "empty");
    const noTeam = !snapshot.members.length;
    empty.append(element("strong", "", noTeam ? "Register the first GitHub ID" : "No matching pull requests"),
      element("p", "", noTeam ? "Comment with your GitHub ID in the registration issue." :
        ($("reset").hidden ? "Registered members have no PRs in these repositories yet." : "Try another repository, author or search term.")));
    $("list").append(empty);
  }
  $("pagination").hidden = pages <= 1;
  $("page").textContent = (page + 1) + " / " + pages;
  $("prev").disabled = page === 0;
  $("next").disabled = page + 1 >= pages;
  renderGroups(filtered);
  updateUrl();
}

function thisWeek(pr) {
  // Submitted or merged this week, the same rule as All PRs in the date filter.
  return [pr.created_at, pr.merged_at].some(sinceWeekStart);
}

function bestUplift(prs) {
  const ranked = prs.filter(pr => pr.e2e_uplift != null);
  return ranked.length ? uplift(ranked.reduce((a, b) => b.e2e_uplift > a.e2e_uplift ? b : a)) : "—";
}

// A state colors the stat like the matching Overall status card.
function miniStat(label, value, note, state) {
  const stat = element("div", "mini-stat");
  if (state) stat.dataset.state = state;
  stat.append(element("span", "", label), element("strong", "", String(value)));
  if (note) stat.append(element("small", "", note));
  return stat;
}

function renderWeek() {
  const recent = snapshot.prs.filter(thisWeek);
  const submitted = recent.filter(pr => sinceWeekStart(pr.created_at));
  const merged = recent.filter(pr => sinceWeekStart(pr.merged_at));
  $("week-range").textContent = weekStart + " → " + snapshot.generated_at.slice(0, 10) + " UTC";
  $("week-stats").replaceChildren(miniStat("All PRs", recent.length, "submitted or merged", "all"), miniStat("Merged", merged.length, "", "merged"),
    miniStat("Submitted", submitted.filter(pr => pr.state === "submitted").length, "this week, still open", "submitted"),
    miniStat("Best E2E", bestUplift(recent).replace(" E2E", ""), "highest PR geomean"));
  const items = recent.map(pr => {
    const item = element("li");
    const merging = sinceWeekStart(pr.merged_at);
    const event = element("span", "status", merging ? "Merged" : statuses[pr.state]);
    event.dataset.state = merging ? "merged" : pr.state;
    const title = element("span", "week-title");
    title.append(link(shortRepo(pr.repo) + " #" + pr.number, pr.url), " " + pr.title);
    item.append(event, title, element("span", "week-author", "@" + pr.author));
    if (pr.e2e_uplift != null) {
      const gain = element("b", "week-gain", uplift(pr));
      gain.title = upliftTitle(pr);
      item.append(gain);
    }
    return item;
  });
  if (!items.length) items.push(element("li", "missing", "No PRs submitted or merged in the last 7 days."));
  $("week-list").replaceChildren(...items);
}

// Follows every filter except status, like the Overall status counts, so the state split stays visible.
function renderGroups(shown) {
  const groups = [
    ["Community", "Upstream open-source projects", pr => pr.repo !== "AMD-AGI/AKLR"],
    ["AKLR", "AMD-AGI/AKLR kernel library", pr => pr.repo === "AMD-AGI/AKLR"]
  ];
  $("groups").replaceChildren(...groups.map(([name, about, member]) => {
    const prs = shown.filter(member);
    const recent = prs.filter(thisWeek);
    const card = element("div", "group");
    const head = element("div", "group-head");
    head.append(element("h3", "", name), element("small", "", about));
    const stats = element("div", "mini-stats");
    const count = s => prs.filter(pr => pr.state === s).length;
    stats.append(
      miniStat("All PRs", prs.length, "+" + recent.length + " this week", "all"),
      miniStat("Merged", count("merged"), "+" + recent.filter(pr => sinceWeekStart(pr.merged_at)).length + " this week", "merged"),
      miniStat("Submitted", count("submitted"), "open, in review", "submitted"));
    const repos = element("p", "group-repos");
    for (const repo of filterRepositories.filter(r => member({repo: r}))) {
      const n = prs.filter(pr => pr.repo === repo).length;
      repos.append(element("span", n ? "" : "missing", shortRepo(repo) + " " + n));
    }
    card.append(head, stats, repos);
    return card;
  }));
}

renderWeek();
fillMulti("repo", filterRepositories);
fillMulti("author", snapshot.members);
document.addEventListener("click", event => {
  for (const menu of document.querySelectorAll(".multi[open]")) {
    if (!menu.contains(event.target)) menu.open = false;
  }
});
if (Object.hasOwn(sorts, params.get("sort"))) $("sort").value = params.get("sort");
for (const id of ["from", "to"]) {
  if (/^\d{4}-\d{2}-\d{2}$/.test(params.get(id) || "")) $(id).value = params.get(id);
}
$("search").value = params.get("search") || "";
$("synced").textContent = "Updated " + formatDate(snapshot.generated_at) + " UTC";
for (const [key, label] of Object.entries(statuses)) {
  const button = element("button", "stat");
  button.type = "button";
  button.dataset.state = key;
  button.append(element("span", "", label), element("strong"));
  // "All PRs" clears the status filter; each status toggles on its own.
  button.addEventListener("click", () => {
    if (key === "all") states.clear();
    else states[states.has(key) ? "delete" : "add"](key);
    page = 0;
    render();
  });
  $("overview").append(button);
}
for (const id of ["search", "sort", ...dateInputs]) {
  $(id).addEventListener(id === "search" ? "input" : "change", () => { page = 0; render(); });
}
$("status").addEventListener("change", () => {
  states.clear();
  if ($("status").value) states.add($("status").value);
  page = 0;
  render();
});
$("reset").addEventListener("click", () => {
  for (const id of ["search", "sort", ...dateInputs]) $(id).value = "";
  for (const id of ["repo", "author"]) {
    chosen[id].clear();
    for (const check of $(id).querySelectorAll("input")) check.checked = false;
    multiLabel(id);
  }
  states.clear(); page = 0; render();
});
$("prev").addEventListener("click", () => { page--; render(); });
$("next").addEventListener("click", () => { page++; render(); });
$("show-submit").addEventListener("click", () => {
  const panel = $("submit-panel");
  panel.hidden = !panel.hidden;
  $("show-submit").setAttribute("aria-expanded", String(!panel.hidden));
  if (!panel.hidden) $("pr-url").focus();
});
const prUrl = /^https:\/\/github\.com\/([\w.-]+\/[\w.-]+)\/pull\/([1-9][0-9]{0,17})(?:\/(?:files|changes|commits|checks))?\/?(?:[?#][^\s]*)?$/i;
const privateTemplate = {
  url: "https://github.com/Inferact/moo/pull/73", title: "PR title", author: "github-login", co_authors: [],
  state: "merged", created_at: "2026-12-01T08:00:00Z", merged_at: "2026-12-05T08:00:00Z", base_branch: "main",
  description: "PR description in Markdown, including the benchmark results, models and kernels"
};
// GitHub rejects very long prefilled issue URLs; longer records go through the clipboard instead.
const maxIssueUrl = 8000;
const maxIssueBody = 65536;

function checkRecord(record) {
  // Mirrors private_record in build.py, so mistakes surface before the issue is opened.
  const match = typeof record?.url === "string" && prUrl.exec(record.url.trim());
  if (!match) return {error: "needs a GitHub pull request url"};
  if (snapshot.repositories.some(name => name.toLowerCase() === match[1].toLowerCase()))
    return {error: match[1] + " is public: submit just the PR URL"};
  const login = /^[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?$/;
  const time = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$/;
  const missing = [
    !(typeof record.title === "string" && record.title.trim() && record.title !== privateTemplate.title) && "title",
    !(login.test(record.author) && record.author !== privateTemplate.author) && "author (a GitHub login, without @)",
    !(record.co_authors ?? []).every?.(c => login.test(c)) && "co_authors (GitHub logins, without @)",
    !(record.models ?? []).every?.(m => typeof m === "string" && m.trim()) && "models (a list of model names)",
    !["merged", "submitted", "open"].includes(record.state) && "state (merged or submitted; drafts are not counted)",
    !time.test(record.created_at) && "created_at (UTC, e.g. 2026-12-01T08:00:00Z)",
    record.state === "merged" && !time.test(record.merged_at) && "merged_at",
    record.state !== "merged" && record.merged_at && "no merged_at unless merged"
  ].filter(Boolean);
  if (missing.length) return {error: "check " + missing.join(", ")};
  return {reference: match[1] + "#" + match[2]};
}

function privateRecords(text) {
  // One record, or an array of them to add or update several PRs in one issue.
  let parsed;
  try {
    parsed = JSON.parse(text);
  } catch {
    return {error: "The private PR record is not valid JSON."};
  }
  const records = Array.isArray(parsed) ? parsed : [parsed];
  if (!records.length) return {error: "Add at least one private PR record."};
  const references = [];
  for (const [index, record] of records.entries()) {
    const checked = checkRecord(record);
    const name = records.length > 1 ? "Record " + (index + 1) + (checked.reference ? " (" + checked.reference + ")" : "") : "The record";
    if (checked.error) return {error: name + ": " + checked.error + "."};
    if (references.includes(checked.reference.toLowerCase())) return {error: name + " repeats an earlier record."};
    references.push(checked.reference.toLowerCase());
  }
  const body = JSON.stringify(records.length === 1 ? records[0] : records, null, 2);
  if (body.length > maxIssueBody) return {error: "These records are longer than a GitHub issue allows: split them into several submissions."};
  const reference = records.length === 1 ? checkRecord(records[0]).reference : records.length + " private PRs";
  return {body, reference};
}

function fitField() {
  const field = $("pr-url");
  field.rows = field.value.includes("\n") ? Math.min(18, field.value.split("\n").length + 1) : 1;
}

$("pr-url").addEventListener("input", () => {
  $("pr-url").setCustomValidity("");
  fitField();
});
$("pr-url").addEventListener("keydown", event => {
  // A URL submits on Enter like the old one-line field; a record needs new lines.
  if (event.key === "Enter" && !/^[[{]/.test($("pr-url").value.trim())) {
    event.preventDefault();
    $("submit-pr").requestSubmit();
  }
});
$("private-template").addEventListener("click", () => {
  // An array, so further PRs can be added as more records.
  $("pr-url").value = JSON.stringify([privateTemplate], null, 2);
  $("pr-url").setCustomValidity("");
  fitField();
  $("pr-url").focus();
});
$("submit-pr").addEventListener("submit", event => {
  const field = $("pr-url");
  const text = field.value.trim();
  const title = $("submit-title");
  $("submit-note").hidden = true;
  if (/^[[{]/.test(text)) {
    const parsed = privateRecords(text);
    if (parsed.error) {
      event.preventDefault();
      field.setCustomValidity(parsed.error);
      field.reportValidity();
      return;
    }
    title.value = title.dataset.prefix + " " + parsed.reference;
    field.value = parsed.body;
    const query = new URLSearchParams({body: field.value, title: title.value});
    if ($("submit-pr").action.length + query.toString().length > maxIssueUrl) {
      event.preventDefault();
      const open = () => { location.href = $("submit-pr").action + "?" + new URLSearchParams({title: title.value}); };
      navigator.clipboard.writeText(field.value).then(() => {
        $("submit-note").textContent = "Too long to prefill. The records are on your clipboard: paste them as the issue body.";
        $("submit-note").hidden = false;
        setTimeout(open, 1500);
      }, () => {
        field.setCustomValidity("Too long to prefill. Open a new issue titled \"" + title.value + "\" and paste the records as its body.");
        field.reportValidity();
      });
    }
    return;
  }
  const match = prUrl.exec(text);
  const repo = match && snapshot.repositories.find(name => name.toLowerCase() === match[1].toLowerCase());
  if (!repo) {
    event.preventDefault();
    field.setCustomValidity("Enter a GitHub pull request URL from a repository tracked by this dashboard, or a private PR record.");
    field.reportValidity();
    return;
  }
  field.value = "https://github.com/" + repo + "/pull/" + match[2];
  title.value = title.dataset.prefix + " " + repo + "#" + match[2];
});
render();
