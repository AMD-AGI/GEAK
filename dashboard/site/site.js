"use strict";
const snapshot = JSON.parse(document.getElementById("snapshot").textContent);
const $ = id => document.getElementById(id);
const statuses = {all: "All PRs", merged: "Merged", submitted: "Submitted", draft: "Draft"};
const fields = {
  kernels: "Kernel", models: "Model", stages: "Stage", model_kernel: "Model ↔ kernel",
  kernel_gain: "Kernel gain", model_gain: "Model gain", kernel_perf: "Kernel performance", model_perf: "Model performance (E2E)"
};
const params = new URLSearchParams(location.search);
const firstState = params.get("state") === "open" ? "submitted" : params.get("state");
let state = Object.hasOwn(statuses, firstState) ? firstState : "all";
let page = 0;
const pageSize = 25;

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

function fillSelect(id, values) {
  for (const value of values) $(id).add(new Option(value, value));
  if (values.includes(params.get(id))) $(id).value = params.get(id);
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

function gainCell(label, entries = []) {
  const cell = labeledCell(label, "gain");
  const first = entries[0];
  if (first) {
    cell.append(element("strong", "", first.text));
    if (first.context) cell.append(element("span", "gain-context", first.context));
    cell.title = first.evidence || first.text;
    if (entries.length > 1) cell.append(element("span", "gain-count", "+" + (entries.length - 1) + " more"));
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
  const groups = new Map([["Kernel gain", details.kernel_gain || []], ["Token throughput", []], ["End-to-end latency", []], ["TTFT", []]]);
  for (const gain of details.model_gain || []) {
    const family = metricFamily(gain);
    if (!groups.has(family)) groups.set(family, []);
    groups.get(family).push(gain);
  }
  for (const [family, gains] of groups) {
    const tile = element("div", gains.length ? "metric-tile" : "metric-tile unavailable");
    const first = gains[0];
    tile.append(element("span", "metric-label", family === "Kernel gain" && first?.text.includes("×") ? "Kernel speedup" : family));
    if (first) {
      tile.append(link(first.text, first.url));
      if (first.context) tile.append(element("small", "", first.context));
      if (first.benchmark) tile.append(element("small", "case-caption", first.benchmark));
      if (gains.length > 1) {
        const rest = element("details", "more-gains");
        rest.append(element("summary", "", "All " + gains.length + " measurements"));
        for (const g of gains) {
          const line = element("div");
          line.append(link(g.text, g.url), element("small", "", [g.context, g.benchmark].filter(Boolean).join(" · ")));
          rest.append(line);
        }
        tile.append(rest);
      }
    } else {
      tile.append(element("span", "missing", "Not reported"));
    }
    tiles.append(tile);
  }
  section.append(tiles);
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
      item.append(link(entry.context ? entry.text + " · " + entry.context : entry.text, entry.url));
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
  const repoName = pr.repo.split("/")[1];
  const reference = element("span", "byline");
  reference.append(element("span", "compact-repo", repoName + " "), "#" + pr.number);
  identity.append(element("span", "title", pr.title), reference);
  const author = labeledCell("Author", "author");
  author.append("@" + pr.author);
  for (const person of coauthors(pr)) author.append(element("small", "coauthor", "Co-author @" + person.login));
  const status = element("span", "status", statuses[pr.state]);
  status.dataset.state = pr.state;
  const model = labeledCell("Model name", "model-name");
  for (const value of pr.details.models) {
    const chip = element("span", "model-chip", value.text);
    chip.dataset.tone = String(Array.from(value.text.toLowerCase()).reduce((sum, c) => sum + c.codePointAt(0), 0) % 4);
    model.append(chip);
  }
  if (!pr.details.models.length) model.append(element("span", "missing", "Not reported"));
  heading.append(identity, author, element("span", "repo", repoName), status, model,
    gainCell("Kernel gain", pr.details.kernel_gain), gainCell("Model gain", pr.details.model_gain),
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
  return [pr.url, [pr.repo, "#" + pr.number, "@" + pr.author, ...coauthors(pr).map(c => "@" + c.login), pr.title, pr.details.summary, ...values].join(" ").toLowerCase()];
}));

function updateUrl() {
  const query = new URLSearchParams();
  if (state !== "all") query.set("state", state);
  for (const id of ["repo", "author", "search"]) {
    if ($(id).value) query.set(id, $(id).value);
  }
  if (location.protocol.startsWith("http")) {
    const url = new URL(location.href);
    url.search = query.toString();
    history.replaceState(null, "", url);
  }
}

function render() {
  const term = $("search").value.trim().toLowerCase();
  const filtered = snapshot.prs.filter(pr =>
    (!$("repo").value || pr.repo === $("repo").value) &&
    (!$("author").value || [pr.author, ...coauthors(pr).map(c => c.login)].some(name => name.toLowerCase() === $("author").value.toLowerCase())) &&
    (!term || searchText.get(pr.url).includes(term))
  );
  for (const button of $("overview").children) {
    const s = button.dataset.state;
    const count = s === "all" ? filtered.length : filtered.filter(p => p.state === s).length;
    button.querySelector("strong").textContent = count.toLocaleString();
    button.setAttribute("aria-pressed", String(state === s));
  }
  const matches = filtered.filter(p => state === "all" || p.state === state);
  const pages = Math.ceil(matches.length / pageSize);
  page = Math.max(0, Math.min(page, pages - 1));
  $("counter").textContent = matches.length + (matches.length === 1 ? " contribution" : " contributions");
  $("reset").hidden = !(term || $("repo").value || $("author").value || state !== "all");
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
  updateUrl();
}

fillSelect("repo", snapshot.repositories);
fillSelect("author", snapshot.members);
$("search").value = params.get("search") || "";
$("synced").textContent = "Updated " + formatDate(snapshot.generated_at) + " UTC";
for (const [key, label] of Object.entries(statuses)) {
  const button = element("button", "stat");
  button.type = "button";
  button.dataset.state = key;
  button.append(element("span", "", label), element("strong"));
  button.addEventListener("click", () => { state = key; page = 0; render(); });
  $("overview").append(button);
}
for (const id of ["search", "repo", "author"]) {
  $(id).addEventListener(id === "search" ? "input" : "change", () => { page = 0; render(); });
}
$("reset").addEventListener("click", () => {
  for (const id of ["search", "repo", "author"]) $(id).value = "";
  state = "all"; page = 0; render();
});
$("prev").addEventListener("click", () => { page--; render(); });
$("next").addEventListener("click", () => { page++; render(); });
$("show-submit").addEventListener("click", () => {
  const panel = $("submit-panel");
  panel.hidden = !panel.hidden;
  $("show-submit").setAttribute("aria-expanded", String(!panel.hidden));
  if (!panel.hidden) $("pr-url").focus();
});
$("pr-url").addEventListener("input", () => {
  $("pr-url").setCustomValidity("");
  $("submit-status").textContent = "";
});
$("submit-pr").addEventListener("submit", async event => {
  event.preventDefault();
  const field = $("pr-url");
  const match = /^https:\/\/github\.com\/([\w.-]+\/[\w.-]+)\/pull\/([1-9][0-9]{0,17})(?:\/(?:files|changes|commits|checks))?\/?(?:[?#][^\s]*)?$/i.exec(field.value.trim());
  const repo = match && snapshot.repositories.find(name => name.toLowerCase() === match[1].toLowerCase());
  if (!repo) {
    field.setCustomValidity("Enter a GitHub pull request URL from a repository tracked by this dashboard.");
    field.reportValidity();
    return;
  }
  field.value = "https://github.com/" + repo + "/pull/" + match[2];
  try {
    await navigator.clipboard.writeText(field.value);
  } catch {
    field.select();
    $("submit-status").textContent = "Copy the selected URL, then open the shared issue above.";
    return;
  }
  $("submit-issue").click();
});
render();
