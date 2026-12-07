"use strict";
const snapshot = JSON.parse(document.getElementById("snapshot").textContent);
const $ = id => document.getElementById(id);
const statuses = {all: "All PRs", open: "Open", merged: "Merged", closed: "Closed"};
const fields = {
  kernels: "Kernel", models: "Model", stages: "Stage", model_kernel: "Model ↔ kernel",
  kernel_gain: "Kernel gain", model_gain: "Model gain", kernel_perf: "Kernel performance", model_perf: "Model performance (E2E)"
};
const params = new URLSearchParams(location.search);
const firstState = params.get("state");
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
  const source = /^https:\/\/github\.com\/(?<path>[\w.-]+\/[\w.-]+\/(?:pull|issues)\/\d+)(?<fragment>#issuecomment-\d+)?$/.exec(url);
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

function prCard(pr) {
  const card = element("details");
  const heading = element("summary");
  const identity = element("span", "identity");
  const repoName = pr.repo.split("/")[1];
  const reference = element("span", "byline");
  reference.append(element("span", "compact-repo", repoName + " "), "#" + pr.number);
  identity.append(element("span", "title", pr.title), reference);
  const author = labeledCell("Author", "author");
  author.append("@" + pr.author);
  const status = element("span", "status", statuses[pr.state]);
  status.dataset.state = pr.state;
  const model = labeledCell("Model name", "model-name");
  model.append(pr.details.models.map(v => v.text).join(", ") || "Not reported");
  heading.append(identity, author, element("span", "repo", repoName), status, model,
    gainCell("Kernel gain", pr.details.kernel_gain), gainCell("Model gain", pr.details.model_gain),
    timeCell("Submitted time", pr.created_at), timeCell("Merged time", pr.merged_at), timeCell("Updated time", pr.updated_at));
  card.append(heading);
  // Build evidence on first expansion. Long benchmark tables stay out of the initial DOM.
  card.addEventListener("toggle", () => {
    if (!card.open || card.querySelector(".detail")) return;
    const detail = element("div", "detail");
    detail.append(element("p", "", pr.details.summary), link("View PR on GitHub ↗", pr.url));
    const list = element("dl");
    for (const [key, label] of Object.entries(fields)) {
      const block = element("div");
      block.append(element("dt", "", label));
      const evidence = pr.details[key] || [];
      if (!evidence.length) block.append(element("dd", "missing", "Not reported"));
      const additional = [];
      for (const [index, entry] of evidence.entries()) {
        const item = element("dd");
        const caption = entry.context ? entry.text + " · " + entry.context : entry.text;
        item.append(link(caption, entry.url));
        if (entry.evidence && entry.evidence !== entry.context) {
          item.append(element("small", "benchmark-cases", entry.evidence));
        }
        if (index >= 2) {
          item.hidden = true;
          additional.push(item);
        }
        block.append(item);
      }
      if (additional.length) {
        const more = "Show " + additional.length + " more";
        const toggle = element("button", "more", more);
        toggle.type = "button";
        toggle.setAttribute("aria-expanded", "false");
        toggle.addEventListener("click", () => {
          const expand = toggle.getAttribute("aria-expanded") === "false";
          additional.forEach(item => { item.hidden = !expand; });
          toggle.setAttribute("aria-expanded", String(expand));
          toggle.textContent = expand ? "Show less" : more;
        });
        const control = element("dd");
        control.append(toggle);
        block.append(control);
      }
      list.append(block);
    }
    detail.append(list);
    card.append(detail);
  });
  return card;
}

const searchText = new Map(snapshot.prs.map(pr => {
  const values = Object.keys(fields).flatMap(k => (pr.details[k] || []).map(v => v.text));
  return [pr.url, [pr.repo, "#" + pr.number, pr.author, pr.title, pr.details.summary, ...values].join(" ").toLowerCase()];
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
    (!$("author").value || pr.author.toLowerCase() === $("author").value.toLowerCase()) &&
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
      element("p", "", noTeam ? "Add your GitHub username to the roster to include your upstream PRs." :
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
render();
