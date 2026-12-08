"""Extract public PR evidence. Keep the source URL alongside each field."""
import re
from html import unescape
from html.parser import HTMLParser
from gains import benchmark_tables, changes, prose_gain

FIELD_NAMES = {
    "kernel": "kernels", "kernels": "kernels", "model": "models", "models": "models", "model name": "models",
    "stage": "stages", "stages": "stages", "kernel perf": "kernel_perf",
    "kernel performance": "kernel_perf", "model kernel": "model_kernel",
    "model kernels": "model_kernel", "model perf": "model_perf", "model performance": "model_perf",
    "e2e perf": "model_perf", "e2e performance": "model_perf",
    "kernel gain": "kernel_gain", "model gain": "model_gain",
}
FIELD = re.compile(r"^(?:[-*]\s*)?(" + "|".join(FIELD_NAMES) + r")\s*[:：]\s*(.*)$", re.I)
MODELS = re.compile(
    r"\b(?:DeepSeek(?:[- _](?:V[\d.]+|R1|Flash|Pro|Lite|Distill|Coder|Vision))+|"
    r"Qwen[ -]?\d[\w.-]*(?:[- ](?:MoE|Coder|Next|\d+B(?:-A\d+B)?))*|"
    r"Llama[- ]?\d[\w.-]*(?:[- ]\d+B)?|Muse[ _-]Spark|"
    r"Mixtral(?:[- ]\d+x\d+B)?|(?:Kimi[- ]K|MiniMax[- ]M)[\d.]+(?:-(?:Pro|Flash|Lite|Base|Instruct|Thinking))*|"
    r"GPT[- ]OSS(?:[- ]\d+B)?|GLM[- ]\d[\w.-]*)\b", re.I)
KERNELS = re.compile(
    r"\b(?:_?[A-Za-z][A-Za-z\d]*(?:_[a-zA-Z\d]+)*(?:_(?:kernel|attention|attn|gemm|mm|moe|norm|layer|topk|reduce|quant|fwd|bwd))"
    r"(?:_[a-zA-Z\d]+)*|(?:grouped|batched|scaled) GEMM|FlashAttention(?:[- ]?\d+)?|"
    r"(?:paged|sparse)[- ]attention|fused[- ]MoE|RMSNorm|GEMM|monokernel)\b", re.I)
STAGES = re.compile(r"\b(prefill|decod(?:e|ing)|training|backward|forward|inference)\b", re.I)
MEASURE = re.compile(r"(?<!\w)[+-]?\d+(?:[.,]\d+)?\s*(?:%|[x×](?!\w)|[µμu]s\b|ms\b|(?:tok(?:en)?s?)/s\b|TFLOPS\b|GB/s\b)|[×]\s*\d+(?:\.\d+)?", re.I)
K_SCOPE = re.compile(r"\b(?:microbench(?:mark)?|operators?|kernels?|monokernel|gemm)\b|kernel[-_ ](?:level|latency|perf)", re.I)
M_SCOPE = re.compile(r"\b(?:end[- ]to[- ]end|e2e|TTFT|TPOT|ITL|interactivity|serving throughput|model[- ](?:latency|throughput|perf))\b|\btok(?:en)?s?/s\b", re.I)
RELATION = re.compile(r"\b(?:use[sd]?|calls?|dispatch(?:es)?|runs?|launch(?:es)?|integrat(?:e[sd]?|ion)|for)\b|['’]s\s|->|→", re.I)
NON_RESULT = re.compile(r"\b(?:expected|target(?:ing)? (?:speedup|latency)|theoretical|projected|estimated|not (?:tested|measured)|to be measured|hypothetical)\b", re.I)
BOILERPLATE = re.compile(r"^(?:please\b|describe\b|generated (?:with|by)\b|before submitting|fill (?:out|in)|fixes [#\d]|closes [#\d]|-?\s*\[[ x]\])", re.I)
MISSING = {"n/a", "na", "none", "tbd", "unknown", "not reported", "not measured", "-", "—"}


class BodyText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag in {"p", "div", "br", "tr", "pre", "li"} or tag in {"h1", "h2", "h3", "h4"}:
            self.parts.append("\n")
        if tag in {"h1", "h2", "h3", "h4"}:
            self.parts.append("#" * int(tag[1]) + " ")
        if tag in {"th", "td"}:
            self.parts.append(" | ")

    def handle_endtag(self, tag):
        if tag in {"p", "div", "tr", "pre", "li", "h1", "h2", "h3", "h4"}:
            self.parts.append("\n")

    def handle_data(self, data):
        self.parts.append(data)


def lines_of(body):
    body = re.sub(r"<!--.*?-->", "", body or "", flags=re.S)
    body = re.sub(r"^```(?:ba?sh|sh|shell|python|cpp)\s*\n.*?^```\s*$", "", body, flags=re.M | re.S | re.I)
    if re.search(r"<(?:html|body|span|p|div|table|br|details)\b", body, re.I):
        parser = BodyText()
        parser.feed(body)
        body = "".join(parser.parts)
    body = re.sub(r"!?\[([^\]]*)\]\(https?://[^\s)]+\)", r"\1", body)
    return [" ".join(unescape(line).replace("**", "").replace("`", "").split()).strip()
            for line in body.splitlines()]


def model_lines(body):
    # Code holds paths, image tags and flags such as kimi-k31 or deepseek_v41, not the model under test.
    body = re.sub(r"^(`{3,}|~{3,}).*?^\1\s*$", "", body or "", flags=re.M | re.S)
    return lines_of(re.sub(r"`[^`\n]*`", " ", body))


def lead(lines):
    """The opening section: everything before the first heading that follows prose."""
    for i, line in enumerate(lines):
        if line.startswith("#") and any(l and not l.startswith("#") for l in lines[:i]):
            return lines[:i]
    return lines


def mentioned_models(title, sources):
    """Models named in the title and opening section, else anywhere in the description, else in comments,
    else in code such as a serve command.

    Spellings of one model collapse together, and a name that prefixes a more specific one (GLM-5 and
    GLM-5.2, Kimi-K3 and Kimi-K3.1-Pro) gives way to it."""
    body = model_lines(sources[0][1])
    tiers = [[(sources[0][0], [title] + lead(body))], [(sources[0][0], body)],
             [(url, model_lines(text)) for url, text in sources[1:]],
             [(url, (text or "").splitlines()) for url, text in sources]]
    for tier in tiers:
        forms = {}
        for url, lines in tier:
            for line in lines:
                for match in MODELS.finditer(line):
                    name = "Muse Spark" if re.fullmatch(r"Muse[-_ ]Spark", match[0], re.I) else match[0]
                    key = re.sub(r"[^a-z\d]", "", name.casefold())
                    if key not in forms or (forms[key][0].islower() and not name.islower()):
                        forms[key] = (name, url)
        if forms:
            return [v for k, v in forms.items() if not any(o != k and o.startswith(k) for o in forms)]
    return []


def scope(text):
    kernel, model = bool(K_SCOPE.search(text)), bool(M_SCOPE.search(text))
    if kernel != model:
        return "kernel_perf" if kernel else "model_perf"
    return None


def short(text, limit):
    return text if len(text) <= limit else text[:limit - 1].rsplit(" ", 1)[0] + "…"


def first_summary(title, lines):
    for i, line in enumerate(lines):
        if (len(line) < 28 or not re.match(r"^[A-Za-z\u3400-\u9fff]", line) or
                BOILERPLATE.match(line) or FIELD.match(line) or "|" in line or line.startswith("http")):
            continue
        paragraph = [line]
        for continuation in lines[i + 1:]:
            if not continuation or not re.match(r"^[\w(]", continuation) or FIELD.match(continuation):
                break
            paragraph.append(continuation)
        sentence = re.split(r"(?<=[.!?])\s+(?=[A-Z])", " ".join(paragraph), maxsplit=1)[0]
        return short(sentence, 320)
    return title


def extract(title, sources):
    fields = {key: [] for key in dict.fromkeys(FIELD_NAMES.values())}
    tables = {"kernel_gain": [], "model_gain": []}
    seen = {key: set() for key in fields}
    summary = first_summary(title, lines_of(sources[0][1]))
    summary_source = sources[0][0]

    def add(key, value, url):
        value = value.strip(" *|`")
        if key == "models" and re.fullmatch(r"Muse[-_ ]Spark", value, re.I):
            value = "Muse Spark"
        if value and value.lower() not in MISSING and value.casefold() not in seen[key]:
            seen[key].add(value.casefold())
            fields[key].append({"text": value, "url": url})

    for idx, (url, body) in enumerate(sources):
        lines = ([title, ""] if idx == 0 else []) + lines_of(body)
        for key, gain in benchmark_tables(lines, url):
            if gain not in tables[key]:
                tables[key].append(gain)
        headings = {}
        heading = header = ""
        for index, line in enumerate(lines):
            if not line:
                header = ""
                continue
            field = FIELD.match(line.lstrip("# "))
            if field:
                key = FIELD_NAMES[field[1].lower()]
                values = re.split(r"\s*[,;]\s*", field[2]) if key in {"models", "kernels", "stages"} else [field[2]]
                for value in values:
                    add(key, value, url)
                if not field[2]:
                    heading = field[1]
                continue
            if line.startswith("#") or (len(line) < 55 and line.endswith(":")):
                depth = len(line) - len(line.lstrip("#")) or 6
                headings = {d: h for d, h in headings.items() if d < depth}
                headings[depth] = line.strip("# :")
                heading = " / ".join(headings.values())
                header = ""
                continue
            if BOILERPLATE.match(line) or line.startswith(("http://", "https://")):
                continue
            is_table = line.count("|") >= 2
            if is_table and index + 1 < len(lines) and re.fullmatch(r"[:|\-\s]+", lines[index + 1]):
                header = line.strip("| ")
            if re.fullmatch(r"[:|\-\s]+", line):
                continue
            for match in KERNELS.finditer(line):
                add("kernels", match[0], url)
            for match in STAGES.finditer(line):
                add("stages", "decode" if match[0].lower() == "decoding" else match[0].lower(), url)
            # Keep table headers and units with numeric data, never label an unscoped speedup.
            if is_table:
                if header and header != line and re.search(r"\d", line) and (MEASURE.search(line) or re.search(r"\b(?:speedup|latency|TFLOPS|[µμu]s|ms|tok/s)\b", header, re.I)):
                    key = scope(header) or (scope(heading) if not K_SCOPE.search(header) and not M_SCOPE.search(header) else None)
                    if key and not NON_RESULT.search(heading + " " + line):
                        context = (heading + " · ") if heading else ""
                        add(key, context + header + " — " + line.strip("| "), url)
                continue
            header = ""
            for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z])", line):
                # Parentheses often contain a different benchmark scope from the main clause.
                for clause in re.split(r"\s*[();]\s*", sentence):
                    if MODELS.search(clause) and KERNELS.search(clause) and RELATION.search(clause) and len(clause) <= 420:
                        add("model_kernel", clause.strip(". :"), url)
                    if MEASURE.search(clause) and not NON_RESULT.search(clause + " " + heading):
                        if re.search(r"% of (?:its |the )?.{0,30}(?:time|instructions|cycles)", clause, re.I) and not re.search(r"speedup|faster", clause, re.I):
                            continue
                        key = scope(clause)
                        if key is None and not K_SCOPE.search(clause) and not M_SCOPE.search(clause):
                            key = scope(heading)
                        if key:
                            add(key, clause, url)
    if not fields["models"]:
        for name, url in mentioned_models(title, sources):
            add("models", name, url)
    for key, perf in (("kernel_gain", "kernel_perf"), ("model_gain", "model_perf")):
        declared = [e for e in fields[key] if changes(e["text"]) and not NON_RESULT.search(e["text"])]
        fields[key] = declared or tables[key] or [g for e in fields[perf] if (g := prose_gain(key, e))]
    return {"summary": summary, "summary_url": summary_source, **fields}
