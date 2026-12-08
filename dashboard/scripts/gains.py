"""Reported relative performance changes, with the metric and benchmark cases kept together."""
import re

NUMBER = r"[+−-]?\d+(?:\.\d+)?"
CHANGE = re.compile(
    rf"(?<![\w.]){NUMBER}(?:\s*[x×%]?\s*[-–—]\s*{NUMBER})?\s*(?:[x×](?!\w|\.\d)|%)", re.I)
SCALAR = re.compile(rf"({NUMBER})([%×])")
DELTA = re.compile(r"speedup|gain|delta|Δ|vs\.?\s+(?:main|base)", re.I)
OPTIMIZED = re.compile(r"\b(?:opt(?:imized)?|this PR|after|new)\b", re.I)
BASELINE = re.compile(r"\b(?:baseline|base|main|before|old)\b", re.I)
KERNEL = re.compile(r"\b(?:kernels?|monokernels?|microbenchmarks?|per launch|layer launches?|layer UT)\b", re.I)
MODEL = re.compile(r"\b(?:end[- ]to[- ]end|e2e|e2el|interactivity|TTFT|TPOT|ITL|inter[- ]token latency|time[- ]to[- ]first[- ]token|time per output token|(?:serving|output|total|request|token) throughput|(?:model|request|serving) latency|model (?:gain|throughput))\b|tok(?:en)?s?/s", re.I)
UNRELATED = re.compile(r"\b(?:accuracy|exact match|rel_err|cos.dist|theoretical|projected|expected|not measured|within noise)\b", re.I)
COMPARISON = re.compile(r"faster|slower|speed[- ]?up|improv|reduc|increas|decreas|regress|gain|over baseline", re.I)


def changes(text):
    return [m[0].replace(" ", "").replace("x", "×").replace("X", "×") for m in CHANGE.finditer(text)]


def cells(line):
    return [cell.strip() for cell in line.strip().removeprefix("|").removesuffix("|").split("|")]


def relative_values(cell, column):
    return [value for value in changes(cell) if "×" in value or value.startswith(("+", "-", "−")) or DELTA.search(column)]


def paired_speedups(header, rows, i):
    """Calculate a ratio only for matched baseline/optimized columns with the same labeled metric."""
    metric = OPTIMIZED.sub("", header[i]).strip().lower()
    lower_is_better = bool(re.search(r"\b(?:latency|TTFT|TPOT|[µμu]s|ms)\b", metric, re.I))
    if not lower_is_better and not re.search(r"tok(?:en)?s?/s|req(?:uest)?s?/s|TFLOPS|GB/s", metric, re.I):
        return []
    baseline = [j for j, h in enumerate(header) if BASELINE.search(h) and BASELINE.sub("", h).strip().lower() == metric]
    if len(baseline) != 1:
        return []
    cases = []
    for row in rows:
        before, after = (row[j].replace(",", "") for j in (baseline[0], i))
        if not all(re.fullmatch(r"\d+(?:\.\d+)?", n) and float(n) > 0 for n in (before, after)):
            continue
        ratio = float(before) / float(after) if lower_is_better else float(after) / float(before)
        cases.append((f"{row[0]} ({before} → {after})", f"{ratio:.3f}".rstrip("0").rstrip(".") + "×"))
    return cases


def gain_scope(text):
    kernel, model = bool(KERNEL.search(text)), bool(MODEL.search(text))
    if kernel != model:
        return "kernel_gain" if kernel else "model_gain"
    return None


def record(metric, cases, context, url):
    """Summarize only repetitions of the same metric and unit in the same table."""
    values = list(dict.fromkeys(value for _, value in cases))
    numbers = [SCALAR.fullmatch(v) for v in values]
    if len(values) > 1 and all(numbers) and len({m[2] for m in numbers}) == 1:
        ordered = sorted(values, key=lambda v: float(v[:-1].replace("−", "-")))
        display = ordered[0] + " to " + ordered[-1]
    else:
        display = ", ".join(values)
    evidence = "\n".join(filter(None, [context, *(f"{case}: {value}" for case, value in cases)]))
    return {"text": display, "context": metric, "evidence": evidence, "url": url}


def table_gains(header, rows, context, url):
    results = []
    comparisons = [i for i, h in enumerate(header) if DELTA.search(h) or OPTIMIZED.search(h)]
    if not comparisons:
        return results
    # A metric on each row, e.g. P90 interactivity with baseline/optimized columns at C6 and C10.
    for row in rows:
        key = gain_scope(row[0])
        if not key or UNRELATED.search(row[0]):
            continue
        cases = [(header[i], value) for i in comparisons for value in relative_values(row[i], header[i])]
        if cases:
            source = context + "\n" + " | ".join(header) + "\n" + " | ".join(row)
            entry = record(row[0], cases, source, url)
            entry["benchmark"] = context
            results.append((key, entry))
    if results:
        return results

    # A workload on each row. Keep separate columns (latency, throughput, flags) separate.
    key = gain_scope(" ".join(header)) or gain_scope(context)
    if not key or UNRELATED.search(context):
        return results
    for i in comparisons:
        if UNRELATED.search(header[i]):
            continue
        cases = [(row[0], value) for row in rows if not UNRELATED.search(row[0])
                 for value in relative_values(row[i], header[i])]
        metric = header[i]
        if not cases:
            cases = paired_speedups(header, rows, i) if OPTIMIZED.search(metric) else []
            if not cases:
                continue
            metric = OPTIMIZED.sub("", metric).strip() + " · calculated speedup"
        if re.fullmatch(r"Δ|delta|vs\.? (main|baseline)|speedup", metric, re.I):
            metric_header = next((h for h in reversed(header[:i]) if MODEL.search(h)), "")
            if metric_header:
                metric = re.sub(r"^main(?:\s*\(#[0-9]+\))?\s+", "", metric_header, flags=re.I)
            elif re.search(r"(?:µs|μs|us|ms) per launch|kernel latency", context, re.I):
                name = "Target kernel" if re.search(r"target kernel", context, re.I) else "Kernel"
                metric = name + (" latency" if cases[0][1].endswith("%") else " speedup")
        if i and "(" in header[i - 1] and "speedup" in header[i].lower():
            metric += " · " + header[i - 1].partition("(")[2].rstrip(")")
        workload = re.search(r"\bISL[ =]+\d+\s*[,/]\s*OSL[ =]+\d+", context, re.I)
        if workload:
            metric += " · " + workload[0]
        results.append((key, record(metric, cases, context + "\n" + " | ".join(header), url)))
    return results


def benchmark_tables(lines, url):
    headings = {}
    description = ""
    for i, line in enumerate(lines[:-1]):
        if not line:
            continue
        if match := re.match(r"^(#{1,6})\s+(.+)", line):
            depth = len(match[1])
            headings = {d: h for d, h in headings.items() if d < depth}
            headings[depth] = match[2]
            description = ""
        elif "|" not in line:
            description = line if line.endswith(":") else ""
        elif re.fullmatch(r"[\s:|\-]+", lines[i + 1]) and "-" in lines[i + 1]:
            header = cells(line)
            rows = []
            for j in range(i + 2, len(lines)):
                row = cells(lines[j])
                if "|" not in lines[j] or len(row) != len(header):
                    break
                rows.append(row)
            context = " / ".join(filter(None, [*headings.values(), description]))
            yield from table_gains(header, rows, context, url)


def prose_gain(key, entry):
    text = entry["text"]
    if "|" in text or UNRELATED.search(text):
        return None
    scope = gain_scope(text)
    if (scope and scope != key) or (KERNEL.search(text) and MODEL.search(text)):
        return None
    # A percentile following a kernel title can describe a serving result.
    if key == "kernel_gain" and re.search(r"\bP(?:50|90|95|99)\b", text, re.I) and "latency" not in text.lower():
        return None
    values = changes(text)
    if not values or not (CHANGE.fullmatch(text) or COMPARISON.search(text) or MODEL.search(text) or KERNEL.search(text)):
        return None
    if not COMPARISON.search(text) and not any("×" in v or v.startswith(("+", "-", "−")) for v in values):
        return None
    if re.search(r"\d\s*[x×]\s*(?:MI\d|GPU)|% of|tolerance", text, re.I):
        return None
    # Retain direction and qualifiers such as 'up to' from the author's statement.
    label = "Kernel speedup" if key == "kernel_gain" and "bench:" in text else text
    return {"text": ", ".join(dict.fromkeys(values)), "context": label, "evidence": text, "url": entry["url"]}
