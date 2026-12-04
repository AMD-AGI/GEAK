# `realcap` — optimize on a REAL captured dispatch (Kerncap-backed G3)

Closes the agent's biggest gap. Instead of *inferring* the launch spec and buffer
sizes (what `diffverify` does with heuristics + guard pages), `realcap` uses
IntelliKit **Kerncap** to capture a real dispatch — the actual kernarg buffer,
all device memory regions, the launch dims, and the HSACO — then optimizes that
captured kernel and validates the variant **byte-exact on the real captured
memory**.

```
real app ──capture──▶ capture/{kernarg.bin, memory_regions, kernel.hsaco, dispatch.json}
                         │  our optimize: co2s recover → transform → patch | regen+relink
                         ▼  variant.hsaco
                       kerncap validate (byte-exact on the REAL memory) ──▶ PASS/FAIL
```

The oracle is the real captured output; the inputs are the real captured buffers
— **no inference**. This is the production-grade G3.

## Prereqs (inside the container)

```bash
pip install third_party/intellikit/kerncap     # builds libkerncap.so (ROCm 7.0+)
export PATH=/opt/rocm/bin:/opt/rocm/llvm/bin:$PATH
```

## Usage

```bash
cd design/src
# 1) capture a real dispatch from a running app
python3 -m realcap capture --kernel vecadd --out ./cap -- ./vecadd_app 1048576
# 2) optimize the captured kernel + validate on the real captured memory
python3 -m realcap run ./cap --kernel vecadd --transform commute_fadd --route patch
python3 -m realcap run ./cap --kernel vecadd --transform trim_nops    --route rebuild
```

## Validated (gfx942 / MI308X, in the geak-agent container)

Captured a real `vecadd` dispatch (`grid=1048576, block=256, kernarg_size=288`,
6 memory regions). Then, on the **real captured memory**:

| variant (route) | kerncap G3 | verdict |
| --- | --- | --- |
| `commute_fadd` (patch) | **PASS** 6/6 regions identical | ACCEPTED |
| `break_fadd` (patch) | **FAIL** 5/6 (output region differs) | rejected |
| `identity` (rebuild) | **PASS** 6/6 | ACCEPTED |

## How it complements `diffverify`

`diffverify` is self-contained (no external tools, infers a launch spec, uses
seeded random inputs + guard canaries) — good for off-line/CI and for `.co`-only
inputs with no host app. `realcap` is stronger when a runnable host app exists:
it removes all inference by capturing the real state, and validates byte-exact on
the actual workload. Both are differential gates against the original as oracle.

## Modules

| Module | Responsibility |
| --- | --- |
| `kerncap.py` | subprocess wrappers + output parser for the external `kerncap` CLI |
| `loop.py` | `build_variant` (recover→transform→patch\|regen+relink) + `optimize_captured` |
| `cli.py` | `capture` / `run` |
