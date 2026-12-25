# hip-ep, as a GEAK serving backend

The runtime side of running GEAK's end-to-end loop on **hip-ep**, the ONNX Runtime execution
provider for AMD GPUs, validated on Strix Halo (gfx1151) with Qwen3.8-27B int4. hip-ep joins
`e2e_workflow` as a serving backend — `e2e_workflow/scripts/adapters/hip_ep.sh`, selected with
`args.backend=hip_ep` — and the tools here are what that adapter and the roles call: rebuild the
kernel library, measure, prove the logits did not move, split the kernel profile by phase. The
design is in [DESIGN.md](DESIGN.md); what the roles are told is in
`e2e_workflow/roles/_fragments/hip_ep.md`.

## Prerequisites

| Piece | Environment variable |
|---|---|
| hip-ep release package (v0.5.3), unzipped | `HIPEP_PKG` |
| TheRock dist the package pins (10.1.0) | `HIPEP_THEROCK` |
| Ubuntu 26.04 loader and runtime, for glibc 2.43 | `HIPEP_SYSROOT` |
| Python 3.14 venv with the package's OGA/ORT wheels | `HIPEP_PY` (parity only) |
| hip-ep checkout at the release tag, and its build dir | `HIPEP_SRC`, `HIPEP_BUILD`. `build_kernels.sh` clones and configures them on first use (tag `HIPEP_TAG`, default `v0.5.3`; configure needs `lit` in `python3`) and resets the checkout to the tag around every build |
| An OGA export of the model | `-p int4 -e cuda --extra_options int4_accuracy_level=4`, provider `{"AMDGPU": {"profile": "hip"}}` |

`HIPEP_TOOLS` points the adapter at this directory.

## Run

As a backend, through the normal entry point — `interface/run_e2e.py` passes the handoff's
`framework` through as `args.backend`, so a hip-ep run differs from a vLLM run by that value and
the axis:

```
args.backend=hip_ep   E2E_METRIC=ttft
```

Grade it on `ttft` (`prefill_rate_p50` = `1000 / P50(TTFT ms)`): hip-ep's gains are in prompt
processing, and on the default output-throughput axis a prefill-only win reads as 0%. Decode is
the guard beside that axis, so it still has to hold.

Each tool also runs alone with the `HIPEP_*` variables set:

```
python3 bench.py run --model M --result rows.jsonl --log run.log --isl 1024 --osl 128
python3 bench.py ab  --aa --model M --base R --cand R2 --out AA   # the A/A: baseline and noise band
python3 bench.py ab  --model M --base R --cand C  --out DIR --noise-from AA/ab.json
python3 parity.py --model M --base A --cand B --out DIR
python3 lut_refresh.py --model M --out DIR --arch gfx1151 --profile heads.json
python3 make_task.py --op matmul_nbits_u4_prefill --arch gfx1151 --model M --out TASK
python3 kprof.py --model M --out DIR
```

## Tests

```
python3 -m pytest tools/hip_ep_e2e/tests                       # needs numpy and pyyaml
python3 -m pytest e2e_workflow/scripts/tests/test_adapter_hip_ep.py
```
