# Framework images the layer workflow was validated on

One entry per image (tag + digest). It says what was validated there (freeze + verify_freeze, R1 = an old installed kernel
re-gated on the new image, E1 = a direct kernel written from scratch on it, with the gate speedup), the known issues and
the harness commits the image needs. The backend tables under `knowledge/backends/` are **not** changed by this list:
they keep the source commit they were read at, and Contract draft flags every table whose commit / packages differ
from the frozen task's (`version_mismatch`, then `contract_stage.py fit-params`).

Check a new image before freezing on it:

    bin/compat_nightly.sh <image> [<preset> <tp group>]      # host wrapper (ver_robust workspace), or inside the image:
    python3 kernel_workflow/layer/scripts/framework_compat.py --framework vllm|sglang [--preset P.args] \
        [--smoke-freeze P.args --gpus 0+1+2+3 --gpu-lock kernel_workflow/scripts/gpu_lock.sh]

It prints the versions, the V1 alignment of every backend table, the READS inventory (`VLLM_READS` / `SGLANG_READS`,
`scripts/framework_reads.py`), whether the installed launcher accepts the Freeze's capture-server command, the CPU layer
tests and, optionally, a freeze smoke (capture + generate + smoke; no controls / verify). Verdict: `ok`,
`names missing`, `capture command rejected`, `tests failed`, `smoke failed`, `alignment check failed` (the tables
could not be checked at all) or `tables misaligned` (advisory).

Next to `compat.json` it writes `env_report.json` in the shape of GEAK e2e's preflight report
(`e2e_workflow/knowledge/preflight.md`: `backend`, `backend_version`, `framework_version`, `rocm_version`, `gfx`,
`device_target`, `device_name`, `physical_cu_count` from `scripts/gpu_identity.py`, `trace_sources`,
`available_backends` / `absent_backends` with the e2e probes, `limitations`, `verdict` ok / degrade / block,
`blockers`) plus its own fields (`alignment`, `reads` incl. `probes` = the declared alternative this image's shim
takes, `capture_cli`, `cpu_tests`, `smoke`, `compat_verdict`, `model_architecture` = the HF class). `model_arch_class`
is the e2e Director's category and stays `unknown` here; `model_dtype` is the e2e short form (bf16 / fp16 / fp32 / fp8).
Mapping: `ok` -> ok (degrade when an optional backend / rocprofv3 / the GPU identity is missing), `tables misaligned`
only -> degrade, anything else -> block with a remedy per finding. Every framework difference the harness handles is a
capability probe, never a version check (`tests/test_capability_probes.py`); every compat shim since 8dabd1e6 is
declared as an alternative in the READS lists (instance-state / model-dependent reads: DESIGN.md §7.1).

**Deterministic freeze regimes.** The known-issue lists below name the backends whose native path is run-to-run
nondeterministic (the freeze's oracle must not be). The freeze regime that avoids them is data:
`knowledge/deterministic_regimes.json` (`mk_deterministic_regimes/1`; per entry `framework`, `architecture`, `gfx`
patterns, `verified`, `env`, `drop_flags`, `serve_flags`, `evidence`; the most specific match wins). `freeze_layer.py
init --deterministic` / `freeze_plan.py from-kf --deterministic` apply it to the deployed regime and keep the deployed
one as `deploy_regime` (layer-ut.md §2). It is an explicit switch, not the default: a spec without it is what it always
was (the from-kf tests assert the pack's regime passes through), and turning a backend off changes the native the
speedup is measured against, which the report has to say. Add an entry when a freeze on a new model / image needed one
(with the evidence); a smoke that fails on BASELINE_NOISE prints `BASELINE_NOISE_HINT:` with the steps in the order to
try them: AITER MoE off (with `MK_SORTED_MOE_TOPK=1`), then AITER linear off, then prefix caching off.

Columns: **fw / src** = installed framework version and the source commit the tables compare with (V1:
`meta.framework.src_commit`); **packages** = aiter / triton / torch / flydsl / hip / python.
`pending` = not run yet; the run that fills it records the evidence path.

## vLLM

### `vllm/vllm-openai-rocm:v0.32.1rc1-0c030ba9` (reference image of the vLLM tables)
- digest `sha256:0c030ba9e2e5fd2f45f2a048a1c8bb239d9674b63297166b79e258b4ce65c6cc`
- fw / src: `0.32.1rc1.dev602+g5d35ce393.rocm100`; source `f09d5e30c35862c19a17dd1706147d29d1f7c4f4` (the tables'
  `source.commit`; the wheel's own hash is `5d35ce393`, the cited files are byte-identical). There is no source
  checkout in the image: pass `--src-commit f09d5e30c35862c19a17dd1706147d29d1f7c4f4` to framework_compat.
- packages: amd-aiter 0.1.26, triton 3.8.0+git669b31ac, torch 2.13.0+rocm10.0.0, flydsl 0.4.0, hip 7.15.26333,
  python 3.12.15.
- validated:
  - freeze + verify: DSv4 csa_moe PASS (geak_final_e2e E1: 812 s + 492 s, second freeze bit-identical); MiMo full_moe
    PASS (geak_final_e2e E2 freeze).
  - E1-equivalent (direct from scratch, geak_final_e2e E3): DSv4 csa_moe gate PASS **1.6865x**, 1 launch (native
    79), 0 fix rounds, installed.
  - guard re-gate (ver_robust runs/oldregate/dsv4, code 11cf0ab6): the E3 kernel retrofitted with the V3 + U5 guard
    (`guard_retrofit.py`) on its own task: gate PASS 1.710x, guard engaged on 12/12 rank legs (no behaviour change).
  - route=stages (E2, MiMo full_moe): incomplete (stopped in StageAuthor at the 10 h cap).
  - compat (ver_robust N3b, CPU parts at track-n3 ed036ea1): `ok` (tables 28/28 aligned with the source commit above, inventory and capture
    command ok, CPU tests 0 failures).
- known issues: `vllm.utils.FlexibleArgumentParser` is gone (guarded fallback, harmless).
- harness commits needed: none.

### `vllm/vllm-openai-rocm:nightly-rocm100-5aea30579ad672c3c35be43112b7a1f7b293a09e` (2026-11-26 nightly)
- digest `sha256:52b79b6d055521197e4042eb5b28e6ef47c7edf0791ddc2cbe596975401f925c`
- fw / src: `0.34.1rc1.dev173+g5aea30579.rocm100`; source `5aea30579ad672c3c35be43112b7a1f7b293a09e` (wheel hash; no
  checkout in the image).
- packages: amd-aiter 0.1.29.post1, triton 3.8.0+git669b31ac, torch 2.13.0+rocm10.0.0, flydsl 0.5.0, hip 7.15.26333,
  **python 3.14.10**.
- validated:
  - freeze + verify: DSv4 csa_moe PASS (ver_robust N2, snapshot c1ec2196: 1156 s + 413 s; verify warning: the prefix
    generations are reproducible in distribution but not bit-identical). Refreeze with the integrated branch 3257fa52
    (ver_robust runs/n2_freeze2): freeze steps all ok; verify FAIL three times on the stub timing band only ("timing
    contended": host load from concurrent jobs), re-verified on an identical copy at a quiet time (host load ~2): FREEZE_VERIFY PASS (0 errors, 1315 s).
  - R1 (geak_final_e2e E3 kernel, retrofitted with the V3 guard): FAIL, not reusable. The old Contract's check-refs fails
    on the new task (the mxfp4 expert weights are held as `w13_weight_triton` / `w2_weight_triton`); with
    MK_ALLOW_FRAMEWORK_MISMATCH=1 the layout check passes and the old kernel raises on the missing weight path; with the
    U5 guard it is refused (`weights`) on every rank and the layer runs native (no crash). With the two paths renamed by
    hand (diagnostic only) its KV writes still differ (60-99 % of codes): not reusable without a rebuild.
  - E1 (direct from scratch, DSv4 csa_moe, ver_robust runs/n2_e1, code 3257fa52): gate PASS, installed, **1.466x**
    (first direct gate 0.651x; direct speed rounds: 0.667x, then 1.466x kept), 1 launch per layer (native 79), 0 fix
    rounds; templates hc_attn, hc_ffn, shared_gate_up, shared_down (the draft identified no MoE / attention backend
    table on this build: router, experts_ar and attn have none); fit-params confirmed every template stage.
  - compat (N3b): see `runs/compat/<image>/verdict.txt` of the ver_robust workspace; CPU parts at track-n3 ed036ea1: inventory ok,
    capture command ok, tables 0/28 aligned (expected: new source commit; aiter 0.1.26 -> 0.1.29.post1 on the aiter-citing
    tables), CPU tests: only the two known failures below; **freeze smoke PASS** (at 2185ad29; DSv4 csa_moe, GPUs 4-7: scaffold +
    capture + generate + pin + smoke, 4848 s including about an hour of GPU-lock waits; an earlier attempt failed on the
    stub timing band only, "timing contended" while other jobs ran on the box, correctness PASS).
  - the 8dabd1e6 tree on this image: `names missing` (`attn_utils.get_kv_cache_spec` imported unguarded by
    `cases_vllm.py` / `prefix_live.py`, plus the old KV-cache API names), the failure of N2 freeze try2.
- known issues:
  - `vllm.v1.worker.gpu.attn_utils.get_kv_cache_spec` and module `get_kv_cache_spec` were removed (KV-cache layer configs,
    upstream 43c1db8c9): the 8dabd1e6 harness fails the freeze at prefix_live (ImportError).
  - A cold modelinfos cache spawns `python -m vllm...registry` in the task dir, where the task's `unittest.py` shadows the
    stdlib (P6).
  - TP all-reduce numerics changed in aiter 0.1.29 (Lamport one-shot, rank-order sum, RNE): the `tp_all_reduce` table's
    rounding is stale; V1 flags it, fit-params re-fits it.
  - Knowledge drift (CPU test failures, accepted as known): `test_backend_table::test_native_sources_resolve_and_name_symbols_in_their_files`
    (`dsv4_compressor_indexer` / `index_topk` native_sources symbols moved), `test_frameworks_sparse_names::VllmSparseNamesTest::test_module_attribute_names`
    (`deepseek_v32` no longer assigns `wk_weights_proj`).
  - SWA caches report `MLAAttentionSpec` (window in the manager params): `facts/kv.json` `window_source` is `module`
    for a c1ec2196 freeze, `spec` from 38cf708f on (same window values).
- harness commits needed: `c1ec2196` (KV layer-config shims), `38cf708f`, `115ce037`, `8380fb2c`, `c3d608d3`
  (PYTHONSAFEPATH, P6); V1 `192b8e60`/`cac4bd13`/`6f987322`/`a3b1b509`/`86351d6c` to flag the stale tables.

### `vllm/vllm-openai-rocm:nightly-rocm101-70b67cf80585b671b57ea748232ff6c68e7ba4d7` (2026-11-28 nightly)
- digest `sha256:00121d781a6737688e3f302abcb63e61fd1ecce9de8db60338f52ce95c0099d9`
- fw / src: `0.34.1rc1.dev319+g70b67cf80.rocm101`; source `70b67cf80585b671b57ea748232ff6c68e7ba4d7` (wheel hash; no
  checkout in the image).
- packages: amd-aiter 0.1.29.post1, triton 3.8.0+git669b31ac.rocm10.1.0, torch 2.13.0+rocm10.1.0, flydsl 0.5.0,
  hip 7.16.26385, python 3.14.10 (ROCm 10.0 -> 10.1 against the 5aea30579 nightly; the other packages unchanged).
- validated (GLM-5.3-Flash, `Glm5NextForConditionalGeneration` in the new `vllm.models.glm5next` package, kind
  `kda_moe` = KDA linear attention + routed MoE + mHC, layer 4, TP4 gfx942, GPUs 0-3, harness cd9c1405):
  - freeze + verify: PASS (tol 0.02, BASELINE_NOISE 0.0; 6 injected + 17 task controls; verify 12 min).
  - E1 (direct from scratch, route=direct, budget=0): gate PASS on the first direct round, **1.749x** (ctx1024 1.754x,
    ctx20480 1.736x, ctx131072 1.757x), 1 launch per layer (native 37), 0 fix / 0 speed rounds; installed; handback ok.
    Contract: 12 stages, 10 template fills (hc_stream, linear, delta_rule_decode, router_topk); conv and experts_ar
    hand-written (no conv template; moe_experts has FP8_MAX 240, the deployment's e4m3fnuz quant uses 224).
  - deployment: `--tensor-parallel-size 4 --max-model-len 139264 --no-enable-prefix-caching`; env
    `VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_MOE=0 VLLM_ROCM_USE_AITER_LINEAR=0 MK_SORTED_MOE_TOPK=1`. The speedup is
    against this deterministic native (AITER MoE / linear off), not the default AITER deployment. This is the verified
    entry `glm5next-gfx942-vllm` of `knowledge/deterministic_regimes.json`: freeze a pack deployed with AITER on and
    prefix caching with `from-kf --deterministic` (the AITER deployment stays `deploy_regime`, the land / A/B regime).
    Under the deployment regime itself (AITER MoE / linear on, prefix caching on) the freeze fails: BASELINE_NOISE
    60.99 against tol 0.02.
  - compat: CPU parts ok apart from the known failures below; the default verdict `capture command rejected` is an
    artefact of the placeholder `/model` path (this vLLM validates it as an HF repo id): with a real model preset the
    capture command is accepted.
- known issues:
  - the AITER MoE / linear kernels accumulate atomically (run-to-run nondeterministic): not usable as the oracle.
  - `torch.topk` (sorted or not) returns either index of an exact float32 tie at the k-th place, run to run, and
    every TP rank routes on its own: a token with tied 8th / 9th biased router scores got a per-rank, per-call mix
    of experts (MTP verify freeze: BASELINE_NOISE 0.81-1.11 from one draw). `MK_SORTED_MOE_TOPK=1` also breaks that
    tie to the lower expert id (`cases_vllm.stable_topk`).
  - prefix caching on a hybrid model stores a state checkpoint per 1152-token block and copies states at block
    boundaries in the model runner (`precopy_mamba_align_fused_kernel`), which the prefix engine does not model: deploy
    with `--no-enable-prefix-caching` for a freeze.
  - hc_stream / linear_attn_gdn recipes do not match GLM-5.3's names (`mhc_fused_post_pre_op`, `in_proj_qkvbfg_a`):
    the Contract architect adds those stages by hand.
  - state caches are not idempotent: a candidate that calls the layer more often than native (e.g. an internal
    autotune) advances the state and is judged against the wrong step.
  - the CPU test failures of the 5aea30579 entry (knowledge drift) are unchanged.
  - (2026-12-09, mk_glm53_mtp) a full `vllm serve` of GLM-5.3-Flash hangs right after the weights load: vLLM's ROCm
    extensible-KV-cache probe (`vllm/utils/vmm_driver.py`, `hipMemSetAccess`) never returns on this HIP runtime. Serve
    with `--disable-extensible-kv-cache` (and `--limit-mm-per-prompt '{"image":0,"video":0}'`, else the multimodal
    preprocessor demands the Rust frontend). MTP (`--speculative-config '{"method":"mtp","num_speculative_tokens":3}'`)
    then works; with `--no-enable-prefix-caching` on top, the startup kernel warmup faults (HSA memory fault) unless
    `--kernel-config '{"enable_jit_warmup": false}'` or `--enforce-eager`. The layer harness never launches a server and is
    not affected.
  - aiter's `mha_varlen_fwd_bf16_nlogits_nbias_mask_lse_ndropout_nskip_nqscale` is not shipped (its JIT build fails): a
    batched prefill of short chunks WITH context takes layer 3's sparse-MLA dense-MHA route and fails. The prefix vehicle
    therefore prefills multi-sequence cases one sequence at a time (`prefix_live._prefill_each`).
  - GLM-5.3's mHC decoder layer returns four tensors: it needs the `carried` compare form (router near-tie handling) from
    `freeze_layer.compare_spec`; a task frozen before that fix has no compare form and fails candidates on native's own
    router near ties (re-freeze from scaffold, then re-calibrate).
  - On this host the GPUs of one TP group read 10-17 % busy (no process) whenever the other group is busy: `gpu_lock.sh`'s
    idle pre-check then refuses ("foreign work"); runs sharing the host set `GEAK_GPU_REQUIRE_IDLE=0` (the lock still
    serializes), and stub timing can read "contended" while the other group runs heavy work (rerun when quiet).
  - MTP target_verify (k=3) is frozen and gated on this image: `docs/direct_layer.md`, layer-ut.md "target_verify".
- harness commits needed: those of the 5aea30579 entry, `cd9c1405` (state caches, null block 0, hybrid cache sizes,
  quant mapping, sorted MoE top-k, prune keep layer + 2).

## SGLang

### `lmsysorg/sglang-rocm:v0.5.23-rocm720-mi30x-20261115` (reference image of the SGLang tables)
- digest `sha256:2a5de3284b645fb0a7d92fbed57a630b7172f525b84fb7fe73bf3b44935a106d`
- fw / src: `0.5.23.dev20261115+gd33d81fa9a`; source `22e1cb6d98476a936dad7e7e336b0d59f5055cbe` (`/sgl-workspace/sglang`
  HEAD; the version's `+g` hash is stale, read the checkout).
- packages: amd-aiter 0.1.26.dev144+g285579b62.d20261115, triton 3.7.0+amd.rocm7.2.0.git89002410,
  torch 2.9.1+rocm7.2.0.lw.git7e1940d4, flydsl 0.4.0, hip 7.2.26015, python 3.10.12.
- validated (sgl_direct E2E-S):
  - freeze + verify: MiMo full_moe PASS (1403 s; verify PASS after one timing-band rerun, no band changed).
  - E1-equivalent (direct from scratch): gate PASS **1.797x** (run1, 3 h 53 min), **0.887x** (independent run on
    GPUs 4-7), **1.307x** (default route, reused Contract); 1 launch per layer (native 25), 0 fix rounds, installed.
  - guard re-gate (ver_robust runs/oldregate/sgl, code 11cf0ab6): the E2E-S kernel retrofitted with the V3 + U5 guard
    on its own task: gate PASS 2.151x, guard engaged on 12/12 rank legs (no behaviour change).
  - compat (N3b, CPU parts at track-n3 ed036ea1): tables 8/8 aligned, inventory and capture command ok, CPU tests: only the known failure.
- known issues: Python 3.10 has no `PYTHONSAFEPATH` (`test_stage_scaffold::...off_sys_path_for_python_m_children`
  fails, known); aiter needs the GPU device nodes at import (`No gfx arch found in rocminfo output` in a container
  without `/dev/kfd`), so run framework_compat in a container with the devices mounted even for the CPU part.
- harness commits needed: none.

### `lmsysorg/sglang-rocm:v0.5.23-rocm720-mi30x-20261126`
- digest `sha256:08764853ae0b23f566e9247617d4a71f591cf1e3f8db2667c9f435026977b5e5`
- fw / src: `0.5.23.dev20261126+g512127045d`; source `385262cabbae1ce315ce0576e0219b4e56f29288` (`/sgl-workspace/sglang`
  HEAD).
- packages: amd-aiter 0.1.26.dev144+g285579b62.d20261126 (AITER_COMMIT 285579b6, same as the old image),
  triton 3.7.0+amd.rocm7.2.0.git89002410, torch 2.9.1+rocm7.2.0.lw.git7e1940d4, flydsl 0.4.0, hip 7.2.26015,
  python 3.10.12.
- validated:
  - freeze + verify: MiMo full_moe PASS (ver_robust N1, snapshot c3d608d3: 1351 s + 442 s; the same three verify
    warnings as the old image). Refreeze with the integrated branch 3257fa52 (ver_robust runs/n1_freeze2): freeze
    1088 s + verify 984 s PASS.
  - R1 (sgl_direct E2E-S kernel, retrofitted with the V3 guard): FAIL, not reusable. The old Contract's check-refs passes
    on the new task, but `req_to_token` rows are 140001 wide on this build while the kernel bakes 140004: the guard's
    layout check refuses even with MK_ALLOW_FRAMEWORK_MISMATCH=1 (native runs); without the guard the kernel fails L1
    (max_rel_err up to 11.07, wrong block-table rows). Rebuild needed.
  - E1 (direct from scratch, MiMo full_moe, ver_robust runs/n1_e1, code 3257fa52): gate PASS, installed, **1.274x**
    (first direct gate 0.646x; one direct speed round 1.274x kept), 1 launch per layer (native 25), 0 fix rounds,
    templates 8/9 (input_ar none); guard engaged on every rank.
  - compat (N3b): CPU parts at track-n3 ed036ea1: inventory ok, capture command ok, tables 0/8 aligned (new source commit), CPU tests:
    only the known failures below; **freeze smoke PASS** (at 2185ad29; MiMo full_moe, GPUs 0-3: scaffold + capture + generate + pin +
    smoke, 499 s; an earlier attempt failed on the stub timing band only, "timing contended", correctness PASS).
  - the 8dabd1e6 tree on this image: `capture command rejected` (`--disable-cuda-graph was removed in SGLang 1.0`), the
    failure of the first N1 freeze.
- known issues:
  - `--disable-cuda-graph` was removed from the launcher (it now errors): the 8dabd1e6 capture-server command is
    rejected and the freeze fails at capture.
  - `req_to_token` row width 140004 -> 140001 (headroom 1 without speculative decoding): a kernel built on the old image
    bakes the old block-table stride; the V3 guard (`mk_guard.json`) refuses it instead of computing a wrong result.
  - The installed version's `+g` hash (`512127045d`) is not the source commit (`385262cab`): compare the checkout.
  - Attention backend `nsa` was renamed `dsa` (`test_frameworks_sparse_names::SglangSparseNamesTest::test_envs_and_args`,
    known; sparse tables only, not MiMo). Python 3.10 safe-path test as on the old image (known).
- harness commits needed: `c5b4e642`, `5c85e9cf`, `d25cd952` (capture-server eager flags from the installed launcher,
  ServerArgs fields), `c3d608d3`; V1 commits as above; V3 `89f5ea7f`/`ec2849fb`/`7e18ff12` and `guard_retrofit.py`
  (`ab9aa143`) to run an old kernel safely.

## Harness commits that make the checks possible
- `framework_reads.py` + `VLLM_READS*` (N3a), `framework_compat.py` (N3b) on the ver-robust branch; this file (N3c).
