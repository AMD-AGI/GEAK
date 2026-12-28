# CONSTANTS — the layer UT judge's criterion numbers (written once)

Values live in `CONSTANTS.json` (read by every judge file); this table gives each one's OLD source
(feat/geak_monokernel_pr @044c6464, `kernel_workflow/layer/scripts/` unless named). Skills name keys, never values.

| key | value | OLD source |
|---|---|---|
| `NOISE_RATIO` | `0.1` | verify_freeze.py --noise-ratio default; eval_noise:3808 |
| `STUB_RATIO` | `0.1` | verify_freeze.py --stub-ratio default; eval_stub_report:3778 |
| `SMOKE_NOISE_FRACTION` | `0.1` | freeze_layer.py:smoke_verdict:1677 (tol/10) |
| `SPEEDUP_BAND` | `[0.9, 1.1]` | verify_freeze.py:883, freeze_layer.py:114 |
| `WITHIN_TOL_FACTOR_OF_TOL` | `0.1` | verify_freeze.py CONTROL_TEMPLATE within_tol 1 + tol/10 |
| `SCALE_OUT_FACTOR_OF_TOL` | `4.0` | CONTROL_TEMPLATE scale_out / rank_skew 1 + 4*tol |
| `PLAN_SCALE` | `1.5` | freeze_layer.py:plan_controls:1284 (x1.5) |
| `SINK_DROP_LOGIT` | `-10000.0` | freeze_layer.py:1162 |
| `KV_WRITE_MAX_FAR` | `0.01` | mp_harness.py:1398 |
| `KV_WRITE_MAX_DIFFER` | `0.25` | mp_harness.py:1401 |
| `KV_WRITE_ABS_FLOOR` | `0.03125` | mp_harness.py:1404 (2^-5) |
| `REDRAWS` | `64` | mp_harness.py:1770 |
| `REDRAW_STRIDE` | `1000` | mp_harness.py:1770 |
| `TIE_DRAWS` | `200` | freeze_layer.py:355 |
| `UNIT` | `{"bfloat16": 0.00390625, "float16": 0.00048828125, "float32": 5.960464477539063e-08}` | freeze_layer.py:354; layer_compare.py:46 |
| `INC_MAX` | `0.5` | freeze_layer.py:669 |
| `RESAMPLE_SIGMA` | `0.1` | freeze_layer.py:671 |
| `MIN_STEPS` | `4` | ut_manifest.py:55 |
| `EAGER_PER_SIG` | `2` | ut_manifest.py:56 |
| `SLACK` | `8` | ut_manifest.py:58 |
| `BUCKET_RULE` | `{"rel": 1.1, "abs": 64}` | verify_freeze.check_reference_io:2468 (b <= L <= int(1.1 b) + 64) |
| `REPRO_STAT_BAND` | `1.05` | synth_ref.py:323 |
| `STAT_BAND` | `8.0` | synth_ref.py:415 |
| `PREFLIGHT_NOISE_FRACTION` | `0.1` | freeze_preflight.py:71 |
| `PREFLIGHT_INPUT_MAX_BAR` | `1.0` | freeze_preflight.py:70 |
| `PREFLIGHT_AMPLIFY` | `10.0` | freeze_preflight.py:66 |
| `CROSS_RANK_WARN` | `0.001` | verify_freeze.check_reference_io:2476 (warning) |
| `TOL_WARN` | `0.1` | verify_freeze.check_meta:2018 (warning) |
| `MIN_CONTROLS_WARN` | `4` | verify_freeze.check_meta:2029 (warning) |
| `TIMING_MIN_PAIRS` | `3` | mp_harness.py:733 |
| `STUB_MIN_PAIRS` | `5` | mp_harness.py:734 |
| `STUB_MAX_PAIRS` | `9` | mp_harness.py:735 |
| `STUB_MIN_CLEAN` | `3` | mp_harness.py:736 |
| `STUB_SPREAD_MAX` | `0.1` | mp_harness.py:737 |
| `CONTENDED_ABS` | `1.25` | mp_harness.py:743 |
| `CONTENDED_REL` | `1.25` | mp_harness.py:744 |
| `CONTROL_SET` | `2` | freeze_layer.py:117 |
| `EXIT_FAIL` | `1` | mp_harness.py:93 |
| `EXIT_ENV` | `2` | mp_harness.py:93 |
| `EXIT_INCOMPLETE` | `3` | mp_harness.py:93 |
| `NOISE_PRECHECK_PEAK_OVER_FLOOR` | `12.0` | noise_floor.py:8 (MEASURED_X x CONTROL_MARGIN = 12; judge_options.noise_precheck, opt-in) |
| `FREEZE_TOL` | `0.02` | freeze_layer.py --tol default :5955 (ceiling for meta.tol, D-10) |
| `RANDOM_DRAWS_LITE` | `8` | freeze_layer.py:359 (floor for meta.random_draws, D-10) |
| `FRESH_TOL_X` | `4` | cases_vllm.py:1371 (fresh_tol, G-1 / D-15) |
| `TIE_QUANTILE` | `0.999` | freeze_layer.py:tie_threshold:532 inline 0.999 (S11t) |

Read by method tools / `mkut.py scaffold`, not by a judge gate (OLD generate-step numbers kept for reference): `PLAN_SCALE`,
`SINK_DROP_LOGIT`, `INC_MAX`, `RESAMPLE_SIGMA`, `CONTROL_SET`. `NOISE_PRECHECK_PEAK_OVER_FLOOR`: the
`judge_options.noise_precheck` option is validated (S11) but not applied in S1 (OPEN).
