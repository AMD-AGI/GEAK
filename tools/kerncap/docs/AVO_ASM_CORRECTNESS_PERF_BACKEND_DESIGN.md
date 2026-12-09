# AVO-ASM correctness/performance 后端分离与 persistent HIP ABI 测速设计

日期：2026-07-30

状态：HIP ABI 单 HSACO load/validate/perf 与双 module persistent ABBA/BAAB MVP
已实现；module-variable 双映射、dirty-region restore 和隔离 GPU 正式校准待完成

关联文档：

- `AVO_ASM_SPEEDUP_RELIABILITY_REPORT.md`
- `AVO_ASM_UNIFIED_TIMING_FIX_PLAN.md`
- `AVO_CAPTURE_SPECIFIC_HSACO_PAIR_HARNESS_DESIGN.md`

## 1. 背景与结论

Triton、HIP、FlyDSL 等源码 kernel 通常已有稳定的宿主测试程序。它们在同一进程内完成参数构造、warmup 和重复计时，因此 AVO 的优化收益通常比裸 `.hsaco/.co` 路径稳定。

当前 `.hsaco/.co` 在配置 `GEAK_CAPTURE_DIR` 后，将两类职责都交给 realcap：

- correctness：`kerncap validate <capture> --hsaco <candidate>`
- performance：`kerncap replay <capture> --hsaco <candidate> --iterations N --json`

realcap 对真实 dispatch、真实 kernarg 和真实显存快照的恢复能力适合 correctness，但当前 performance 路径会为 baseline/candidate 反复启动 replay 进程、恢复地址空间和加载 code object。对于 5--20 us 的短 kernel，这些跨 invocation 状态变化会放大 GPU regime、初始化和内存恢复差异。

因此采用以下分离：

```text
Correctness backend: realcap validate
Performance backend: kerncap replay（默认）
                     persistent HIP ABI harness（显式可选）
```

核心原则：

1. 默认仍使用 `kerncap replay`，保持现有行为和兼容性。
2. `hip-abi` 是 kernel performance 的可选扩展，不改变 correctness oracle。
3. HIP ABI harness 必须由 realcap capture 自动构建，不能依赖 LLM 猜测函数签名。
4. baseline 和 candidate 必须在同一进程、同一 stream、同一组内存和同一 GPU 锁内 paired 测量。
5. 任何 backend 切换、降级或重建都必须进入 JSON 报告；formal 测速禁止静默 fallback。

### 1.1 当前实现状态

已实现：

- `kerncap replay ... --hip-abi`：基于 capture 恢复 raw kernarg、VA memory、
  dispatch 参数和 module variables，经 HIP Module API 加载 baseline 或替换 HSACO。
- HIP event 逐 dispatch 计时，JSON 中记录 `launch_backend: hip-abi`。
- `kerncap validate ... --hsaco CANDIDATE --hip-abi`：baseline 与 candidate 均经
  HIP ABI 路径执行，并对 post-execution regions 做 byte-exact 比较。
- `KERNCAP_REPLAY_PATH`：允许测试或部署时显式选择新构建的 replay binary。
- 修正仅设置 `HIP_VISIBLE_DEVICES` 时 HSA agent 与 HIP device 可能不一致的问题。

PA capture 功能 smoke：

- kernel：`aiter_pa_bf16_noquant_gqa16`
- baseline/candidate HSACO 均成功由 HIP Module API load 和 dispatch。
- `avo-v1` candidate correctness：`79 of 79 regions identical`。
- perf JSON 已能输出 HIP event timing。

尚未实现：

- baseline/candidate 双 module 常驻同一进程的 ABBA/BAAB。
- dirty-region restore 与长 event window。
- `asm_verify.sh --perf-backend hip-abi` 的上层路由。
- hip-abi formal backend 和 authoritative paired report。

由于 smoke 时 GPU 存在外部 KFD 进程，当前 timing 只证明 perf 路径可运行，
不能作为 PA 收益或稳定性结论。

## 2. 当前调用链

入口：

```text
asm-workflow/scripts/asm_verify.sh
  -> asm-workflow/backend/geak_asm_harness.py
       -> build_candidate()
       -> GEAK_CAPTURE_DIR 存在：
            correctness -> kerncap validate
            performance -> kerncap replay
       -> capture 不存在：
            correctness/performance -> synthetic diffverify
```

关键实现：

- `asm-workflow/scripts/asm_verify.sh`
- `asm-workflow/backend/geak_asm_harness.py::_realcap_main`
- `asm-workflow/backend/geak_asm_harness.py::_realcap_timing_once`
- `asm-workflow/backend/geak_asm_harness.py::_paired_block`
- `asm-workflow/tools/kerncap/kerncap/cli.py::replay`
- `asm-workflow/tools/kerncap/kerncap/validator.py`
- `asm-workflow/tools/kerncap/src/replay.cpp`

`kerncap replay --hip-launch` 已能使用 HIP Module API 加载 code object 和原始 kernarg，但当前用途主要是兼容 rocprofv3：该分支逐次 `hipDeviceSynchronize()`，且没有向 `raw_ns` 写入 GPU event timing，因此不能直接作为正式 perf backend。

## 3. 目标与非目标

### 3.1 目标

- correctness 与 performance 独立选择 backend。
- correctness 始终可继续使用真实 capture 输出作为 oracle。
- performance 默认不变；用户可显式选择 `hip-abi`。
- `hip-abi` 在一个常驻进程内同时加载 baseline/candidate。
- 使用 HIP events 和长测量窗口，避免单次短 dispatch 量化。
- 支持 screening 和 formal paired ABBA/BAAB。
- 报告包含 backend、capture/candidate/baseline identity、原始 timing 和健康状态。

### 3.2 非目标

- 不把 capture 反编译成可维护的 typed HIP 源码。
- 不根据符号名猜测 C++ 函数原型。
- 不取消 GPU 物理锁、preflight、温度/时钟检查或 A/A 校准。
- 不允许 `hip-abi` 的结果与 `replay` 结果在同一 lineage 中无标记混用。

## 4. 对外接口

### 4.1 `asm_verify.sh`

新增独立 backend 选项：

```bash
# 当前默认，行为不变
bash asm_verify.sh WORK --correctness --full-benchmark \
  --correctness-backend realcap \
  --perf-backend replay

# correctness 仍走 realcap，perf 改为 persistent HIP ABI
bash asm_verify.sh WORK --correctness --full-benchmark \
  --correctness-backend realcap \
  --perf-backend hip-abi
```

建议取值：

```text
--correctness-backend auto|realcap|diffverify
--perf-backend        replay|hip-abi|diffverify
```

默认值：

```text
capture 存在：
  correctness_backend = realcap
  perf_backend        = replay

capture 不存在：
  correctness_backend = diffverify
  perf_backend        = diffverify
```

对应环境变量：

```bash
GEAK_ASM_CORRECTNESS_BACKEND=auto
GEAK_ASM_PERF_BACKEND=replay
```

优先级：

```text
CLI > environment > meta.json > built-in default
```

### 4.2 kerncap kernel-perf 扩展

新增独立 `perf` 命令，避免继续扩张 correctness-oriented `validate`：

```bash
# 默认 backend：委托现有 kerncap replay
kerncap perf CAPTURE \
  --candidate candidate.co \
  --backend replay \
  --iterations 300 \
  --json

# 从 realcap 信息构建并运行 persistent HIP ABI harness
kerncap perf CAPTURE \
  --baseline baseline.co \
  --candidate candidate.co \
  --backend hip-abi \
  --protocol paired-abba \
  --window-iterations 1000 \
  --blocks 5 \
  --aa-blocks 3 \
  --json
```

也可提供便于调试和复用的显式构建命令：

```bash
kerncap build-abi-harness CAPTURE --output abi_harness/
kerncap perf abi_harness/ --baseline A.co --candidate B.co --backend hip-abi
```

正式工作流优先使用一体化 `kerncap perf`，以避免生成目录被误改或复用过期 artifact。

### 4.3 fallback 规则

- `--perf-backend replay`：只允许 replay。
- `--perf-backend hip-abi`：构建或执行失败时 fail closed，不静默切回 replay。
- 未来如增加 `--perf-backend auto`，screening 可回退 replay，但报告必须记录 `requested_backend`、`effective_backend` 和 `fallback_reason`。
- formal/precommit/final 禁止 backend fallback。

## 5. HIP ABI harness 构建

### 5.1 输入

从 capture 读取：

- `dispatch.json`：kernel symbol、grid、block、LDS、private segment。
- `metadata.json`：kernarg size、slot offset/type、架构和 code object identity。
- `kernarg_raw.bin`：原始 kernarg 字节。
- `memory_regions.json` 与 memory blobs：真实 device-memory 快照。
- `module_variables.json`：全局/模块变量恢复信息。
- baseline HSACO 与 candidate HSACO。

构建 manifest：

```json
{
  "schema_version": 1,
  "capture_sha256": "...",
  "dispatch_sha256": "...",
  "kernarg_sha256": "...",
  "baseline_sha256": "...",
  "candidate_sha256": "...",
  "gpu_arch": "gfx942",
  "kernel_symbol": "...",
  "kernarg_size": 256,
  "grid": [256, 128, 1],
  "block": [256, 1, 1],
  "group_segment_size": 65536
}
```

任一 identity 变化都必须重建 harness。

### 5.2 ABI 恢复方式

不生成 typed kernel declaration，而使用 HIP Module API：

```text
hipModuleLoadData
hipModuleGetFunction
HIP_LAUNCH_PARAM_BUFFER_POINTER
HIP_LAUNCH_PARAM_BUFFER_SIZE
hipModuleLaunchKernel
```

直接复用 capture 的 raw kernarg，保持 padding、标量布局和 ABI 对齐。设备指针仍由 kerncap 已有的 VA-faithful region restore 逻辑处理；不能只对顶层指针做普通 `hipMalloc` 替换，否则可能破坏：

- region 内部指针；
- aliasing；
- page/block table；
- module/global variable 指针；
- 指向 allocation 中间 offset 的参数。

第一版应复用 `replay.cpp` 的地址空间恢复和 module-variable restore，而不是另写一套内存图推断器。

### 5.3 常驻 paired 执行

单进程生命周期：

```text
初始化 HSA/HIP 和物理 GPU
  -> 恢复 capture memory / module variables
  -> 加载 baseline module A
  -> 加载 candidate module B
  -> 获取相同 kernel symbol
  -> correctness 已由独立 realcap validate 完成
  -> warmup A/B
  -> A/B paired timing blocks
  -> 输出 raw JSON
```

每个 observation 的规则：

1. 在计时窗口外恢复可写 region 和 module variables。
2. 对 kernel 做固定次数 warmup。
3. HIP event 只包围连续的 `window_iterations` 次 launch。
4. 窗口内不执行 `hipDeviceSynchronize()`、内存恢复或文件 I/O。
5. event 结束后同步并计算 `elapsed/window_iterations`。
6. ABBA 与 BAAB 交替，baseline/candidate 共享 stream 和 allocation。

不能沿用当前 `--hip-launch` 的“每次 launch 后同步”实现作为主计时器。

### 5.4 mutable state

重复执行前必须知道哪些 region 会被写入。建议按优先级：

1. capture 已标注的 output/write region；
2. correctness baseline 前后 snapshot 差异推导的 dirty region；
3. 无法可靠分类时，恢复全部 captured region。

第一版以正确性优先，可恢复全部 region，但恢复操作必须位于计时窗口之外。后续再优化为 dirty-region restore。

## 6. 统计协议

### 6.1 Screening

- backend 可选 `hip-abi`。
- 至少 2 个 fresh paired blocks。
- 只用于候选排序，不写入正式 lineage speedup。
- backend 构建失败则该候选 screening 失败；是否使用 replay 重试由上层明确决定。

### 6.2 Formal

- correctness 必须先由 `realcap validate` 通过。
- baseline/candidate/capture SHA 必须与 perf manifest 一致。
- 同一进程内执行 paired ABBA/BAAB。
- A/A calibration 必须使用同一个 HIP ABI harness。
- block health、GPU UUID/BDF、温度和 fclk/mclk 检查继续生效。
- A/A CI 不覆盖 1.0、出现双峰或 backend identity 不一致时状态为 `unstable`。

### 6.3 跨 backend 校准

`hip-abi` 升级为 formal backend 前，每个 kernel family 至少完成：

1. baseline A/A：replay 与 hip-abi 各自测量零假设分布。
2. 多个已知候选：比较 speedup 排序和置信区间。
3. 两种 backend 的 paired speedup CI 应重叠。
4. 若存在系统偏差，必须解释来自 launch path、memory restore、cache state 还是计时器。
5. 未通过校准时，`hip-abi` 只能用于 screening，formal 仍使用 replay。

## 7. 输出契约

统一 perf JSON：

```json
{
  "schema_version": 1,
  "requested_backend": "hip-abi",
  "effective_backend": "hip-abi",
  "protocol": "paired_abba",
  "screening_only": false,
  "capture_sha256": "...",
  "baseline_sha256": "...",
  "candidate_sha256": "...",
  "gpu_uuid": "...",
  "gpu_bdf": "...",
  "window_iterations": 1000,
  "blocks": [
    {
      "order": "ABBA",
      "observations": [
        {"label": "A", "elapsed_us": 6500.0, "per_launch_us": 6.5},
        {"label": "B", "elapsed_us": 6400.0, "per_launch_us": 6.4}
      ],
      "speedup": 1.015625
    }
  ],
  "aa_calibration": {},
  "speedup_estimate": 1.0,
  "ci_lower": 1.0,
  "ci_upper": 1.0,
  "infrastructure_status": "healthy"
}
```

Correctness JSON 独立保存，并通过以下字段绑定到 perf：

```text
capture_sha256
candidate_sha256
kernel_symbol
dispatch_sha256
session_id
```

只有 correctness/perf identity 全部一致，commit gate 才可接受。

## 8. 代码改动规划

### Phase 1：后端解耦，默认行为不变

实现状态（2026-07-30）：

- `geak_asm_harness.py` 已新增 `--perf-backend {kerncap-replay,hip-abi}`；
- correctness 始终走 `kerncap validate`，不受 perf backend 选择影响；
- `asm_verify.sh` 透传该选项，默认仍为 `kerncap-replay`；
- screening 与 paired-abba formal 路径均可显式选择 `hip-abi`；
- formal HIP ABI 报告写入 `hip_abi_paired_result.json`，包含 A/A、A/B blocks、
  CI、CV、calibrated margin 和 backend contract。

修改：

- `asm-workflow/scripts/asm_verify.sh`
- `asm-workflow/backend/geak_asm_harness.py`

内容：

- 新增 correctness/perf backend 参数解析。
- 将 `_realcap_main` 拆分为 correctness orchestration 与 perf orchestration。
- 默认 `realcap + replay`。
- 将现有 `--emit-realcap-cmd` 泛化为 `--emit-perf-cmd`，保持 Metrix/roofline
  所需的“输出单条可执行 profile command”契约。
- 报告新增 requested/effective backend。

测试：

- `asm-workflow/backend/tests/test_kerncap_runner.py`
- `asm-workflow/backend/tests/test_realcap.py`
- `asm-workflow/backend/tests/test_realcap_cache.py`
- `asm-workflow/backend/tests/test_realcap_paired.py`
- `asm-workflow/backend/tests/test_harness_route.py`
- `asm-workflow/backend/tests/test_scripts_smoke.py`

### Phase 2：kerncap persistent HIP ABI perf

实现状态（2026-07-30）：

- `kerncap replay --paired-hsaco B --paired-blocks N --paired-warmup W` 已实现；
- captured baseline A 与 candidate B 在同一进程同时 `hipModuleLoadData`；
- block 顺序按 ABBA/BAAB 交替；
- 每次 timed launch 前恢复全部 captured regions，HIP events 只包围 kernel；
- candidate 自身 AMDGPU metadata 的 kernarg size 必须与 capture 一致；
- JSON 已包含每个 observation 的 raw event samples、block speedup 与总 speedup；
- Python CLI/API 和 AVO screening/formal orchestration 已接入。

当前限制：

- all-region restore 已实现，dirty-region restore 尚未实现；
- 含有效 module-variable snapshot 的 capture 会在 paired 模式 fail closed；
- A/A 与 A/B 各自为一个 persistent process，尚未合并为单一长生命周期 process；
- GPU health 目前在 A/A、A/B phase 边界检查，不是每个 C++ 内部 block 边界；
- PA 功能烟测已通过，但机器存在外部 KFD process，当前 speedup 不作为正式结果。

修改：

- `asm-workflow/tools/kerncap/kerncap/cli.py`
- `asm-workflow/tools/kerncap/kerncap/__init__.py`
- `asm-workflow/tools/kerncap/src/replay.cpp`
- `asm-workflow/tools/kerncap/kerncap/reproducer.py`
- `asm-workflow/tools/kerncap/kerncap/templates/hsaco_harness.hip.j2`

现有 `hsaco_harness.hip.j2` 已提供 HIP Module API harness 模板，可作为生成层起点；
但内存与指针恢复仍必须复用 `replay.cpp` 的 VA-faithful 路径。若保持 ASM backend
与 kerncap 解耦，可新增 `asm-workflow/backend/realcap/hip_harness.py`，仅负责构建缓存、
identity 校验和命令拼装，不重复实现底层显存恢复。

建议将 `replay.cpp` 中以下能力抽成可复用对象：

- capture parsing；
- VA-faithful memory restore；
- module-variable restore；
- module/function loading；
- raw kernarg launch；
- timing/reporting。

新增能力：

- 同时加载 baseline/candidate module；
- HIP event window timing；
- persistent ABBA/BAAB；
- dirty/all-region block restore；
- machine-readable paired JSON。

测试：

- `asm-workflow/tools/kerncap/tests/unit/test_api.py`
- `asm-workflow/tools/kerncap/tests/unit/test_validator.py`
- 新增 `test_perf_cli.py`
- 新增双 HSACO integration test。
- `asm-workflow/backend/tests/test_roofline_telemetry.py` 验证 `--emit-perf-cmd`
  与 profiler 命令兼容。

### Phase 3：screening 接入

- 已支持 `--perf-backend hip-abi` 或 `GEAK_PERF_BACKEND=hip-abi` 显式启用。
- 默认仍为 `kerncap-replay`，不改变已有调用行为。
- PA correctness + HIP ABI screening 的端到端功能烟测已通过。

### Phase 4：formal 可选接入

- paired-abba formal 已可选接入，并输出独立 backend/identity 报告。
- 正式启用仍要求该 capture/kernel family 完成隔离 GPU 的跨 backend 校准。
- final validation 必须使用与 precommit 相同 backend，或明确执行双 backend 复核。

## 9. 风险与保护措施

| 风险 | 保护措施 |
|---|---|
| HIP launch 与原 HSA packet 语义不同 | 对 grid/block/LDS/kernarg 做 manifest 校验，并与 replay 校准 |
| 重复执行改变输入/输出状态 | 每个 observation 前恢复 dirty/all regions |
| pointer graph 或 aliasing 被破坏 | 复用 VA-faithful restore，不自行猜测普通 `hipMalloc` ABI |
| HIP event 只测到 enqueue | event 记录在同一 stream，并在结束 event 上同步 |
| baseline/candidate module 状态不同 | 同进程加载、同 stream、交替顺序、对称 warmup |
| 显式选择 hip-abi 后静默回退 | fail closed；formal 禁止 fallback |
| 不同 backend 的 speedup 混入 lineage | 报告 backend identity，commit gate 强制一致 |
| GPU contention/DVFS 仍造成漂移 | 保留物理锁、preflight、block health 和 A/A |

## 10. 验收标准

功能：

- `.co/.hsaco` correctness 可独立选择 `realcap`。
- perf 默认仍为 `replay`。
- `--perf-backend hip-abi` 可从同一 capture 自动构建并执行。
- hip-abi 失败时不产生可提交 speedup。

稳定性：

- clean GPU 上 baseline A/A CI 覆盖 1.0。
- persistent hip-abi 的跨 block CV 不高于 replay，目标至少下降 30%。
- baseline/candidate 顺序翻转不改变收益方向。
- 对无改动 A/A、byte-identical code object 不得报告显著收益。

一致性：

- correctness 与 perf 使用相同 capture/candidate identity。
- replay 与 hip-abi 对已知候选的 speedup CI 重叠。
- precommit 与 final backend 配置可追踪且不会静默变化。

## 11. 推荐落地顺序

1. 先完成 backend 参数和报告 schema 解耦，默认行为完全不变。
2. 将现有 `replay.cpp --hip-launch` 补齐 GPU event timing，但暂不作为 formal backend。
3. 增加双 module、单进程 paired 模式。
4. 在 PA、FMHA BWD 和一个稳定 FMOE kernel 上做 A/A 与 A/B 校准。
5. hip-abi 先用于 screening；稳定性和一致性达标后再允许 formal opt-in。

最终目标不是“用 HIP harness 替换 realcap”，而是：

> 用 realcap 保证真实输入上的功能等价，用 persistent HIP ABI harness 提供低噪声、同进程、配对的 kernel performance 测量。
