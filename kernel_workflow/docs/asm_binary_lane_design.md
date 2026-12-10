# GEAK ASM / Binary 优化接入设计（kernel lane 复用版）

- 分支：`geak_ir_asm_binary`
- 状态：设计已确认，第一阶段开发中
- 参考：AsmEvo（ICLR 2027 submission 8252, *Agentic Assembly-Level Optimization of AMD GPU Kernels with Functional Equivalence Verification*）；`PerfSkills-avo/asm-workflow`；`PerfSkills-avo/docs/AVO_CAPTURE_SPECIFIC_HSACO_PAIR_HARNESS_DESIGN.md`

## 1. 目标与非目标

**目标**

1. 让 GEAK `kernel_workflow` 支持两种新的 `target_language`：
   - `binary`：输入是已编译的 AMDGPU code object（`.co` / `.hsaco`），记为 K0。
   - `asm`：输入是可汇编的 AMDGCN 汇编 `kernel.s`。
2. 优化 loop **完全复用 GEAK kernel lane**（tech_lead 规划 → engineer 编辑 → verify_engineer 独立验证 → integrator → commit / stop → report / validate）。
3. 只迁移 AsmEvo 中 ASM/binary 必需的 harness 与工具；改动最小，对现有 triton / hip / ck 等语言零影响（prompt 字节级不变）。
4. 第一阶段同时支持 **patch** 与 **rebuild** 两条构建路线，按"patch 优先、停滞后升级 rebuild"的策略启动。

**非目标（明确不迁移）**

- AsmEvo 的 JS 搜索引擎（`avo-workflow/`：lineage、multi-start、supervisor、shadow bank、anti-pattern cache、late composition）——由 GEAK lane 的轮次 / integrator 承担。
- `diffverify` 合成输入模式（仅作为 harness 的 import 依赖保留，运行时禁止使用）。
- `patchloop` / `rebuildloop` / `auto_agent` / `demo_agent` / `llm_assist` / `kerneldb_assist` / roofline / formal_retest / screening_evaluate 等脚本。
- metrix / linex / rocprofv3 profiling（第一阶段用静态分析替代）。
- IR workflow 与 multilevel（后续阶段）。

## 2. 核心逻辑（对齐 AsmEvo）

binary 与 asm 本质耦合：**binary 先重建为 asm，之后与 asm 走同一条 kernel lane 优化流程**。二者只在 Setup 的"得到可编辑 `kernel.s` + 冻结 K0"这一步不同。

```text
                         ┌──────────────────────── Setup（director + asm_reconstructor）────────────────────────┐
 Step 0  ensure_kerncap.sh ──KERNCAP_READY=1?──否──▶ 中止（baseline_frozen=false）
 Step 1  binary: K0(.co/.hsaco) ──co2s recover──▶ kernel.s ──S0 round-trip gate──┐
         asm:    kernel.s ──assemble+link──▶ K0'（须与 capture/kernel.hsaco 等价）────┤
 Step 2  校验 capture 完整、K0 与 capture/kernel.hsaco byte-identical                   │
 Step 3  生成 generated-persistent harness（绑定 K0 + capture，manifest identity）◀─────┘
 Step 4  git init（只跟踪 kernel.s），baseline/ref.co = K0，返回 baseline_frozen=true
                         └──────────────────────────────────────────────────────────────────────────────────────┘
                                                        │
 Benchmark：COMMANDMENT = asm_verify.sh {--build-only, --correctness, --benchmark, --full-benchmark}；A/A 基线≈1.0
                                                        │
 Optimize loop（GEAK kernel lane，不改结构）
   tech_lead plan_round ─▶ engineer 编辑 kernel.s / window.s ─▶ BUILD(ASM_ROUTE) ─▶
   G0 assemble ─▶ G1 static ABI/resource ─▶ G2 capture-scoped equivalence ─▶ G3 paired screening
   ─▶ verify_engineer: formal paired（A/A 校准 + reciprocal ABBA + bootstrap CI）─▶ commit 门
                                                        │
 Report / Validate：final_patch.diff 应用到新恢复的 kernel.s，ASM_ROUTE=auto 重建，对 K0 formal 复测
```

### 2.1 输入构建：只用 kerncap

- 任务目录约定（`args.kernel_path`）：
  ```text
  <kernel_path>/
    <name>.co | <name>.hsaco | kernel.s     # K0 或可汇编源
    <name>.kernels.txt                      # 可选：目标 kernel symbol
    capture/                                # kerncap capture（不可变）
      dispatch.json kernarg.bin kernel.hsaco memory_regions.json memory/ capture_complete ...
  ```
  `capture/` 也可以是指向外部 capture 的符号链接，或通过 `args.capture_dir` 指定。
- capture 由 `kerncap extract <symbol> --cmd "<app>" -o <dir>` 在 workflow 之外**一次性**获得（AsmEvo "capture once"）。workflow 只消费，不重抓。
- 无 capture → Setup 中止。**禁止**回退到 diffverify 合成输入。

### 2.2 测试：generated-persistent harness

- 由 `kerncap generate-pair-harness` / `geak_asm_harness._ensure_generated_persistent_harness` 从 capture 生成 kernel-specific 的 HIP 工程（`verify_hsaco.hip` + `run_harness.py` + manifest）。
- Correctness：恢复 capture 的 pre-state，分别运行 K0 与 candidate，所有 captured region 按 policy 比较（默认 byte-exact）。
- Performance：A/B module 同进程常驻，restore 在 event 窗口外，balanced warmup，ABBA/BAAB + reciprocal role-swap（抵消 module-slot bias），A/A 校准 margin，bootstrap 95% CI。
- 后端身份必须是 `generated-persistent` / `generated-capture-harness`，否则 verify 判为失败（fail closed）。

## 3. 构建路线：patch 优先，停滞后升级 rebuild

| 路线 | 允许的编辑 | 机制 |
|---|---|---|
| patch | 资源中性、`.text` 不增长、无声明层变化：指令重排 + waitcnt 重算、强度削减 / fast intrinsic、冗余删除（`s_nop` 补齐） | `llvm-mc` 汇编 → `co2s patch` 把新 `.text` 拼进 K0，KD / metadata / `.args` 与 K0 字节一致 |
| rebuild（`ASM_ROUTE=auto`） | 额外允许资源 / 结构变化：寄存器压力与 occupancy、展开 / live-range 拆分、LDS 布局、插入 / 删除指令、`.text` 增长 | `regen` 重新计算 VGPR/SGPR/AGPR 等声明 → `llvm-mc` + `ld.lld -shared` 全量重链；kernarg 布局、symbol、launch 语义冻结 |

两条路线验收标准完全相同（G0–G4 + formal paired）。

### 3.1 升级规则（确定性 controller，在 `kernel_lane.js`）

```text
asmRoute = 'patch'
每轮结束（noImprove 更新之后）:
  if asmRoute == 'patch' and noImprove >= ASM_PATCH_STALL:   escalate('no_improve')
tech_lead 在 patch 阶段返回 stop:
  if asmRoute == 'patch':                                    escalate('tech_lead_stop'); continue
escalate(why):
  if setup.asm_rebuild_capable === false: log('rebuild_unavailable'); 不升级（正常停止）
  asmRoute = 'rebuild'; noImprove = 0; asmEscalatedAt = round
```

- `ASM_PATCH_STALL` = `args.asm_patch_stall`，默认等于 `max_no_improve`（2），并截断到不超过 `max_no_improve`（更大的值永远不会触发）。
- budget 已用完时不升级（无 rebuild 轮可跑，避免 `asm_route_final=rebuild` 误导）。
- 升级只发生一次，单向。
- 升级时 `noImprove` 清零，避免 patch 停滞恰好触发 `max_no_improve` 直接结束 run。
- rebuild 阶段使用 `ASM_ROUTE=auto`：harness 检测到声明层变化或 `.text` 增长时走 rebuild，否则仍走 patch，使 patch 期收益与结构性改动可组合。
- rebuild 阶段的停止条件沿用 lane 原逻辑（budget、`max_no_improve`、tech_lead stop）。

### 3.2 rebuild 可行性前提

- `asm_preprocess.sh` 使用 `--branch-policy auto`（symbolic CFG）。符号化分支在不插入指令时汇编结果与 K0 字节一致，因此不影响 patch 阶段；patch 约束由 `ASM_ROUTE=patch` + G1 静态门保证。
- 若 CFG 无法恢复而回退 `byte_stable`，Setup 返回 `asm_rebuild_capable=false`，lane 不会升级。

## 4. GEAK 侧改动

### 4.1 `kernel_lane.js`（约 45 行，仅 `ASM_MODE` 生效）

1. Role overlay（参照 `expertSkillsBlock`）：
   ```js
   const ASM_MODE = TARGET_LANGUAGE === 'asm' || TARGET_LANGUAGE === 'binary';
   const ASM_ROLE = { director: 'asm_reconstructor', benchmark_engineer: 'asm_benchmark',
     engineer: 'asm_engineer', deep_engineer: 'asm_engineer', verify_engineer: 'asm_verify',
     profile_engineer: 'asm_profile', tech_lead: 'asm_tech_lead', integrator: 'asm_integrator' };
   function asmBlock(role) { /* 非 ASM_MODE 返回 ''；否则追加 "Also Read roles/asm/<x>.md; it WINS" + ASM_ROUTE */ }
   ```
   挂到 `roleAgent()` 返回值与 Optimize 内联 engineer prompt（`readLine`）。
2. 升级 controller：`asmRoute`、`asmEscalatedAt`、`asmEscalate()`；挂在 noImprove 更新后与 tech_lead stop `break` 前。
3. `ASM_ROUTE`（`patch` 或 `auto`）注入 tech_lead plan_round、engineer、verify_engineer、integrator 输入。
4. 返回对象增加 `asm_route_final`、`asm_escalated_at_round`。

`kernel_workflow.js` 不改（`mode=optimize` 直接透传）。

### 4.2 新增 roles：`kernel_workflow/roles/asm/`

| 文件 | 叠加于 | 职责 |
|---|---|---|
| `asm_reconstructor.md` | director | Setup Step 0–4（见 §2）；返回 `baseline_frozen`、`asm_rebuild_capable`、`kernel_name`、`source_files=[kernel.s]`；Validate 阶段 formal 复测 |
| `asm_benchmark.md` | benchmark_engineer | COMMANDMENT 只指向 `asm_verify.sh`；A/A 基线；parse `GEAK_RESULT_*` |
| `asm_engineer.md` | engineer / deep_engineer | 只改 `kernel.s` / `window.s`；一次一个逻辑变换；按 `ASM_ROUTE` 约束；先 correctness 后 speed；返回 `build_route`、`resource_delta` |
| `asm_verify.md` | verify_engineer | 干净工作区 apply patch → `ASM_ROUTE=<route> asm_verify.sh --full-benchmark`；后端非 generated-persistent 或 correctness 失败即拒绝；上报 speedup / CV / CI 下界 |
| `asm_profile.md` | profile_engineer | 调 `asm_static_profile.py`，输出瓶颈分类与 hot window 锚点 |
| `asm_tech_lead.md` | tech_lead | patch 阶段只规划 patch 类方向；auto 阶段优先资源 / 结构类方向，rebuild 方向给 2–4 个单旋钮变体 |
| `asm_integrator.md` | integrator | 合并多个 `kernel.s` diff 后重建并重新等价验证 |

### 4.3 迁移的 harness：`kernel_workflow/asm/`

```text
kernel_workflow/asm/
  backend/
    co2s/ regen/ realcap/ diffverify/(import-only)
    geak_asm_preprocess.py geak_asm_harness.py
    hotwindow.py resource_model.py gpu_lock.py
    asm_static_profile.py            # 新增
  scripts/
    asm_preprocess.sh asm_verify.sh  # asm_verify.sh 增加：无 capture 即失败
  knowledge/
    asm_optimizer_hints.md asm_optimization.md asm_optimization_techniques.md asm_diagnostics.md isa/
    rebuild_asm_skill.md             # 来自 skills/asm/rebuild-asm/SKILL.md
```

### 4.4 kerncap：`GEAK/perf_knowledge/expert_skills/kerncap`

- 从 `PerfSkills-avo/asm-workflow/perf_knowledge/expert_skills/kerncap` 原样迁入完整 pip 包（C++ 源码、vendor、Python 包、`share/pair_harness` 模板、templates、tests、docs、skill）。
- 迁入设计文档：`AVO_CAPTURE_SPECIFIC_HSACO_PAIR_HARNESS_DESIGN.md`、`AVO_ASM_CORRECTNESS_PERF_BACKEND_DESIGN.md` → `perf_knowledge/expert_skills/kerncap/docs/`。
- 删除预编译 `kerncap/bin/kerncap-replay*`（由 CMake 构建）；`pyproject.toml` 去掉 `extend = "../ruff.toml"`，安装时 `SETUPTOOLS_SCM_PRETEND_VERSION=0.1.0`。
- `perf_knowledge/expert_skills/kerncap/ensure_kerncap.sh`：依赖检查（hipcc / cmake / ROCm / rocprofiler-sdk）→ 必要时 `pip install perf_knowledge/expert_skills/kerncap` → 自检（`kerncap --version`、`import kerncap.pair_harness`、`libkerncap.so` 与 `kerncap-replay` 存在、`kerncap generate-pair-harness --help`）→ `KERNCAP_READY=1|0`。
- **硬门槛**：ir / asm / binary 的 Setup 第 0 步必须拿到 `KERNCAP_READY=1`，否则中止。

### 4.5 静态分析：`asm_static_profile.py`

不依赖 GPU / profiler，输入 `kernel.s`（+ `meta.json`），输出 JSON 与 `GEAK_*=` 行：

- 指令分类统计：VMEM / SMEM / LDS / VALU / MFMA / SALU / waitcnt / nop / branch。
- 循环识别（反向分支 + 符号标签）→ 最内层循环体的指令构成、waitcnt 密度、MFMA 间隔。
- `resource_model.analyze_resources` 的 VGPR / SGPR / LDS 与 gfx942 occupancy 上限。
- 粗分类：`memory | latency | compute | lds | occupancy`（`GEAK_BOTTLENECK_FAMILY=`）。
- hot window 锚点：最内层热循环首尾（`GEAK_PROFILE_WINDOW_BEGIN/END=`）。

配合已有静态工具：`co2s inspect`（KD / metadata）、`co2s verify`（round-trip）、`co2s/branch_policy`（CFG）、harness G1 静态门。

## 5. 运行方式

```bash
node interface/runtime/engine/run_workflow.mjs kernel_workflow/kernel_workflow.js --args '{
  "mode": "optimize", "target_language": "binary",
  "kernel_path": "<task_dir with .co + capture/>",
  "gpu_ids": "0", "budget": 4, "min_improve": 0.003, "asm_patch_stall": 2
}'
```

`min_improve` 需调低（默认 2% 对 asm 微收益过高）。

## 6. 测试计划

用 AsmEvo kit 中的 Triton 用例（`/home/liuji/asmevo_node_kit/asmevo_seeds/avo-asm-seeds/`）：

| 用例 | 来源 | capture |
|---|---|---|
| `_gemm_a16_w16_kernel`（主） | Triton GEMM | 151 MB |
| `fused_moe_kernel_gptq_awq`（可选） | vLLM/SGLang Triton MoE | 1.2 GB |

1. **T1 kerncap**：`ensure_kerncap.sh` → `KERNCAP_READY=1`；`pytest perf_knowledge/expert_skills/kerncap/tests/unit`（至少 `test_pair_harness.py`）。
2. **T2 harness 冒烟（无 LLM）**：未修改 `kernel.s` 在 `ASM_ROUTE=patch` 与 `ASM_ROUTE=rebuild` 下均 correctness 通过、formal A/A CI 包含 1.0。
3. **T3 静态分析**：`asm_static_profile.py` 在用例上输出合法 JSON 与锚点。
4. **T4 negative**：人为破坏一条指令 → correctness 失败；删除 capture → Setup 中止；伪造 `KERNCAP_READY=0` → Setup 中止。
5. **T5 lane 单测**：`ASM_MODE` 关闭时 prompt 与原版一致；patch 停滞 / tech_lead stop 均触发一次升级；`asm_rebuild_capable=false` 时不升级。
6. **T6 端到端 binary**：`target_language=binary`，小 budget。
7. **T7 端到端 asm**：用 T2 恢复出的 `kernel.s` 作为输入，`target_language=asm`。
8. **T8 回归**：一个已有 triton 任务在 `kernel_lane.js` 改动后行为不变。

## 7. 已知差异与风险

- **commit 门不同**：AsmEvo 对当前最优 K\* 做 paired CI 下界判定；GEAK 用相对 K0 的 verified speedup 超过 `cumulative × (1+min_improve)`。第一阶段接受，后续可让 verify 对 `current_best` 做 paired。
- **module-slot bias**：设计文档实测 raw 双 module 有约 1% 系统偏置；必须使用 reciprocal role-swap 协议，T2 验证 A/A CI 含 1.0。
- **权限**：PerfSkills-avo 部分文件为 root 700，迁移与执行需在容器内以 root 进行。
- **integrator 冲突**：多个 `kernel.s` diff 合并可能冲突，需重建 + 重新等价验证。
