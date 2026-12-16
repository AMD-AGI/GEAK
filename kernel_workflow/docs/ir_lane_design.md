# GEAK IR 优化接入设计（kernel lane 复用版）

- 分支：`geak_ir_asm_binary`
- 状态：设计稿，待确认
- 前置：`kernel_workflow/docs/asm_binary_lane_design.md`（ASM/binary 第一阶段，已完成，见 `asm_binary_dev_log.md`）
- 参考：`PerfSkills-avo/ir-workflow`（与 `multilevel-avo-dev` checkout 一致）、`skills/ir/`、AsmEvo 论文（8252_AsmEvo_Agentic_Assembly_L）

## 1. 目标与非目标

**目标**

1. 新增 `target_language=ir`：编辑对象是 kernel 的 **IR 文本**（Triton 为 `kernel.ttgir`，HIP 为 `kernel.ll`），比 asm 高一层；由编译器重新 lowering 出 `.co`，KD / 资源声明由后端重新生成。
2. 优化 loop **完全复用 GEAK kernel lane**，与 ASM/binary 相同的接入方式：按语言叠加 role（overlay）+ 迁移最小 harness。
3. 与 ASM/binary 保持同一套约束：**输入只用 kerncap 构建**，**测试只走 generated-persistent harness**，fail closed；kerncap 安装成功是硬门槛。
4. **最大化复用已迁移的 ASM 资产**：`kernel_workflow/asm/backend`（co2s toolchain、realcap、generated-persistent session、gpu_lock）、`perf_knowledge/expert_skills/kerncap`、`ensure_kerncap.sh`、`asm_static_profile.py`。
5. 第一阶段以 **Triton TTGIR** 为主路径；HIP LLVM-IR 作为同一框架下的第二阶段（原因见 §7）。

**非目标（明确不迁移）**

- `triton_source` 与 `diff`（diffverify）两种 oracle 的运行时使用：代码随文件保留，但入口脚本 fail closed 禁用。
- AVO 编排相关：`run_avo_ir.sh`、`config/`、`ir_formal_retest.sh`、`ir_screening_evaluate.sh`、`IR_SEED_WORKSPACE` lineage 种子、multilevel（source → IR → asm 下沉）。
- `ir_finalize.sh` 输出包（由 GEAK Report / Validate 的 `final_patch.diff` + 重建 `.co` 替代）。
- `semantic_rewrite.py`（HIP fdiv 专用重写器）、`examples/`（vecadd 例子依赖已禁用的 oracle）。
- metrix / linex / rocprofv3 profiling（沿用 ASM 的静态分析策略）。
- IR 与 asm 之间的自动升级 / 下沉（与 patch→rebuild 升级不同，不在本阶段范围内）。

## 2. 核心逻辑

IR 与 ASM/binary 的差异只在 Setup（如何得到可编辑 IR + 冻结 K0）和 BUILD（重新 lowering）；验证与优化 loop 完全相同。

```text
                    ┌──────────────────────── Setup（director + ir_lowerer）────────────────────────┐
 Step 0  ensure_kerncap.sh ──KERNCAP_READY=1?──否──▶ 中止（baseline_frozen=false）
 Step 1  Triton: module.warmup() ──JIT 一次──▶ kernel.ir(=TTGIR) + ref.ir + ref.co + ref.s + meta.json
         HIP:    .hip ──amdclang -emit-llvm──▶ kernel.ll ──llc + ld.lld──▶ ref.co        （第二阶段）
 Step 2  绑定 kerncap capture：
           existing 模式：校验已有 capture 完整
           kerncap  模式：用 workload 命令 + 隔离的 TRITON_CACHE_DIR 现抓一次
 Step 3  特化对齐（specialization alignment，IR 独有）：
           semantic_sha(ref.co) == semantic_sha(capture/kernel.hsaco) ?
             是 → aligned
             否 → 从 Triton cache 中找与 capture 完全相同的可执行体，用它的 TTGIR / HSACO / options
                  重写 kernel.ir、ref.ir、ref.co（realigned）
             仍不一致 → 中止（oracle_capture_mismatch）
 Step 4  生成 generated-persistent harness（K0 = capture/kernel.hsaco），identity 未修改 IR 冒烟
 Step 5  git init（只跟踪 kernel.ir + kernel.src），返回 baseline_frozen=true
                    └─────────────────────────────────────────────────────────────────────────────────┘
                                                   │
 Benchmark：COMMANDMENT = ir_verify.sh {--build-only, --correctness, --benchmark, --full-benchmark, --formal}
                                                   │
 Optimize loop（GEAK kernel lane，不改结构）
   tech_lead plan_round ─▶ engineer 编辑 kernel.ir ─▶ BUILD（TTGIR 重新 lowering → candidate.s / .co）
   ─▶ G0 编译通过（Triton verifier / llc）─▶ G1 静态反馈（IR 改了但 ASM 没变 → 直接判无效，不上 GPU）
   ─▶ G2 capture 范围内等价（0xFF 输出填充）─▶ G3 paired screening
   ─▶ verify_engineer: formal paired（A/A 校准 + reciprocal ABBA + bootstrap CI）─▶ commit 门
                                                   │
 Report / Validate：final_patch.diff 应用到新的 kernel.ir，重新 lowering，对 K0 formal 复测，导出 optimized .co
```

### 2.1 为什么需要特化对齐

ASM/binary 的 K0 就是 capture 里的 `kernel.hsaco`，天然一致。IR 的 `ref.co` 是我们自己从源码 `warmup()` 编译出来的；如果 `warmup()` 用的 constexpr、`num_warps`、`num_stages` 与真实 workload 的启动不同，`ref.co` 与 capture 就是两个不同的 kernel，correctness 与 speedup 都失去意义。`capture_provider.py` 已实现：

- `code_object_semantic_sha256()`：只比较运行时相关的 ELF 内容（忽略 DWARF 等调试差异）。
- `align_triton_specialization()`：在 workload 的 Triton cache 中查找与 capture 语义一致的唯一可执行体，以它为基线；已编辑的工作区、无匹配或多义匹配都不改写，交给 harness 拒绝。
- `geak_ir_harness.py` 在每次 realcap 验证前再次比较 `ref.co` 与 capture，不一致输出 `GEAK_RESULT_INFRA_STATUS=oracle_capture_mismatch` 并失败。

### 2.2 输入：只用 kerncap

任务目录约定（`args.kernel_path`）：

```text
<kernel_path>/
  kernel.py                 # Triton：@triton.jit kernel + warmup()（只编译目标特化，返回 CompiledKernel）
  | kernel.hip              # HIP（第二阶段）
  capture/                  # 方式 A：已有 kerncap capture（可为符号链接）
  workload.json             # 方式 B：{"kernel": "<symbol>", "cmd": ["python3", "..."], "dispatch": -1}
  triton_cache/             # 可选：方式 A 下用于特化对齐的 Triton cache
```

- 方式 A（existing）：`ir_prepare_capture.sh WORK existing CAPTURE`。
- 方式 B（kerncap）：`ir_prepare_capture.sh WORK kerncap DEST KERNEL -- <cmd>`，自动使用隔离的 `TRITON_CACHE_DIR`，抓取后立即对齐特化。这是更强的路径，因为 TTGIR 与 capture 来自同一次编译。
- `make_case()` 不再需要（`triton_source` oracle 已禁用）；`warmup()` 必须存在。
- 无 capture、capture 不完整、或 capture 质量检查失败（`capture_quality`：例如关键输入全零导致 oracle 失效）→ Setup 中止。

### 2.3 测试：与 ASM 共用 generated-persistent

- `geak_ir_harness.py` 的 realcap 分支调用 `realcap.session.run_realcap_session`，与 ASM 共用同一套 generated-persistent 后端（D2D 内存恢复、0xFF 输出填充、reciprocal ABBA、A/A 校准、bootstrap CI）。
- 后端身份必须是 `generated-persistent`；`ir_verify.sh` 拒绝其他 `GEAK_PERF_BACKEND`。

## 3. 构建路线

IR 只有一条构建路线：**每次都完整重新 lowering**。

| 语言 | IR 层级 | lowering | 说明 |
|---|---|---|---|
| Triton | TTGIR（`ir_tier=ttgir`） | `triton_lower.compile_ttgir`：`triton.compile(IRSource)` → LLVM IR → AMDGCN → hsaco，复用捕获时的 `triton_options`（`num_warps`、`num_stages`、`waves_per_eu` 等） | `TRITON_ALWAYS_COMPILE=1`；手改的 TTGIR 必须通过 Triton verifier |
| HIP | LLVM IR（`ir_tier=llvm`） | `hip_lower.lower`：`llc -mtriple=amdgcn-amd-amdhsa -mcpu=<arch>` → `co2s.toolchain.assemble` + `link_shared` | 第二阶段 |

- KD、VGPR/SGPR、LDS 等声明由编译器生成，engineer 不手改资源声明；因此**没有 patch / rebuild 之分，也没有升级逻辑**。
- kernarg ABI 由 G1 / harness 检查：candidate 的 kernel symbol 与 kernarg segment size 必须与 K0 一致，否则 fail closed。

## 4. GEAK 侧改动

### 4.1 `kernel_lane.js`（约 15 行，仅 `IR_MODE` 生效）

把 ASM 的 overlay 推广为按语言选择 role 表，ASM 的升级 controller 保持不变（仍只在 `ASM_MODE` 下生效）：

```js
const IR_MODE = TARGET_LANGUAGE === 'ir';
const IR_ROLE = { director: 'ir_lowerer', benchmark_engineer: 'ir_benchmark',
  engineer: 'ir_engineer', deep_engineer: 'ir_engineer', verify_engineer: 'ir_verify',
  profile_engineer: 'ir_profile', tech_lead: 'ir_tech_lead', integrator: 'ir_integrator' };
function lowLevelBlock(role) {
  if (ASM_MODE) return asmBlock(role);              // 现有实现不动
  if (!IR_MODE || !IR_ROLE[role]) return '';
  return `\n\n## IR mode (TARGET_LANGUAGE=ir)\n` +
    `Also Read ${WORKFLOW_DIR}/roles/ir/${IR_ROLE[role]}.md and follow it; where it conflicts with the ` +
    `role file above, it WINS.` +
    (role === 'director' && IR_CAPTURE_DIR ? ` CAPTURE_DIR=${IR_CAPTURE_DIR}.` : '');
}
```

- 两个挂接点（`roleAgent()` 与内联 engineer prompt）把 `asmBlock(...)` 换成 `lowLevelBlock(...)`。
- `capture_dir` 参数与 ASM 共用（`ASM_CAPTURE_DIR` 改名为 `LOWLEVEL_CAPTURE_DIR` 或直接复用）。
- 返回对象在 `IR_MODE` 下增加 `ir_lang`（由 Setup 返回的 `ir_lang` 透传，`triton|hip`）。
- 非 `asm|binary|ir` 语言：prompt 与控制流字节级不变（由测试保证）。
- `kernel_workflow.js` 不改。

### 4.2 新增 roles：`kernel_workflow/roles/ir/`

| 文件 | 叠加于 | 职责 |
|---|---|---|
| `ir_lowerer.md` | director | Setup Step 0–5（§2）；返回 `baseline_frozen`、`ir_lang`、`kernel_name`、`source_files=[kernel.ir]`、`specialization_status`（aligned / realigned）；Validate：`final_patch.diff` → 新 `kernel.ir` → `ir_verify.sh --formal`，并 `--build-only` 导出 `optimized/<kernel>.co` |
| `ir_benchmark.md` | benchmark_engineer | COMMANDMENT 只指向 `ir_verify.sh`；未修改 IR 的 A/A 基线 |
| `ir_engineer.md` | engineer / deep_engineer | 只改 `kernel.ir`；一次一个逻辑变换；先 correctness；每个非平凡编辑写出预期的 lowering 变化（`v_mfma`、`ds_read`、`s_barrier`、VGPR、spill…），读 `ir_static_feedback.json` 判断是否真的改变了机器码 |
| `ir_verify.md` | verify_engineer | 干净工作区 apply patch → 重新 lowering → `ir_verify.sh --formal`；后端非 generated-persistent、`oracle_capture_mismatch`、correctness 失败都拒绝 |
| `ir_profile.md` | profile_engineer | `ir_probe`（TTGIR / LLVM / AMDGCN 静态指标）+ 复用 `asm_static_profile.py` 分析 `ref.s` / `candidate.s` |
| `ir_tech_lead.md` | tech_lead | 方向分类：Triton —— 去掉 `convert_layout` 往返、`num_warps` / `num_stages`、MFMA 布局、`local_alloc`（LDS 字节）、global / local prefetch 与调度；HIP —— fast-math / 强度削减、显式向量化、`!llvm.loop` 元数据、LDS staging |
| `ir_integrator.md` | integrator | 合并多个 `kernel.ir` diff（TTGIR 冲突概率高），重新 lowering + 等价验证 |

内容从 `ir-workflow/roles/ir_*_addendum.md` 精简改写：去掉 `triton_source` / `diff` oracle、`IR_SEED_WORKSPACE`、AVO formal 编排相关段落，路径改为 GEAK。

### 4.3 迁移的 harness：`kernel_workflow/ir/`

```text
kernel_workflow/ir/
  backend/
    geak_ir_preprocess.py geak_ir_harness.py capture_provider.py
    ir2co/{__init__,triton_lower,hip_lower}.py
    ir_probe.py ir_static_feedback.py
    tests/  test_capture_provider.py test_relower_options.py test_ir_probe.py test_build_route.py（按需适配）
  scripts/
    ir_preprocess.sh       # PYTHONPATH = ir/backend + asm/backend；kerncap venv
    ir_prepare_capture.sh  # KERNCAP 指向 perf_knowledge/expert_skills/kerncap
    ir_verify.sh           # 仿照 asm_verify.sh：--build-only/--correctness/--benchmark/--full-benchmark/--formal
                           # 无 capture 即失败；只允许 generated-persistent；禁止 triton_source / diff oracle
  knowledge/
    ir_diagnostics.md ir_optimization.md ir_foundations.md ir_static_feedback_playbook.md
    ir_anti_patterns.yaml
    ir_skill.md            # 来自 skills/ir/SKILL.md
    layout_pipeline_scheduling.md gfx942_gfx950_gates.md   # 来自 skills/ir/docs/
```

- `ir_oracle_selection.md` 不迁移原文，只在 `ir_lowerer.md` 中保留"仅 kerncap"一句话规则。
- 依赖方向：`ir/` → `asm/backend`（`co2s.toolchain`、`realcap`、`geak_asm_harness` 的 formal 基础设施、`gpu_lock`）→ `perf_knowledge/expert_skills/kerncap`。不复制 asm 代码。
- `geak_ir_harness.py` 顶层 `from diffverify import runner` 已由 `asm/backend/diffverify` 满足（import-only）。

### 4.4 kerncap

无新增：沿用 `perf_knowledge/expert_skills/kerncap` + `ensure_kerncap.sh`（`KERNCAP_READY=1` 硬门槛）。`ir_prepare_capture.sh` 的 kerncap 模式使用同一个私有 venv。

### 4.5 静态分析

- `ir_probe.py`：`parse_ttgir`（layout、`convert_layout`、`local_alloc`、dot / MFMA）、`parse_llvm`、`parse_amdgcn`、`combine_vectors`。
- `ir_static_feedback.py`：对比 `kernel.ir` / `candidate.s` 与参考快照，输出 IR diff、lowered ASM diff、资源变化与已知风险模式；**IR 变化但 lowered ASM 不变 → 判无效，不进入 GPU 验证**（节省 formal 时间）。
- `asm_static_profile.py`（已有）：对 `ref.s` / `candidate.s` 做指令分类、热循环与 occupancy 分析。

## 5. 运行方式

```bash
node interface/runtime/engine/run_workflow.mjs kernel_workflow/kernel_workflow.js --args '{
  "mode": "optimize", "target_language": "ir",
  "kernel_path": "<task_dir with kernel.py + capture/ | workload.json>",
  "gpu_ids": "0", "budget": 8, "min_improve": 0.003
}'
```

## 6. 测试计划

Triton 用例（AsmEvo kit，只读，capture 只建符号链接）：

| 用例 | 说明 |
|---|---|
| `_gemm_a16_w16_kernel`（主） | kit 中带 Triton 源码与 `reproducer.py`（含捕获的 constexpr 与启动参数） |
| `fused_moe_kernel_gptq_awq`（可选） | `capture_provider` 已有该 kernel 的 capture 质量钩子 |

任务准备：基于 capture 中的 Triton 源码与 `reproducer.py` 写 `kernel.py`（`warmup()` 只编译 capture 的那个特化）。若 `ref.co` 与 capture 语义不一致，用 `reproducer.py` 在隔离的 `TRITON_CACHE_DIR` 下跑一次生成 Triton cache，再走特化对齐。

1. **T1 门禁复用**：`ensure_kerncap.sh` → `KERNCAP_READY=1`；IR backend 单测通过。
2. **T2 identity**：未修改的 `kernel.ir` 重新 lowering 后 correctness 通过、formal A/A CI 包含 1.0；记录 `specialization_status`。
3. **T3 静态**：`ir_probe` 输出合法；对 TTGIR 做一个不改变机器码的编辑（如 SSA 重命名），`ir_static_feedback` 判为无效。
4. **T4 negative**：故意使用错误特化（改 `num_warps`）→ `oracle_capture_mismatch`；语法错误的 TTGIR → 构建失败；删掉输出 store → correctness 失败；去掉 capture → Setup 中止。
5. **T5 lane 单测**：扩展 `test_asm_lane.js`（或新增 `test_ir_lane.js`）：`ir` 得到 `roles/ir/` overlay、没有 `ASM_ROUTE`、不触发升级；`asm|binary` 行为不变；其他语言 prompt 字节级不变。
6. **T6 端到端 IR**：`target_language=ir`，`_gemm_a16_w16_kernel`，budget 4–8。
7. **T7 回归**：`test_asm_lane.js` 全部通过；ASM T2 冒烟一次。
8. **T8 回归**：非 low-level 任务（`examples/tasks/knn`）Setup / Benchmark 行为不变。

## 7. 已知差异与风险

- **特化对齐失败**：容器内 Triton 版本或编译环境与捕获时不同，会导致重新编译出的 hsaco 与 capture 不一致，即使 IR 未修改。缓解：优先用方式 B（同一环境现抓）；方式 A 失败时 fail closed，不降级。
- **未修改 IR 的重新 lowering 不一定逐字节等于 K0**：`IRSource` 重新编译可能产生调度或调试信息差异。T2 必须验证 A/A CI 包含 1.0；若有系统偏差，基线需改为"未修改 IR 的重新 lowering 结果"并在设计中记录。
- **HIP 第二阶段的难点**：capture 中的 HSACO 来自应用自己的编译选项；我们用 amdclang 重新生成的 `.ll` 若选项不同，语义 hash 必然不一致。需要应用提供同选项下的 `.ll`（如 `-save-temps`）或编译命令；同一个对齐 / 校验门禁直接复用。
- **Triton 规范化**：部分 TTGIR 编辑会被后续 pass 规范化掉；由 `ir_static_feedback` 的"ASM 未变即无效"门禁兜底。
- **commit 门差异**：与 ASM 相同（相对 K0 的 verified speedup + `min_improve`），IR 收益同样常在 1% 以内，`min_improve` 需调低。
- **integrator**：多个 TTGIR diff 合并冲突概率高于 `kernel.s`，必要时只取单个最佳候选。

## 8. 实施顺序

1. 迁移 `kernel_workflow/ir/` 最小 backend + 脚本（复用 `asm/backend` 与 `perf_knowledge/expert_skills/kerncap`），IR 单测通过。
2. 准备 `_gemm_a16_w16_kernel` 的 IR 任务目录，跑通特化对齐 + T2 identity + T3 + T4（不经过 LLM）。
3. 写 `roles/ir/*.md`。
4. `kernel_lane.js` 推广 overlay（§4.1）+ T5。
5. T6 端到端，T7 / T8 回归，更新开发日志并提交。
