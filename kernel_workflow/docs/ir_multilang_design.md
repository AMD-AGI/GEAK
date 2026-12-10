# GEAK IR 多语言支持设计（Triton / Gluon / HIP / FlyDSL）

- 分支：`geak_ir_asm_binary`
- 状态：设计稿
- 前置：`ir_lane_design.md`（IR 第一阶段：Triton TTGIR，已完成，见 `ir_dev_log.md`）、`asm_binary_lane_design.md`
- 上游参考：`/home/liuji/ml_avo_multilang/PerfSkills-avo` 分支 `feat/multilevel-multilang` @ `35193b4`（相对基线 `5304212` 40 个提交，只读）

## 1. 目标与非目标

**目标**

1. `target_language=ir` 支持四种语言的 IR 层优化：

   | `ir_lang` | 源码 | 可编辑 IR（`kernel.ir`） | `meta.lang` / `ir_tier` |
   |---|---|---|---|
   | `triton` | `@triton.jit` `.py` + `warmup()` | TTGIR | `triton` / `ttgir`（第一阶段已完成） |
   | `gluon` | `@gluon.jit` `.py` + `warmup()` | TTGIR（显式布局产生） | `triton` / `ttgir`，`source_lang=gluon` |
   | `hip` | GEAK torch-extension 任务中的 `.cu/.hip` | 整个 TU 的 device LLVM IR（`.ll`） | `hip` / `llvm` |
   | `flydsl` | FlyDSL `.py`（`@flyc.kernel/@flyc.jit`）+ `warmup(case)` | `gpu-module-to-binary` 之前的 LLVM-dialect MLIR | `flydsl` / `llvm_mlir` |

2. 保持第一阶段的全部约束：优化 loop 仍用 GEAK kernel lane；输入只用 kerncap 构建；测试只走 generated-persistent；kerncap 安装成功是硬门槛；fail closed。
3. **基线忠实性是第一原则**：每种语言都必须证明"未修改的 IR 重新构建 == capture 实际 dispatch 的二进制"，否则不允许优化。
4. 同步上游对 IR / ASM harness 正确性有影响的更新（§6）。
5. `kernel_lane.js` / `kernel_workflow.js` 尽量不改：语言差异全部收敛在 IR 后端 + `roles/ir/` 文档中。

**非目标**

- multilevel 引擎（`multilevel_avo/`：planner、policy、lineage、binary set 导出 / 部署、`LanguageAdapter` 注册表本身）。
- Source 层优化契约与 Gluon / FlyDSL 编写技能（`gluon_authoring`、`flydsl_decode_op_authoring` 等大型 knowledge）。只迁移 IR 层需要的语言说明。
- binary set deploy（`deploy/`、`hip_fatbin_swap`、sitecustomize hook）。
- ASM lane 的 HIP `compiler_asm` 输入路线（ASM lane 仍从 `.co` 反汇编；多 kernel 的 HIP code object 不在本阶段的 ASM 范围内）。
- metrix / linex / rocprof。

## 2. 输入契约：GEAK 任务目录 + capture 规格

第一阶段要求 `kernel.py` + `capture/`。多语言改为**以 GEAK 任务目录为主**（与 GEAK 其他语言的 `kernel_path` 一致）：

```text
<kernel_path>/                       # GEAK task dir
  config.yaml                        # source_file_path / task_type / compile_command ...
  <source_file_path[0]>              # Triton/Gluon/FlyDSL .py 带 warmup()；HIP .cu
  ir_capture.json                    # 方式 B（推荐）：如何现抓 capture
  capture/                           # 方式 A：已有 kerncap capture
  triton_cache/                      # 可选（Triton/Gluon 方式 A 的特化对齐）
```

`ir_capture.json`（字段与 multilevel `capture_provider` 对齐，便于直接复用其 kerncap driver）：

```json
{"ir_lang": "hip", "kernel_name": "wvSplitK_hf_", "case": "c2", "dispatch_index": 0,
 "application_command": ["python3", "<GEAK>/kernel_workflow/ir/drivers/hip_task_driver.py",
                         "{case}", "{kernel_path}", "{task_dir}", "{task_source}"],
 "timeout_s": 900, "env": {"PYTHONPATH": "/path/flydsl022:"}}
```

- 占位符：`{case} {kernel_path} {task_dir} {task_source} {work}`。
- `env` 只作用于本任务的子进程（FlyDSL 私有安装等），不改共享 venv。
- 第一阶段的 `kernel.py` + `capture/` / `workload.json` 布局继续可用（向后兼容）。

**语言判定**（优先级从高到低）：`args.ir_lang` → `ir_capture.json.ir_lang` → `config.yaml.task_type`（`hip2hip`→hip，`flydsl2flydsl`→flydsl，`triton2triton`→triton）→ 源码特征（`.cu/.hip`→hip；`.py` 中 import `triton.experimental.gluon` 且热 kernel 是 `@gluon.jit`→gluon；import `flydsl`→flydsl；否则 triton）。判定结果写入 `meta.lang` / `meta.source_lang`，由 Setup 返回 `ir_lang`。

## 3. 每种语言的 Setup / 构建 / 对齐

```text
Step 0  ensure_kerncap.sh → KERNCAP_READY=1                                  （不变）
Step 1  语言判定 + 生成 kernel.ir / ref.ir / ref.co / ref.s / meta.json       （按语言分派）
Step 2  capture：existing 或 ir_capture.json 现抓                             （复用 ir_prepare_capture）
Step 3  基线对齐：triton/gluon → semantic sha + Triton cache rebase
                 hip/flydsl   → ISA 段相等（.text/.rodata/.note）后用 capture 替换 ref.co
        仍不一致 → oracle_capture_mismatch，中止
Step 4  重建忠实性：未修改的 kernel.ir 重新构建必须与 ref.co ISA 相同，否则 rebuild_not_faithful，中止
Step 5  generated-persistent harness，git 只跟踪 kernel.ir / kernel.src，baseline_frozen=true
```

| 语言 | Step 1（lower） | 重建（`ir2co`） | Step 3 对齐 | 特殊点 |
|---|---|---|---|---|
| Triton | `warmup()` → `CompiledKernel`，记录全部 post-TTGIR 选项（`num_warps/num_stages/waves_per_eu/matrix_instr_nonkdim/kpack` + **`schedule_hint/enable_fp_fusion/allow_flush_denorm/num_ctas/launch_cooperative_grid`**） | `triton_lower`：`IRSource` 重新编译，回放上述选项 | semantic sha；不一致则从 Triton cache rebase | 动态 LDS guard（第一阶段已有） |
| Gluon | 同 Triton（`--lang gluon` → `meta.lang=triton`，`source_lang=gluon`）；launcher 对象需提供转发到 `GluonJITFunction.warmup` 的 `warmup` | 同 Triton | 同 Triton | `num_stages` 对 Gluon 无效；禁止 BlockPingpong |
| HIP | `hip_task_build`：把任务复制到按源码 digest 命名的缓存目录，运行任务自己的 `compile_command`，从 `build.ninja` 取 device 编译命令，加 `--offload-device-only -emit-llvm -S -Xclang -emit-llvm-uselists` 生成整个 TU 的 `.ll` | `hip_lower`：`llc` → `llvm-mc` + `ld.lld`；`uselistorder` 失败时降级删除 | `hip_isa_equal(ref.co, capture)` → 用 capture 替换 ref.co（`realigned`）；用 `dispatch.json.mangled_name` 重新绑定 `meta.kernel`；写 `meta.kernel_ir_lines` | 整个 TU 很大（MB 级、上百个 kernel）；只有捕获的 kernel 被测量；capture driver 必须用同一个缓存副本（`__FILE__` 字符串一致） |
| FlyDSL | `FLYDSL_DUMP_IR=1` 运行 `warmup()`，取 `*_reconcile_unrealized_casts.mlir`（可编辑）+ `*_gpu_module_to_binary.mlir` 中嵌入的 code object（ref.co），记录 `gpu-module-to-binary` fragment 和 LLVM 选项 | `flydsl_lower`：FlyDSL 自带的 MLIR `PassManager` 跑记录的 fragment（ROCm `llc` 不能解析 FlyDSL 的 LLVM IR） | 同 HIP（ISA 段相等） | 需要 `flydsl>=0.2`（私有 PYTHONPATH）；kernel 名为 `<kernel>_<n>`，按前缀匹配；host 开销主导，IR 层只看到 GPU 时间 |

### 3.1 HIP 大 TU 的处理

- `meta.kernel_ir_lines = [define 行, 结束行]` 指出被捕获 kernel 的函数范围。roles 要求只编辑该函数及其调用的 helper。
- `ir_static_feedback` 的 ISA diff 必须限定在被捕获 kernel 的符号范围内，否则其他 kernel 的变化会污染"IR 变了但 ASM 没变"的判断。上游 `ir_static_feedback.py` 没有这项处理，由 GEAK 侧补：IR diff 按 `kernel_ir_lines`，ISA diff 按 `meta.kernel` 符号截取。
- `uselistorder` 只固定寄存器分配的平局顺序：编辑的函数可以删除其 `uselistorder` 行；`hip_lower` 失败时会降级删除全部 `uselistorder`。降级后的未修改构建不再逐字节一致，因此 Step 4 必须在不降级的情况下通过。
- HIP 任务缓存（`ML_HIP_TASK_CACHE`）放在 GEAK 运行目录下，不与其他 agent 共享。

### 3.2 动态 / 静态 LDS

- Triton / Gluon：LDS 是动态的，沿用第一阶段的 `_check_dynamic_lds`（`metadata.shared` 不得超过 capture 的 `group_segment_size`）。
- HIP / FlyDSL：LDS 写在 KD 中（`group_segment_fixed_size`），replay 按 KD 分配。开发时需确认 FlyDSL 是否使用动态 LDS；若使用，就把同样的 guard 扩展到 FlyDSL。

## 4. GEAK 侧改动

### 4.1 `kernel_workflow/ir/`（主要改动）

- **backend 升级到上游 `35193b4`**：`geak_ir_preprocess.py`（`prepare_hip` / `prepare_flydsl` / gluon / `relower_extra_options`）、`capture_provider.py`（`align_hip_code_object`、`hip_isa_equal`、`_function_line_span`、硬链接）、`geak_ir_harness.py`（flydsl 分派、HIP/FlyDSL ISA 等价、`_rebuild_fidelity_error`）、新增 `hip_task_build.py`、`ir2co/flydsl_lower.py`，以及 `ir2co/hip_lower.py`（`uselistorder` + asm sidecar）、`ir2co/triton_lower.py`（launch sidecar）。
  GEAK 第一阶段的本地增量必须保留并合并：`kernarg_abi` / `abi_mismatch`、`_check_dynamic_lds`、仅 kerncap 的 fail-closed 入口。
- **测试**：移植 `test_hip_task_build.py`、`test_flydsl_route.py`（及 fixtures）、`test_relower_extra.py`，以及 `test_capture_provider.py` 的更新。
- **脚本**：
  - `ir_preprocess.sh`：去掉 "phase 1 supports Triton only"，实现 §2 的语言判定与 `config.yaml` / `ir_capture.json`，按语言传 `--lang` / `--task-dir` / `--task-source` / `--kernel`；在 Step 3 按语言调用对应的对齐函数；Step 4 做未修改重建的忠实性检查；输出 `GEAK_IR_LANG`、`GEAK_IR_SOURCE_LANG`、`GEAK_IR_KERNEL`（HIP 为 mangled 名）。
  - `ir_prepare_capture.sh`：`--language` 按语言传入；支持 `ir_capture.json.env`。
  - `ir_verify.sh`：不变（语言由 meta 决定）；FlyDSL 需要的 `PYTHONPATH` 从 `meta.runtime_env` 或 `ir_capture.json.env` 注入。
- **capture driver**：`kernel_workflow/ir/drivers/{hip_task_driver,flydsl_task_driver,gemm_a16w16_driver}.py`。从上游复制，改为 import GEAK 的 `ir/backend`；只保留通用 driver，不复制 `fused_moe` 等专用 driver（除非测试需要）。

### 4.2 roles 与 knowledge

- `roles/ir/*.md` 增加"语言差异"小节（不新增 role 文件）：
  - `ir_lowerer`：语言判定、`ir_capture.json`、每种语言的对齐状态（`aligned` / `realigned`）、`rebuild_not_faithful` 的处理。
  - `ir_engineer`：HIP 只改 `kernel_ir_lines` 范围内的函数、`uselistorder` 规则；Gluon 按 TTGIR 编辑；FlyDSL 改 LLVM-dialect 操作（`llvm.*`、`rocdl.*`、`llvm.intr.*`），不能用 ROCm 的 `opt` / `llc` 验证。
  - `ir_tech_lead`：按语言给出 lever 列表。HIP：fast-math、显式向量化、`!llvm.loop` 元数据、LDS staging、`amdgpu-waves-per-eu` 等函数属性。FlyDSL：buffer / MFMA 内建函数、循环结构、向量化访存。Triton / Gluon：沿用第一阶段。
  - `ir_profile`：HIP / FlyDSL 的 `.s` 来源（HIP 为编译器输出的 `.s`，FlyDSL 为 ISA 序列化），`asm_static_profile.py` 的 kernel 标签处理。
- knowledge：`kernel_workflow/ir/knowledge/languages/{gluon,flydsl}_multilevel_notes.md`（来自上游 `kernel_knowledge/languages/*/multilevel_notes.md`）、HIP IR 说明（来自 `ir_engineer_addendum.md` 新增的语言段落）。大型编写技能不迁移。

### 4.3 `kernel_lane.js`

原则上不改：`IR_MODE`、`IR_ROLE`、`lowLevelBlock` 已经对所有 `ir` 生效，语言由 Setup 返回。唯一可选的改动是：如果 `args.ir_lang` 存在，在 director prompt 中带上 `IR_LANG=<x>`（1 行，仅 `IR_MODE` 生效），并补充对应的 lane 测试。

## 5. 运行方式

```bash
node interface/runtime/engine/run_workflow.mjs kernel_workflow/kernel_workflow.js --args '{
  "mode":"optimize","target_language":"ir","kernel_path":"<GEAK task dir with ir_capture.json>",
  "gpu_ids":"0","budget":6,"min_improve":0.003}'
```

## 6. 需要同步的上游更新（`5304212..35193b4`）

| 上游提交 | 内容 | GEAK 落点 | 优先级 |
|---|---|---|---|
| `7d1f19f` | paired formal：低于容忍度的 slot-bias 漂移按 d/2 计入 margin（曾让一次 A/A 以 1.0014x 被接受） | `asm/backend/geak_asm_harness.py` + `tests/test_realcap_paired.py`（ASM 与 IR 共用） | 高 |
| `0d91d62` | ASM harness：`ref.co` 的 `.text` 与 capture `kernel.hsaco` 不同 → `rebuild_not_faithful` 拒绝测量 | `asm/backend/geak_asm_harness.py`（+ 测试） | 高 |
| `d90ead2` | Triton IR 重建回放 post-TTGIR 选项；未修改重建 ISA 不一致 → `rebuild_not_faithful` | `ir/backend`（preprocess / capture_provider / harness）+ `test_relower_extra.py` | 高 |
| `58bd0d7`、`922452f`、`a19f53e`、`538ca5b`、`b223679`、`fa7cad9`（HIP 部分）、`c32ea14`（triton sidecar 部分） | HIP / FlyDSL / Gluon IR 路线 | `ir/backend`、`ir/drivers` | 本设计主体 |
| `377a8bb` / `41651db` | capture 硬链接代替复制 | `perf_knowledge/expert_skills/kerncap/kerncap/pair_harness.py` + `share/` 副本，`ir/backend/capture_provider.py` | 中 |
| `29794ce` | hotwindow 接受编译器注释的 kernel 标签 | `asm/backend/hotwindow.py`；同时修正 `asm_static_profile.py` 的 kernel 标签解析，移除 role 中的绕行说明 | 低 |

不同步：`9a47340`（Linex trace 清理）、binary set / deploy / engine / policy / planner / lineage、Gluon / FlyDSL 编写技能与 Source 层 seeds、configs。

同步规则：逐个提交对照 diff 移植（不整文件覆盖），保留 GEAK 本地增量；`perf_knowledge/expert_skills/kerncap` 改动后重新安装（非 editable 安装，`share/` 副本要同时更新）并重跑 `ensure_kerncap.sh`。

## 7. 测试计划

测试任务（只读来源 `/home/liuji/ml_avo_multilang/kernels/`，复制到 `ir_test_tasks/` 时排除 `build/`，capture 现抓到 `ir_test_runs/`）：

| 语言 | 主用例 | 可选 |
|---|---|---|
| Triton | 第一阶段 `_gemm_a16_w16_kernel`（回归） | `fused_moe_kernel` c2（`schedule_hint`，验证 `d90ead2`） |
| Gluon | `_gemm_a16_w16_kernel_gluon` c2（driver `gemm_a16w16_driver.py`） | `fused_moe_kernel_gluon` |
| HIP | `wvSplitK` c2（多 kernel TU，`wvSplitK_hf_`） | `paged_attention_large` |
| FlyDSL | `rmsnorm_kernel` m32n4096（flydsl 0.2.2：`/home/liuji/ml_avo_multilang/pydeps/flydsl022`） | `preshuffle_gemm_v2_kernel` m512 |

1. **S（同步）**：同步后 asm / ir backend 单测全过；`test_realcap_paired` 的 d/2 用例通过；ASM T2 identity（patch）与 IR 第一阶段 T2 identity 重新跑正式复测，A/A CI 包含 1.0（确认更严格的 margin 不影响 identity）。
2. **T1**：kerncap 门禁；新增单测（`hip_task_build`、`flydsl_route`、`relower_extra`）通过。
3. **T2（每种语言的 identity）**：preprocess → 对齐状态（Gluon 预期 `aligned`，HIP / FlyDSL 预期 `realigned` 或 `aligned`）→ 未修改重建忠实 → correctness 通过 → 正式 A/A CI 包含 1.0。
4. **T3（静态）**：每种语言一个"IR 改了但 ASM 不变"的编辑被 `static_reject`。HIP 要验证 ISA diff 只在被捕获的 kernel 内统计。
5. **T4（应当失败）**：
   - 每种语言：删除输出写入 → correctness 失败；无 capture → 中止。
   - Triton：去掉 `schedule_hint` → `rebuild_not_faithful`。
   - HIP：用不同编译选项构建 → `isa_mismatch` / `oracle_capture_mismatch`。
   - FlyDSL：缺少 `flydsl>=0.2` → 中止并给出明确信息。
   - ASM：`ref.co` 与 capture 不同 → `rebuild_not_faithful`。
6. **T5（lane）**：`test_asm_lane.js` 全过；如果改了 `kernel_lane.js`，补 `IR_LANG` 测试。
7. **T6（端到端）**：Gluon、HIP、FlyDSL 各跑一次 `target_language=ir`，budget 4–6，GPU 0–3。不要求有加速，要求全流程门禁正确。
8. **T7（回归）**：IR Triton 第一阶段任务 Setup + Benchmark；ASM identity；`examples/tasks/knn` 的 Setup / Benchmark 不变。

## 8. 风险

- **HIP 大 TU**：MB 级 `.ll` 会撑爆 agent 上下文。roles 必须要求按 `kernel_ir_lines` 定位并只读取目标函数；必要时由 preprocess 生成只含目标函数的 `kernel.focus.ll` 作为只读参考（只读参考，编辑仍在 `kernel.ir`）。
- **HIP 构建耗时**：任务 `compile_command` 需要几十秒到几分钟；重建（`llc` + `ld.lld`）只在 Setup 构建一次任务，之后每个候选只跑 `llc`。
- **FlyDSL 工具链**：自带的 LLVM 比 ROCm 新，IR 只能由 FlyDSL 的 MLIR 解析；版本必须与生成 capture 时一致（`meta.flydsl_version`）。
- **FlyDSL host 开销**：任务计时以 host 开销为主，IR 层的 kernel 加速在任务级测量中可能不可见；GEAK 的评分以 kerncap kernel 时间为准，需要在报告中注明。
- **Gluon**：`num_stages` 无效，`async_copy` 在 gfx942 上不能 lower；禁止 BlockPingpong。
- **上游同步冲突**：GEAK 第一阶段对 `geak_ir_harness.py` 有本地增量（ABI、动态 LDS），必须逐段合并。
- **共享环境**：另一个 agent 在 `ml_avo_multilang` 中运行；该目录只读，HIP 任务缓存与 capture 全部放在 GEAK 运行目录。

## 9. 实施顺序

1. M0 同步（§6 高优先级三项 + 硬链接），S 测试。
2. M1 backend 升级 + 单测（四种语言的路线全部可 import，单测通过）。
3. M2 Gluon（与 Triton 共用 TTGIR 路线，最小增量）：任务、T2–T4。
4. M3 FlyDSL：私有 PYTHONPATH、任务、T2–T4。
5. M4 HIP：任务缓存、大 TU 处理、ISA 范围限定的静态反馈、T2–T4。
6. M5 roles / knowledge 语言小节；（可选）`kernel_lane.js` `IR_LANG` + T5。
7. M6 端到端 T6（Gluon、HIP、FlyDSL）+ T7 回归，更新开发日志并提交。
