# avo-asmevo（AsmEvo）迁移设计

- 分支：`AsmEvo_geak`（基于 `origin/main`）
- 目标路径：`<GEAK>/perf_knowledge/expert_skills/avo/avo-asmevo/`
- 命名说明：目录/agent id 用 **`avo-asmevo`**，与论文 **AsmEvo** 直接对应；曾用临时名 `avo-binary` 已废弃（避免与 `target_language=binary` 混淆，也便于检索论文）
- 产品名 / 论文关联：**AsmEvo**（assembly / binary-level long-horizon AVO；目录用 `avo-asmevo` 直接对应论文名）
- 状态：**设计稿（实现前确认）**
- 参考：
  - 包形态：`<GEAK>/perf_knowledge/expert_skills/avo/avo-source/`
  - 编排源：`PerfSkills-avo/avo-workflow/`（`target_language=asm`）
  - 语言层：`PerfSkills-avo/asm-workflow/`（kerncap + generated-persistent）
  - AsmEvo 论文语义：capture-once → 可编辑 `kernel.s` → patch/rebuild → formal paired gate
  - 对照（**不合并**）：`geak_ir_asm_binary` 上的 `kernel_workflow` binary/asm lane（有界广度）

---

## 1. 目标与非目标

### 目标

1. 在 GEAK 内新增一个与 `avo-source` **同级、同包结构** 的独立 agent：`avo-asmevo`（对外即 AsmEvo）。
2. 支持 **无源码** 的 AMDGPU code object / 汇编优化：
   - 输入 `.co` / `.hsaco`（binary）或已有 `kernel.s`（asm）；
   - 冻结 K0 + kerncap capture 作正确性 oracle；
   - 长时程、commit-gated 单谱系演化（hours→days），不是 `kernel_workflow` 的有界 round。
3. **尽可能复用**：
   - `avo-source` 的 GEAK 集成外壳（handoff、`run_geak_*.py`、`kernel_base` symlink、产物目录约定）；
   - `avo-source-impl` 已有的 lineage / supervisor / team operator / start_select / worktree 等通用骨架；
   - GEAK 已有资产：`perf_knowledge/`、`kernel_workflow/scripts/gpu_lock.sh`、以及可链接的 knowledge。
4. **最小必要迁移**：只带 ASM/binary 跑通与 formal gate 所需文件；IR / multilevel / 源码模式 / 百科文档 / 历史实验一律不搬。

### 非目标

- 不改 `avo-source` 行为；不把 ASM 重新打开进 `run_geak_avo.py`（它继续拒绝 low-level）。
- 不把 AsmEvo 塞进 `kernel_workflow` / `e2e_workflow`；不注册进 `expert_skills/index.yaml`（与 `avo-source` 相同：手启 standalone）。
- 不迁移 `ir-workflow`、`multilevel-avo-workflow`、markdown `skills/{geak,team,asm}` 整树。
- 不迁移 `diffverify` 合成输入运行时路径（仅允许作为库依赖；**无 capture fail-closed**）。
- 不迁移 linex / metrix / rocprofv3 全家桶（v1 可用静态 ISA hints；profiling 后续 opt-in）。
- 不自动同步 `geak_ir_asm_binary` 的 **lane 编排**；两者是并行引擎（见 §3）。**kerncap 除外：与 lane 共用 `<GEAK>/tools/kerncap`。**

---

## 2. 命名与放置

```text
perf_knowledge/expert_skills/avo/          # 一目录一 agent（avo-source README 约定）
  avo-source/                              # 已有：源码级 AVO
  avo-asmevo/                              # 新增：AsmEvo（论文同名；binary/asm AVO）
    MIGRATION_DESIGN.md                    # 本文
    README.md                              # 实现后写（镜像 avo-source README 结构）
    examples/                              # 可移植样例（小 capture）
    avo-asmevo-impl/                       # 实现本体（镜像 avo-source-impl）
```

| 对外名 | 路径 / 标识 |
|--------|-------------|
| AsmEvo | 产品 / 论文名（文档与对外称呼） |
| `avo-asmevo` | 目录与 agent id（kebab，对应 AsmEvo） |
| （曾用名 `avo-binary`） | 仅设计草稿期临时名，已废弃 |
| `target_language` | 对外接受 `binary` \| `asm`；内部归一为 `asm` 语言层（binary 只影响 Setup：先 co2s 恢复） |

默认产物根：`<GEAK>-runs/avo-asmevo`（对照 `<GEAK>-runs/avo-source`）。

---

## 3. 与现有组件的关系

```text
                    ┌──────────────────┐
   有源码长程优化     │    avo-source     │  ← 已在 GEAK
                    └──────────────────┘
                    ┌──────────────────┐
   无源码 / HSACO    │    avo-asmevo     │  ← 本设计（AsmEvo）
   长程谱系           │  (AVO + asm层)   │
                    └────────┬─────────┘
                             │ 调用
                    ┌────────▼─────────┐
                    │  asm_layer       │  ← 迁入的最小 asm-workflow 子集
                    │  → tools/kerncap │  ← 与 geak_ir_asm_binary 同址共用
                    └──────────────────┘

   有界多方向 lane    │ kernel_workflow  │  ← geak_ir_asm_binary 路线；本分支不依赖
   (binary/asm)      │  target_language │
```

- **avo-source**：包形态与 GEAK 集成模板；**禁止**在本 agent 里再开 IR/source。
- **PerfSkills `avo-workflow`**：ASM 模式下的编排真相源（formal pre-commit、`avo_verify_asm`、screening≠formal）。
- **PerfSkills `asm-workflow`**：测量 / 构建 / capture harness 真相源。
- **`kernel_workflow` binary lane**：产品能力重叠但引擎不同（有界 vs 无界）。共享概念（K0、capture、generated-persistent、patch→rebuild）；编排代码不互相 import。**kerncap 已约定同址** `<GEAK>/tools/kerncap`，两边 merge 只维护一份。

---

## 4. 推荐实现策略（复用优先）

### 4.1 编排层：以 `avo-source-impl` 为底板，嫁接 ASM 增量

不要整棵复制 PerfSkills `avo-workflow/`（4174 行且含 IR/source 全模式）。

1. **复制** `avo-source/avo-source-impl` → `avo-asmevo/avo-asmevo-impl` 作为起点。
2. **从 PerfSkills `avo-workflow` 嫁接** ASM 必需增量（以文件级 cherry-pick / 手工合并）：

| 类别 | 动作 |
|------|------|
| `lib/asm_evidence.mjs` | **迁入**（source 缺失） |
| `roles/avo_verify_asm.md` | **迁入** |
| `lib/commit_gate.mjs` / `formal_*.mjs` / `asm_screening_artifacts.mjs` | **对齐 PerfSkills ASM 语义**（source 版偏瘦；以 formal paired / screening-only 分流为准） |
| `lib/language_guard.mjs` | **保留 ASM 约束**；入口改为 **只允许** `asm`/`binary` |
| `avo_workflow.js` | 在 source 底板上合入 `LANGUAGE_MODE===asm` 分支（Setup preprocess、verify 角色选择、formal pre-commit、finalize `.s+.co`）；删除 / 短路 IR 与纯 source 路径 |
| `run_avo.mjs` | 注入 `asm_workflow_dir`、强制 `target_language`、校验 capture |
| 入口 | 新增 `run_geak_asmevo.py`（镜像 `run_geak_avo.py`，**反转** low-level 门：只接受 binary/asm） |

3. **删除** 对本 agent 无用的 source/IR 专用文件（实现时按清单裁，例如 `ir_evidence` 驱动路径、source formal runner、FlyDSL env 强制等），避免双模式包袱。

### 4.2 语言层：最小 `asm_layer` 在 impl 内；**kerncap 与 lane 同址**

`AsmEvo_geak` 基于 **main**，尚无 `kernel_workflow/asm` lane。AsmEvo 的 asm 脚本/backend 仍裁进 agent 包；但 **kerncap 不放进 `avo-asmevo-impl/`**，而是与 `geak_ir_asm_binary` **同一路径**：

```text
<GEAK>/tools/kerncap/                # ★ 唯一 kerncap（与 geak_ir_asm_binary 同址）
  ensure_kerncap.sh
  ...

avo-asmevo-impl/
  asm_layer/                         # PerfSkills asm-workflow 裁剪（不含第二份 kerncap）
    scripts/                         # 见 §6.1；通过 GEAK_ROOT/tools/kerncap 调 ensure / venv
    backend/                         # 见 §6.2（co2s/harness/…）
    knowledge/                       # 见 §6.3
    roles/                           # asm_*_addendum.md
```

`args.asm_workflow_dir` 默认指向 `avo-asmevo-impl/asm_layer`。  
脚本内 `GEAK_ROOT` 解析到 checkout 根，统一调用：

- `$GEAK_ROOT/tools/kerncap/ensure_kerncap.sh` → `KERNCAP_READY=1`
- `$GEAK_ROOT/tools/kerncap/.venv`（与 lane 的 `asm_verify.sh` 约定一致）

**为何同址：** 两边 PR merge 时 kerncap 只出现一次，无双份 drift；AsmEvo 与日后合入的 binary lane 复用同一 build/venv。本分支实现 M1 时从 `geak_ir_asm_binary`（或同源 PerfSkills `asm-workflow/tools/kerncap`）**迁入/对齐**到 `<GEAK>/tools/kerncap`，不在 `asm_layer/tools/` 下再 vendor 一份。

### 4.3 GEAK 复用（与 avo-source 同契约）

| GEAK 资产 | 用法 |
|-----------|------|
| `perf_knowledge/` | `KERNEL_KNOWLEDGE_DIR` |
| **`tools/kerncap/`** | **与 `geak_ir_asm_binary` 同址的唯一 kerncap**；asm_layer 脚本只引用这里 |
| `kernel_workflow/scripts/gpu_lock.sh` | `kernel_base/scripts/gpu_lock.sh` 三行转发 |
| `kernel_workflow/knowledge/*`（选定文件） | `kernel_base/knowledge/` 相对 symlink（同 avo-source 清单；**不**链 `learned/`） |
| Node / Claude 发现 | 同 `GEAK_NODE_BIN` / `GEAK_CLAUDE_*` |

任务目录必须在 **GEAK checkout 外**；agents 的 `root_dir` 规则同 `run_geak_avo.py`。

---

## 5. 目标目录（实现后）

```text
avo-asmevo/
├── MIGRATION_DESIGN.md          # 本文
├── README.md                    # 启动方式 / 范围 / 复用表（标题突出 AsmEvo）
├── examples/
│   ├── README.md
│   ├── run_example.py           # 相对路径 → run_geak_asmevo.py
│   └── <small-hsaco-case>/      # handoff.json + kernel/ + 说明；capture 可外置
└── avo-asmevo-impl/
    ├── run_geak_asmevo.py       # 正式 GEAK API
    ├── run_avo.mjs
    ├── avo_workflow.js
    ├── PLAN.md / TESTING.md / CHANGELOG.md
    ├── lib/                     # 通用 AVO + ASM evidence/gates
    ├── roles/                   # director/supervisor/variation/... + avo_verify_asm
    ├── knowledge/               # AVO 演化 playbook（asm 向）
    ├── kernel_base/             # roles/scripts/knowledge（symlink 复用 GEAK）
    ├── scripts/                 # lineage / final_validation_report 等
    ├── asm_layer/               # 最小 asm 语言层（kerncap 在 <GEAK>/tools/kerncap）
    └── tests/                   # 以 dry-run / 单测为主；GPU 测另列
```

---

## 6. 必须迁移 vs 明确丢弃

### 6.1 必须迁（asm_layer/scripts）

- `asm_preprocess.sh` — `.co`→`kernel.s` + ref.co / S0 round-trip
- `asm_build.sh` — patch 优先，auto-fallback rebuild
- `asm_verify.sh` — correctness + screening benchmark（**screening only**）
- `asm_formal_retest.sh` — commit / final 唯一性能权威
- `asm_finalize.sh` — 输出 `.s` + `.co` 对
- （可选 v1.1）`asm_profile.sh` / 静态 hotspot；v1 可用 knowledge 代替

### 6.2 必须迁（asm_layer/backend）

- `co2s/`、`regen/`、`patch`/`rebuild` 所需最小集合
- `geak_asm_preprocess.py` / `geak_asm_harness.py` / `resource_model.py`
- generated-persistent harness 生成路径（依赖 kerncap）
- `gpu_lock.py`（若脚本路径需要；优先仍走 GEAK `gpu_lock.sh`）
- **kerncap 不放在 `asm_layer/`**：硬依赖 `<GEAK>/tools/kerncap/`（与 `geak_ir_asm_binary` 同路径；无 capture / `ensure_kerncap.sh` 未 READY → Setup fail-closed）

### 6.3 必须迁（knowledge / roles addenda）

- `asm_optimizer_hints.md`、`asm_optimization.md`、`asm_optimization_techniques.md`（可再压缩）
- `roles/asm_{setup,benchmark,engineer,verify,profile}_addendum.md`
- AVO 侧：`avo_verify_asm.md`；variation / director 的 ASM 注入点

### 6.4 从 PerfSkills avo-workflow 嫁接的编排语义

- Setup：ASM preprocess；`baseline_frozen`；git 只跟踪 `kernel.s`
- Loop：variation 只改 `kernel.s`/`window.s`；`language_guard` 禁 host_runtime / 源码意图
- Verify：evolution 内 **screening**；commit 前 **Director + formal paired**（generated-persistent）
- Commit gate：correct ∧ formal 相对 best 过 margin；screening 不得单独入谱系
- Finalize：`.s` + 重建 `.co`；Director 对 TRUE K0 终验
- 默认 knobs（可覆盖）：`operator=team`、`start_policy=diverse`、`commit_significance_margin=0.002`、ASM 向 `commit_noise_k` 默认与 PerfSkills ASM 对齐

### 6.5 明确不迁

| 丢弃 | 原因 |
|------|------|
| `ir-workflow/**`、`lib/ir_evidence` 主路径 | 非 AsmEvo 范围 |
| `multilevel-avo-workflow/**` | 另一产品 |
| `skills/**` markdown 引擎 | 与 Workflow agent 重复 |
| `asm-workflow/docs/01_*`…长文百科 | 非运行时；需要时外链 PerfSkills |
| linex / metrix / rocprofv3 全家 | v1 非必需 |
| `diffverify` 合成 oracle 运行时 | 与 AsmEvo capture-once 冲突 |
| `patchloop`/`rebuildloop`/`auto_agent`/`demo_agent`/`llm_assist` | 旧 agent 环 |
| aiter_example 大 capture / 一日预算脚本原样 | 可另做小 example；不进包默认 |
| source formal / FlyDSL env 强制 | 属 avo-source |

---

## 7. 输入 / 输出契约

### 7.1 任务目录

```text
<kernel_path>/                 # 必须在 GEAK 外
  <name>.co | <name>.hsaco     # binary 输入（K0）
  # 或 kernel.s                # asm 输入（仍需与 capture 中 hsaco 对齐）
  <name>.kernels.txt           # 可选：symbol
  capture/                     # 或 args.capture_dir / GEAK_CAPTURE_DIR
    dispatch.json kernarg.bin kernel.hsaco
    memory_regions.json memory/ ...
```

- **无 capture → 拒绝启动**（dry-run 亦应检出）。
- K0 与 `capture/kernel.hsaco` 必须 byte-identical（或文档化的等价规则）。

### 7.2 handoff.json（`run_geak_asmevo.py`）

最小字段（对齐 avo-source，并增加 capture）：

```json
{
  "kernel_path": "/abs/path/to/kernel_dir",
  "capture_dir": "/abs/path/to/capture",
  "exp_root": "/abs/path/outside/geak/runs",
  "budget_s": 3600,
  "gpu_ids": "0",
  "target_language": "binary",
  "task": "AsmEvo optimize ...",
  "apply_to_original": "false",
  "operator": "team",
  "start_policy": "diverse"
}
```

校验：

- `target_language ∈ {binary, asm}`（`binary` 内部 → asm 层）；
- 拒绝 `triton`/`hip`/`ir`/空 source；
- `check_geak_layout()` + `asm_layer` + `<GEAK>/tools/kerncap/ensure_kerncap.sh` 探针；
- `--dry-run`：无 agent、无 GPU，只做路径与契约检查。

### 7.3 输出

- `final_patch.diff`（相对 `kernel.s`）
- 优化后 `.s` + 重建 `.co`
- `director_validation.json`（终验权威）
- `avo_state/lineage.json` + `avo-vN` tags
- 归一 `result.json`（status / validation_status / final_speedup / best_version / …）

---

## 8. 启动链（镜像 avo-source）

```text
Claude NL / handoff JSON / examples
        │
        ▼
run_geak_asmevo.py ──► run_avo.mjs ──► avo_workflow.js
        │                       │
        │                       ├─ workflow_dir = avo-asmevo-impl
        │                       ├─ asm_workflow_dir = avo-asmevo-impl/asm_layer
        │                       ├─ kerncap = <GEAK>/tools/kerncap  （与 lane 同址）
        │                       └─ kernel_knowledge_dir = <GEAK>/perf_knowledge
        └─ 禁止 native Workflow 直接跑 avo_workflow.js（同 avo-source）
```

---

## 9. 分阶段交付

| 阶段 | 内容 | 退出标准 |
|------|------|----------|
| **D0** | 本文 + 目录骨架 + README 草稿 | 评审通过 |
| **M1** | 从 avo-source 复制 impl；对齐迁入 `<GEAK>/tools/kerncap`（与 `geak_ir_asm_binary` 同树）；`run_geak_asmevo.py` 门禁；asm_layer 脚本挂到该 kerncap；dry-run 绿 | `ensure_kerncap.sh` READY + `python run_geak_asmevo.py … --dry-run` |
| **M2** | Setup+Benchmark：preprocess、identity、generated-persistent A/A≈1 | 单 GPU 短跑 |
| **M3** | 单步 variation → screening verify → formal → commit/拒绝 | 人造 nop 不入谱系；已知微增益可 commit |
| **M4** | team operator + supervisor + finalize；examples 一条小 HSACO | README 可跟做 |
| **M5** | 单测（language_guard / commit_gate / handoff）；TESTING.md | CI 可跑无 GPU 子集 |

不在本设计强制：自适应 screening 谱系、skills discovery、lane 编排合入。kerncap 已定为与 lane 同址共用，无需另开抽离任务。

---

## 10. 测试策略

1. **静态**：layout / symlink / `target_language` 门禁 / 无 capture 拒绝（扩展 avo-source 的 pytest / node test 风格）。
2. **契约**：COMMANDMENT 指向 `asm_*.sh`；screening 与 formal 入口分离。
3. **GPU（手工/夜跑）**：小 capture identity；formal A/A；一短预算 campaign smoke。
4. **隔离**：确认 `avo-source` 的 low-level 拒绝测例仍绿（无交叉回归）。

---

## 11. 风险与缓解

| 风险 | 缓解 |
|------|------|
| PerfSkills `avo_workflow.js` 与 GEAK avo-source 漂移大 | 以 source 为底板做语义级合入，不为“整文件覆盖”；用测试钉死 ASM 分支 |
| kerncap 原生构建环境差 | Setup / dry-run 明确探针；README 写 ROCm 依赖 |
| formal 被多卡污染（aiter8 已见） | 沿用 formal 的 infrastructure_unhealthy fail-closed；文档要求独占 GPU |
| 与 lane 双栈重复 | 编排分离；**kerncap 同址共用**，避免双份 |
| 包体积（asm backend） | 只迁运行时子树；kerncap 单点在 `tools/`；docs 百科不进 |
| `AsmEvo_geak` 与 `geak_ir_asm_binary` kerncap 短暂分叉 | M1 从 lane 分支/同源拷齐；merge 时以 `tools/kerncap` 单路径冲突解决 |

---

## 12. 决策摘要（实现默认）

1. **路径**：`expert_skills/avo/avo-asmevo/`；实现于 `avo-asmevo-impl/`；对外名称 **AsmEvo**（对齐论文）。
2. **底板**：复制并改造 `avo-source-impl`，不整仓搬 PerfSkills avo-workflow。
3. **语言层**：最小 `asm_layer/` 内嵌于 impl；**kerncap 唯一路径 `<GEAK>/tools/kerncap`**（与 `geak_ir_asm_binary` 相同）；无 capture / 未 READY 不启动。
4. **模式**：仅 binary/asm；source/IR 拒收。
5. **门控**：screening ≠ commit；formal generated-persistent 才进谱系。
6. **集成**：手启 standalone；不进 `index.yaml`；不改 `kernel_workflow`。
7. **裁剪**：不需要的文件（IR/multilevel/百科/合成 oracle/旧 auto_agent）一律不迁。

---

## 13. 确认后实现入口

评审通过后，在 `AsmEvo_geak` 上按 §9 执行 M1：建目录、复制底板、接入 `run_geak_asmevo.py` 与 `asm_layer` 骨架，并保持 `geak_ir_asm_binary` 分支不动。

---

## Deviations（实现记录 / implementation notes）

Recorded during the M1–M5 implementation on `AsmEvo_geak`. Each item names what
differs from the design above and why.

1. **Orchestration base (§4.1).** `avo-source-impl` was copied as the package base
   (shell, `kernel_base/`, test layout), but `avo_workflow.js`, `run_avo.mjs`, `lib/`,
   `roles/` and the lineage scripts come from PerfSkills `avo-workflow`
   (`multi-level-avo@755bd79`) with avo-source's GEAK deltas re-applied. *Why:*
   avo-source is PerfSkills `GEAK-v4-integrated@8a57517`, where the ASM path was
   removed/gated off; ~80 later ASM/formal hardening commits (formal_control,
   orchestrator-owned formal, pre-commit nomination floor, screening artifacts,
   capture identity binding) exist only on the PerfSkills line. Grafting them
   file-by-file into the stripped source file would have re-derived the same code.
2. **IR/source paths are short-circuited, not physically deleted.** `ASM_MODE=true`,
   `IR_MODE=false`, `LANGUAGE_MODE='asm'`, `IR_FEEDBACK_REQUESTED=false` are constants
   and the entry points reject other languages, so those branches are dead. Physical
   pruning is a follow-up (PLAN.md): keeping the file diffable against PerfSkills makes
   future hardening easy to port. IR-only roles/scripts (`avo_verify_ir.md`,
   `ir_*`, `source_paired_formal.py`, `avo_runner.md`, `avo_verify.md`) were removed.
3. **ASM language layer source (§4.2/§6).** Backend and `asm_preprocess.sh`/
   `asm_verify.sh` come from `geak_ir_asm_binary:kernel_workflow/asm` (validated fixes);
   `asm_build/formal_retest/screening_evaluate/finalize.sh` and
   `formal_session_guard.sh` from PerfSkills, adapted: the lane's `asm_verify.sh` takes
   `--formal` (instead of `--benchmark-protocol paired-abba`), so
   `asm_formal_retest.sh` calls `asm_verify.sh --formal`, and `--formal` is refused
   unless entered through `asm_formal_retest.sh` and refused under
   `GEAK_FORMAL_RETEST_FORBIDDEN=1`.
4. **kerncap / GEAK root resolution.** Scripts source `asm_layer/scripts/_geak_env.sh`,
   which walks up to the directory holding `tools/kerncap/ensure_kerncap.sh` (the lane's
   fixed `../../..` does not fit the deeper AsmEvo path). `backend/gpu_lock.py` resolved
   its lock directory as `parents[3]/..`, which in this layout would have been a private
   directory inside `perf_knowledge/`; it now resolves `<GEAK>/../.avo_gpu_locks`, the
   same directory the lane uses, so AsmEvo and the lane serialize on the same per-GPU
   locks.
5. **GPU lock layering.** Formal and screening sessions run
   `GEAK gpu_lock.sh <g> python3 backend/gpu_lock.py --device <g> -- asm_verify.sh …`.
   GEAK's `gpu_lock.sh` gives node-wide GEAK serialization; `gpu_lock.py` keeps the
   ASM-specific KFD preflight/drain, UUID/BDF lock and command timeout the formal
   protocol relies on. Agent COMMANDMENT commands use `gpu_lock.sh` and the harness
   takes the inner lock itself.
6. **kerncap install policy.** `asm_preprocess.sh` (run by agents) calls
   `ensure_kerncap.sh --check-only`; installation happens only in
   `run_geak_asmevo.py` before launch (dry-run is check-only). Avoids concurrent
   installs into the shared venv from parallel agents.
7. **Formal is forbidden to every agent**, not just the Director (PerfSkills set
   `GEAK_FORMAL_RETEST_FORBIDDEN=1` only for Director calls). The orchestrator's own
   formal child sets it to 0.
8. **Integrity manifest covers the K0 object**, not the whole task directory
   (`orig_manifest.sha256` of `asm_object`); the capture (hundreds of MB) is protected by
   the capture-identity sha256 that every formal report re-checks.
9. **Profiling v1 is static** (`asm_profile.sh` → lane `asm_static_profile.py`); the
   kernel_base benchmark/profile roles were rewritten for ASM (avo-source's are
   source-oriented); `kernel_base/roles/tech_lead.md` is PerfSkills' language-aware
   version; `profile_kernel.sh` dropped.
10. **No synthetic oracle anywhere.** `asm_finalize.sh` lost its diffverify fallback and
    fails without an accepted `realcap_paired_result.json`. `diffverify/` stays only
    because `geak_asm_harness.py` imports it at module load (§6.5 allows library use).
11. **Knowledge (§6.3)** files are carried uncompressed with an AsmEvo note (capture
    oracle, static profiling, non-vendored `docs/`/`isa/` links); `asm_diagnostics.md`,
    `rebuild_asm_skill.md`, `methodology_and_hazards.md` added; a compact
    `asm_layer/SKILL.md` replaces PerfSkills `skills/asm/SKILL.md` as
    `LANGUAGE_SKILL_PATH`. The `isa/` instruction tree and `docs/` are not vendored.
12. **Tests.** PerfSkills' `workflow_phase_smoke.test.mjs` runs as ASM by default; 25
    fixtures that encode source/IR semantics are skipped by name (kept for resync).
    avo-source's design `docs/` were not copied (they remain in avo-source).
13. **`target_language` aliases** `amdgcn`/`gcn` are accepted and normalized to `asm`
    (PerfSkills compatibility); `binary` only changes Setup.
14. **`apply_to_original`** is never executed for ASM (inherited: the workflow skips
    `PHASE=apply` in ASM mode); the deliverable is `final_artifacts/optimized.{s,co}`.
15. **Per-session formal intake** (found in the M4 campaign). PerfSkills stored each
    pre-commit formal report under `avo_state/formal_intake/precommit_v<N>`; a rejected
    nomination and the later accepted candidate share that label, so the rejected
    session's evidence was overwritten. AsmEvo keys the directory as
    `precommit_v<N>__<session_id>`; the final session keeps `final_<session>`.
16. **Validation notes (M2–M4, gfx942 MI300X, GPUs 0–1).** Formal A/A on pa: 1.00036
    [0.99964, 1.00073], `no_significant_gain`; nop candidate: 0.99908 [0.99843, 1.00018],
    not committed. Team campaign on pa (5400 s budget): 3 commits (`avo-v1..v3`, all with
    accepted pre-commit formal), 2 nominations rejected, final formal vs true K0 1.3907×
    CI [1.3902, 1.3977], byte-exact 8/8 regions, `optimized.co` bound to the formal
    artifact sha256. The patch only adds `nt`/`sc1` cache-policy bits to 168 buffer loads
    and 2 stores. The gain is measured under the generated-persistent replay contract
    (device-side memory restore + cache flush before each launch); its size in the full
    aiter pipeline, where neighbouring kernels share L2, has not been measured.
