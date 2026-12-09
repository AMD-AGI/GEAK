# design · 汇编层优化技巧总览（taxonomy + 速查）

> **AsmEvo note.** In AsmEvo the correctness oracle is the kerncap capture (captured output regions byte-exact vs K0 through the generated-persistent harness; tolerances only via `validation_policy.json`). Mentions of `cos_sim`/`diffverify` below describe the legacy synthetic oracle, which AsmEvo does not use. Profiling in v1 is static (`asm_profile.sh`); linex/metrix/rocprofv3/roofline scripts referenced below are not shipped. Long-form `docs/…` and `isa/…` references point to PerfSkills `asm-workflow/` and are not vendored.

> 目标读者：asm 优化 agent（作为 skill 载入）与人类工程师。
> 一句话：**先判瓶颈，再选技巧，按"是否改资源/增码"分流到 patch / rebuild 路线，正确性永远由"原 `.co` 当 oracle"的差分门（G3）兜底。**
> 知识依据：`../docs/02_asm_anatomy/`、`../docs/06_optimization/`、`../docs/07_profiling/`、`../docs/08_isa_quickref.md`；架构/路线见 [`../docs/asm_opt_agent.md`](../docs/asm_opt_agent.md)；可安装变换见 [`../backend/patchloop/transforms.py`](../backend/patchloop/transforms.py);agent 提示见 [`asm_optimizer_hints.md`](asm_optimizer_hints.md)。
> 基线 arch：gfx942 (MI300 / CDNA3)，wave64，COV5。

---

## 0. 边界与前提

汇编层能改的是 **指令体（`.text`）+ 指令调度 + 资源声明层（KD/metadata）**；**不能**改上层算法、kernarg 布局、launch 语义、符号名（那是 ABI，两条路线都冻结）。

任何技巧落地前先回答两个问题：
1. **瓶颈是什么？**（访存带宽 / 计算吞吐 / 指令延迟 / 占用率）—— 用 `--profile`（Linex/rocprofv3）+ roofline 判，别猜（`../docs/07_profiling/`）。
2. **它改不改资源/增不增码？** → 决定走 **patch**（资源中性、不增码）还是 **rebuild**（重生成声明层）路线。

> **贯穿性实证（gfx942，asm_co_bench 20 个 -O3 kernel）**：安全的*确定性*变换在 -O3 产物上大多是 **no-op**——编译器已经做了（实测相邻 `s_waitcnt` 冗余 0/20）。真正的汇编层收益来自**编译器不愿做的语义/精度权衡 + 针对性调度**，需要 profiling + LLM 判断；正确性由 G3 兜底。

---

## 1. 速查表：瓶颈 → 技巧 → 路线 → 风险

| 瓶颈信号 | 首选技巧 | 路线 | 风险/守则 |
| --- | --- | --- | --- |
| 高 `lgkmcnt` 等待（LDS-bound） | LDS bank/padding、双缓冲 | rebuild | 改 `group_segment_fixed_size` |
| | `s_waitcnt` 收紧 | patch | 计数器 FIFO，重算下游 |
| 高 `vmcnt` 等待（memory-bound） | load 提前/合并、向量化访存 | patch | 重排后重算 waitcnt |
| | prefetch / 软件流水 | rebuild | 通常增码+寄存器压力 |
| 低 MFMA 利用率（compute-bound） | 指令调度、`s_setprio`、NOP 裁剪 | patch | 删 NOP 可能踩 hazard（G3 兜底） |
| | 升级 MFMA opcode | rebuild/源码 | 资源/对齐变化 |
| 占用率受限（wave 少） | 降 VGPR/SGPR/AGPR 峰值跨断点 | rebuild | 必须 `regen` 重算 KD 计数 |
| 超精度/除法/超越函数密集 | 快内建替换（`v_rcp_f32` 等） | patch | 精度容差内（cos≥0.9999） |
| 访存带宽饱和的 elementwise | （asm 天花板，几乎无空间） | — | 别浪费在 bandwidth-bound copy 上 |

---

## 2. 技巧分类（详）

每条标注：**[通用/GPU特有]**、**路线**、**项目实现/文档**。

### 2.1 指令选择 / 强度削减（strength reduction）
- **慢操作→快内建** [通用核心]｜patch：IEEE 除法 → `v_rcp_f32`（倒数）；`exp/log/sqrt` 用快速近似；`x*2ⁿ`→移位。**编译器通常不做（精度权衡），是 -O3 产物上最有空间的一类。** 项目实测：sigmoid `1/(1+e^-x)` 的除法宏 → 4×`v_rcp_f32`，**~1.10x**（`optimizer_hints.md`，LLM 驱动）。
- **指令融合** [通用]｜patch：mul+add → `v_fma`/`v_mac`；比较+选择 → `v_cndmask`。
- **更强矩阵指令** [GPU/CDNA]｜rebuild：升级 `v_mfma_*` opcode（`../docs/02_asm_anatomy/05_mfma_matrixcore`）。

### 2.2 指令调度 / 延迟隐藏
- **重排独立指令填延迟窗口** [通用]｜patch：长延迟指令（MFMA/`v_exp`/访存）后插无依赖 VALU（`../docs/06_optimization/05`）。
- **软件流水 / prefetch** [通用]｜rebuild：下一轮 load 提前到本轮计算期。
- **`s_setprio`** [GPU]｜patch：MFMA 块周围调优先级。

### 2.3 访存优化（memory）
- **向量化访存** [通用]｜patch：`global_load_dwordx4` / float4 合并搬运。
- **合并访问（coalescing）** [GPU]｜（多为源码/布局层）：相邻 lane 访问连续地址。
- **LDS（共享内存）** [GPU]｜rebuild：搬入复用数据；**消 bank conflict**（padding/swizzle，`../docs/06_optimization/04`）；双缓冲（改 `group_segment_fixed_size`）。
- **缓存提示** [GPU]｜patch：`glc/slc` 控制 L1/L2 行为。

### 2.4 同步 / 计数器（GPU 特有，silent-bug 重灾区）
- **`s_waitcnt` 收紧** [GPU]｜patch：放宽过保守的 `vmcnt(0)/lgkmcnt(0)` 到刚好正确的 FIFO 位置。**计数器 oldest-first，改 load 顺序后必须重算所有下游 waitcnt。**
- **合并/去冗余 waitcnt** [GPU]｜patch：项目 `merge_waitcnt`（相邻按计数器取 min）、`dedup_waitcnt`。⚠️ -O3 产物上实测 0/20 触发，主要用于手写/LLM 产/未优化 asm。
- **减 barrier** [GPU]｜patch：`s_barrier` 前必须 `lgkmcnt(0)`；`s_endpgm` 前必须 `vmcnt(0)`（否则 store 泄漏）。

### 2.5 寄存器压力 / 占用率
- **降寄存器峰值跨占用率断点** [GPU]｜rebuild：如 135→128 VGPR 多一个 wave。增益来自**新的 KD 计数**，故必须 `regen` 重生成声明层（`../docs/06_optimization/06`）。
- **寄存器重映射/复用** [通用]｜rebuild：项目 `remap_vgprs`（pair-safe，降 `next_free_vgpr`）。
- ⚠️ 改 VGPR/SGPR/AGPR/LDS/scratch 用量 **必须**同步 KD/metadata，否则 silent 错值——G2（`regen check`）静态拦截欠声明。

### 2.6 控制流
- **减分支发散** [GPU]｜：同 wave 尽量同路径。
- **predication 替短分支** [通用]｜patch：`v_cndmask` + exec mask 取代 `s_cbranch`。
- **循环展开/流水** [通用]｜rebuild：（`../docs/06_optimization/07`）。

### 2.7 代码体积 / 前端（icache/issue）
- **NOP 打包** [GPU]｜patch：项目 `pack_nops`，合并冗余 `s_nop` 且**保持等待周期**（`s_nop k` 等 k+1 周期），缩码、provably 等价。
- **NOP 裁剪** [GPU]｜patch：项目 `trim_nops`，删执行路径冗余 nop（投机，G3 兜底）。

### 2.8 CDNA3 专属指令级杠杆（gfx942 / MI300，编译器不总会用，差分门兜底）

这些是 wave64/CDNA3 上"compiler-won't-always-do + 近乎 bit-exact"的甜区杠杆，尤其值得在 fast-intrinsic 之后尝试。

- **跨 lane / DPP 取代 LDS 往返** [GPU/CDNA]｜patch（多数 bit-exact）：reduction / shuffle / broadcast 用 `ds_swizzle_b32`、`ds_permute/ds_bpermute_b32`、`v_*_dpp`（如 `v_add_f32_dpp` 配 `row_shr`/`row_bcast`）在寄存器间直接跨 lane，**省掉 `ds_write`+`s_barrier`+`ds_read` 的 LDS 往返**。适用于 warp/wave 内规约、相邻 lane 数据交换。注意 wave64 的 row/bank=16-lane 语义与 `bound_ctrl`/`row_mask`/`bank_mask`。
- **打包数学 `v_pk_*`（16-bit 双发）** [GPU/CDNA]｜patch：fp16/bf16 上把两元素打进一个 VGPR,用 `v_pk_fma_f16`/`v_pk_add_f16`/`v_pk_mul_f16` **单指令算两个元素**——常见情形是编译器对半精度退化成标量 f32 路径,手动打包可近 2× VALU 吞吐。配 `op_sel`/`op_sel_hi` 选高/低半。仅在数据本就成对、且精度容差内可用。
- **`global_load_lds` 直达 LDS** [GPU/CDNA3]｜rebuild（动 LDS 声明）：CDNA3 支持把 global 数据**直接搬进 LDS**,跳过 VGPR 中转,降寄存器压力 + 释放 VALU。需要 `group_segment_fixed_size` 与配套 `s_waitcnt`(走 `vmcnt`/`lgkmcnt` 两类),故归 rebuild。
- **`s_clause` 访存成簇** [GPU/CDNA]｜patch：用 `s_clause` 把一串相邻 `global_load`/`buffer_load` 声明成一个 clause,减少发射气泡、提升访存重叠。簇内不得插入会破坏 clause 的指令;改完重算下游 `vmcnt`。
- **MFMA 输入流水 / AGPR 编排** [GPU/CDNA]｜patch 或 rebuild：除了"升级 opcode",更常见的收益是**把下一块 MFMA 的输入加载排进当前 MFMA 的延迟阴影**,以及合理使用 AGPR(`acc_vgpr`)做累加器避免与 VGPR 抢占用率;`cbsz/abid/blgp` 操作数复用可省重复加载。改 AGPR 用量走 rebuild(`regen` 重算 `accum_offset`)。
- **`v_fmac` 累加复用 / `v_dot` 点积** [GPU/CDNA]｜patch：连乘加链用 `v_fmac_f32`(隐式累加,省一个目标寄存器)；低精度内积可用 `v_dot2_f32_f16`/`v_dot4_i32_i8` 单指令完成 2/4 路 MAC。

> 选择顺序建议：先 fast-intrinsic（§2.1）→ 再这一节的 DPP/`v_pk`（patch、收益大、风险低）→ 调度/waitcnt（§2.2/2.4）→ 最后才动 occupancy/LDS（rebuild）。每条仍一次一改、G3 兜底。

---

## 3. 两条路线（patch vs rebuild）

| | patch 路线（默认、低风险） | rebuild 路线（高上限） |
| --- | --- | --- |
| 适用 | 资源中性、不增码 | 改资源/占用率/LDS/增码 |
| 实现 | `co2s patch`：只换 `.text`，KD/metadata/`.args` 原样复用 | `regen` 从新 `.text` 重算 KD/metadata + `ld.lld` 重链接 |
| 约束 | 新 `.text` ≤ 原 `.text`，资源不增 | 仅冻结**真 ABI**（kernarg/符号/launch） |
| 自动选 | harness 默认 patch；**声明层变化(regen 重算计数差异 / LDS/scratch/enable/ABI 指令被改)或 `.text` 增大时自动走 rebuild**,且 rebuild 前**自动跑 `regen`** 重算寄存器计数(LDS/scratch/enable 仍需手填);可 `meta.route="rebuild"` 强制 | — |

---

## 4. 验证门（任何技巧都要过）

`G0` 可汇编（`llvm-mc`）· `G1` round-trip 保真（`co2s verify`，质量信号）· **`G2` 静态一致**（`regen check`：VGPR/SGPR/AGPR/LDS/scratch 欠声明）· **`G3` 数值等价**（差分，原 `.co` 当 oracle，`cos≥0.9999`，**正确性权威**）· `G4` 提速（锁频实测）。

> **铁律**：任何 speedup 必须先过 G3。"broken code is always fast"——单点大加速通常是丢指令 bug。一次只改一处，改完即测。

---

## 5. 哪些能自动化 / 哪些靠 LLM

- **确定性、可写死**：NOP 打包/裁剪、waitcnt 合并、commute、pair-safe 寄存器重映射（`../backend/patchloop/transforms.py`）。在 -O3 产物上多为 no-op。
- **需 profiling 定位 + 启发式**：调度、occupancy 重映射、LDS 重排。
- **需语义判断（LLM territory）**：强度削减/快内建替换（rcp 等）、跨指令重写——编译器不愿做的精度/语义权衡，正是汇编层真实收益所在；由 GEAK 的 agent 提议、G3 兜底。

---

## 6. 参考
- 微架构/占用率/访存/延迟/寄存器/循环/GEMM：`../docs/06_optimization/00–08`
- 指令族 / waitcnt / MFMA / 控制流：`../docs/02_asm_anatomy/`
- profiling（rocprof/roofline/counters）：`../docs/07_profiling/`
- ISA 速查（指令→单元→计数器→约束→检查规则）：`../docs/08_isa_quickref.md`
- 路线与验证门：`asm_opt_agent.md`（§3/§4）；third-party profiling 工具：`isa/README.md`
- **跨 run 经验沉淀**：本节 §2.1–§2.8 的 lever 名是 Skills Discovery 的规范 `skill_id` 词表来源——AVO 把多 run 经验按 `(arch,dtype,regime,op_class)` 蒸馏成分层 skills（SOLID/PROMISING/UNSTABLE/UNRELIABLE）。设计见 [`../../avo-workflow/docs/avo_skills_discovery_design.md`](../../avo-workflow/docs/avo_skills_discovery_design.md)（设计中，待批准）。
