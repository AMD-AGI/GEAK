# 生成高性能融合算子（prompt v2）

> GEAK 用法：KernelFusion 打开时，`e2e_workflow.js` 把一个 FUSION REGION 任务交给 kernel lane（`kernel_lane.js`），lane 依次读本文件、同目录 `SKILL.md`、`../fusion-kernel/SKILL.md`。原 `{{...}}` 输入槽已由 GEAK 交给 lane 的内容填充（见"输入"）。一次一个融合区域，多个区域由 GEAK 并行。
> 依据：6 个算子的 mega fusion 实测经验，加 DeepSeek-V4.1-Flash c32（MI355X）上 5 个 decode 小算子融合实验。下文 "skill `NN`" 指本目录 `references/NN_*.md`；另见 `tools/` 与 GEAK `perf_knowledge/`。

## 任务

为下面这个融合区域写一个**高性能**融合 kernel。**完成标准**：每个目标 shape 上 `t_fused ≤ t_floor`，`t_floor = min(原链, 成员各自单独优化后)`。能跑且正确不算完成。

先建立的认识：
- 融合只省 kernel 间的等待，不减计算量；graph 里每少一次 launch 只省约 2 µs。
- 第一版骨架通常比原链慢（实测 0.32×–1.05×）；收益的 67%–100% 来自融合结构内部的 kernel 级优化。
- 所以先建模、先设计：并行划分、同步范围、寄存器、各段调优配置从第一行代码起一起考虑。

## 输入（GEAK 交给 lane 的内容）

- 融合区域：任务文本里 `FUSION REGION <id> (<level>)` 之后的 region JSON：`kernels_in_order`、`seam`（`target_callable` + `source_file`）、`phases`、`m_range`、`inputs_outputs`、`launches_before/after`、`suggested_design`。
- 参考实现：区域 UT 的 baseline leg（`baseline_overlay/`，线上栈冻结快照）和 `baseline_ref/*.orig`（只读）。它就是生产路径，不要另搭参考链。
- shape 和权重：区域 UT `meta.json` 的 `cases[]`（`sig`、`step_type`、`width`、`context`、`weight`=线上占比）和 `regime.speculative`；分析依据在 `analysis.json`。
- 已有单独优化结果（如有）：任务文本或 `analysis.json` 里的成员单独优化结果（如 `single_kernel_gain_pct_expected`）。没有就按第 0 步自己做。
- 环境：lane 的 `gpu_ids`（多 rank 区域另有 `gpus_per_job`）；唯一可写目录是 `kernel_src/`，框架源码只读。

## 硬件和测量常识（MI355X / gfx950，其他硬件需重测）

- 256 CU、8 XCD（各有 L2），CTA 按 `pid % 8` 轮询分到 XCD；每 CU LDS 160 KB。
- HBM 流式读实测约 **7.0 TB/s**，≥ 6.2 TB/s 即到顶。FP8 GEMM 实测约 2.66 PFLOP/s，瘦长 shape 低得多。
- 同 XCD 交接便宜（agent 原子 + 消费端只失效 L1）；跨 XCD agent/system release 编译成 `buffer_wbl2`/`buffer_inv`，单次 2–3 µs 起，按 CTA 做是几十 µs。
- graph replay 下依赖链上每个小 kernel 约 2 µs（profiler 放大到约 4 µs）。**快慢一律以 graph replay 整链时间为准**，成员时间相加 ≠ 整链时间。
- 计时口径：graph replay、冷 cache（每次前驱逐 ≥ 512 MB）、按调用次数加权；分辨率约 2–3%。

## 工作流程（每步产出对应文件，不能跳过）

### 第 0 步：基线和对等底线 → `baseline.json`
1. 测原链。基线是生产路径（已调优库 kernel，开 graph），不是自搭的链。
2. 无单独优化结果时：不融合，对每个成员做 Tier A（换后端）和 Tier B（按 shape 分桶调配置），限时约 1 小时。记录每成员每 bucket 的配置和耗时 = **对等底线**，融合内每段都必须恢复到这个水平。
3. `t_floor[shape] = min(原链, 单独优化)`。
4. 记录**影响结构的发现**（如"split 太多是负担"、"某算法更快"、"该走单次 launch"），第 6 步搜索以此为起点。

### 第 1 步：预算和下限 → `design.md` §1
- 收益上限 ≈ (原链节点数 − 融合后节点数) × 2 µs + 中间张量字节 ÷ 7 TB/s。
- 按 skill `09` §3 算每段必需字节、FLOP、串行跳数 → 下限；效率 = 下限 ÷ 实测；效率 ≥ 0.85 的段只能靠减字节提速。
- 上限明显抵不过预计新增代价（同步、重算、并行度损失）时写明，直接考虑按 shape 选路回退或不融合。

### 第 2 步：逐边依赖分析 → `design.md` §2
每条"生产段 → 消费段"边填 skill `06` 的 edge 模板，并给出依赖类型：

| 类型 | 含义 | 默认做法 |
|---|---|---|
| D0 本地 | 同行/同 tile，同一 CTA 内 | 直接融；一次读行，行内操作全串完（N2） |
| D1 可重算 | 需全局量，但每 CTA 重算很便宜 | **重算代替同步**，无跨 CTA 等待 |
| D2 小组规约 | 只依赖少数 CTA（split 2–4） | 同组放同一 XCD（B4），最后到达者合并（G11），只合并一轮（G12） |
| D3 全局规约 | 依赖大量 CTA 或跨 XCD | 默认不融，先尝试改写 |
| D4 广播/复用 | 消费段每个 tile 都要生产段同一整块输出 | 仅当"重复倍数 × 生产段代价" ≪ 2 µs 才融 |

回答 skill `01` §2 三条件（能否部分交接、生产段运行时消费段引擎是否空闲、生产段 wave 数），并写出不满足时仍值得融的 kernel 级理由：提前加载消费段独立操作数、片上/同 XCD 交接、填尾部 wave、claim 顺序复用。**唯一理由是"少一次 launch"即判定不成立。**

D3/D4 **必须先逐一尝试改写并记录可行性**：换算法（如去掉 split-K）；减 split 数并放同 XCD；最后到达的 CTA 承担消费段；整行 norm 按 N1 选归属（一 tile 覆盖整行 / 发布部分平方和 + 最后到达者 / 行 × 列块切分）；代数拆分提前算早期项（A10）；换融合边界（如 quant 进生产段 epilogue，N4，或融进上下游）。全部失败 → "不融，按 shape 选路回退"。

### 第 3 步：设计空间 → `design.md` §3
至少 4 个并行划分候选，必须含：生产段的划分；消费段的划分；重算代替同步（适用时）；小 split + 同 XCD 交接（split ∈ {1,2,4,8}）或持久化/最后到达者；按 shape 选路（含回退不融合）。

**不要照搬原链第二个 kernel 的划分**（其前提是前一 kernel 已全部完成，融合后会带来重算或等待）；按去重后的单位划分（如按 token 而非 (token, slot)）。

每个候选给出：CTA 数和 wave 数（对照 256 CU、8 XCD）、同步类型和范围、预计同步代价、重算倍数、预计 VGPR/AGPR/LDS（按 1 wave/SIMD、256 寄存器设计；LDS 取各段生命周期最大值，不相加）、预计耗时、取舍理由。选主方案 + 至少一个备选。

### 第 4 步：写骨架（可搜索的模板）
- **复用成员已调优的计算主体**，只改归属、放置、排队、发布。不要用另一种 DSL 重写已调优库 kernel；无法复用的段留在 kernel 外。
- 调优配置经 **bucket selector** 接入：常数在 selector 里按 shape 档位推导，只有结构开关用 env。
- 划分方式（本身也是参数）、split 数、BLOCK_*、num_warps、num_stages、waves_per_eu、claim 顺序、XCD 映射全部参数化。
- 同步规则：不用 grid barrier（用就绪计数器或最后到达者）；范围尽可能窄，同 XCD 不加 release fence；write-through 只用于需跨 die 的数据；计数器单调递增、独占 64 B 一行、自复位；被其他 block 写的 buffer 不加 `const`/`__restrict__`；epilogue 只在最终规约后做、每个输出只做一次；原子操作不进热循环。
- 写完立刻读 metadata 和 ISA（skill `09` §5）：VGPR/AGPR/SGPR、spill、LDS、occupancy，热循环里有无 `vmcnt(0)` / `readfirstlane`。

### 第 5 步：恢复对等
- 用区域时间线（`tools/region_stamp.h` + `region_timeline.py`，HIP）或下限探针测每段在融合内的耗时。探针如：去掉等待（结果错，仅计时）、只跑生产段、去掉 epilogue。
- **任何一段在融合内比单独调优慢都是缺陷，先修再做第 6 步。** 常见原因：没带调优配置；claim 顺序破坏复用；寄存器合并致 occupancy 下降；codegen（spill、嵌套循环、条件 load 引入 vmcnt）。

### 第 6 步：融合专属 lever + 重调常数（循环）
每轮按 skill `09` §1：时间线 → 每段下限 → 选关键路径上"实测 − 下限"最大的段 → 查症状表 S1–S13 → 只改一个 lever（编译期开关）→ 成对 A/B → 记录（含"不要再试"）。

优先 lever：A1/A6 等待时先发权重/scale/描述符加载和初始化；G11/G12 最后到达者一轮合并；C2/B4 同 XCD 交接；N2/N4 行内串联、quant 进 epilogue；A10 代数拆分；B6/B11 均衡尾部、切分不规则工作；F1–F12 codegen。

`04` 已验证会输的做法无新理由不再试：额外提前读、跨 XCD 偷任务、grid barrier、"一次 launch"当目标、段已到下限时加深预取/流水、另一 DSL 重写已调优段。

**每个结构 lever 在常数重调后再评估。** 搜索起点含：成员原始配置、第 0 步结构性发现、第 3 步所有候选。按 bucket 扫，耦合常数一起扫（如 claim 顺序 × chunk）。

停止条件（任一，须有证据）：每个 shape `t_fused ≤ t_floor`；连续 2–3 轮收益 < 约 2–3%；下限探针表明到底（如"去掉等待"已 > `t_floor`）；D3/D4 改写全部试过且失败。

### 第 7 步：验收和归因
- 精度：对生产路径，全部 shape、≥ 3 seed、2 次 replay，逐位一致；改变规约顺序时写明容差，并说明单独优化路径是否同一精度档。同输入重复跑必须逐位相同，否则是 bug。
- 能 graph capture/replay；guard 外回退原路径；选路条件只依赖调用时的量。
- 每个 shape 报五列：原链、单独优化、底线、融合第一版、融合最终版；输给底线的 shape 自动选路到底线方案。
- 归因：同一份代码 fusion-off / fusion-on 交替 A/B，区分融合本身收益和 kernel 优化收益。

## 输出

产物在 `kernel_src/_handback/`，由 `e2e_workflow/scripts/fusion_handback.py` 组装：

- 代码：`kernel.*`（模板、selector、配置表）、`bench.py` 等，全部在 `kernel_src/`（唯一可改目录）。
- `kernel_src/_handback/baseline.json`：第 0 步基线和对等底线（每 shape 原链、单独优化、`t_floor`，及结构性发现）。
- `kernel_src/_handback/design.md`：预算、逐边分析、设计空间、每轮记录、探针结果（第 1–6 步）。
- `kernel_src/_handback/ut_result.json`：本区域 UT 结果，至少含 `correctness`（"pass"）、`weighted_speedup`；`shapes: {<sig>: {chain_us, single_opt_us, floor_us, fused_v1_us, fused_final_us}}`；加权汇总、选路表、精度结论、e2e 上限（融合和底线各一）、VGPR/LDS/occupancy。
- `kernel_src/_handback/notes.md`：结论（三选一：全部达标 / 部分达标、其余选路回退 / 融合不可行；"不可行"须附停止条件证据）、交付方案和归因。
- `kernel_src/_handback/support.json`：引擎生效范围；按 shape 选路回退（输给底线的 shape）逐条写进 `refusals`。
- 结论为"融合不可行"时，`kernel_src/` 交付底线方案（单独优化后的成员或原样），不交付更慢的融合。
