# 配置感知的算子家族优化：跨配置复用与多策略选择

设计提案。基线代码：`feature/config-aware-operator-family` 分支的 `6694b3ae`。

GEAK 在代表配置上搜索，再把生成的候选实现放到其他兼容配置上复测。每轮根据当前 workload 的算子契约、明确指定或实际观测的配置和实测结果，动态生成分派清单（manifest）。多个签名可以共享一个实现，同一配置下可区分的输入也可以通过一个入口选择不同内核。

```mermaid
flowchart LR
  inventory[Config inventory] --> partition[Contract partitions]
  partition --> reps[Representatives]
  partition --> freeze[Sibling freeze jobs]
  reps --> generate["Generation lanes (kernel_lane.js)"]
  generate --> exportStep["Export and generality check"]
  exportStep --> replay[Replay batches]
  freeze --> replay
  replay --> gaps[Gap filling]
  gaps -->|"new lane if budget permits"| generate
  replay --> selection[family_selection.json]
  selection --> manifest[dispatch_manifest.json]
```

## 基线版本 `6694b3ae` 的行为与设计参考

GEAK 的规划器已经可以用 `shared_kernel`、`per_signature` 或 `internal_buckets` 描述分组。调度器会把分组建议传给组内每个配置，但仍为每个配置分别启动完整的 `kernel_lane.js`。多块 GPU 可以让这些任务并行执行，每个配置仍要消耗各自的搜索预算。对于优化成功的配置，当前实现目录（catalog）只记录一份相对于该 lane 工作区的补丁。要判断这份实现能否复用于其他配置，还缺少可在其他配置上运行的候选实现，以及与给定的当前部署实现（incumbent）在同一条件下测得的延迟数据。[算子家族调度器](../kernel_workflow.js) · [规划器](../roles/operator_family_planner.md)

Artemis 为四个预设 workload 维护固定的算子 manifest。本计划只借鉴其中两种分派关系：多个签名可指向同一入口，一个入口可选择多种策略。GEAK 的工作流、性能对照和验收测试只使用当前 workload 的输入及 GEAK 自身生成的产物，不导入或复用 Artemis 的 manifest、已生成的算子配置、内核或调优参数。 [静态分派清单](https://github.com/amd-wangfan/artemis-kernel-integrations/blob/05a1a9c53f8d6aca1985dda05e1da423e45e9bf1/src/kernel_packs/profiles/qwen3_coder_fp8_tp4_gfx950/bf16_gemm.json#L6)（私有仓库，需要访问权限）

## 建议的工作流程

| 阶段 | 实施方式 | 验证依据或产出 |
| --- | --- | --- |
| 1. 根据输入契约划分分区 | 读取算子家族规格（见[输入与预算](#输入与预算)）及其配置元数据，按算子 ABI、目标设备、精度、契约层面的布局语义和计算图契约划分分区。分区是确定性的硬边界。同时遵守各配置的后端和任务约束。导出实现时必须能确定其分派签名。 | 计划列出分区、配置 ID、权重、优先级和预算。分区只用于安排试验，后续复测确定实际覆盖。 |
| 2. 选择代表配置 | 对每个分区的配置及权重应用下文的冷启动规则，再调用一次规划器，为代表配置提出算法、适用配置 ID 和依赖的运行时特征。规划器可以在一个分区内部提出算法子组，这些子组仅供参考，不得跨越分区边界。同一配置可以参与多种策略的验证。 | 在预算内安排 GEAK 生成任务，每个任务收到代表配置和入口必须支持的其他签名。 |
| 3. 生成并打包候选实现 | 家族调度器将同分区的其他签名传给代表配置的 `kernel_lane.js`。所有后端共用 `kernel_package` 导出接口。工具按已验证的 Git 基线和补丁重建实现，打包入口和依赖文件。若最远的适用配置未通过正确性检查，候选标为 `shape_specialized`，仅保留原配置的复测资格。 | 成功时得到可移植的候选、入口、构建标识和摘要，失败时记录原因。 |
| 4. 固定其他配置的测试条件 | 对没有生成 lane 的每个配置，只运行 `kernel_lane.js` 的 Setup 和 Benchmark 阶段：固定 oracle、用例和计时规程，并多次测量框架默认实现（stock）的基线。不运行任何搜索或修改代码的优化智能体。具备 incumbent 适配器后，同时测量当前部署实现。这些任务与阶段 3 并行执行。 | 每个配置产出固定的测试程序、带波动的逐用例基线，以及[容差](#容差)中定义的噪声带。 |
| 5. 批量复测候选实现 | 在干净工作区绑定 GEAK 候选，确认实际执行的源码，先验证正确性，再按该配置已固定的规程计时。用同一规程测量该 workload 的默认实现（stock）和该配置上一次由 GEAK 选中的实现（如有）。与 incumbent 的比较依赖 incumbent 适配器，在其实现之前，该比较与当前实现一样标记为 `unavailable`。 | 每个尝试过的“候选实现 × 配置 × 用例”在 `family_selection.json` 中记录一行，或记录失败原因。工作流只接收文件路径和摘要。 |
| 6. 把剩余预算用于覆盖不足之处 | 先在代表用例和边界用例上测试可能适用的候选实现，再把表现好的实现推广到拟发布的每个精确配置，逐一验证。预算允许时，才为尚未覆盖或出现性能回退的配置中优先级最高的一项启动新的生成任务。按产物、用例、oracle、硬件与运行时环境、计时规程缓存测量结果。 | 每个配置都给出基于实测的选择，或说明保留当前部署实现或框架默认实现的原因。报告标明尚未测试的组合。规划无效或任务失败后的补救任务也计入 lane 上限。 |

### 输入与预算

每次算子家族运行都采用共享搜索：代表配置生成、固定其他配置的测试条件、复测和补充搜索。家族规格包含以下字段：

| 拟议字段 | 含义 |
| --- | --- |
| `family_id`、`operator` | 家族标识。`family_id` 是 `[A-Za-z0-9._-]` 标识符。 |
| `target` | 预期的 `gfx` 标识和目标。每条 lane 仍在本机核实真实设备。 |
| `deployment.signature_axes` | 签名轴名称，例如 `["M","N","K"]`。 |
| `defaults` | 所有配置共享的 lane 设置：`mode`、`target_language`、每条 lane 的 `budget`、`task`、`gpu_mode`、`gpu_ids` 和知识库开关。 |
| `initial_lanes` | 每个分区起始的代表配置生成 lane 数，默认 1。各分区之和不得超过 `max_lanes`。 |
| `max_lanes` | 整个家族完整运行 `kernel_lane.js` 的次数上限，包括初始、补充和补救 lane。默认为 `initial_lanes` 之和的两倍。 |
| `replay_budget` | 复测任务数上限。一个任务表示在一个配置的全部固定用例上运行一个候选。默认为配置数的三倍。 |
| `configs[].id` | 唯一且稳定的配置 ID（见[新算子首次接入时如何分组](#新算子首次接入时如何分组)）。 |
| `configs[].kernel_path`、`configs[].op_spec` | 源码绝对路径和算子描述。生成 lane 从这里开始，固定测试条件的任务据此构建 oracle 和用例。 |
| `configs[].signature` | 在 `deployment.signature_axes` 上的精确取值。导出和分派时必需。 |
| `configs[].signature_ranges` | 可选，每个轴一个 `[lo, hi]` 区间。仅作为元数据记录，不用于分派。 |
| `configs[].contract` | `semantics` 和 `graph` 两个对象。分区时作为硬边界。 |
| `configs[].overrides` | 按配置覆盖 `defaults`。该配置获得生成 lane 时生效。 |
| `configs[].incumbent` | 当前部署的实现，具备 incumbent 适配器后参与测量。 |
| `configs[].workload_weight`、`configs[].weight_source` | 相对调用频率或重要程度，及其来源，例如调用计数、测试用例表或调用方估计。 |
| `configs[].priority` | 补充和补救 lane 的整数排序依据。 |

[当前的家族输入校验](../kernel_workflow.js)

每条生成 lane 按单独运行 lane 时的方式消耗自己的 `budget`。固定测试条件的任务每个配置只运行一次，不计入上述两个上限。命中缓存的测量不消耗复测预算。“预算允许”开新 lane 的条件是：已启动的 lane 少于 `max_lanes`，并且剩余的 `replay_budget` 足以在目标配置及其适用的其他配置上复测新候选。未用完的复测预算不能折算成 lane。

`workload_weight` 决定代表配置的选择顺序。`priority` 决定补充和补救 lane 的顺序，平局时依次按权重和配置 ID 决定。只有当分区内至少两个配置具有不同的非空权重，且规格记录了 `weight_source` 时，权重才算能区分配置，否则使用无权重规则。在使用权重的分区中，缺失的权重按 0 计。

### 容差

下文所有比较都使用同一个按配置计算的噪声带 \(\varepsilon_c\)：

- 在固定规程下至少测量 stock 基线 \(r\) 次，默认 \(r = 3\)。
- \(\varepsilon_c = \max(\text{min\_improve},\ k \cdot \mathrm{CV}_c)\)，其中 \(\mathrm{CV}_c\) 是这些重复测量的变异系数，默认 \(k = 2\)。[`kernel_lane.js`](../kernel_lane.js) 中 `min_improve` 默认为 0.02。
- 参照实现在可测量时取 incumbent，否则取 stock。
- 候选耗时低于 \(t_\text{ref} \cdot (1 - \varepsilon_c)\) 时，视为**优于**参照实现。
- 候选耗时高于 \(t_\text{ref} \cdot (1 + \varepsilon_c)\) 时，视为**明显回退**。
- 两个候选的耗时相对较快者相差不超过 \(\varepsilon_c\) 时，视为**等价**。

在 `family_selection.json` 中按配置记录 \(r\)、\(k\) 和 \(\varepsilon_c\)。

### 新算子首次接入时如何分组

1. **先取得配置清单。** 由调用方提供 `family_spec.configs[]`，其中每条记录都要有唯一的 `id`；GEAK 也可以从算子的测试用例表、模型形状清单或已有调用记录导入配置，无需先跑一遍 GPU 性能测试。只有符号形状时，应由调用方给出关心的取值或采样规则，并记录清单的来源和覆盖范围。
2. **用配置元数据确定 ID。** 优先保留调用方给出的 ID。缺少 ID 时，建议对家族、目标、输入签名和会改变配置含义的契约字段做规范化，再生成稳定 ID。导入时检测重名冲突。配置在列表中的顺序、所属分区和最终胜出的策略都不参与 ID 计算，便于后续重新分组并沿用历史记录。
3. **先按必须满足的条件分区，再选代表。** 从算子接口、输入元数据和测试规约中读取输入输出类型、量化方式、布局约束、状态更新及计算图要求。由算子规格或适配器声明哪些轴允许变化，例如 GEMM 的 `M`；这些轴保留在每条配置的签名中。关键字段缺失时，先从源码或输入描述补齐，仍无法确定的配置单列待核实。形状大小、工作负载权重和可能的算法切换点只用于挑选代表。无历史数据时按下节的冷启动规则选择。
4. **通过复测建立覆盖关系。** 分区是调度单位，不代表覆盖结论。在代表配置上搜索，在满足前置条件的其他配置上复测候选；只有当高优先级配置正确性失败或出现明显回退且预算允许时，才为其补开一条 lane。每个配置通过自己的正确性和性能检查后，才写入最终分派清单。下一节给出完整示例。

### 冷启动时如何选出第一批代表配置

以下是建议的默认规则。选择器读取同一分区的配置描述和初始 lane 预算，不需要运行内核。规划器可以提出算法，但代表配置的选择应能从输入重现。

1. **定义配置之间的距离。** 只使用组内会变化、且算子接口能解释的特征，例如 GEMM 的 `M,N,K`。尺寸轴取 \(\log_2 x\)，若该轴包含 0 则取 \(\log_2(x + 1)\)，然后在分区内按该轴的最小值和最大值缩放到 0 至 1，使尺寸翻倍具有一致的含义。已有明确语义的类别特征可按相同取 0、不同取 1 编码。忽略常量轴，对各特征距离取平均。若算子尚无专用规则，就从规格中已命名的形状轴开始。配置 ID 只用于稳定地打破平局。
2. **按预算选择。** 权重能区分配置时（见[输入与预算](#输入与预算)），先选权重最高的一项。否则，只有一个名额时，选到分区内其他点平均距离最小的实际配置；至少有两个名额时，先选距离最远的一对。还有初始名额时，每次选到已选集合的最近距离最大的配置。同一代表只选一次，补救预算留给后续复测。
3. **用例子检查选择。** 假设新 BF16 GEMM 的 `N,K`、布局和目标设备一致，已知 `M ∈ {1,2,4,8,16}`，构成一个分区。若只有 `M` 变化，取对数后的坐标依次为 0、1、2、3、4。完全没有历史数据时，一个名额选中央的 `M=4`，两个名额选两端的 `M=1,16`。如果调用记录表明 `M=8` 最常见，两个名额则依次选 `M=8,1`。只有实际调用频率或既有算子证据才能支持“常用尺寸”的判断。
4. **用复测修正选择。** 端点覆盖既定尺寸跨度，无法预测中间的性能突变。接上例，用 `M=8` 和 `M=1` 的候选复测 `M=2,4,16`。若某候选仅支持偶数 `M`，就按其前置条件筛选复测对象；若 `M=16` 正确性失败或出现明显回退，只对该配置尝试另一个候选，必要时使用预留 lane。在计划中记录特征、权重来源、所选 ID 和选择理由，并用无 GPU 的测试覆盖上述预算与平局情形。

### 多个配置如何共用一个方案

拟新增的 `family_selection.json` 记录候选与配置的多对多测量结果，包括失败和落选记录。GEAK 据此为当前 workload 生成 `dispatch_manifest.json`，每个通过验证的分派键对应一个 GEAK 入口，多条记录可引用同一产物、哈希和入口。在开新 lane 前，可先用当前 workload 复测 GEAK 自身生成过的候选。

| 拟议字段 | 含义 |
| --- | --- |
| `candidate_id`、`artifact` | 候选标识、产物哈希和入口。 |
| `config_id`、`case_id` | 本次测量的组合。 |
| `status`、`reason` | `pass`、`fail_correctness`、`fail_build`、`precondition_skip`、`shape_specialized` 或 `error`，并附原因。 |
| `latency` | 在固定规程下的中位耗时、重复次数和波动。 |
| `reference` | 同一规程下 stock 与 incumbent 的耗时，或 incumbent 不可用的原因，以及 \(r\)、\(k\)、\(\varepsilon_c\)。 |
| `harness` | oracle 哈希、测试程序源码哈希、计时口径、硬件与运行时标识。 |

对于现有 GEAK 补丁，先根据各补丁记录的基线版本重建候选实现，导出可运行的源码，再按哈希和入口去重。在不同签名上胜出的不同内核保持为独立产物，由清单把每个签名映射到各自的产物。只有当同一签名下的多种策略需要按运行时条件分派时，才生成公共入口（见[一个配置内如何选择多种策略](#一个配置内如何选择多种策略)）。

将 Python 入口及其私有模块放在同一个独立目录（通常为 `kernel_src/`）。`kernel.zip` 包含入口声明及完整目录，摘要覆盖相对路径和文件内容。复测和分派在独立命名空间加载同一份包。工作区根目录下的独立 Python 模块仍按单文件导出。已指定的 `target_language` 约束候选生成和复用，新增后端无需注册导出适配器。使用相同契约和 `initial_lanes: 1` 时，三个配置冷启动默认只生成一个代表，另外两个仅固定基线。若需严格限制只生成一次，可设 `max_lanes: 1`。[配置示例](../README.md#shared-search-with-multiple-source-files)

在同一配置、同一计时口径下重复测量绝对延迟，对正确性达标的候选实现排序。只有当候选按[容差](#容差)的定义优于实测的 incumbent 时，才替换已经部署的特化实现。缺少可比数据或候选未优于 incumbent 时，保留当前部署实现。在等价的新候选中，优先选用已经服务于其他配置的实现，并记录共享实现给每个配置带来的性能代价。即使家族平均性能良好，只要合并会导致某个配置明显回退，就应放弃该次合并。

首版按精确签名分派。GEAK 分派器先核对目标环境、契约和签名，未覆盖的调用走该 workload 的兼容默认路径。`signature_ranges` 仅作为元数据，不用于分派。后续要支持区间分派，须明确实现对区间的支持并验证端点、内部点和不规则尺寸，优先匹配精确签名，并拒绝重叠区间。

### Workload manifest 的生成与更新

每轮从当前 workload 的 `family_spec`、提取任务的用例元数据或实际调用记录中整理算子和配置。由任务或适配器提供 ABI、签名轴、目标环境、oracle、计时入口和兼容的默认实现。新 workload 通过同一接口接入，无需预设模型名单。若新算子的 ABI 缺少适配器，可以先登记配置并走默认路径，待具备绑定与复测能力后再发布优化入口。[GEAK 任务与算子家族输入](../README.md)

| 拟议字段 | 含义 |
| --- | --- |
| `schema_version`、`workload_id`、`revision` | 清单格式和当前 workload 的快照标识。 |
| `families` | workload 声明的算子标识、目标环境、契约和签名轴。 |
| `artifacts` | GEAK 产物 ID、入口、源码哈希和构建标识。 |
| `entries` | 将算子家族、目标、契约及精确签名映射到产物和验证证据。 |
| `fallback` | workload 的默认入口及其适用契约。 |

workload 变化时，先与上一版配置清单对比。对新增签名优先复测已有且适用的 GEAK 候选，再决定是否开新 lane。仅当产物、用例、oracle、目标与运行时环境、计时规程都匹配时才复用测量记录。契约或环境变化时重新验证受影响的条目，已移除的配置退出新版清单。完整验证新快照后再切换版本。未命中的签名可以进入下一轮优化，请求路径上无需启动生成任务。

GEAK 以一个小型 Python 加载器的形式提供分派器，由 workload 导入。加载器读取一个已验证的清单版本，核对目标、契约和签名，返回对应条目的入口或兼容的默认路径。把加载器集成到模型仓库不在本提案范围内。

### 一个配置内如何选择多种策略

两种策略可以竞争**同一个精确签名**。如果每次调用在运行时可观察到的相关特征都相同，就保留两种策略的测量结果，离线选定其中一种。如果同一配置包含在运行时可以区分的用例，则可以在同一入口内分派。例如，某个 GEMM 契约同时允许连续输入和带步长的非连续输入，它仍属于一个分区；即使 `M,N,K` 相同，也可以根据实际布局和对齐情况，选择针对对齐输入的快速路径或通用内核。分支条件必须在分派时可观察、判断开销低，并符合计算图契约。基准测试中的用例标签不能充当运行时分支条件。

GEAK 目前按综合得分阈值保存和验证候选实现。某个内核即使在一个用例上最快，也可能因综合得分偏低，在进入集成环节前就被丢弃。在家族 lane 中，应保留少量在个别用例上有潜力的候选实现，分别独立验证，留下优势互补的策略。通过明确的分支条件把它们组合为一个入口，并提供有效的默认路径。随后按原始用例和权重，**通过最终入口**重新验证正确性和性能，覆盖分支条件的边界和回退路径。这样既能计入分派开销，也能确认实际执行了哪个分支。只有当组合实现按[容差](#容差)的定义优于每个单独保留的策略时才可发布。[Lane 的验证与集成](../kernel_lane.js)

## 实施顺序与试点

1. **实现 workload 接入、固定其他配置的测试条件和可移植复测。** 使用 GEAK 任务、其默认实现和调用方给定的用例构造新测试 workload，从空 manifest 启动。在代表配置上生成候选，固定另一配置的测试条件，导出入口并完成通用性检查，然后在该配置上复测。增加 incumbent 适配器，在固定的 oracle 下运行给定的当前部署实现。覆盖源码绑定、哈希不匹配、契约不兼容、`shape_specialized` 拒绝和未观测签名。[GEAK 源码绑定](../scripts/workspace_sources.py)
2. **实现代表配置调度和 GEAK manifest 生成。** 把家族调度器中“每个配置一条 lane”的循环替换为共享搜索，并让规划器在分区内部提出策略。通过 GEAK 分派器加载导出的 manifest，实际调用所选产物。测试多个候选适用同一配置、任务失败、`max_lanes` 和 `replay_budget` 耗尽、权重能否区分配置及选择可复现性。第二轮加入新配置，验证按需复测并生成新版清单。[调度器回归测试](../scripts/test_config_aware.js)
3. **保留多种策略，并按运行时条件组合。** 对由家族调度器启动的 lane，调整 `kernel_lane.js` 中 engineer 保存候选实现的规则、验证前的筛选逻辑和集成器。增加两组测试。第一组中，两个候选在同一签名的不同用例上分别胜出，预期组合入口胜出。第二组中，判断分支的开销使单一策略更快，预期保留单一策略。
4. **衡量搜索成本并验证跨 workload 适用性。** 用独立构造的 GEAK GEMM 任务提供六个形状。在起始源码、缓存、GPU、用例、每条 lane 预算和计时规程一致时，比较当前实现按配置运行的六条 lane 与共享搜索的两条初始 lane 加至多一条补充 lane。记录总 token、端到端耗时、生成、固定测试条件与复测各自的 GPU 时间、产物数，以及各形状相对按配置运行的 lane 和该 workload 默认实现的延迟。按[容差](#容差)判断，单列回退配置。然后实现归约算子的导出适配器，在签名轴不同的归约 workload 上重复同一流程。验收要求只凭该 workload 的输入和 GEAK 生成的产物，生成独立 manifest 并正确分派。

试点成功的标准是总 token 和总 GPU 时间下降（计入生成、固定测试条件、复测、打包和最终入口分派），同时每个发布的分派键都通过自身的 oracle，且相对按配置运行的 lane 和该 workload 默认实现没有明显回退。同时报告端到端耗时。共享搜索的生成、固定测试条件、复测和补充搜索是相互依赖的阶段，当 GPU 数不少于配置数时，其端到端耗时可能超过完全并行的按配置 lane。只有当 GPU 池小于配置数时，端到端耗时才作为成功标准。

## 实现现状

共享搜索用于 `config_aware`。只有在冻结用例完整、正确性与计时均有实际执行入口的凭据，并确认硬件与运行时身份后，调度器才发布精确匹配条目。无需 GPU 的回归测试覆盖选择与发布逻辑。

| 阶段 | 位置 |
| --- | --- |
| 输入校验、分区、代表配置、预算、分批复测、选择、补充搜索、组合决策、manifest 与报告 | [`family_search.py`](../scripts/family_search.py) `step`；[`kernel_workflow.js`](../kernel_workflow.js) 只执行每一步返回的 lane 和 agent |
| 仅固定测试条件的 lane（`stop_after: "benchmark"`）、重复测量 baseline、逐用例候选（`family_siblings`） | [`kernel_lane.js`](../kernel_lane.js)，[`benchmark_engineer.md`](../roles/benchmark_engineer.md) 的 `PHASE=repeat_baseline` |
| 导出与通用性检查 | [`family_exporter.md`](../roles/family_exporter.md)，[`family_tools.py`](../scripts/family_tools.py) `export` |
| 复测 | [`family_replayer.md`](../roles/family_replayer.md)，`family_tools.py run-bound` 与 `identity` |
| 带守卫的组合 | [`strategy_composer.md`](../roles/strategy_composer.md) |
| 解析器 | [`geak_dispatch.py`](../scripts/geak_dispatch.py) |
| 测试 | [`test_config_aware.js`](../scripts/test_config_aware.js)、[`test_family_lane.js`](../scripts/test_family_lane.js)、[`tests/test_family_search.py`](../scripts/tests/test_family_search.py)、[`tests/test_family_tools.py`](../scripts/tests/test_family_tools.py) |

`family_spec` 之外的调用参数：`prior_manifest`（同一 `workload_id` 的上一版 manifest，已解析的对象）、`noise_k`（\(k\)，默认 2）、`noise_repeats`（\(r\)，默认 3）和 `min_improve`。

已部署的 Python 包或单文件实现要求提供部署文件、内容摘要、工作区内的源码路径和入口函数。替换前需按相同的冻结规程验证并测量两个实现。无法测量已部署实现时保留 incumbent。每版 manifest 保存所选产物的独立副本。复用先前结果时须核对执行凭据的版本、入口、构建环境、冻结用例、计时规程、硬件和运行时。旧版产物可通过重新执行获得新的凭据。

上述六种 GEMM 形状和独立归约算子的实验属于外部 GPU 验收。仓库内的回归测试在 CPU 上验证家族调度、产物复测、发布与精确分派。

## 非目标与待定问题

非目标：

- 区间分派。在满足上文的区间要求之前，条目保持精确匹配。
- 把分派器集成到模型仓库。
- 需要独立原生构建流程或二进制加载的产物，以及不同指定后端之间的竞争。
- 复用 Artemis 的 manifest、内核或调优参数。

待定问题：

- 调用方未给出关心的取值时，符号形状的采样策略。
- 默认值 \(r = 3\) 和 \(k = 2\) 在噪声较大的小形状基准上是否适用。
- 当分区数超过 `max_lanes` 允许的数量时，如何分配 `initial_lanes`。
- 默认的 `max_lanes` 和 `replay_budget` 是否适合配置或分区很多的家族。
