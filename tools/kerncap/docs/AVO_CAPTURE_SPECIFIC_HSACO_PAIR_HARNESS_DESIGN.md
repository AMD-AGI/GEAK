# Capture-specific HSACO pair harness：开发设计

日期：2026-07-30

状态：Phase A MVP 已实现并通过 PA 功能验收；隔离 GPU A/A 稳定性验收未通过

## 1. 目标

为一组 ABI-compatible 的 reference/optimized `.co`，根据 realcap capture
生成一个可独立编译、执行和审查的 HIP/HSA 工程：

```text
hsaco_pair_harness/
├── CMakeLists.txt
├── Makefile
├── verify_hsaco.hip
├── kernarg_metadata.cpp
├── kernarg_metadata.hpp
├── kerncap_log.hpp
├── vendor/nlohmann/json.hpp
├── run_harness.py
├── capture/
├── ref.co
└── opt.co
```

生成工程不依赖已安装的 `kerncap-replay`。编译后的 `verify_hsaco` 负责：

- 固定 VA 恢复 realcap memory snapshot；
- 恢复 raw kernarg；
- 通过 HIP Module API 加载 `.co`；
- 使用 HIP events 测量 kernel-only 时间；
- 在同一进程加载 A/B，并执行 persistent ABBA/BAAB。

`run_harness.py` 负责：

- 分别运行 reference/optimized correctness replay；
- byte-compare 所有 captured regions；
- correctness 通过后执行 paired performance；
- 输出统一 JSON 并用进程退出码 fail closed。

## 2. 为什么生成 harness

AVO 的 IR/ASM 优化收益通常只有千分之几到几个百分点。旧 perf 路径在每个
A/B observation 间重新启动进程、初始化 ROCr、建立 VA mapping 和加载 code object，
跨进程 regime drift 可能大于真实优化收益。

生成 harness 的稳定性收益来自 measurement lifecycle，而不是文件名为 `.hip`：

1. A/B module 同进程常驻；
2. mapping、kernarg 和 event 只建立一次；
3. balanced warmup；
4. ABBA/BAAB 抵消单调 drift；
5. restore 在 timed event 外；
6. correctness/perf 使用同一 capture identity。

与当前 generic persistent replay 相比，生成工程主要增加可复现性、可审查性和
可分发性。后续可在生成时固化 dirty-region、output-region 和 kernel-family policy，
进一步减少恢复开销与测量扰动。

## 3. MVP 范围

### 3.1 输入

```bash
kerncap generate-pair-harness CAPTURE \
  --reference ref.co \
  --optimized opt.co \
  --output hsaco_pair_harness
```

约束：

- capture 必须包含 `dispatch.json`、`kernarg.bin`、`kernel.hsaco`、
  `memory_regions.json` 和 `memory/`；
- MVP 要求 `ref.co` 与 `capture/kernel.hsaco` byte-identical；
- optimized HSACO 的 kernel symbol 与 kernarg segment size 在运行时严格校验；
- capture 中若存在需要恢复的有效 module variables，paired perf fail closed。

reference 必须等于 captured baseline，是为了保证 correctness oracle、固定 VA snapshot
与 perf 中的 A 完全一致。后续版本可增加独立 `--paired-reference-hsaco`。

### 3.2 Correctness

流程：

```text
restore capture → launch reference → copy all regions to host
restore capture → launch optimized → copy all regions to host
compare file set, size and bytes
```

MVP 使用 byte-identical 判定。浮点 tolerance、typed output 和只比较 output region
属于后续增强；在缺少参数语义时，全 region byte compare 是最保守的 fail-closed
策略。

### 3.3 Performance

流程：

```text
load A + B once
warmup A, B
ABBA
BAAB
...
```

每个 observation：

- 恢复全部 captured regions；
- event start；
- launch；
- event stop + synchronize；
- 保存 raw ns。

报告包含 per-observation raw samples、block speedup、总体 speedup、min/max/average。
AVO orchestration 继续负责 A/A calibration、bootstrap CI、CV 与 commit gate。

## 4. CLI 与生成工程接口

生成：

```bash
kerncap generate-pair-harness capture \
  --reference ref.co --optimized opt.co -o pair_harness
```

编译：

```bash
cd pair_harness
make
```

运行 correctness + perf：

```bash
./run_harness.py --iterations 300 --blocks 5 --warmup 3 \
  --output result.json
```

仅运行单项：

```bash
./run_harness.py --correctness-only
./run_harness.py --perf-only
```

## 5. Identity 与报告契约

生成时写入 `harness_manifest.json`：

- capture path 与 content identity；
- captured/reference/optimized SHA256；
- dispatch/kernel symbol；
- generator version；
- 默认 benchmark 参数。

运行报告必须回显：

- manifest identity；
- physical GPU identity；
- ROCm/HSA version；
- correctness region count；
- backend=`generated-capture-harness`；
- paired raw/block/statistics。

任何 identity mismatch、ABI mismatch、缺文件、region mismatch 或 launch error都返回非零。

## 6. 构建依赖

生成工程只依赖 ROCm 开发环境：

- HIP runtime；
- HSA runtime；
- amd_comgr；
- CMake 3.22+；
- Python 3.10+（orchestration 与 JSON）。

核心二进制不依赖 kerncap Python package 或已安装的 `kerncap-replay`。

## 7. 分阶段实施

### Phase A：可独立构建的 MVP

- 打包 replay engine source；
- generator、CLI、Python API；
- CMake/Makefile；
- correctness orchestration；
- persistent paired perf；
- 离线生成测试与 PA GPU smoke test。

### Phase B：稳定性增强

- A/A 与 A/B 合并到单一进程；
- block 边界 GPU health；
- dirty-region restore；
- output-region manifest；
- long event window；
- module-variable baseline/candidate 双映射。

### Phase C：AVO 正式接入

- 新增 `generated-harness` perf backend；
- cache key 使用 capture/ref/opt/source hash；
- precommit/final retest 强制 backend identity 一致；
- 隔离 GPU 上与 generic replay、persistent replay 做 A/A 对照；
- 只有 A/A false-positive、CV 和 CI width 达标后才允许 commit-eligible。

## 8. 验收标准

MVP：

- 生成目录在没有 kerncap 安装的环境中可编译；
- PA baseline/optimized 均可 load；
- PA correctness 为 79/79；
- paired JSON 包含 ABBA/BAAB 与 raw samples；
- ABI 或 reference identity 不一致时 fail closed；
- 所有离线测试通过。

正式稳定性验收：

- 同一隔离 GPU、相同 capture、相同 block/iteration；
- 比较旧 replay 与 generated harness 的 A/A log-ratio 标准差；
- 比较 block speedup CV、95% CI width、跨 session 中位数偏移；
- generated harness 不得增加 A/A false-positive；
- 未达到量化阈值前，backend 只能用于 screening，不得直接驱动 AVO commit。

## 9. 2026-07-30 实现与验证记录

已实现：

- `kerncap generate-pair-harness` CLI；
- `Kerncap.generate_pair_harness()` Python API；
- source asset 随 wheel 安装；
- 独立 `CMakeLists.txt`、`Makefile`、`verify_hsaco.hip` 和
  `run_harness.py`；
- generation-time baseline identity 检查；
- runtime ref/opt/capture identity 检查；
- byte-identical correctness；
- persistent HIP ABI ABBA/BAAB perf；
- per-observation raw HIP event samples 和 JSON。

PA capture 功能结果：

- 生成工程可独立 CMake 编译；
- reference 与 optimized 均成功通过 HIP Module API load；
- correctness：79/79 regions identical；
- 2 blocks × 50 iterations 功能烟测完成；
- ABBA block speedup：1.0203；
- BAAB block speedup：1.0157；
- 合并 speedup：1.0180。

以上 perf 数据来自非隔离 GPU，只证明 pipeline 工作，不构成优化收益结论。

## 10. 隔离 GPU 波动性对照实验

实验时间：2026-07-30

实验文件：

- runner：`asm-workflow/backend/compare_hsaco_backend_variance.py`
- raw report：`pa_hsaco_pair_harness_mvp/variance_comparison.json`

契约：

- physical GPU：GPU 4，preflight/final health 均为 healthy；
- 3 sessions；
- 每个 backend 每个 test 共 15 个 ABBA/BAAB blocks；
- 每个 observation 100 launches；
- point estimator：average；
- backend 执行顺序按 session 交替；
- A/A 与 A/B 均测量。

### 10.1 A/A 结果

| 指标 | kerncap replay | generated persistent |
|---|---:|---:|
| speedup estimate | 0.9961 | 0.9902 |
| 95% CI | [0.9868, 1.0080] | [0.9866, 0.9930] |
| block speedup CV | 1.264% | 0.570% |
| session speedup CV | 0.861% | 0.148% |
| absolute bias from 1 | 0.393% | 0.978% |
| CI contains 1 | yes | no |

随机波动方面，persistent harness 将 block CV 降低约 55%，session CV 降低约
83%，CI width 降低约 70%。但是两个完全相同的 HSACO 得到稳定的 0.9902x，
说明双 module 路径存在约 1% 的 module-slot/load-order 系统偏置。

### 10.2 A/B 结果

| 指标 | kerncap replay | generated persistent |
|---|---:|---:|
| speedup estimate | 1.0166 | 0.9928 |
| 95% CI | [1.0038, 1.0196] | [0.9884, 0.9952] |
| block speedup CV | 1.460% | 0.661% |

两个 backend 对候选方向给出相反结论。结合 A/A，raw persistent result 不能作为
候选收益证据；更低的方差并不等于更高的准确度。

### 10.3 Gate 决策

当前 generated harness：

- 可以用于 correctness、诊断和收集 calibration 数据；
- 不可用于 AVO commit/precommit/final acceptance；
- 不能仅通过增大 noise margin 解决，因为偏置具有稳定方向。

下一实现必须增加 reference-first/candidate-first 两种 module load order，并对
forward/reverse log-speedup 对称合成以抵消 slot bias。修复后的 A/A CI 必须包含
1.0，才可重新评估 commit eligibility。
