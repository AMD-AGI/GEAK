# Set up GEAK V5

Clone the preview and open its main skill in your coding agent.

```bash
git clone --branch geak-x-preview https://github.com/AMD-AGI/GEAK.git
cd GEAK
```

Start at `geakx/SKILL.md`. Describe the workload or share its CI job URL. Tell the agent where to save results, which resources it can use, how much time it has and which metrics to improve. A GPU experiment uses the ROCm and serving environment required by that workload.

The sequential driver and manifest check can be inspected on CPU with Python 3.

```bash
python3 geakx/engine/tools/skill_manifest.py verify-all
python3 geakx/run.py --config geakx/config/smoke_stub.json --dry-run
```

For unattended calls, configure the agent CLI and credentials through `geakx/runners/CONTRACT.md`. Keep credentials outside the checkout. [Run a campaign](../how-to/run-agent.md)
