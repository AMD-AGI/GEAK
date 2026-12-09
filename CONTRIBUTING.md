# Contributing to GEAK V5

For this preview, branch from `geak-x-preview` and target that branch in the pull request. The [project contribution guide](https://github.com/AMD-AGI/GEAK/blob/main/CONTRIBUTING.md) covers the upstream branching, review, release and issue policies.

## Where to contribute

- Start changes to GEAK-X with [PRINCIPLES.md](geakx/PRINCIPLES.md). Each [module](geakx/stages/README.md) owns its contract and acceptance criteria.
- Keep standalone skills in [GEAK Omni](geak-omni/README.md), one directory per skill. Its `SKILL.md` describes when to use it and how to verify the result.
- Keep historical measurements and checksum anchors with their provenance. Add interpretations in [Brain's experience library](geakx/brain/experience/README.md).
- Document user-facing changes in [the V5 guide](docs/index.rst). Follow the existing naming and formatting conventions in the affected directory.

## Local checks

Run these from the checkout root in a Python environment with the CPU test dependencies.

```bash
python3 -m pip install pytest pyyaml numpy requests
python3 geakx/engine/tools/skill_manifest.py verify-all
python3 geakx/run.py --config geakx/config/smoke_stub.json --dry-run
python3 -m pytest --import-mode=importlib geakx/engine geakx/stages
```

To build the published documentation:

```bash
python3 -m pip install -r docs/sphinx/requirements.txt
python3 -m sphinx -b html docs /tmp/geak-v5-docs
```

Describe the behavior change, how you tested it and any checks that need a real runtime in your PR. Use conventional commit messages, reference the related issue and follow the project's maintainer review requirements. Claims about serving performance need a controlled comparison under the same workload, quality and resource constraints.

Keep credentials outside the repository. See [Security](SECURITY.md) for vulnerability reporting. Contributions are subject to the [Apache 2.0 license](LICENSE.md) and the project's rules for customer IP and confidential information.
