#!/usr/bin/env python3
"""Thin wrapper of the freeze_docker package (kernel_workflow/layer/freeze_docker): the self-repairing layer
freeze driver. Same CLI as ``cd kernel_workflow/layer && python3 -m freeze_docker``; docs/freeze_docker.md."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from freeze_docker.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
