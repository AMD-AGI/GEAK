"""MKHAND1 model-build recipe for SGLang 0.5.23.dev20261126+g512127045d (the hand-back gate builds the real model class
on the meta device on the CPU through the declared bind; protocol: ../model_build_lib.py, SGLang part:
../sglang_model_build.py, CPU patches of this process: cpu_patches.py). Another SGLang version: re-check and add a
recipe; never widen VERSIONS untested."""
import os
import sys

VERSIONS = ("0.5.23.dev20261126+g512127045d",)


def matches(name, version):
    return name == "sglang" and version in VERSIONS


if __name__ == "__main__":
    HERE = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.dirname(HERE))
    import sglang_model_build
    sys.exit(sglang_model_build.main(VERSIONS, os.path.join(HERE, "cpu_patches.py"), __doc__))
