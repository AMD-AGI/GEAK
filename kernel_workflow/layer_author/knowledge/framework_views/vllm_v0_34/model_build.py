"""MKHAND1 model-build recipe for vLLM 0.34.1rc1.dev173+g5aea30579.rocm100 (the hand-back gate builds the real model class on the meta device
on the CPU through the declared bind; protocol: ../model_build_lib.py, vLLM part: ../vllm_model_build.py, CPU patches of
this process: cpu_patches.py). Another vLLM version: re-run the mkhand1 probe steps for it (cpu patches: what the
import queries; the draft build path of its speculative worker) and add a recipe; never widen VERSIONS untested."""
import os
import sys

VERSIONS = ("0.34.1rc1.dev173+g5aea30579.rocm100",)
READER = "../vllm_v0_32/step_view.py"   # the reference context reader (checked on 0.32 and 0.34: README)


def matches(name, version):
    return name == "vllm" and version in VERSIONS


if __name__ == "__main__":
    HERE = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.dirname(HERE))
    import vllm_model_build
    sys.exit(vllm_model_build.main(VERSIONS, os.path.join(HERE, "cpu_patches.py"), __doc__))
