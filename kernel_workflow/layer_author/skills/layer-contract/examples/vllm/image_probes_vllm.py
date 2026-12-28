#!/usr/bin/env python3
"""EXAMPLE (MKSLIM WP-D2b): the image probes of the Contract draft (moved verbatim out of tools/contract_draft.py,
``IMAGE_PROBES`` / ``IMAGE_PROBE_PACKAGES`` there are these dicts). Each probe is code run in a child process of the
serving image that sets ``v``; ``contract_draft.image_probe`` runs one only when the drafting image is the Freeze image
(framework version + image digest), so a probe that no longer imports on another build is reported, never guessed.

Written for vLLM 0.32.1rc1.dev602+g5d35ce393 (source read at f09d5e30c: vllm/utils/import_utils.py,
vllm/model_executor/layers/mhc.py) and aiter 0.1.26. For another build: find where the framework decides with the
fact (the cited function), copy its import / signature check here, and verify it prints the value the framework uses.
"""
WRITTEN_FOR = {"vllm": "0.32.1rc1.dev602+g5d35ce393 (source f09d5e30c)", "aiter": "0.1.26"}

# OT-A3 / A4: facts of the serving image that no Freeze record holds yet, read by running the framework's
# own probe in a child process (CPU only). Each: the code (it sets ``v``) and where vLLM decides with it.
PROBES = {
    # vllm/utils/import_utils.py:570-587 (the triton_kernels MoE-API generation UnfusedOAITritonExperts uses)
    "triton_kernels_version": "from vllm.utils.import_utils import get_triton_kernels_version as f\nv = f()",
    # vllm/model_executor/layers/mhc.py:34-41 _has_aiter_mhc_fused (its import half; the arch half,
    # is_aiter_found_and_supported's CDNA >= 3, is a deploy_map expression over the gfx fact)
    "aiter_mhc_fused_post_pre": ("try:\n    from aiter.ops.mhc import mhc_fused_post_pre\n"
                                 "    v = callable(mhc_fused_post_pre)\nexcept Exception:\n    v = False"),
    # vllm/model_executor/layers/mhc.py:44-59 _aiter_mhc_op_accepts_norm('mhc_fused_post_pre') (its import /
    # signature half; HAS_AITER_MHC_FUSED_NORM, mhc.py:73): aiter's fused op (or its _fake) takes norm_weight and
    # norm_eps. forward_hip runs the aiter fused kernel with a folded norm only when it holds (mhc.py:79-92, 839-842)
    "aiter_mhc_fused_post_pre_norm": (
        "import inspect\nv = False\ntry:\n    from aiter.ops import mhc as m\n"
        "    for n in ('mhc_fused_post_pre', 'mhc_fused_post_pre_fake'):\n"
        "        op = getattr(m, n, None)\n        if op is None:\n            continue\n"
        "        p = inspect.signature(op).parameters\n"
        "        if 'norm_weight' in p and 'norm_eps' in p:\n            v = True\n            break\n"
        "except (AttributeError, ImportError, TypeError, ValueError):\n    pass"),
}
# the packages (besides the framework) whose installed code each probe reads: a probe is read only when the
# drafting image IS the Freeze image (image digest), since these are versioned apart from vllm
PACKAGES = {
    "triton_kernels_version": ("triton_kernels",),
    "aiter_mhc_fused_post_pre": ("aiter",),
    "aiter_mhc_fused_post_pre_norm": ("aiter",),
}
