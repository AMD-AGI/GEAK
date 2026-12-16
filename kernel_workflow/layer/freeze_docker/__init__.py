"""freeze_docker: a self-repairing driver of the layer freeze (freeze_plan -> init / from-kf -> freeze_layer run ->
verify_freeze), in a sibling container (``--docker``) or in the current image (``--in-place``).

A failed attempt is classified against ``signatures.json``; a config-level repair re-runs ``init`` / ``from-kf``
with other parameters and resumes ``freeze_layer.py run --from STEP``; a code-level repair patches a GEAK overlay
under the run dir (never the source repo) and records the patch under ``<run>/harness_patches/``. Every attempt
goes into ``<run>/freeze_docker_report.json``. See ``kernel_workflow/layer/docs/freeze_docker.md``.

CLI: ``cd kernel_workflow/layer && python3 -m freeze_docker --help`` (or ``scripts/freeze_docker.py``).
"""

SCHEMA_REPORT = "freeze_docker.report/1"
SCHEMA_PATCHES = "freeze_docker.patches/1"
DEFAULT_IMAGE = "vllm/vllm-openai-rocm:nightly-rocm101-70b67cf80585b671b57ea748232ff6c68e7ba4d7"
