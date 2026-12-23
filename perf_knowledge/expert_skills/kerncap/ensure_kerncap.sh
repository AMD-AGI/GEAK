#!/bin/bash
# ensure_kerncap.sh — make sure kerncap (this directory) is installed and usable.
#
# Usage: bash perf_knowledge/expert_skills/kerncap/ensure_kerncap.sh [--check-only] [--force]
#   --check-only  never install; only report readiness
#   --force       reinstall from this directory even if a working kerncap exists
#
# kerncap is installed into a private venv ($KERNCAP_VENV, default
# perf_knowledge/expert_skills/kerncap/.venv) layered over the base interpreter's packages, so a shared
# container Python (possibly holding a different kerncap) is never modified.
# Consumers put "$KERNCAP_VENV/bin" first on PATH.
#
# Stdout ends with KERNCAP_PYTHON=<path> and KERNCAP_READY=1, or KERNCAP_READY=0
# (exit 0 / 1). ir / asm / binary Setup must abort unless it sees KERNCAP_READY=1.
set -uo pipefail

KERNCAP_SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KERNCAP_VENV="${KERNCAP_VENV:-$KERNCAP_SRC/.venv}"
export ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
export PATH="$ROCM_PATH/bin:$ROCM_PATH/llvm/bin:$PATH"
BASE_PY="${PYTHON:-python3}"
VPY="$KERNCAP_VENV/bin/python3"

CHECK_ONLY=0
FORCE=0
for a in "$@"; do
    case "$a" in
        --check-only) CHECK_ONLY=1 ;;
        --force) FORCE=1 ;;
        *) echo "ensure_kerncap: unknown arg $a" >&2; echo "KERNCAP_READY=0"; exit 1 ;;
    esac
done

not_ready() { echo "ensure_kerncap: $*" >&2; echo "KERNCAP_READY=0"; exit 1; }

# 1. Native build/runtime dependencies.
command -v hipcc >/dev/null 2>&1 || not_ready "hipcc not found (ROCM_PATH=$ROCM_PATH)"
command -v cmake >/dev/null 2>&1 || not_ready "cmake not found"
command -v "$BASE_PY" >/dev/null 2>&1 || not_ready "$BASE_PY not found"
[ -f "$ROCM_PATH/include/hsa/hsa.h" ] || not_ready "ROCm HSA headers missing under $ROCM_PATH"
ls "$ROCM_PATH"/lib/librocprofiler-sdk.so* >/dev/null 2>&1 \
    || not_ready "rocprofiler-sdk not found under $ROCM_PATH/lib"
# System nlohmann JSON headers (Ubuntu/Debian: nlohmann-json3-dev). Not a ROCm package.
[ -f /usr/include/nlohmann/json.hpp ] \
    || not_ready "nlohmann/json.hpp missing; install nlohmann-json3-dev or json-devel (RHEL/EPEL)"

# 2a. Materialize kerncap/share/pair_harness from src/ only. share/ is generated
#     (gitignored). JSON comes from the system nlohmann package, not a vendored copy.
sync_pair_harness_share() {
    local dest="$KERNCAP_SRC/kerncap/share/pair_harness"
    mkdir -p "$dest"
    local f
    for f in replay.cpp kernarg_metadata.cpp kernarg_metadata.hpp symbol_lookup.hpp kerncap_log.hpp kerncap_read_flush.hpp flush_read.s; do
        cp -f "$KERNCAP_SRC/src/$f" "$dest/$f"
        cmp -s "$dest/$f" "$KERNCAP_SRC/src/$f" || not_ready "failed to sync share asset $f"
    done
}
sync_pair_harness_share

# 2b. Fingerprint of every installed input; a mismatch with the stamp written at
#     install time means the sources changed and kerncap must be reinstalled.
SRC_STAMP="$(cd "$KERNCAP_SRC" && find src kerncap CMakeLists.txt pyproject.toml -type f \
    ! -path '*/__pycache__/*' ! -name '*.py[co]' ! -path 'kerncap/bin/*' ! -path 'kerncap/lib/*' -print0 \
    | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1)"
STAMP_FILE="$KERNCAP_VENV/.kerncap_source_stamp"

# 2. Self-test of the venv's kerncap; exit 3 when it was not installed from here,
#    4 when it was installed from older sources.
selftest() {
    [ -x "$VPY" ] || { echo "no venv at $KERNCAP_VENV"; return 1; }
    PATH="$KERNCAP_VENV/bin:$PATH" "$VPY" -I - "$KERNCAP_SRC" "$KERNCAP_VENV" <<'PY' || return $?
import filecmp, json, os, subprocess, sys
from importlib import metadata
src, venv = (os.path.realpath(p) for p in sys.argv[1:3])
import kerncap
import kerncap.pair_harness as ph
if not os.path.realpath(kerncap.__file__).startswith(venv + os.sep):
    sys.exit(f"kerncap resolves outside the venv: {kerncap.__file__}")
for name, _ in ph._SOURCE_ASSETS:
    used = ph._source_asset(name)
    want = os.path.join(src, "src", name)
    if not filecmp.cmp(used, want, shallow=False):
        print(f"installed pair-harness asset {used} differs from {want}")
        sys.exit(4)
from kerncap import _get_lib_path, _get_replay_path
lib, replay = _get_lib_path(), _get_replay_path()
for p in (lib, replay):
    if not (p and os.path.isfile(p)):
        sys.exit(f"missing native artifact: {p}")
if not os.access(replay, os.X_OK):
    sys.exit(f"kerncap-replay not executable: {replay}")
cli = os.path.join(venv, "bin", "kerncap")
for argv in ([cli, "--version"], [cli, "generate-pair-harness", "--help"]):
    r = subprocess.run(argv, capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        sys.exit(f"{' '.join(argv)} failed: {r.stderr.strip()[:300]}")
origin = ""
try:
    url = json.loads(metadata.distribution("kerncap").read_text("direct_url.json") or "{}").get("url", "")
    origin = os.path.realpath(url[len("file://"):]) if url.startswith("file://") else url
except Exception:
    pass
print(f"version={kerncap.__version__} lib={lib} replay={replay} origin={origin}")
sys.exit(0 if origin == src else 3)
PY
    [ "$(cat "$STAMP_FILE" 2>/dev/null)" = "$SRC_STAMP" ] \
        || { echo "sources changed since install (stamp mismatch)"; return 4; }
}

ready() {
    echo "ensure_kerncap: ok ($1)"
    echo "KERNCAP_PYTHON=$VPY"
    echo "KERNCAP_READY=1"
    exit 0
}

# When the base interpreter is itself a venv, --system-site-packages skips its
# packages; append them after the private site-packages. addsitedir also runs the
# base .pth files, so editable installs there (e.g. triton for the IR lane) resolve.
base_site_pth() {
    local base_site vsite line
    base_site="$("$BASE_PY" -c 'import sys, sysconfig; print(sysconfig.get_paths()["purelib"] if sys.prefix != sys.base_prefix else "")')"
    [ -n "$base_site" ] || return 0
    vsite="$("$VPY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')" || return 1
    line="import site; site.addsitedir('$base_site')"
    [ "$(cat "$vsite/zz_geak_base_site.pth" 2>/dev/null)" = "$line" ] && return 0
    [ "$CHECK_ONLY" -eq 1 ] && return 1
    echo "$line" > "$vsite/zz_geak_base_site.pth"
}

[ -x "$VPY" ] && { base_site_pth || not_ready "base site-packages link in $KERNCAP_VENV is stale"; }
OUT="$(selftest 2>&1)"; RC=$?
[ "$RC" -eq 0 ] && [ "$FORCE" -eq 0 ] && ready "$OUT"
[ "$CHECK_ONLY" -eq 1 ] && not_ready "kerncap in $KERNCAP_VENV is missing, foreign or stale vs $KERNCAP_SRC: $OUT"

# 3. Create the venv (inheriting the base interpreter's packages) and install
#    from this directory, the only supported source.
if [ ! -x "$VPY" ]; then
    echo "ensure_kerncap: creating venv $KERNCAP_VENV" >&2
    "$BASE_PY" -m venv --system-site-packages "$KERNCAP_VENV" >&2 \
        || not_ready "cannot create venv $KERNCAP_VENV"
fi
base_site_pth || not_ready "cannot link base site-packages into $KERNCAP_VENV"

echo "ensure_kerncap: installing from $KERNCAP_SRC into $KERNCAP_VENV" >&2
PIP_ARGS=()
if "$VPY" -c "import scikit_build_core, setuptools_scm" >/dev/null 2>&1; then
    PIP_ARGS+=(--no-build-isolation)
fi
SETUPTOOLS_SCM_PRETEND_VERSION=0.1.0 SETUPTOOLS_SCM_PRETEND_VERSION_FOR_KERNCAP=0.1.0 \
    "$VPY" -m pip install --quiet --disable-pip-version-check --ignore-installed --no-deps \
    "${PIP_ARGS[@]}" "$KERNCAP_SRC" >&2 \
    || not_ready "pip install $KERNCAP_SRC failed"
"$VPY" -c "import numpy, jinja2, click" 2>/dev/null \
    || "$VPY" -m pip install --quiet --disable-pip-version-check "$KERNCAP_SRC" >&2 \
    || not_ready "kerncap dependencies unavailable"

echo "$SRC_STAMP" > "$STAMP_FILE"
OUT="$(selftest 2>&1)" || not_ready "post-install self-test failed: $OUT"
ready "$OUT"
