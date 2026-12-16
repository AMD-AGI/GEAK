#!/usr/bin/env bash
# Build and run every gfx950 part test; exit non-zero if any fails. Needs gfx950 GPUs; the 4-GPU tests are skipped
# (and reported) with fewer than 4 visible devices.
#   bash run_all.sh            # binaries under ${TMPDIR:-/tmp}/gfx950_parts
set -u
here="$(cd "$(dirname "$0")" && pwd)"
out="${TMPDIR:-/tmp}/gfx950_parts"
mkdir -p "$out"
ngpu=$(rocm-smi --showid 2>/dev/null | grep -c '^GPU\[' || echo 0)
fail=0
for t in "$here"/test_*.hip "$here"/../attn/tests/t_*.hip; do
  name=$(basename "$t" .hip)
  case "$name" in
    test_slice_allreduce|test_dispatch_plan)
      if [ "$ngpu" -lt 4 ]; then echo "SKIP $name (needs 4 GPUs)"; continue; fi ;;
  esac
  if ! hipcc --offload-arch=gfx950 -O3 "$t" -o "$out/$name" >"$out/$name.build.log" 2>&1; then
    echo "FAIL $name (build, see $out/$name.build.log)"; fail=1; continue
  fi
  if timeout 900 "$out/$name" >"$out/$name.log" 2>&1; then echo "PASS $name"
  else echo "FAIL $name (see $out/$name.log)"; fail=1; fi
done
exit $fail
