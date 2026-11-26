#!/usr/bin/env bash
# Builds the USearch v3 Python package from a chosen commit of this repository,
# outside the checkout, so the working tree is never modified.
#
#   ./v3-build/build.sh            # build + install into $BUILD_ROOT/venv
#   USEARCH_REF=main-dev ./v3-build/build.sh
#
# Every step is idempotent: re-running reuses the export, the sibling checkouts,
# the venv and CMake's build directory, so only changed units recompile.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(git -C "$HERE" rev-parse --show-toplevel)"

# 81e8b7d is the newest main-dev commit whose sibling pins exist publicly: later
# commits use ForkUnion's `fu::pool_t` SDK and NumKong concept names that the
# pinned (and the public) sibling commits do not have yet.
USEARCH_REF="${USEARCH_REF:-81e8b7d}"
BUILD_ROOT="${BUILD_ROOT:-$HOME/.cache/usearch-v3}"
DENSE_DTYPES="${DENSE_DTYPES:-4}"         # 4 = bf16, u1, i8, e4m3; 11 = all
MULTIVERSIONED="${MULTIVERSIONED:-ON}"    # OFF + MARCH=native fails to compile at 81e8b7d
JOBS="${JOBS:-$(nproc)}"
CXX_BIN="${CXX_BIN:-g++}"
CC_BIN="${CC_BIN:-gcc}"

SRC="$BUILD_ROOT/src-$USEARCH_REF"
log() { printf '\033[1;34m==> %s\033[0m\n' "$*"; }

log "Checking prerequisites"
for tool in git cmake python3 "$CXX_BIN"; do
    command -v "$tool" >/dev/null || { echo "missing: $tool" >&2; exit 1; }
done
cmake_version="$(cmake --version | head -1 | awk '{print $3}')"
python3 - "$cmake_version" <<'EOF'
import sys
v = tuple(int(x) for x in sys.argv[1].split(".")[:2])
assert v >= (3, 28), f"CMake >= 3.28 needed, found {sys.argv[1]}"
assert sys.version_info >= (3, 12), "Python >= 3.12 needed"
EOF

log "Exporting $USEARCH_REF to $SRC"
git -C "$REPO" fetch -q origin main-dev 2>/dev/null || true
commit="$(git -C "$REPO" rev-parse --verify "$USEARCH_REF^{commit}")"
if [[ ! -f "$SRC/.exported-$commit" ]]; then
    rm -rf "$SRC" && mkdir -p "$SRC"
    git -C "$REPO" archive "$commit" | tar -x -C "$SRC"
    touch "$SRC/.exported-$commit"
fi

log "Fetching the sibling libraries at the commits $USEARCH_REF pins"
declare -A UPSTREAM=([numkong]=NumKong [stringzilla]=StringZilla [forkunion]=ForkUnion [smashtable]=SmashTable)
for name in numkong stringzilla forkunion smashtable; do
    pin="$(git -C "$REPO" ls-tree "$commit" "$name" | awk '{print $3}')"
    dir="$SRC/$name"
    if [[ "$(git -C "$dir" rev-parse HEAD 2>/dev/null)" != "$pin" ]]; then
        rm -rf "$dir" && git init -q "$dir"
        git -C "$dir" remote add origin "https://github.com/ashvardanian/${UPSTREAM[$name]}"
        git -C "$dir" fetch -q --depth 1 origin "$pin"
        git -C "$dir" checkout -q FETCH_HEAD
    fi
    echo "    $name @ ${pin:0:7}"
done

log "Applying local patches"
for patch in "$HERE"/patches/*.patch; do
    [[ -e "$patch" ]] || continue
    if patch -d "$SRC" -p1 --dry-run -s -N <"$patch" >/dev/null 2>&1; then
        patch -d "$SRC" -p1 -s -N <"$patch" && echo "    applied $(basename "$patch")"
    else
        echo "    skipped $(basename "$patch") (already applied or not needed)"
    fi
done

log "Preparing the virtual environment"
[[ -x "$BUILD_ROOT/venv/bin/python" ]] || python3 -m venv "$BUILD_ROOT/venv"
"$BUILD_ROOT/venv/bin/pip" install -q --upgrade pip numpy scikit-build-core

log "Compiling and installing (multiversioned=$MULTIVERSIONED, dtypes=$DENSE_DTYPES, jobs=$JOBS); takes 30-60 min the first time"
CC="$CC_BIN" CXX="$CXX_BIN" CMAKE_BUILD_PARALLEL_LEVEL="$JOBS" USEARCH_MULTIVERSIONED="$MULTIVERSIONED" \
    "$BUILD_ROOT/venv/bin/pip" install "$SRC" \
    -C cmake.define.USEARCH_DENSE_DTYPES="$DENSE_DTYPES" \
    -C build-dir="$BUILD_ROOT/build-$USEARCH_REF" \
    >"$BUILD_ROOT/build.log" 2>&1 || {
    echo "Build failed; the first errors from $BUILD_ROOT/build.log:" >&2
    grep -nE " error: |FAILED:|CMake Error" "$BUILD_ROOT/build.log" | cut -c1-300 | head -10 >&2
    exit 1
}

log "Smoke test"
"$BUILD_ROOT/venv/bin/python" -c "import usearch; print('usearch', usearch.__version__ if hasattr(usearch, '__version__') else '?', 'capabilities:', usearch.capabilities_available())"
echo "Activate with: source $BUILD_ROOT/venv/bin/activate"
