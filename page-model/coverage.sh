#!/bin/sh
# Line and branch coverage for both implementations.
#
#   sh coverage.sh            # Python and Rust
#   sh coverage.sh python     # Python only (uv environment in .venv)
#   sh coverage.sh rust       # Rust only (needs llvm-profdata and llvm-cov
#                             # from the LLVM that built rustc; set LLVM=<its bin>)
#
# Python: pytest-cov over hnsw_cliff/ and crosscheck/,
# HTML in htmlcov/. Rust: -C instrument-coverage, report per file, uncovered
# lines in rust/target/cov/uncovered.txt. Each part fails below 100%
# (PY_MIN and RUST_MAX_MISSED relax that).
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
what=${1:-all}

if [ "$what" = all ] || [ "$what" = python ]; then
    cd "$HERE"
    MPLCONFIGDIR=${MPLCONFIGDIR:-${TMPDIR:-/tmp}/mpl} \
        .venv/bin/python -m pytest -q --cov --cov-report=term --cov-report=html \
        --cov-fail-under="${PY_MIN:-100}"
fi

if [ "$what" = all ] || [ "$what" = rust ]; then
    cd "$HERE/rust"
    if [ -z "${LLVM:-}" ]; then
        if command -v brew >/dev/null 2>&1; then LLVM="$(brew --prefix llvm)/bin"
        else LLVM="$(rustc --print sysroot)/lib/rustlib/$(rustc -vV | sed -n 's/^host: //p')/bin"; fi
    fi
    prof="$HERE/rust/target/cov/prof"
    rm -rf "$prof" && mkdir -p "$prof"
    RUSTFLAGS="-C instrument-coverage" LLVM_PROFILE_FILE="$prof/%p-%m.profraw" \
        CARGO_TARGET_DIR=target/cov cargo test --release --quiet
    "$LLVM/llvm-profdata" merge -sparse "$prof"/*.profraw -o "$prof/merged.profdata"
    # the test binaries cargo built (it names them), plus the CLI binary the integration tests run
    set --
    for f in $(RUSTFLAGS="-C instrument-coverage" CARGO_TARGET_DIR=target/cov \
            cargo test --release --no-run --message-format=json 2>/dev/null \
            | sed -n 's/.*"executable":"\([^"]*\)".*/\1/p') target/cov/release/hnsw-cliff; do
        [ -f "$f" ] || continue
        if [ $# -eq 0 ]; then set -- "$f"; else set -- "$@" -object "$f"; fi
    done
    echo "binaries: $(echo "$@" | sed 's/-object //g')"
    ign='/(\.cargo|rustc)/|/rust/tests/'
    "$LLVM/llvm-cov" report "$@" -instr-profile="$prof/merged.profdata" --ignore-filename-regex="$ign"
    # file:line for every line no test reached
    "$LLVM/llvm-cov" export "$@" -instr-profile="$prof/merged.profdata" --ignore-filename-regex="$ign" \
        -format=lcov > target/cov/coverage.lcov
    awk -F'[:,]' '/^SF:/ { f = substr($0, 4); sub(".*/rust/", "", f) } /^DA:/ && $3 == 0 { print f ":" $2 }' \
        target/cov/coverage.lcov | sort -u > target/cov/uncovered.txt
    n=$(wc -l < target/cov/uncovered.txt | tr -d ' ')
    echo "zero-count Rust lines: $n (rust/target/cov/uncovered.txt)"
    head -100 target/cov/uncovered.txt
    [ "$n" -le "${RUST_MAX_MISSED:-0}" ]
fi
