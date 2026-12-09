#!/usr/bin/env bash
# check-wasm32.sh — does every library crate still COMPILE for the browser?
#
# Runs, one crate at a time,
#
#   cargo check -p <crate> --lib --target wasm32-unknown-unknown --no-default-features
#
# and prints a PASS / FAIL table. `--no-default-features` is the selection a
# wasm consumer uses (the COOLJAPAN Playground depends on these crates that
# way), so it is the one worth guarding: a feature hole only shows up there.
#
# Two exceptions, for features that are not optional in practice — without
# them the crate does not build on the host either:
#   scirs2-core  is checked with `--features std` (every crate that depends on
#                it turns `std` on);
#   scirs2-fft   is checked with `--features oxifft` (its only FFT backend).
#
# Usage:
#   ./scripts/check-wasm32.sh                       # every crate in the list below
#   ./scripts/check-wasm32.sh scirs2-linalg scirs2-stats
#   ./scripts/check-wasm32.sh --log-dir some/dir    # keep the per-crate cargo output
#                                                   # (relative to where you call it from)
#
# Exit codes:
#   0  every crate checked compiles
#   1  at least one crate does not
#   2  the wasm32-unknown-unknown target is not installed, or bad usage
#
# What this does NOT prove. It is a compile check. Code that compiles for
# wasm32-unknown-unknown can still abort at run time: `std::time::Instant::now()`
# and `SystemTime::now()` panic there, `std::thread::spawn` fails, and a hidden
# OS-entropy RNG needs getrandom's `wasm_js` backend. Those are found by running
# the code in a wasm runtime, not here.
#
# The rustflag getrandom needs (`--cfg getrandom_backend="wasm_js"`) comes from
# `.cargo/config.toml`. Do not set RUSTFLAGS when calling this script: the
# environment variable REPLACES the config file's flags instead of adding to
# them.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
TARGET="wasm32-unknown-unknown"

# Library crates expected to build for wasm32. Not listed, on purpose:
# scirs2-python / scirs2-numpy (host FFI bindings), scirs2-symbolic-macros (a
# proc-macro runs on the host), scirs2-wasm (built by wasm-pack with its own
# feature set), the `scirs2` umbrella crate (it only re-exports the crates
# below, selected by its own features), and the test, validation and tool
# crates.
DEFAULT_CRATES="
scirs2-core
scirs2-autograd
scirs2-cluster
scirs2-datasets
scirs2-fft
scirs2-graph
scirs2-integrate
scirs2-interpolate
scirs2-io
scirs2-linalg
scirs2-metrics
scirs2-ndimage
scirs2-neural
scirs2-optimize
scirs2-series
scirs2-signal
scirs2-sparse
scirs2-spatial
scirs2-special
scirs2-stats
scirs2-symbolic
scirs2-text
scirs2-transform
scirs2-vision
"

# Features a crate needs on top of `--no-default-features` to be buildable at
# all. Keep this list short: every entry is a feature that is not really
# optional.
required_features_for() {
    case "$1" in
        scirs2-core) echo "std" ;;
        scirs2-fft) echo "oxifft" ;;
        *) echo "" ;;
    esac
}

log_dir=""
crates=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --log-dir)
            if [[ $# -lt 2 ]]; then
                echo "check-wasm32.sh: --log-dir needs a directory" >&2
                exit 2
            fi
            log_dir="$2"
            shift 2
            ;;
        -h|--help)
            sed -n '2,35p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        -*)
            echo "check-wasm32.sh: unknown option: $1" >&2
            exit 2
            ;;
        *)
            crates="${crates} $1"
            shift
            ;;
    esac
done
if [[ -z "${crates}" ]]; then
    crates="${DEFAULT_CRATES}"
fi

if ! rustup target list --installed 2>/dev/null | grep -qx "${TARGET}"; then
    echo "check-wasm32.sh: target ${TARGET} is not installed." >&2
    echo "  rustup target add ${TARGET}" >&2
    exit 2
fi

if [[ -n "${RUSTFLAGS:-}" ]]; then
    echo "check-wasm32.sh: RUSTFLAGS is set and will replace .cargo/config.toml's" >&2
    echo "  wasm32 flags (getrandom_backend). Unset it and run again." >&2
    exit 2
fi

cleanup_log_dir=""
if [[ -z "${log_dir}" ]]; then
    # `-t` puts the directory under the system's temporary directory (TMPDIR).
    if ! log_dir="$(mktemp -d -t scirs2-wasm32-check.XXXXXX)"; then
        echo "check-wasm32.sh: cannot create a temporary log directory" >&2
        exit 2
    fi
    cleanup_log_dir="${log_dir}"
else
    # Resolve to an absolute path now: the checks below run from the
    # repository root, not from the caller's directory.
    if ! mkdir -p "${log_dir}" || ! log_dir="$(cd "${log_dir}" && pwd)"; then
        echo "check-wasm32.sh: cannot use log directory: ${log_dir}" >&2
        exit 2
    fi
fi

cd "${REPO_ROOT}" || exit 2

failed=0
checked=0
failed_names=""

printf '%-24s %-5s %8s  %s\n' "crate" "" "seconds" "first error"
for crate in ${crates}; do
    log="${log_dir}/${crate}.log"
    started=$(date +%s)
    feature_args=()
    required_features="$(required_features_for "${crate}")"
    if [[ -n "${required_features}" ]]; then
        feature_args=(--features "${required_features}")
    fi
    # `${arr[@]+"${arr[@]}"}`: an empty array is an unbound variable under
    # `set -u` in bash 3.2, the version macOS ships.
    if cargo check -p "${crate}" --lib --target "${TARGET}" --no-default-features \
        ${feature_args[@]+"${feature_args[@]}"} >"${log}" 2>&1; then
        status="PASS"
        first_error=""
    else
        status="FAIL"
        failed=$((failed + 1))
        failed_names="${failed_names} ${crate}"
        first_error="$(grep -m 1 -E '^error' "${log}" | cut -c1-110)"
    fi
    finished=$(date +%s)
    checked=$((checked + 1))
    printf '%-24s %-5s %8s  %s\n' "${crate}" "${status}" "$((finished - started))" "${first_error}"
done

echo
if [[ "${failed}" -eq 0 ]]; then
    echo "wasm32 check: ${checked} crate(s), all compile for ${TARGET} with default features off."
    if [[ -n "${cleanup_log_dir}" ]]; then
        rm -rf "${cleanup_log_dir}"
    fi
    exit 0
fi

echo "wasm32 check: ${failed} of ${checked} crate(s) do not compile for ${TARGET}:${failed_names}"
echo "Full cargo output: ${log_dir}/<crate>.log"
exit 1
