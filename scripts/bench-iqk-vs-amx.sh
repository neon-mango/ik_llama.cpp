#!/bin/bash
# IQK against AMX on the same binary and the same tensors.
#
# Only GGML_AMX_DISABLE differs. IQK is what ggml does today for F16, BF16 and
# BF16_R16 weights; AMX is the kernel added by the patch. Because the kernel has no
# F16 tile instruction, on an F16 model the AMX path is only reachable through the
# repack (-rtr), so both variants are recorded: -rtr 1 is the route, -rtr 0 is the
# control where the kernel is not involved at all.
#
# Run from the repo root. Set MODEL to a GGUF path and BUILD to the cmake build
# directory.

set -o pipefail

BUILD=${BUILD:-build}
MODEL=${MODEL:?set MODEL to a GGUF path}
LOG=${LOG:-/tmp/iqk-vs-amx.log}
THREADS=${THREADS:-1}
REPS=${REPS:-3}
# Repack on or off. For an F16 file it has to be on, because that is the only route to
# the kernel on a machine without AMX_FP16. For a native BF16 file it must be off: the
# tensors are already in the format the tile instruction wants, and repacking them would
# measure a different thing.
RTR=${RTR:-1}

# One measurement at a time on a machine. Refuse to start if another is running.
other=$(pgrep -c -f "llama[-]bench|llama[-]server")
if [ "${other:-0}" -gt 0 ]; then
    echo "another measurement is running ($other), refusing to start" | tee -a "$LOG"
    exit 1
fi

# Record the source state before measuring. Run from the repo root so this grep
# reads the sources the binary was built from.
# 0 means the routing branch has no row-count threshold, which is the state the numbers below
# were measured on.
grep -cE 'ne11 >= [0-9]+' ggml/src/ggml.c >> "$LOG"
echo "THREADS=$THREADS REPS=$REPS MODEL=$MODEL" >> "$LOG"

run() {
    mode=$1; rtr=$2; shift 2
    if [ "$mode" = iqk ]; then export GGML_AMX_DISABLE=1; else unset GGML_AMX_DISABLE; fi
    # llama-bench prints a footer "build: <commit> (<n>)" after the table, so tail -1 would
    # return the footer. Filter to the measurement rows.
    # A call with both -p and -n produces one row per test (pp<p> and tg<n>), so all matching
    # rows are kept, not only the last one: taking the last row would silently report tg for a
    # prefill call.
    rows=$("$BUILD/bin/llama-bench" -m "$MODEL" -t $THREADS -r $REPS -mmp 0 -rtr $rtr "$@" 2>/dev/null | grep -E 'pp[0-9]+|tg[0-9]+')
    while IFS= read -r row; do
        echo "$mode rtr=$rtr $row" | tee -a "$LOG"
    done <<< "$rows"
    unset GGML_AMX_DISABLE
}

# Prefill. -p 512 is the default ubatch size in a server, so this is the shape a
# real prefill request has.
run iqk $RTR -p 512 -n 1
run amx $RTR -p 512 -n 1
# Control: the file as it lies, no repack. Only meaningful for an F16 file, where the
# kernel cannot be reached at all.
if [ "$RTR" != 0 ]; then run iqk 0 -p 512 -n 1; fi

# Token generation. M = 1, so the kernel is not reachable by the routing condition on an
# F16 file; recorded to show the memory-bound end.
run iqk $RTR -p 1 -n 1
run amx $RTR -p 1 -n 1
run iqk $RTR -p 1 -n 128
run amx $RTR -p 1 -n 128

echo "DONE" | tee -a "$LOG"
