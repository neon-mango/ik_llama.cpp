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

# Record the source state before measuring. Run from the repo root so this grep
# reads the sources the binary was built from.
grep -c "ne11 >= 8" ggml/src/ggml.c >> "$LOG"
echo "THREADS=$THREADS REPS=$REPS MODEL=$MODEL" >> "$LOG"

run() {
    mode=$1; rtr=$2; shift 2
    if [ "$mode" = iqk ]; then export GGML_AMX_DISABLE=1; else unset GGML_AMX_DISABLE; fi
    line=$("$BUILD/bin/llama-bench" -m "$MODEL" -t $THREADS -r $REPS -mmp 0 -rtr $rtr "$@" 2>/dev/null | tail -1)
    echo "$mode rtr=$rtr $line" | tee -a "$LOG"
    unset GGML_AMX_DISABLE
}

# Prefill. -p 512 is the default ubatch size in a server, so this is the shape a
# real prefill request has.
run iqk 1 -p 512 -n 1
run amx 1 -p 512 -n 1
run iqk 0 -p 512 -n 1

# Token generation. M = 1, so the kernel is not reachable by the routing condition;
# recorded to show the memory-bound end.
run iqk 1 -p 1 -n 1
run amx 1 -p 1 -n 1
run iqk 1 -p 1 -n 128
run amx 1 -p 1 -n 128

echo "DONE" | tee -a "$LOG"
