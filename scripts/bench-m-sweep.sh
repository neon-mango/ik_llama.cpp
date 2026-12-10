#!/bin/bash
# M-sweep: the roofline of the tile kernel.
#
# M is the number of rows ggml_mul_mat receives. Weights are read once per ubatch,
# so bytes per token = model size / M. Small M is memory-bound (both paths are
# limited by DRAM), large M is compute-bound (the tile kernel is limited by its own
# throughput). The sweep shows where the transition is and what each path does on
# both sides.
#
# No measurement patch is involved: plain llama-bench, the same tensors in both runs,
# only GGML_AMX_DISABLE differs. That is the condition for the numbers being citable.
#
# Set MODEL to a GGUF path and BUILD to the cmake build directory.

set -o pipefail

BUILD=${BUILD:-build}
MODEL=${MODEL:?set MODEL to a GGUF path}
LOG=${LOG:-/tmp/m-sweep.log}
THREADS=${THREADS:-1}
REPS=${REPS:-3}
# -rtr is the repack that turns F16 or BF16 tensors into the BF16_R16 tile image. On a
# native BF16 file it must be off, otherwise the run is not the same as the one on the
# file as it lies. Set RTR=1 only for an F16 file.
RTR=${RTR:-0}

# One measurement at a time on a machine. Refuse to start if another is running.
other=$(pgrep -c -f "llama[-]bench|llama[-]server")
if [ "${other:-0}" -gt 0 ]; then
    echo "another measurement is running ($other), refusing to start" >> "$LOG"
    exit 1
fi

# Record the source state before measuring. If the routing condition was changed in
# the working tree, the numbers below are not comparable with a run from HEAD.
# 0 means the routing branch has no row-count threshold.
grep -cE 'ne11 >= [0-9]+' ggml/src/ggml.c >> "$LOG"
echo "RTR=$RTR THREADS=$THREADS REPS=$REPS MODEL=$MODEL" >> "$LOG"

CMAKE=${CMAKE:-cmake}
"$CMAKE" --build "$BUILD" --target llama-bench -j "$(nproc)" > /tmp/m-sweep-build.log 2>&1
echo "build exit=$? cmake=$CMAKE" >> "$LOG"

MS=${MS:-"1 2 4 8 16 32 64 128 256 512 1024 2048"}
echo "MS=$MS" >> "$LOG"

for ub in $MS; do
    # One full ubatch as the prompt, so every matmul call gets exactly M = ub rows.
    amx=$(env -u GGML_AMX_DISABLE "$BUILD/bin/llama-bench" -m "$MODEL" -p $ub -n 1 -t $THREADS -r $REPS -mmp 0 -rtr $RTR -b $ub -ub $ub 2>/dev/null | grep pp | tail -1)
    iqk=$(GGML_AMX_DISABLE=1 "$BUILD/bin/llama-bench" -m "$MODEL" -p $ub -n 1 -t $THREADS -r $REPS -mmp 0 -rtr $RTR -b $ub -ub $ub 2>/dev/null | grep pp | tail -1)
    echo "M=$ub | AMX: $amx" >> "$LOG"
    echo "M=$ub | IQK: $iqk" >> "$LOG"
done

# Decode: llama-bench has no --parallel, so TG always gives M = 1, one row per call.
# Recorded to show the memory-bound end, where the kernel has no rows to work with.
echo "=== decode, M=1 ===" >> "$LOG"
env -u GGML_AMX_DISABLE "$BUILD/bin/llama-bench" -m "$MODEL" -p 1 -n 128 -t $THREADS -r $REPS -mmp 0 -rtr $RTR 2>/dev/null | grep -E 'tg[0-9]+' >> "$LOG"
GGML_AMX_DISABLE=1 "$BUILD/bin/llama-bench" -m "$MODEL" -p 1 -n 128 -t $THREADS -r $REPS -mmp 0 -rtr $RTR 2>/dev/null | grep -E 'tg[0-9]+' >> "$LOG"

echo "DONE" >> "$LOG"
cat "$LOG"
