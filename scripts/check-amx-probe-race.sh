#!/bin/bash
# Repeated -t 2 runs, to see whether the probe cache race still hangs.
#
# The race is timing dependent, so one run proves nothing. This runs the same command
# N times and counts how many runs had to be killed. A run that hangs never exits on
# its own, so the timeout is what tells the two outcomes apart: exit 124 means the
# process was killed while it was still working.
#
# Why a wrong verdict deadlocks instead of just giving a wrong answer: the two branches
# in ggml_compute_forward_mul_mat advance node_n differently (the IQK branch fuses the
# following mul_mat nodes, the AMX branch returns node_n unchanged), so the threads call
# ggml_barrier() a different number of times. The thread that made fewer calls leaves the
# node loop and waits at the implicit barrier at the end of the OpenMP region, the other
# waits for an arrival that never comes.
#
# No instrumentation is involved: the same binary, only the number of runs matters.
#
# Set BUILD to the cmake build directory and MODEL to a GGUF path.

set -o pipefail

BUILD=${BUILD:-build}
MODEL=${MODEL:?set MODEL to a GGUF path}
LOG=${LOG:-/tmp/amx-race.log}
RUNS=${RUNS:-20}
SECONDS_PER_RUN=${SECONDS_PER_RUN:-120}
THREADS=${THREADS:-2}

# -rtr is needed: without it an F16 file keeps its F16 tensors, the branch in
# ggml_compute_forward_mul_mat never asks for the probe, and there is nothing to race.
# -rtr takes a value in llama-bench, unlike in the server args.
# The shape is the one the hang was first observed on: -p 64 -n 1.
RTR=${RTR:-1}
PREFILL=${PREFILL:-64}
DECODE=${DECODE:-1}

# One measurement at a time on a machine. Refuse to start if another is running.
other=$(pgrep -c -f "llama[-]bench|llama[-]server")
if [ "${other:-0}" -gt 0 ]; then
    echo "another measurement is running ($other), refusing to start" >> "$LOG"
    exit 1
fi

echo "BUILD=$BUILD MODEL=$MODEL RUNS=$RUNS THREADS=$THREADS RTR=$RTR PREFILL=$PREFILL DECODE=$DECODE" >> "$LOG"
# Record which version of the cache this source has, so the log says what was tested.
echo "one-shot cache: $(grep -cE 'atomic<int> cached' ggml/src/ggml-amx.cpp)" >> "$LOG"

hung=0
for i in $(seq 1 $RUNS); do
    timeout $SECONDS_PER_RUN "$BUILD/bin/llama-bench" -m "$MODEL" -p $PREFILL -n $DECODE -t $THREADS \
        -r 1 -mmp 0 -rtr $RTR > /dev/null 2>&1
    code=$?
    if [ $code = 124 ]; then hung=$((hung + 1)); fi
    echo "run $i exit=$code" >> "$LOG"
done

echo "hung: $hung of $RUNS" >> "$LOG"
echo "DONE" >> "$LOG"
cat "$LOG"
