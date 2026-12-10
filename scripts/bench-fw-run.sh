#!/bin/bash
# Runs the encoder benchmark at several ISA levels.
#
# MKL is statically linked in the ctranslate2 wheel, so MKL_ENABLE_INSTRUCTIONS is
# the control that decides whether MKL may use tile instructions. CTranslate2 itself
# has no tile code: its runtime ISA list stops at AVX512, and AVX512 is only selected
# through CT2_FORCE_CPU_ISA.
#
# Two measurements must not run at the same time on one machine, so this runner is a
# single sequence. It writes to a log file and to stdout, so the run can be watched
# from another shell.

set -o pipefail

SRC=${SRC:-bench-fw-encode.py}
LOG=${LOG:-/tmp/fwbench.log}

for cfg in "unset int8 1" "AVX2 int8 1" "AVX512 int8 1" "AMX int8 1" "AVX512 int8 8" "AMX int8 8" "AVX512 float32 1" "AMX float32 1"; do
    set -- $cfg
    MKL_ENABLE_INSTRUCTIONS=$1 CT=$2 B=$3 THREADS=${THREADS:-2} python3 "$SRC" | tee -a "$LOG"
done

echo "EXIT=$?" >> "$LOG"
