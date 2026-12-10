#!/bin/bash
# Decode with several active requests, measured end to end on the existing server.
#
# In llama-server each concurrent request is a slot, and one decode iteration
# produces one token per active request, so the matmul receives one row per active
# request: ne11 equals the number of active requests. Nothing in the server code is
# changed for this measurement, only GGML_AMX_DISABLE differs between the two modes.
#
# Set MODEL to a GGUF path and BUILD to the cmake build directory.

set -o pipefail

BUILD=${BUILD:-build}
MODEL=${MODEL:?set MODEL to a GGUF path}
LOG=${LOG:-/tmp/server-decode.log}
THREADS=${THREADS:-1}
TOKENS=${TOKENS:-128}
PORT=${PORT:-8081}

# One measurement at a time on a machine. Refuse to start if another is running.
other=$(pgrep -c -f "llama[-]bench|llama[-]server")
if [ "${other:-0}" -gt 0 ]; then
    echo "another measurement is running ($other), refusing to start" >> "$LOG"
    exit 1
fi

# Record the source state before measuring: a measurement patch would make the
# numbers not citable.
grep -cE 'AMX timer|M-histogram|amx_calls' ggml/src/ggml.c >> "$LOG"

run_case() {
    np=$1; mode=$2
    if [ "$mode" = iqk ]; then export GGML_AMX_DISABLE=1; else unset GGML_AMX_DISABLE; fi
    # -rtr is boolean in the common args, unlike in llama-bench
    "$BUILD/bin/llama-server" -m "$MODEL" -np $np -t $THREADS -c $((np * 160)) --no-mmap -rtr \
        --host 127.0.0.1 --port $PORT > /tmp/decode_server.log 2>&1 &
    spid=$!
    ready=0
    for i in $(seq 1 90); do
        if ! kill -0 $spid 2>/dev/null; then break; fi
        if curl -s -m 3 http://127.0.0.1:$PORT/health | grep -q ok; then ready=1; break; fi
        sleep 1
    done
    if [ $ready = 0 ]; then
        echo "np=$np mode=$mode: server did not start" >> "$LOG"
        head -3 /tmp/decode_server.log >> "$LOG"
        kill $spid 2>/dev/null
        return
    fi
    t0=$(date +%s.%N)
    pids=""
    for i in $(seq 1 $np); do
        curl -s -m 600 http://127.0.0.1:$PORT/completion \
            -d "{\"prompt\": \"Hello\", \"max_tokens\": $TOKENS}" > /tmp/decode_req_$i.json &
        pids="$pids $!"
    done
    wait $pids
    t1=$(date +%s.%N)
    # ik_llama.cpp names this field tokens_predicted (upstream llama.cpp uses
    # completion_tokens), so reading the upstream name gives null.
    tok=$(jq -r '.tokens_predicted' /tmp/decode_req_*.json | paste -sd+ | bc)
    # date +%s.%N has a fractional part, so the subtraction goes through awk
    # The token count has to be exactly np * TOKENS. If a slot stops early, the total is
    # lower and the t/s is not comparable with the other cases.
    awk -v np=$np -v mode=$mode -v tok=$tok -v want=$((np * TOKENS)) -v t0=$t0 -v t1=$t1 \
        'BEGIN { printf "np=%d mode=%s tokens=%d/%d total=%.1f t/s%s\n", np, mode, tok, want, tok/(t1-t0), (tok==want ? "" : " (slots finished early)") }' >> "$LOG"
    kill $spid
    sleep 3
    rm -f /tmp/decode_req_*.json
}

for np in 1 4 8 16 32; do
    run_case $np iqk
    run_case $np amx
done

echo "DONE" >> "$LOG"
cat "$LOG"
