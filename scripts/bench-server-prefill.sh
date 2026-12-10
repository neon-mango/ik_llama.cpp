#!/bin/bash
# Prefill with several active requests, measured end to end on the existing server.
#
# Two numbers per case, and they are not the same thing:
#
#   per client  - what the server reports for each request (timings.prompt_per_second).
#                 The server measures the time a slot spent on its prompt, and that time
#                 starts when the slot begins, not when the request arrives, so a request
#                 that waited for a free slot still reports a good number.
#   aggregate   - all prompt tokens divided by the wall time from the moment the requests
#                 are sent until the last response. This is what the machine actually does.
#
# If the server processes one prompt at a time, the per-client number stays near the
# single-stream value and the aggregate is that value divided by the number of requests.
# If it combines the pending prompts into one ubatch, the aggregate stays near the plateau
# and the per-client number falls to its share. The two columns tell which of these
# happened, so the case is read from both numbers, not from one.
#
# With continuous batching (on by default) one ubatch can contain tokens from several
# requests, so the rows per matmul call is the ubatch size, not the prompt length of one
# request. -b and -ub are set to the prompt length so the row count is known.
#
# Each request gets its own prompt. This matters: the server has a prompt cache that is
# shared between slots, so with identical prompts a request can be answered from the cache
# of an earlier one, and then prompt_n counts only the tokens that were not already cached.
# In the first run of this script that happened at np=32 (the log said n_cache_tokens=513),
# so those numbers measured a cache hit, not a prefill. With different prompts every request
# processes its whole prompt, and prompt_n is the number of rows the matmul saw.
#
# The unique part is a number, so requests 1..9 and 10..32 can differ by one token in the
# real token count. The count is read from the response instead of assumed, and the log
# prints the per-request counts, so a difference is visible rather than silently averaged.
#
# Nothing in the server code is changed for this measurement, only GGML_AMX_DISABLE
# differs between the two modes.

set -o pipefail

BUILD=${BUILD:-build}
MODEL=${MODEL:?set MODEL to a GGUF path}
LOG=${LOG:-/tmp/server-prefill.log}
THREADS=${THREADS:-1}
PROMPT_TOKENS=${PROMPT_TOKENS:-512}
PORT=${PORT:-8082}
NPS=${NPS:-"1 4 8 16 32"}
# A whole prompt of PROMPT_TOKENS words, one word per token for this tokenizer, plus the
# request number. At np=32 the slowest case needs more than 10 minutes of processing, so a
# short per-request timeout would cut requests off and the wall time would then be the
# timeout, not the work.
REQUEST_TIMEOUT=${REQUEST_TIMEOUT:-1800}

PROMPT_BASE=$(printf 'word %.0s' $(seq 1 $((PROMPT_TOKENS - 1))))

# One measurement at a time on a machine. Refuse to start if another is running.
other=$(pgrep -c -f "llama[-]bench|llama[-]server")
if [ "${other:-0}" -gt 0 ]; then
    echo "another measurement is running ($other), refusing to start" >> "$LOG"
    exit 1
fi

# Record the source state before measuring: a measurement patch would make the numbers
# not citable.
grep -cE 'AMX timer|M-histogram|amx_calls' ggml/src/ggml.c >> "$LOG"
echo "THREADS=$THREADS PROMPT_TOKENS=$PROMPT_TOKENS MODEL=$MODEL NPS=$NPS" >> "$LOG"

run_case() {
    np=$1; mode=$2
    if [ "$mode" = iqk ]; then export GGML_AMX_DISABLE=1; else unset GGML_AMX_DISABLE; fi
    DIR=/tmp/prefill_${np}_${mode}
    mkdir -p "$DIR"
    # -rtr is boolean in the common args, unlike in llama-bench
    "$BUILD/bin/llama-server" -m "$MODEL" -np $np -t $THREADS -c $((np * (PROMPT_TOKENS + 4))) \
        --no-mmap -rtr -b $PROMPT_TOKENS -ub $PROMPT_TOKENS --host 127.0.0.1 --port $PORT \
        > /tmp/prefill_server_${np}_${mode}.log 2>&1 &
    spid=$!
    ready=0
    for i in $(seq 1 90); do
        if ! kill -0 $spid 2>/dev/null; then break; fi
        if curl -s -m 3 http://127.0.0.1:$PORT/health | grep -q ok; then ready=1; break; fi
        sleep 1
    done
    if [ $ready = 0 ]; then
        echo "np=$np mode=$mode: server did not start" >> "$LOG"
        head -3 /tmp/prefill_server_${np}_${mode}.log >> "$LOG"
        kill $spid 2>/dev/null
        return
    fi
    t0=$(date +%s.%N)
    pids=""
    for i in $(seq 1 $np); do
        curl -s -m $REQUEST_TIMEOUT http://127.0.0.1:$PORT/completion \
            -d "{\"prompt\": \"$PROMPT_BASE $i\", \"max_tokens\": 1}" > "$DIR/req_$i.json" &
        pids="$pids $!"
    done
    wait $pids
    t1=$(date +%s.%N)

    # A request cut off by the timeout leaves an empty file, so it is counted separately and
    # does not enter the aggregate. The aggregate is only readable when every request completed.
    completed=0; cut=0; pn=0; per_client=""; per_n=""
    for i in $(seq 1 $np); do
        n=$(jq -r '.timings.prompt_n // empty' "$DIR/req_$i.json" 2>/dev/null)
        if [ -z "$n" ]; then cut=$((cut + 1)); continue; fi
        completed=$((completed + 1)); pn=$((pn + n))
        per_client="$per_client $(jq -r '.timings.prompt_per_second' "$DIR/req_$i.json")"
        per_n="$per_n $n"
    done
    awk -v np=$np -v mode=$mode -v completed=$completed -v cut=$cut -v pn=$pn -v t0=$t0 -v t1=$t1 \
        -v pc="$per_client" -v pn_list="$per_n" \
        'BEGIN {
            printf "np=%d mode=%s prompt_tokens=%d aggregate=%.1f t/s\n", np, mode, pn, pn/(t1-t0);
            printf("np=%d mode=%s completed=%d/%d per_client=%s\n", np, mode, completed, np, pc);
            printf("np=%d mode=%s prompt_n=%s\n", np, mode, pn_list);
        }' >> "$LOG"
    kill $spid
    sleep 3
    rm -rf "$DIR"
}

for np in $NPS; do
    run_case $np iqk
    run_case $np amx
done

echo "DONE" >> "$LOG"
cat "$LOG"
