/*
 * Single-thread DRAM read probe.
 *
 * The buffer is far larger than L3, so the reads come from DRAM and not from cache.
 * The values are summed, which stops the compiler from dropping the loads. One thread
 * is used, so the number is what a single core can pull, the same condition as a
 * single-thread llama-bench run.
 *
 * This is not a measurement of the engine. It answers a different question: how much
 * data one thread can read per second on this machine. For a small ubatch the engine is
 * limited by that number, so a ratio between two machines at small M can be read against it.
 *
 * Build: gcc -O2 -march=native -pthread -o probe-dram probe-dram.c
 * Run:   ./probe-dram [bytes] [reps]     default 256 MiB, 20 reps
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + (double) ts.tv_nsec / 1e9;
}

int main(int argc, char ** argv) {
    size_t bytes = (argc > 1) ? (size_t) strtol(argv[1], NULL, 10) : (256ULL << 20);
    long reps = (argc > 2) ? strtol(argv[2], NULL, 10) : 20;

    uint64_t * buf = malloc(bytes);
    if (!buf) {
        printf("alloc failed\n");
        return 1;
    }
    memset(buf, 1, bytes);   /* first touch, so the pages exist before timing */

    uint64_t acc = 0;
    size_t words = bytes / 8;
    double t0 = now();
    for (long r = 0; r < reps; ++r) {
        for (size_t i = 0; i < words; ++i) {
            acc += buf[i];
        }
    }
    double dt = now() - t0;

    printf("buffer=%zu MiB reps=%ld bytes_read=%llu time=%.3f s bandwidth=%.1f GB/s (acc=%llu)\n",
           bytes >> 20, reps, (unsigned long long) (bytes * reps), dt,
           (double) bytes * (double) reps / dt / 1e9, (unsigned long long) acc);
    return 0;
}