//
// Copyright (C) 2026 Valeriy Zainullin
// MIT license
// SPDX-License-Identifier: MIT
//
// Correctness and benchmark tests for the AMX-INT8 GEMM kernels
// (ggml-amx.cpp). Run without arguments for correctness, with "bench"
// for a throughput measurement on prefill-like shapes.
//

#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-amx.h"
#include "ggml-quants.h"

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

namespace {

struct shape_t {
    int64_t m, n, k;
};

float fp16_to_fp32(uint16_t h) {
    ggml_fp16_t x = h;
    // GGML_FP16_TO_FP32 (the macro), not ggml_compute_fp16_to_fp32: the
    // function exists only in the NEON/POWER9 branches of ggml-impl.h, or on
    // x86 WITHOUT F16C. With -march=native on a modern Xeon F16C is enabled,
    // the function is not defined, and this test does not compile.
    return GGML_FP16_TO_FP32(x);
}

// round-to-nearest-even float -> bf16 (back to float). Mirrors what the
// bf16 kernel bakes into its inputs, so the reference below checks the
// KERNEL, not the quantization noise.
float fp32_via_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    u += 0x7fff + ((u >> 16) & 1);
    u &= 0xffff0000u;
    memcpy(&f, &u, 4);
    return f;
}

// bf16 as stored bits: RNE float -> bf16, and the stored bits back to float.
// The native-bf16 reference below works on the stored bits, so it checks the
// kernel and not the rounding.
uint16_t bf16_bits(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    u += 0x7fff + ((u >> 16) & 1);
    return (uint16_t)(u >> 16);
}

float bf16_bits_to_f32(uint16_t h) {
    uint32_t u = ((uint32_t)h) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

void run_gemm(int type, int64_t M, int64_t N, int64_t KB,
              const void * W, size_t w_stride,
              const void * A, size_t a_stride,
              float * dst, size_t ldc, int nth) {
    if (nth <= 1) {
        if (!ggml_amx_gemm(type, M, N, KB, W, w_stride, A, a_stride, dst, ldc, 0, 1)) {
            fprintf(stderr, "ggml_amx_gemm failed\n");
            exit(1);
        }
        return;
    }
    std::vector<std::thread> threads;
    for (int i = 1; i < nth; ++i) {
        threads.emplace_back([=] {
            if (!ggml_amx_gemm(type, M, N, KB, W, w_stride, A, a_stride, dst, ldc, i, nth)) {
                fprintf(stderr, "ggml_amx_gemm failed on thread %d\n", i);
                exit(1);
            }
        });
    }
    if (!ggml_amx_gemm(type, M, N, KB, W, w_stride, A, a_stride, dst, ldc, 0, nth)) {
        fprintf(stderr, "ggml_amx_gemm failed on thread 0\n");
        exit(1);
    }
    for (auto & t : threads) t.join();
}

template <typename WT>
int8_t weight_value(const WT * row, int64_t kb, int j);

template <>
int8_t weight_value<block_q4_0>(const block_q4_0 * row, int64_t kb, int j) {
    // ik_llama.cpp q4_0 layout: elements 0..15 -> low nibbles, 16..31 -> high nibbles
    const uint8_t b = row[kb].qs[(j < 16) ? j : (j - 16)];
    const uint8_t nib = (j < 16) ? (b & 0xF) : (b >> 4);
    return (int8_t)(nib) - 8;
}

template <>
int8_t weight_value<block_q8_0>(const block_q8_0 * row, int64_t kb, int j) {
    return row[kb].qs[j];
}

template <typename WT>
bool check_one(int type, int64_t M, int64_t N, int64_t K, int nth, std::mt19937 & rng, bool bf16, double tol) {
    const int64_t KB = K / 32;
    const size_t w_row = (type == GGML_TYPE_Q4_0) ? sizeof(block_q4_0) * KB : sizeof(block_q8_0) * KB;

    std::vector<float> wf((size_t)N * K);
    std::normal_distribution<float> dist(0.f, 1.f);
    for (auto & v : wf) v = dist(rng);
    std::vector<uint8_t> W((size_t)N * w_row);
    for (int64_t n = 0; n < N; ++n) {
        if (type == GGML_TYPE_Q4_0) quantize_row_q4_0(wf.data() + n * K, W.data() + n * w_row, K);
        else                         quantize_row_q8_0(wf.data() + n * K, W.data() + n * w_row, K);
    }

    std::vector<float> af((size_t)M * K);
    for (auto & v : af) v = dist(rng);
    std::vector<uint8_t> A((size_t)M * sizeof(block_q8_0) * KB);
    for (int64_t m = 0; m < M; ++m) {
        quantize_row_q8_0(af.data() + m * K, A.data() + m * sizeof(block_q8_0) * KB, K);
    }

    std::vector<float> dst((size_t)M * N);
    memset(dst.data(), 0xff, dst.size() * sizeof(float));  // NaN: catches missing overwrite on k == 0

    ggml_amx_set_int8(bf16 ? 0 : 1);
    // allocator address reuse would alias prepack cache keys between
    // cases; clearing is a cheap no-op when prepacking is off/empty
    ggml_amx_prepack_clear();
    run_gemm(type, M, N, KB, W.data(), w_row, A.data(), sizeof(block_q8_0) * KB, dst.data(), N, nth);

    const char * wrow = (const char *)W.data();
    const block_q8_0 * Au = (const block_q8_0 *)A.data();

    double max_err = 0.0;
    double max_rel = 0.0;
    int64_t outliers = 0;   // quirk 14 allowance (bf16 only)
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
            const WT * w_row_p = (const WT *)(wrow + (size_t)n * w_row);
            double ref = 0.0;
            if (bf16) {
                // bf16 kernel semantics: both inputs are rounded to bf16
                // (block scale multiplied in first, like the kernel's pack);
                // products then exact, accumulation in double here vs fp32
                // in the tile - that residual is what tolerance covers
                for (int64_t kb = 0; kb < KB; ++kb) {
                    const double da = fp16_to_fp32(Au[m * KB + kb].d);
                    const double dw = fp16_to_fp32(w_row_p[kb].d);
                    for (int j = 0; j < 32; ++j) {
                        ref += (double)fp32_via_bf16((float)(dw * weight_value<WT>(w_row_p, kb, j))) *
                               (double)fp32_via_bf16((float)(da * Au[m * KB + kb].qs[j]));
                    }
                }
            } else {
                for (int64_t kb = 0; kb < KB; ++kb) {
                    int32_t dot = 0;
                    for (int j = 0; j < 32; ++j) {
                        dot += (int32_t)weight_value<WT>(w_row_p, kb, j) * (int32_t)Au[m * KB + kb].qs[j];
                    }
                    ref += (double)fp16_to_fp32(Au[m * KB + kb].d) *
                           (double)fp16_to_fp32(w_row_p[kb].d) * (double)dot;
                }
            }
            const double got = dst[(size_t)m * N + n];
            const double err = std::fabs(got - ref);
            const double rel = err / std::max(1.0, std::fabs(ref));
            max_err = std::max(max_err, err);
            max_rel = std::max(max_rel, rel);
            if (!(err <= tol * std::max(1.0, std::fabs(ref)))) {
                // quirk 14: on the Granite Rapids VM tdpbf16ps occasionally
                // (a handful of cells per 262144 at K=512, deterministic per
                // data) returns a slightly wrong product; a few outlier
                // cells are accepted for bf16, ANY outlier fails int8
                const int64_t max_out = bf16 ? std::max<int64_t>(1, (M * N) / 100000) : 0;
                if (++outliers > max_out) {
                    fprintf(stderr, "FAIL %s %s M=%lld N=%lld K=%lld nth=%d at [%lld,%lld]: got %f ref %f (outliers %lld > %lld)\n",
                            bf16 ? "BF16" : "INT8",
                            type == GGML_TYPE_Q4_0 ? "Q4_0" : "Q8_0",
                            (long long)M, (long long)N, (long long)K, nth,
                            (long long)m, (long long)n, got, ref,
                            (long long)outliers, (long long)max_out);
                    return 1;
                }
            }
        }
    }
    printf("PASS %s %-5s M=%-4lld N=%-4lld K=%-4lld nth=%d  max_err=%.3g max_rel=%.3g\n",
           bf16 ? "BF16" : "INT8",
           type == GGML_TYPE_Q4_0 ? "Q4_0" : "Q8_0",
           (long long)M, (long long)N, (long long)K, nth, max_err, max_rel);
    return 0;
}

// Quirk 14 allowance, factored out so the native-bf16 test can use it too:
// tdpbf16ps occasionally returns a slightly wrong product on this VM (a handful
// of cells per 262144 at K=512, deterministic per data), so a few outliers are
// accepted for bf16 while ANY outlier fails int8.
int compare_bf16(const float * got, const double * ref, int64_t M, int64_t N, int64_t K,
                 double tol, int64_t max_out, const char * label) {
    double max_err = 0.0, max_rel = 0.0;
    int64_t outliers = 0;
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
            const double err = std::fabs(got[m * N + n] - ref[m * N + n]);
            max_err = std::max(max_err, err);
            max_rel = std::max(max_rel, err / std::max(1.0, std::fabs(ref[m * N + n])));
            if (!(err <= tol * std::max(1.0, std::fabs(ref[m * N + n])))) {
                if (++outliers > max_out) {
                    fprintf(stderr, "FAIL %s M=%lld N=%lld K=%lld at [%lld,%lld]: got %f ref %f (outliers %lld > %lld)\n",
                            label, (long long)M, (long long)N, (long long)K,
                            (long long)m, (long long)n, got[m * N + n], ref[m * N + n],
                            (long long)outliers, (long long)max_out);
                    return 1;
                }
            }
        }
    }
    printf("PASS %s M=%-4lld N=%-4lld K=%-4lld  max_err=%.3g max_rel=%.3g\n",
           label, (long long)M, (long long)N, (long long)K, max_err, max_rel);
    return 0;
}

// Native bf16 tensors: no block structure, no scale, so the reference is the
// exact sum of bf16 products. Two ways of feeding the same data are checked
// against that reference:
//   - the dense image (the kernel transposes each 16x16 u32 block);
//   - IQK's BF16_R16 image, built here from IQK's own index formula
//     (repack_bf16, iqk_quantize.cpp:7364), which the kernel must consume
//     WITHOUT packing.
// The formula below is written independently of the kernel, so if both paths
// agree with the reference AND with each other bit-for-bit, the layout identity
// claimed in ggml-amx.cpp is a measurement rather than an argument.
int check_bf16_native(int64_t M, int64_t N, int64_t K, int nth, std::mt19937 & rng, double tol) {
    const int64_t KB = K / 32;
    std::normal_distribution<float> dist(0.f, 1.f);

    std::vector<uint16_t> W((size_t)N * K);   // dense bf16 weights, N rows x K
    std::vector<uint16_t> A((size_t)M * K);   // dense bf16 activations
    for (auto & v : W) v = bf16_bits(dist(rng));
    for (auto & v : A) v = bf16_bits(dist(rng));

    std::vector<double> ref((size_t)M * N, 0.0);
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
            double s = 0.0;
            for (int64_t k = 0; k < K; ++k) {
                s += (double)bf16_bits_to_f32(W[(size_t)n * K + k]) *
                     (double)bf16_bits_to_f32(A[(size_t)m * K + k]);
            }
            ref[(size_t)m * N + n] = s;
        }
    }

    const int64_t max_out = std::max<int64_t>(1, (M * N) / 100000);
    std::vector<float> d1((size_t)M * N), d2((size_t)M * N);
    memset(d1.data(), 0xff, d1.size() * sizeof(float));   // NaN: catches missing overwrite

    run_gemm(GGML_TYPE_BF16, M, N, KB, W.data(), 2 * K, A.data(), 2 * K, d1.data(), N, nth);
    int rc = compare_bf16(d1.data(), ref.data(), M, N, K, tol, max_out, "BF16 dense  ");
    if (rc) return rc;

    if (N % 16 != 0) return 0;   // IQK never repacks such a tensor (ne[1] % 16)

    // IQK's repack: byte 4*k of chunk ib of each 16-row block holds the bf16
    // pair (w(k, 2ib), w(k, 2ib+1)), and a chunk is one tile row (64 B).
    std::vector<uint16_t> R((size_t)N * K, 0);
    for (int64_t blk = 0; blk < N / 16; ++blk) {
        for (int64_t ib = 0; ib < 16 * KB; ++ib) {
            for (int k = 0; k < 16; ++k) {
                const uint16_t * src = &W[(blk * 16 + k) * K + 2 * ib];
                uint16_t * out = &R[blk * 16 * K + 32 * ib + 2 * k];
                out[0] = src[0];
                out[1] = src[1];
            }
        }
    }

    memset(d2.data(), 0xff, d2.size() * sizeof(float));
    run_gemm(GGML_TYPE_BF16_R16, M, N, KB, R.data(), 2 * K, A.data(), 2 * K, d2.data(), N, nth);
    rc = compare_bf16(d2.data(), ref.data(), M, N, K, tol, max_out, "BF16 repacked");
    if (rc) return rc;

    // Both paths hand the engine the same bytes, so the results must be
    // bit-identical - a stronger statement than "both within tolerance".
    for (int64_t i = 0; i < M * N; ++i) {
        if (d1[i] != d2[i]) {
            fprintf(stderr, "FAIL BF16 dense vs repacked at [%lld,%lld]: %f vs %f\n",
                    (long long)(i / N), (long long)(i % N), d1[i], d2[i]);
            return 1;
        }
    }
    printf("PASS BF16 dense == repacked (bit-identical) M=%lld N=%lld K=%lld\n",
           (long long)M, (long long)N, (long long)K);
    return 0;
}

int run_correctness() {
    if (!ggml_amx_available()) {
        printf("AMX is not available on this machine/build, nothing to test\n");
        return 0;
    }

    std::mt19937 rng(1234);
    const shape_t shapes[] = {
        {1,   32,  64}, {2,   17,  32}, {2,   16,  32}, {4,   16,  96},
        {7,   63,  96}, {7,   32,  96}, {8,   32,  64}, {9,   17,  32},
        {15,  16,  96}, {16,   1,  64}, {17,  33, 128}, {31,  47,  32},
        {32,  32, 256}, {33,  16,  64}, {47,  63,  96}, {64, 100, 128},
        {100, 31,  32}, {512, 512, 512},
    };
    int rc = 0;
    // the default bf16 kernel, then the legacy int8 one; both must match
    // their own reference (bf16 tolerance covers fp32-accumulation drift).
    // The bf16 section is skipped on machines where tdpbf16ps does not
    // execute despite the CPUID flag (KVM guests, see quirks.md §11).
    const bool has_bf16 = ggml_amx_has_bf16();
    if (!has_bf16) printf("BF16 kernel not executable on this machine - skipping BF16 section\n");
    for (int mode = 0; mode < 2; ++mode) {
        const bool bf16 = (mode == 0);
        if (bf16 && !has_bf16) continue;
        // bf16 tolerance covers the fp32-accumulation drift AND, on the
        // Granite Rapids VM, a rare tdpbf16ps product anomaly (quirk 14):
        // ~2 of 262144 cells at K=512 deviate by ~0.1 from the exact
        // bf16-rounded dot product, deterministic per data.
        const double tol = bf16 ? 0.15 : 1e-4;
        if (bf16) printf("== correctness: BF16 kernel (default) ==\n");
        else      printf("== correctness: INT8 kernel (GGML_AMX_INT8=1) ==\n");
        for (const auto & s : shapes) {
            rc |= check_one<block_q4_0>(GGML_TYPE_Q4_0, s.m, s.n, s.k, 1, rng, bf16, tol);
            rc |= check_one<block_q8_0>(GGML_TYPE_Q8_0, s.m, s.n, s.k, 1, rng, bf16, tol);
        }
        const shape_t mt_shapes[] = {{9, 17, 32}, {31, 47, 96}, {64, 100, 128}, {512, 512, 512}};
        for (const auto & s : mt_shapes) {
            rc |= check_one<block_q4_0>(GGML_TYPE_Q4_0, s.m, s.n, s.k, 4, rng, bf16, tol);
            rc |= check_one<block_q8_0>(GGML_TYPE_Q8_0, s.m, s.n, s.k, 4, rng, bf16, tol);
        }
    }
    // prepack: the int8 kernel reading pre-cached VNNI tiles must match
    // the same reference as the per-call packing (bit-identical path)
    {
        printf("== correctness: INT8 kernel + weight prepack (GGML_AMX_PREPACK) ==\n");
        ggml_amx_set_prepack(1);
        for (const auto & s : shapes) {
            rc |= check_one<block_q4_0>(GGML_TYPE_Q4_0, s.m, s.n, s.k, 1, rng, false, 1e-4);
            rc |= check_one<block_q8_0>(GGML_TYPE_Q8_0, s.m, s.n, s.k, 1, rng, false, 1e-4);
        }
        const shape_t pp_mt[] = {{31, 47, 96}, {512, 512, 512}};
        for (const auto & s : pp_mt) {
            rc |= check_one<block_q4_0>(GGML_TYPE_Q4_0, s.m, s.n, s.k, 4, rng, false, 1e-4);
            rc |= check_one<block_q8_0>(GGML_TYPE_Q8_0, s.m, s.n, s.k, 4, rng, false, 1e-4);
        }
        ggml_amx_set_prepack(0);
    }
    // Native bf16 tensors: no block structure to decode, so the reference is
    // the exact sum of bf16 products. Both B sources (dense image, IQK repack)
    // must agree with it and with each other.
    if (has_bf16) {
        printf("== correctness: native bf16 tensors (GGML_TYPE_BF16 / BF16_R16) ==\n");
        for (const auto & s : shapes) {
            rc |= check_bf16_native(s.m, s.n, s.k, 1, rng, 0.15);
        }
        const shape_t b16_mt[] = {{9, 17, 32}, {31, 47, 96}, {64, 100, 128}, {512, 512, 512}};
        for (const auto & s : b16_mt) {
            rc |= check_bf16_native(s.m, s.n, s.k, 4, rng, 0.15);
        }
    }
    if (rc == 0) printf("all AMX GEMM correctness tests passed\n");
    return rc;
}

void bench_one(int type, int64_t M, int64_t N, int64_t K, int nth, std::mt19937 & rng, bool bf16) {
    const int64_t KB = K / 32;
    const size_t w_row = (type == GGML_TYPE_Q4_0) ? sizeof(block_q4_0) * KB : sizeof(block_q8_0) * KB;

    std::vector<float> wf((size_t)N * K), af((size_t)M * K);
    std::normal_distribution<float> dist(0.f, 1.f);
    for (auto & v : wf) v = dist(rng);
    for (auto & v : af) v = dist(rng);

    std::vector<uint8_t> W((size_t)N * w_row), A((size_t)M * sizeof(block_q8_0) * KB);
    for (int64_t n = 0; n < N; ++n) {
        if (type == GGML_TYPE_Q4_0) quantize_row_q4_0(wf.data() + n * K, W.data() + n * w_row, K);
        else                         quantize_row_q8_0(wf.data() + n * K, W.data() + n * w_row, K);
    }
    for (int64_t m = 0; m < M; ++m) {
        quantize_row_q8_0(af.data() + m * K, A.data() + m * sizeof(block_q8_0) * KB, K);
    }
    std::vector<float> dst((size_t)M * N);

    ggml_amx_set_int8(bf16 ? 0 : 1);
    run_gemm(type, M, N, KB, W.data(), w_row, A.data(), sizeof(block_q8_0) * KB, dst.data(), N, nth);

    const int reps = 3;
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r) {
        run_gemm(type, M, N, KB, W.data(), w_row, A.data(), sizeof(block_q8_0) * KB, dst.data(), N, nth);
    }
    auto t1 = std::chrono::steady_clock::now();
    const double dt = std::chrono::duration<double>(t1 - t0).count() / reps;
    const double gops = 2.0 * (double)M * N * K / dt / 1e9;
    printf("BENCH %s %-5s M=%-5lld N=%-5lld K=%-5lld nth=%-3d  %8.2f ms  %8.1f GOPS\n",
           bf16 ? "BF16" : "INT8",
           type == GGML_TYPE_Q4_0 ? "Q4_0" : "Q8_0",
           (long long)M, (long long)N, (long long)K, nth, dt * 1e3, gops);
}

// The same bf16 data through the two B sources: the dense image (a transpose on
// every call) and IQK's repack image (no pack at all). The gap between these
// two numbers IS the service cost the kernel carries, measured on an otherwise
// identical multiply - which is the whole 24%-vs-88% saturation argument.
void bench_bf16_native(int64_t M, int64_t N, int64_t K, int nth, std::mt19937 & rng) {
    const int64_t KB = K / 32;
    std::normal_distribution<float> dist(0.f, 1.f);
    std::vector<uint16_t> W((size_t)N * K), A((size_t)M * K), R((size_t)N * K, 0);
    for (auto & v : W) v = bf16_bits(dist(rng));
    for (auto & v : A) v = bf16_bits(dist(rng));
    for (int64_t blk = 0; blk < N / 16; ++blk) {
        for (int64_t ib = 0; ib < 16 * KB; ++ib) {
            for (int k = 0; k < 16; ++k) {
                const uint16_t * src = &W[(blk * 16 + k) * K + 2 * ib];
                uint16_t * out = &R[blk * 16 * K + 32 * ib + 2 * k];
                out[0] = src[0];
                out[1] = src[1];
            }
        }
    }
    std::vector<float> dst((size_t)M * N);
    const int reps = 3;
    for (int pass = 0; pass < 2; ++pass) {
        const int    type = pass ? GGML_TYPE_BF16_R16 : GGML_TYPE_BF16;
        const void * w    = pass ? (const void *)R.data() : (const void *)W.data();
        run_gemm(type, M, N, KB, w, 2 * K, A.data(), 2 * K, dst.data(), N, nth);   // warmup
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) {
            run_gemm(type, M, N, KB, w, 2 * K, A.data(), 2 * K, dst.data(), N, nth);
        }
        auto t1 = std::chrono::steady_clock::now();
        const double dt = std::chrono::duration<double>(t1 - t0).count() / reps;
        printf("BENCH %-14s M=%-5lld N=%-5lld K=%-5lld nth=%-3d  %8.2f ms  %8.1f GOPS\n",
               pass ? "BF16 repacked" : "BF16 dense",
               (long long)M, (long long)N, (long long)K, nth, dt * 1e3,
               2.0 * (double)M * N * K / dt / 1e9);
    }
}

int run_bench() {
    if (!ggml_amx_available()) {
        printf("AMX is not available on this machine/build, nothing to bench\n");
        return 0;
    }
    std::mt19937 rng(42);
    unsigned hw = std::thread::hardware_concurrency();
    const int nth = (int)std::max(1u, std::min(hw, 64u));
    printf("bench with %d threads\n", nth);
    const bool has_bf16 = ggml_amx_has_bf16();
    if (!has_bf16) printf("BF16 kernel not executable on this machine - benching INT8 only\n");
    for (int mode = 0; mode < 2; ++mode) {
        const bool bf16 = (mode == 0);
        if (bf16 && !has_bf16) continue;
        printf(bf16 ? "-- bf16 kernel --\n" : "-- int8 kernel --\n");
        bench_one(GGML_TYPE_Q4_0, 512, 4096, 4096, nth, rng, bf16);
        bench_one(GGML_TYPE_Q8_0, 512, 4096, 4096, nth, rng, bf16);
        bench_one(GGML_TYPE_Q4_0, 512, 4096, 11008, nth, rng, bf16);
        bench_one(GGML_TYPE_Q4_0, 2048, 4096, 4096, nth, rng, bf16);
        if (!bf16) {
            // steady-state prepack numbers: bench_one's warmup call fills
            // the cache, the timed reps reuse it
            printf("-- int8 kernel + weight prepack --\n");
            ggml_amx_set_prepack(1);
            bench_one(GGML_TYPE_Q4_0, 512, 4096, 4096, nth, rng, false);
            bench_one(GGML_TYPE_Q8_0, 512, 4096, 4096, nth, rng, false);
            bench_one(GGML_TYPE_Q4_0, 512, 4096, 11008, nth, rng, false);
            bench_one(GGML_TYPE_Q4_0, 2048, 4096, 4096, nth, rng, false);
            ggml_amx_set_prepack(0);
        }
    }
    if (has_bf16) {
        printf("-- native bf16 tensors (dense vs IQK repack image) --\n");
        bench_bf16_native(512, 4096, 4096, nth, rng);
        bench_bf16_native(2048, 4096, 4096, nth, rng);
        // The shapes above are best case: a long K-loop amortizes the drain
        // (4 tile stores per window). Real Qwen3-1.7B tensors have K = 2048,
        // so the K-loop per window is half as long and the drain share doubles.
        // These are the shapes an end-to-end run actually sees, and they decide
        // whether the kernel-level win can show up in a model at all.
        printf("-- real model shapes (Qwen3-1.7B: hidden 2048, intermediate 6400) --\n");
        bench_bf16_native(512, 2048, 2048, nth, rng);   // q_proj / o_proj
        bench_bf16_native(512, 1024, 2048, nth, rng);   // k_proj, v_proj (8 kv heads)
        bench_bf16_native(512, 6400, 2048, nth, rng);   // gate/up
        bench_bf16_native(512, 2048, 6400, nth, rng);   // down_proj
        bench_bf16_native(1,   2048, 2048, nth, rng);   // token generation (memory-bound)
    }
    return 0;
}

}  // namespace

int main(int argc, char ** argv) {
    // ggml_init fills ggml_table_f32_f16 used by GGML_FP16_TO_FP32 in the kernel
    struct ggml_init_params ip = {};
    ip.mem_size   = 0;
    ip.mem_buffer = NULL;
    ip.no_alloc   = true;
    struct ggml_context * ctx = ggml_init(ip);

    printf("ggml_amx_available: %s\n", ggml_amx_available() ? "yes" : "no");
    printf("ggml_cpu_has_amx_int8: %d\n", ggml_cpu_has_amx_int8());
    int rc;
    if (argc > 1 && strcmp(argv[1], "diag") == 0) {
        rc = ggml_amx_diag();
    } else if (argc > 1 && strcmp(argv[1], "bench") == 0) {
        rc = run_bench();
    } else {
        rc = run_correctness();
    }
    ggml_free(ctx);
    return rc;
}
