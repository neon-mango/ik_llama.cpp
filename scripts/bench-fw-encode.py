#!/usr/bin/env python3
"""Whisper encoder benchmark for an AMX machine.

Encoder only, so the measurement is the GEMM part of the encoder graph. The point
of the script is the number of rows one matmul receives: one 30 s window is one
graph, so a single request already gives 1500 rows (n_audio_ctx in whisper.cpp).
Batching multiplies that number, which is the same effect as a larger ubatch in an
LLM server, but here it is visible without any server.

Everything is read from the environment so one script can be run for any row of the
matrix, and every row is measured in a separate process: the model is loaded once
per process, and no state carries from one configuration to another.

  CT        compute type passed to ctranslate2 (int8, float32)
  B         batch, i.e. number of windows in one call
  THREADS   cpu_threads for ctranslate2
  MODEL     faster-whisper model name (default medium)

MKL_ENABLE_INSTRUCTIONS is read by the process at runtime, so the same binary is
run at different ISA levels; that is what makes the comparison fair.
"""

import os
import time

import numpy as np

import ctranslate2
from faster_whisper import WhisperModel
from faster_whisper.feature_extractor import FeatureExtractor

FE = FeatureExtractor()
rng = np.random.default_rng(0)
audio = (rng.standard_normal(16000 * 30) * 0.05).astype(np.float32)


def log(msg):
    print(msg, flush=True)


def bench(model, features, reps=3, warmup=1):
    for _ in range(warmup):
        model.model.encode(features)
    t0 = time.perf_counter()
    for _ in range(reps):
        out = model.model.encode(features)
    return (time.perf_counter() - t0) / reps, out


def main():
    mkl = os.environ.get("MKL_ENABLE_INSTRUCTIONS", "unset")
    ct2_isa = os.environ.get("CT2_FORCE_CPU_ISA", "unset")
    compute_type = os.environ.get("CT", "int8")
    batch = int(os.environ.get("B", "1"))
    threads = int(os.environ.get("THREADS", "2"))
    model_name = os.environ.get("MODEL", "medium")

    model = WhisperModel(model_name, device="cpu", compute_type=compute_type, cpu_threads=threads)

    # The feature extractor pads the window to 3001 frames; cut back to the
    # canonical 3000 so the number of rows is exactly 1500 per window.
    features = np.stack([FE(audio) for _ in range(batch)])[:, :, :3000]
    sv = ctranslate2.StorageView.from_array(np.ascontiguousarray(features, dtype=np.float32))

    dt, out = bench(model, sv)
    log(
        "mkl=%s ct2_isa=%s threads=%d compute_type=%s batch=%d rows=%d out=%s encode=%.4f s"
        % (mkl, ct2_isa, threads, compute_type, batch, batch * 1500, out.shape, dt)
    )


if __name__ == "__main__":
    main()
