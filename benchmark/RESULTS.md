# `package:litert` Benchmark Results

Generated from 3-round benchmark (`3` Dart AOT round(s), `3` Python round(s), `17` workloads).

## End-to-End Inference Latency (write + run + read)

Median time per call across rounds. Ratios in parentheses are relative to `ours reusable 1t` (`< 1.00×` = faster, `> 1.00×` = slower).

| Workload | ours reusable 1t | ours one-shot 1t | ours reusable 4t | py CompiledModel 1t | py CompiledModel 4t | py Interpreter 1t | numpy |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cnn_classifier` | 2.64 µs | 5.88 µs (2.23×) | 5.77 µs (2.19×) | 6.35 µs (2.41×) | 10.6 µs (4.03×) | 2.46 µs (0.93×) | 53.2 µs (20.2×) |
| `dynamic_mlp/b1` | 2.12 µs | 5.26 µs (2.48×) | 2.15 µs (1.01×) | 5.89 µs (2.78×) | 5.93 µs (2.80×) | 2.00 µs (0.95×) | 15.8 µs (7.44×) |
| `dynamic_mlp/b16` | 3.42 µs | 7.03 µs (2.06×) | 7.60 µs (2.23×) | 7.59 µs (2.22×) | 12.1 µs (3.55×) | 3.12 µs (0.91×) | 18.6 µs (5.46×) |
| `dynamic_mlp/b128` | 8.61 µs | 12.8 µs (1.49×) | 10.7 µs (1.25×) | 12.9 µs (1.50×) | 15.1 µs (1.75×) | 8.44 µs (0.98×) | 40.2 µs (4.67×) |
| `quantized_int8_mlp` | 2.04 µs | 5.10 µs (2.50×) | 2.02 µs (0.99×) | 5.69 µs (2.79×) | 5.71 µs (2.80×) | 1.88 µs (0.92×) | 9.53 µs (4.67×) |
| `conv2d_int8` | 2.34 µs | 5.16 µs (2.20×) | 3.54 µs (1.51×) | 6.38 µs (2.72×) | 7.65 µs (3.26×) | 2.05 µs (0.87×) | — |
| `multi_sig/encode` | 2.05 µs | 5.31 µs (2.59×) | 2.02 µs (0.98×) | 5.56 µs (2.71×) | 5.55 µs (2.71×) | 1.89 µs (0.92×) | 3.97 µs (1.94×) |
| `softmax` | 2.95 µs | 7.34 µs (2.49×) | 5.29 µs (1.79×) | 7.22 µs (2.45×) | 9.42 µs (3.19×) | 2.86 µs (0.97×) | 16.5 µs (5.59×) |
| `rope` | 880 µs | 1.24 ms (1.41×) | 447 µs (0.51×) | 972 µs (1.10×) | 471 µs (0.54×) | 947 µs (1.08×) | — |
| `k_einsum` | 83.1 µs | 106 µs (1.28×) | 62.4 µs (0.75×) | 92.4 µs (1.11×) | 69.0 µs (0.83×) | 81.9 µs (0.99×) | — |
| `q_einsum` | 302 µs | 652 µs (2.16×) | 144 µs (0.48×) | 310 µs (1.03×) | 159 µs (0.53×) | 298 µs (0.99×) | — |
| `attn_vec_einsum` | 277 µs | 632 µs (2.28×) | 132 µs (0.48×) | 292 µs (1.05×) | 147 µs (0.53×) | 279 µs (1.01×) | — |
| `fully_connected_3d` | 632 µs | 960 µs (1.52×) | 635 µs (1.00×) | 1.10 ms (1.75×) | 1.10 ms (1.74×) | 1.09 ms (1.73×) | 271 µs (0.43×) |
| `rms_norm` | 1.06 ms | 2.75 ms (2.60×) | 766 µs (0.73×) | 1.23 ms (1.17×) | 831 µs (0.79×) | 1.08 ms (1.02×) | 5.44 ms (5.15×) |
| `batch_matmul` | 381 µs | 854 µs (2.24×) | 205 µs (0.54×) | 393 µs (1.03×) | 217 µs (0.57×) | 381 µs (1.00×) | 336 µs (0.88×) |
| `conv2d_relu` | 26.5 ms | 28.5 ms (1.07×) | 6.37 ms (0.24×) | 37.0 ms (1.40×) | 8.96 ms (0.34×) | 37.1 ms (1.40×) | — |
| `depthwise_conv2d_relu` | 508 µs | 950 µs (1.87×) | 360 µs (0.71×) | 493 µs (0.97×) | 369 µs (0.73×) | 488 µs (0.96×) | — |

## Pure Dispatch & Kernel Execution (`run()` only, no host copy, 1 thread)

Pre-populated `TensorBuffer`s, timing pure inference dispatch without host copy. Ratios in parentheses are relative to `ours run() 1t`.

| Workload | ours run() 1t | ours raw FFI 1t | py CompiledModel run() 1t | Dart wrapper overhead (`run()` − raw FFI) |
| :--- | ---: | ---: | ---: | ---: |
| `cnn_classifier` | 1.86 µs | 1.53 µs (0.82×) | 2.78 µs (1.50×) | +335 ns |
| `dynamic_mlp/b1` | 1.38 µs | 1.06 µs (0.77×) | 2.36 µs (1.71×) | +323 ns |
| `dynamic_mlp/b16` | 2.43 µs | 2.07 µs (0.85×) | 3.46 µs (1.43×) | +362 ns |
| `dynamic_mlp/b128` | 7.46 µs | 6.91 µs (0.93×) | 8.62 µs (1.16×) | +549 ns |
| `quantized_int8_mlp` | 1.27 µs | 1.00 µs (0.79×) | 2.17 µs (1.70×) | +274 ns |
| `conv2d_int8` | 1.51 µs | 1.17 µs (0.78×) | 2.45 µs (1.62×) | +338 ns |
| `multi_sig/encode` | 1.29 µs | 972 ns (0.76×) | 2.17 µs (1.68×) | +314 ns |
| `softmax` | 1.87 µs | 1.52 µs (0.81×) | 2.83 µs (1.51×) | +352 ns |
| `rope` | 831 µs | 830 µs (1.00×) | 902 µs (1.08×) | +734 ns |
| `k_einsum` | 56.9 µs | 56.3 µs (0.99×) | 58.3 µs (1.02×) | +594 ns |
| `q_einsum` | 251 µs | 248 µs (0.99×) | 253 µs (1.01×) | +2.99 µs |
| `attn_vec_einsum` | 221 µs | 220 µs (1.00×) | 226 µs (1.02×) | +1.01 µs |
| `fully_connected_3d` | 572 µs | 563 µs (0.98×) | 1.04 ms (1.82×) | +8.62 µs |
| `rms_norm` | 418 µs | 419 µs (1.00×) | 475 µs (1.14×) | -1.51 µs |
| `batch_matmul` | 286 µs | 287 µs (1.01×) | 292 µs (1.02×) | -1.46 µs |
| `conv2d_relu` | 24.3 ms | 24.2 ms (0.99×) | 35.4 ms (1.46×) | +155 µs |
| `depthwise_conv2d_relu` | 367 µs | 356 µs (0.97×) | 357 µs (0.97×) | +11.2 µs |

## Model Load + Compile Latency (1 thread)

One-time model load + compilation latency (`Model.fromFile` + `CompiledModel.fromModel` in Dart vs `CompiledModel.from_file` and `Interpreter` + `allocate_tensors` in Python; disposal excluded from timing). Ratios relative to `ours CompiledModel`.

| Model | ours CompiledModel | py CompiledModel | py Interpreter |
| :--- | ---: | ---: | ---: |
| `cnn_classifier` | 119 µs | 249 µs (2.10×) | 147 µs (1.24×) |
| `rope` | 127 µs | 253 µs (1.99×) | 207 µs (1.63×) |
| `q_einsum` | 110 µs | 235 µs (2.13×) | 199 µs (1.80×) |
| `conv2d_relu` | 75.4 µs | 188 µs (2.49×) | 102 µs (1.35×) |

## Correctness Verification

Status: **PASS** (146/146 cross-runtime output checks passed on bit-identical deterministic inputs).

| Comparison | Passed | Max Sampled Abs Diff | Max Rel L2 Diff |
| :--- | :---: | ---: | ---: |
| Dart `run()` / raw FFI / one-shot vs Dart reusable 1t | 51/51 | 0.00e+00 | 0.00e+00 |
| Dart reusable 4t vs Dart reusable 1t | 17/17 | 0.00e+00 | 0.00e+00 |
| Python `CompiledModel` 1t vs Dart reusable 1t | 34/34 | 0.00e+00 | 7.09e-13 |
| Python `CompiledModel` 4t vs Dart reusable 1t | 17/17 | 0.00e+00 | 7.09e-13 |
| Python `Interpreter` 1t vs Dart reusable 1t | 17/17 | 0.00e+00 | 7.09e-13 |
| Pure NumPy oracle vs Dart reusable 1t | 10/10 | 1.19e-07 | 6.04e-08 |

## Measurement Stability

| Variant | Median Within-Round IQR | Median Round-to-Round Spread |
| :--- | ---: | ---: |
| `dart_reusable_1t` | 1.80% | 5.14% |
| `dart_run_only_1t` | 0.90% | 2.09% |
| `dart_oneshot_1t` | 3.08% | 4.30% |
| `dart_raw_ffi_1t` | 1.41% | 3.61% |
| `dart_reusable_4t` | 3.13% | 4.73% |
| `py_cm_reusable_1t` | 0.86% | 2.25% |
| `py_cm_run_only_1t` | 0.59% | 2.85% |
| `py_cm_reusable_4t` | 1.32% | 3.63% |
| `py_interp_1t` | 0.75% | 2.47% |
| `numpy` | 0.55% | 3.18% |

## Machine and Versions

- **Timestamp (UTC)**: 2026-12-04T14:55:33Z
- **CPU**: Intel(R) Xeon(R) CPU @ 2.60GHz (24 physical / 48 logical)
- **Caches**: L1d: 1.1 MiB (24 instances), L1i: 768 KiB (24 instances), L2: 30 MiB (24 instances), L3: 54 MiB (1 instance)
- **SIMD flags**: `sse4_1, sse4_2, avx, avx2, fma, f16c, avx512f, avx512bw, avx512vl, avx512_vnni`
- **OS / Kernel**: Linux-7.1.6-1rodete1-amd64-x86_64-with-glibc2.43 (`x86_64`)
- **Load average at start**: 4.29, 12.93, 13.88
- **Dart SDK**: Dart SDK version: 3.14.0-5.0.dev (dev) (Thu Jul 9 05:02:12 2026 -0700) on "linux_x64"
- **`package:litert`**: `0.1.1`
- **LiteRT runtime ABI**: `1.7.0`
- **Python**: `3.13.18`
- **`ai-edge-litert`**: `2.4.1`
- **NumPy**: `2.5.5` (BLAS constrained to 1 thread)

## Methodology

- **AOT Dart binary**: `benchmark/dart/bin/litert_bench.dart` is compiled ahead-of-time via `dart build cli` (bundling the `libLiteRt` native asset) so no JIT warmup or `dart run` overhead is measured.
- **Bit-identical inputs**: Both Dart and Python synthesize identical deterministic inputs using 64-bit integer arithmetic mapped to exact dyadic `float32` rationals, `int8` values in `[-60, 60]`, and `int32` indices in `[0, 127]`.
- **Adaptive sampling**: Each variant warms up for ≥ 100.0 ms, calibrates an inner repeat count targeting ≥ 20.0 ms per sample, and collects up to 15 samples (minimum 5, capped at 3.0 s/case).
- **Multi-round aggregation & serialization**: `benchmark/run.sh` acquires an exclusive `flock` lock, runs 3 independent round(s) of Dart and Python, and reports the median of round medians.
- **Fair single-thread NumPy baseline**: `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, and `MKL_NUM_THREADS=1` keep NumPy single-threaded in the 1-thread comparison while LiteRT's pthreadpool remains controlled exclusively by `num_threads`.

## Interpretation

All numbers above are from the 3-round run recorded in `benchmark/results/`.
Ratios in the end-to-end table are relative to `ours reusable 1t` (pre-allocated
`TensorBuffer`s with `withLockedBytes` on 1 thread).

### Reusable buffers vs one-shot calls

- On small models (`cnn_classifier`, `dynamic_mlp/b1`, `quantized_int8_mlp`,
  `conv2d_int8`, `multi_sig/encode`, `softmax`), `ours reusable 1t` takes
  2.0-3.4 us, which is 2.1-2.6x faster than `ours one-shot 1t` (5.1-7.3 us).
  The difference is allocating and freeing native `TensorBuffer` handles on
  every call.
- On large models (`conv2d_relu`, 26.5 ms vs 28.5 ms), kernel compute dominates
  and one-shot overhead drops to ~7%.

### Dart AOT FFI vs Python bindings

- On small models, `ours reusable 1t` is 2.2-2.8x faster than Python
  `CompiledModel` (2.0-3.4 us vs 5.6-7.6 us), mostly because Dart AOT calls
  `@ffi.Native` directly instead of going through pybind11 and CPython wrapper
  objects.
- Comparing `ours run() 1t` against `ours raw FFI 1t` puts the high-level
  `CompiledModel.run()` wrapper overhead at ~270-360 ns on small models.
- Python's legacy `Interpreter` is slightly faster than `CompiledModel` on
  sub-10 us models (1.9-3.1 us vs 2.0-3.4 us in Dart) because it writes directly
  into flat tensor buffers without `TensorBuffer` lock/unlock calls, and roughly
  matches Dart on medium models. On `conv2d_relu` (26.5 ms vs 37.1 ms) and
  `fully_connected_3d` (632 us vs 1.09 ms), Dart's bundled `libLiteRt.so` is
  ~1.4-1.7x faster than the PyPI wheel's library, likely due to differences in
  how the two official builds were compiled.

### Multi-threading (`numThreads: 4` vs `1`)

- Compute-heavy models scale well to 4 threads: `conv2d_relu` drops from 26.5 ms
  to 6.37 ms (4.2x faster), `q_einsum` and `attn_vec_einsum` drop by ~2.1x,
  `rope` by ~2.0x, and `batch_matmul` by ~1.9x.
- Tiny sub-10 us models get slower with 4 threads (`cnn_classifier`: 2.64 us ->
  5.77 us) because thread-pool wakeup and synchronization outweigh the math. Use
  `numThreads: 1` for tiny graphs and `numThreads: 4` (or more) for larger
  vision and transformer layers.

### LiteRT vs NumPy

- Pure NumPy (constrained to 1 BLAS thread) is faster on single dense BLAS calls
  such as `fully_connected_3d` (271 us vs 632 us) and `batch_matmul` (336 us vs
  381 us).
- On multi-op graphs where LiteRT fuses layers and avoids per-op Python
  dispatch, `ours reusable 1t` is much faster than NumPy: 20.2x on
  `cnn_classifier`, 4.7-7.4x on `dynamic_mlp`, 5.2x on `rms_norm`, and 5.6x on
  `softmax`.

### Model load and compile time

- One-time `Model.fromFile` + `CompiledModel.fromModel` takes 75-127 us on the
  tested models, ~2.0-2.5x faster than Python `CompiledModel.from_file`
  (188-253 us) and ~1.2-1.8x faster than Python `Interpreter` (102-207 us).
