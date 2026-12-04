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
