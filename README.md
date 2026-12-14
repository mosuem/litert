# litert

[![pub package](https://img.shields.io/pub/v/litert.svg)](https://pub.dev/packages/litert)
[![pub points](https://img.shields.io/pub/points/litert)](https://pub.dev/packages/litert/score)
[![CI](https://github.com/mosuem/litert/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/mosuem/litert/actions/workflows/ci.yml)
[![Publish](https://github.com/mosuem/litert/actions/workflows/publish.yaml/badge.svg)](https://github.com/mosuem/litert/actions/workflows/publish.yaml)

General [LiteRT](https://ai.google.dev/edge/litert) (formerly TensorFlow Lite)
inference for Dart, backed by the official `libLiteRt` CompiledModel C API.
Prebuilt libraries ship through Dart native assets, so `dart pub add litert` is
all it takes - no system install or Flutter dependency needed.

## Related packages

- If you want to run generative LLMs in `.litertlm` format (such as Gemma or
  Qwen), see [`litert_dart`](https://pub.dev/packages/litert_dart) or
  [`litertlm_dart`](https://pub.dev/packages/litertlm_dart) instead - those wrap
  LiteRT-LM, whereas `package:litert` wraps the general LiteRT runtime for
  `.tflite` models.
- For Flutter-specific integrations such as Web runtimes, Play Services, or the
  legacy `tflite_flutter` `Interpreter` API, see
  [`flutter_litert`](https://pub.dev/packages/flutter_litert).

## Why litert?

- Pure Dart with no Flutter dependency - works in CLI tools, servers, AOT
  binaries, and Flutter apps.
- Wraps the LiteRT Next `CompiledModel` C API (`libLiteRt` v2.4.1) with support
  for dynamic input shapes, multiple signatures, CPU threading options,
  quantization metadata, and reusable `TensorBuffer`s.
- Both one-shot helpers (`runFloat32`, `runBytes`) and zero-copy reusable
  `TensorBuffer`s (`withLockedBytes`, `run`).
- Full raw C API available via `package:litert/ffi.dart`.
- Prebuilt libraries for 13 targets, built from the LiteRT sources and
  downloaded automatically via Dart build hooks, verified against pinned
  SHA-256 digests.
- Verified by a 4-tier differential conformance suite comparing Dart outputs
  against Python `ai-edge-litert` (`CompiledModel` and `Interpreter`) and NumPy.
- In [the benchmarks](https://github.com/mosuem/litert/blob/main/benchmark/RESULTS.md),
  reusable `TensorBuffer`s run small models in 2-3.4 us (2.2-2.8x faster than
  Python `CompiledModel`, ~300 ns over raw FFI) and scale up to 4.2x with 4 CPU
  threads on `conv2d_relu`.

## Quick start

```bash
dart pub add litert
```

```dart
import 'dart:typed_data';
import 'package:litert/litert.dart';

void main() {
  final model = CompiledModel.fromFile('model.tflite');
  try {
    final outputs = model.runFloat32([
      Float32List.fromList([1.0, 2.0, 3.0, 4.0]),
    ]);
    print(outputs.first);
  } finally {
    model.dispose();
  }
}
```

The one-shot helpers allocate input and output buffers on every call. To run
inference repeatedly without reallocating, create the buffers once and reuse
them:

```dart
import 'dart:typed_data';
import 'package:litert/litert.dart';

void main() {
  final model = CompiledModel.fromFile('model.tflite');
  final inputs = model.createInputBuffers();
  final outputs = model.createOutputBuffers();
  try {
    inputs.first.writeFloat32(Float32List.fromList([1.0, 2.0, 3.0, 4.0]));
    model.run(inputs: inputs, outputs: outputs);
    print(outputs.first.readFloat32());
  } finally {
    for (final buffer in [...inputs, ...outputs]) {
      buffer.dispose();
    }
    model.dispose();
  }
}
```

## Examples

- [`example/litert_example.dart`](https://github.com/mosuem/litert/blob/main/example/litert_example.dart) -
  short tour of one-shot inference and reusable `TensorBuffer`s.
- [`example/cnn_classifier_example.dart`](https://github.com/mosuem/litert/blob/main/example/cnn_classifier_example.dart) -
  end-to-end 2D CNN classification on 8x8 patterns using zero-copy locked
  buffers and CPU thread options.
- [`example/transformer_attention_example.dart`](https://github.com/mosuem/litert/blob/main/example/transformer_attention_example.dart) -
  multi-model Transformer grouped-query attention pipeline (`q_einsum`,
  `k_einsum`, mixed `float32`/`int32` `rope`, and `attn_vec_einsum`) sharing
  one `Environment`.
- [`example/dynamic_multi_signature_example.dart`](https://github.com/mosuem/litert/blob/main/example/dynamic_multi_signature_example.dart) -
  dynamic batch resizing, switching across multiple signatures with buffer
  chaining, and per-tensor `int8` quantization.

See the [API reference](https://pub.dev/documentation/litert/latest/) for the
rest of the API.

## Benchmarks

Median end-to-end inference latency (write input, run, read output) from a
3-round AOT benchmark on Linux x86_64 (`litert` 0.1.1 vs Python
`ai-edge-litert` 2.4.1 and single-threaded NumPy 2.5.5). Ratios are relative to
`ours reusable 1t` (higher means slower than `ours reusable 1t`).

| Workload | ours reusable 1t | ours one-shot 1t | ours reusable 4t | py CompiledModel 1t | py Interpreter 1t | numpy |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cnn_classifier` | 2.64 us | 5.88 us (2.23x) | 5.77 us (2.19x) | 6.35 us (2.41x) | 2.46 us (0.93x) | 53.2 us (20.2x) |
| `dynamic_mlp/b1` | 2.12 us | 5.26 us (2.48x) | 2.15 us (1.01x) | 5.89 us (2.78x) | 2.00 us (0.95x) | 15.8 us (7.44x) |
| `quantized_int8_mlp` | 2.04 us | 5.10 us (2.50x) | 2.02 us (0.99x) | 5.69 us (2.79x) | 1.88 us (0.92x) | 9.53 us (4.67x) |
| `softmax` | 2.95 us | 7.34 us (2.49x) | 5.29 us (1.79x) | 7.22 us (2.45x) | 2.86 us (0.97x) | 16.5 us (5.59x) |
| `q_einsum` | 302 us | 652 us (2.16x) | 144 us (0.48x) | 310 us (1.03x) | 298 us (0.99x) | - |
| `rope` | 880 us | 1.24 ms (1.41x) | 447 us (0.51x) | 972 us (1.10x) | 947 us (1.08x) | - |
| `rms_norm` | 1.06 ms | 2.75 ms (2.60x) | 766 us (0.73x) | 1.23 ms (1.17x) | 1.08 ms (1.02x) | 5.44 ms (5.15x) |
| `conv2d_relu` | 26.5 ms | 28.5 ms (1.07x) | 6.37 ms (0.24x) | 37.0 ms (1.40x) | 37.1 ms (1.40x) | - |

- On small models, `ours reusable 1t` is 2.2-2.8x faster than Python
  `CompiledModel` and 2.1-2.6x faster than `ours one-shot 1t`. High-level
  `CompiledModel.run()` adds ~270-360 ns over raw `package:litert/ffi.dart`.
- On larger compute-bound models, 4 CPU threads speed up `conv2d_relu` by 4.2x
  and `q_einsum` / `rope` by ~2x. Tiny sub-10 us models are faster on 1 thread.
- Cold `Model.fromFile` + `CompiledModel.fromModel` takes 75-127 us, ~2.0-2.5x
  faster than Python `CompiledModel` and ~1.2-1.8x faster than Python
  `Interpreter`.

See [benchmark/RESULTS.md](https://github.com/mosuem/litert/blob/main/benchmark/RESULTS.md)
for all 17 workloads, pure `run()` vs raw FFI numbers, compile times,
methodology, and correctness checks (146/146 passed).

## Platforms

The package downloads a prebuilt `libLiteRt` for 13 targets: Android (`arm`,
`arm64`, `riscv64`, `x64`), iOS (`arm64`, and `arm64` and `x64` simulators),
Linux (`arm64`, `x64`), macOS (`arm64`, `x64`), and Windows (`arm64`, `x64`).
It is downloaded from the
[GitHub releases](https://github.com/mosuem/litert/releases) of this package
during the first build, verified against pinned SHA-256 digests, and cached.

The libraries are built from the LiteRT 2.4.1 sources with CMake by
[`artifacts-build.yml`](https://github.com/mosuem/litert/blob/main/.github/workflows/artifacts-build.yml).
They run models on the CPU with XNNPACK, and export only the C functions of the
bindings. On the nine targets for which upstream LiteRT has a GPU accelerator,
the default library can also load a GPU accelerator and NPU dispatch libraries
at runtime, but does not contain one, see [GPU](#gpu). macOS x64, Windows
arm64, Android riscv64 and the x64 iOS simulator get a CPU-only library.

The default libraries are smaller than the official ones on iOS, macOS and
Windows, for example 5.7 MB instead of 8.3 MB for iOS, about the same on
linux-x64 with 9.3 MB instead of 9.5 MB, and larger on Android and linux-arm64,
for example 7.3 MB instead of 5.7 MB for android-arm64. They need glibc 2.28 on
Linux, iOS 13 (14 in the arm64 simulator), and macOS 11 (10.15 on Intel).

The CPU-only libraries are 0.6 to 1.2 MB smaller than the default ones, for
example 8.2 MB for linux-x64, 5.1 MB for iOS, and 6.2 MB for android-arm64. To
bundle them on all targets, set the `accelerator` user-define in the
`pubspec.yaml` of your app:

```yaml
hooks:
  user_defines:
    litert:
      accelerator: cpu
```

The default library looks for the GPU and NPU accelerators when an
`Environment` registers them. `CompiledModel.fromFile` and `fromBuffer` create
an environment which only registers the accelerators the model is compiled
for, so models for the CPU are not affected. An `Environment` you create
yourself registers all of them by default. On linux-x64, that took about 7 ms
for the first environment of a process and about 1 ms for later ones, and
LiteRT logs two warnings each time, that no GPU and no NPU accelerator could
be loaded. Pass the accelerators you use to avoid both:

```dart
final environment = Environment.create(
  const EnvironmentOptions(acceleratorsToRegister: {Accelerator.cpu}),
);
```

The package has no link hook for tree-shaking. Every model needs
`LiteRtCreateCompiledModel`, which reaches all the kernels through the op
resolver, so linking only the functions an application uses saves about 2%.
In a test on linux-x64, a CPU-only library exporting all 355 bound functions
was 8.22 MB, one with only the 79 functions of `package:litert/litert.dart`
8.05 MB, and one with only the four needed to run a model 8.01 MB. Leaving out the kernels which a model does not
use would need its list of ops at build time, which is not supported.

### GPU

To run models on the GPU, set the `accelerator` user-define in the
`pubspec.yaml` of your app:

```yaml
hooks:
  user_defines:
    litert:
      accelerator: gpu
```

and compile for the GPU:

```dart
final model = CompiledModel.fromFile(
  'model.tflite',
  options: CompiledModelOptions(
    accelerators: {Accelerator.gpu, Accelerator.cpu},
  ),
);
```

The build hook then also bundles the GPU accelerator of upstream LiteRT, which
`libLiteRt` loads at runtime: WebGPU on Linux and Windows x64, Metal on macOS
arm64 and iOS, and OpenCL or OpenGL on Android. The accelerators are much
larger than `libLiteRt`. With one, the libraries are for example 26.7 MB
instead of 9.3 MB for linux-x64, 14.9 MB instead of 5.6 MB for macos-arm64, and
10.7 MB instead of 7.3 MB for android-arm64. macOS x64, Windows arm64, Android
riscv64 and the x64 iOS simulator have no GPU accelerator upstream, so they get
the CPU-only library.

Without `accelerator: gpu`, the default `libLiteRt` still has GPU support, but
there is no accelerator for it to load, so compiling for `{Accelerator.gpu}`
fails. This is so that a package which depends on `litert`, and so cannot set
the user-defines of your app, can bundle an accelerator itself: `libLiteRt`
looks for it in its own directory, under the name it has upstream.

With `Accelerator.cpu` in the set, LiteRT runs the operations on the CPU which
the GPU does not support. Compiling fails if the GPU cannot be initialized, for
example on a machine without a Vulkan driver on Linux, so catch the
`LiteRtException` and compile for `{Accelerator.cpu}` in that case.

The GPU accelerators are binaries of Google's LiteRT release under the Apache
License 2.0. Their license and third-party notices are in the
[binaries release](https://github.com/mosuem/litert/releases) as
`LICENSE-litert-gpu.txt` and `THIRD_PARTY_NOTICE-litert-gpu.txt`, include them
when you distribute your app.

WebGPU on Windows uses Direct3D 12 and needs the DirectX shader compiler,
`dxcompiler.dll` and `dxil.dll`, which are not bundled. Place both DLLs next to
your executable or next to `libLiteRtWebGpuAccelerator.dll` so Dawn can load
them.

`accelerator` applies to the default `fetch` build mode only.

### System and local libraries

To use a library installed on the system instead, set the build mode in the
`pubspec.yaml` of your app:

```yaml
hooks:
  user_defines:
    litert:
      buildMode: system
      # Optional override (library name or absolute path):
      # library: /usr/local/lib/libLiteRt.so
```

To bundle your own build instead, use `buildMode: local` with `localPath`
(directory) or `localLibraryPath` (file):

```yaml
hooks:
  user_defines:
    litert:
      buildMode: local
      localPath: path/to/libs/
      # Or specify the file directly:
      # localLibraryPath: path/to/libLiteRt.so
```

## License

Apache-2.0, same as LiteRT.

## Contributing

See [CONTRIBUTING.md](https://github.com/mosuem/litert/blob/main/CONTRIBUTING.md)
for running the tests and updating the bindings or the prebuilt libraries, and
[RELEASING.md](https://github.com/mosuem/litert/blob/main/RELEASING.md) for how
releases are published.
