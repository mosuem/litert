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
- Official prebuilt binaries downloaded automatically via Dart build hooks and
  verified against pinned SHA-256 digests.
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

## Platforms

The package downloads prebuilt `libLiteRt` binaries from Google's official
LiteRT releases (`https://storage.googleapis.com/litert/binaries/2.4.1/`) for 10
targets: Android (`arm`, `arm64`, `x64`), iOS (`arm64`, `arm64` simulator),
Linux (`arm64`, `x64`), macOS (`arm64`), and Windows (`arm64`, `x64`). They are
downloaded during the first build, verified against pinned SHA-256 digests, and
cached.

Upstream LiteRT 2.4.1 does not publish GCS binaries for Intel macOS
(`macos-x64`) or x64 iOS simulators (`ios-x64-sim`). On those targets, or to use
a library installed on the system instead, set the build mode in the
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
for running the tests and updating bindings or binary hashes, and
[RELEASING.md](https://github.com/mosuem/litert/blob/main/RELEASING.md) for how
releases are published.
