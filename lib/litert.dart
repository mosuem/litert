// Copyright (c) 2026, Moritz and litert Dart package contributors.
// Licensed under the Apache License, Version 2.0 (see LICENSE).

/// Idiomatic Dart API for LiteRT (formerly TensorFlow Lite) on-device
/// inference.
///
/// Typical usage:
/// ```dart
/// import 'dart:typed_data';
/// import 'package:litert/litert.dart';
///
/// final model = CompiledModel.fromFile('model.tflite');
/// try {
///   final outputs = model.runFloat32([
///     Float32List.fromList([1.0, 2.0, 3.0]),
///   ]);
///   print(outputs.first);
/// } finally {
///   model.dispose();
/// }
/// ```
///
/// For direct access to the raw C API bindings, import `package:litert/ffi.dart`.
library;

export 'src/compiled_model.dart';
export 'src/environment.dart';
export 'src/model.dart';
export 'src/options.dart' hide withNativeCompiledModelOptions;
export 'src/status.dart' hide checkLiteRtStatus;
export 'src/tensor_buffer.dart';
export 'src/tensor_type.dart';
