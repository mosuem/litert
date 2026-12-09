// Copyright (c) 2026, Moritz and litert Dart package contributors.
// Licensed under the Apache License, Version 2.0 (see LICENSE).

// Runs a model on the GPU. Needs the libraries with GPU support and a GPU, so
// it only runs with LITERT_TEST_GPU=1, and with
//
//     hooks:
//       user_defines:
//         litert:
//           accelerator: gpu
//
// in pubspec.yaml. The `gpu` job of ci.yml runs it.

import 'dart:io';
import 'dart:typed_data';

import 'package:litert/litert.dart';
import 'package:path/path.dart' as p;
import 'package:test/test.dart';

String _fixturePath(String name) =>
    p.join(Directory.current.path, 'test', 'testdata', name);

void main() {
  final enabled = Platform.environment['LITERT_TEST_GPU'] == '1';

  group(
    'GPU',
    skip: enabled ? false : 'Set LITERT_TEST_GPU=1 to run on the GPU.',
    () {
      for (final accelerators in [
        // Without the CPU, compiling fails unless the GPU accelerator loads.
        {Accelerator.gpu},
        {Accelerator.gpu, Accelerator.cpu},
        {Accelerator.cpu},
      ]) {
        test('runs add_simple on $accelerators', () {
          final model = CompiledModel.fromFile(
            _fixturePath('add_simple.tflite'),
            options: CompiledModelOptions(accelerators: accelerators),
          );
          try {
            final output = model.runFloat32([
              Float32List.fromList([1, 2, 3, 4]),
            ]);
            expect(output.single, equals([2, 4, 6, 8]));
          } finally {
            model.dispose();
          }
        });
      }
    },
  );
}
