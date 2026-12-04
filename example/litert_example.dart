// Copyright (c) 2026, Moritz and litert Dart package contributors.
// Licensed under the Apache License, Version 2.0 (see LICENSE).

// Run from the package root with:
//
//     dart run example/litert_example.dart

import 'dart:io';
import 'dart:typed_data';

import 'package:litert/litert.dart';

void main() {
  print('LiteRT runtime ABI version: $runtimeAbiVersion');

  // Load the bundled add_simple.tflite model (computes arg0 + arg0 on a 2x2
  // float32 tensor) with 2 CPU threads.
  final modelPath = Platform.script.resolve('add_simple.tflite').toFilePath();
  final model = CompiledModel.fromFile(
    modelPath,
    options: CompiledModelOptions(cpuOptions: CpuOptions(numThreads: 2)),
  );

  try {
    print('Model signatures (${model.signatures.length}):');
    for (final signature in model.signatures) {
      print('  $signature');
    }

    // One-shot inference allocates input and output buffers for a single call.
    final oneShotOutput = model.runFloat32([
      Float32List.fromList([1.0, 2.0, 3.0, 4.0]),
    ]);
    print('One-shot output: ${oneShotOutput.first}');

    // For repeated calls, allocate reusable TensorBuffers once and run in place.
    final inputs = model.createInputBuffers();
    final outputs = model.createOutputBuffers();
    try {
      for (final scale in [1.0, 10.0, 100.0]) {
        inputs.first.writeFloat32(
          Float32List.fromList([
            1.0 * scale,
            2.0 * scale,
            3.0 * scale,
            4.0 * scale,
          ]),
        );
        model.run(inputs: inputs, outputs: outputs);
        print(
          'Reusable buffer output (x$scale): ${outputs.first.readFloat32()}',
        );
      }
    } finally {
      for (final buffer in [...inputs, ...outputs]) {
        buffer.dispose();
      }
    }
  } finally {
    model.dispose();
  }
}
