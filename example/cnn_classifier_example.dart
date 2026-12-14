// Copyright (c) 2026, Moritz and litert Dart package contributors.
// Licensed under the Apache License, Version 2.0 (see LICENSE).

// End-to-end 2D CNN image classification on 8x8 grayscale patterns using
// reusable TensorBuffers and zero-copy host buffer locking.
//
// Run from the package root with:
//
//     dart run example/cnn_classifier_example.dart [path/to/model.tflite]

import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:litert/litert.dart';

const _classLabels = <String>[
  'horizontal_stripes',
  'vertical_stripes',
  'checkerboard',
  'uniform_bright',
];

const _asciiRamp = ' .:-=+*#%@';

void main(List<String> args) {
  final modelPath = args.isNotEmpty
      ? args.first
      : Platform.script
            .resolve('../test/testdata/conformance/cnn_classifier.tflite')
            .toFilePath();

  print('LiteRT runtime ABI version: $runtimeAbiVersion');
  print('Loading CNN model: $modelPath');

  // The models run on the CPU, so LiteRT does not have to look for the GPU
  // and NPU accelerators.
  final environment = Environment.create(
    const EnvironmentOptions(acceleratorsToRegister: {Accelerator.cpu}),
  );
  CompiledModel? model;
  List<TensorBuffer> inputs = const [];
  List<TensorBuffer> outputs = const [];

  try {
    model = CompiledModel.fromFile(
      modelPath,
      environment: environment,
      options: CompiledModelOptions(cpuOptions: CpuOptions(numThreads: 2)),
    );

    final signature = model.signature();
    print('Signature "${signature.key}":');
    for (final input in signature.inputs) {
      print(
        '  input[${input.index}] ${input.name}: '
        '${input.type?.elementType.name} ${input.type?.layout.dimensions}',
      );
    }
    for (final output in signature.outputs) {
      print(
        '  output[${output.index}] ${output.name}: '
        '${output.type?.elementType.name} ${output.type?.layout.dimensions}',
      );
    }

    // Pre-allocate reusable buffers once for all classifications.
    inputs = model.createInputBuffers();
    outputs = model.createOutputBuffers();

    final samples = <({String name, Float32List pixels})>[
      (name: 'horizontal_stripes', pixels: _horizontalStripes()),
      (name: 'vertical_stripes', pixels: _verticalStripes()),
      (name: 'checkerboard', pixels: _checkerboard()),
      (name: 'uniform_bright', pixels: _uniformBright()),
      (
        name: 'noisy_checkerboard',
        pixels: _addNoise(_checkerboard(), seed: 42, amplitude: 0.18),
      ),
    ];

    for (final sample in samples) {
      // Write input pixels directly into locked native memory (zero-copy).
      inputs.first.withLockedBytes(TensorBufferLockMode.write, (bytes) {
        final floatView = bytes.buffer.asFloat32List(
          bytes.offsetInBytes,
          bytes.lengthInBytes ~/ Float32List.bytesPerElement,
        );
        floatView.setAll(0, sample.pixels);
      });

      model.run(inputs: inputs, outputs: outputs);
      final probabilities = outputs.first.readFloat32();
      final predictedIndex = _argmax(probabilities);
      final duration = model.lastInferenceDuration;

      print('');
      print('=== Sample: ${sample.name} ===');
      _printAsciiImage(sample.pixels);
      final formattedProbs = [
        for (var i = 0; i < probabilities.length; i++)
          '${_classLabels[i]}=${probabilities[i].toStringAsFixed(4)}',
      ].join(', ');
      print('Probabilities: $formattedProbs');
      print(
        'Predicted: ${_classLabels[predictedIndex]} '
        '(confidence=${(probabilities[predictedIndex] * 100).toStringAsFixed(1)}%, '
        'inference=${_formatDuration(duration)})',
      );
    }
  } finally {
    for (final buffer in [...inputs, ...outputs]) {
      buffer.dispose();
    }
    model?.dispose();
    environment.dispose();
  }
}

Float32List _horizontalStripes() {
  final pixels = Float32List(64);
  for (var r = 0; r < 8; r++) {
    final value = r.isEven ? 1.0 : 0.0;
    for (var c = 0; c < 8; c++) {
      pixels[r * 8 + c] = value;
    }
  }
  return pixels;
}

Float32List _verticalStripes() {
  final pixels = Float32List(64);
  for (var r = 0; r < 8; r++) {
    for (var c = 0; c < 8; c++) {
      pixels[r * 8 + c] = c.isEven ? 1.0 : 0.0;
    }
  }
  return pixels;
}

Float32List _checkerboard() {
  final pixels = Float32List(64);
  for (var r = 0; r < 8; r++) {
    for (var c = 0; c < 8; c++) {
      pixels[r * 8 + c] = (r + c).isEven ? 1.0 : 0.0;
    }
  }
  return pixels;
}

Float32List _uniformBright() => Float32List(64)..fillRange(0, 64, 1.0);

Float32List _addNoise(
  Float32List base, {
  required int seed,
  required double amplitude,
}) {
  final rng = math.Random(seed);
  final noisy = Float32List(base.length);
  for (var i = 0; i < base.length; i++) {
    final delta = (rng.nextDouble() * 2.0 - 1.0) * amplitude;
    noisy[i] = (base[i] + delta).clamp(0.0, 1.0).toDouble();
  }
  return noisy;
}

void _printAsciiImage(Float32List pixels) {
  final maxLevel = _asciiRamp.length - 1;
  for (var r = 0; r < 8; r++) {
    final row = StringBuffer('  |');
    for (var c = 0; c < 8; c++) {
      final clamped = pixels[r * 8 + c].clamp(0.0, 1.0);
      final ch = _asciiRamp[(clamped * maxLevel).round()];
      row
        ..write(ch)
        ..write(ch);
    }
    row.write('|');
    print(row);
  }
}

int _argmax(Float32List values) {
  var bestIndex = 0;
  var bestValue = values[0];
  for (var i = 1; i < values.length; i++) {
    if (values[i] > bestValue) {
      bestValue = values[i];
      bestIndex = i;
    }
  }
  return bestIndex;
}

String _formatDuration(Duration? duration) =>
    duration == null ? 'n/a' : '${duration.inMicroseconds} us';
