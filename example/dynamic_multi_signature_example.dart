// Copyright (c) 2026, Moritz and litert Dart package contributors.
// Licensed under the Apache License, Version 2.0 (see LICENSE).

// Demonstrates three advanced LiteRT features in one script:
//   1. Dynamic batch resizing (dynamic_mlp.tflite)
//   2. Multi-signature switching & zero-copy buffer chaining
//      (multi_signature_affine.tflite)
//   3. Per-tensor int8 quantized inference (quantized_int8_mlp.tflite)
//
// Run from the package root with:
//
//     dart run example/dynamic_multi_signature_example.dart

import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:litert/litert.dart';

void main() {
  print('LiteRT runtime ABI version: $runtimeAbiVersion');

  final modelsDir = Platform.script.resolve('../test/testdata/conformance/');
  String resolveModel(String fileName) =>
      modelsDir.resolve(fileName).toFilePath();

  // The models run on the CPU, so LiteRT does not have to look for the GPU
  // and NPU accelerators.
  final environment = Environment.create(
    const EnvironmentOptions(acceleratorsToRegister: {Accelerator.cpu}),
  );
  try {
    _runDynamicBatchDemo(environment, resolveModel('dynamic_mlp.tflite'));
    _runMultiSignatureDemo(
      environment,
      resolveModel('multi_signature_affine.tflite'),
    );
    _runQuantizedInt8Demo(
      environment,
      resolveModel('quantized_int8_mlp.tflite'),
    );
  } finally {
    environment.dispose();
  }
}

void _runDynamicBatchDemo(Environment environment, String modelPath) {
  print('');
  print('=== Part 1: Dynamic batch resizing (dynamic_mlp.tflite) ===');
  final model = CompiledModel.fromFile(modelPath, environment: environment);
  try {
    final inputInfo = model.signature().inputs.first;
    final declaredLayout = inputInfo.type!.layout;
    print(
      'Declared input "${inputInfo.name}": ${declaredLayout.dimensions} '
      '(hasDynamicDimension=${declaredLayout.hasDynamicDimension})',
    );

    const featureDim = 8;
    const numClasses = 4;

    for (final batchSize in [1, 4, 16]) {
      model.resizeInputTensor(0, [batchSize, featureDim]);
      final resizedInput = model.inputTensorLayout(0);
      final resizedOutputs = model.outputTensorLayouts();

      final inputs = model.createInputBuffers();
      final outputs = model.createOutputBuffers();
      try {
        final features = Float32List(batchSize * featureDim);
        for (var row = 0; row < batchSize; row++) {
          for (var col = 0; col < featureDim; col++) {
            features[row * featureDim + col] = math.sin(
              0.45 * (row + 1) + 0.7 * col,
            );
          }
        }

        inputs.first.writeFloat32(features);
        model.run(inputs: inputs, outputs: outputs);
        final probs = outputs.first.readFloat32();

        final topPredictions = <String>[];
        final previewRows = math.min(batchSize, 4);
        for (var row = 0; row < previewRows; row++) {
          final offset = row * numClasses;
          var bestClass = 0;
          var bestProb = probs[offset];
          for (var c = 1; c < numClasses; c++) {
            if (probs[offset + c] > bestProb) {
              bestProb = probs[offset + c];
              bestClass = c;
            }
          }
          topPredictions.add(
            'row$row->class$bestClass(${bestProb.toStringAsFixed(3)})',
          );
        }
        final suffix = batchSize > previewRows
            ? ', ... (${batchSize - previewRows} more)'
            : '';

        print(
          '  batch=$batchSize  in=${resizedInput.dimensions} -> '
          'out=${resizedOutputs.first.dimensions}  '
          '(${model.lastInferenceDuration?.inMicroseconds ?? 0} us): '
          '${topPredictions.join(', ')}$suffix',
        );
      } finally {
        for (final buffer in [...inputs, ...outputs]) {
          buffer.dispose();
        }
      }
    }
  } finally {
    model.dispose();
  }
}

void _runMultiSignatureDemo(Environment environment, String modelPath) {
  print('');
  print(
    '=== Part 2: Multi-signature switching (multi_signature_affine.tflite) ===',
  );
  final model = CompiledModel.fromFile(modelPath, environment: environment);
  List<TensorBuffer> encodeInputs = const [];
  List<TensorBuffer> encodeOutputs = const [];
  List<TensorBuffer> energyOutputs = const [];
  try {
    print('Signatures (${model.signatures.length}):');
    for (final sig in model.signatures) {
      final ins = sig.inputs
          .map((t) => '${t.name}:${t.type?.layout.dimensions}')
          .join(', ');
      final outs = sig.outputs
          .map((t) => '${t.name}:${t.type?.layout.dimensions}')
          .join(', ');
      print('  [${sig.index}] "${sig.key}": ($ins) -> ($outs)');
    }

    // Chain 'encode' output buffer directly into 'energy' input (zero-copy).
    encodeInputs = model.createInputBuffers(signatureKey: 'encode');
    encodeOutputs = model.createOutputBuffers(signatureKey: 'encode');
    energyOutputs = model.createOutputBuffers(signatureKey: 'energy');

    final x = Float32List.fromList([
      0.5,
      -1.0,
      1.5,
      0.25,
      -0.75,
      0.8,
      0.2,
      1.1,
    ]);
    encodeInputs.first.writeFloat32(x);
    model.run(
      inputs: encodeInputs,
      outputs: encodeOutputs,
      signatureKey: 'encode',
    );
    final embedding = encodeOutputs.first.readFloat32();

    model.run(
      inputs: [encodeOutputs.first],
      outputs: energyOutputs,
      signatureKey: 'energy',
    );
    final energy = energyOutputs.first.readFloat32();

    print('  encode(x) -> embedding[2, 6]: ${_formatFloats(embedding)}');
    print('  energy(embedding) -> norm_sq[2]: ${_formatFloats(energy)}');

    // Run the 'affine' signature on the same CompiledModel by signatureKey.
    final a = Float32List.fromList([1.0, 2.0, 3.0, 4.0, -1.0, 0.5, 2.0, -0.5]);
    final b = Float32List.fromList([0.5, 0.5, 0.5, 0.5, 1.0, -1.0, 0.0, 2.0]);
    final affineOut = model.runFloat32([a, b], signatureKey: 'affine').first;
    print('  affine(a, b) -> y[2, 4]: ${_formatFloats(affineOut)}');
  } finally {
    for (final buffer in [
      ...encodeInputs,
      ...encodeOutputs,
      ...energyOutputs,
    ]) {
      buffer.dispose();
    }
    model.dispose();
  }
}

void _runQuantizedInt8Demo(Environment environment, String modelPath) {
  print('');
  print(
    '=== Part 3: Per-tensor int8 quantization (quantized_int8_mlp.tflite) ===',
  );
  final model = CompiledModel.fromFile(modelPath, environment: environment);
  List<TensorBuffer> inputs = const [];
  List<TensorBuffer> outputs = const [];
  try {
    final sig = model.signature();
    final inInfo = sig.inputs.first;
    final outInfo = sig.outputs.first;
    final inQuant = inInfo.perTensorQuantization!;
    final outQuant = outInfo.perTensorQuantization!;

    print(
      '  input "${inInfo.name}": ${inInfo.type?.elementType.name}'
      '${inInfo.type?.layout.dimensions}, '
      'quantization=${inInfo.quantizationType.name} ($inQuant)',
    );
    print(
      '  output "${outInfo.name}": ${outInfo.type?.elementType.name}'
      '${outInfo.type?.layout.dimensions}, '
      'quantization=${outInfo.quantizationType.name} ($outQuant)',
    );

    final floatInput = Float32List.fromList([
      1.2,
      -0.8,
      0.5,
      0.3,
      -1.1,
      0.7,
      -0.2,
      0.9,
    ]);
    final quantizedInput = _quantizeInt8(floatInput, inQuant);

    inputs = model.createInputBuffers();
    outputs = model.createOutputBuffers();
    inputs.first.writeInt8(quantizedInput);
    model.run(inputs: inputs, outputs: outputs);
    final quantizedOutput = outputs.first.readInt8();
    final dequantizedLogits = _dequantizeInt8(quantizedOutput, outQuant);

    print('  float32 input:       ${_formatFloats(floatInput)}');
    print('  quantized int8 in:   $quantizedInput');
    print('  quantized int8 out:  $quantizedOutput');
    print('  dequantized logits:  ${_formatFloats(dequantizedLogits)}');
  } finally {
    for (final buffer in [...inputs, ...outputs]) {
      buffer.dispose();
    }
    model.dispose();
  }
}

Int8List _quantizeInt8(Float32List values, PerTensorQuantization quant) {
  final result = Int8List(values.length);
  for (var i = 0; i < values.length; i++) {
    final q = (values[i] / quant.scale).round() + quant.zeroPoint;
    result[i] = q.clamp(-128, 127);
  }
  return result;
}

Float32List _dequantizeInt8(Int8List values, PerTensorQuantization quant) {
  final result = Float32List(values.length);
  for (var i = 0; i < values.length; i++) {
    result[i] = (values[i] - quant.zeroPoint) * quant.scale;
  }
  return result;
}

String _formatFloats(Float32List values) =>
    '[${values.map((v) => v.toStringAsFixed(3)).join(', ')}]';
