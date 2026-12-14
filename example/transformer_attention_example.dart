// Copyright (c) 2026, Moritz and litert Dart package contributors.
// Licensed under the Apache License, Version 2.0 (see LICENSE).

// Multi-model Transformer grouped-query self-attention block sharing a single
// LiteRT Environment across four compiled sub-models:
//
//   1. q_einsum.tflite         f32[8, 100, 128] -> f32[8, 100, 32, 4]
//   2. k_einsum.tflite         f32[8, 100, 128] -> f32[8, 100, 4, 4]
//   3. rope.tflite             f32[8, 100, 32, 4] + i32[8, 100] -> f32[8, 100, 32, 4]
//   4. Causal GQA SDPA (Dart)  32 Q heads grouped 8:1 over 4 KV heads
//   5. attn_vec_einsum.tflite  f32[8, 100, 32, 4] -> f32[8, 100, 128]
//   6. Residual add            x + attn_out -> f32[8, 100, 128]
//
// Run from the package root with:
//
//     dart run example/transformer_attention_example.dart

import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:litert/litert.dart';

const _batchSize = 8;
const _seqLen = 100;
const _hiddenDim = 128;
const _numQueryHeads = 32;
const _numKvHeads = 4;
const _headDim = 4;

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
  final options = CompiledModelOptions(cpuOptions: CpuOptions(numThreads: 2));

  CompiledModel? qModel;
  CompiledModel? kModel;
  CompiledModel? ropeModel;
  CompiledModel? outModel;
  final buffersToDispose = <TensorBuffer>[];

  try {
    qModel = CompiledModel.fromFile(
      resolveModel('q_einsum.tflite'),
      environment: environment,
      options: options,
    );
    kModel = CompiledModel.fromFile(
      resolveModel('k_einsum.tflite'),
      environment: environment,
      options: options,
    );
    ropeModel = CompiledModel.fromFile(
      resolveModel('rope.tflite'),
      environment: environment,
      options: options,
    );
    outModel = CompiledModel.fromFile(
      resolveModel('attn_vec_einsum.tflite'),
      environment: environment,
      options: options,
    );

    print('Loaded 4 models sharing one Environment:');
    _printModelSummary('q_einsum', qModel);
    _printModelSummary('k_einsum', kModel);
    _printModelSummary('rope', ropeModel);
    _printModelSummary('attn_vec_einsum', outModel);

    // Deterministic synthetic hidden states [8, 100, 128] and position IDs [8, 100].
    final hiddenStates = _buildHiddenStates(_batchSize, _seqLen, _hiddenDim);
    final positionIds = _buildPositionIds(_batchSize, _seqLen);
    print('');
    _printStats('input hidden_states', [
      _batchSize,
      _seqLen,
      _hiddenDim,
    ], hiddenStates);

    // Stage 1: Query projection (f32[8, 100, 128] -> f32[8, 100, 32, 4]).
    final q = qModel.runFloat32([hiddenStates]).first;
    _printStats(
      '1. q_einsum',
      qModel.outputTensorLayouts().first.dimensions,
      q,
      duration: qModel.lastInferenceDuration,
    );

    // Stage 2: Key/value projection (f32[8, 100, 128] -> f32[8, 100, 4, 4]).
    final k = kModel.runFloat32([hiddenStates]).first;
    _printStats(
      '2. k_einsum',
      kModel.outputTensorLayouts().first.dimensions,
      k,
      duration: kModel.lastInferenceDuration,
    );

    // Stage 3: Rotary positional embedding (mixed float32 + int32 inputs).
    final ropeInputs = ropeModel.createInputBuffers();
    final ropeOutputs = ropeModel.createOutputBuffers();
    buffersToDispose
      ..addAll(ropeInputs)
      ..addAll(ropeOutputs);
    ropeInputs[0].writeFloat32(q);
    ropeInputs[1].writeInt32(positionIds);
    ropeModel.run(inputs: ropeInputs, outputs: ropeOutputs);
    final qRope = ropeOutputs.first.readFloat32();
    _printStats(
      '3. rope (f32 + i32)',
      ropeModel.outputTensorLayouts().first.dimensions,
      qRope,
      duration: ropeModel.lastInferenceDuration,
    );

    // Stage 4: Causal grouped-query scaled dot-product attention in Dart.
    final attnWatch = Stopwatch()..start();
    final context = _causalGroupedQueryAttention(
      q: qRope,
      kv: k,
      batchSize: _batchSize,
      seqLen: _seqLen,
      numQueryHeads: _numQueryHeads,
      numKvHeads: _numKvHeads,
      headDim: _headDim,
    );
    attnWatch.stop();
    _printStats(
      '4. causal GQA SDPA',
      [_batchSize, _seqLen, _numQueryHeads, _headDim],
      context,
      duration: attnWatch.elapsed,
    );

    // Stage 5: Output projection (f32[8, 100, 32, 4] -> f32[8, 100, 128]).
    final attnOut = outModel.runFloat32([context]).first;
    _printStats(
      '5. attn_vec_einsum',
      outModel.outputTensorLayouts().first.dimensions,
      attnOut,
      duration: outModel.lastInferenceDuration,
    );

    // Stage 6: Residual connection (x + attn_out).
    final residual = Float32List(hiddenStates.length);
    for (var i = 0; i < residual.length; i++) {
      residual[i] = hiddenStates[i] + attnOut[i];
    }
    _printStats('6. residual output', [
      _batchSize,
      _seqLen,
      _hiddenDim,
    ], residual);
  } finally {
    for (final buffer in buffersToDispose) {
      buffer.dispose();
    }
    outModel?.dispose();
    ropeModel?.dispose();
    kModel?.dispose();
    qModel?.dispose();
    environment.dispose();
  }
}

void _printModelSummary(String label, CompiledModel model) {
  final sig = model.signature();
  final inputs = sig.inputs
      .map((t) => '${t.type?.elementType.name}${t.type?.layout.dimensions}')
      .join(' + ');
  final outputs = sig.outputs
      .map((t) => '${t.type?.elementType.name}${t.type?.layout.dimensions}')
      .join(', ');
  print('  $label: $inputs -> $outputs');
}

Float32List _buildHiddenStates(int batch, int seqLen, int hiddenDim) {
  final data = Float32List(batch * seqLen * hiddenDim);
  for (var b = 0; b < batch; b++) {
    for (var t = 0; t < seqLen; t++) {
      final base = (b * seqLen + t) * hiddenDim;
      for (var d = 0; d < hiddenDim; d++) {
        final angle = 0.03 * (t + 1) * (d + 1) + 0.17 * b;
        data[base + d] = 0.25 * math.sin(angle) + 0.15 * math.cos(angle * 0.5);
      }
    }
  }
  return data;
}

Int32List _buildPositionIds(int batch, int seqLen) {
  final positions = Int32List(batch * seqLen);
  for (var b = 0; b < batch; b++) {
    final rowOffset = b * seqLen;
    for (var t = 0; t < seqLen; t++) {
      positions[rowOffset + t] = t;
    }
  }
  return positions;
}

Float32List _causalGroupedQueryAttention({
  required Float32List q,
  required Float32List kv,
  required int batchSize,
  required int seqLen,
  required int numQueryHeads,
  required int numKvHeads,
  required int headDim,
}) {
  final groupSize = numQueryHeads ~/ numKvHeads;
  final scale = 1.0 / math.sqrt(headDim);
  final out = Float32List(q.length);
  final logits = Float64List(seqLen);
  final weights = Float64List(seqLen);

  for (var b = 0; b < batchSize; b++) {
    for (var hq = 0; hq < numQueryHeads; hq++) {
      final hkv = hq ~/ groupSize;
      for (var i = 0; i < seqLen; i++) {
        final qOffset = ((b * seqLen + i) * numQueryHeads + hq) * headDim;
        var maxLogit = double.negativeInfinity;

        for (var j = 0; j <= i; j++) {
          final kOffset = ((b * seqLen + j) * numKvHeads + hkv) * headDim;
          var dot = 0.0;
          for (var d = 0; d < headDim; d++) {
            dot += q[qOffset + d] * kv[kOffset + d];
          }
          final scaled = dot * scale;
          logits[j] = scaled;
          if (scaled > maxLogit) {
            maxLogit = scaled;
          }
        }

        var denom = 0.0;
        for (var j = 0; j <= i; j++) {
          final e = math.exp(logits[j] - maxLogit);
          weights[j] = e;
          denom += e;
        }
        final invDenom = 1.0 / denom;

        for (var d = 0; d < headDim; d++) {
          var acc = 0.0;
          for (var j = 0; j <= i; j++) {
            final vOffset = ((b * seqLen + j) * numKvHeads + hkv) * headDim;
            acc += (weights[j] * invDenom) * kv[vOffset + d];
          }
          out[qOffset + d] = acc;
        }
      }
    }
  }

  return out;
}

void _printStats(
  String stage,
  List<int> shape,
  Float32List data, {
  Duration? duration,
}) {
  var sumSq = 0.0;
  var sum = 0.0;
  var minVal = double.infinity;
  var maxVal = double.negativeInfinity;

  for (var i = 0; i < data.length; i++) {
    final v = data[i];
    sumSq += v * v;
    sum += v;
    if (v < minVal) minVal = v;
    if (v > maxVal) maxVal = v;
  }

  final l2 = math.sqrt(sumSq);
  final mean = sum / data.length;
  final timing = duration == null ? '' : '  (${duration.inMicroseconds} us)';
  print(
    '  ${stage.padRight(20)} shape=$shape  '
    'l2=${l2.toStringAsFixed(3)}  mean=${mean.toStringAsFixed(4)}  '
    'range=[${minVal.toStringAsFixed(3)}, ${maxVal.toStringAsFixed(3)}]'
    '$timing',
  );
}
