// Copyright (c) 2026, Moritz and litert Dart package contributors.
// Licensed under the Apache License, Version 2.0 (see LICENSE).

@Tags(['tier4'])
library;

import 'dart:math' as math;
import 'dart:typed_data';

import 'package:litert/litert.dart';
import 'package:test/test.dart';

import 'helpers/oracle_client.dart';
import 'helpers/tensor_assertions.dart';

const String _skipReason =
    'Python oracle unavailable (set ORACLE_PYTHON to a Python with '
    'ai-edge-litert and numpy)';

/// Generates a deterministic Gaussian-like sample via Box-Muller transform.
double _nextGaussian(math.Random rng) {
  final u1 = math.max(1e-12, rng.nextDouble());
  final u2 = rng.nextDouble();
  return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2);
}

/// Adds deterministic Gaussian noise of standard deviation [sigma] to [base].
Float32List _perturbPattern(
  Float32List base, {
  required double sigma,
  required int seed,
}) {
  final rng = math.Random(seed);
  final out = Float32List(base.length);
  for (var i = 0; i < base.length; i++) {
    out[i] = (base[i] + sigma * _nextGaussian(rng)).clamp(0.0, 1.0);
  }
  return out;
}

/// Returns the index of the maximum element in [values].
int _argmax(Float32List values) {
  var bestIdx = 0;
  var bestVal = values[0];
  for (var i = 1; i < values.length; i++) {
    if (values[i] > bestVal) {
      bestVal = values[i];
      bestIdx = i;
    }
  }
  return bestIdx;
}

/// Quantizes float32 values to int8 using `(x / scale + zeroPoint).round()`
/// clamped to `[-128, 127]`.
Int8List _quantizeFloat32ToInt8(
  Float32List values, {
  required double scale,
  required int zeroPoint,
}) {
  final out = Int8List(values.length);
  for (var i = 0; i < values.length; i++) {
    out[i] = (values[i] / scale + zeroPoint).round().clamp(-128, 127);
  }
  return out;
}

/// Dequantizes int8 values to float32 using `(q - zeroPoint) * scale`.
Float32List _dequantizeInt8ToFloat32(
  Int8List values, {
  required double scale,
  required int zeroPoint,
}) {
  final out = Float32List(values.length);
  for (var i = 0; i < values.length; i++) {
    out[i] = (values[i] - zeroPoint) * scale;
  }
  return out;
}

/// Causal Grouped-Query Scaled Dot-Product Attention in pure Dart.
///
/// - [q]: `[batch, seqLen, numQHeads, headDim]`
/// - [k]: `[batch, seqLen, numKvHeads, headDim]`
/// - [v]: `[batch, seqLen, numKvHeads, headDim]`
/// - Returns `[batch, seqLen, numQHeads, headDim]`
Float32List _causalGroupedQuerySdpa({
  required Float32List q,
  required Float32List k,
  required Float32List v,
  required int batch,
  required int seqLen,
  required int numQHeads,
  required int numKvHeads,
  required int headDim,
}) {
  final groupSize = numQHeads ~/ numKvHeads;
  final invSqrtD = 1.0 / math.sqrt(headDim.toDouble());
  final out = Float32List(batch * seqLen * numQHeads * headDim);
  final scores = Float64List(seqLen);

  final qBatchStride = seqLen * numQHeads * headDim;
  final qSeqStride = numQHeads * headDim;
  final kvBatchStride = seqLen * numKvHeads * headDim;
  final kvSeqStride = numKvHeads * headDim;

  for (var b = 0; b < batch; b++) {
    final qBaseB = b * qBatchStride;
    final kvBaseB = b * kvBatchStride;
    for (var h = 0; h < numQHeads; h++) {
      final kvH = h ~/ groupSize;
      final qHeadOffset = h * headDim;
      final kvHeadOffset = kvH * headDim;
      for (var t = 0; t < seqLen; t++) {
        final qOff = qBaseB + t * qSeqStride + qHeadOffset;

        // Causal attention: attend only to keys j <= t.
        var maxScore = double.negativeInfinity;
        for (var j = 0; j <= t; j++) {
          final kOff = kvBaseB + j * kvSeqStride + kvHeadOffset;
          var dot = 0.0;
          for (var d = 0; d < headDim; d++) {
            dot += q[qOff + d] * k[kOff + d];
          }
          final s = dot * invSqrtD;
          scores[j] = s;
          if (s > maxScore) {
            maxScore = s;
          }
        }

        // Numerically stable softmax over j = 0..t.
        var sumExp = 0.0;
        for (var j = 0; j <= t; j++) {
          final e = math.exp(scores[j] - maxScore);
          scores[j] = e;
          sumExp += e;
        }
        final invSum = 1.0 / sumExp;

        // Weighted sum of values.
        for (var d = 0; d < headDim; d++) {
          var acc = 0.0;
          for (var j = 0; j <= t; j++) {
            final vOff = kvBaseB + j * kvSeqStride + kvHeadOffset + d;
            acc += (scores[j] * invSum) * v[vOff];
          }
          out[qOff + d] = acc;
        }
      }
    }
  }
  return out;
}

void main() {
  OracleClient? oracle;
  late Environment env;

  setUpAll(() async {
    env = Environment.create(
      const EnvironmentOptions(minLoggerSeverity: LiteRtLogSeverity.silent),
    );
    oracle = await OracleClient.tryStart();
  });

  tearDownAll(() async {
    await oracle?.close();
    env.dispose();
  });

  group('Scenario 1: End-to-End 2D CNN Pattern Classification Pipeline', () {
    test('cnn_classifier.tflite classifies 20 clean + noisy 8x8 patterns via '
        'reusable withLockedBytes buffers and matches CompiledModel, Interpreter, '
        'and NumPy', () async {
      final client = oracle;
      if (client == null) {
        markTestSkipped(_skipReason);
        return;
      }

      const classNames = <String>[
        'horizontal_stripes',
        'vertical_stripes',
        'checkerboard',
        'uniform_bright',
      ];
      const noiseLevels = <double>[0.0, 0.03, 0.06, 0.09, 0.12];

      // 4 classes x 5 noise levels (1 clean + 4 noisy) = 20 samples.
      final samples =
          <({int expectedClass, String label, Float32List image})>[];
      for (var cls = 0; cls < 4; cls++) {
        final clean = canonicalCnnPattern(cls);
        for (var n = 0; n < noiseLevels.length; n++) {
          final sigma = noiseLevels[n];
          final img = sigma == 0.0
              ? clean
              : _perturbPattern(clean, sigma: sigma, seed: 1000 + cls * 20 + n);
          samples.add((
            expectedClass: cls,
            label: '${classNames[cls]}(sigma=$sigma)',
            image: img,
          ));
        }
      }
      expect(samples.length, equals(20));

      final modelPath = conformanceModelPath('cnn_classifier.tflite');
      final compiled = CompiledModel.fromFile(modelPath, environment: env);
      final inBufs = compiled.createInputBuffers();
      final outBufs = compiled.createOutputBuffers();

      var correctCount = 0;
      try {
        for (final sample in samples) {
          inBufs.single.withLockedBytes(TensorBufferLockMode.write, (bytes) {
            Float32List.view(
              bytes.buffer,
              bytes.offsetInBytes,
              sample.image.length,
            ).setAll(0, sample.image);
          });

          compiled.run(inputs: inBufs, outputs: outBufs);

          final duration = compiled.lastInferenceDuration;
          expect(
            duration,
            isNotNull,
            reason: '${sample.label}: lastInferenceDuration must be reported',
          );
          expect(
            duration! >= Duration.zero,
            isTrue,
            reason: '${sample.label}: lastInferenceDuration must be >= 0',
          );

          final dartProbs = outBufs.single.withLockedBytes(
            TensorBufferLockMode.read,
            (bytes) => Float32List.fromList(
              Float32List.view(bytes.buffer, bytes.offsetInBytes, 4),
            ),
          );

          expectProbabilityDistribution(
            dartProbs,
            tol: 1e-5,
            reason: sample.label,
          );

          final inputTensor = OracleTensor.float32(sample.image, const [
            1,
            8,
            8,
            1,
          ]);
          final cmRef = await client.run(modelPath, [
            inputTensor,
          ], backend: 'compiled_model');
          final interpRef = await client.run(modelPath, [
            inputTensor,
          ], backend: 'interpreter');
          final npRef = await client.numpyRef('cnn_classifier', [inputTensor]);

          expectFloat32Close(
            dartProbs,
            cmRef.outputs.single.asFloat32(),
            atol: 1e-5,
            rtol: 1e-5,
            reason: '${sample.label} vs Python CompiledModel',
          );
          expectFloat32Close(
            dartProbs,
            interpRef.outputs.single.asFloat32(),
            atol: 1e-5,
            rtol: 1e-5,
            reason: '${sample.label} vs Python Interpreter',
          );
          expectFloat32Close(
            dartProbs,
            npRef.single.asFloat32(),
            atol: 1e-5,
            rtol: 1e-5,
            reason: '${sample.label} vs pure NumPy',
          );

          final predicted = _argmax(dartProbs);
          if (predicted == sample.expectedClass) {
            correctCount++;
          }
        }
      } finally {
        for (final b in inBufs) {
          b.dispose();
        }
        for (final b in outBufs) {
          b.dispose();
        }
        compiled.dispose();
      }

      expect(
        correctCount,
        equals(samples.length),
        reason: 'Expected 100% classification accuracy across all 20 patterns',
      );
    });
  });

  group('Scenario 2: Multi-Model Transformer Grouped-Query Attention Block', () {
    test(
      'q_einsum + k_einsum + rope + causal GQA SDPA + attn_vec_einsum + '
      'residual sharing one Environment matches oracle at every stage',
      () async {
        final client = oracle;
        if (client == null) {
          markTestSkipped(_skipReason);
          return;
        }

        const batch = 8;
        const seqLen = 100;
        const modelDim = 128;
        const numQHeads = 32;
        const numKvHeads = 4;
        const headDim = 4;

        final qPath = conformanceModelPath('q_einsum.tflite');
        final kPath = conformanceModelPath('k_einsum.tflite');
        final ropePath = conformanceModelPath('rope.tflite');
        final outProjPath = conformanceModelPath('attn_vec_einsum.tflite');

        final hiddenStates = seededFloat32(
          batch * seqLen * modelDim,
          seed: 2026,
          min: -0.5,
          max: 0.5,
        );
        final positionIds = Int32List(batch * seqLen);
        for (var b = 0; b < batch; b++) {
          for (var s = 0; s < seqLen; s++) {
            positionIds[b * seqLen + s] = s;
          }
        }

        final blockEnv = Environment.create(
          const EnvironmentOptions(minLoggerSeverity: LiteRtLogSeverity.silent),
        );
        CompiledModel? qModel;
        CompiledModel? kModel;
        CompiledModel? ropeModel;
        CompiledModel? outProjModel;

        try {
          qModel = CompiledModel.fromFile(qPath, environment: blockEnv);
          kModel = CompiledModel.fromFile(kPath, environment: blockEnv);
          ropeModel = CompiledModel.fromFile(ropePath, environment: blockEnv);
          outProjModel = CompiledModel.fromFile(
            outProjPath,
            environment: blockEnv,
          );

          final hiddenTensor = OracleTensor.float32(hiddenStates, const [
            batch,
            seqLen,
            modelDim,
          ]);
          final posTensor = OracleTensor.int32(positionIds, const [
            batch,
            seqLen,
          ]);

          // Stage 1: Q projection [8, 100, 128] -> [8, 100, 32, 4]
          final qProj = qModel.runFloat32([hiddenStates]).single;
          final qCmRef = await client.run(qPath, [
            hiddenTensor,
          ], backend: 'compiled_model');
          final qInterpRef = await client.run(qPath, [
            hiddenTensor,
          ], backend: 'interpreter');
          expectFloat32Close(
            qProj,
            qCmRef.outputs.single.asFloat32(),
            atol: 1e-5,
            rtol: 1e-5,
            reason: 'Stage 1 q_einsum vs Python CompiledModel',
          );
          expectFloat32Close(
            qProj,
            qInterpRef.outputs.single.asFloat32(),
            atol: 1e-4,
            rtol: 1e-4,
            reason: 'Stage 1 q_einsum vs Python Interpreter',
          );

          // Stage 2: K projection [8, 100, 128] -> [8, 100, 4, 4]
          final kProj = kModel.runFloat32([hiddenStates]).single;
          final kCmRef = await client.run(kPath, [
            hiddenTensor,
          ], backend: 'compiled_model');
          final kInterpRef = await client.run(kPath, [
            hiddenTensor,
          ], backend: 'interpreter');
          expectFloat32Close(
            kProj,
            kCmRef.outputs.single.asFloat32(),
            atol: 1e-5,
            rtol: 1e-5,
            reason: 'Stage 2 k_einsum vs Python CompiledModel',
          );
          expectFloat32Close(
            kProj,
            kInterpRef.outputs.single.asFloat32(),
            atol: 1e-4,
            rtol: 1e-4,
            reason: 'Stage 2 k_einsum vs Python Interpreter',
          );

          // Stage 3: Rotary Positional Embeddings (float32 + int32 -> float32)
          final ropeInBufs = ropeModel.createInputBuffers();
          final ropeOutBufs = ropeModel.createOutputBuffers();
          late final Float32List qRot;
          try {
            ropeInBufs[0].writeFloat32(qProj);
            ropeInBufs[1].writeInt32(positionIds);
            ropeModel.run(inputs: ropeInBufs, outputs: ropeOutBufs);
            qRot = ropeOutBufs.single.readFloat32();
          } finally {
            for (final b in ropeInBufs) {
              b.dispose();
            }
            for (final b in ropeOutBufs) {
              b.dispose();
            }
          }

          final ropeInputs = [
            OracleTensor.float32(qProj, const [
              batch,
              seqLen,
              numQHeads,
              headDim,
            ]),
            posTensor,
          ];
          final ropeCmRef = await client.run(
            ropePath,
            ropeInputs,
            backend: 'compiled_model',
          );
          final ropeInterpRef = await client.run(
            ropePath,
            ropeInputs,
            backend: 'interpreter',
          );
          expectFloat32Close(
            qRot,
            ropeCmRef.outputs.single.asFloat32(),
            atol: 1e-5,
            rtol: 1e-5,
            reason: 'Stage 3 rope vs Python CompiledModel',
          );
          expectFloat32Close(
            qRot,
            ropeInterpRef.outputs.single.asFloat32(),
            atol: 1e-4,
            rtol: 1e-4,
            reason: 'Stage 3 rope vs Python Interpreter',
          );

          // Verify RoPE L2 norm-preservation invariant: ||RoPE(q)||_2 == ||q||_2.
          const numVectors = batch * seqLen * numQHeads;
          var maxNormDiff = 0.0;
          for (var vec = 0; vec < numVectors; vec++) {
            final off = vec * headDim;
            var sqBefore = 0.0;
            var sqAfter = 0.0;
            for (var d = 0; d < headDim; d++) {
              sqBefore += qProj[off + d] * qProj[off + d];
              sqAfter += qRot[off + d] * qRot[off + d];
            }
            final diff = (math.sqrt(sqAfter) - math.sqrt(sqBefore)).abs();
            if (diff > maxNormDiff) {
              maxNormDiff = diff;
            }
          }
          expect(
            maxNormDiff,
            lessThan(1e-4),
            reason:
                'RoPE must preserve per-head L2 norm (maxDiff=$maxNormDiff)',
          );

          // Stage 4: Causal Grouped-Query Scaled Dot-Product Attention in Dart.
          final sdpaContext = _causalGroupedQuerySdpa(
            q: qRot,
            k: kProj,
            v: kProj,
            batch: batch,
            seqLen: seqLen,
            numQHeads: numQHeads,
            numKvHeads: numKvHeads,
            headDim: headDim,
          );
          for (var i = 0; i < sdpaContext.length; i++) {
            expect(
              sdpaContext[i].isFinite,
              isTrue,
              reason: 'Stage 4 sdpaContext[$i] must be finite',
            );
          }

          // Stage 5: Output projection [8, 100, 32, 4] -> [8, 100, 128]
          final attnOut = outProjModel.runFloat32([sdpaContext]).single;
          final sdpaTensor = OracleTensor.float32(sdpaContext, const [
            batch,
            seqLen,
            numQHeads,
            headDim,
          ]);
          final outCmRef = await client.run(outProjPath, [
            sdpaTensor,
          ], backend: 'compiled_model');
          final outInterpRef = await client.run(outProjPath, [
            sdpaTensor,
          ], backend: 'interpreter');
          final pyAttnOut = outCmRef.outputs.single.asFloat32();

          expectFloat32Close(
            attnOut,
            pyAttnOut,
            atol: 1e-5,
            rtol: 1e-5,
            reason: 'Stage 5 attn_vec_einsum vs Python CompiledModel',
          );
          expectFloat32Close(
            attnOut,
            outInterpRef.outputs.single.asFloat32(),
            atol: 1e-4,
            rtol: 1e-4,
            reason: 'Stage 5 attn_vec_einsum vs Python Interpreter',
          );

          // Stage 6: Residual connection y = hiddenStates + attnOut.
          final dartResidual = Float32List(hiddenStates.length);
          final refResidual = Float32List(hiddenStates.length);
          for (var i = 0; i < hiddenStates.length; i++) {
            dartResidual[i] = hiddenStates[i] + attnOut[i];
            refResidual[i] = hiddenStates[i] + pyAttnOut[i];
            expect(
              dartResidual[i].isFinite,
              isTrue,
              reason: 'Stage 6 residual[$i] must be finite',
            );
          }
          expectFloat32Close(
            dartResidual,
            refResidual,
            atol: 1e-5,
            rtol: 1e-5,
            reason: 'Stage 6 residual connection vs reference',
          );
        } finally {
          outProjModel?.dispose();
          ropeModel?.dispose();
          kModel?.dispose();
          qModel?.dispose();
          blockEnv.dispose();
        }
      },
    );
  });

  group('Scenario 3: Dynamic-Batch Streaming Inference Pipeline', () {
    test(
      'dynamic_mlp.tflite handles streaming batches [1, 3, 8, 5, 12, 2], '
      'matches CompiledModel & NumPy, and satisfies batch-invariance',
      () async {
        final client = oracle;
        if (client == null) {
          markTestSkipped(_skipReason);
          return;
        }

        final modelPath = conformanceModelPath('dynamic_mlp.tflite');
        const streamBatches = <int>[1, 3, 8, 5, 12, 2];

        late final Float32List batch12Input;
        late final Float32List batch12Output;

        final compiled = CompiledModel.fromFile(modelPath, environment: env);
        try {
          for (var step = 0; step < streamBatches.length; step++) {
            final batch = streamBatches[step];
            final inShape = <int>[batch, 8];
            final outShape = <int>[batch, 4];

            compiled.resizeInputTensor(0, inShape);
            expect(compiled.inputTensorLayout(0).dimensions, equals(inShape));
            expect(
              compiled.outputTensorLayouts().single.dimensions,
              equals(outShape),
            );

            final features = seededFloat32(
              batch * 8,
              seed: 3000 + step,
              min: -2.0,
              max: 2.0,
            );
            final dartProbs = compiled.runFloat32([features]).single;

            if (batch == 12) {
              batch12Input = features;
              batch12Output = dartProbs;
            }

            final inputTensor = OracleTensor.float32(features, inShape);
            final cmRef = await client.run(
              modelPath,
              [inputTensor],
              backend: 'compiled_model',
              resizeInputs: {0: inShape},
            );
            final npRef = await client.numpyRef('dynamic_mlp', [inputTensor]);

            final label = 'stream step=$step batch=$batch';
            expectFloat32Close(
              dartProbs,
              cmRef.outputs.single.asFloat32(),
              atol: 1e-5,
              rtol: 1e-5,
              reason: '$label vs Python CompiledModel',
            );
            expectFloat32Close(
              dartProbs,
              npRef.single.asFloat32(),
              atol: 1e-5,
              rtol: 1e-5,
              reason: '$label vs pure NumPy',
            );

            for (var row = 0; row < batch; row++) {
              expectProbabilityDistribution(
                Float32List.sublistView(dartProbs, row * 4, (row + 1) * 4),
                tol: 1e-5,
                reason: '$label row=$row',
              );
            }
          }

          // Batch-invariance check: resize back to batch=1 and run every row
          // of the batch=12 tensor individually.
          compiled.resizeInputTensor(0, const [1, 8]);
          final singleInBufs = compiled.createInputBuffers();
          final singleOutBufs = compiled.createOutputBuffers();
          try {
            for (var row = 0; row < 12; row++) {
              final singleRow = Float32List.fromList(
                Float32List.sublistView(batch12Input, row * 8, (row + 1) * 8),
              );
              singleInBufs.single.writeFloat32(singleRow);
              compiled.run(inputs: singleInBufs, outputs: singleOutBufs);
              final singleOut = singleOutBufs.single.readFloat32();
              final batchRowOut = Float32List.fromList(
                Float32List.sublistView(batch12Output, row * 4, (row + 1) * 4),
              );
              expectFloat32Close(
                singleOut,
                batchRowOut,
                atol: 1e-5,
                rtol: 1e-5,
                reason: 'batch-invariance mismatch at row $row (batch=1 vs 12)',
              );
            }
          } finally {
            for (final b in singleInBufs) {
              b.dispose();
            }
            for (final b in singleOutBufs) {
              b.dispose();
            }
          }
        } finally {
          compiled.dispose();
        }
      },
    );
  });

  group('Scenario 4: End-to-End Quantized Int8 Inference & Dequantization', () {
    test(
      'quantized_int8_mlp.tflite: query PerTensorQuantization, quantize '
      'float32 -> int8, run inference, dequantize, verify vs oracle & NumPy',
      () async {
        final client = oracle;
        if (client == null) {
          markTestSkipped(_skipReason);
          return;
        }

        final modelPath = conformanceModelPath('quantized_int8_mlp.tflite');
        final compiled = CompiledModel.fromFile(modelPath, environment: env);
        final inBufs = compiled.createInputBuffers();
        final outBufs = compiled.createOutputBuffers();

        try {
          final sig = compiled.signature();
          final inInfo = sig.inputs.single;
          final outInfo = sig.outputs.single;

          expect(inInfo.quantizationType, equals(QuantizationType.perTensor));
          expect(outInfo.quantizationType, equals(QuantizationType.perTensor));
          final inQuant = inInfo.perTensorQuantization;
          final outQuant = outInfo.perTensorQuantization;
          expect(inQuant, isNotNull);
          expect(outQuant, isNotNull);
          expect(inQuant!.scale, greaterThan(0.0));
          expect(outQuant!.scale, greaterThan(0.0));

          final featureVectors = <Float32List>[
            Float32List.fromList([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            Float32List.fromList([1.2, -0.8, 0.5, 2.1, -1.5, 0.3, -0.4, 1.8]),
            Float32List.fromList([-2.5, 1.7, -1.1, 0.9, 2.4, -1.9, 1.3, -0.7]),
            Float32List.fromList([4.5, -4.0, 3.8, -3.5, 5.0, -4.8, 2.9, -5.2]),
            seededFloat32(8, seed: 4010, min: -3.0, max: 3.0),
            seededFloat32(8, seed: 4011, min: -6.0, max: 6.0),
          ];

          for (var i = 0; i < featureVectors.length; i++) {
            final qIn = _quantizeFloat32ToInt8(
              featureVectors[i],
              scale: inQuant.scale,
              zeroPoint: inQuant.zeroPoint,
            );

            inBufs.single.writeInt8(qIn);
            compiled.run(inputs: inBufs, outputs: outBufs);
            final dartQOut = outBufs.single.readInt8();
            final dartDequant = _dequantizeInt8ToFloat32(
              dartQOut,
              scale: outQuant.scale,
              zeroPoint: outQuant.zeroPoint,
            );

            final inputTensor = OracleTensor.int8(qIn, const [1, 8]);
            final cmRef = await client.run(modelPath, [
              inputTensor,
            ], backend: 'compiled_model');
            final interpRef = await client.run(modelPath, [
              inputTensor,
            ], backend: 'interpreter');
            final npRef = await client.numpyRef('quantized_int8_mlp', [
              inputTensor,
            ]);

            final cmQOut = cmRef.outputs.single.asInt8();
            final interpQOut = interpRef.outputs.single.asInt8();
            final npQOut = npRef.single.asInt8();

            expectInt8Equal(
              dartQOut,
              cmQOut,
              reason: 'sample $i int8 vs Python CompiledModel',
            );
            expectInt8Equal(
              dartQOut,
              interpQOut,
              reason: 'sample $i int8 vs Python Interpreter',
            );
            expectInt8Close(
              dartQOut,
              npQOut,
              maxLsbDiff: 1,
              reason: 'sample $i int8 vs pure NumPy (<= 1 LSB)',
            );

            final cmDequant = _dequantizeInt8ToFloat32(
              cmQOut,
              scale: outQuant.scale,
              zeroPoint: outQuant.zeroPoint,
            );
            final npDequant = _dequantizeInt8ToFloat32(
              npQOut,
              scale: outQuant.scale,
              zeroPoint: outQuant.zeroPoint,
            );
            expectFloat32Close(
              dartDequant,
              cmDequant,
              atol: 1e-6,
              rtol: 1e-6,
              reason: 'sample $i dequantized float32 vs Python CompiledModel',
            );
            expectFloat32Close(
              dartDequant,
              npDequant,
              atol: outQuant.scale + 1e-5,
              rtol: 1e-5,
              reason: 'sample $i dequantized float32 vs pure NumPy (<= 1 LSB)',
            );
          }
        } finally {
          for (final b in inBufs) {
            b.dispose();
          }
          for (final b in outBufs) {
            b.dispose();
          }
          compiled.dispose();
        }
      },
    );

    test(
      'arm_vulkan_ml_conv2d_int8.tflite: multiple spatial int8 patterns match '
      'Python CompiledModel and Interpreter bit-exact',
      () async {
        final client = oracle;
        if (client == null) {
          markTestSkipped(_skipReason);
          return;
        }

        final modelPath = conformanceModelPath(
          'arm_vulkan_ml_conv2d_int8.tflite',
        );
        final compiled = CompiledModel.fromFile(modelPath, environment: env);
        final inBufs = compiled.createInputBuffers();
        final outBufs = compiled.createOutputBuffers();

        try {
          final sig = compiled.signature();
          final inQuant = sig.inputs.single.perTensorQuantization;
          final outQuant = sig.outputs.single.perTensorQuantization;
          expect(inQuant, isNotNull);
          expect(outQuant, isNotNull);

          // Build 4 distinct 8x8x2 spatial patterns.
          final patterns = <String, Int8List>{
            'uniform_zero_point': Int8List.fromList(
              List<int>.filled(8 * 8 * 2, inQuant!.zeroPoint),
            ),
            'spatial_gradient': Int8List.fromList([
              for (var r = 0; r < 8; r++)
                for (var c = 0; c < 8; c++) ...[
                  (-120 + (r * 8 + c) * 3).clamp(-128, 127),
                  (120 - (r * 8 + c) * 3).clamp(-128, 127),
                ],
            ]),
            'checkerboard_edges': Int8List.fromList([
              for (var r = 0; r < 8; r++)
                for (var c = 0; c < 8; c++) ...[
                  (r + c).isEven ? 96 : -96,
                  r.isEven ? 64 : -64,
                ],
            ]),
            'seeded_random': seededInt8(8 * 8 * 2, seed: 4042),
          };

          for (final entry in patterns.entries) {
            inBufs.single.writeInt8(entry.value);
            compiled.run(inputs: inBufs, outputs: outBufs);
            final dartOut = outBufs.single.readInt8();

            final inputTensor = OracleTensor.int8(entry.value, const [
              1,
              8,
              8,
              2,
            ]);
            final cmRef = await client.run(modelPath, [
              inputTensor,
            ], backend: 'compiled_model');
            final interpRef = await client.run(modelPath, [
              inputTensor,
            ], backend: 'interpreter');

            expectInt8Equal(
              dartOut,
              cmRef.outputs.single.asInt8(),
              reason: 'conv2d_int8(${entry.key}) vs Python CompiledModel',
            );
            expectInt8Equal(
              dartOut,
              interpRef.outputs.single.asInt8(),
              reason: 'conv2d_int8(${entry.key}) vs Python Interpreter',
            );

            final dequant = _dequantizeInt8ToFloat32(
              dartOut,
              scale: outQuant!.scale,
              zeroPoint: outQuant.zeroPoint,
            );
            for (var i = 0; i < dequant.length; i++) {
              expect(dequant[i].isFinite, isTrue);
            }
          }
        } finally {
          for (final b in inBufs) {
            b.dispose();
          }
          for (final b in outBufs) {
            b.dispose();
          }
          compiled.dispose();
        }
      },
    );
  });

  group('Scenario 5: Multi-Signature Encoder-Scorer Workflow', () {
    test(
      'multi_signature_affine.tflite: affine -> encode -> zero-copy chained '
      'energy matches CompiledModel, Interpreter, NumPy, and sum(v_i^2)',
      () async {
        final client = oracle;
        if (client == null) {
          markTestSkipped(_skipReason);
          return;
        }

        final modelPath = conformanceModelPath('multi_signature_affine.tflite');
        final compiled = CompiledModel.fromFile(modelPath, environment: env);

        final affineInBufs = compiled.createInputBuffers(
          signatureKey: 'affine',
        );
        final sharedTransformedBuf = compiled.createOutputBuffer(
          0,
          signatureKey: 'affine',
        );
        final sharedEmbeddingBuf = compiled.createOutputBuffer(
          0,
          signatureKey: 'encode',
        );
        final energyOutBufs = compiled.createOutputBuffers(
          signatureKey: 'energy',
        );

        try {
          for (var round = 0; round < 4; round++) {
            final a = seededFloat32(
              2 * 4,
              seed: 5000 + round * 2,
              min: -2.0,
              max: 2.0,
            );
            final b = seededFloat32(
              2 * 4,
              seed: 5001 + round * 2,
              min: -1.5,
              max: 1.5,
            );

            // Stage 1: affine(a, b) -> sharedTransformedBuf [2, 4]
            affineInBufs[0].writeFloat32(a);
            affineInBufs[1].writeFloat32(b);
            compiled.run(
              inputs: affineInBufs,
              outputs: [sharedTransformedBuf],
              signatureKey: 'affine',
            );
            final transformed = sharedTransformedBuf.readFloat32();

            // Stage 2: encode(sharedTransformedBuf) -> sharedEmbeddingBuf [2, 6]
            // Zero-copy chaining from affine output directly into encode input!
            compiled.run(
              inputs: [sharedTransformedBuf],
              outputs: [sharedEmbeddingBuf],
              signatureKey: 'encode',
            );
            final embedding = sharedEmbeddingBuf.readFloat32();

            // Stage 3: energy(sharedEmbeddingBuf) -> energyOutBufs [2]
            // Zero-copy chaining from encode output directly into energy input!
            compiled.run(
              inputs: [sharedEmbeddingBuf],
              outputs: energyOutBufs,
              signatureKey: 'energy',
            );
            final energy = energyOutBufs.single.readFloat32();

            // Verify Stage 1 (affine) vs CompiledModel, Interpreter, NumPy.
            final affInputs = [
              OracleTensor.float32(a, const [2, 4]),
              OracleTensor.float32(b, const [2, 4]),
            ];
            final affCm = await client.run(
              modelPath,
              affInputs,
              backend: 'compiled_model',
              signatureKey: 'affine',
            );
            final affInterp = await client.run(
              modelPath,
              affInputs,
              backend: 'interpreter',
              signatureKey: 'affine',
            );
            final affNp = await client.numpyRef(
              'multi_signature_affine',
              affInputs,
              params: const {'signature': 'affine'},
            );
            expectFloat32Close(
              transformed,
              affCm.outputs.single.asFloat32(),
              atol: 1e-6,
              rtol: 1e-6,
              reason: 'round $round affine vs Python CompiledModel',
            );
            expectFloat32Close(
              transformed,
              affInterp.outputs.single.asFloat32(),
              atol: 1e-5,
              rtol: 1e-5,
              reason: 'round $round affine vs Python Interpreter',
            );
            expectFloat32Close(
              transformed,
              affNp.single.asFloat32(),
              atol: 1e-5,
              rtol: 1e-5,
              reason: 'round $round affine vs pure NumPy',
            );

            // Verify Stage 2 (encode) vs CompiledModel, Interpreter, NumPy.
            final encInputs = [
              OracleTensor.float32(transformed, const [2, 4]),
            ];
            final encCm = await client.run(
              modelPath,
              encInputs,
              backend: 'compiled_model',
              signatureKey: 'encode',
            );
            final encInterp = await client.run(
              modelPath,
              encInputs,
              backend: 'interpreter',
              signatureKey: 'encode',
            );
            final encNp = await client.numpyRef(
              'multi_signature_affine',
              encInputs,
              params: const {'signature': 'encode'},
            );
            expectFloat32Close(
              embedding,
              encCm.outputs.single.asFloat32(),
              atol: 1e-6,
              rtol: 1e-6,
              reason: 'round $round encode vs Python CompiledModel',
            );
            expectFloat32Close(
              embedding,
              encInterp.outputs.single.asFloat32(),
              atol: 1e-5,
              rtol: 1e-5,
              reason: 'round $round encode vs Python Interpreter',
            );
            expectFloat32Close(
              embedding,
              encNp.single.asFloat32(),
              atol: 1e-5,
              rtol: 1e-5,
              reason: 'round $round encode vs pure NumPy',
            );

            // Verify Stage 3 (energy) vs CompiledModel, Interpreter, NumPy.
            final energyInputs = [
              OracleTensor.float32(embedding, const [2, 6]),
            ];
            final energyCm = await client.run(
              modelPath,
              energyInputs,
              backend: 'compiled_model',
              signatureKey: 'energy',
            );
            final energyInterp = await client.run(
              modelPath,
              energyInputs,
              backend: 'interpreter',
              signatureKey: 'energy',
            );
            final energyNp = await client.numpyRef(
              'multi_signature_affine',
              energyInputs,
              params: const {'signature': 'energy'},
            );
            expectFloat32Close(
              energy,
              energyCm.outputs.single.asFloat32(),
              atol: 1e-6,
              rtol: 1e-6,
              reason: 'round $round energy vs Python CompiledModel',
            );
            expectFloat32Close(
              energy,
              energyInterp.outputs.single.asFloat32(),
              atol: 1e-5,
              rtol: 1e-5,
              reason: 'round $round energy vs Python Interpreter',
            );
            expectFloat32Close(
              energy,
              energyNp.single.asFloat32(),
              atol: 1e-5,
              rtol: 1e-5,
              reason: 'round $round energy vs pure NumPy',
            );

            // Verify mathematical invariant directly in Dart:
            // energy(v)[row] == sum_i v[row, i]^2.
            final expectedEnergy = Float32List(2);
            for (var row = 0; row < 2; row++) {
              var sumSq = 0.0;
              for (var j = 0; j < 6; j++) {
                final v = embedding[row * 6 + j];
                sumSq += v * v;
              }
              expectedEnergy[row] = sumSq;
            }
            expectFloat32Close(
              energy,
              expectedEnergy,
              atol: 1e-5,
              rtol: 1e-5,
              reason:
                  'round $round mathematical invariant energy(v) == sum(v^2)',
            );
          }
        } finally {
          for (final b in affineInBufs) {
            b.dispose();
          }
          sharedTransformedBuf.dispose();
          sharedEmbeddingBuf.dispose();
          for (final b in energyOutBufs) {
            b.dispose();
          }
          compiled.dispose();
        }
      },
    );
  });
}
