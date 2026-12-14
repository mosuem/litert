// Copyright (c) 2026, Moritz and litert Dart package contributors.
// Licensed under the Apache License, Version 2.0 (see LICENSE).

// Runs models on the GPU. Needs the libraries with GPU support and a GPU, so
// it only runs with LITERT_TEST_GPU=1, and with
//
//     hooks:
//       user_defines:
//         litert:
//           accelerator: gpu
//
// in pubspec.yaml. The `gpu` job of ci.yml runs it.

import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:litert/litert.dart';
import 'package:test/test.dart';

import 'conformance/helpers/tensor_assertions.dart';

int _argmax(Float32List values) {
  var bestIndex = 0;
  for (var i = 1; i < values.length; i++) {
    if (values[i] > values[bestIndex]) {
      bestIndex = i;
    }
  }
  return bestIndex;
}

Float32List _runSingleOutput(
  String modelPath,
  List<Float32List> inputs, {
  required Set<Accelerator> accelerators,
  String? signatureKey,
}) {
  final model = CompiledModel.fromFile(
    modelPath,
    options: CompiledModelOptions(accelerators: accelerators),
  );
  try {
    return model.runFloat32(inputs, signatureKey: signatureKey).single;
  } finally {
    model.dispose();
  }
}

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
          final output = _runSingleOutput(
            testdataModelPath('add_simple.tflite'),
            [
              Float32List.fromList([1, 2, 3, 4]),
            ],
            accelerators: accelerators,
          );
          expect(output, equals([2, 4, 6, 8]));
        });
      }

      test('runs add_simple in an environment which registers the GPU and the '
          'CPU', () {
        final environment = Environment.create(
          const EnvironmentOptions(
            acceleratorsToRegister: {Accelerator.gpu, Accelerator.cpu},
          ),
        );
        try {
          for (final accelerators in [
            {Accelerator.gpu},
            {Accelerator.gpu, Accelerator.cpu},
            {Accelerator.cpu},
          ]) {
            final model = CompiledModel.fromFile(
              testdataModelPath('add_simple.tflite'),
              environment: environment,
              options: CompiledModelOptions(accelerators: accelerators),
            );
            try {
              expect(
                model.runFloat32([
                  Float32List.fromList([1, 2, 3, 4]),
                ]).single,
                equals([2, 4, 6, 8]),
                reason: '$accelerators',
              );
            } finally {
              model.dispose();
            }
          }
        } finally {
          environment.dispose();
        }
      });

      // GPU backends may compute in FP16 by default, so differential checks
      // against CPU allow FP16 rounding tolerance while still catching wrong
      // shaders, buffer layouts, or fallback mismatches.
      test('runs simple_multi_op on GPU and matches CPU', () {
        final modelPath = testdataModelPath('simple_multi_op.tflite');
        final input = [
          Float32List.fromList([0.5, 1.0, -1.5, 2.0]),
        ];
        final gpuOut = _runSingleOutput(
          modelPath,
          input,
          accelerators: const {Accelerator.gpu},
        );
        final cpuOut = _runSingleOutput(
          modelPath,
          input,
          accelerators: const {Accelerator.cpu},
        );
        expectFloat32Close(
          gpuOut,
          cpuOut,
          atol: 1e-2,
          rtol: 1e-2,
          reason: 'simple_multi_op GPU vs CPU',
        );
      });

      test('runs cnn_classifier on GPU and matches CPU across all classes', () {
        final modelPath = conformanceModelPath('cnn_classifier.tflite');
        final gpuModel = CompiledModel.fromFile(
          modelPath,
          options: CompiledModelOptions(accelerators: const {Accelerator.gpu}),
        );
        final cpuModel = CompiledModel.fromFile(
          modelPath,
          options: CompiledModelOptions(accelerators: const {Accelerator.cpu}),
        );
        try {
          for (var cls = 0; cls < 4; cls++) {
            final input = [canonicalCnnPattern(cls)];
            final gpuOut = gpuModel.runFloat32(input).single;
            final cpuOut = cpuModel.runFloat32(input).single;
            expectProbabilityDistribution(
              gpuOut,
              tol: 1e-2,
              reason: 'cnn_classifier class $cls on GPU',
            );
            expect(
              _argmax(gpuOut),
              equals(_argmax(cpuOut)),
              reason: 'cnn_classifier class $cls argmax GPU vs CPU',
            );
            expectFloat32Close(
              gpuOut,
              cpuOut,
              atol: 2e-2,
              rtol: 2e-2,
              reason: 'cnn_classifier class $cls GPU vs CPU',
            );
          }
        } finally {
          gpuModel.dispose();
          cpuModel.dispose();
        }
      });

      test('runs simple_softmax_op on GPU and matches CPU', () {
        final modelPath = conformanceModelPath('simple_softmax_op.tflite');
        final input = [seededFloat32(8 * 128, seed: 101, min: -4.0, max: 4.0)];
        final gpuOut = _runSingleOutput(
          modelPath,
          input,
          accelerators: const {Accelerator.gpu},
        );
        final cpuOut = _runSingleOutput(
          modelPath,
          input,
          accelerators: const {Accelerator.cpu},
        );
        expectFloat32Close(
          gpuOut,
          cpuOut,
          atol: 1e-2,
          rtol: 1e-2,
          reason: 'simple_softmax_op GPU vs CPU',
        );
        for (var row = 0; row < 8; row++) {
          expectProbabilityDistribution(
            Float32List.sublistView(gpuOut, row * 128, (row + 1) * 128),
            tol: 1e-2,
            reason: 'softmax row $row on GPU',
          );
        }
      });

      test('runs simple_gelu_op on GPU and matches CPU', () {
        final modelPath = conformanceModelPath('simple_gelu_op.tflite');
        final input = [seededFloat32(8 * 100, seed: 102, min: -4.0, max: 4.0)];
        final gpuOut = _runSingleOutput(
          modelPath,
          input,
          accelerators: const {Accelerator.gpu},
        );
        final cpuOut = _runSingleOutput(
          modelPath,
          input,
          accelerators: const {Accelerator.cpu},
        );
        expectFloat32Close(
          gpuOut,
          cpuOut,
          atol: 2e-2,
          rtol: 2e-2,
          reason: 'simple_gelu_op GPU vs CPU',
        );
      });

      test('falls back to CPU for unsupported GPU ops when CPU is enabled', () {
        final modelPath = conformanceModelPath('l2_norm_composite.tflite');
        final input = [seededFloat32(768, seed: 104, min: -3.0, max: 3.0)];

        // STABLEHLO_COMPOSITE (odml.l2_norm) is not supported by the GPU
        // delegate, so GPU-only compilation fails while {gpu, cpu} falls back.
        expect(
          () => CompiledModel.fromFile(
            modelPath,
            options: CompiledModelOptions(
              accelerators: const {Accelerator.gpu},
            ),
          ),
          throwsA(isA<LiteRtException>()),
        );

        final hybridOut = _runSingleOutput(
          modelPath,
          input,
          accelerators: const {Accelerator.gpu, Accelerator.cpu},
        );
        final cpuOut = _runSingleOutput(
          modelPath,
          input,
          accelerators: const {Accelerator.cpu},
        );
        expectFloat32Close(
          hybridOut,
          cpuOut,
          atol: 1e-3,
          rtol: 1e-3,
          reason: 'l2_norm_composite {gpu, cpu} fallback vs CPU',
        );
        var sumSq = 0.0;
        for (final v in hybridOut) {
          sumSq += v * v;
        }
        expect(
          math.sqrt(sumSq),
          closeTo(1.0, 1e-3),
          reason: 'l2_norm output should have unit L2 norm',
        );
      });

      test('runs fully_connected_3d on GPU and matches CPU', () {
        final modelPath = conformanceModelPath('fully_connected_3d.tflite');
        final inputs = [
          seededFloat32(8 * 100 * 128, seed: 205),
          seededFloat32(128 * 128, seed: 206),
        ];
        final gpuOut = _runSingleOutput(
          modelPath,
          inputs,
          accelerators: const {Accelerator.gpu},
        );
        final cpuOut = _runSingleOutput(
          modelPath,
          inputs,
          accelerators: const {Accelerator.cpu},
        );
        expectFloat32Close(
          gpuOut,
          cpuOut,
          atol: 5e-2,
          rtol: 2e-2,
          reason: 'fully_connected_3d GPU vs CPU',
        );
      });

      test('runs simple_batch_matmul_op on GPU and matches CPU', () {
        final modelPath = conformanceModelPath('simple_batch_matmul_op.tflite');
        final inputs = [
          seededFloat32(1 * 4 * 256 * 128, seed: 203),
          seededFloat32(1 * 4 * 128 * 128, seed: 204),
        ];
        final gpuOut = _runSingleOutput(
          modelPath,
          inputs,
          accelerators: const {Accelerator.gpu},
        );
        final cpuOut = _runSingleOutput(
          modelPath,
          inputs,
          accelerators: const {Accelerator.cpu},
        );
        expectFloat32Close(
          gpuOut,
          cpuOut,
          atol: 5e-2,
          rtol: 2e-2,
          reason: 'simple_batch_matmul_op GPU vs CPU',
        );
      });

      test('runs multi_signature_affine signatures on GPU and matches CPU', () {
        final modelPath = conformanceModelPath('multi_signature_affine.tflite');
        final x = seededFloat32(2 * 4, seed: 401, min: -2.0, max: 2.0);
        final a = seededFloat32(2 * 4, seed: 402, min: -2.0, max: 2.0);
        final b = seededFloat32(2 * 4, seed: 403, min: -2.0, max: 2.0);
        final gpuModel = CompiledModel.fromFile(
          modelPath,
          options: CompiledModelOptions(accelerators: const {Accelerator.gpu}),
        );
        final cpuModel = CompiledModel.fromFile(
          modelPath,
          options: CompiledModelOptions(accelerators: const {Accelerator.cpu}),
        );
        try {
          final encGpu = gpuModel.runFloat32([
            x,
          ], signatureKey: 'encode').single;
          final encCpu = cpuModel.runFloat32([
            x,
          ], signatureKey: 'encode').single;
          expectFloat32Close(
            encGpu,
            encCpu,
            atol: 2e-2,
            rtol: 2e-2,
            reason: 'multi_signature encode GPU vs CPU',
          );

          final affGpu = gpuModel.runFloat32([
            a,
            b,
          ], signatureKey: 'affine').single;
          final affCpu = cpuModel.runFloat32([
            a,
            b,
          ], signatureKey: 'affine').single;
          expectFloat32Close(
            affGpu,
            affCpu,
            atol: 2e-2,
            rtol: 2e-2,
            reason: 'multi_signature affine GPU vs CPU',
          );

          final engGpu = gpuModel.runFloat32([
            encGpu,
          ], signatureKey: 'energy').single;
          final engCpu = cpuModel.runFloat32([
            encCpu,
          ], signatureKey: 'energy').single;
          expectFloat32Close(
            engGpu,
            engCpu,
            atol: 2e-2,
            rtol: 2e-2,
            reason: 'multi_signature energy GPU vs CPU',
          );
        } finally {
          gpuModel.dispose();
          cpuModel.dispose();
        }
      });
    },
  );
}
