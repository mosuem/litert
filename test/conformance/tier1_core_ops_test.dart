// Copyright (c) 2026, Moritz and litert Dart package contributors.
// Licensed under the Apache License, Version 2.0 (see LICENSE).

@Tags(['tier1'])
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

  group('Normalization & activation ops', () {
    test(
      'simple_softmax_op.tflite matches CompiledModel, Interpreter, and NumPy',
      () async {
        final client = oracle;
        if (client == null) {
          markTestSkipped(_skipReason);
          return;
        }

        final modelPath = conformanceModelPath('simple_softmax_op.tflite');
        final input = seededFloat32(8 * 128, seed: 101, min: -4.0, max: 4.0);
        final inputTensor = OracleTensor.float32(input, const [8, 128]);

        final compiled = CompiledModel.fromFile(modelPath, environment: env);
        late final Float32List dartOut;
        try {
          dartOut = compiled.runFloat32([input]).single;
        } finally {
          compiled.dispose();
        }

        final cmRef = await client.run(modelPath, [
          inputTensor,
        ], backend: 'compiled_model');
        final interpRef = await client.run(modelPath, [
          inputTensor,
        ], backend: 'interpreter');
        final npRef = await client.numpyRef(
          'softmax',
          [inputTensor],
          params: const {'beta': 1.0},
        );

        expectFloat32Close(
          dartOut,
          cmRef.outputs.single.asFloat32(),
          atol: 1e-6,
          rtol: 1e-6,
          reason: 'softmax vs Python CompiledModel',
        );
        expectFloat32Close(
          dartOut,
          interpRef.outputs.single.asFloat32(),
          atol: 1e-5,
          rtol: 1e-5,
          reason: 'softmax vs Python Interpreter',
        );
        expectFloat32Close(
          dartOut,
          npRef.single.asFloat32(),
          atol: 1e-5,
          rtol: 1e-5,
          reason: 'softmax vs pure NumPy',
        );

        for (var row = 0; row < 8; row++) {
          final slice = Float32List.sublistView(
            dartOut,
            row * 128,
            (row + 1) * 128,
          );
          expectProbabilityDistribution(
            slice,
            tol: 1e-5,
            reason: 'softmax row $row',
          );
        }
      },
    );

    test(
      'simple_gelu_op.tflite matches CompiledModel, Interpreter, and NumPy',
      () async {
        final client = oracle;
        if (client == null) {
          markTestSkipped(_skipReason);
          return;
        }

        final modelPath = conformanceModelPath('simple_gelu_op.tflite');
        final input = seededFloat32(8 * 100, seed: 102, min: -4.0, max: 4.0);
        final inputTensor = OracleTensor.float32(input, const [8, 100, 1]);

        final compiled = CompiledModel.fromFile(modelPath, environment: env);
        late final Float32List dartOut;
        try {
          dartOut = compiled.runFloat32([input]).single;
        } finally {
          compiled.dispose();
        }

        final cmRef = await client.run(modelPath, [
          inputTensor,
        ], backend: 'compiled_model');
        final interpRef = await client.run(modelPath, [
          inputTensor,
        ], backend: 'interpreter');
        final npRef = await client.numpyRef(
          'gelu',
          [inputTensor],
          params: const {'approximate': false},
        );

        expectFloat32Close(
          dartOut,
          cmRef.outputs.single.asFloat32(),
          atol: 1e-6,
          rtol: 1e-6,
          reason: 'gelu vs Python CompiledModel',
        );
        expectFloat32Close(
          dartOut,
          interpRef.outputs.single.asFloat32(),
          atol: 1e-5,
          rtol: 1e-5,
          reason: 'gelu vs Python Interpreter',
        );
        expectFloat32Close(
          dartOut,
          npRef.single.asFloat32(),
          atol: 1e-5,
          rtol: 1e-5,
          reason: 'gelu vs pure NumPy',
        );
      },
    );

    test(
      'rms_norm.tflite matches CompiledModel, Interpreter, and NumPy',
      () async {
        final client = oracle;
        if (client == null) {
          markTestSkipped(_skipReason);
          return;
        }

        final modelPath = conformanceModelPath('rms_norm.tflite');
        final input = seededFloat32(
          8 * 128 * 1024,
          seed: 103,
          min: -2.0,
          max: 2.0,
        );
        final inputTensor = OracleTensor.float32(input, const [8, 128, 1024]);

        final compiled = CompiledModel.fromFile(modelPath, environment: env);
        late final Float32List dartOut;
        try {
          dartOut = compiled.runFloat32([input]).single;
        } finally {
          compiled.dispose();
        }

        final cmRef = await client.run(modelPath, [
          inputTensor,
        ], backend: 'compiled_model');
        final interpRef = await client.run(modelPath, [
          inputTensor,
        ], backend: 'interpreter');
        final npRef = await client.numpyRef(
          'rms_norm',
          [inputTensor],
          params: const {'eps': 1e-6},
        );

        expectFloat32Close(
          dartOut,
          cmRef.outputs.single.asFloat32(),
          atol: 1e-5,
          rtol: 1e-5,
          reason: 'rms_norm vs Python CompiledModel',
        );
        expectFloat32Close(
          dartOut,
          interpRef.outputs.single.asFloat32(),
          atol: 1e-5,
          rtol: 1e-5,
          reason: 'rms_norm vs Python Interpreter',
        );
        expectFloat32Close(
          dartOut,
          npRef.single.asFloat32(),
          atol: 1e-5,
          rtol: 1e-5,
          reason: 'rms_norm vs pure NumPy',
        );
      },
    );

    test('l2_norm_composite.tflite matches CompiledModel, Interpreter, NumPy, '
        'and unit L2 norm invariant', () async {
      final client = oracle;
      if (client == null) {
        markTestSkipped(_skipReason);
        return;
      }

      final modelPath = conformanceModelPath('l2_norm_composite.tflite');
      final input = seededFloat32(768, seed: 104, min: -3.0, max: 3.0);
      final inputTensor = OracleTensor.float32(input, const [1, 768]);

      final compiled = CompiledModel.fromFile(modelPath, environment: env);
      late final Float32List dartOut;
      try {
        dartOut = compiled.runFloat32([input]).single;
      } finally {
        compiled.dispose();
      }

      final cmRef = await client.run(modelPath, [
        inputTensor,
      ], backend: 'compiled_model');
      final interpRef = await client.run(modelPath, [
        inputTensor,
      ], backend: 'interpreter');
      final npRef = await client.numpyRef(
        'l2_norm',
        [inputTensor],
        params: const {'eps': 1e-6},
      );

      expectFloat32Close(
        dartOut,
        cmRef.outputs.single.asFloat32(),
        atol: 1e-6,
        rtol: 1e-6,
        reason: 'l2_norm vs Python CompiledModel',
      );
      expectFloat32Close(
        dartOut,
        interpRef.outputs.single.asFloat32(),
        atol: 1e-5,
        rtol: 1e-5,
        reason: 'l2_norm vs Python Interpreter',
      );
      expectFloat32Close(
        dartOut,
        npRef.single.asFloat32(),
        atol: 1e-5,
        rtol: 1e-5,
        reason: 'l2_norm vs pure NumPy',
      );

      // Unit L2 norm invariant.
      var sumSq = 0.0;
      for (final v in dartOut) {
        sumSq += v * v;
      }
      expect(
        math.sqrt(sumSq),
        closeTo(1.0, 1e-5),
        reason: 'l2_norm output should have unit L2 norm',
      );
    });

    test(
      'group_norm_2_groups_op.tflite matches CompiledModel and Interpreter',
      () async {
        final client = oracle;
        if (client == null) {
          markTestSkipped(_skipReason);
          return;
        }

        final modelPath = conformanceModelPath('group_norm_2_groups_op.tflite');
        final input = seededFloat32(2 * 4, seed: 105, min: -2.5, max: 2.5);
        final inputTensor = OracleTensor.float32(input, const [2, 4]);

        final compiled = CompiledModel.fromFile(modelPath, environment: env);
        late final Float32List dartOut;
        try {
          dartOut = compiled.runFloat32([input]).single;
        } finally {
          compiled.dispose();
        }

        final cmRef = await client.run(modelPath, [
          inputTensor,
        ], backend: 'compiled_model');
        final interpRef = await client.run(modelPath, [
          inputTensor,
        ], backend: 'interpreter');

        expectFloat32Close(
          dartOut,
          cmRef.outputs.single.asFloat32(),
          atol: 1e-6,
          rtol: 1e-6,
          reason: 'group_norm vs Python CompiledModel',
        );
        expectFloat32Close(
          dartOut,
          interpRef.outputs.single.asFloat32(),
          atol: 1e-5,
          rtol: 1e-5,
          reason: 'group_norm vs Python Interpreter',
        );
      },
    );
  });

  group('Positional encoding & linear algebra ops', () {
    test('rope.tflite (mixed float32 + int32) matches CompiledModel and '
        'Interpreter', () async {
      final client = oracle;
      if (client == null) {
        markTestSkipped(_skipReason);
        return;
      }

      final modelPath = conformanceModelPath('rope.tflite');
      final x = seededFloat32(8 * 100 * 32 * 4, seed: 201);
      final pos = seededInt32(8 * 100, seed: 202, min: 0, max: 127);

      final compiled = CompiledModel.fromFile(modelPath, environment: env);
      late final Float32List dartOut;
      try {
        final rawOut = compiled.runBytes([x, pos]).single;
        dartOut = Uint8List.fromList(rawOut).buffer.asFloat32List();
      } finally {
        compiled.dispose();
      }

      final inputs = [
        OracleTensor.float32(x, const [8, 100, 32, 4]),
        OracleTensor.int32(pos, const [8, 100]),
      ];
      final cmRef = await client.run(
        modelPath,
        inputs,
        backend: 'compiled_model',
      );
      final interpRef = await client.run(
        modelPath,
        inputs,
        backend: 'interpreter',
      );

      expectFloat32Close(
        dartOut,
        cmRef.outputs.single.asFloat32(),
        atol: 1e-6,
        rtol: 1e-6,
        reason: 'rope vs Python CompiledModel',
      );
      expectFloat32Close(
        dartOut,
        interpRef.outputs.single.asFloat32(),
        atol: 1e-5,
        rtol: 1e-5,
        reason: 'rope vs Python Interpreter',
      );
    });

    test('simple_batch_matmul_op.tflite matches CompiledModel, Interpreter, '
        'and NumPy', () async {
      final client = oracle;
      if (client == null) {
        markTestSkipped(_skipReason);
        return;
      }

      final modelPath = conformanceModelPath('simple_batch_matmul_op.tflite');
      final lhs = seededFloat32(1 * 4 * 256 * 128, seed: 203);
      final rhs = seededFloat32(1 * 4 * 128 * 128, seed: 204);

      final compiled = CompiledModel.fromFile(modelPath, environment: env);
      late final Float32List dartOut;
      try {
        dartOut = compiled.runFloat32([lhs, rhs]).single;
      } finally {
        compiled.dispose();
      }

      final inputs = [
        OracleTensor.float32(lhs, const [1, 4, 256, 128]),
        OracleTensor.float32(rhs, const [1, 4, 128, 128]),
      ];
      final cmRef = await client.run(
        modelPath,
        inputs,
        backend: 'compiled_model',
      );
      final interpRef = await client.run(
        modelPath,
        inputs,
        backend: 'interpreter',
      );
      final npRef = await client.numpyRef(
        'batch_matmul',
        inputs,
        params: const {'adj_x': false, 'adj_y': false},
      );

      expectFloat32Close(
        dartOut,
        cmRef.outputs.single.asFloat32(),
        atol: 1e-5,
        rtol: 1e-5,
        reason: 'batch_matmul vs Python CompiledModel',
      );
      expectFloat32Close(
        dartOut,
        interpRef.outputs.single.asFloat32(),
        atol: 1e-4,
        rtol: 1e-4,
        reason: 'batch_matmul vs Python Interpreter',
      );
      expectFloat32Close(
        dartOut,
        npRef.single.asFloat32(),
        atol: 1e-4,
        rtol: 1e-4,
        reason: 'batch_matmul vs pure NumPy',
      );
    });

    test(
      'fully_connected_3d.tflite matches CompiledModel, Interpreter, and NumPy',
      () async {
        final client = oracle;
        if (client == null) {
          markTestSkipped(_skipReason);
          return;
        }

        final modelPath = conformanceModelPath('fully_connected_3d.tflite');
        final x = seededFloat32(8 * 100 * 128, seed: 205);
        final w = seededFloat32(128 * 128, seed: 206);

        final compiled = CompiledModel.fromFile(modelPath, environment: env);
        late final Float32List dartOut;
        try {
          dartOut = compiled.runFloat32([x, w]).single;
        } finally {
          compiled.dispose();
        }

        final inputs = [
          OracleTensor.float32(x, const [8, 100, 128]),
          OracleTensor.float32(w, const [128, 128]),
        ];
        final cmRef = await client.run(
          modelPath,
          inputs,
          backend: 'compiled_model',
        );
        final interpRef = await client.run(
          modelPath,
          inputs,
          backend: 'interpreter',
        );
        final npRef = await client.numpyRef('fully_connected_3d', inputs);

        expectFloat32Close(
          dartOut,
          cmRef.outputs.single.asFloat32(),
          atol: 1e-5,
          rtol: 1e-5,
          reason: 'fully_connected_3d vs Python CompiledModel',
        );
        expectFloat32Close(
          dartOut,
          interpRef.outputs.single.asFloat32(),
          atol: 1e-4,
          rtol: 1e-4,
          reason: 'fully_connected_3d vs Python Interpreter',
        );
        expectFloat32Close(
          dartOut,
          npRef.single.asFloat32(),
          atol: 1e-4,
          rtol: 1e-4,
          reason: 'fully_connected_3d vs pure NumPy',
        );
      },
    );
  });

  group('Convolution ops', () {
    test(
      'simple_conv_2d_fused_relu_op.tflite matches CompiledModel, Interpreter, '
      'NumPy, and ReLU non-negativity invariant',
      () async {
        final client = oracle;
        if (client == null) {
          markTestSkipped(_skipReason);
          return;
        }

        final modelPath = conformanceModelPath(
          'simple_conv_2d_fused_relu_op.tflite',
        );
        final x = seededFloat32(1 * 216 * 288 * 24, seed: 301);
        final w = seededFloat32(24 * 3 * 3 * 24, seed: 302);
        final b = seededFloat32(24, seed: 303, min: -0.5, max: 0.5);

        final compiled = CompiledModel.fromFile(modelPath, environment: env);
        late final Float32List dartOut;
        try {
          dartOut = compiled.runFloat32([x, w, b]).single;
        } finally {
          compiled.dispose();
        }

        final inputs = [
          OracleTensor.float32(x, const [1, 216, 288, 24]),
          OracleTensor.float32(w, const [24, 3, 3, 24]),
          OracleTensor.float32(b, const [24]),
        ];
        final cmRef = await client.run(
          modelPath,
          inputs,
          backend: 'compiled_model',
        );
        final interpRef = await client.run(
          modelPath,
          inputs,
          backend: 'interpreter',
        );
        final npRef = await client.numpyRef(
          'conv2d_relu',
          inputs,
          params: const {
            'padding': 'SAME',
            'strides': [1, 1],
            'dilations': [1, 1],
            'relu': true,
          },
        );

        expectFloat32Close(
          dartOut,
          cmRef.outputs.single.asFloat32(),
          atol: 1e-5,
          rtol: 1e-5,
          reason: 'conv2d_relu vs Python CompiledModel',
        );
        expectFloat32Close(
          dartOut,
          interpRef.outputs.single.asFloat32(),
          atol: 1e-4,
          rtol: 1e-4,
          reason: 'conv2d_relu vs Python Interpreter',
        );
        expectFloat32Close(
          dartOut,
          npRef.single.asFloat32(),
          atol: 1e-4,
          rtol: 1e-4,
          reason: 'conv2d_relu vs pure NumPy',
        );

        var positiveCount = 0;
        var zeroCount = 0;
        for (var i = 0; i < dartOut.length; i++) {
          expect(
            dartOut[i],
            greaterThanOrEqualTo(0.0),
            reason: 'fused ReLU violated at index $i: ${dartOut[i]}',
          );
          if (dartOut[i] > 0.0) {
            positiveCount++;
          } else {
            zeroCount++;
          }
        }
        expect(positiveCount, greaterThan(0));
        expect(zeroCount, greaterThan(0));
      },
    );

    test('simple_depthwise_conv_2d_fused_relu.tflite matches CompiledModel, '
        'Interpreter, NumPy, and ReLU non-negativity invariant', () async {
      final client = oracle;
      if (client == null) {
        markTestSkipped(_skipReason);
        return;
      }

      final modelPath = conformanceModelPath(
        'simple_depthwise_conv_2d_fused_relu.tflite',
      );
      final x = seededFloat32(1 * 40 * 40 * 192, seed: 304);
      final w = seededFloat32(1 * 3 * 3 * 192, seed: 305);
      final b = seededFloat32(192, seed: 306, min: -0.5, max: 0.5);

      final compiled = CompiledModel.fromFile(modelPath, environment: env);
      late final Float32List dartOut;
      try {
        dartOut = compiled.runFloat32([x, w, b]).single;
      } finally {
        compiled.dispose();
      }

      final inputs = [
        OracleTensor.float32(x, const [1, 40, 40, 192]),
        OracleTensor.float32(w, const [1, 3, 3, 192]),
        OracleTensor.float32(b, const [192]),
      ];
      final cmRef = await client.run(
        modelPath,
        inputs,
        backend: 'compiled_model',
      );
      final interpRef = await client.run(
        modelPath,
        inputs,
        backend: 'interpreter',
      );
      final npRef = await client.numpyRef(
        'depthwise_conv2d_relu',
        inputs,
        params: const {
          'padding': 'VALID',
          'strides': [1, 1],
          'dilations': [4, 4],
          'depth_multiplier': 1,
          'relu': true,
        },
      );

      expectFloat32Close(
        dartOut,
        cmRef.outputs.single.asFloat32(),
        atol: 1e-5,
        rtol: 1e-5,
        reason: 'depthwise_conv2d_relu vs Python CompiledModel',
      );
      expectFloat32Close(
        dartOut,
        interpRef.outputs.single.asFloat32(),
        atol: 1e-5,
        rtol: 1e-5,
        reason: 'depthwise_conv2d_relu vs Python Interpreter',
      );
      expectFloat32Close(
        dartOut,
        npRef.single.asFloat32(),
        atol: 1e-5,
        rtol: 1e-5,
        reason: 'depthwise_conv2d_relu vs pure NumPy',
      );

      var positiveCount = 0;
      var zeroCount = 0;
      for (var i = 0; i < dartOut.length; i++) {
        expect(
          dartOut[i],
          greaterThanOrEqualTo(0.0),
          reason: 'fused ReLU violated at index $i: ${dartOut[i]}',
        );
        if (dartOut[i] > 0.0) {
          positiveCount++;
        } else {
          zeroCount++;
        }
      }
      expect(positiveCount, greaterThan(0));
      expect(zeroCount, greaterThan(0));
    });
  });

  group('Multi-output, indexing, casting, and integer ops', () {
    test('simple_topk_op.tflite matches CompiledModel, Interpreter, NumPy, '
        'and descending-order invariant', () async {
      final client = oracle;
      if (client == null) {
        markTestSkipped(_skipReason);
        return;
      }

      final modelPath = conformanceModelPath('simple_topk_op.tflite');
      final input = seededFloat32(128, seed: 401, min: -10.0, max: 10.0);
      final inputTensor = OracleTensor.float32(input, const [1, 128]);

      final compiled = CompiledModel.fromFile(modelPath, environment: env);
      late final Float32List dartValues;
      late final Int32List dartIndices;
      try {
        final outs = compiled.runBytes([input]);
        expect(outs, hasLength(2));
        dartValues = Uint8List.fromList(outs[0]).buffer.asFloat32List();
        dartIndices = Uint8List.fromList(outs[1]).buffer.asInt32List();
      } finally {
        compiled.dispose();
      }

      final cmRef = await client.run(modelPath, [
        inputTensor,
      ], backend: 'compiled_model');
      final interpRef = await client.run(modelPath, [
        inputTensor,
      ], backend: 'interpreter');
      final npRef = await client.numpyRef(
        'topk',
        [inputTensor],
        params: const {'k': 10},
      );

      expectFloat32Close(
        dartValues,
        cmRef.outputs[0].asFloat32(),
        atol: 0.0,
        rtol: 0.0,
        reason: 'topk values vs Python CompiledModel',
      );
      expectInt32Equal(
        dartIndices,
        cmRef.outputs[1].asInt32(),
        reason: 'topk indices vs Python CompiledModel',
      );

      expectFloat32Close(
        dartValues,
        interpRef.outputs[0].asFloat32(),
        atol: 0.0,
        rtol: 0.0,
        reason: 'topk values vs Python Interpreter',
      );
      expectInt32Equal(
        dartIndices,
        interpRef.outputs[1].asInt32(),
        reason: 'topk indices vs Python Interpreter',
      );

      expectFloat32Close(
        dartValues,
        npRef[0].asFloat32(),
        atol: 0.0,
        rtol: 0.0,
        reason: 'topk values vs pure NumPy',
      );
      expectInt32Equal(
        dartIndices,
        npRef[1].asInt32(),
        reason: 'topk indices vs pure NumPy',
      );

      // Descending-order & gather consistency invariants.
      expect(dartValues, hasLength(10));
      for (var i = 0; i < dartValues.length; i++) {
        final idx = dartIndices[i];
        expect(idx, inInclusiveRange(0, 127));
        expect(dartValues[i], equals(input[idx]));
        if (i > 0) {
          expect(
            dartValues[i - 1],
            greaterThanOrEqualTo(dartValues[i]),
            reason: 'topk values not sorted descending at index $i',
          );
        }
      }
    });

    test(
      'simple_embedding_lookup_op.tflite matches CompiledModel and Interpreter',
      () async {
        final client = oracle;
        if (client == null) {
          markTestSkipped(_skipReason);
          return;
        }

        final modelPath = conformanceModelPath(
          'simple_embedding_lookup_op.tflite',
        );
        final indices = Int32List.fromList([0, 7, 19, 3, 12]);
        final inputTensor = OracleTensor.int32(indices, const [5]);

        final compiled = CompiledModel.fromFile(modelPath, environment: env);
        late final Float32List dartOut;
        try {
          final rawOut = compiled.runBytes([indices]).single;
          dartOut = Uint8List.fromList(rawOut).buffer.asFloat32List();
        } finally {
          compiled.dispose();
        }

        final cmRef = await client.run(modelPath, [
          inputTensor,
        ], backend: 'compiled_model');
        final interpRef = await client.run(modelPath, [
          inputTensor,
        ], backend: 'interpreter');

        expectFloat32Close(
          dartOut,
          cmRef.outputs.single.asFloat32(),
          atol: 0.0,
          rtol: 0.0,
          reason: 'embedding_lookup vs Python CompiledModel',
        );
        expectFloat32Close(
          dartOut,
          interpRef.outputs.single.asFloat32(),
          atol: 0.0,
          rtol: 0.0,
          reason: 'embedding_lookup vs Python Interpreter',
        );
      },
    );

    test(
      'simple_cast_and_add_op.tflite (float32 + int64) matches CompiledModel '
      'and Interpreter',
      () async {
        final client = oracle;
        if (client == null) {
          markTestSkipped(_skipReason);
          return;
        }

        final modelPath = conformanceModelPath('simple_cast_and_add_op.tflite');
        final a = seededFloat32(128, seed: 403, min: -5.0, max: 5.0);
        final b = seededFloat32(128, seed: 404, min: -5.0, max: 5.0);
        final c = Int64List.fromList([17]);

        final compiled = CompiledModel.fromFile(modelPath, environment: env);
        late final Float32List dartOut;
        try {
          final rawOut = compiled.runBytes([a, b, c]).single;
          dartOut = Uint8List.fromList(rawOut).buffer.asFloat32List();
        } finally {
          compiled.dispose();
        }

        final inputs = [
          OracleTensor.float32(a, const [1, 128]),
          OracleTensor.float32(b, const [1, 128]),
          OracleTensor.int64(c, const [1]),
        ];
        final cmRef = await client.run(
          modelPath,
          inputs,
          backend: 'compiled_model',
        );
        final interpRef = await client.run(
          modelPath,
          inputs,
          backend: 'interpreter',
        );

        expectFloat32Close(
          dartOut,
          cmRef.outputs.single.asFloat32(),
          atol: 1e-6,
          rtol: 1e-6,
          reason: 'cast_and_add vs Python CompiledModel',
        );
        expectFloat32Close(
          dartOut,
          interpRef.outputs.single.asFloat32(),
          atol: 1e-6,
          rtol: 1e-6,
          reason: 'cast_and_add vs Python Interpreter',
        );
      },
    );

    test('simple_add3d_cst_int32.tflite matches CompiledModel and Interpreter '
        'bit-exact', () async {
      final client = oracle;
      if (client == null) {
        markTestSkipped(_skipReason);
        return;
      }

      final modelPath = conformanceModelPath('simple_add3d_cst_int32.tflite');
      final input = seededInt32(2 * 1 * 3, seed: 405, min: -50, max: 50);
      final inputTensor = OracleTensor.int32(input, const [2, 1, 3]);

      final compiled = CompiledModel.fromFile(modelPath, environment: env);
      late final Int32List dartOut;
      try {
        final rawOut = compiled.runBytes([input]).single;
        dartOut = Uint8List.fromList(rawOut).buffer.asInt32List();
      } finally {
        compiled.dispose();
      }

      final cmRef = await client.run(modelPath, [
        inputTensor,
      ], backend: 'compiled_model');
      final interpRef = await client.run(modelPath, [
        inputTensor,
      ], backend: 'interpreter');

      expectInt32Equal(
        dartOut,
        cmRef.outputs.single.asInt32(),
        reason: 'add3d_cst_int32 vs Python CompiledModel',
      );
      expectInt32Equal(
        dartOut,
        interpRef.outputs.single.asInt32(),
        reason: 'add3d_cst_int32 vs Python Interpreter',
      );
    });
  });

  group('Multi-subgraph composite & attention projection models', () {
    test('multi_composite.tflite (4-subgraph) matches CompiledModel and '
        'Interpreter', () async {
      final client = oracle;
      if (client == null) {
        markTestSkipped(_skipReason);
        return;
      }

      final modelPath = conformanceModelPath('multi_composite.tflite');
      final a = seededFloat32(4, seed: 501, min: -3.0, max: 3.0);
      final b = seededFloat32(4, seed: 502, min: -3.0, max: 3.0);

      final compiled = CompiledModel.fromFile(modelPath, environment: env);
      late final Float32List dartOut;
      try {
        dartOut = compiled.runFloat32([a, b]).single;
      } finally {
        compiled.dispose();
      }

      final inputs = [
        OracleTensor.float32(a, const [2, 2]),
        OracleTensor.float32(b, const [2, 2]),
      ];
      final cmRef = await client.run(
        modelPath,
        inputs,
        backend: 'compiled_model',
      );
      final interpRef = await client.run(
        modelPath,
        inputs,
        backend: 'interpreter',
      );

      expectFloat32Close(
        dartOut,
        cmRef.outputs.single.asFloat32(),
        atol: 1e-6,
        rtol: 1e-6,
        reason: 'multi_composite vs Python CompiledModel',
      );
      expectFloat32Close(
        dartOut,
        interpRef.outputs.single.asFloat32(),
        atol: 1e-6,
        rtol: 1e-6,
        reason: 'multi_composite vs Python Interpreter',
      );
    });

    test('nested_composite.tflite (3-subgraph) matches CompiledModel and '
        'Interpreter', () async {
      final client = oracle;
      if (client == null) {
        markTestSkipped(_skipReason);
        return;
      }

      final modelPath = conformanceModelPath('nested_composite.tflite');
      final a = seededFloat32(4, seed: 503, min: -3.0, max: 3.0);
      final b = seededFloat32(4, seed: 504, min: -3.0, max: 3.0);

      final compiled = CompiledModel.fromFile(modelPath, environment: env);
      late final Float32List dartOut;
      try {
        dartOut = compiled.runFloat32([a, b]).single;
      } finally {
        compiled.dispose();
      }

      final inputs = [
        OracleTensor.float32(a, const [2, 2]),
        OracleTensor.float32(b, const [2, 2]),
      ];
      final cmRef = await client.run(
        modelPath,
        inputs,
        backend: 'compiled_model',
      );
      final interpRef = await client.run(
        modelPath,
        inputs,
        backend: 'interpreter',
      );

      expectFloat32Close(
        dartOut,
        cmRef.outputs.single.asFloat32(),
        atol: 1e-6,
        rtol: 1e-6,
        reason: 'nested_composite vs Python CompiledModel',
      );
      expectFloat32Close(
        dartOut,
        interpRef.outputs.single.asFloat32(),
        atol: 1e-6,
        rtol: 1e-6,
        reason: 'nested_composite vs Python Interpreter',
      );
    });

    test('k_einsum.tflite matches CompiledModel and Interpreter', () async {
      final client = oracle;
      if (client == null) {
        markTestSkipped(_skipReason);
        return;
      }

      final modelPath = conformanceModelPath('k_einsum.tflite');
      final input = seededFloat32(8 * 100 * 128, seed: 505);
      final inputTensor = OracleTensor.float32(input, const [8, 100, 128]);

      final compiled = CompiledModel.fromFile(modelPath, environment: env);
      late final Float32List dartOut;
      try {
        dartOut = compiled.runFloat32([input]).single;
      } finally {
        compiled.dispose();
      }

      final cmRef = await client.run(modelPath, [
        inputTensor,
      ], backend: 'compiled_model');
      final interpRef = await client.run(modelPath, [
        inputTensor,
      ], backend: 'interpreter');

      expectFloat32Close(
        dartOut,
        cmRef.outputs.single.asFloat32(),
        atol: 1e-5,
        rtol: 1e-5,
        reason: 'k_einsum vs Python CompiledModel',
      );
      expectFloat32Close(
        dartOut,
        interpRef.outputs.single.asFloat32(),
        atol: 1e-4,
        rtol: 1e-4,
        reason: 'k_einsum vs Python Interpreter',
      );
    });

    test('q_einsum.tflite matches CompiledModel and Interpreter', () async {
      final client = oracle;
      if (client == null) {
        markTestSkipped(_skipReason);
        return;
      }

      final modelPath = conformanceModelPath('q_einsum.tflite');
      final input = seededFloat32(8 * 100 * 128, seed: 506);
      final inputTensor = OracleTensor.float32(input, const [8, 100, 128]);

      final compiled = CompiledModel.fromFile(modelPath, environment: env);
      late final Float32List dartOut;
      try {
        dartOut = compiled.runFloat32([input]).single;
      } finally {
        compiled.dispose();
      }

      final cmRef = await client.run(modelPath, [
        inputTensor,
      ], backend: 'compiled_model');
      final interpRef = await client.run(modelPath, [
        inputTensor,
      ], backend: 'interpreter');

      expectFloat32Close(
        dartOut,
        cmRef.outputs.single.asFloat32(),
        atol: 1e-5,
        rtol: 1e-5,
        reason: 'q_einsum vs Python CompiledModel',
      );
      expectFloat32Close(
        dartOut,
        interpRef.outputs.single.asFloat32(),
        atol: 1e-4,
        rtol: 1e-4,
        reason: 'q_einsum vs Python Interpreter',
      );
    });

    test(
      'attn_vec_einsum.tflite matches CompiledModel and Interpreter',
      () async {
        final client = oracle;
        if (client == null) {
          markTestSkipped(_skipReason);
          return;
        }

        final modelPath = conformanceModelPath('attn_vec_einsum.tflite');
        final input = seededFloat32(8 * 100 * 32 * 4, seed: 507);
        final inputTensor = OracleTensor.float32(input, const [8, 100, 32, 4]);

        final compiled = CompiledModel.fromFile(modelPath, environment: env);
        late final Float32List dartOut;
        try {
          dartOut = compiled.runFloat32([input]).single;
        } finally {
          compiled.dispose();
        }

        final cmRef = await client.run(modelPath, [
          inputTensor,
        ], backend: 'compiled_model');
        final interpRef = await client.run(modelPath, [
          inputTensor,
        ], backend: 'interpreter');

        expectFloat32Close(
          dartOut,
          cmRef.outputs.single.asFloat32(),
          atol: 1e-5,
          rtol: 1e-5,
          reason: 'attn_vec_einsum vs Python CompiledModel',
        );
        expectFloat32Close(
          dartOut,
          interpRef.outputs.single.asFloat32(),
          atol: 1e-4,
          rtol: 1e-4,
          reason: 'attn_vec_einsum vs Python Interpreter',
        );
      },
    );
  });
}
