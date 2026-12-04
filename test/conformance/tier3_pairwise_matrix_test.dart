// Copyright (c) 2026, Moritz and litert Dart package contributors.
// Licensed under the Apache License, Version 2.0 (see LICENSE).

@Tags(['tier3'])
library;

import 'dart:io';
import 'dart:isolate';
import 'dart:typed_data';

import 'package:litert/litert.dart';
import 'package:test/test.dart';

import 'helpers/oracle_client.dart';
import 'helpers/tensor_assertions.dart';

const String _skipReason =
    'Python oracle unavailable (set ORACLE_PYTHON to a Python with '
    'ai-edge-litert and numpy)';

/// Converts a [Float32List] to a copied raw byte view for bit-exact checks.
Uint8List _float32Bytes(Float32List data) => Uint8List.fromList(
  Uint8List.view(data.buffer, data.offsetInBytes, data.lengthInBytes),
);

/// Builds sequential position IDs `pos[b, s] = (s + offset) % 100` for
/// `rope.tflite` (`[8, 100]`).
Int32List _ropePositionIds({int offset = 0}) {
  final out = Int32List(8 * 100);
  for (var b = 0; b < 8; b++) {
    for (var s = 0; s < 100; s++) {
      out[b * 100 + s] = (s + offset + b) % 100;
    }
  }
  return out;
}

/// Executes a single-float32-input model using reusable [TensorBuffer]s.
Float32List _runReusableFloat32(CompiledModel compiled, Float32List input) {
  final inBufs = compiled.createInputBuffers();
  final outBufs = compiled.createOutputBuffers();
  try {
    inBufs.single.writeFloat32(input);
    compiled.run(inputs: inBufs, outputs: outBufs);
    return outBufs.single.readFloat32();
  } finally {
    for (final b in inBufs) {
      b.dispose();
    }
    for (final b in outBufs) {
      b.dispose();
    }
  }
}

/// Executes a single-float32-input model via zero-copy `withLockedBytes`.
Float32List _runZeroCopyFloat32(CompiledModel compiled, Float32List input) {
  final inBufs = compiled.createInputBuffers();
  final outBufs = compiled.createOutputBuffers();
  try {
    inBufs.single.withLockedBytes(TensorBufferLockMode.write, (bytes) {
      final view = Float32List.view(
        bytes.buffer,
        bytes.offsetInBytes,
        input.length,
      );
      view.setAll(0, input);
    });
    compiled.run(inputs: inBufs, outputs: outBufs);
    return outBufs.single.withLockedBytes(TensorBufferLockMode.read, (bytes) {
      final count = bytes.lengthInBytes ~/ Float32List.bytesPerElement;
      return Float32List.fromList(
        Float32List.view(bytes.buffer, bytes.offsetInBytes, count),
      );
    });
  } finally {
    for (final b in inBufs) {
      b.dispose();
    }
    for (final b in outBufs) {
      b.dispose();
    }
  }
}

/// Executes `rope.tflite` (`[float32, int32] -> [float32]`) using reusable
/// [TensorBuffer]s.
Float32List _runReusableRope(
  CompiledModel compiled,
  Float32List q,
  Int32List pos,
) {
  final inBufs = compiled.createInputBuffers();
  final outBufs = compiled.createOutputBuffers();
  try {
    inBufs[0].writeFloat32(q);
    inBufs[1].writeInt32(pos);
    compiled.run(inputs: inBufs, outputs: outBufs);
    return outBufs.single.readFloat32();
  } finally {
    for (final b in inBufs) {
      b.dispose();
    }
    for (final b in outBufs) {
      b.dispose();
    }
  }
}

/// Executes `rope.tflite` (`[float32, int32] -> [float32]`) via zero-copy
/// `withLockedBytes`.
Float32List _runZeroCopyRope(
  CompiledModel compiled,
  Float32List q,
  Int32List pos,
) {
  final inBufs = compiled.createInputBuffers();
  final outBufs = compiled.createOutputBuffers();
  try {
    inBufs[0].withLockedBytes(TensorBufferLockMode.write, (bytes) {
      Float32List.view(
        bytes.buffer,
        bytes.offsetInBytes,
        q.length,
      ).setAll(0, q);
    });
    inBufs[1].withLockedBytes(TensorBufferLockMode.write, (bytes) {
      Int32List.view(
        bytes.buffer,
        bytes.offsetInBytes,
        pos.length,
      ).setAll(0, pos);
    });
    compiled.run(inputs: inBufs, outputs: outBufs);
    return outBufs.single.withLockedBytes(TensorBufferLockMode.read, (bytes) {
      final count = bytes.lengthInBytes ~/ Float32List.bytesPerElement;
      return Float32List.fromList(
        Float32List.view(bytes.buffer, bytes.offsetInBytes, count),
      );
    });
  } finally {
    for (final b in inBufs) {
      b.dispose();
    }
    for (final b in outBufs) {
      b.dispose();
    }
  }
}

// ---------------------------------------------------------------------------
// Top-level isolate worker functions for Pair 6 (multi-isolate concurrency)
// ---------------------------------------------------------------------------

List<Float32List> _isolateWorkerCnn(
  String modelPath,
  List<Float32List> inputs,
) {
  final env = Environment.create(
    const EnvironmentOptions(minLoggerSeverity: LiteRtLogSeverity.silent),
  );
  final compiled = CompiledModel.fromFile(modelPath, environment: env);
  final inBufs = compiled.createInputBuffers();
  final outBufs = compiled.createOutputBuffers();
  try {
    final outputs = <Float32List>[];
    for (final x in inputs) {
      inBufs.single.writeFloat32(x);
      compiled.run(inputs: inBufs, outputs: outBufs);
      outputs.add(outBufs.single.readFloat32());
    }
    return outputs;
  } finally {
    for (final b in inBufs) {
      b.dispose();
    }
    for (final b in outBufs) {
      b.dispose();
    }
    compiled.dispose();
    env.dispose();
  }
}

List<Float32List> _isolateWorkerDynamicMlp(
  String modelPath,
  int batchSize,
  List<Float32List> inputs,
) {
  final env = Environment.create(
    const EnvironmentOptions(minLoggerSeverity: LiteRtLogSeverity.silent),
  );
  final compiled = CompiledModel.fromFile(modelPath, environment: env);
  compiled.resizeInputTensor(0, [batchSize, 8]);
  final inBufs = compiled.createInputBuffers();
  final outBufs = compiled.createOutputBuffers();
  try {
    final outputs = <Float32List>[];
    for (final x in inputs) {
      inBufs.single.writeFloat32(x);
      compiled.run(inputs: inBufs, outputs: outBufs);
      outputs.add(outBufs.single.readFloat32());
    }
    return outputs;
  } finally {
    for (final b in inBufs) {
      b.dispose();
    }
    for (final b in outBufs) {
      b.dispose();
    }
    compiled.dispose();
    env.dispose();
  }
}

List<({Float32List affine, Float32List encode, Float32List energy})>
_isolateWorkerMultiSig(
  String modelPath,
  List<({Float32List a, Float32List b, Float32List x})> batches,
) {
  final env = Environment.create(
    const EnvironmentOptions(minLoggerSeverity: LiteRtLogSeverity.silent),
  );
  final compiled = CompiledModel.fromFile(modelPath, environment: env);
  final encIn = compiled.createInputBuffers(signatureKey: 'encode');
  final encOut = compiled.createOutputBuffers(signatureKey: 'encode');
  final energyOut = compiled.createOutputBuffers(signatureKey: 'energy');
  try {
    final results =
        <({Float32List affine, Float32List encode, Float32List energy})>[];
    for (final item in batches) {
      final affineOut = compiled.runFloat32([
        item.a,
        item.b,
      ], signatureKey: 'affine').single;
      encIn.single.writeFloat32(item.x);
      compiled.run(inputs: encIn, outputs: encOut, signatureKey: 'encode');
      final encodeOut = encOut.single.readFloat32();
      compiled.run(inputs: encOut, outputs: energyOut, signatureKey: 'energy');
      final energyVal = energyOut.single.readFloat32();
      results.add((affine: affineOut, encode: encodeOut, energy: energyVal));
    }
    return results;
  } finally {
    for (final b in encIn) {
      b.dispose();
    }
    for (final b in encOut) {
      b.dispose();
    }
    for (final b in energyOut) {
      b.dispose();
    }
    compiled.dispose();
    env.dispose();
  }
}

List<Float32List> _isolateWorkerRope(
  String modelPath,
  List<({Float32List q, Int32List pos})> inputs,
) {
  final env = Environment.create(
    const EnvironmentOptions(minLoggerSeverity: LiteRtLogSeverity.silent),
  );
  final compiled = CompiledModel.fromFile(modelPath, environment: env);
  final inBufs = compiled.createInputBuffers();
  final outBufs = compiled.createOutputBuffers();
  try {
    final outputs = <Float32List>[];
    for (final item in inputs) {
      inBufs[0].writeFloat32(item.q);
      inBufs[1].writeInt32(item.pos);
      compiled.run(inputs: inBufs, outputs: outBufs);
      outputs.add(outBufs.single.readFloat32());
    }
    return outputs;
  } finally {
    for (final b in inBufs) {
      b.dispose();
    }
    for (final b in outBufs) {
      b.dispose();
    }
    compiled.dispose();
    env.dispose();
  }
}

Future<List<Float32List>> _spawnCnnWorker(
  String modelPath,
  List<Float32List> inputs,
) => Isolate.run(() => _isolateWorkerCnn(modelPath, inputs));

Future<List<Float32List>> _spawnDynamicMlpWorker(
  String modelPath,
  int batchSize,
  List<Float32List> inputs,
) => Isolate.run(() => _isolateWorkerDynamicMlp(modelPath, batchSize, inputs));

Future<List<({Float32List affine, Float32List encode, Float32List energy})>>
_spawnMultiSigWorker(
  String modelPath,
  List<({Float32List a, Float32List b, Float32List x})> batches,
) => Isolate.run(() => _isolateWorkerMultiSig(modelPath, batches));

Future<List<Float32List>> _spawnRopeWorker(
  String modelPath,
  List<({Float32List q, Int32List pos})> inputs,
) => Isolate.run(() => _isolateWorkerRope(modelPath, inputs));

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

  group('Pair 1: Loading mode x Execution mode', () {
    test('cnn_classifier.tflite: {fromFile, fromBuffer, fromModel} x '
        '{runFloat32, reusable TensorBuffer, zero-copy withLockedBytes} agree '
        'bit-exact and match oracle', () async {
      final client = oracle;
      if (client == null) {
        markTestSkipped(_skipReason);
        return;
      }

      final modelPath = conformanceModelPath('cnn_classifier.tflite');
      final modelBytes = File(modelPath).readAsBytesSync();
      final input = canonicalCnnPattern(2); // checkerboard
      final inputTensor = OracleTensor.float32(input, const [1, 8, 8, 1]);

      final cmRef = await client.run(modelPath, [
        inputTensor,
      ], backend: 'compiled_model');
      final interpRef = await client.run(modelPath, [
        inputTensor,
      ], backend: 'interpreter');
      final npRef = await client.numpyRef('cnn_classifier', [inputTensor]);
      final cmExpected = cmRef.outputs.single.asFloat32();
      final interpExpected = interpRef.outputs.single.asFloat32();
      final npExpected = npRef.single.asFloat32();

      final outputs = <String, Float32List>{};

      void runAllExecModes(String loadMode, CompiledModel compiled) {
        outputs['$loadMode x runFloat32'] = compiled.runFloat32([input]).single;
        outputs['$loadMode x reusable'] = _runReusableFloat32(compiled, input);
        outputs['$loadMode x withLockedBytes'] = _runZeroCopyFloat32(
          compiled,
          input,
        );
      }

      final fromFileModel = CompiledModel.fromFile(modelPath, environment: env);
      try {
        runAllExecModes('fromFile', fromFileModel);
      } finally {
        fromFileModel.dispose();
      }

      final fromBufferModel = CompiledModel.fromBuffer(
        modelBytes,
        environment: env,
      );
      try {
        runAllExecModes('fromBuffer', fromBufferModel);
      } finally {
        fromBufferModel.dispose();
      }

      final rawModel = Model.fromFile(modelPath, environment: env);
      final fromModelCompiled = CompiledModel.fromModel(
        rawModel,
        environment: env,
      );
      try {
        runAllExecModes('fromModel', fromModelCompiled);
      } finally {
        fromModelCompiled.dispose();
        rawModel.dispose();
      }

      expect(outputs.length, equals(9));
      final baselineBytes = _float32Bytes(outputs['fromFile x runFloat32']!);

      for (final entry in outputs.entries) {
        expect(
          _float32Bytes(entry.value),
          equals(baselineBytes),
          reason: '${entry.key} must be bit-exact with fromFile x runFloat32',
        );
        expectFloat32Close(
          entry.value,
          cmExpected,
          atol: 1e-6,
          rtol: 1e-6,
          reason: '${entry.key} vs Python CompiledModel',
        );
        expectFloat32Close(
          entry.value,
          interpExpected,
          atol: 1e-5,
          rtol: 1e-5,
          reason: '${entry.key} vs Python Interpreter',
        );
        expectFloat32Close(
          entry.value,
          npExpected,
          atol: 1e-5,
          rtol: 1e-5,
          reason: '${entry.key} vs pure NumPy',
        );
      }
    });

    test('rope.tflite: {fromFile, fromBuffer, fromModel} x '
        '{runBytes, reusable TensorBuffer, zero-copy withLockedBytes} agree '
        'bit-exact and match oracle', () async {
      final client = oracle;
      if (client == null) {
        markTestSkipped(_skipReason);
        return;
      }

      final modelPath = conformanceModelPath('rope.tflite');
      final modelBytes = File(modelPath).readAsBytesSync();
      final q = seededFloat32(8 * 100 * 32 * 4, seed: 301, min: -1.0, max: 1.0);
      final pos = _ropePositionIds(offset: 3);
      final inputTensors = [
        OracleTensor.float32(q, const [8, 100, 32, 4]),
        OracleTensor.int32(pos, const [8, 100]),
      ];

      final cmRef = await client.run(
        modelPath,
        inputTensors,
        backend: 'compiled_model',
      );
      final interpRef = await client.run(
        modelPath,
        inputTensors,
        backend: 'interpreter',
      );
      final cmExpected = cmRef.outputs.single.asFloat32();
      final interpExpected = interpRef.outputs.single.asFloat32();

      final outputs = <String, Float32List>{};

      void runAllExecModes(String loadMode, CompiledModel compiled) {
        final rawBytes = compiled.runBytes([q, pos]).single;
        outputs['$loadMode x runBytes'] = Uint8List.fromList(
          rawBytes,
        ).buffer.asFloat32List();
        outputs['$loadMode x reusable'] = _runReusableRope(compiled, q, pos);
        outputs['$loadMode x withLockedBytes'] = _runZeroCopyRope(
          compiled,
          q,
          pos,
        );
      }

      final fromFileModel = CompiledModel.fromFile(modelPath, environment: env);
      try {
        runAllExecModes('fromFile', fromFileModel);
      } finally {
        fromFileModel.dispose();
      }

      final fromBufferModel = CompiledModel.fromBuffer(
        modelBytes,
        environment: env,
      );
      try {
        runAllExecModes('fromBuffer', fromBufferModel);
      } finally {
        fromBufferModel.dispose();
      }

      final rawModel = Model.fromBuffer(modelBytes, environment: env);
      final fromModelCompiled = CompiledModel.fromModel(
        rawModel,
        environment: env,
      );
      try {
        runAllExecModes('fromModel', fromModelCompiled);
      } finally {
        fromModelCompiled.dispose();
        rawModel.dispose();
      }

      expect(outputs.length, equals(9));
      final baselineBytes = _float32Bytes(outputs['fromFile x runBytes']!);

      for (final entry in outputs.entries) {
        expect(
          _float32Bytes(entry.value),
          equals(baselineBytes),
          reason: '${entry.key} must be bit-exact with fromFile x runBytes',
        );
        expectFloat32Close(
          entry.value,
          cmExpected,
          atol: 1e-6,
          rtol: 1e-6,
          reason: '${entry.key} vs Python CompiledModel',
        );
        expectFloat32Close(
          entry.value,
          interpExpected,
          atol: 1e-5,
          rtol: 1e-5,
          reason: '${entry.key} vs Python Interpreter',
        );
      }
    });
  });

  group('Pair 2: CPU options (numThreads x CpuKernelMode)', () {
    const threadCounts = <int>[1, 2, 4];
    const kernelModes = <CpuKernelMode>[
      CpuKernelMode.delegate,
      CpuKernelMode.builtin,
      CpuKernelMode.reference,
    ];

    test(
      'cnn_classifier.tflite: numThreads {1, 2, 4} x kernelMode '
      '{delegate, builtin, reference} matches Python CompiledModel & NumPy',
      () async {
        final client = oracle;
        if (client == null) {
          markTestSkipped(_skipReason);
          return;
        }

        final modelPath = conformanceModelPath('cnn_classifier.tflite');
        final input = seededFloat32(8 * 8, seed: 302, min: 0.0, max: 1.0);
        final inputTensor = OracleTensor.float32(input, const [1, 8, 8, 1]);
        final npExpected = (await client.numpyRef('cnn_classifier', [
          inputTensor,
        ])).single.asFloat32();

        for (final threads in threadCounts) {
          for (final mode in kernelModes) {
            final label = 'cnn_classifier(threads=$threads, mode=${mode.name})';
            final compiled = CompiledModel.fromFile(
              modelPath,
              environment: env,
              options: CompiledModelOptions(
                accelerators: const {Accelerator.cpu},
                cpuOptions: CpuOptions(numThreads: threads, kernelMode: mode),
              ),
            );
            late final Float32List dartOut;
            try {
              dartOut = compiled.runFloat32([input]).single;
            } finally {
              compiled.dispose();
            }

            final cmRef = await client.run(
              modelPath,
              [inputTensor],
              backend: 'compiled_model',
              numThreads: threads,
              kernelMode: mode.tomlValue,
            );
            expectFloat32Close(
              dartOut,
              cmRef.outputs.single.asFloat32(),
              atol: 1e-6,
              rtol: 1e-6,
              reason: '$label vs Python CompiledModel',
            );
            expectFloat32Close(
              dartOut,
              npExpected,
              atol: 1e-5,
              rtol: 1e-5,
              reason: '$label vs pure NumPy',
            );
            expectProbabilityDistribution(dartOut, tol: 1e-5, reason: label);
          }
        }
      },
    );

    test(
      'dynamic_mlp.tflite: numThreads {1, 2, 4} x kernelMode '
      '{delegate, builtin, reference} matches Python CompiledModel & NumPy',
      () async {
        final client = oracle;
        if (client == null) {
          markTestSkipped(_skipReason);
          return;
        }

        final modelPath = conformanceModelPath('dynamic_mlp.tflite');
        const batch = 4;
        final input = seededFloat32(batch * 8, seed: 303, min: -1.5, max: 1.5);
        final inputTensor = OracleTensor.float32(input, const [batch, 8]);
        final npExpected = (await client.numpyRef('dynamic_mlp', [
          inputTensor,
        ])).single.asFloat32();

        for (final threads in threadCounts) {
          for (final mode in kernelModes) {
            final label = 'dynamic_mlp(threads=$threads, mode=${mode.name})';
            final compiled = CompiledModel.fromFile(
              modelPath,
              environment: env,
              options: CompiledModelOptions(
                accelerators: const {Accelerator.cpu},
                cpuOptions: CpuOptions(numThreads: threads, kernelMode: mode),
              ),
            );
            late final Float32List dartOut;
            try {
              compiled.resizeInputTensor(0, const [batch, 8]);
              dartOut = compiled.runFloat32([input]).single;
            } finally {
              compiled.dispose();
            }

            final cmRef = await client.run(
              modelPath,
              [inputTensor],
              backend: 'compiled_model',
              resizeInputs: const {
                0: [batch, 8],
              },
              numThreads: threads,
              kernelMode: mode.tomlValue,
            );
            expectFloat32Close(
              dartOut,
              cmRef.outputs.single.asFloat32(),
              atol: 1e-6,
              rtol: 1e-6,
              reason: '$label vs Python CompiledModel',
            );
            expectFloat32Close(
              dartOut,
              npExpected,
              atol: 1e-5,
              rtol: 1e-5,
              reason: '$label vs pure NumPy',
            );
          }
        }
      },
    );

    test(
      'q_einsum.tflite: numThreads {1, 2, 4} x kernelMode '
      '{delegate, builtin, reference} matches Python CompiledModel & Interpreter',
      () async {
        final client = oracle;
        if (client == null) {
          markTestSkipped(_skipReason);
          return;
        }

        final modelPath = conformanceModelPath('q_einsum.tflite');
        final input = seededFloat32(
          8 * 100 * 128,
          seed: 304,
          min: -0.5,
          max: 0.5,
        );
        final inputTensor = OracleTensor.float32(input, const [8, 100, 128]);
        final interpExpected = (await client.run(modelPath, [
          inputTensor,
        ], backend: 'interpreter')).outputs.single.asFloat32();

        for (final threads in threadCounts) {
          for (final mode in kernelModes) {
            final label = 'q_einsum(threads=$threads, mode=${mode.name})';
            final compiled = CompiledModel.fromFile(
              modelPath,
              environment: env,
              options: CompiledModelOptions(
                accelerators: const {Accelerator.cpu},
                cpuOptions: CpuOptions(numThreads: threads, kernelMode: mode),
              ),
            );
            late final Float32List dartOut;
            try {
              dartOut = compiled.runFloat32([input]).single;
            } finally {
              compiled.dispose();
            }

            final cmRef = await client.run(
              modelPath,
              [inputTensor],
              backend: 'compiled_model',
              numThreads: threads,
              kernelMode: mode.tomlValue,
            );
            expectFloat32Close(
              dartOut,
              cmRef.outputs.single.asFloat32(),
              atol: 1e-5,
              rtol: 1e-5,
              reason: '$label vs Python CompiledModel',
            );
            expectFloat32Close(
              dartOut,
              interpExpected,
              atol: 1e-4,
              rtol: 1e-4,
              reason: '$label vs Python Interpreter',
            );
          }
        }
      },
    );
  });

  group(
    'Pair 3: Dynamic shape resizing x Non-monotonic transitions x Buffer reuse',
    () {
      test(
        'dynamic_mlp.tflite: non-monotonic batch 1 -> 7 -> 2 -> 16 -> 5 -> 1 '
        'with layout checks and 2x buffer reuse per shape',
        () async {
          final client = oracle;
          if (client == null) {
            markTestSkipped(_skipReason);
            return;
          }

          final modelPath = conformanceModelPath('dynamic_mlp.tflite');
          const batches = <int>[1, 7, 2, 16, 5, 1];
          final compiled = CompiledModel.fromFile(modelPath, environment: env);
          try {
            for (var step = 0; step < batches.length; step++) {
              final batch = batches[step];
              final inShape = <int>[batch, 8];
              final outShape = <int>[batch, 4];

              compiled.resizeInputTensor(0, inShape);
              expect(
                compiled.inputTensorLayout(0).dimensions,
                equals(inShape),
                reason: 'step $step inputTensorLayout mismatch',
              );
              expect(
                compiled.outputTensorLayouts().single.dimensions,
                equals(outShape),
                reason: 'step $step outputTensorLayouts mismatch',
              );

              final inBufs = compiled.createInputBuffers();
              final outBufs = compiled.createOutputBuffers();
              try {
                expect(
                  inBufs.single.tensorType.layout.dimensions,
                  equals(inShape),
                );
                expect(
                  outBufs.single.tensorType.layout.dimensions,
                  equals(outShape),
                );

                // Run inference twice on the exact same resized buffers.
                for (var pass = 0; pass < 2; pass++) {
                  final input = seededFloat32(
                    batch * 8,
                    seed: 310 + step * 10 + pass,
                    min: -2.0,
                    max: 2.0,
                  );
                  inBufs.single.writeFloat32(input);
                  compiled.run(inputs: inBufs, outputs: outBufs);
                  final dartOut = outBufs.single.readFloat32();

                  final inputTensor = OracleTensor.float32(input, inShape);
                  final cmRef = await client.run(
                    modelPath,
                    [inputTensor],
                    backend: 'compiled_model',
                    resizeInputs: {0: inShape},
                  );
                  final interpRef = await client.run(
                    modelPath,
                    [inputTensor],
                    backend: 'interpreter',
                    resizeInputs: {0: inShape},
                  );
                  final npRef = await client.numpyRef('dynamic_mlp', [
                    inputTensor,
                  ]);

                  final tag = 'dynamic_mlp step=$step batch=$batch pass=$pass';
                  expectFloat32Close(
                    dartOut,
                    cmRef.outputs.single.asFloat32(),
                    atol: 1e-6,
                    rtol: 1e-6,
                    reason: '$tag vs Python CompiledModel',
                  );
                  expectFloat32Close(
                    dartOut,
                    interpRef.outputs.single.asFloat32(),
                    atol: 1e-5,
                    rtol: 1e-5,
                    reason: '$tag vs Python Interpreter',
                  );
                  expectFloat32Close(
                    dartOut,
                    npRef.single.asFloat32(),
                    atol: 1e-5,
                    rtol: 1e-5,
                    reason: '$tag vs pure NumPy',
                  );

                  for (var row = 0; row < batch; row++) {
                    expectProbabilityDistribution(
                      Float32List.sublistView(dartOut, row * 4, (row + 1) * 4),
                      tol: 1e-5,
                      reason: '$tag row $row',
                    );
                  }
                }
              } finally {
                for (final b in inBufs) {
                  b.dispose();
                }
                for (final b in outBufs) {
                  b.dispose();
                }
              }
            }
          } finally {
            compiled.dispose();
          }
        },
      );

      test(
        'dynamic_add_model.tflite: non-monotonic [1,2,3] -> [6,2,3] -> [3,2,3] '
        'with layout checks and 2x buffer reuse per shape',
        () async {
          final client = oracle;
          if (client == null) {
            markTestSkipped(_skipReason);
            return;
          }

          final modelPath = testdataModelPath('dynamic_add_model.tflite');
          const shapes = <List<int>>[
            [1, 2, 3],
            [6, 2, 3],
            [3, 2, 3],
          ];
          final compiled = CompiledModel.fromFile(modelPath, environment: env);
          try {
            for (var step = 0; step < shapes.length; step++) {
              final shape = shapes[step];
              final elemCount = shape[0] * shape[1] * shape[2];

              compiled.resizeInputTensor(0, shape);
              compiled.resizeInputTensor(1, shape);

              expect(
                compiled.inputTensorLayout(0).dimensions,
                equals(shape),
                reason: 'step $step input[0] layout mismatch',
              );
              expect(
                compiled.inputTensorLayout(1).dimensions,
                equals(shape),
                reason: 'step $step input[1] layout mismatch',
              );
              expect(
                compiled.outputTensorLayouts().single.dimensions,
                equals(shape),
                reason: 'step $step output layout mismatch',
              );

              final inBufs = compiled.createInputBuffers();
              final outBufs = compiled.createOutputBuffers();
              try {
                for (var pass = 0; pass < 2; pass++) {
                  final a = seededFloat32(
                    elemCount,
                    seed: 350 + step * 10 + pass * 2,
                    min: -10.0,
                    max: 10.0,
                  );
                  final b = seededFloat32(
                    elemCount,
                    seed: 351 + step * 10 + pass * 2,
                    min: -10.0,
                    max: 10.0,
                  );
                  inBufs[0].writeFloat32(a);
                  inBufs[1].writeFloat32(b);
                  compiled.run(inputs: inBufs, outputs: outBufs);
                  final dartOut = outBufs.single.readFloat32();

                  final analytical = Float32List(elemCount);
                  for (var i = 0; i < elemCount; i++) {
                    analytical[i] = a[i] + b[i];
                  }

                  final inputTensors = [
                    OracleTensor.float32(a, shape),
                    OracleTensor.float32(b, shape),
                  ];
                  final resizeMap = <int, List<int>>{0: shape, 1: shape};
                  final cmRef = await client.run(
                    modelPath,
                    inputTensors,
                    backend: 'compiled_model',
                    resizeInputs: resizeMap,
                  );
                  final interpRef = await client.run(
                    modelPath,
                    inputTensors,
                    backend: 'interpreter',
                    resizeInputs: resizeMap,
                  );

                  final tag = 'dynamic_add shape=$shape pass=$pass';
                  expectFloat32Close(
                    dartOut,
                    analytical,
                    atol: 1e-6,
                    rtol: 1e-6,
                    reason: '$tag vs analytical a + b',
                  );
                  expectFloat32Close(
                    dartOut,
                    cmRef.outputs.single.asFloat32(),
                    atol: 1e-6,
                    rtol: 1e-6,
                    reason: '$tag vs Python CompiledModel',
                  );
                  expectFloat32Close(
                    dartOut,
                    interpRef.outputs.single.asFloat32(),
                    atol: 1e-5,
                    rtol: 1e-5,
                    reason: '$tag vs Python Interpreter',
                  );
                }
              } finally {
                for (final buf in inBufs) {
                  buf.dispose();
                }
                for (final buf in outBufs) {
                  buf.dispose();
                }
              }
            }
          } finally {
            compiled.dispose();
          }
        },
      );
    },
  );

  group('Pair 4: Multi-signature switching x Named vs Indexed x Buffer chaining', () {
    test('multi_signature_affine.tflite: interleave encode/affine/energy by key '
        'and index with zero-copy TensorBuffer chaining', () async {
      final client = oracle;
      if (client == null) {
        markTestSkipped(_skipReason);
        return;
      }

      final modelPath = conformanceModelPath('multi_signature_affine.tflite');
      final compiled = CompiledModel.fromFile(modelPath, environment: env);
      try {
        final encodeIdx = compiled.signature('encode').index;
        final affineIdx = compiled.signature('affine').index;
        final energyIdx = compiled.signature('energy').index;
        expect(encodeIdx, equals(0));
        expect(affineIdx, equals(1));
        expect(energyIdx, equals(2));

        final x1 = seededFloat32(2 * 4, seed: 401, min: -2.0, max: 2.0);
        final a1 = seededFloat32(2 * 4, seed: 402, min: -2.0, max: 2.0);
        final b1 = seededFloat32(2 * 4, seed: 403, min: -2.0, max: 2.0);
        final x2 = seededFloat32(2 * 4, seed: 404, min: -2.0, max: 2.0);
        final a2 = seededFloat32(2 * 4, seed: 405, min: -2.0, max: 2.0);
        final b2 = seededFloat32(2 * 4, seed: 406, min: -2.0, max: 2.0);

        // Buffers for zero-copy encode -> energy chaining.
        final encInBufs = compiled.createInputBuffers(signatureKey: 'encode');
        final sharedEmbeddingBuf = compiled.createOutputBuffer(
          0,
          signatureKey: 'encode',
        );
        final energyOutBufs = compiled.createOutputBuffers(
          signatureIndex: energyIdx,
        );

        try {
          // 1. encode by key -> writes into sharedEmbeddingBuf
          encInBufs.single.writeFloat32(x1);
          compiled.run(
            inputs: encInBufs,
            outputs: [sharedEmbeddingBuf],
            signatureKey: 'encode',
          );
          final enc1Out = sharedEmbeddingBuf.readFloat32();

          // 2. Interleave affine by index
          final aff1Out = compiled.runFloat32([
            a1,
            b1,
          ], signatureIndex: affineIdx).single;

          // 3. Zero-copy chain: pass sharedEmbeddingBuf directly into energy by key!
          compiled.run(
            inputs: [sharedEmbeddingBuf],
            outputs: energyOutBufs,
            signatureKey: 'energy',
          );
          final energy1Out = energyOutBufs.single.readFloat32();

          // 4. Interleave affine by key
          final aff2Out = compiled.runFloat32([
            a2,
            b2,
          ], signatureKey: 'affine').single;

          // 5. encode by index -> overwrites sharedEmbeddingBuf
          encInBufs.single.writeFloat32(x2);
          compiled.run(
            inputs: encInBufs,
            outputs: [sharedEmbeddingBuf],
            signatureIndex: encodeIdx,
          );
          final enc2Out = sharedEmbeddingBuf.readFloat32();

          // 6. Zero-copy chain: pass sharedEmbeddingBuf directly into energy by index!
          compiled.run(
            inputs: [sharedEmbeddingBuf],
            outputs: energyOutBufs,
            signatureIndex: energyIdx,
          );
          final energy2Out = energyOutBufs.single.readFloat32();

          // Verify every single output against CompiledModel, Interpreter, and NumPy.
          Future<void> verifySig({
            required String sigKey,
            required int sigIdx,
            required List<OracleTensor> inputs,
            required Float32List actual,
            required String label,
          }) async {
            final cmByKey = await client.run(
              modelPath,
              inputs,
              backend: 'compiled_model',
              signatureKey: sigKey,
            );
            final cmByIdx = await client.run(
              modelPath,
              inputs,
              backend: 'compiled_model',
              signatureIndex: sigIdx,
            );
            final interpRef = await client.run(
              modelPath,
              inputs,
              backend: 'interpreter',
              signatureKey: sigKey,
            );
            final npRef = await client.numpyRef(
              'multi_signature_affine',
              inputs,
              params: {'signature': sigKey},
            );

            expectFloat32Close(
              actual,
              cmByKey.outputs.single.asFloat32(),
              atol: 1e-6,
              rtol: 1e-6,
              reason: '$label vs Python CompiledModel (by key)',
            );
            expectFloat32Close(
              actual,
              cmByIdx.outputs.single.asFloat32(),
              atol: 1e-6,
              rtol: 1e-6,
              reason: '$label vs Python CompiledModel (by index)',
            );
            expectFloat32Close(
              actual,
              interpRef.outputs.single.asFloat32(),
              atol: 1e-5,
              rtol: 1e-5,
              reason: '$label vs Python Interpreter',
            );
            expectFloat32Close(
              actual,
              npRef.single.asFloat32(),
              atol: 1e-5,
              rtol: 1e-5,
              reason: '$label vs pure NumPy',
            );
          }

          await verifySig(
            sigKey: 'encode',
            sigIdx: encodeIdx,
            inputs: [
              OracleTensor.float32(x1, const [2, 4]),
            ],
            actual: enc1Out,
            label: 'encode#1 (by key)',
          );
          await verifySig(
            sigKey: 'affine',
            sigIdx: affineIdx,
            inputs: [
              OracleTensor.float32(a1, const [2, 4]),
              OracleTensor.float32(b1, const [2, 4]),
            ],
            actual: aff1Out,
            label: 'affine#1 (by index)',
          );
          await verifySig(
            sigKey: 'energy',
            sigIdx: energyIdx,
            inputs: [
              OracleTensor.float32(enc1Out, const [2, 6]),
            ],
            actual: energy1Out,
            label: 'energy#1 (zero-copy chained, by key)',
          );
          await verifySig(
            sigKey: 'affine',
            sigIdx: affineIdx,
            inputs: [
              OracleTensor.float32(a2, const [2, 4]),
              OracleTensor.float32(b2, const [2, 4]),
            ],
            actual: aff2Out,
            label: 'affine#2 (by key)',
          );
          await verifySig(
            sigKey: 'encode',
            sigIdx: encodeIdx,
            inputs: [
              OracleTensor.float32(x2, const [2, 4]),
            ],
            actual: enc2Out,
            label: 'encode#2 (by index)',
          );
          await verifySig(
            sigKey: 'energy',
            sigIdx: energyIdx,
            inputs: [
              OracleTensor.float32(enc2Out, const [2, 6]),
            ],
            actual: energy2Out,
            label: 'energy#2 (zero-copy chained, by index)',
          );
        } finally {
          for (final b in encInBufs) {
            b.dispose();
          }
          sharedEmbeddingBuf.dispose();
          for (final b in energyOutBufs) {
            b.dispose();
          }
        }
      } finally {
        compiled.dispose();
      }
    });
  });

  group(
    'Pair 5: Shared Environment x Multiple models x Custom EnvironmentOptions',
    () {
      test(
        'shares one Environment(minLoggerSeverity: error) across 4 concurrent '
        'models, disposes in arbitrary order, then runs a 5th model (rope)',
        () async {
          final client = oracle;
          if (client == null) {
            markTestSkipped(_skipReason);
            return;
          }

          final sharedEnv = Environment.create(
            const EnvironmentOptions(
              minLoggerSeverity: LiteRtLogSeverity.error,
            ),
          );

          final cnnPath = conformanceModelPath('cnn_classifier.tflite');
          final mlpPath = conformanceModelPath('dynamic_mlp.tflite');
          final multiSigPath = conformanceModelPath(
            'multi_signature_affine.tflite',
          );
          final quantPath = conformanceModelPath('quantized_int8_mlp.tflite');
          final ropePath = conformanceModelPath('rope.tflite');

          CompiledModel? cnn;
          CompiledModel? mlp;
          CompiledModel? multiSig;
          CompiledModel? quant;
          CompiledModel? rope;

          try {
            cnn = CompiledModel.fromFile(cnnPath, environment: sharedEnv);
            mlp = CompiledModel.fromFile(mlpPath, environment: sharedEnv);
            multiSig = CompiledModel.fromFile(
              multiSigPath,
              environment: sharedEnv,
            );
            quant = CompiledModel.fromFile(quantPath, environment: sharedEnv);

            // Inputs for all 4 simultaneously open models.
            final cnnIn = canonicalCnnPattern(1);
            final mlpIn = seededFloat32(3 * 8, seed: 501, min: -1.0, max: 1.0);
            final encIn = seededFloat32(2 * 4, seed: 502, min: -1.5, max: 1.5);
            final quantIn = seededInt8(8, seed: 503, min: -60, max: 60);

            mlp.resizeInputTensor(0, const [3, 8]);

            // Interleaved execution round 1 & round 2.
            final cnnOut1 = cnn.runFloat32([cnnIn]).single;
            final mlpOut1 = mlp.runFloat32([mlpIn]).single;
            final encOut1 = multiSig.runFloat32([
              encIn,
            ], signatureKey: 'encode').single;
            final quantOut1 = Int8List.fromList(
              quant.runBytes([quantIn]).single.buffer.asInt8List(),
            );

            // Dispose models in arbitrary non-LIFO order while continuing to run
            // the remaining open models.
            mlp.dispose();
            mlp = null;
            expect(sharedEnv.isDisposed, isFalse);

            final cnnOut2 = cnn.runFloat32([cnnIn]).single;
            expect(_float32Bytes(cnnOut2), equals(_float32Bytes(cnnOut1)));

            quant.dispose();
            quant = null;

            final encOut2 = multiSig.runFloat32([
              encIn,
            ], signatureKey: 'encode').single;
            expect(_float32Bytes(encOut2), equals(_float32Bytes(encOut1)));

            cnn.dispose();
            cnn = null;
            multiSig.dispose();
            multiSig = null;

            // Shared Environment must still be alive and usable for a 5th model.
            expect(sharedEnv.isDisposed, isFalse);
            rope = CompiledModel.fromFile(ropePath, environment: sharedEnv);
            final ropeQ = seededFloat32(
              8 * 100 * 32 * 4,
              seed: 504,
              min: -1.0,
              max: 1.0,
            );
            final ropePos = _ropePositionIds(offset: 7);
            final ropeOut = _runReusableRope(rope, ropeQ, ropePos);

            // Verify all 5 models against the Python oracle.
            final cnnRef = await client.run(cnnPath, [
              OracleTensor.float32(cnnIn, const [1, 8, 8, 1]),
            ], backend: 'compiled_model');
            final mlpRef = await client.run(
              mlpPath,
              [
                OracleTensor.float32(mlpIn, const [3, 8]),
              ],
              backend: 'compiled_model',
              resizeInputs: const {
                0: [3, 8],
              },
            );
            final encRef = await client.run(
              multiSigPath,
              [
                OracleTensor.float32(encIn, const [2, 4]),
              ],
              backend: 'compiled_model',
              signatureKey: 'encode',
            );
            final quantRef = await client.run(quantPath, [
              OracleTensor.int8(quantIn, const [1, 8]),
            ], backend: 'compiled_model');
            final ropeRef = await client.run(ropePath, [
              OracleTensor.float32(ropeQ, const [8, 100, 32, 4]),
              OracleTensor.int32(ropePos, const [8, 100]),
            ], backend: 'compiled_model');

            expectFloat32Close(
              cnnOut1,
              cnnRef.outputs.single.asFloat32(),
              atol: 1e-6,
              rtol: 1e-6,
              reason: 'shared env cnn_classifier',
            );
            expectFloat32Close(
              mlpOut1,
              mlpRef.outputs.single.asFloat32(),
              atol: 1e-6,
              rtol: 1e-6,
              reason: 'shared env dynamic_mlp',
            );
            expectFloat32Close(
              encOut1,
              encRef.outputs.single.asFloat32(),
              atol: 1e-6,
              rtol: 1e-6,
              reason: 'shared env multi_signature_affine',
            );
            expectInt8Equal(
              quantOut1,
              quantRef.outputs.single.asInt8(),
              reason: 'shared env quantized_int8_mlp',
            );
            expectFloat32Close(
              ropeOut,
              ropeRef.outputs.single.asFloat32(),
              atol: 1e-6,
              rtol: 1e-6,
              reason: 'shared env 5th model rope',
            );
          } finally {
            rope?.dispose();
            cnn?.dispose();
            mlp?.dispose();
            multiSig?.dispose();
            quant?.dispose();
            sharedEnv.dispose();
          }
        },
      );
    },
  );

  group('Pair 6: Multi-isolate concurrency', () {
    test(
      '4 concurrent Isolate.run workers (cnn, dynamic_mlp[8], multi_sig, rope) '
      'x 3 iterations each match Python oracle',
      () async {
        final client = oracle;
        if (client == null) {
          markTestSkipped(_skipReason);
          return;
        }

        final cnnPath = conformanceModelPath('cnn_classifier.tflite');
        final mlpPath = conformanceModelPath('dynamic_mlp.tflite');
        final multiSigPath = conformanceModelPath(
          'multi_signature_affine.tflite',
        );
        final ropePath = conformanceModelPath('rope.tflite');

        const iterations = 3;
        final cnnInputs = List<Float32List>.generate(
          iterations,
          canonicalCnnPattern,
        );
        final mlpInputs = List<Float32List>.generate(
          iterations,
          (i) => seededFloat32(8 * 8, seed: 610 + i, min: -1.5, max: 1.5),
        );
        final multiSigInputs =
            List<({Float32List a, Float32List b, Float32List x})>.generate(
              iterations,
              (i) => (
                a: seededFloat32(2 * 4, seed: 620 + i * 3, min: -2.0, max: 2.0),
                b: seededFloat32(2 * 4, seed: 621 + i * 3, min: -2.0, max: 2.0),
                x: seededFloat32(2 * 4, seed: 622 + i * 3, min: -2.0, max: 2.0),
              ),
            );
        final ropeInputs = List<({Float32List q, Int32List pos})>.generate(
          iterations,
          (i) => (
            q: seededFloat32(
              8 * 100 * 32 * 4,
              seed: 630 + i,
              min: -1.0,
              max: 1.0,
            ),
            pos: _ropePositionIds(offset: i * 11),
          ),
        );

        // Launch all 4 isolates concurrently via top-level helpers so no
        // non-sendable enclosing scope variables (env, oracle) are captured.
        final cnnFuture = _spawnCnnWorker(cnnPath, cnnInputs);
        final mlpFuture = _spawnDynamicMlpWorker(mlpPath, 8, mlpInputs);
        final multiSigFuture = _spawnMultiSigWorker(
          multiSigPath,
          multiSigInputs,
        );
        final ropeFuture = _spawnRopeWorker(ropePath, ropeInputs);

        final cnnResults = await cnnFuture;
        final mlpResults = await mlpFuture;
        final multiSigResults = await multiSigFuture;
        final ropeResults = await ropeFuture;

        expect(cnnResults.length, equals(iterations));
        expect(mlpResults.length, equals(iterations));
        expect(multiSigResults.length, equals(iterations));
        expect(ropeResults.length, equals(iterations));

        for (var i = 0; i < iterations; i++) {
          final cnnRef = await client.run(cnnPath, [
            OracleTensor.float32(cnnInputs[i], const [1, 8, 8, 1]),
          ], backend: 'compiled_model');
          expectFloat32Close(
            cnnResults[i],
            cnnRef.outputs.single.asFloat32(),
            atol: 1e-6,
            rtol: 1e-6,
            reason: 'isolate cnn iteration $i',
          );

          final mlpRef = await client.run(
            mlpPath,
            [
              OracleTensor.float32(mlpInputs[i], const [8, 8]),
            ],
            backend: 'compiled_model',
            resizeInputs: const {
              0: [8, 8],
            },
          );
          expectFloat32Close(
            mlpResults[i],
            mlpRef.outputs.single.asFloat32(),
            atol: 1e-6,
            rtol: 1e-6,
            reason: 'isolate dynamic_mlp iteration $i',
          );

          final affRef = await client.run(
            multiSigPath,
            [
              OracleTensor.float32(multiSigInputs[i].a, const [2, 4]),
              OracleTensor.float32(multiSigInputs[i].b, const [2, 4]),
            ],
            backend: 'compiled_model',
            signatureKey: 'affine',
          );
          final encRef = await client.run(
            multiSigPath,
            [
              OracleTensor.float32(multiSigInputs[i].x, const [2, 4]),
            ],
            backend: 'compiled_model',
            signatureKey: 'encode',
          );
          final energyRef = await client.run(
            multiSigPath,
            [
              OracleTensor.float32(multiSigResults[i].encode, const [2, 6]),
            ],
            backend: 'compiled_model',
            signatureKey: 'energy',
          );
          expectFloat32Close(
            multiSigResults[i].affine,
            affRef.outputs.single.asFloat32(),
            atol: 1e-6,
            rtol: 1e-6,
            reason: 'isolate multi_sig affine iteration $i',
          );
          expectFloat32Close(
            multiSigResults[i].encode,
            encRef.outputs.single.asFloat32(),
            atol: 1e-6,
            rtol: 1e-6,
            reason: 'isolate multi_sig encode iteration $i',
          );
          expectFloat32Close(
            multiSigResults[i].energy,
            energyRef.outputs.single.asFloat32(),
            atol: 1e-6,
            rtol: 1e-6,
            reason: 'isolate multi_sig energy iteration $i',
          );

          final ropeRef = await client.run(ropePath, [
            OracleTensor.float32(ropeInputs[i].q, const [8, 100, 32, 4]),
            OracleTensor.int32(ropeInputs[i].pos, const [8, 100]),
          ], backend: 'compiled_model');
          expectFloat32Close(
            ropeResults[i],
            ropeRef.outputs.single.asFloat32(),
            atol: 1e-6,
            rtol: 1e-6,
            reason: 'isolate rope iteration $i',
          );
        }
      },
    );
  });
}
