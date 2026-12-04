// Copyright (c) 2026, Moritz and litert Dart package contributors.
// Licensed under the Apache License, Version 2.0 (see LICENSE).

@Tags(['tier2'])
library;

import 'dart:ffi' as ffi;
import 'dart:typed_data';

import 'package:ffi/ffi.dart';
import 'package:litert/ffi.dart' as raw_ffi;
import 'package:litert/litert.dart';
import 'package:test/test.dart';

import 'helpers/oracle_client.dart';
import 'helpers/tensor_assertions.dart';

const String _skipReason =
    'Python oracle unavailable (set ORACLE_PYTHON to a Python with '
    'ai-edge-litert and numpy)';

String _elementTypeToOracleDtype(ElementType type) => switch (type) {
  ElementType.float32 => 'float32',
  ElementType.float64 => 'float64',
  ElementType.float16 => 'float16',
  ElementType.int8 => 'int8',
  ElementType.uint8 => 'uint8',
  ElementType.int16 => 'int16',
  ElementType.uint16 => 'uint16',
  ElementType.int32 => 'int32',
  ElementType.uint32 => 'uint32',
  ElementType.int64 => 'int64',
  ElementType.uint64 => 'uint64',
  ElementType.boolValue => 'bool',
  _ => type.name,
};

void _expectTensorMetadataParity(
  TensorInfo dartTensor,
  OracleTensorDetails oracleTensor, {
  required String context,
}) {
  expect(
    dartTensor.name,
    equals(oracleTensor.name),
    reason: '$context tensor name mismatch',
  );
  final dartType = dartTensor.type;
  expect(dartType, isNotNull, reason: '$context expected ranked tensor type');
  expect(
    _elementTypeToOracleDtype(dartType!.elementType),
    equals(oracleTensor.dtype),
    reason: '$context dtype mismatch',
  );
  expect(
    dartType.layout.dimensions,
    equals(oracleTensor.shapeSignature),
    reason: '$context shape signature mismatch',
  );

  final oracleQuant = oracleTensor.quantization;
  if (oracleQuant == null) {
    expect(
      dartTensor.quantizationType,
      equals(QuantizationType.none),
      reason: '$context expected unquantized tensor',
    );
    expect(dartTensor.perTensorQuantization, isNull);
    expect(dartTensor.perChannelQuantization, isNull);
  } else if (oracleQuant.scales.length == 1 &&
      oracleQuant.zeroPoints.length == 1) {
    expect(
      dartTensor.quantizationType,
      equals(QuantizationType.perTensor),
      reason: '$context expected per-tensor quantization',
    );
    final pt = dartTensor.perTensorQuantization;
    expect(pt, isNotNull, reason: '$context missing PerTensorQuantization');
    expect(
      pt!.scale,
      closeTo(oracleQuant.scale!, 1e-7),
      reason: '$context per-tensor scale mismatch',
    );
    expect(
      pt.zeroPoint,
      equals(oracleQuant.zeroPoint!),
      reason: '$context per-tensor zeroPoint mismatch',
    );
  } else {
    expect(
      dartTensor.quantizationType,
      equals(QuantizationType.perChannel),
      reason: '$context expected per-channel quantization',
    );
    final pc = dartTensor.perChannelQuantization;
    expect(pc, isNotNull, reason: '$context missing PerChannelQuantization');
    expect(pc!.quantizedDimension, equals(oracleQuant.quantizedDimension));
    expect(pc.scales.length, equals(oracleQuant.scales.length));
    expect(pc.zeroPoints, equals(oracleQuant.zeroPoints));
  }
}

/// Executes a model via raw C FFI bindings (`package:litert/ffi.dart`) and
/// returns the raw output byte buffers for signature 0.
List<Uint8List> _runViaRawFfi(String modelPath, List<Uint8List> inputBytes) {
  raw_ffi.LiteRtEnvironment env = ffi.nullptr;
  raw_ffi.LiteRtModel model = ffi.nullptr;
  raw_ffi.LiteRtOptions options = ffi.nullptr;
  raw_ffi.LiteRtCompiledModel compiled = ffi.nullptr;
  final inputBuffers = <raw_ffi.LiteRtTensorBuffer>[];
  final outputBuffers = <raw_ffi.LiteRtTensorBuffer>[];

  try {
    return using((arena) {
      final envOption = arena<raw_ffi.LiteRtEnvOption>();
      envOption.ref.tag =
          raw_ffi.LiteRtEnvOptionTag.kLiteRtEnvOptionTagMinLoggerSeverity;
      envOption.ref.value.type = raw_ffi.LiteRtAnyType.kLiteRtAnyTypeInt;
      envOption.ref.value.unnamed.int_value = 4; // kLiteRtLogSeveritySilent

      final outEnv = arena<raw_ffi.LiteRtEnvironment>();
      expect(
        raw_ffi.LiteRtCreateEnvironment(1, envOption, outEnv),
        equals(raw_ffi.LiteRtStatus.kLiteRtStatusOk),
      );
      env = outEnv.value;

      final pathPtr = modelPath.toNativeUtf8(allocator: arena).cast<ffi.Char>();
      final outModel = arena<raw_ffi.LiteRtModel>();
      expect(
        raw_ffi.LiteRtCreateModelFromFile(env, pathPtr, outModel),
        equals(raw_ffi.LiteRtStatus.kLiteRtStatusOk),
      );
      model = outModel.value;

      final sigPtr = arena<raw_ffi.LiteRtSignature>();
      expect(
        raw_ffi.LiteRtGetModelSignature(model, 0, sigPtr),
        equals(raw_ffi.LiteRtStatus.kLiteRtStatusOk),
      );
      final sig = sigPtr.value;

      final numInputsPtr = arena<raw_ffi.LiteRtParamIndex>();
      final numOutputsPtr = arena<raw_ffi.LiteRtParamIndex>();
      expect(
        raw_ffi.LiteRtGetNumSignatureInputs(sig, numInputsPtr),
        equals(raw_ffi.LiteRtStatus.kLiteRtStatusOk),
      );
      expect(
        raw_ffi.LiteRtGetNumSignatureOutputs(sig, numOutputsPtr),
        equals(raw_ffi.LiteRtStatus.kLiteRtStatusOk),
      );
      final numInputs = numInputsPtr.value;
      final numOutputs = numOutputsPtr.value;
      expect(inputBytes.length, equals(numInputs));

      final outOptions = arena<raw_ffi.LiteRtOptions>();
      expect(
        raw_ffi.LiteRtCreateOptions(outOptions),
        equals(raw_ffi.LiteRtStatus.kLiteRtStatusOk),
      );
      options = outOptions.value;
      expect(
        raw_ffi.LiteRtSetOptionsHardwareAccelerators(
          options,
          raw_ffi.LiteRtHwAccelerators.kLiteRtHwAcceleratorCpu,
        ),
        equals(raw_ffi.LiteRtStatus.kLiteRtStatusOk),
      );

      final outCompiled = arena<raw_ffi.LiteRtCompiledModel>();
      expect(
        raw_ffi.LiteRtCreateCompiledModel(env, model, options, outCompiled),
        equals(raw_ffi.LiteRtStatus.kLiteRtStatusOk),
      );
      compiled = outCompiled.value;

      final tensorPtr = arena<raw_ffi.LiteRtTensor>();
      final rankedPtr = arena<raw_ffi.LiteRtRankedTensorType>();
      final reqPtr = arena<raw_ffi.LiteRtTensorBufferRequirements>();
      final bufOut = arena<raw_ffi.LiteRtTensorBuffer>();
      final sizePtr = arena<ffi.Size>();
      final hostPtr = arena<ffi.Pointer<ffi.Void>>();

      // Allocate and populate input buffers.
      for (var i = 0; i < numInputs; i++) {
        expect(
          raw_ffi.LiteRtGetSignatureInputTensorByIndex(sig, i, tensorPtr),
          equals(raw_ffi.LiteRtStatus.kLiteRtStatusOk),
        );
        expect(
          raw_ffi.LiteRtGetRankedTensorType(tensorPtr.value, rankedPtr),
          equals(raw_ffi.LiteRtStatus.kLiteRtStatusOk),
        );
        expect(
          raw_ffi.LiteRtGetCompiledModelInputBufferRequirements(
            compiled,
            0,
            i,
            reqPtr,
          ),
          equals(raw_ffi.LiteRtStatus.kLiteRtStatusOk),
        );
        expect(
          raw_ffi.LiteRtCreateManagedTensorBufferFromRequirements(
            env,
            rankedPtr,
            reqPtr.value,
            bufOut,
          ),
          equals(raw_ffi.LiteRtStatus.kLiteRtStatusOk),
        );
        final buf = bufOut.value;
        inputBuffers.add(buf);

        expect(
          raw_ffi.LiteRtGetTensorBufferPackedSize(buf, sizePtr),
          equals(raw_ffi.LiteRtStatus.kLiteRtStatusOk),
        );
        expect(inputBytes[i].length, equals(sizePtr.value));

        expect(
          raw_ffi.LiteRtLockTensorBuffer(
            buf,
            hostPtr,
            raw_ffi.LiteRtTensorBufferLockMode.kLiteRtTensorBufferLockModeWrite,
          ),
          equals(raw_ffi.LiteRtStatus.kLiteRtStatusOk),
        );
        hostPtr.value
            .cast<ffi.Uint8>()
            .asTypedList(sizePtr.value)
            .setAll(0, inputBytes[i]);
        expect(
          raw_ffi.LiteRtUnlockTensorBuffer(buf),
          equals(raw_ffi.LiteRtStatus.kLiteRtStatusOk),
        );
      }

      // Allocate output buffers.
      for (var i = 0; i < numOutputs; i++) {
        expect(
          raw_ffi.LiteRtGetSignatureOutputTensorByIndex(sig, i, tensorPtr),
          equals(raw_ffi.LiteRtStatus.kLiteRtStatusOk),
        );
        expect(
          raw_ffi.LiteRtGetRankedTensorType(tensorPtr.value, rankedPtr),
          equals(raw_ffi.LiteRtStatus.kLiteRtStatusOk),
        );
        expect(
          raw_ffi.LiteRtGetCompiledModelOutputBufferRequirements(
            compiled,
            0,
            i,
            reqPtr,
          ),
          equals(raw_ffi.LiteRtStatus.kLiteRtStatusOk),
        );
        expect(
          raw_ffi.LiteRtCreateManagedTensorBufferFromRequirements(
            env,
            rankedPtr,
            reqPtr.value,
            bufOut,
          ),
          equals(raw_ffi.LiteRtStatus.kLiteRtStatusOk),
        );
        outputBuffers.add(bufOut.value);
      }

      // Run inference.
      final inArray = arena<raw_ffi.LiteRtTensorBuffer>(numInputs);
      for (var i = 0; i < numInputs; i++) {
        inArray[i] = inputBuffers[i];
      }
      final outArray = arena<raw_ffi.LiteRtTensorBuffer>(numOutputs);
      for (var i = 0; i < numOutputs; i++) {
        outArray[i] = outputBuffers[i];
      }
      expect(
        raw_ffi.LiteRtRunCompiledModel(
          compiled,
          0,
          numInputs,
          inArray,
          numOutputs,
          outArray,
        ),
        equals(raw_ffi.LiteRtStatus.kLiteRtStatusOk),
      );

      // Read raw output bytes.
      final results = <Uint8List>[];
      for (final buf in outputBuffers) {
        expect(
          raw_ffi.LiteRtGetTensorBufferPackedSize(buf, sizePtr),
          equals(raw_ffi.LiteRtStatus.kLiteRtStatusOk),
        );
        expect(
          raw_ffi.LiteRtLockTensorBuffer(
            buf,
            hostPtr,
            raw_ffi.LiteRtTensorBufferLockMode.kLiteRtTensorBufferLockModeRead,
          ),
          equals(raw_ffi.LiteRtStatus.kLiteRtStatusOk),
        );
        final copy = Uint8List.fromList(
          hostPtr.value.cast<ffi.Uint8>().asTypedList(sizePtr.value),
        );
        expect(
          raw_ffi.LiteRtUnlockTensorBuffer(buf),
          equals(raw_ffi.LiteRtStatus.kLiteRtStatusOk),
        );
        results.add(copy);
      }
      return results;
    });
  } finally {
    for (final buf in outputBuffers) {
      raw_ffi.LiteRtDestroyTensorBuffer(buf);
    }
    for (final buf in inputBuffers) {
      raw_ffi.LiteRtDestroyTensorBuffer(buf);
    }
    if (compiled != ffi.nullptr) {
      raw_ffi.LiteRtDestroyCompiledModel(compiled);
    }
    if (options != ffi.nullptr) {
      raw_ffi.LiteRtDestroyOptions(options);
    }
    if (model != ffi.nullptr) {
      raw_ffi.LiteRtDestroyModel(model);
    }
    if (env != ffi.nullptr) {
      raw_ffi.LiteRtDestroyEnvironment(env);
    }
  }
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

  group('Signature & quantization metadata parity', () {
    final modelsToInspect = <String, String>{
      'multi_signature_affine.tflite': conformanceModelPath(
        'multi_signature_affine.tflite',
      ),
      'cnn_classifier.tflite': conformanceModelPath('cnn_classifier.tflite'),
      'dynamic_mlp.tflite': conformanceModelPath('dynamic_mlp.tflite'),
      'quantized_int8_mlp.tflite': conformanceModelPath(
        'quantized_int8_mlp.tflite',
      ),
      'reverse_signature_model.tflite': testdataModelPath(
        'reverse_signature_model.tflite',
      ),
      'rope.tflite': conformanceModelPath('rope.tflite'),
    };

    for (final entry in modelsToInspect.entries) {
      test('${entry.key} metadata matches oracle.inspect()', () async {
        final client = oracle;
        if (client == null) {
          markTestSkipped(_skipReason);
          return;
        }

        final modelPath = entry.value;
        final inspect = await client.inspect(
          modelPath,
          backend: 'compiled_model',
        );

        final model = Model.fromFile(modelPath, environment: env);
        try {
          final dartSigs = model.signatures;
          expect(
            dartSigs.length,
            equals(inspect.signatures.length),
            reason: '${entry.key} signature count mismatch',
          );

          for (var s = 0; s < dartSigs.length; s++) {
            final dSig = dartSigs[s];
            final oSig = inspect.signatures[s];
            expect(dSig.index, equals(oSig.index));
            expect(
              dSig.key,
              equals(oSig.key),
              reason: '${entry.key} signature[$s] key mismatch',
            );
            expect(
              dSig.inputs.length,
              equals(oSig.inputs.length),
              reason: '${entry.key} sig "${dSig.key}" input count mismatch',
            );
            expect(
              dSig.outputs.length,
              equals(oSig.outputs.length),
              reason: '${entry.key} sig "${dSig.key}" output count mismatch',
            );

            for (var i = 0; i < dSig.inputs.length; i++) {
              _expectTensorMetadataParity(
                dSig.inputs[i],
                oSig.inputs[i],
                context: '${entry.key}[${dSig.key}].input[$i]',
              );
            }
            for (var o = 0; o < dSig.outputs.length; o++) {
              _expectTensorMetadataParity(
                dSig.outputs[o],
                oSig.outputs[o],
                context: '${entry.key}[${dSig.key}].output[$o]',
              );
            }
          }
        } finally {
          model.dispose();
        }
      });
    }
  });

  group('Quantized int8 & int16 models', () {
    test(
      'quantized_int8_mlp.tflite matches CompiledModel, Interpreter, and NumPy',
      () async {
        final client = oracle;
        if (client == null) {
          markTestSkipped(_skipReason);
          return;
        }

        final modelPath = conformanceModelPath('quantized_int8_mlp.tflite');
        final input = seededInt8(8, seed: 601, min: -100, max: 100);
        final inputTensor = OracleTensor.int8(input, const [1, 8]);

        final compiled = CompiledModel.fromFile(modelPath, environment: env);
        late final Int8List dartOut;
        try {
          final inBuf = compiled.createInputBuffer(0);
          final outBuf = compiled.createOutputBuffer(0);
          try {
            inBuf.writeInt8(input);
            compiled.run(inputs: [inBuf], outputs: [outBuf]);
            dartOut = outBuf.readInt8();
          } finally {
            inBuf.dispose();
            outBuf.dispose();
          }
        } finally {
          compiled.dispose();
        }

        final cmRef = await client.run(modelPath, [
          inputTensor,
        ], backend: 'compiled_model');
        final interpRef = await client.run(modelPath, [
          inputTensor,
        ], backend: 'interpreter');
        final npRef = await client.numpyRef('quantized_int8_mlp', [
          inputTensor,
        ]);

        expectInt8Equal(
          dartOut,
          cmRef.outputs.single.asInt8(),
          reason: 'quantized_int8_mlp vs Python CompiledModel',
        );
        expectInt8Equal(
          dartOut,
          interpRef.outputs.single.asInt8(),
          reason: 'quantized_int8_mlp vs Python Interpreter',
        );
        expectInt8Close(
          dartOut,
          npRef.single.asInt8(),
          maxLsbDiff: 1,
          reason: 'quantized_int8_mlp vs pure NumPy',
        );
      },
    );

    test(
      'arm_vulkan_ml_conv2d_int8.tflite matches CompiledModel and Interpreter '
      'bit-exact',
      () async {
        final client = oracle;
        if (client == null) {
          markTestSkipped(_skipReason);
          return;
        }

        final modelPath = conformanceModelPath(
          'arm_vulkan_ml_conv2d_int8.tflite',
        );
        final input = seededInt8(1 * 8 * 8 * 2, seed: 602, min: -128, max: 127);
        final inputTensor = OracleTensor.int8(input, const [1, 8, 8, 2]);

        final compiled = CompiledModel.fromFile(modelPath, environment: env);
        late final Int8List dartOut;
        try {
          final rawOut = compiled.runBytes([input]).single;
          dartOut = Uint8List.fromList(rawOut).buffer.asInt8List();
        } finally {
          compiled.dispose();
        }

        final cmRef = await client.run(modelPath, [
          inputTensor,
        ], backend: 'compiled_model');
        final interpRef = await client.run(modelPath, [
          inputTensor,
        ], backend: 'interpreter');

        expectInt8Equal(
          dartOut,
          cmRef.outputs.single.asInt8(),
          reason: 'conv2d_int8 vs Python CompiledModel',
        );
        expectInt8Equal(
          dartOut,
          interpRef.outputs.single.asInt8(),
          reason: 'conv2d_int8 vs Python Interpreter',
        );
      },
    );

    test(
      'single_add_default_a8w8_recipe_quantized.tflite matches CompiledModel '
      'and Interpreter bit-exact',
      () async {
        final client = oracle;
        if (client == null) {
          markTestSkipped(_skipReason);
          return;
        }

        final modelPath = testdataModelPath(
          'single_add_default_a8w8_recipe_quantized.tflite',
        );
        final a = seededInt8(1 * 32 * 32, seed: 603, min: -128, max: 127);
        final b = seededInt8(1 * 32 * 32, seed: 604, min: -128, max: 127);

        final compiled = CompiledModel.fromFile(modelPath, environment: env);
        late final Int8List dartOut;
        try {
          compiled.resizeInputTensor(0, const [1, 32, 32]);
          compiled.resizeInputTensor(1, const [1, 32, 32]);
          final rawOut = compiled.runBytes([a, b]).single;
          dartOut = Uint8List.fromList(rawOut).buffer.asInt8List();
        } finally {
          compiled.dispose();
        }

        final inputs = [
          OracleTensor.int8(a, const [1, 32, 32]),
          OracleTensor.int8(b, const [1, 32, 32]),
        ];
        final cmRef = await client.run(
          modelPath,
          inputs,
          backend: 'compiled_model',
          resizeInputs: const {
            0: [1, 32, 32],
            1: [1, 32, 32],
          },
        );
        final interpRef = await client.run(
          modelPath,
          inputs,
          backend: 'interpreter',
        );

        expectInt8Equal(
          dartOut,
          cmRef.outputs.single.asInt8(),
          reason: 'a8w8_add vs Python CompiledModel',
        );
        expectInt8Equal(
          dartOut,
          interpRef.outputs.single.asInt8(),
          reason: 'a8w8_add vs Python Interpreter',
        );
      },
    );

    test(
      'single_mul_default_a8w8_recipe_quantized.tflite matches CompiledModel '
      'and Interpreter bit-exact',
      () async {
        final client = oracle;
        if (client == null) {
          markTestSkipped(_skipReason);
          return;
        }

        final modelPath = conformanceModelPath(
          'single_mul_default_a8w8_recipe_quantized.tflite',
        );
        final a = seededInt8(1 * 32 * 32, seed: 605, min: -128, max: 127);
        final b = seededInt8(1 * 32 * 32, seed: 606, min: -128, max: 127);

        final compiled = CompiledModel.fromFile(modelPath, environment: env);
        late final Int8List dartOut;
        try {
          compiled.resizeInputTensor(0, const [1, 32, 32]);
          compiled.resizeInputTensor(1, const [1, 32, 32]);
          final rawOut = compiled.runBytes([a, b]).single;
          dartOut = Uint8List.fromList(rawOut).buffer.asInt8List();
        } finally {
          compiled.dispose();
        }

        final inputs = [
          OracleTensor.int8(a, const [1, 32, 32]),
          OracleTensor.int8(b, const [1, 32, 32]),
        ];
        final cmRef = await client.run(
          modelPath,
          inputs,
          backend: 'compiled_model',
          resizeInputs: const {
            0: [1, 32, 32],
            1: [1, 32, 32],
          },
        );
        final interpRef = await client.run(
          modelPath,
          inputs,
          backend: 'interpreter',
        );

        expectInt8Equal(
          dartOut,
          cmRef.outputs.single.asInt8(),
          reason: 'a8w8_mul vs Python CompiledModel',
        );
        expectInt8Equal(
          dartOut,
          interpRef.outputs.single.asInt8(),
          reason: 'a8w8_mul vs Python Interpreter',
        );
      },
    );

    test(
      'simple_quantized_ops.tflite (int16) TensorBuffer.writeInt16/readInt16 '
      'matches Python Interpreter within 1 LSB',
      () async {
        final client = oracle;
        if (client == null) {
          markTestSkipped(_skipReason);
          return;
        }

        final modelPath = testdataModelPath('simple_quantized_ops.tflite');
        const count = 8 * 100 * 32 * 4;
        final y = seededInt16(count, seed: 607, min: -12000, max: 12000);
        final x = seededInt16(count, seed: 608, min: -12000, max: 12000);

        final compiled = CompiledModel.fromFile(modelPath, environment: env);
        late final Int16List dartOut;
        try {
          final inBuffers = compiled.createInputBuffers(
            signatureKey: 'default',
          );
          final outBuffers = compiled.createOutputBuffers(
            signatureKey: 'default',
          );
          try {
            inBuffers[0].writeInt16(y);
            inBuffers[1].writeInt16(x);
            compiled.run(
              inputs: inBuffers,
              outputs: outBuffers,
              signatureKey: 'default',
            );
            dartOut = outBuffers.single.readInt16();
          } finally {
            for (final buf in inBuffers) {
              buf.dispose();
            }
            for (final buf in outBuffers) {
              buf.dispose();
            }
          }
        } finally {
          compiled.dispose();
        }

        final interpRef = await client.run(
          modelPath,
          [
            OracleTensor.int16(y, const [8, 100, 32, 4], name: 'y'),
            OracleTensor.int16(x, const [8, 100, 32, 4], name: 'x'),
          ],
          backend: 'interpreter',
          signatureKey: 'default',
        );

        // Cross-runtime int16 quantized rounding can differ by 1 LSB between
        // CompiledModel's XNNPACK delegate and Interpreter on Windows x64.
        expectInt16Close(
          dartOut,
          interpRef.outputs.single.asInt16(),
          maxLsbDiff: 1,
          reason: 'simple_quantized_ops int16 vs Python Interpreter',
        );
      },
    );
  });

  group('Numerical boundary inputs', () {
    test(
      'softmax overflow stability on large, negative, uniform, and zero logits',
      () async {
        final client = oracle;
        if (client == null) {
          markTestSkipped(_skipReason);
          return;
        }

        final modelPath = conformanceModelPath('simple_softmax_op.tflite');
        final input = Float32List(8 * 128);
        // Row 0: large positive logits (+80.0 + small ramp) -> tests exp overflow guard.
        for (var c = 0; c < 128; c++) {
          input[0 * 128 + c] = 80.0 + (c % 5) * 0.25;
        }
        // Row 1: large negative logits (-80.0 - small ramp) -> tests underflow guard.
        for (var c = 0; c < 128; c++) {
          input[1 * 128 + c] = -80.0 - (c % 5) * 0.25;
        }
        // Row 2: all equal (+42.0) -> exact uniform 1/128.
        for (var c = 0; c < 128; c++) {
          input[2 * 128 + c] = 42.0;
        }
        // Row 3: all zeros -> exact uniform 1/128.
        // (already 0.0)
        // Row 4: sharp spike (+80.0 at index 0, -80.0 elsewhere) -> one-hot.
        input[4 * 128] = 80.0;
        for (var c = 1; c < 128; c++) {
          input[4 * 128 + c] = -80.0;
        }
        // Rows 5..7: mixed extreme positive & negative values.
        for (var r = 5; r < 8; r++) {
          for (var c = 0; c < 128; c++) {
            input[r * 128 + c] = c.isEven ? 80.0 : -80.0;
          }
        }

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
          reason: 'boundary softmax vs Python CompiledModel',
        );
        expectFloat32Close(
          dartOut,
          npRef.single.asFloat32(),
          atol: 1e-5,
          rtol: 1e-5,
          reason: 'boundary softmax vs pure NumPy',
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
            reason: 'boundary softmax row $row',
          );
        }
        // Row 2 and Row 3 must be uniform 1/128.
        expect(dartOut[2 * 128], closeTo(1.0 / 128.0, 1e-6));
        expect(dartOut[3 * 128], closeTo(1.0 / 128.0, 1e-6));
        // Row 4 must collapse to ~1.0 at index 0.
        expect(dartOut[4 * 128], closeTo(1.0, 1e-6));
      },
    );

    test(
      'GELU on zeros, negatives, tiny (1e-6), and large (1e3) values',
      () async {
        final client = oracle;
        if (client == null) {
          markTestSkipped(_skipReason);
          return;
        }

        final modelPath = conformanceModelPath('simple_gelu_op.tflite');
        const boundaryVals = <double>[
          0.0,
          -0.0,
          1e-6,
          -1e-6,
          1e-3,
          -1e-3,
          -1.0,
          -5.0,
          -20.0,
          1.0,
          10.0,
          1e3,
          -1e3,
        ];
        final input = Float32List(8 * 100);
        for (var i = 0; i < input.length; i++) {
          input[i] = boundaryVals[i % boundaryVals.length];
        }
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
          reason: 'boundary gelu vs Python CompiledModel',
        );
        expectFloat32Close(
          dartOut,
          npRef.single.asFloat32(),
          atol: 1e-5,
          rtol: 1e-5,
          reason: 'boundary gelu vs pure NumPy',
        );
      },
    );

    test(
      'RMSNorm on zeros, negatives, tiny (1e-6), and large (1e3) values',
      () async {
        final client = oracle;
        if (client == null) {
          markTestSkipped(_skipReason);
          return;
        }

        final modelPath = conformanceModelPath('rms_norm.tflite');
        final input = Float32List(8 * 128 * 1024);
        // Slice 0: all zeros (tests eps stabilization).
        // Slice 1: all negative (-2.5).
        for (var i = 0; i < 1024; i++) {
          input[1 * 1024 + i] = -2.5;
        }
        // Slice 2: tiny subnormal-scale values (1e-6).
        for (var i = 0; i < 1024; i++) {
          input[2 * 1024 + i] = i.isEven ? 1e-6 : -1e-6;
        }
        // Slice 3: large values (1e3).
        for (var i = 0; i < 1024; i++) {
          input[3 * 1024 + i] = i.isEven ? 1e3 : -1e3;
        }
        // Remaining slices: deterministic mixed signs.
        for (var s = 4; s < 8 * 128; s++) {
          final base = s * 1024;
          final scale = switch (s % 4) {
            0 => 0.0,
            1 => -1.5,
            2 => 1e-6,
            _ => 1e3,
          };
          for (var i = 0; i < 1024; i++) {
            input[base + i] = i.isEven ? scale : -scale;
          }
        }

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
          reason: 'boundary rms_norm vs Python CompiledModel',
        );
        expectFloat32Close(
          dartOut,
          npRef.single.asFloat32(),
          atol: 1e-5,
          rtol: 1e-5,
          reason: 'boundary rms_norm vs pure NumPy',
        );
      },
    );

    test(
      'int32 negative, zero, and large values in simple_add3d_cst_int32.tflite',
      () async {
        final client = oracle;
        if (client == null) {
          markTestSkipped(_skipReason);
          return;
        }

        final modelPath = conformanceModelPath('simple_add3d_cst_int32.tflite');
        final input = Int32List.fromList([
          -2147483000,
          -1,
          0,
          1,
          1000000,
          2147483000,
        ]);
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
          reason: 'boundary int32 vs Python CompiledModel',
        );
        expectInt32Equal(
          dartOut,
          interpRef.outputs.single.asInt32(),
          reason: 'boundary int32 vs Python Interpreter',
        );
      },
    );

    test(
      'int8 boundary values (-128, 0, 127) in quantized_int8_mlp.tflite',
      () async {
        final client = oracle;
        if (client == null) {
          markTestSkipped(_skipReason);
          return;
        }

        final modelPath = conformanceModelPath('quantized_int8_mlp.tflite');
        final boundaryCases = <String, Int8List>{
          'all_-128': Int8List.fromList(List<int>.filled(8, -128)),
          'all_0': Int8List.fromList(List<int>.filled(8, 0)),
          'all_127': Int8List.fromList(List<int>.filled(8, 127)),
          'alternating_extremes': Int8List.fromList([
            -128,
            127,
            -128,
            127,
            0,
            -128,
            127,
            0,
          ]),
        };

        final compiled = CompiledModel.fromFile(modelPath, environment: env);
        try {
          for (final entry in boundaryCases.entries) {
            final input = entry.value;
            final inputTensor = OracleTensor.int8(input, const [1, 8]);
            final rawOut = compiled.runBytes([input]).single;
            final dartOut = Uint8List.fromList(rawOut).buffer.asInt8List();

            final cmRef = await client.run(modelPath, [
              inputTensor,
            ], backend: 'compiled_model');
            final interpRef = await client.run(modelPath, [
              inputTensor,
            ], backend: 'interpreter');
            final npRef = await client.numpyRef('quantized_int8_mlp', [
              inputTensor,
            ]);

            expectInt8Equal(
              dartOut,
              cmRef.outputs.single.asInt8(),
              reason: '${entry.key} vs Python CompiledModel',
            );
            expectInt8Equal(
              dartOut,
              interpRef.outputs.single.asInt8(),
              reason: '${entry.key} vs Python Interpreter',
            );
            expectInt8Close(
              dartOut,
              npRef.single.asInt8(),
              maxLsbDiff: 1,
              reason: '${entry.key} vs pure NumPy',
            );
          }
        } finally {
          compiled.dispose();
        }
      },
    );
  });

  group('Raw FFI vs high-level API bit-exact parity', () {
    test('rope.tflite (mixed f32 + i32) raw FFI output bytes equal '
        'CompiledModel output bytes', () {
      final modelPath = conformanceModelPath('rope.tflite');
      final x = seededFloat32(8 * 100 * 32 * 4, seed: 701);
      final pos = seededInt32(8 * 100, seed: 702, min: 0, max: 99);

      final compiled = CompiledModel.fromFile(modelPath, environment: env);
      late final Uint8List highLevelBytes;
      try {
        highLevelBytes = compiled.runBytes([x, pos]).single;
      } finally {
        compiled.dispose();
      }

      final rawFfiBytes = _runViaRawFfi(modelPath, [
        Uint8List.fromList(x.buffer.asUint8List()),
        Uint8List.fromList(pos.buffer.asUint8List()),
      ]).single;

      expect(
        rawFfiBytes,
        orderedEquals(highLevelBytes),
        reason: 'rope.tflite raw FFI bytes diverged from CompiledModel',
      );
    });

    test('quantized_int8_mlp.tflite (i8) raw FFI output bytes equal '
        'CompiledModel output bytes', () {
      final modelPath = conformanceModelPath('quantized_int8_mlp.tflite');
      final input = seededInt8(8, seed: 703, min: -128, max: 127);

      final compiled = CompiledModel.fromFile(modelPath, environment: env);
      late final Uint8List highLevelBytes;
      try {
        highLevelBytes = compiled.runBytes([input]).single;
      } finally {
        compiled.dispose();
      }

      final rawFfiBytes = _runViaRawFfi(modelPath, [
        Uint8List.fromList(input.buffer.asUint8List()),
      ]).single;

      expect(
        rawFfiBytes,
        orderedEquals(highLevelBytes),
        reason: 'quantized_int8_mlp raw FFI bytes diverged from CompiledModel',
      );
    });
  });

  group('Error & boundary contracts', () {
    test('out-of-range signature index and unknown signature key throw', () {
      final modelPath = conformanceModelPath('multi_signature_affine.tflite');
      final compiled = CompiledModel.fromFile(modelPath, environment: env);
      try {
        expect(
          () => compiled.createInputBuffers(signatureIndex: -1),
          throwsRangeError,
        );
        expect(
          () => compiled.createInputBuffers(signatureIndex: 99),
          throwsRangeError,
        );
        expect(
          () => compiled.createOutputBuffers(signatureIndex: 3),
          throwsRangeError,
        );
        expect(
          () => compiled.signature('nonexistent_signature'),
          throwsArgumentError,
        );
        expect(
          () => compiled.runFloat32([
            Float32List(8),
          ], signatureKey: 'nonexistent_signature'),
          throwsArgumentError,
        );
        expect(() => compiled.inputBufferRequirements(-1), throwsRangeError);
        expect(() => compiled.outputBufferRequirements(10), throwsRangeError);
      } finally {
        compiled.dispose();
      }
    });

    test('mismatched input count, dtype byte size, and buffer size throw', () {
      final modelPath = conformanceModelPath('multi_signature_affine.tflite');
      final compiled = CompiledModel.fromFile(modelPath, environment: env);
      try {
        // 'affine' signature expects 2 inputs of shape [2, 4] float32 (32 bytes each).
        expect(
          () => compiled.runFloat32([Float32List(8)], signatureKey: 'affine'),
          throwsArgumentError,
        );
        expect(
          () => compiled.runBytes([Float32List(8)], signatureKey: 'affine'),
          throwsArgumentError,
        );

        // Wrong byte length (Int8List(8) = 8 bytes instead of 32 bytes for [2, 4] f32).
        expect(
          () => compiled.runBytes([
            Int8List(8),
            Float32List(8),
          ], signatureKey: 'affine'),
          throwsArgumentError,
        );

        // Wrong element count in Float32List (4 floats = 16 bytes instead of 32 bytes).
        expect(
          () => compiled.runFloat32([
            Float32List(4),
            Float32List(8),
          ], signatureKey: 'affine'),
          throwsArgumentError,
        );

        final inBuf = compiled.createInputBuffer(0, signatureKey: 'affine');
        try {
          expect(() => inBuf.writeBytes(Uint8List(4)), throwsArgumentError);
          expect(() => inBuf.writeInt8(Int8List(8)), throwsArgumentError);
          expect(
            () => inBuf.writeFloat32(Float32List(16)),
            throwsArgumentError,
          );
        } finally {
          inBuf.dispose();
        }
      } finally {
        compiled.dispose();
      }
    });

    test(
      'resizing non-dynamic model strictly or with negative dimensions throws',
      () {
        final staticModelPath = conformanceModelPath('cnn_classifier.tflite');
        final staticCompiled = CompiledModel.fromFile(
          staticModelPath,
          environment: env,
        );
        try {
          expect(
            () => staticCompiled.resizeInputTensor(0, const [2, 8, 8, 1]),
            throwsA(isA<LiteRtException>()),
          );
        } finally {
          staticCompiled.dispose();
        }

        final dynamicModelPath = conformanceModelPath('dynamic_mlp.tflite');
        final dynamicCompiled = CompiledModel.fromFile(
          dynamicModelPath,
          environment: env,
        );
        try {
          expect(
            () => dynamicCompiled.resizeInputTensor(0, const [-1, 8]),
            throwsA(isA<LiteRtException>()),
          );
          expect(
            () => dynamicCompiled.resizeInputTensor(0, const [-5, 8]),
            throwsA(isA<LiteRtException>()),
          );
        } finally {
          dynamicCompiled.dispose();
        }
      },
    );

    test('post-dispose StateError across Environment, Model, CompiledModel, '
        'and TensorBuffer', () {
      final modelPath = conformanceModelPath('quantized_int8_mlp.tflite');

      final localEnv = Environment.create(
        const EnvironmentOptions(minLoggerSeverity: LiteRtLogSeverity.silent),
      );
      final model = Model.fromFile(modelPath, environment: localEnv);
      final compiled = CompiledModel.fromModel(model, environment: localEnv);
      final buffer = compiled.createInputBuffer(0);

      // Dispose in reverse dependency order and verify every resource throws
      // StateError after dispose, while second dispose() stays a no-op.
      buffer.dispose();
      buffer.dispose();
      expect(buffer.isDisposed, isTrue);
      expect(() => buffer.pointer, throwsStateError);
      expect(() => buffer.packedSize, throwsStateError);
      expect(buffer.readBytes, throwsStateError);
      expect(() => buffer.writeBytes(Uint8List(8)), throwsStateError);

      compiled.dispose();
      compiled.dispose();
      expect(compiled.isDisposed, isTrue);
      expect(() => compiled.pointer, throwsStateError);
      expect(() => compiled.signatures, throwsStateError);
      expect(compiled.createInputBuffers, throwsStateError);
      expect(() => compiled.runBytes([Int8List(8)]), throwsStateError);

      model.dispose();
      model.dispose();
      expect(model.isDisposed, isTrue);
      expect(() => model.pointer, throwsStateError);
      expect(() => model.environment, throwsStateError);
      expect(() => model.signatures, throwsStateError);

      localEnv.dispose();
      localEnv.dispose();
      expect(localEnv.isDisposed, isTrue);
      expect(() => localEnv.pointer, throwsStateError);
      expect(() => localEnv.supportsFp16, throwsStateError);
      expect(() => localEnv.hasGpuEnvironment, throwsStateError);
    });
  });
}
