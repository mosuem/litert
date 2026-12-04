// Copyright (c) 2026, Moritz and litert Dart package contributors.
// Licensed under the Apache License, Version 2.0 (see LICENSE).

import 'dart:ffi' as ffi;
import 'dart:io';

import 'package:ffi/ffi.dart';
import 'package:litert/ffi.dart';
import 'package:path/path.dart' as p;
import 'package:test/test.dart';

String _fixturePath(String name) =>
    p.join(Directory.current.path, 'test', 'testdata', name);

void main() {
  group('FFI ABI struct sizes', tags: ['tier1'], () {
    test('match C header layouts on 64-bit ABI', () {
      expect(ffi.sizeOf<LiteRtLayout>(), equals(68));
      expect(ffi.sizeOf<LiteRtRankedTensorType>(), equals(72));
      expect(ffi.sizeOf<LiteRtAny>(), equals(16));
      expect(ffi.sizeOf<LiteRtEnvOption>(), equals(24));
      expect(ffi.sizeOf<LiteRtQuantizationPerTensor>(), equals(16));
      expect(ffi.sizeOf<LiteRtQuantizationPerChannel>(), equals(32));
    });
  });

  group('Raw FFI smoke test', tags: ['tier1'], () {
    test('LiteRtGetRuntimeAbiVersion returns a non-empty version string', () {
      using((arena) {
        final versionOut = arena<ffi.Pointer<ffi.Char>>();
        final status = LiteRtGetRuntimeAbiVersion(versionOut);
        expect(status, equals(LiteRtStatus.kLiteRtStatusOk));
        expect(versionOut.value, isNot(equals(ffi.nullptr)));
        final version = versionOut.value.cast<Utf8>().toDartString();
        expect(version, matches(RegExp(r'^\d+\.\d+\.\d+')));
      });
    });

    test('end-to-end raw FFI inference on add_simple.tflite', () {
      LiteRtEnvironment env = ffi.nullptr;
      LiteRtModel model = ffi.nullptr;
      LiteRtOptions options = ffi.nullptr;
      LiteRtCompiledModel compiled = ffi.nullptr;
      LiteRtTensorBuffer inputBuffer = ffi.nullptr;
      LiteRtTensorBuffer outputBuffer = ffi.nullptr;

      try {
        using((arena) {
          // 1. Create environment with silent logging to keep test logs clean.
          final envOption = arena<LiteRtEnvOption>();
          envOption.ref.tag =
              LiteRtEnvOptionTag.kLiteRtEnvOptionTagMinLoggerSeverity;
          envOption.ref.value.type = LiteRtAnyType.kLiteRtAnyTypeInt;
          envOption.ref.value.unnamed.int_value = 4; // kLiteRtLogSeveritySilent

          final outEnv = arena<LiteRtEnvironment>();
          expect(
            LiteRtCreateEnvironment(1, envOption, outEnv),
            equals(LiteRtStatus.kLiteRtStatusOk),
          );
          env = outEnv.value;
          expect(env, isNot(equals(ffi.nullptr)));

          // 2. Load model from file.
          final pathPtr = _fixturePath(
            'add_simple.tflite',
          ).toNativeUtf8(allocator: arena).cast<ffi.Char>();
          final outModel = arena<LiteRtModel>();
          expect(
            LiteRtCreateModelFromFile(env, pathPtr, outModel),
            equals(LiteRtStatus.kLiteRtStatusOk),
          );
          model = outModel.value;
          expect(model, isNot(equals(ffi.nullptr)));

          // 3. Inspect signature 0 input & output ranked tensor types.
          final numSigs = arena<LiteRtParamIndex>();
          expect(
            LiteRtGetNumModelSignatures(model, numSigs),
            equals(LiteRtStatus.kLiteRtStatusOk),
          );
          expect(numSigs.value, equals(1));

          final sigPtr = arena<LiteRtSignature>();
          expect(
            LiteRtGetModelSignature(model, 0, sigPtr),
            equals(LiteRtStatus.kLiteRtStatusOk),
          );
          final sig = sigPtr.value;

          final inTensor = arena<LiteRtTensor>();
          final outTensor = arena<LiteRtTensor>();
          expect(
            LiteRtGetSignatureInputTensorByIndex(sig, 0, inTensor),
            equals(LiteRtStatus.kLiteRtStatusOk),
          );
          expect(
            LiteRtGetSignatureOutputTensorByIndex(sig, 0, outTensor),
            equals(LiteRtStatus.kLiteRtStatusOk),
          );

          final inType = arena<LiteRtRankedTensorType>();
          final outType = arena<LiteRtRankedTensorType>();
          expect(
            LiteRtGetRankedTensorType(inTensor.value, inType),
            equals(LiteRtStatus.kLiteRtStatusOk),
          );
          expect(
            LiteRtGetRankedTensorType(outTensor.value, outType),
            equals(LiteRtStatus.kLiteRtStatusOk),
          );
          expect(
            inType.ref.element_type,
            equals(LiteRtElementType.kLiteRtElementTypeFloat32),
          );
          expect(inType.ref.layout.rank_and_has_strides & 0x7F, equals(2));
          expect(inType.ref.layout.dimensions[0], equals(2));
          expect(inType.ref.layout.dimensions[1], equals(2));

          // 4. Create compilation options targeting CPU.
          final outOptions = arena<LiteRtOptions>();
          expect(
            LiteRtCreateOptions(outOptions),
            equals(LiteRtStatus.kLiteRtStatusOk),
          );
          options = outOptions.value;
          expect(
            LiteRtSetOptionsHardwareAccelerators(
              options,
              LiteRtHwAccelerators.kLiteRtHwAcceleratorCpu,
            ),
            equals(LiteRtStatus.kLiteRtStatusOk),
          );

          // 5. Compile model.
          final outCompiled = arena<LiteRtCompiledModel>();
          expect(
            LiteRtCreateCompiledModel(env, model, options, outCompiled),
            equals(LiteRtStatus.kLiteRtStatusOk),
          );
          compiled = outCompiled.value;
          expect(compiled, isNot(equals(ffi.nullptr)));

          // 6. Query buffer requirements and allocate managed buffers.
          final inReq = arena<LiteRtTensorBufferRequirements>();
          final outReq = arena<LiteRtTensorBufferRequirements>();
          expect(
            LiteRtGetCompiledModelInputBufferRequirements(
              compiled,
              0,
              0,
              inReq,
            ),
            equals(LiteRtStatus.kLiteRtStatusOk),
          );
          expect(
            LiteRtGetCompiledModelOutputBufferRequirements(
              compiled,
              0,
              0,
              outReq,
            ),
            equals(LiteRtStatus.kLiteRtStatusOk),
          );

          final inBufOut = arena<LiteRtTensorBuffer>();
          final outBufOut = arena<LiteRtTensorBuffer>();
          expect(
            LiteRtCreateManagedTensorBufferFromRequirements(
              env,
              inType,
              inReq.value,
              inBufOut,
            ),
            equals(LiteRtStatus.kLiteRtStatusOk),
          );
          inputBuffer = inBufOut.value;

          expect(
            LiteRtCreateManagedTensorBufferFromRequirements(
              env,
              outType,
              outReq.value,
              outBufOut,
            ),
            equals(LiteRtStatus.kLiteRtStatusOk),
          );
          outputBuffer = outBufOut.value;

          // 7. Lock input buffer, write 4 float32 values, unlock.
          final hostPtr = arena<ffi.Pointer<ffi.Void>>();
          expect(
            LiteRtLockTensorBuffer(
              inputBuffer,
              hostPtr,
              LiteRtTensorBufferLockMode.kLiteRtTensorBufferLockModeWrite,
            ),
            equals(LiteRtStatus.kLiteRtStatusOk),
          );
          final inFloats = hostPtr.value.cast<ffi.Float>().asTypedList(4);
          inFloats.setAll(0, [1.5, 2.5, 3.5, 4.5]);
          expect(
            LiteRtUnlockTensorBuffer(inputBuffer),
            equals(LiteRtStatus.kLiteRtStatusOk),
          );

          // 8. Run inference.
          final inList = arena<LiteRtTensorBuffer>(1)..[0] = inputBuffer;
          final outList = arena<LiteRtTensorBuffer>(1)..[0] = outputBuffer;
          expect(
            LiteRtRunCompiledModel(compiled, 0, 1, inList, 1, outList),
            equals(LiteRtStatus.kLiteRtStatusOk),
          );

          // 9. Lock output buffer, verify values (arg0 + arg0), unlock.
          expect(
            LiteRtLockTensorBuffer(
              outputBuffer,
              hostPtr,
              LiteRtTensorBufferLockMode.kLiteRtTensorBufferLockModeRead,
            ),
            equals(LiteRtStatus.kLiteRtStatusOk),
          );
          final outFloats = hostPtr.value.cast<ffi.Float>().asTypedList(4);
          expect(outFloats, equals([3.0, 5.0, 7.0, 9.0]));
          expect(
            LiteRtUnlockTensorBuffer(outputBuffer),
            equals(LiteRtStatus.kLiteRtStatusOk),
          );
        });
      } finally {
        if (outputBuffer != ffi.nullptr) {
          LiteRtDestroyTensorBuffer(outputBuffer);
        }
        if (inputBuffer != ffi.nullptr) {
          LiteRtDestroyTensorBuffer(inputBuffer);
        }
        if (compiled != ffi.nullptr) {
          LiteRtDestroyCompiledModel(compiled);
        }
        if (options != ffi.nullptr) {
          LiteRtDestroyOptions(options);
        }
        if (model != ffi.nullptr) {
          LiteRtDestroyModel(model);
        }
        if (env != ffi.nullptr) {
          LiteRtDestroyEnvironment(env);
        }
      }
    });
  });
}
