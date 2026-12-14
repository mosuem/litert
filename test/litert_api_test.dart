// Copyright (c) 2026, Moritz and litert Dart package contributors.
// Licensed under the Apache License, Version 2.0 (see LICENSE).

import 'dart:io';
import 'dart:typed_data';

import 'package:litert/litert.dart';
import 'package:path/path.dart' as p;
import 'package:test/test.dart';

String _fixturePath(String name) =>
    p.join(Directory.current.path, 'test', 'testdata', name);

Uint8List _fixtureBytes(String name) =>
    File(_fixturePath(name)).readAsBytesSync();

Environment _createSilentEnv() => Environment.create(
  const EnvironmentOptions(minLoggerSeverity: LiteRtLogSeverity.silent),
);

/// The number of threads of this process with the name [name], on Linux.
///
/// Threads may exit meanwhile, for example the ones of another test file, as
/// the test files run as isolates of one process.
int _threadsNamed(String name) {
  List<FileSystemEntity> tasks;
  for (var attempt = 0; ; attempt++) {
    try {
      tasks = Directory('/proc/self/task').listSync();
      break;
    } on FileSystemException {
      // A thread exited while listing them.
      if (attempt == 100) {
        rethrow;
      }
    }
  }
  var threads = 0;
  for (final task in tasks) {
    try {
      final taskName = File(p.join(task.path, 'comm')).readAsStringSync();
      if (taskName.trim() == name) {
        threads++;
      }
    } on FileSystemException {
      // The thread has exited.
    }
  }
  return threads;
}

/// The number of threads which a model compiled with [options] starts.
///
/// Linux only. A thread inherits the name of the thread which starts it, so
/// this renames the calling thread and counts the other threads with that
/// name while the model is alive. The threads of the other test files have
/// other names.
int _threadsOfModel(Environment env, CompiledModelOptions options) {
  const name = 'litert-test';
  final comm = File('/proc/thread-self/comm');
  final originalName = comm.readAsStringSync().trim();
  comm.writeAsStringSync(name);
  try {
    final model = CompiledModel.fromFile(
      _fixturePath('add_simple.tflite'),
      environment: env,
      options: options,
    );
    try {
      model.runFloat32([
        Float32List.fromList([1.0, 2.0, 3.0, 4.0]),
      ]);
      // Without the calling thread.
      return _threadsNamed(name) - 1;
    } finally {
      model.dispose();
    }
  } finally {
    comm.writeAsStringSync(originalName);
  }
}

void main() {
  group('Runtime ABI version', tags: ['tier1'], () {
    test('runtimeAbiVersion returns a valid version string', () {
      expect(runtimeAbiVersion, isNotEmpty);
      expect(runtimeAbiVersion, matches(RegExp(r'^\d+\.\d+\.\d+')));
    });
  });

  group('LiteRtStatus and LiteRtException', tags: ['tier1'], () {
    test('fromCode round-trips all enum values and descriptions', () {
      for (final status in LiteRtStatus.values) {
        expect(LiteRtStatus.fromCode(status.code), equals(status));
        expect(status.description, startsWith('kLiteRtStatus'));
      }
    });

    test('fromCode falls back to errorUnknown for unrecognized codes', () {
      expect(LiteRtStatus.fromCode(-1), equals(LiteRtStatus.errorUnknown));
      expect(LiteRtStatus.fromCode(999999), equals(LiteRtStatus.errorUnknown));
    });

    test('LiteRtException.toString formats with and without details', () {
      const withoutDetails = LiteRtException(
        status: LiteRtStatus.errorFileIO,
        rawCode: 500,
        operation: 'LiteRtCreateModelFromFile',
      );
      expect(
        withoutDetails.toString(),
        equals(
          'LiteRtException(LiteRtCreateModelFromFile failed with '
          'kLiteRtStatusErrorFileIO [500])',
        ),
      );

      const withDetails = LiteRtException(
        status: LiteRtStatus.errorInvalidArgument,
        rawCode: 1,
        operation: 'LiteRtRunCompiledModel',
        details: 'buffer mismatch',
      );
      expect(
        withDetails.toString(),
        equals(
          'LiteRtException(LiteRtRunCompiledModel failed with '
          'kLiteRtStatusErrorInvalidArgument [1]): buffer mismatch',
        ),
      );

      const withEmptyDetails = LiteRtException(
        status: LiteRtStatus.errorRuntimeFailure,
        rawCode: 3,
        operation: 'LiteRtRunCompiledModel',
        details: '',
      );
      expect(withEmptyDetails.toString(), isNot(endsWith(': ')));
    });
  });

  group('ElementType, TensorLayout, and TensorType', tags: ['tier1'], () {
    test('ElementType.fromNative round-trips all values and falls back', () {
      for (final type in ElementType.values) {
        expect(ElementType.fromNative(type.nativeValue), equals(type));
      }
      expect(ElementType.fromNative(-999), equals(ElementType.none));
      expect(ElementType.fromNative(9999), equals(ElementType.none));
      expect(ElementType.float32.byteSize, equals(4));
      expect(ElementType.float64.byteSize, equals(8));
      expect(ElementType.int8.byteSize, equals(1));
      expect(ElementType.int16.byteSize, equals(2));
      expect(ElementType.int4.byteSize, isNull);
      expect(ElementType.string.byteSize, isNull);
    });

    test(
      'TensorLayout supports static, dynamic, scalar, and strided shapes',
      () {
        final staticLayout = TensorLayout([2, 3, 4]);
        expect(staticLayout.rank, equals(3));
        expect(staticLayout.hasDynamicDimension, isFalse);
        expect(staticLayout.hasStrides, isFalse);
        expect(staticLayout.strides, isNull);
        expect(staticLayout.elementCount, equals(24));
        expect(staticLayout.toString(), equals('TensorLayout([2, 3, 4])'));

        final dynamicLayout = TensorLayout([-1, 2, 3]);
        expect(dynamicLayout.rank, equals(3));
        expect(dynamicLayout.hasDynamicDimension, isTrue);
        expect(dynamicLayout.elementCount, isNull);

        final scalar = TensorLayout(const []);
        expect(scalar.rank, equals(0));
        expect(scalar.hasDynamicDimension, isFalse);
        expect(scalar.elementCount, equals(1));

        final strided = TensorLayout([2, 4], strides: [4, 1]);
        expect(strided.hasStrides, isTrue);
        expect(strided.strides, equals([4, 1]));
        expect(
          strided.toString(),
          equals('TensorLayout(dimensions: [2, 4], strides: [4, 1])'),
        );

        expect(() => TensorLayout([2, 4], strides: [4]), throwsArgumentError);
      },
    );

    test('TensorLayout equality and hashCode', () {
      final a = TensorLayout([2, 3]);
      final b = TensorLayout([2, 3]);
      final c = TensorLayout([3, 2]);
      final d = TensorLayout([2, 3], strides: [3, 1]);
      final e = TensorLayout([2, 3], strides: [3, 1]);

      expect(a, equals(b));
      expect(a.hashCode, equals(b.hashCode));
      expect(a, isNot(equals(c)));
      expect(a, isNot(equals(d)));
      expect(d, equals(e));
      expect(d.hashCode, equals(e.hashCode));
    });

    test('TensorType byteSize, equality, and hashCode', () {
      final f32 = TensorType(
        elementType: ElementType.float32,
        layout: TensorLayout([2, 3]),
      );
      final f32Same = TensorType(
        elementType: ElementType.float32,
        layout: TensorLayout([2, 3]),
      );
      final i16 = TensorType(
        elementType: ElementType.int16,
        layout: TensorLayout([2, 3]),
      );
      final dyn = TensorType(
        elementType: ElementType.float32,
        layout: TensorLayout([-1, 3]),
      );
      final subByte = TensorType(
        elementType: ElementType.int4,
        layout: TensorLayout([8]),
      );

      expect(f32.byteSize, equals(24));
      expect(i16.byteSize, equals(12));
      expect(dyn.byteSize, isNull);
      expect(subByte.byteSize, isNull);

      expect(f32, equals(f32Same));
      expect(f32.hashCode, equals(f32Same.hashCode));
      expect(f32, isNot(equals(i16)));
      expect(f32.toString(), contains('float32'));
    });

    test('Quantization value classes equality and hashCode', () {
      expect(
        QuantizationType.fromNative(QuantizationType.perTensor.nativeValue),
        equals(QuantizationType.perTensor),
      );
      expect(
        QuantizationType.fromNative(999),
        equals(QuantizationType.unknown),
      );

      const pt1 = PerTensorQuantization(scale: 0.5, zeroPoint: -128);
      const pt2 = PerTensorQuantization(scale: 0.5, zeroPoint: -128);
      const pt3 = PerTensorQuantization(scale: 0.25, zeroPoint: 0);
      expect(pt1, equals(pt2));
      expect(pt1.hashCode, equals(pt2.hashCode));
      expect(pt1, isNot(equals(pt3)));

      final pc1 = PerChannelQuantization(
        scales: [0.1, 0.2],
        zeroPoints: [0, 1],
        quantizedDimension: 0,
      );
      final pc2 = PerChannelQuantization(
        scales: [0.1, 0.2],
        zeroPoints: [0, 1],
        quantizedDimension: 0,
      );
      expect(pc1, equals(pc2));
      expect(pc1.hashCode, equals(pc2.hashCode));
    });
  });

  group('Environment', tags: ['tier1'], () {
    test('create with default and explicit EnvironmentOptions', () {
      const optsA = EnvironmentOptions(
        minLoggerSeverity: LiteRtLogSeverity.silent,
        autoRegisterAccelerators: true,
      );
      const optsB = EnvironmentOptions(
        minLoggerSeverity: LiteRtLogSeverity.silent,
        autoRegisterAccelerators: true,
      );
      expect(optsA, equals(optsB));
      expect(optsA.hashCode, equals(optsB.hashCode));

      final env = Environment.create(optsA);
      try {
        expect(env.isDisposed, isFalse);
        expect(env.supportsFp16, isA<bool>());
        expect(env.hasGpuEnvironment, isA<bool>());
      } finally {
        env.dispose();
      }

      final envNoAuto = Environment.create(
        const EnvironmentOptions(
          minLoggerSeverity: LiteRtLogSeverity.silent,
          autoRegisterAccelerators: false,
        ),
      );
      try {
        expect(envNoAuto.isDisposed, isFalse);
        expect(envNoAuto.hasGpuEnvironment, isFalse);
      } finally {
        envNoAuto.dispose();
      }
    });

    test('acceleratorsToRegister sets the mask of its accelerators', () {
      int? mask({Set<Accelerator>? accelerators, bool? all}) =>
          EnvironmentOptions(
            acceleratorsToRegister: accelerators,
            autoRegisterAccelerators: all,
          ).autoRegisterAcceleratorsMask;

      // Not set: the LiteRT runtime default.
      expect(mask(), isNull);
      // kLiteRtHwAcceleratorCpu = 1, Gpu = 2, Npu = 4.
      expect(mask(accelerators: {}), equals(0));
      expect(mask(accelerators: {Accelerator.cpu}), equals(1));
      expect(mask(accelerators: {Accelerator.gpu}), equals(2));
      expect(mask(accelerators: {Accelerator.npu}), equals(4));
      expect(mask(accelerators: {Accelerator.cpu, Accelerator.gpu}), equals(3));
      expect(mask(accelerators: {Accelerator.cpu, Accelerator.npu}), equals(5));
      expect(mask(accelerators: {Accelerator.gpu, Accelerator.npu}), equals(6));
      expect(mask(accelerators: Accelerator.values.toSet()), equals(7));
      expect(mask(all: true), equals(7));
      expect(mask(all: false), equals(0));

      const optsA = EnvironmentOptions(
        acceleratorsToRegister: {Accelerator.cpu, Accelerator.gpu},
      );
      const optsB = EnvironmentOptions(
        acceleratorsToRegister: {Accelerator.gpu, Accelerator.cpu},
      );
      expect(optsA, equals(optsB));
      expect(optsA.hashCode, equals(optsB.hashCode));
      expect(
        optsA,
        isNot(
          equals(
            const EnvironmentOptions(acceleratorsToRegister: {Accelerator.cpu}),
          ),
        ),
      );
      expect(optsA, isNot(equals(const EnvironmentOptions())));
    });

    test('acceleratorsToRegister and autoRegisterAccelerators together throw '
        'ArgumentError', () {
      for (final all in [true, false]) {
        final options = EnvironmentOptions(
          minLoggerSeverity: LiteRtLogSeverity.silent,
          acceleratorsToRegister: const {Accelerator.cpu},
          autoRegisterAccelerators: all,
        );
        expect(() => options.autoRegisterAcceleratorsMask, throwsArgumentError);
        expect(() => Environment.create(options), throwsArgumentError);
      }
    });

    test('an environment which registers the CPU compiles for the CPU, and '
        'not for the GPU', () {
      final env = Environment.create(
        const EnvironmentOptions(
          minLoggerSeverity: LiteRtLogSeverity.silent,
          acceleratorsToRegister: {Accelerator.cpu},
        ),
      );
      try {
        expect(env.hasGpuEnvironment, isFalse);
        // With the CPU among them, the operations run on the CPU.
        for (final accelerators in [
          {Accelerator.cpu},
          {Accelerator.gpu, Accelerator.cpu},
        ]) {
          final model = CompiledModel.fromFile(
            _fixturePath('add_simple.tflite'),
            environment: env,
            options: CompiledModelOptions(accelerators: accelerators),
          );
          try {
            expect(
              model.runFloat32([
                Float32List.fromList([1.0, 2.0, 3.0, 4.0]),
              ]).single,
              equals([2.0, 4.0, 6.0, 8.0]),
              reason: '$accelerators',
            );
          } finally {
            model.dispose();
          }
        }

        // The GPU accelerator is not registered, whether it is bundled or
        // not.
        expect(
          () => CompiledModel.fromFile(
            _fixturePath('add_simple.tflite'),
            environment: env,
            options: CompiledModelOptions(accelerators: {Accelerator.gpu}),
          ),
          throwsA(
            isA<LiteRtException>().having(
              (e) => e.status,
              'status',
              LiteRtStatus.errorCompilation,
            ),
          ),
        );
      } finally {
        env.dispose();
      }
    });

    test('an environment which registers no accelerator still runs models', () {
      final env = Environment.create(
        const EnvironmentOptions(
          minLoggerSeverity: LiteRtLogSeverity.silent,
          acceleratorsToRegister: {},
        ),
      );
      try {
        final model = CompiledModel.fromFile(
          _fixturePath('add_simple.tflite'),
          environment: env,
        );
        try {
          expect(
            model.runFloat32([
              Float32List.fromList([1.0, 2.0, 3.0, 4.0]),
            ]).single,
            equals([2.0, 4.0, 6.0, 8.0]),
          );
        } finally {
          model.dispose();
        }
      } finally {
        env.dispose();
      }
    });

    test('dispose is idempotent and use-after-dispose throws StateError', () {
      final env = _createSilentEnv();
      expect(env.isDisposed, isFalse);
      env.dispose();
      expect(env.isDisposed, isTrue);
      // Second dispose must be a safe no-op.
      env.dispose();
      expect(env.isDisposed, isTrue);

      expect(() => env.pointer, throwsStateError);
      expect(() => env.supportsFp16, throwsStateError);
      expect(() => env.hasGpuEnvironment, throwsStateError);
    });
  });

  group('CpuOptions and CompiledModelOptions', tags: ['tier1'], () {
    test('CpuOptions.toToml serializes configured fields cleanly', () {
      expect(CpuOptions().toToml(), isEmpty);

      final opts = CpuOptions(
        numThreads: 4,
        kernelMode: CpuKernelMode.delegate,
        enableYnnpack: false,
        weightCacheFilePath: '/tmp/litert_weights.cache',
      );
      expect(
        opts.toToml(),
        equals(
          'kernel_mode = "delegate"\n'
          'enable_ynnpack = false\n'
          'num_threads = 4\n'
          'weight_cache_file_path = "/tmp/litert_weights.cache"\n',
        ),
      );

      final optsCopy = CpuOptions(
        numThreads: 4,
        kernelMode: CpuKernelMode.delegate,
        enableYnnpack: false,
        weightCacheFilePath: '/tmp/litert_weights.cache',
      );
      expect(opts, equals(optsCopy));
      expect(opts.hashCode, equals(optsCopy.hashCode));
    });

    test('CpuOptions validates numThreads and weightCacheFilePath', () {
      expect(() => CpuOptions(numThreads: 0), throwsArgumentError);
      expect(() => CpuOptions(numThreads: -2), throwsArgumentError);
      expect(
        () => CpuOptions(weightCacheFilePath: '/tmp/bad"quote'),
        throwsArgumentError,
      );
      expect(
        () => CpuOptions(weightCacheFilePath: '/tmp/bad\nnewline'),
        throwsArgumentError,
      );
      expect(
        () => CpuOptions(weightCacheFilePath: '/tmp/bad\rcarriage'),
        throwsArgumentError,
      );
    });

    test('CompiledModelOptions equality and runtime CPU kernel modes', () {
      final a = CompiledModelOptions(
        cpuOptions: CpuOptions(
          numThreads: 2,
          kernelMode: CpuKernelMode.delegate,
        ),
      );
      final b = CompiledModelOptions(
        cpuOptions: CpuOptions(
          numThreads: 2,
          kernelMode: CpuKernelMode.delegate,
        ),
      );
      expect(a, equals(b));
      expect(a.hashCode, equals(b.hashCode));

      final env = _createSilentEnv();
      try {
        final delegateModel = CompiledModel.fromFile(
          _fixturePath('add_simple.tflite'),
          environment: env,
          options: CompiledModelOptions(
            cpuOptions: CpuOptions(
              numThreads: 2,
              kernelMode: CpuKernelMode.delegate,
            ),
          ),
        );
        try {
          expect(delegateModel.isFullyAccelerated, isTrue);
          final out = delegateModel.runFloat32([
            Float32List.fromList([1.0, 2.0, 3.0, 4.0]),
          ]);
          expect(out.single, equals([2.0, 4.0, 6.0, 8.0]));
        } finally {
          delegateModel.dispose();
        }

        final builtinModel = CompiledModel.fromFile(
          _fixturePath('add_simple.tflite'),
          environment: env,
          options: CompiledModelOptions(
            cpuOptions: CpuOptions(
              numThreads: 2,
              kernelMode: CpuKernelMode.builtin,
            ),
          ),
        );
        try {
          expect(builtinModel.isFullyAccelerated, isFalse);
          final out = builtinModel.runFloat32([
            Float32List.fromList([1.0, 2.0, 3.0, 4.0]),
          ]);
          expect(out.single, equals([2.0, 4.0, 6.0, 8.0]));
        } finally {
          builtinModel.dispose();
        }
      } finally {
        env.dispose();
      }
    });

    test(
      'CpuOptions.numThreads sets the number of threads',
      skip: Platform.isLinux ? false : 'Counts the threads through /proc.',
      () {
        final env = _createSilentEnv();
        try {
          // XNNPACK starts one thread less, as the calling thread works too.
          for (final numThreads in [1, 4, 2]) {
            expect(
              _threadsOfModel(
                env,
                CompiledModelOptions(
                  cpuOptions: CpuOptions(numThreads: numThreads),
                ),
              ),
              equals(numThreads - 1),
              reason: 'numThreads: $numThreads',
            );
          }
        } finally {
          env.dispose();
        }
      },
    );

    test('opaqueOptions sets the CPU options under either identifier', () {
      // LiteRT 2.4.0 and 2.4.1 read 'cpu_options', the others 'xnnpack'.
      const payload = 'kernel_mode = "builtin"\n';
      final env = _createSilentEnv();
      try {
        for (final opaqueOptions in [
          {'xnnpack': payload},
          {'cpu_options': payload},
          {'xnnpack': payload, 'cpu_options': payload},
        ]) {
          final model = CompiledModel.fromFile(
            _fixturePath('add_simple.tflite'),
            environment: env,
            options: CompiledModelOptions(opaqueOptions: opaqueOptions),
          );
          try {
            expect(
              model.isFullyAccelerated,
              isFalse,
              reason: 'opaqueOptions: $opaqueOptions',
            );
          } finally {
            model.dispose();
          }
        }
      } finally {
        env.dispose();
      }
    });

    test('CompiledModelOptions rejects CPU options given twice', () {
      for (final identifier in ['xnnpack', 'cpu_options']) {
        expect(
          () => CompiledModelOptions(
            cpuOptions: CpuOptions(numThreads: 2),
            opaqueOptions: {identifier: 'num_threads = 4\n'},
          ),
          throwsArgumentError,
        );
        // CPU options without a field attach nothing.
        expect(
          CompiledModelOptions(
            cpuOptions: CpuOptions(),
            opaqueOptions: {identifier: 'num_threads = 4\n'},
          ).opaqueOptions,
          hasLength(1),
        );
      }
    });
  });

  group('Model loading, introspection, and lifecycle', tags: ['tier1'], () {
    test('fromFile and fromBuffer expose identical signature metadata', () {
      final env = _createSilentEnv();
      try {
        final fromFile = Model.fromFile(
          _fixturePath('reverse_signature_model.tflite'),
          environment: env,
        );
        final fromBuffer = Model.fromBuffer(
          _fixtureBytes('reverse_signature_model.tflite'),
          environment: env,
        );
        try {
          expect(fromFile.signatures, equals(fromBuffer.signatures));
          expect(fromFile.signatures, hasLength(1));

          final sig = fromFile.signature();
          expect(sig.key, equals('serving_default'));
          expect(fromFile.signature('serving_default'), equals(sig));
          expect(sig.inputs.map((t) => t.name), equals(['y', 'x']));
          expect(sig.outputs.map((t) => t.name), equals(['sum', 'prod']));
          expect(
            () => fromFile.signature('does_not_exist'),
            throwsArgumentError,
          );
          expect(fromFile.metadata('nonexistent_metadata_key'), isNull);
        } finally {
          fromBuffer.dispose();
          fromFile.dispose();
        }
        // Caller-owned environment must still be alive.
        expect(env.isDisposed, isFalse);
      } finally {
        env.dispose();
      }
    });

    test('invalid file, empty buffer, and corrupt buffer throw errors', () {
      final env = _createSilentEnv();
      try {
        expect(
          () => Model.fromFile(
            _fixturePath('definitely_missing_model.tflite'),
            environment: env,
          ),
          throwsA(isA<LiteRtException>()),
        );
        expect(
          () => Model.fromBuffer(Uint8List(0), environment: env),
          throwsArgumentError,
        );
        expect(
          () => Model.fromBuffer(
            Uint8List.fromList([1, 2, 3, 4, 5, 6, 7, 8]),
            environment: env,
          ),
          throwsA(isA<LiteRtException>()),
        );
      } finally {
        env.dispose();
      }
    });

    test('dispose is idempotent and use-after-dispose throws StateError', () {
      final env = _createSilentEnv();
      try {
        final model = Model.fromFile(
          _fixturePath('add_simple.tflite'),
          environment: env,
        );
        expect(model.isDisposed, isFalse);
        model.dispose();
        expect(model.isDisposed, isTrue);
        model.dispose();
        expect(model.isDisposed, isTrue);

        expect(() => model.pointer, throwsStateError);
        expect(() => model.environment, throwsStateError);
        expect(() => model.signatures, throwsStateError);
        expect(model.signature, throwsStateError);
        expect(() => model.metadata('any'), throwsStateError);
      } finally {
        env.dispose();
      }
    });
  });

  group('TensorBuffer', tags: ['tier1'], () {
    late Environment env;

    setUp(() {
      env = _createSilentEnv();
    });

    tearDown(() {
      env.dispose();
    });

    test('managed allocation, properties, and argument validation', () {
      final type = TensorType(
        elementType: ElementType.float32,
        layout: TensorLayout([2, 3]),
      );
      final buffer = TensorBuffer.managed(env, type);
      try {
        expect(buffer.isDisposed, isFalse);
        expect(buffer.bufferType, equals(TensorBufferType.hostMemory));
        expect(buffer.tensorType, equals(type));
        expect(buffer.packedSize, equals(24));
        expect(buffer.size, greaterThanOrEqualTo(24));
      } finally {
        buffer.dispose();
      }

      // Dynamic shape without explicit bufferSize throws ArgumentError.
      final dynamicType = TensorType(
        elementType: ElementType.float32,
        layout: TensorLayout([-1, 3]),
      );
      expect(() => TensorBuffer.managed(env, dynamicType), throwsArgumentError);
      expect(
        () => TensorBuffer.managed(env, type, bufferSize: -1),
        throwsArgumentError,
      );
    });

    test(
      'withLockedBytes reads/writes and unlocks even when callback throws',
      () {
        final buffer = TensorBuffer.managed(
          env,
          TensorType(elementType: ElementType.uint8, layout: TensorLayout([4])),
        );
        try {
          buffer.withLockedBytes(TensorBufferLockMode.write, (bytes) {
            bytes.setAll(0, [10, 20, 30, 40]);
          });
          expect(buffer.readBytes(), equals([10, 20, 30, 40]));

          // Throwing inside the callback must still unlock the native buffer.
          expect(
            () => buffer.withLockedBytes(TensorBufferLockMode.write, (bytes) {
              bytes[0] = 99;
              throw const FormatException('simulated callback failure');
            }),
            throwsFormatException,
          );

          // Buffer must be unlocked and usable for subsequent lock operations.
          final afterThrow = buffer.withLockedBytes(
            TensorBufferLockMode.read,
            Uint8List.fromList,
          );
          expect(afterThrow, equals([99, 20, 30, 40]));
        } finally {
          buffer.dispose();
        }
      },
    );

    test('typed read/write round-trips for all numeric element types', () {
      void checkRoundTrip<T extends TypedData>({
        required ElementType elementType,
        required int count,
        required void Function(TensorBuffer buf) write,
        required List<num> Function(TensorBuffer buf) read,
        required List<num> expected,
      }) {
        final buf = TensorBuffer.managed(
          env,
          TensorType(elementType: elementType, layout: TensorLayout([count])),
        );
        try {
          write(buf);
          expect(read(buf), equals(expected));
        } finally {
          buf.dispose();
        }
      }

      checkRoundTrip<Float32List>(
        elementType: ElementType.float32,
        count: 4,
        write: (b) =>
            b.writeFloat32(Float32List.fromList([-1.5, 0.0, 2.25, 42.0])),
        read: (b) => b.readFloat32(),
        expected: [-1.5, 0.0, 2.25, 42.0],
      );
      checkRoundTrip<Float64List>(
        elementType: ElementType.float64,
        count: 3,
        write: (b) => b.writeFloat64(
          Float64List.fromList([-3.141592653589793, 0.0, 1e100]),
        ),
        read: (b) => b.readFloat64(),
        expected: [-3.141592653589793, 0.0, 1e100],
      );
      checkRoundTrip<Int32List>(
        elementType: ElementType.int32,
        count: 4,
        write: (b) =>
            b.writeInt32(Int32List.fromList([-2147483648, -1, 0, 2147483647])),
        read: (b) => b.readInt32(),
        expected: [-2147483648, -1, 0, 2147483647],
      );
      checkRoundTrip<Int64List>(
        elementType: ElementType.int64,
        count: 3,
        write: (b) => b.writeInt64(
          Int64List.fromList([-1000000000000, 0, 1000000000000]),
        ),
        read: (b) => b.readInt64(),
        expected: [-1000000000000, 0, 1000000000000],
      );
      checkRoundTrip<Int16List>(
        elementType: ElementType.int16,
        count: 4,
        write: (b) => b.writeInt16(Int16List.fromList([-32768, -1, 0, 32767])),
        read: (b) => b.readInt16(),
        expected: [-32768, -1, 0, 32767],
      );
      checkRoundTrip<Uint16List>(
        elementType: ElementType.uint16,
        count: 4,
        write: (b) => b.writeUint16(Uint16List.fromList([0, 1, 1024, 65535])),
        read: (b) => b.readUint16(),
        expected: [0, 1, 1024, 65535],
      );
      checkRoundTrip<Int8List>(
        elementType: ElementType.int8,
        count: 4,
        write: (b) => b.writeInt8(Int8List.fromList([-128, -1, 0, 127])),
        read: (b) => b.readInt8(),
        expected: [-128, -1, 0, 127],
      );
      checkRoundTrip<Uint8List>(
        elementType: ElementType.uint8,
        count: 4,
        write: (b) => b.writeUint8(Uint8List.fromList([0, 1, 128, 255])),
        read: (b) => b.readUint8(),
        expected: [0, 1, 128, 255],
      );

      // writeTypedData respects TypedData offsetInBytes (sublist view).
      final backing = Float32List.fromList([99.0, 1.0, 2.0, 3.0, 88.0]);
      final slice = Float32List.sublistView(backing, 1, 4);
      final sliceBuf = TensorBuffer.managed(
        env,
        TensorType(elementType: ElementType.float32, layout: TensorLayout([3])),
      );
      try {
        sliceBuf.writeTypedData(slice);
        expect(sliceBuf.readFloat32(), equals([1.0, 2.0, 3.0]));
      } finally {
        sliceBuf.dispose();
      }
    });

    test('wrong byte size throws ArgumentError', () {
      final buf = TensorBuffer.managed(
        env,
        TensorType(elementType: ElementType.float32, layout: TensorLayout([4])),
      );
      try {
        expect(() => buf.writeBytes(Uint8List(12)), throwsArgumentError);
        expect(() => buf.writeBytes(Uint8List(20)), throwsArgumentError);
        expect(
          () => buf.writeFloat32(Float32List.fromList([1.0, 2.0])),
          throwsArgumentError,
        );
        expect(
          () => buf.writeTypedData(Int32List.fromList([1, 2, 3])),
          throwsArgumentError,
        );
      } finally {
        buf.dispose();
      }
    });

    test('dispose is idempotent and use-after-dispose throws StateError', () {
      final buf = TensorBuffer.managed(
        env,
        TensorType(elementType: ElementType.float32, layout: TensorLayout([2])),
      );
      buf.dispose();
      expect(buf.isDisposed, isTrue);
      buf.dispose();
      expect(buf.isDisposed, isTrue);

      expect(() => buf.pointer, throwsStateError);
      expect(() => buf.tensorType, throwsStateError);
      expect(() => buf.bufferType, throwsStateError);
      expect(() => buf.size, throwsStateError);
      expect(() => buf.packedSize, throwsStateError);
      expect(buf.readBytes, throwsStateError);
      expect(() => buf.writeBytes(Uint8List(8)), throwsStateError);
      expect(
        () => buf.withLockedBytes(TensorBufferLockMode.read, (_) {}),
        throwsStateError,
      );
    });
  });

  group('Real model inference on .tflite fixtures', tags: ['tier1'], () {
    late Environment env;

    setUp(() {
      env = _createSilentEnv();
    });

    tearDown(() {
      env.dispose();
    });

    test(
      'add_simple.tflite fromFile, fromBuffer, one-shot, and reusable buffers',
      () {
        final fileModel = CompiledModel.fromFile(
          _fixturePath('add_simple.tflite'),
          environment: env,
        );
        final bufModel = CompiledModel.fromBuffer(
          _fixtureBytes('add_simple.tflite'),
          environment: env,
        );
        try {
          // One-shot runFloat32 from file and buffer produce identical results.
          final input = Float32List.fromList([1.0, -2.5, 3.25, 10.0]);
          final expected = [2.0, -5.0, 6.5, 20.0];

          expect(fileModel.runFloat32([input]).single, equals(expected));
          expect(bufModel.runFloat32([input]).single, equals(expected));

          // One-shot runBytes.
          final rawOutputs = fileModel.runBytes([input]);
          expect(rawOutputs, hasLength(1));
          expect(rawOutputs.single.buffer.asFloat32List(), equals(expected));

          // Multiple sequential runs reusing the same TensorBuffers.
          final inputs = fileModel.createInputBuffers();
          final outputs = fileModel.createOutputBuffers();
          try {
            for (final scale in [1.0, 2.0, -5.0, 100.0]) {
              inputs.single.writeFloat32(
                Float32List.fromList([
                  1.0 * scale,
                  2.0 * scale,
                  3.0 * scale,
                  4.0 * scale,
                ]),
              );
              fileModel.run(inputs: inputs, outputs: outputs);
              expect(
                outputs.single.readFloat32(),
                equals([2.0 * scale, 4.0 * scale, 6.0 * scale, 8.0 * scale]),
              );
            }
          } finally {
            for (final b in [...inputs, ...outputs]) {
              b.dispose();
            }
          }
        } finally {
          bufModel.dispose();
          fileModel.dispose();
        }
      },
    );

    test('add_cst.tflite adds constant [1, 2, 3, 4] to input', () {
      final model = CompiledModel.fromFile(
        _fixturePath('add_cst.tflite'),
        environment: env,
      );
      try {
        final sig = model.signature();
        expect(sig.inputs.single.type!.layout.dimensions, equals([4]));
        expect(sig.outputs.single.type!.layout.dimensions, equals([4]));

        expect(
          model.runFloat32([
            Float32List.fromList([0.0, 0.0, 0.0, 0.0]),
          ]).single,
          equals([1.0, 2.0, 3.0, 4.0]),
        );
        expect(
          model.runFloat32([
            Float32List.fromList([1.5, -2.0, 3.5, 10.0]),
          ]).single,
          equals([2.5, 0.0, 6.5, 14.0]),
        );
      } finally {
        model.dispose();
      }
    });

    test(
      'simple_multi_op.tflite signature and exact computation (32 * x^4)',
      () {
        final model = CompiledModel.fromFile(
          _fixturePath('simple_multi_op.tflite'),
          environment: env,
        );
        try {
          final sig = model.signature();
          expect(sig.inputs, hasLength(1));
          expect(sig.outputs, hasLength(1));
          expect(sig.inputs.single.name, equals('arg0'));
          expect(sig.outputs.single.name, equals('tfl.add1'));
          expect(sig.inputs.single.type!.layout.dimensions, equals([2, 2]));

          expect(
            model.runFloat32([
              Float32List.fromList([1.0, 2.0, 3.0, 4.0]),
            ]).single,
            equals([32.0, 512.0, 2592.0, 8192.0]),
          );
          expect(
            model.runFloat32([
              Float32List.fromList([0.5, -1.0, 0.0, 2.0]),
            ]).single,
            equals([2.0, 32.0, 0.0, 512.0]),
          );
        } finally {
          model.dispose();
        }
      },
    );

    test(
      'dynamic_add_model.tflite resizes across shapes and runs accurately',
      tags: ['tier2'],
      () {
        final model = CompiledModel.fromFile(
          _fixturePath('dynamic_add_model.tflite'),
          environment: env,
        );
        try {
          final sig = model.signature();
          expect(sig.inputs, hasLength(2));
          expect(sig.inputs[0].type!.layout.hasDynamicDimension, isTrue);
          expect(sig.inputs[0].type!.layout.dimensions, equals([-1, 2, 3]));
          expect(sig.inputs[1].type!.layout.hasDynamicDimension, isTrue);

          // First dynamic shape: [2, 2, 3] (12 elements).
          model.resizeInputTensor(0, [2, 2, 3]);
          model.resizeInputTensor(1, [2, 2, 3]);
          expect(model.inputTensorLayout(0), equals(TensorLayout([2, 2, 3])));
          expect(model.inputTensorLayout(1), equals(TensorLayout([2, 2, 3])));
          expect(
            model.outputTensorLayouts(),
            equals([
              TensorLayout([2, 2, 3]),
            ]),
          );

          final inputs1 = model.createInputBuffers();
          final outputs1 = model.createOutputBuffers();
          try {
            final a1 = Float32List.fromList(
              List.generate(12, (i) => i.toDouble()),
            );
            final b1 = Float32List.fromList(
              List.generate(12, (i) => (i * 10).toDouble()),
            );
            inputs1[0].writeFloat32(a1);
            inputs1[1].writeFloat32(b1);
            model.run(inputs: inputs1, outputs: outputs1);
            expect(
              outputs1.single.readFloat32(),
              equals(List.generate(12, (i) => (i * 11).toDouble())),
            );
          } finally {
            for (final b in [...inputs1, ...outputs1]) {
              b.dispose();
            }
          }

          // Second dynamic shape: [4, 2, 3] (24 elements).
          model.resizeInputTensor(0, [4, 2, 3]);
          model.resizeInputTensor(1, [4, 2, 3]);
          expect(model.inputTensorLayout(0), equals(TensorLayout([4, 2, 3])));
          expect(
            model.outputTensorLayouts(),
            equals([
              TensorLayout([4, 2, 3]),
            ]),
          );

          final inputs2 = model.createInputBuffers();
          final outputs2 = model.createOutputBuffers();
          try {
            final a2 = Float32List.fromList(
              List.generate(24, (i) => (i + 1).toDouble()),
            );
            final b2 = Float32List.fromList(List.filled(24, 0.5));
            inputs2[0].writeFloat32(a2);
            inputs2[1].writeFloat32(b2);
            model.run(inputs: inputs2, outputs: outputs2);
            expect(
              outputs2.single.readFloat32(),
              equals(List.generate(24, (i) => i + 1.5)),
            );
          } finally {
            for (final b in [...inputs2, ...outputs2]) {
              b.dispose();
            }
          }
        } finally {
          model.dispose();
        }
      },
    );

    test(
      'reverse_signature_model.tflite signature inspection and execution',
      () {
        final model = CompiledModel.fromFile(
          _fixturePath('reverse_signature_model.tflite'),
          environment: env,
        );
        try {
          final sig = model.signature('serving_default');
          expect(sig.inputs.map((t) => t.name), equals(['y', 'x']));
          expect(sig.outputs.map((t) => t.name), equals(['sum', 'prod']));
          expect(sig.inputs[0].type!.layout.dimensions, equals([1, 8]));

          final y = Float32List.fromList([1, 2, 3, 4, 5, 6, 7, 8]);
          final x = Float32List.fromList([10, 20, 30, 40, 50, 60, 70, 80]);
          final outs = model.runFloat32([
            y,
            x,
          ], signatureKey: 'serving_default');
          expect(outs, hasLength(2));
          expect(outs[0], equals([11, 22, 33, 44, 55, 66, 77, 88]));
          expect(outs[1], equals([10, 40, 90, 160, 250, 360, 490, 640]));
        } finally {
          model.dispose();
        }
      },
    );

    test(
      'single_add_default_a8w8_recipe_quantized.tflite quantization and execution',
      tags: ['tier2'],
      () {
        final model = CompiledModel.fromFile(
          _fixturePath('single_add_default_a8w8_recipe_quantized.tflite'),
          environment: env,
        );
        try {
          final sig = model.signature('serving_default');
          expect(sig.inputs, hasLength(2));
          expect(sig.outputs, hasLength(1));

          for (final tensor in [...sig.inputs, ...sig.outputs]) {
            expect(tensor.type!.elementType, equals(ElementType.int8));
            expect(tensor.quantizationType, equals(QuantizationType.perTensor));
            expect(tensor.perTensorQuantization, isNotNull);
            expect(tensor.perTensorQuantization!.scale, greaterThan(0.0));
            expect(tensor.perTensorQuantization!.zeroPoint, equals(-128));
            expect(tensor.perChannelQuantization, isNull);
          }

          model.resizeInputTensor(0, [1, 32, 32]);
          model.resizeInputTensor(1, [1, 32, 32]);

          final inputs = model.createInputBuffers();
          final outputs = model.createOutputBuffers();
          try {
            const count = 32 * 32;
            // Zero-point (-128) represents real 0.0 -> 0.0 + 0.0 = 0.0 (-128).
            inputs[0].writeInt8(Int8List(count)..fillRange(0, count, -128));
            inputs[1].writeInt8(Int8List(count)..fillRange(0, count, -128));
            model.run(inputs: inputs, outputs: outputs);
            final zeroOut = outputs.single.readInt8();
            expect(zeroOut, hasLength(count));
            expect(zeroOut.every((v) => v == -128), isTrue);

            // Quantized 0 on both inputs (~0.5016 + ~0.5016 = ~1.0032).
            final in0Q = sig.inputs[0].perTensorQuantization!;
            final in1Q = sig.inputs[1].perTensorQuantization!;
            final outQ = sig.outputs.single.perTensorQuantization!;
            final expectedReal =
                (0 - in0Q.zeroPoint) * in0Q.scale +
                (0 - in1Q.zeroPoint) * in1Q.scale;
            final expectedQuant =
                (expectedReal / outQ.scale).round() + outQ.zeroPoint;

            inputs[0].writeInt8(Int8List(count));
            inputs[1].writeInt8(Int8List(count));
            model.run(inputs: inputs, outputs: outputs);
            final sumOut = outputs.single.readInt8();
            expect(sumOut.every((v) => (v - expectedQuant).abs() <= 1), isTrue);
          } finally {
            for (final b in [...inputs, ...outputs]) {
              b.dispose();
            }
          }
        } finally {
          model.dispose();
        }
      },
    );

    test(
      'simple_quantized_ops.tflite int16 quantization metadata and execution',
      tags: ['tier2'],
      () {
        final model = CompiledModel.fromFile(
          _fixturePath('simple_quantized_ops.tflite'),
          environment: env,
        );
        try {
          final sig = model.signature('default');
          expect(sig.inputs, hasLength(2));
          expect(sig.outputs, hasLength(1));

          for (final tensor in [...sig.inputs, ...sig.outputs]) {
            expect(tensor.type!.elementType, equals(ElementType.int16));
            expect(tensor.type!.layout.dimensions, equals([8, 100, 32, 4]));
            expect(tensor.quantizationType, equals(QuantizationType.perTensor));
            expect(tensor.perTensorQuantization, isNotNull);
            expect(tensor.perTensorQuantization!.scale, greaterThan(0.0));
            expect(tensor.perTensorQuantization!.zeroPoint, equals(0));
          }

          final inputs = model.createInputBuffers();
          final outputs = model.createOutputBuffers();
          try {
            const count = 8 * 100 * 32 * 4;
            // All-zero inputs produce zero output.
            inputs[0].writeInt16(Int16List(count));
            inputs[1].writeInt16(Int16List(count));
            model.run(inputs: inputs, outputs: outputs);
            final zeroOut = outputs.single.readInt16();
            expect(zeroOut, hasLength(count));
            expect(zeroOut.every((v) => v == 0), isTrue);

            // Non-zero constant inputs produce uniform non-zero quantized output.
            inputs[0].writeInt16(Int16List(count)..fillRange(0, count, 1000));
            inputs[1].writeInt16(Int16List(count)..fillRange(0, count, 2000));
            model.run(inputs: inputs, outputs: outputs);
            final nonZeroOut = outputs.single.readInt16();
            expect(nonZeroOut, hasLength(count));
            expect(nonZeroOut.every((v) => v == 823), isTrue);
          } finally {
            for (final b in [...inputs, ...outputs]) {
              b.dispose();
            }
          }
        } finally {
          model.dispose();
        }
      },
    );
  });

  group('CompiledModel ownership, introspection, and errors', tags: ['tier2'], () {
    test(
      'CompiledModel.fromModel does not dispose externally owned Model or Environment',
      () {
        final env = _createSilentEnv();
        final model = Model.fromFile(
          _fixturePath('add_simple.tflite'),
          environment: env,
        );
        try {
          final compiled1 = CompiledModel.fromModel(model, environment: env);
          final out1 = compiled1.runFloat32([
            Float32List.fromList([2.0, 4.0, 6.0, 8.0]),
          ]);
          expect(out1.single, equals([4.0, 8.0, 12.0, 16.0]));

          compiled1.dispose();
          expect(compiled1.isDisposed, isTrue);
          expect(model.isDisposed, isFalse);
          expect(env.isDisposed, isFalse);

          // The externally owned Model and Environment remain usable.
          final compiled2 = CompiledModel.fromModel(model);
          try {
            final out2 = compiled2.runFloat32([
              Float32List.fromList([3.0, 5.0, 7.0, 9.0]),
            ]);
            expect(out2.single, equals([6.0, 10.0, 14.0, 18.0]));
          } finally {
            compiled2.dispose();
          }
          expect(model.isDisposed, isFalse);
          expect(env.isDisposed, isFalse);
        } finally {
          model.dispose();
          expect(env.isDisposed, isFalse);
          env.dispose();
          expect(env.isDisposed, isTrue);
        }
      },
    );

    test(
      'lastInferenceDuration, isFullyAccelerated, and buffer requirements',
      () {
        final env = _createSilentEnv();
        try {
          final compiled = CompiledModel.fromFile(
            _fixturePath('add_simple.tflite'),
            environment: env,
          );
          try {
            expect(compiled.isFullyAccelerated, isA<bool>());
            expect(compiled.lastInferenceDuration, isNull);

            final inReq = compiled.inputBufferRequirements(0);
            final outReq = compiled.outputBufferRequirements(0);
            expect(inReq.bufferSize, equals(16));
            expect(inReq.alignment, greaterThan(0));
            expect(inReq.supportedTypes, contains(TensorBufferType.hostMemory));
            expect(inReq, equals(outReq));
            expect(inReq.hashCode, equals(outReq.hashCode));

            compiled.runFloat32([
              Float32List.fromList([1.0, 2.0, 3.0, 4.0]),
            ]);
            final duration = compiled.lastInferenceDuration;
            expect(duration, isNotNull);
            expect(duration!, greaterThanOrEqualTo(Duration.zero));
          } finally {
            compiled.dispose();
          }
        } finally {
          env.dispose();
        }
      },
    );

    test(
      'error paths for wrong buffer counts, disposed buffers, and invalid indices',
      () {
        final env = _createSilentEnv();
        try {
          final compiled = CompiledModel.fromFile(
            _fixturePath('add_simple.tflite'),
            environment: env,
          );
          final inputs = compiled.createInputBuffers();
          final outputs = compiled.createOutputBuffers();
          try {
            // Wrong input count in one-shot helpers.
            expect(() => compiled.runFloat32([]), throwsArgumentError);
            expect(
              () => compiled.runFloat32([Float32List(4), Float32List(4)]),
              throwsArgumentError,
            );
            expect(() => compiled.runBytes([]), throwsArgumentError);

            // Wrong input/output count in run().
            expect(
              () => compiled.run(inputs: [], outputs: outputs),
              throwsA(isA<LiteRtException>()),
            );
            expect(
              () => compiled.run(inputs: inputs, outputs: []),
              throwsA(isA<LiteRtException>()),
            );

            // Invalid signature or tensor indices.
            expect(() => compiled.inputBufferRequirements(1), throwsRangeError);
            expect(
              () => compiled.outputBufferRequirements(-1),
              throwsRangeError,
            );
            expect(
              () => compiled.inputBufferRequirements(0, signatureIndex: 5),
              throwsRangeError,
            );
            expect(
              () =>
                  compiled.inputBufferRequirements(0, signatureKey: 'missing'),
              throwsArgumentError,
            );

            // Disposed input buffer throws StateError.
            inputs.single.dispose();
            expect(
              () => compiled.run(inputs: inputs, outputs: outputs),
              throwsStateError,
            );

            // Disposed output buffer throws StateError.
            final freshInputs = compiled.createInputBuffers();
            try {
              outputs.single.dispose();
              expect(
                () => compiled.run(inputs: freshInputs, outputs: outputs),
                throwsStateError,
              );
            } finally {
              for (final b in freshInputs) {
                b.dispose();
              }
            }
          } finally {
            for (final b in [...inputs, ...outputs]) {
              b.dispose();
            }
            compiled.dispose();
          }
        } finally {
          env.dispose();
        }
      },
    );

    test('dispose is idempotent and use-after-dispose throws StateError', () {
      final env = _createSilentEnv();
      try {
        final compiled = CompiledModel.fromFile(
          _fixturePath('add_simple.tflite'),
          environment: env,
        );
        compiled.dispose();
        expect(compiled.isDisposed, isTrue);
        compiled.dispose();
        expect(compiled.isDisposed, isTrue);

        expect(() => compiled.pointer, throwsStateError);
        expect(() => compiled.signatures, throwsStateError);
        expect(compiled.signature, throwsStateError);
        expect(() => compiled.isFullyAccelerated, throwsStateError);
        expect(() => compiled.lastInferenceDuration, throwsStateError);
        expect(() => compiled.inputBufferRequirements(0), throwsStateError);
        expect(() => compiled.outputBufferRequirements(0), throwsStateError);
        expect(() => compiled.createInputBuffer(0), throwsStateError);
        expect(() => compiled.createOutputBuffer(0), throwsStateError);
        expect(compiled.createInputBuffers, throwsStateError);
        expect(compiled.createOutputBuffers, throwsStateError);
        expect(() => compiled.resizeInputTensor(0, [2, 2]), throwsStateError);
        expect(() => compiled.inputTensorLayout(0), throwsStateError);
        expect(compiled.outputTensorLayouts, throwsStateError);
        expect(() => compiled.run(inputs: [], outputs: []), throwsStateError);
        expect(() => compiled.runBytes([]), throwsStateError);
        expect(() => compiled.runFloat32([]), throwsStateError);
      } finally {
        env.dispose();
      }
    });
  });
}
