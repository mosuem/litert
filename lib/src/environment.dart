// Copyright (c) 2026, Moritz and litert Dart package contributors.
// Licensed under the Apache License, Version 2.0 (see LICENSE).

import 'dart:ffi' as ffi;

import 'package:ffi/ffi.dart';
import 'package:meta/meta.dart';

import 'bindings/litert_bindings.g.dart' as bindings;
import 'options.dart' show Accelerator;
import 'status.dart';

/// Returns the ABI version string of the loaded LiteRT native runtime.
String get runtimeAbiVersion {
  return using((arena) {
    final outPtr = arena<ffi.Pointer<ffi.Char>>();
    checkLiteRtStatus(
      bindings.LiteRtGetRuntimeAbiVersion(outPtr),
      'LiteRtGetRuntimeAbiVersion',
    );
    final strPtr = outPtr.value;
    if (strPtr == ffi.nullptr) {
      return '';
    }
    return strPtr.cast<Utf8>().toDartString();
  });
}

/// Minimum severity threshold for LiteRT runtime logging.
///
/// Values match `LiteRtLogSeverity` in LiteRT's `litert_logging.h`.
enum LiteRtLogSeverity {
  /// Debug log messages (`kLiteRtLogSeverityDebug = -1`).
  debug(-1),

  /// Verbose log messages (`kLiteRtLogSeverityVerbose = 0`).
  verbose(0),

  /// Informational log messages (`kLiteRtLogSeverityInfo = 1`).
  info(1),

  /// Warning log messages (`kLiteRtLogSeverityWarning = 2`).
  warning(2),

  /// Error log messages (`kLiteRtLogSeverityError = 3`).
  error(3),

  /// Suppress all log output (`kLiteRtLogSeveritySilent = 4`).
  silent(4);

  const LiteRtLogSeverity(this.nativeValue);

  /// The integer value expected by `kLiteRtEnvOptionTagMinLoggerSeverity`.
  final int nativeValue;
}

/// Configuration options for creating a LiteRT [Environment].
@immutable
final class EnvironmentOptions {
  /// Creates an [EnvironmentOptions] instance.
  const EnvironmentOptions({
    this.compilerPluginLibraryDir,
    this.dispatchLibraryDir,
    this.compilerCacheDir,
    this.runtimeLibraryDir,
    this.autoRegisterAccelerators,
    this.acceleratorsToRegister,
    this.minLoggerSeverity,
  });

  /// Directory containing LiteRT compiler plugin shared libraries.
  final String? compilerPluginLibraryDir;

  /// Directory containing LiteRT dispatch shared libraries.
  final String? dispatchLibraryDir;

  /// Directory used for caching compiled model artifacts.
  final String? compilerCacheDir;

  /// Directory containing LiteRT runtime libraries.
  final String? runtimeLibraryDir;

  /// Whether to automatically register available hardware accelerators when
  /// creating the environment.
  ///
  /// When `false`, sets `kLiteRtEnvOptionTagAutoRegisterAccelerators` to
  /// `kLiteRtHwAcceleratorNone` (`0`). When `true`, enables CPU, GPU, and NPU
  /// auto-registration. When `null`, uses the LiteRT runtime default.
  ///
  /// To register some of them, use [acceleratorsToRegister] instead.
  final bool? autoRegisterAccelerators;

  /// The hardware accelerators to register when creating the environment.
  ///
  /// Sets `kLiteRtEnvOptionTagAutoRegisterAccelerators` to their bitmask. An
  /// empty set registers none, like `autoRegisterAccelerators: false`. When
  /// `null`, [autoRegisterAccelerators] applies, and if that is `null` as
  /// well, the LiteRT runtime default, which registers all of them.
  ///
  /// LiteRT looks for the GPU and NPU accelerators when it registers them,
  /// which takes a few milliseconds for the first environment of a process,
  /// and logs a warning for each one it does not find. An environment for
  /// models which run on the CPU avoids both with `{Accelerator.cpu}`.
  ///
  /// A model can only be compiled for the GPU or the NPU in an environment
  /// which has registered them. Without [Accelerator.cpu], models still run on
  /// the CPU, but without XNNPACK, which is much slower.
  ///
  /// [Environment.create] throws an [ArgumentError] if both this and
  /// [autoRegisterAccelerators] are set.
  final Set<Accelerator>? acceleratorsToRegister;

  /// The bitmask of `LiteRtHwAccelerators` for
  /// `kLiteRtEnvOptionTagAutoRegisterAccelerators`, from
  /// [acceleratorsToRegister] or [autoRegisterAccelerators], or `null` if
  /// neither is set.
  ///
  /// Throws an [ArgumentError] if both are set.
  @visibleForTesting
  int? get autoRegisterAcceleratorsMask {
    final accelerators = acceleratorsToRegister;
    final all = autoRegisterAccelerators;
    if (accelerators != null && all != null) {
      throw ArgumentError(
        'Set either acceleratorsToRegister or autoRegisterAccelerators, not '
        'both (acceleratorsToRegister: $accelerators, '
        'autoRegisterAccelerators: $all).',
      );
    }
    if (accelerators != null) {
      var mask = bindings.LiteRtHwAccelerators.kLiteRtHwAcceleratorNone;
      for (final accelerator in accelerators) {
        mask |= accelerator.nativeFlag;
      }
      return mask;
    }
    return switch (all) {
      null => null,
      true =>
        bindings.LiteRtHwAccelerators.kLiteRtHwAcceleratorCpu |
            bindings.LiteRtHwAccelerators.kLiteRtHwAcceleratorGpu |
            bindings.LiteRtHwAccelerators.kLiteRtHwAcceleratorNpu,
      false => bindings.LiteRtHwAccelerators.kLiteRtHwAcceleratorNone,
    };
  }

  /// Minimum log severity emitted by the LiteRT default logger.
  final LiteRtLogSeverity? minLoggerSeverity;

  @override
  bool operator ==(Object other) {
    if (identical(this, other)) {
      return true;
    }
    return other is EnvironmentOptions &&
        compilerPluginLibraryDir == other.compilerPluginLibraryDir &&
        dispatchLibraryDir == other.dispatchLibraryDir &&
        compilerCacheDir == other.compilerCacheDir &&
        runtimeLibraryDir == other.runtimeLibraryDir &&
        autoRegisterAccelerators == other.autoRegisterAccelerators &&
        _setEquals(acceleratorsToRegister, other.acceleratorsToRegister) &&
        minLoggerSeverity == other.minLoggerSeverity;
  }

  @override
  int get hashCode => Object.hash(
    compilerPluginLibraryDir,
    dispatchLibraryDir,
    compilerCacheDir,
    runtimeLibraryDir,
    autoRegisterAccelerators,
    acceleratorsToRegister == null
        ? null
        : Object.hashAllUnordered(acceleratorsToRegister!),
    minLoggerSeverity,
  );
}

bool _setEquals<T>(Set<T>? a, Set<T>? b) {
  if (a == null || b == null) {
    return a == null && b == null;
  }
  return a.length == b.length && a.containsAll(b);
}

final class _EnvironmentResources {
  _EnvironmentResources(this.handle);

  bindings.LiteRtEnvironment handle;
  bool disposed = false;

  void dispose() {
    if (disposed) {
      return;
    }
    disposed = true;
    final current = handle;
    handle = ffi.nullptr;
    if (current != ffi.nullptr) {
      bindings.LiteRtDestroyEnvironment(current);
    }
  }
}

/// Holds global runtime state, accelerator registrations, and GPU/NPU contexts
/// for LiteRT models and tensor buffers.
///
/// Call [dispose] when finished to release native resources deterministically.
/// A GC [Finalizer] also releases the underlying handle if [dispose] is not
/// called.
final class Environment implements ffi.Finalizable {
  Environment._(this._resources) {
    _finalizer.attach(this, _resources, detach: this);
  }

  /// Creates a new LiteRT [Environment] with optional [options].
  ///
  /// Without [EnvironmentOptions.acceleratorsToRegister], LiteRT registers
  /// all accelerators, and looks for the GPU and NPU ones to do so.
  ///
  /// Throws an [ArgumentError] if [options] sets both
  /// [EnvironmentOptions.acceleratorsToRegister] and
  /// [EnvironmentOptions.autoRegisterAccelerators].
  factory Environment.create([EnvironmentOptions? options]) {
    return using((arena) {
      final entries = <_EnvOptionEntry>[];
      if (options != null) {
        if (options.compilerPluginLibraryDir != null) {
          entries.add(
            _EnvOptionEntry.string(
              bindings
                  .LiteRtEnvOptionTag
                  .kLiteRtEnvOptionTagCompilerPluginLibraryDir,
              options.compilerPluginLibraryDir!,
            ),
          );
        }
        if (options.dispatchLibraryDir != null) {
          entries.add(
            _EnvOptionEntry.string(
              bindings.LiteRtEnvOptionTag.kLiteRtEnvOptionTagDispatchLibraryDir,
              options.dispatchLibraryDir!,
            ),
          );
        }
        if (options.compilerCacheDir != null) {
          entries.add(
            _EnvOptionEntry.string(
              bindings.LiteRtEnvOptionTag.kLiteRtEnvOptionTagCompilerCacheDir,
              options.compilerCacheDir!,
            ),
          );
        }
        if (options.runtimeLibraryDir != null) {
          entries.add(
            _EnvOptionEntry.string(
              bindings.LiteRtEnvOptionTag.kLiteRtEnvOptionTagRuntimeLibraryDir,
              options.runtimeLibraryDir!,
            ),
          );
        }
        final autoRegisterMask = options.autoRegisterAcceleratorsMask;
        if (autoRegisterMask != null) {
          entries.add(
            _EnvOptionEntry.integer(
              bindings
                  .LiteRtEnvOptionTag
                  .kLiteRtEnvOptionTagAutoRegisterAccelerators,
              autoRegisterMask,
            ),
          );
        }
        if (options.minLoggerSeverity != null) {
          entries.add(
            _EnvOptionEntry.integer(
              bindings.LiteRtEnvOptionTag.kLiteRtEnvOptionTagMinLoggerSeverity,
              options.minLoggerSeverity!.nativeValue,
            ),
          );
        }
      }

      final nativeOptions = entries.isEmpty
          ? ffi.nullptr
          : arena<bindings.LiteRtEnvOption>(entries.length);
      for (var i = 0; i < entries.length; i++) {
        entries[i].writeTo(nativeOptions[i], arena);
      }

      final outEnv = arena<bindings.LiteRtEnvironment>();
      checkLiteRtStatus(
        bindings.LiteRtCreateEnvironment(entries.length, nativeOptions, outEnv),
        'LiteRtCreateEnvironment',
      );
      return Environment._(_EnvironmentResources(outEnv.value));
    });
  }

  static final Finalizer<_EnvironmentResources> _finalizer = Finalizer(
    (resources) => resources.dispose(),
  );

  final _EnvironmentResources _resources;

  /// Whether [dispose] has been called on this environment.
  bool get isDisposed => _resources.disposed;

  /// The underlying native `LiteRtEnvironment` handle.
  ///
  /// Throws a [StateError] if this environment has been disposed.
  bindings.LiteRtEnvironment get pointer {
    _ensureNotDisposed();
    return _resources.handle;
  }

  /// Whether this environment supports FP16 acceleration.
  bool get supportsFp16 {
    final handle = pointer;
    return using((arena) {
      final outSupported = arena<ffi.Bool>();
      checkLiteRtStatus(
        bindings.LiteRtEnvironmentSupportsFP16(handle, outSupported),
        'LiteRtEnvironmentSupportsFP16',
      );
      return outSupported.value;
    });
  }

  /// Whether this environment currently has an initialized GPU environment.
  bool get hasGpuEnvironment {
    final handle = pointer;
    return using((arena) {
      final outHasGpu = arena<ffi.Bool>();
      bindings.LiteRtEnvironmentHasGpuEnvironment(handle, outHasGpu);
      return outHasGpu.value;
    });
  }

  /// Releases the native `LiteRtEnvironment`.
  ///
  /// Calling this method more than once is a safe no-op.
  void dispose() {
    if (_resources.disposed) {
      return;
    }
    _finalizer.detach(this);
    _resources.dispose();
  }

  void _ensureNotDisposed() {
    if (_resources.disposed) {
      throw StateError('Environment has been disposed.');
    }
  }
}

final class _EnvOptionEntry {
  const _EnvOptionEntry.string(this.tag, String value)
    : _stringValue = value,
      _intValue = null;

  const _EnvOptionEntry.integer(this.tag, int value)
    : _stringValue = null,
      _intValue = value;

  final int tag;
  final String? _stringValue;
  final int? _intValue;

  void writeTo(bindings.LiteRtEnvOption target, Arena arena) {
    target.tag = tag;
    if (_stringValue != null) {
      target.value.type = bindings.LiteRtAnyType.kLiteRtAnyTypeString;
      target.value.unnamed.str_value = _stringValue
          .toNativeUtf8(allocator: arena)
          .cast<ffi.Char>();
    } else {
      target.value.type = bindings.LiteRtAnyType.kLiteRtAnyTypeInt;
      target.value.unnamed.int_value = _intValue!;
    }
  }
}
