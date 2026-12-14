// Copyright (c) 2026, Moritz and litert Dart package contributors.
// Licensed under the Apache License, Version 2.0 (see LICENSE).

import 'dart:ffi' as ffi;

import 'package:ffi/ffi.dart';
import 'package:meta/meta.dart';

import 'bindings/litert_bindings.g.dart' as bindings;
import 'status.dart';

/// Hardware accelerator targets supported by LiteRT model compilation.
enum Accelerator {
  /// CPU execution (XNNPACK / builtin kernels).
  cpu(bindings.LiteRtHwAccelerators.kLiteRtHwAcceleratorCpu),

  /// GPU execution, with WebGPU on Linux and Windows, Metal on macOS and iOS,
  /// and OpenCL or OpenGL on Android.
  ///
  /// The default prebuilt library has GPU support, but needs a GPU accelerator
  /// next to it. Set the `accelerator: gpu` user-define of the build hook to
  /// bundle the one of upstream LiteRT, see the README. Combine with [cpu] to
  /// run the operations on the CPU which the GPU does not support. Compiling
  /// for the GPU fails if the GPU cannot be initialized, for example without a
  /// GPU driver, so compile for [cpu] only in that case.
  gpu(bindings.LiteRtHwAccelerators.kLiteRtHwAcceleratorGpu),

  /// NPU / vendor accelerator execution via LiteRT dispatch plugins.
  npu(bindings.LiteRtHwAccelerators.kLiteRtHwAcceleratorNpu);

  const Accelerator(this.nativeFlag);

  /// The bitmask flag in `LiteRtHwAccelerators`.
  final int nativeFlag;
}

/// Kernel selection mode for the LiteRT CPU accelerator.
enum CpuKernelMode {
  /// Use delegated CPU kernels (such as XNNPACK) where available.
  delegate('delegate'),

  /// Use TFLite built-in optimized CPU kernels without delegation.
  builtin('builtin'),

  /// Use unoptimized reference CPU kernels (primarily for debugging/testing).
  reference('reference');

  const CpuKernelMode(this.tomlValue);

  /// The string literal written into the TOML payload of the CPU options.
  final String tomlValue;
}

/// The identifiers under which LiteRT looks up the CPU options.
///
/// LiteRT 2.4.0 and 2.4.1 read them from `cpu_options`, the versions before
/// and after from `xnnpack`. The payload is the same TOML text, and a runtime
/// ignores the identifier it does not know, so the CPU options are attached
/// under both.
const _cpuOptionsIdentifiers = ['xnnpack', 'cpu_options'];

/// Configuration options for the LiteRT CPU accelerator.
@immutable
final class CpuOptions {
  /// Creates a [CpuOptions] configuration.
  ///
  /// Throws an [ArgumentError] if [numThreads] is `<= 0` or if
  /// [weightCacheFilePath] contains `"`, `\n`, or `\r`.
  CpuOptions({
    this.numThreads,
    this.kernelMode,
    this.enableYnnpack,
    this.weightCacheFilePath,
  }) {
    if (numThreads != null && numThreads! <= 0) {
      throw ArgumentError.value(
        numThreads,
        'numThreads',
        'Number of threads must be greater than zero.',
      );
    }
    if (weightCacheFilePath != null &&
        (weightCacheFilePath!.contains('"') ||
            weightCacheFilePath!.contains('\n') ||
            weightCacheFilePath!.contains('\r'))) {
      throw ArgumentError.value(
        weightCacheFilePath,
        'weightCacheFilePath',
        'Must not contain double quotes or newline characters.',
      );
    }
  }

  /// Number of worker threads for CPU execution.
  final int? numThreads;

  /// CPU kernel execution mode.
  final CpuKernelMode? kernelMode;

  /// Whether to enable the YNNPACK CPU backend, if linked in the runtime.
  final bool? enableYnnpack;

  /// Optional file path for caching repacked XNNPACK weights.
  final String? weightCacheFilePath;

  /// Serializes the configured CPU options to LiteRT's flat key-value TOML
  /// format.
  ///
  /// Returns an empty string if no fields are set.
  String toToml() {
    final buffer = StringBuffer();
    if (kernelMode != null) {
      buffer.write('kernel_mode = "${kernelMode!.tomlValue}"\n');
    }
    if (enableYnnpack != null) {
      buffer.write('enable_ynnpack = ${enableYnnpack! ? 'true' : 'false'}\n');
    }
    if (numThreads != null) {
      buffer.write('num_threads = $numThreads\n');
    }
    if (weightCacheFilePath != null) {
      // LiteRT's option decoder reads raw characters between quotes without
      // escape processing so backslashes (e.g. Windows paths) stay verbatim.
      buffer.write('weight_cache_file_path = "$weightCacheFilePath"\n');
    }
    return buffer.toString();
  }

  @override
  bool operator ==(Object other) {
    if (identical(this, other)) {
      return true;
    }
    return other is CpuOptions &&
        numThreads == other.numThreads &&
        kernelMode == other.kernelMode &&
        enableYnnpack == other.enableYnnpack &&
        weightCacheFilePath == other.weightCacheFilePath;
  }

  @override
  int get hashCode =>
      Object.hash(numThreads, kernelMode, enableYnnpack, weightCacheFilePath);

  @override
  String toString() =>
      'CpuOptions(numThreads: $numThreads, kernelMode: $kernelMode, '
      'enableYnnpack: $enableYnnpack, '
      'weightCacheFilePath: $weightCacheFilePath)';
}

/// Compilation options used when creating a LiteRT `CompiledModel`.
@immutable
final class CompiledModelOptions {
  /// Creates a [CompiledModelOptions] instance.
  ///
  /// Defaults to `{Accelerator.cpu}`.
  ///
  /// Throws an [ArgumentError] if [cpuOptions] sets an option and
  /// [opaqueOptions] has an entry for `'xnnpack'` or `'cpu_options'`, as only
  /// one of the two would take effect.
  CompiledModelOptions({
    Set<Accelerator> accelerators = const {Accelerator.cpu},
    this.cpuOptions,
    Map<String, String> opaqueOptions = const {},
  }) : accelerators = Set<Accelerator>.unmodifiable(accelerators),
       opaqueOptions = Map<String, String>.unmodifiable(opaqueOptions) {
    if (cpuOptions != null && cpuOptions!.toToml().isNotEmpty) {
      for (final identifier in _cpuOptionsIdentifiers) {
        if (opaqueOptions.containsKey(identifier)) {
          throw ArgumentError.value(
            identifier,
            'opaqueOptions',
            'Must not contain the CPU options when cpuOptions is set.',
          );
        }
      }
    }
  }

  /// Requested hardware accelerators for model compilation.
  final Set<Accelerator> accelerators;

  /// Optional CPU-specific compilation options.
  final CpuOptions? cpuOptions;

  /// Optional advanced opaque option payloads keyed by LiteRT option
  /// identifier (for example, `'gpu_options'`).
  ///
  /// LiteRT reads the CPU options from `'xnnpack'` or from `'cpu_options'`,
  /// depending on its version. A payload for only one of the two is attached
  /// under both.
  final Map<String, String> opaqueOptions;

  @override
  bool operator ==(Object other) {
    if (identical(this, other)) {
      return true;
    }
    return other is CompiledModelOptions &&
        _setEquals(accelerators, other.accelerators) &&
        cpuOptions == other.cpuOptions &&
        _mapEquals(opaqueOptions, other.opaqueOptions);
  }

  @override
  int get hashCode => Object.hash(
    Object.hashAllUnordered(accelerators),
    cpuOptions,
    Object.hashAllUnordered(
      opaqueOptions.entries.map((e) => Object.hash(e.key, e.value)),
    ),
  );
}

void _freeOpaquePayload(ffi.Pointer<ffi.Void> payloadData) {
  if (payloadData != ffi.nullptr) {
    calloc.free(payloadData);
  }
}

/// Builds a temporary native `LiteRtOptions` object from [options], runs
/// [action], and deterministically destroys the options and any opaque
/// payloads before returning.
@internal
T withNativeCompiledModelOptions<T>(
  CompiledModelOptions? options,
  T Function(bindings.LiteRtOptions nativeOptions) action,
) {
  final effective = options ?? CompiledModelOptions();
  final destructor =
      ffi.NativeCallable<ffi.Void Function(ffi.Pointer<ffi.Void>)>.isolateLocal(
        _freeOpaquePayload,
      );
  bindings.LiteRtOptions nativeOptions = ffi.nullptr;
  try {
    using((arena) {
      final outOptions = arena<bindings.LiteRtOptions>();
      checkLiteRtStatus(
        bindings.LiteRtCreateOptions(outOptions),
        'LiteRtCreateOptions',
      );
      nativeOptions = outOptions.value;

      var hwMask = bindings.LiteRtHwAccelerators.kLiteRtHwAcceleratorNone;
      for (final accelerator in effective.accelerators) {
        hwMask |= accelerator.nativeFlag;
      }
      checkLiteRtStatus(
        bindings.LiteRtSetOptionsHardwareAccelerators(nativeOptions, hwMask),
        'LiteRtSetOptionsHardwareAccelerators',
      );

      void attachOpaque(String identifier, String payload) {
        final idPtr = identifier
            .toNativeUtf8(allocator: arena)
            .cast<ffi.Char>();
        final payloadPtr = payload
            .toNativeUtf8(allocator: calloc)
            .cast<ffi.Void>();
        final outOpaque = arena<bindings.LiteRtOpaqueOptions>();
        final createStatus = bindings.LiteRtCreateOpaqueOptions(
          idPtr,
          payloadPtr,
          destructor.nativeFunction,
          outOpaque,
        );
        if (createStatus != bindings.LiteRtStatus.kLiteRtStatusOk) {
          calloc.free(payloadPtr);
          checkLiteRtStatus(createStatus, 'LiteRtCreateOpaqueOptions');
        }
        final opaque = outOpaque.value;
        final addStatus = bindings.LiteRtAddOpaqueOptions(
          nativeOptions,
          opaque,
        );
        if (addStatus != bindings.LiteRtStatus.kLiteRtStatusOk) {
          bindings.LiteRtDestroyOpaqueOptions(opaque);
          checkLiteRtStatus(addStatus, 'LiteRtAddOpaqueOptions');
        }
      }

      // LiteRT reads the CPU options under one of two identifiers, see
      // [_cpuOptionsIdentifiers], so attach them under both.
      final payloads = {...effective.opaqueOptions};
      final cpuToml = effective.cpuOptions?.toToml() ?? '';
      final cpuPayload = cpuToml.isNotEmpty
          ? cpuToml
          : payloads['xnnpack'] ?? payloads['cpu_options'];
      if (cpuPayload != null) {
        for (final identifier in _cpuOptionsIdentifiers) {
          payloads.putIfAbsent(identifier, () => cpuPayload);
        }
      }
      for (final entry in payloads.entries) {
        attachOpaque(entry.key, entry.value);
      }
    });

    return action(nativeOptions);
  } finally {
    if (nativeOptions != ffi.nullptr) {
      // LiteRtDestroyOptions synchronously invokes payload destructors on
      // every attached opaque option before destructor.close() runs below.
      bindings.LiteRtDestroyOptions(nativeOptions);
    }
    destructor.close();
  }
}

bool _setEquals<T>(Set<T> a, Set<T> b) =>
    a.length == b.length && a.containsAll(b);

bool _mapEquals<K, V>(Map<K, V> a, Map<K, V> b) {
  if (a.length != b.length) {
    return false;
  }
  for (final entry in a.entries) {
    if (!b.containsKey(entry.key) || b[entry.key] != entry.value) {
      return false;
    }
  }
  return true;
}
