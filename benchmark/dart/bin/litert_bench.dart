// Copyright (c) 2026, Moritz and litert Dart package contributors.
// Licensed under the Apache License, Version 2.0 (see LICENSE).

import 'dart:convert';
import 'dart:ffi' as ffi;
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:ffi/ffi.dart';
import 'package:litert/ffi.dart' as raw;
import 'package:litert/litert.dart';
import 'package:path/path.dart' as p;

final class _TimingConfig {
  const _TimingConfig({
    required this.warmupMs,
    required this.minSampleMs,
    required this.samples,
    required this.minSamples,
    required this.maxSecondsPerCase,
  });

  factory _TimingConfig.fromJson(
    Map<String, Object?> json, {
    bool quick = false,
  }) {
    final warmupMs = (json['warmup_ms'] as num?)?.toDouble() ?? 100.0;
    final minSampleMs = (json['min_sample_ms'] as num?)?.toDouble() ?? 20.0;
    final samples = (json['samples'] as num?)?.toInt() ?? 15;
    final minSamples = (json['min_samples'] as num?)?.toInt() ?? 5;
    final maxSeconds =
        (json['max_seconds_per_case'] as num?)?.toDouble() ?? 3.0;
    if (!quick) {
      return _TimingConfig(
        warmupMs: warmupMs,
        minSampleMs: minSampleMs,
        samples: samples,
        minSamples: minSamples,
        maxSecondsPerCase: maxSeconds,
      );
    }
    return _TimingConfig(
      warmupMs: math.min(warmupMs, 20.0),
      minSampleMs: math.min(minSampleMs, 5.0),
      samples: math.min(samples, 5),
      minSamples: math.min(minSamples, 3),
      maxSecondsPerCase: math.min(maxSeconds, 0.5),
    );
  }

  final double warmupMs;
  final double minSampleMs;
  final int samples;
  final int minSamples;
  final double maxSecondsPerCase;

  Map<String, Object?> toJson() => {
    'warmup_ms': warmupMs,
    'min_sample_ms': minSampleMs,
    'samples': samples,
    'min_samples': minSamples,
    'max_seconds_per_case': maxSecondsPerCase,
  };
}

final class _TimingResult {
  const _TimingResult({
    required this.medianNs,
    required this.iqrNs,
    required this.q25Ns,
    required this.q75Ns,
    required this.minNs,
    required this.maxNs,
    required this.iterationsPerSample,
    required this.samplesNs,
  });

  final double medianNs;
  final double iqrNs;
  final double q25Ns;
  final double q75Ns;
  final double minNs;
  final double maxNs;
  final int iterationsPerSample;
  final List<double> samplesNs;

  Map<String, Object?> toJson([List<Map<String, Object?>>? outputs]) => {
    'median_ns': medianNs,
    'iqr_ns': iqrNs,
    'q25_ns': q25Ns,
    'q75_ns': q75Ns,
    'min_ns': minNs,
    'max_ns': maxNs,
    'iterations_per_sample': iterationsPerSample,
    'sample_count': samplesNs.length,
    'samples_ns': samplesNs,
    'outputs': ?outputs,
  };
}

double _percentile(List<double> sorted, double q) {
  if (sorted.isEmpty) {
    return 0.0;
  }
  if (sorted.length == 1) {
    return sorted[0];
  }
  final pos = q * (sorted.length - 1);
  final lo = pos.floor();
  final hi = pos.ceil();
  if (lo == hi) {
    return sorted[lo];
  }
  final frac = pos - lo;
  return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

_TimingResult _summarizeSamples(List<double> samples, int itersPerSample) {
  final sorted = List<double>.of(samples)..sort();
  final median = _percentile(sorted, 0.5);
  final q25 = _percentile(sorted, 0.25);
  final q75 = _percentile(sorted, 0.75);
  return _TimingResult(
    medianNs: median,
    iqrNs: q75 - q25,
    q25Ns: q25,
    q75Ns: q75,
    minNs: sorted.first,
    maxNs: sorted.last,
    iterationsPerSample: itersPerSample,
    samplesNs: samples,
  );
}

_TimingResult _measureLoop(void Function() fn, _TimingConfig cfg) {
  final sw = Stopwatch();
  final ticksToNs = 1e9 / sw.frequency;
  final warmupTargetNs = cfg.warmupMs * 1e6;
  final maxWarmupNs = cfg.maxSecondsPerCase * 0.25 * 1e9;
  final minSampleNs = cfg.minSampleMs * 1e6;
  final maxMeasureNs = cfg.maxSecondsPerCase * 1e9;

  // Warmup phase + initial per-call estimate.
  var warmupIters = 0;
  sw.start();
  while (true) {
    fn();
    warmupIters++;
    final elapsedNs = sw.elapsedTicks * ticksToNs;
    if (elapsedNs >= warmupTargetNs || elapsedNs >= maxWarmupNs) {
      break;
    }
  }
  sw.stop();
  final warmupElapsedNs = sw.elapsedTicks * ticksToNs;
  final estPerCallNs = math.max(1.0, warmupElapsedNs / warmupIters);

  // Choose inner repeat count so each sample lasts ~minSampleMs without
  // blowing past the per-case time budget.
  final targetIters = (minSampleNs / estPerCallNs).ceil();
  final maxItersForBudget =
      ((maxMeasureNs / math.max(1, cfg.minSamples)) / estPerCallNs).floor();
  final iters = math.max(
    1,
    maxItersForBudget > 0 ? math.min(targetIters, maxItersForBudget) : 1,
  );

  // Sampling phase.
  final samples = <double>[];
  final wallSw = Stopwatch()..start();
  for (var s = 0; s < cfg.samples; s++) {
    sw
      ..reset()
      ..start();
    for (var i = 0; i < iters; i++) {
      fn();
    }
    sw.stop();
    samples.add((sw.elapsedTicks * ticksToNs) / iters);
    if (samples.length >= cfg.minSamples &&
        wallSw.elapsedTicks * ticksToNs >= maxMeasureNs) {
      break;
    }
  }
  wallSw.stop();
  return _summarizeSamples(samples, iters);
}

_TimingResult _measureWithTeardown<T>(
  T Function() op,
  void Function(T) teardown,
  _TimingConfig cfg,
) {
  final sw = Stopwatch();
  final ticksToNs = 1e9 / sw.frequency;
  final warmupTargetNs = cfg.warmupMs * 1e6;
  final maxWarmupNs = cfg.maxSecondsPerCase * 0.25 * 1e9;
  final minSampleNs = cfg.minSampleMs * 1e6;
  final maxMeasureNs = cfg.maxSecondsPerCase * 1e9;

  var warmupIters = 0;
  var warmupOpNs = 0.0;
  final warmupWall = Stopwatch()..start();
  while (true) {
    sw
      ..reset()
      ..start();
    final res = op();
    sw.stop();
    warmupOpNs += sw.elapsedTicks * ticksToNs;
    teardown(res);
    warmupIters++;
    if (warmupOpNs >= warmupTargetNs ||
        warmupWall.elapsedTicks * ticksToNs >= maxWarmupNs) {
      break;
    }
  }
  warmupWall.stop();

  final estPerCallNs = math.max(1.0, warmupOpNs / warmupIters);
  final targetIters = (minSampleNs / estPerCallNs).ceil();
  final maxItersForBudget =
      ((maxMeasureNs / math.max(1, cfg.minSamples)) / estPerCallNs).floor();
  final iters = math.max(
    1,
    math.min(
      20,
      maxItersForBudget > 0 ? math.min(targetIters, maxItersForBudget) : 1,
    ),
  );

  final samples = <double>[];
  final wallSw = Stopwatch()..start();
  for (var s = 0; s < cfg.samples; s++) {
    var sampleOpNs = 0.0;
    for (var i = 0; i < iters; i++) {
      sw
        ..reset()
        ..start();
      final res = op();
      sw.stop();
      sampleOpNs += sw.elapsedTicks * ticksToNs;
      teardown(res);
    }
    samples.add(sampleOpNs / iters);
    if (samples.length >= cfg.minSamples &&
        wallSw.elapsedTicks * ticksToNs >= maxMeasureNs) {
      break;
    }
  }
  wallSw.stop();
  return _summarizeSamples(samples, iters);
}

int _numElements(List<int> shape) {
  var total = 1;
  for (final d in shape) {
    total *= d;
  }
  return total;
}

/// Deterministic input generator matching `benchmark/python_bench.py` bit-for-bit.
///
/// Uses 64-bit integer arithmetic mapped to exact dyadic float32 rationals
/// (`(u - 512) / 512.0`), int8 values in `[-60, 60]`, and int32 indices in
/// `[0, 127]`.
TypedData _generateInput(String dtype, List<int> shape, int inputIndex) {
  final count = _numElements(shape);
  final offset = (inputIndex + 1) * 12345;
  switch (dtype) {
    case 'float32':
      final data = Float32List(count);
      for (var i = 0; i < count; i++) {
        final u = ((i * 1103515245 + offset) >> 16) & 0x3FF;
        data[i] = (u - 512) / 512.0;
      }
      return data;
    case 'int8':
      final data = Int8List(count);
      for (var i = 0; i < count; i++) {
        final u = ((i * 1103515245 + offset) >> 16) % 121;
        data[i] = u - 60;
      }
      return data;
    case 'int32':
      final data = Int32List(count);
      for (var i = 0; i < count; i++) {
        data[i] = ((i * 1103515245 + offset) >> 16) & 0x7F;
      }
      return data;
    default:
      throw ArgumentError('Unsupported input dtype: $dtype');
  }
}

Uint8List _asUint8ListView(TypedData data) =>
    Uint8List.view(data.buffer, data.offsetInBytes, data.lengthInBytes);

String _elementTypeName(ElementType type) => switch (type) {
  ElementType.float32 => 'float32',
  ElementType.int8 => 'int8',
  ElementType.uint8 => 'uint8',
  ElementType.int16 => 'int16',
  ElementType.int32 => 'int32',
  ElementType.int64 => 'int64',
  ElementType.float64 => 'float64',
  _ => type.name,
};

Map<String, Object?> _summarizeOutputBytes(
  Uint8List rawBytes,
  TensorType tensorType,
) {
  final shape = tensorType.layout.dimensions;
  final dtype = _elementTypeName(tensorType.elementType);
  // Copy into an aligned buffer before creating typed views.
  final aligned = Uint8List.fromList(rawBytes);
  final bd = ByteData.sublistView(aligned);

  var sum = 0.0;
  var sumSq = 0.0;
  var minVal = double.infinity;
  var maxVal = double.negativeInfinity;
  final firstValues = <num>[];

  switch (tensorType.elementType) {
    case ElementType.float32:
      final count = aligned.length ~/ 4;
      for (var i = 0; i < count; i++) {
        final v = bd.getFloat32(i * 4, Endian.little);
        if (!v.isFinite) {
          throw StateError('Non-finite float32 output at index $i: $v');
        }
        if (i < 8) {
          firstValues.add(v);
        }
        sum += v;
        sumSq += v * v;
        if (v < minVal) minVal = v;
        if (v > maxVal) maxVal = v;
      }
      return {
        'dtype': dtype,
        'shape': shape,
        'num_elements': count,
        'first_values': firstValues,
        'l2_norm': math.sqrt(sumSq),
        'checksum_sum': sum,
        'min_val': count == 0 ? 0.0 : minVal,
        'max_val': count == 0 ? 0.0 : maxVal,
      };
    case ElementType.int8:
      final count = aligned.length;
      for (var i = 0; i < count; i++) {
        final v = bd.getInt8(i);
        if (i < 8) {
          firstValues.add(v);
        }
        final vd = v.toDouble();
        sum += vd;
        sumSq += vd * vd;
        if (vd < minVal) minVal = vd;
        if (vd > maxVal) maxVal = vd;
      }
      return {
        'dtype': dtype,
        'shape': shape,
        'num_elements': count,
        'first_values': firstValues,
        'l2_norm': math.sqrt(sumSq),
        'checksum_sum': sum,
        'min_val': count == 0 ? 0 : minVal.toInt(),
        'max_val': count == 0 ? 0 : maxVal.toInt(),
      };
    case ElementType.int32:
      final count = aligned.length ~/ 4;
      for (var i = 0; i < count; i++) {
        final v = bd.getInt32(i * 4, Endian.little);
        if (i < 8) {
          firstValues.add(v);
        }
        final vd = v.toDouble();
        sum += vd;
        sumSq += vd * vd;
        if (vd < minVal) minVal = vd;
        if (vd > maxVal) maxVal = vd;
      }
      return {
        'dtype': dtype,
        'shape': shape,
        'num_elements': count,
        'first_values': firstValues,
        'l2_norm': math.sqrt(sumSq),
        'checksum_sum': sum,
        'min_val': count == 0 ? 0 : minVal.toInt(),
        'max_val': count == 0 ? 0 : maxVal.toInt(),
      };
    default:
      throw UnsupportedError('Unsupported output dtype: $dtype');
  }
}

List<Map<String, Object?>> _summarizeBuffers(
  List<TensorBuffer> buffers,
  List<TensorType> types,
) {
  final out = <Map<String, Object?>>[];
  for (var i = 0; i < buffers.length; i++) {
    out.add(_summarizeOutputBytes(buffers[i].readBytes(), types[i]));
  }
  return out;
}

Map<String, Object?> _benchmarkWorkload(
  Map<String, Object?> workload,
  String repoRoot,
  Environment env,
  _TimingConfig cfg,
) {
  final id = workload['id']! as String;
  final relModel = workload['model']! as String;
  final modelPath = p.normalize(p.join(repoRoot, relModel));
  final signatureKey = workload['signature_key'] as String?;
  final rawResize = workload['resize_inputs'] as Map<String, Object?>?;
  final rawInputs = (workload['inputs']! as List<Object?>)
      .cast<Map<String, Object?>>();

  final typedInputs = <TypedData>[];
  final inputBytes = <Uint8List>[];
  var allInputsFloat32 = true;
  for (var i = 0; i < rawInputs.length; i++) {
    final dtype = rawInputs[i]['dtype']! as String;
    final shape = (rawInputs[i]['shape']! as List<Object?>)
        .map((e) => (e! as num).toInt())
        .toList(growable: false);
    if (dtype != 'float32') {
      allInputsFloat32 = false;
    }
    final td = _generateInput(dtype, shape, i);
    typedInputs.add(td);
    inputBytes.add(_asUint8ListView(td));
  }

  final opts1t = CompiledModelOptions(
    accelerators: const {Accelerator.cpu},
    cpuOptions: CpuOptions(numThreads: 1),
  );
  final opts4t = CompiledModelOptions(
    accelerators: const {Accelerator.cpu},
    cpuOptions: CpuOptions(numThreads: 4),
  );

  final variants = <String, Object?>{};

  // --- 1-thread CompiledModel variants ---
  final cm1t = CompiledModel.fromFile(
    modelPath,
    environment: env,
    options: opts1t,
  );
  List<TensorBuffer>? inBufs1t;
  List<TensorBuffer>? outBufs1t;
  ffi.Pointer<raw.LiteRtTensorBuffer> rawInPtrs = ffi.nullptr;
  ffi.Pointer<raw.LiteRtTensorBuffer> rawOutPtrs = ffi.nullptr;
  try {
    final sigIdx = signatureKey != null
        ? cm1t.signature(signatureKey).index
        : 0;
    if (rawResize != null) {
      for (final entry in rawResize.entries) {
        final inputIdx = int.parse(entry.key);
        final dims = (entry.value! as List<Object?>)
            .map((e) => (e! as num).toInt())
            .toList(growable: false);
        cm1t.resizeInputTensor(inputIdx, dims, signatureIndex: sigIdx);
      }
    }

    inBufs1t = cm1t.createInputBuffers(signatureIndex: sigIdx);
    outBufs1t = cm1t.createOutputBuffers(signatureIndex: sigIdx);
    final outTypes = [for (final b in outBufs1t) b.tensorType];
    final outScratch = [for (final b in outBufs1t) Uint8List(b.packedSize)];
    final allFloat32 =
        allInputsFloat32 &&
        outTypes.every((t) => t.elementType == ElementType.float32);

    // 1. dart_reusable_1t: write via withLockedBytes -> run -> read via withLockedBytes
    final resReusable1t = _measureLoop(() {
      for (var i = 0; i < inBufs1t!.length; i++) {
        final src = inputBytes[i];
        inBufs1t[i].withLockedBytes(TensorBufferLockMode.write, (dst) {
          dst.setRange(0, src.length, src);
        });
      }
      cm1t.run(inputs: inBufs1t, outputs: outBufs1t!, signatureIndex: sigIdx);
      for (var i = 0; i < outBufs1t.length; i++) {
        final dst = outScratch[i];
        outBufs1t[i].withLockedBytes(TensorBufferLockMode.read, (src) {
          dst.setRange(0, src.length, src);
        });
      }
    }, cfg);
    variants['dart_reusable_1t'] = resReusable1t.toJson([
      for (var i = 0; i < outScratch.length; i++)
        _summarizeOutputBytes(outScratch[i], outTypes[i]),
    ]);

    // 2. dart_run_only_1t: pre-populated buffers, pure CompiledModel.run()
    for (var i = 0; i < inBufs1t.length; i++) {
      inBufs1t[i].writeBytes(inputBytes[i]);
    }
    final resRunOnly1t = _measureLoop(() {
      cm1t.run(inputs: inBufs1t!, outputs: outBufs1t!, signatureIndex: sigIdx);
    }, cfg);
    variants['dart_run_only_1t'] = resRunOnly1t.toJson(
      _summarizeBuffers(outBufs1t, outTypes),
    );

    // 3. dart_raw_ffi_1t: direct LiteRtRunCompiledModel with pre-allocated native arrays
    final cmHandle = cm1t.pointer;
    final inCount = inBufs1t.length;
    final outCount = outBufs1t.length;
    rawInPtrs = calloc<raw.LiteRtTensorBuffer>(inCount);
    rawOutPtrs = calloc<raw.LiteRtTensorBuffer>(outCount);
    for (var i = 0; i < inCount; i++) {
      rawInPtrs[i] = inBufs1t[i].pointer;
    }
    for (var i = 0; i < outCount; i++) {
      rawOutPtrs[i] = outBufs1t[i].pointer;
    }
    final resRawFfi1t = _measureLoop(() {
      final status = raw.LiteRtRunCompiledModel(
        cmHandle,
        sigIdx,
        inCount,
        rawInPtrs,
        outCount,
        rawOutPtrs,
      );
      if (status != raw.LiteRtStatus.kLiteRtStatusOk) {
        throw StateError(
          'LiteRtRunCompiledModel failed for $id with status $status',
        );
      }
    }, cfg);
    variants['dart_raw_ffi_1t'] = resRawFfi1t.toJson(
      _summarizeBuffers(outBufs1t, outTypes),
    );

    // 4. dart_oneshot_1t: runFloat32 / runBytes (allocates + disposes TensorBuffers per call)
    late List<Uint8List> lastOneshotBytes;
    if (allFloat32) {
      final f32Inputs = typedInputs.cast<Float32List>();
      late List<Float32List> lastOut;
      final resOneshot = _measureLoop(() {
        lastOut = cm1t.runFloat32(f32Inputs, signatureIndex: sigIdx);
      }, cfg);
      lastOneshotBytes = [for (final o in lastOut) _asUint8ListView(o)];
      variants['dart_oneshot_1t'] = resOneshot.toJson([
        for (var i = 0; i < lastOneshotBytes.length; i++)
          _summarizeOutputBytes(lastOneshotBytes[i], outTypes[i]),
      ]);
    } else {
      final resOneshot = _measureLoop(() {
        lastOneshotBytes = cm1t.runBytes(typedInputs, signatureIndex: sigIdx);
      }, cfg);
      variants['dart_oneshot_1t'] = resOneshot.toJson([
        for (var i = 0; i < lastOneshotBytes.length; i++)
          _summarizeOutputBytes(lastOneshotBytes[i], outTypes[i]),
      ]);
    }
  } finally {
    if (rawInPtrs != ffi.nullptr) {
      calloc.free(rawInPtrs);
    }
    if (rawOutPtrs != ffi.nullptr) {
      calloc.free(rawOutPtrs);
    }
    if (inBufs1t != null) {
      for (final b in inBufs1t) {
        b.dispose();
      }
    }
    if (outBufs1t != null) {
      for (final b in outBufs1t) {
        b.dispose();
      }
    }
    cm1t.dispose();
  }

  // --- 4-thread CompiledModel variant ---
  final cm4t = CompiledModel.fromFile(
    modelPath,
    environment: env,
    options: opts4t,
  );
  List<TensorBuffer>? inBufs4t;
  List<TensorBuffer>? outBufs4t;
  try {
    final sigIdx = signatureKey != null
        ? cm4t.signature(signatureKey).index
        : 0;
    if (rawResize != null) {
      for (final entry in rawResize.entries) {
        final inputIdx = int.parse(entry.key);
        final dims = (entry.value! as List<Object?>)
            .map((e) => (e! as num).toInt())
            .toList(growable: false);
        cm4t.resizeInputTensor(inputIdx, dims, signatureIndex: sigIdx);
      }
    }
    inBufs4t = cm4t.createInputBuffers(signatureIndex: sigIdx);
    outBufs4t = cm4t.createOutputBuffers(signatureIndex: sigIdx);
    final outTypes = [for (final b in outBufs4t) b.tensorType];
    final outScratch = [for (final b in outBufs4t) Uint8List(b.packedSize)];

    final resReusable4t = _measureLoop(() {
      for (var i = 0; i < inBufs4t!.length; i++) {
        final src = inputBytes[i];
        inBufs4t[i].withLockedBytes(TensorBufferLockMode.write, (dst) {
          dst.setRange(0, src.length, src);
        });
      }
      cm4t.run(inputs: inBufs4t, outputs: outBufs4t!, signatureIndex: sigIdx);
      for (var i = 0; i < outBufs4t.length; i++) {
        final dst = outScratch[i];
        outBufs4t[i].withLockedBytes(TensorBufferLockMode.read, (src) {
          dst.setRange(0, src.length, src);
        });
      }
    }, cfg);
    variants['dart_reusable_4t'] = resReusable4t.toJson([
      for (var i = 0; i < outScratch.length; i++)
        _summarizeOutputBytes(outScratch[i], outTypes[i]),
    ]);
  } finally {
    if (inBufs4t != null) {
      for (final b in inBufs4t) {
        b.dispose();
      }
    }
    if (outBufs4t != null) {
      for (final b in outBufs4t) {
        b.dispose();
      }
    }
    cm4t.dispose();
  }

  return {
    'id': id,
    'category': workload['category'] ?? 'misc',
    'description': workload['description'] ?? '',
    'model': relModel,
    'variants': variants,
  };
}

Map<String, Object?> _benchmarkCompile(
  Map<String, Object?> entry,
  String repoRoot,
  Environment env,
  _TimingConfig cfg,
) {
  final id = entry['id']! as String;
  final relModel = entry['model']! as String;
  final modelPath = p.normalize(p.join(repoRoot, relModel));
  final opts1t = CompiledModelOptions(
    accelerators: const {Accelerator.cpu},
    cpuOptions: CpuOptions(numThreads: 1),
  );

  final res = _measureWithTeardown<(Model, CompiledModel)>(
    () {
      final model = Model.fromFile(modelPath, environment: env);
      try {
        final compiled = CompiledModel.fromModel(
          model,
          environment: env,
          options: opts1t,
        );
        return (model, compiled);
      } catch (_) {
        model.dispose();
        rethrow;
      }
    },
    (pair) {
      pair.$2.dispose();
      pair.$1.dispose();
    },
    cfg,
  );

  return {
    'id': id,
    'description': entry['description'] ?? '',
    'model': relModel,
    'variants': {'dart_compile_1t': res.toJson()},
  };
}

void main(List<String> args) {
  String? workloadsPath;
  String? repoRoot;
  String? outPath;
  var quick = false;
  var noCompile = false;

  for (var i = 0; i < args.length; i++) {
    switch (args[i]) {
      case '--workloads':
        workloadsPath = args[++i];
      case '--repo-root':
        repoRoot = args[++i];
      case '--out':
        outPath = args[++i];
      case '--quick':
        quick = true;
      case '--no-compile':
        noCompile = true;
      case '--help' || '-h':
        stdout.writeln(
          'Usage: litert_bench --workloads <json> --repo-root <dir> '
          '--out <json> [--quick] [--no-compile]',
        );
        return;
      default:
        stderr.writeln('Unknown argument: ${args[i]}');
        exitCode = 2;
        return;
    }
  }

  if (workloadsPath == null || repoRoot == null || outPath == null) {
    stderr.writeln('Required arguments: --workloads, --repo-root, --out');
    exitCode = 2;
    return;
  }

  final spec =
      jsonDecode(File(workloadsPath).readAsStringSync())
          as Map<String, Object?>;
  final timing = _TimingConfig.fromJson(
    (spec['timing'] as Map<String, Object?>?) ?? const {},
    quick: quick,
  );
  final workloads = (spec['workloads']! as List<Object?>)
      .cast<Map<String, Object?>>();
  final compileWorkloads =
      ((spec['compile_workloads'] as List<Object?>?) ?? const [])
          .cast<Map<String, Object?>>();

  final abiVersion = runtimeAbiVersion;
  final env = Environment.create(
    const EnvironmentOptions(minLoggerSeverity: LiteRtLogSeverity.error),
  );

  try {
    final workloadResults = <String, Object?>{};
    for (final w in workloads) {
      final id = w['id']! as String;
      stderr.writeln('[dart] benchmarking $id ...');
      workloadResults[id] = _benchmarkWorkload(w, repoRoot, env, timing);
    }

    final compileResults = <String, Object?>{};
    if (!noCompile) {
      for (final c in compileWorkloads) {
        final id = c['id']! as String;
        stderr.writeln('[dart] benchmarking compile $id ...');
        compileResults[id] = _benchmarkCompile(c, repoRoot, env, timing);
      }
    }

    final output = <String, Object?>{
      'schema_version': 1,
      'runner': 'dart',
      'dart_version': Platform.version,
      'litert_abi_version': abiVersion,
      'quick': quick,
      'timing': timing.toJson(),
      'workloads': workloadResults,
      'compile': compileResults,
    };

    final outFile = File(outPath);
    outFile.parent.createSync(recursive: true);
    outFile.writeAsStringSync(
      const JsonEncoder.withIndent('  ').convert(output),
    );
    stderr.writeln('[dart] wrote $outPath');
  } finally {
    env.dispose();
  }
}
