// Copyright (c) 2026, Moritz and litert Dart package contributors.
// Licensed under the Apache License, Version 2.0 (see LICENSE).

import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:path/path.dart' as p;
import 'package:test/test.dart';

/// Resolves a model path under `test/testdata/conformance/`.
String conformanceModelPath(String filename) =>
    p.join(Directory.current.path, 'test', 'testdata', 'conformance', filename);

/// Resolves a model path under `test/testdata/`.
String testdataModelPath(String filename) =>
    p.join(Directory.current.path, 'test', 'testdata', filename);

/// Generates a deterministic [Float32List] of [count] values uniformly sampled
/// in `[min, max)`.
Float32List seededFloat32(
  int count, {
  int seed = 42,
  double min = -1.0,
  double max = 1.0,
}) {
  if (min > max) {
    throw ArgumentError('min ($min) must be <= max ($max).');
  }
  final rng = math.Random(seed);
  final span = max - min;
  final out = Float32List(count);
  for (var i = 0; i < count; i++) {
    out[i] = min + rng.nextDouble() * span;
  }
  return out;
}

/// Generates a deterministic [Int32List] of [count] values uniformly sampled
/// in `[min, max]` (inclusive).
Int32List seededInt32(int count, {int seed = 42, int min = -10, int max = 10}) {
  if (min > max) {
    throw ArgumentError('min ($min) must be <= max ($max).');
  }
  final rng = math.Random(seed);
  final span = max - min + 1;
  final out = Int32List(count);
  for (var i = 0; i < count; i++) {
    out[i] = min + rng.nextInt(span);
  }
  return out;
}

/// Generates a deterministic [Int8List] of [count] values uniformly sampled
/// in `[min, max]` (inclusive).
Int8List seededInt8(int count, {int seed = 42, int min = -128, int max = 127}) {
  if (min < -128 || max > 127 || min > max) {
    throw ArgumentError('Invalid int8 range [$min, $max].');
  }
  final rng = math.Random(seed);
  final span = max - min + 1;
  final out = Int8List(count);
  for (var i = 0; i < count; i++) {
    out[i] = min + rng.nextInt(span);
  }
  return out;
}

/// Generates a deterministic [Int16List] of [count] values uniformly sampled
/// in `[min, max]` (inclusive).
Int16List seededInt16(
  int count, {
  int seed = 42,
  int min = -1000,
  int max = 1000,
}) {
  if (min < -32768 || max > 32767 || min > max) {
    throw ArgumentError('Invalid int16 range [$min, $max].');
  }
  final rng = math.Random(seed);
  final span = max - min + 1;
  final out = Int16List(count);
  for (var i = 0; i < count; i++) {
    out[i] = min + rng.nextInt(span);
  }
  return out;
}

/// Generates a deterministic [Int64List] of [count] values uniformly sampled
/// in `[min, max]` (inclusive).
Int64List seededInt64(
  int count, {
  int seed = 42,
  int min = -100,
  int max = 100,
}) {
  if (min > max) {
    throw ArgumentError('min ($min) must be <= max ($max).');
  }
  final rng = math.Random(seed);
  final span = max - min + 1;
  final out = Int64List(count);
  for (var i = 0; i < count; i++) {
    out[i] = min + rng.nextInt(span);
  }
  return out;
}

/// Produces one of the 4 canonical 8×8 single-channel patterns (`[1, 8, 8, 1]`)
/// designed for `cnn_classifier.tflite` (matching `tool/generate_models.py`):
///
/// - `0`: horizontal edges/stripes
/// - `1`: vertical edges/stripes
/// - `2`: checkerboard
/// - `3`: uniform bright region
Float32List canonicalCnnPattern(int classIndex) {
  if (classIndex < 0 || classIndex > 3) {
    throw RangeError.range(classIndex, 0, 3, 'classIndex');
  }
  final out = Float32List(8 * 8);
  for (var row = 0; row < 8; row++) {
    for (var col = 0; col < 8; col++) {
      final value = switch (classIndex) {
        0 => row.isOdd ? 1.0 : 0.0,
        1 => col.isOdd ? 1.0 : 0.0,
        2 => (row + col).isEven ? 1.0 : 0.0,
        3 => 1.0,
        _ => throw StateError('Unreachable classIndex $classIndex'),
      };
      out[row * 8 + col] = value;
    }
  }
  return out;
}

/// Asserts that [actual] and [expected] have equal length, finite values, and
/// satisfy `|actual[i] - expected[i]| <= atol + rtol * |expected[i]|` at every
/// element.
void expectFloat32Close(
  Float32List actual,
  Float32List expected, {
  double atol = 1e-5,
  double rtol = 1e-5,
  String? reason,
}) {
  final prefix = reason == null ? '' : '$reason: ';
  expect(
    actual.length,
    equals(expected.length),
    reason: '${prefix}Float32List length mismatch',
  );

  var maxAbsDiff = 0.0;
  var maxRelDiff = 0.0;
  var worstIndex = -1;
  var worstRatio = 0.0;
  var worstAbsDiff = 0.0;
  var worstThreshold = 0.0;
  var mismatchCount = 0;

  for (var i = 0; i < actual.length; i++) {
    final a = actual[i];
    final e = expected[i];
    if (!a.isFinite) {
      fail('${prefix}actual[$i] is not finite: $a (expected $e)');
    }
    if (!e.isFinite) {
      fail('${prefix}expected[$i] is not finite: $e (actual $a)');
    }
    final absDiff = (a - e).abs();
    if (absDiff > maxAbsDiff) {
      maxAbsDiff = absDiff;
    }
    if (e != 0.0) {
      final relDiff = absDiff / e.abs();
      if (relDiff > maxRelDiff) {
        maxRelDiff = relDiff;
      }
    }
    final threshold = atol + rtol * e.abs();
    if (absDiff > threshold) {
      mismatchCount++;
      final ratio = threshold > 0.0 ? absDiff / threshold : double.infinity;
      if (ratio > worstRatio) {
        worstRatio = ratio;
        worstIndex = i;
        worstAbsDiff = absDiff;
        worstThreshold = threshold;
      }
    }
  }

  if (worstIndex >= 0) {
    final a = actual[worstIndex];
    final e = expected[worstIndex];
    final relDiff = e == 0.0 ? double.infinity : worstAbsDiff / e.abs();
    fail(
      '${prefix}float32 mismatch ($mismatchCount/${actual.length} elements '
      'exceeded tolerance) at index $worstIndex:\n'
      '  actual[$worstIndex]:   $a\n'
      '  expected[$worstIndex]: $e\n'
      '  absDiff:    $worstAbsDiff '
      '(threshold: $worstThreshold, atol=$atol, rtol=$rtol)\n'
      '  relDiff:    $relDiff\n'
      '  maxAbsDiff: $maxAbsDiff, maxRelDiff: $maxRelDiff',
    );
  }
}

/// Asserts element-wise exact equality between two [Int32List] tensors.
void expectInt32Equal(Int32List actual, Int32List expected, {String? reason}) {
  final prefix = reason == null ? '' : '$reason: ';
  expect(
    actual.length,
    equals(expected.length),
    reason: '${prefix}Int32List length mismatch',
  );
  var maxAbsDiff = 0;
  var firstMismatch = -1;
  var mismatchCount = 0;
  for (var i = 0; i < actual.length; i++) {
    final diff = (actual[i] - expected[i]).abs();
    if (diff > maxAbsDiff) {
      maxAbsDiff = diff;
    }
    if (diff != 0) {
      mismatchCount++;
      if (firstMismatch < 0) {
        firstMismatch = i;
      }
    }
  }
  if (firstMismatch >= 0) {
    fail(
      '${prefix}int32 mismatch ($mismatchCount/${actual.length} elements) '
      'starting at index $firstMismatch:\n'
      '  actual[$firstMismatch]:   ${actual[firstMismatch]}\n'
      '  expected[$firstMismatch]: ${expected[firstMismatch]}\n'
      '  maxAbsDiff: $maxAbsDiff',
    );
  }
}

/// Asserts element-wise exact equality between two [Int8List] tensors.
void expectInt8Equal(Int8List actual, Int8List expected, {String? reason}) {
  expectInt8Close(actual, expected, maxLsbDiff: 0, reason: reason);
}

/// Asserts element-wise closeness within [maxLsbDiff] between two [Int8List]
/// tensors.
void expectInt8Close(
  Int8List actual,
  Int8List expected, {
  int maxLsbDiff = 1,
  String? reason,
}) {
  final prefix = reason == null ? '' : '$reason: ';
  expect(
    actual.length,
    equals(expected.length),
    reason: '${prefix}Int8List length mismatch',
  );
  var maxAbsDiff = 0;
  var worstIndex = -1;
  var mismatchCount = 0;
  for (var i = 0; i < actual.length; i++) {
    final diff = (actual[i] - expected[i]).abs();
    if (diff > maxAbsDiff) {
      maxAbsDiff = diff;
    }
    if (diff > maxLsbDiff) {
      mismatchCount++;
      if (worstIndex < 0 ||
          diff > (actual[worstIndex] - expected[worstIndex]).abs()) {
        worstIndex = i;
      }
    }
  }
  if (worstIndex >= 0) {
    fail(
      '${prefix}int8 mismatch ($mismatchCount/${actual.length} elements '
      'exceeded maxLsbDiff=$maxLsbDiff) at index $worstIndex:\n'
      '  actual[$worstIndex]:   ${actual[worstIndex]}\n'
      '  expected[$worstIndex]: ${expected[worstIndex]}\n'
      '  maxAbsDiff: $maxAbsDiff (allowed: $maxLsbDiff)',
    );
  }
}

/// Asserts element-wise closeness within [maxLsbDiff] between two [Int16List]
/// tensors.
void expectInt16Close(
  Int16List actual,
  Int16List expected, {
  int maxLsbDiff = 1,
  String? reason,
}) {
  final prefix = reason == null ? '' : '$reason: ';
  expect(
    actual.length,
    equals(expected.length),
    reason: '${prefix}Int16List length mismatch',
  );
  var maxAbsDiff = 0;
  var worstIndex = -1;
  var mismatchCount = 0;
  for (var i = 0; i < actual.length; i++) {
    final diff = (actual[i] - expected[i]).abs();
    if (diff > maxAbsDiff) {
      maxAbsDiff = diff;
    }
    if (diff > maxLsbDiff) {
      mismatchCount++;
      if (worstIndex < 0 ||
          diff > (actual[worstIndex] - expected[worstIndex]).abs()) {
        worstIndex = i;
      }
    }
  }
  if (worstIndex >= 0) {
    fail(
      '${prefix}int16 mismatch ($mismatchCount/${actual.length} elements '
      'exceeded maxLsbDiff=$maxLsbDiff) at index $worstIndex:\n'
      '  actual[$worstIndex]:   ${actual[worstIndex]}\n'
      '  expected[$worstIndex]: ${expected[worstIndex]}\n'
      '  maxAbsDiff: $maxAbsDiff (allowed: $maxLsbDiff)',
    );
  }
}

/// Asserts that [probs] is a valid probability distribution: every element is
/// finite and in `[0, 1]`, and the sum equals `1.0` within [tol].
void expectProbabilityDistribution(
  Float32List probs, {
  double tol = 1e-5,
  String? reason,
}) {
  final prefix = reason == null ? '' : '$reason: ';
  expect(probs, isNotEmpty, reason: '${prefix}probability vector is empty');
  var sum = 0.0;
  for (var i = 0; i < probs.length; i++) {
    final p = probs[i];
    if (!p.isFinite) {
      fail('${prefix}probs[$i] is not finite: $p');
    }
    if (p < 0.0 || p > 1.0) {
      fail('${prefix}probs[$i]=$p is outside [0, 1]');
    }
    sum += p;
  }
  final diff = (sum - 1.0).abs();
  if (diff > tol) {
    fail('${prefix}probabilities sum to $sum (|sum - 1| = $diff > tol=$tol)');
  }
}
