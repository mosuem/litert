// Copyright (c) 2026, Moritz and litert Dart package contributors.
// Licensed under the Apache License, Version 2.0 (see LICENSE).

import 'dart:ffi';

import 'package:meta/meta.dart';

import 'bindings/litert_bindings.g.dart' as bindings;

/// Primitive element types supported by LiteRT tensors.
enum ElementType {
  /// Unspecified or unknown element type.
  none(bindings.LiteRtElementType.kLiteRtElementTypeNone, null),

  /// 32-bit IEEE 754 floating-point.
  float32(bindings.LiteRtElementType.kLiteRtElementTypeFloat32, 4),

  /// 32-bit signed integer.
  int32(bindings.LiteRtElementType.kLiteRtElementTypeInt32, 4),

  /// 8-bit unsigned integer.
  uint8(bindings.LiteRtElementType.kLiteRtElementTypeUInt8, 1),

  /// 64-bit signed integer.
  int64(bindings.LiteRtElementType.kLiteRtElementTypeInt64, 8),

  /// Variable-length TensorFlow string.
  string(bindings.LiteRtElementType.kLiteRtElementTypeTfString, null),

  /// Boolean value stored in 1 byte.
  boolValue(bindings.LiteRtElementType.kLiteRtElementTypeBool, 1),

  /// 16-bit signed integer.
  int16(bindings.LiteRtElementType.kLiteRtElementTypeInt16, 2),

  /// 64-bit complex number (two 32-bit floats).
  complex64(bindings.LiteRtElementType.kLiteRtElementTypeComplex64, 8),

  /// 8-bit signed integer.
  int8(bindings.LiteRtElementType.kLiteRtElementTypeInt8, 1),

  /// 16-bit IEEE 754 floating-point.
  float16(bindings.LiteRtElementType.kLiteRtElementTypeFloat16, 2),

  /// 64-bit IEEE 754 floating-point.
  float64(bindings.LiteRtElementType.kLiteRtElementTypeFloat64, 8),

  /// 128-bit complex number (two 64-bit floats).
  complex128(bindings.LiteRtElementType.kLiteRtElementTypeComplex128, 16),

  /// 64-bit unsigned integer.
  uint64(bindings.LiteRtElementType.kLiteRtElementTypeUInt64, 8),

  /// TensorFlow resource handle.
  resource(bindings.LiteRtElementType.kLiteRtElementTypeTfResource, null),

  /// TensorFlow variant type.
  variant(bindings.LiteRtElementType.kLiteRtElementTypeTfVariant, null),

  /// 32-bit unsigned integer.
  uint32(bindings.LiteRtElementType.kLiteRtElementTypeUInt32, 4),

  /// 16-bit unsigned integer.
  uint16(bindings.LiteRtElementType.kLiteRtElementTypeUInt16, 2),

  /// 4-bit signed integer (sub-byte).
  int4(bindings.LiteRtElementType.kLiteRtElementTypeInt4, null),

  /// 16-bit Brain floating-point (`bfloat16`).
  bfloat16(bindings.LiteRtElementType.kLiteRtElementTypeBFloat16, 2),

  /// 2-bit signed integer (sub-byte).
  int2(bindings.LiteRtElementType.kLiteRtElementTypeInt2, null),

  /// 4-bit unsigned integer (sub-byte).
  uint4(bindings.LiteRtElementType.kLiteRtElementTypeUInt4, null),

  /// 8-bit FP8 E4M3FN floating-point.
  float8E4M3FN(bindings.LiteRtElementType.kLiteRtElementTypeFloat8E4M3FN, 1),

  /// 8-bit FP8 E5M2 floating-point.
  float8E5M2(bindings.LiteRtElementType.kLiteRtElementTypeFloat8E5M2, 1);

  const ElementType(this.nativeValue, this.byteSize);

  /// The underlying `LiteRtElementType` integer value.
  final int nativeValue;

  /// The size in bytes of a single element, or `null` for sub-byte,
  /// variable-length, or opaque types.
  final int? byteSize;

  /// Maps a native `LiteRtElementType` integer [value] to [ElementType].
  ///
  /// Returns [ElementType.none] if [value] is not recognized.
  static ElementType fromNative(int value) => switch (value) {
    bindings.LiteRtElementType.kLiteRtElementTypeNone => ElementType.none,
    bindings.LiteRtElementType.kLiteRtElementTypeFloat32 => ElementType.float32,
    bindings.LiteRtElementType.kLiteRtElementTypeInt32 => ElementType.int32,
    bindings.LiteRtElementType.kLiteRtElementTypeUInt8 => ElementType.uint8,
    bindings.LiteRtElementType.kLiteRtElementTypeInt64 => ElementType.int64,
    bindings.LiteRtElementType.kLiteRtElementTypeTfString => ElementType.string,
    bindings.LiteRtElementType.kLiteRtElementTypeBool => ElementType.boolValue,
    bindings.LiteRtElementType.kLiteRtElementTypeInt16 => ElementType.int16,
    bindings.LiteRtElementType.kLiteRtElementTypeComplex64 =>
      ElementType.complex64,
    bindings.LiteRtElementType.kLiteRtElementTypeInt8 => ElementType.int8,
    bindings.LiteRtElementType.kLiteRtElementTypeFloat16 => ElementType.float16,
    bindings.LiteRtElementType.kLiteRtElementTypeFloat64 => ElementType.float64,
    bindings.LiteRtElementType.kLiteRtElementTypeComplex128 =>
      ElementType.complex128,
    bindings.LiteRtElementType.kLiteRtElementTypeUInt64 => ElementType.uint64,
    bindings.LiteRtElementType.kLiteRtElementTypeTfResource =>
      ElementType.resource,
    bindings.LiteRtElementType.kLiteRtElementTypeTfVariant =>
      ElementType.variant,
    bindings.LiteRtElementType.kLiteRtElementTypeUInt32 => ElementType.uint32,
    bindings.LiteRtElementType.kLiteRtElementTypeUInt16 => ElementType.uint16,
    bindings.LiteRtElementType.kLiteRtElementTypeInt4 => ElementType.int4,
    bindings.LiteRtElementType.kLiteRtElementTypeBFloat16 =>
      ElementType.bfloat16,
    bindings.LiteRtElementType.kLiteRtElementTypeInt2 => ElementType.int2,
    bindings.LiteRtElementType.kLiteRtElementTypeUInt4 => ElementType.uint4,
    bindings.LiteRtElementType.kLiteRtElementTypeFloat8E4M3FN =>
      ElementType.float8E4M3FN,
    bindings.LiteRtElementType.kLiteRtElementTypeFloat8E5M2 =>
      ElementType.float8E5M2,
    _ => ElementType.none,
  };
}

/// Shape and optional stride layout for a fixed-rank tensor.
@immutable
final class TensorLayout {
  /// Creates a [TensorLayout] with the given [dimensions] and optional
  /// [strides].
  ///
  /// Dynamic dimensions are represented by negative values (typically `-1`).
  /// If [strides] is provided, its length must match [dimensions].
  TensorLayout(List<int> dimensions, {List<int>? strides})
    : dimensions = List<int>.unmodifiable(dimensions),
      strides = strides == null ? null : List<int>.unmodifiable(strides) {
    if (strides != null && strides.length != dimensions.length) {
      throw ArgumentError.value(
        strides,
        'strides',
        'Strides length (${strides.length}) must match dimensions length '
            '(${dimensions.length}).',
      );
    }
  }

  /// Creates a [TensorLayout] from a native [bindings.LiteRtLayout] struct.
  @internal
  factory TensorLayout.fromNative(bindings.LiteRtLayout native) {
    final rank = native.rank_and_has_strides & 0x7F;
    final hasStrides = (native.rank_and_has_strides & 0x80) != 0;
    if (rank > bindings.LITERT_TENSOR_MAX_RANK) {
      throw StateError(
        'Native LiteRtLayout rank ($rank) exceeds LITERT_TENSOR_MAX_RANK '
        '(${bindings.LITERT_TENSOR_MAX_RANK}).',
      );
    }
    final dims = List<int>.generate(
      rank,
      (i) => native.dimensions[i],
      growable: false,
    );
    final strideList = hasStrides
        ? List<int>.generate(rank, (i) => native.strides[i], growable: false)
        : null;
    return TensorLayout(dims, strides: strideList);
  }

  /// Unmodifiable list of dimension sizes. Negative values indicate dynamic
  /// dimensions.
  final List<int> dimensions;

  /// Unmodifiable list of strides, or `null` if this layout has no explicit
  /// strides.
  final List<int>? strides;

  /// The number of dimensions (rank) of this tensor.
  int get rank => dimensions.length;

  /// Whether this layout includes explicit [strides].
  bool get hasStrides => strides != null;

  /// Whether any dimension in [dimensions] is dynamic (`< 0`).
  bool get hasDynamicDimension => dimensions.any((d) => d < 0);

  /// The total number of scalar elements in this tensor, or `null` if any
  /// dimension is dynamic.
  ///
  /// Returns `1` for rank-0 scalars.
  int? get elementCount {
    if (hasDynamicDimension) {
      return null;
    }
    var count = 1;
    for (final dim in dimensions) {
      count *= dim;
    }
    return count;
  }

  /// Writes this layout into a native [bindings.LiteRtLayout] struct.
  @internal
  void writeToNative(bindings.LiteRtLayout native) {
    if (rank > bindings.LITERT_TENSOR_MAX_RANK) {
      throw RangeError.range(
        rank,
        0,
        bindings.LITERT_TENSOR_MAX_RANK,
        'rank',
        'Tensor rank exceeds LITERT_TENSOR_MAX_RANK.',
      );
    }
    native.rank_and_has_strides = (rank & 0x7F) | (hasStrides ? 0x80 : 0);
    final localStrides = strides;
    for (var i = 0; i < bindings.LITERT_TENSOR_MAX_RANK; i++) {
      native.dimensions[i] = i < rank ? dimensions[i] : 0;
      native.strides[i] = localStrides != null && i < rank
          ? localStrides[i]
          : 0;
    }
  }

  @override
  bool operator ==(Object other) {
    if (identical(this, other)) {
      return true;
    }
    return other is TensorLayout &&
        _intListEquals(dimensions, other.dimensions) &&
        _nullableIntListEquals(strides, other.strides);
  }

  @override
  int get hashCode => Object.hash(
    Object.hashAll(dimensions),
    strides == null ? null : Object.hashAll(strides!),
  );

  @override
  String toString() {
    if (strides != null) {
      return 'TensorLayout(dimensions: $dimensions, strides: $strides)';
    }
    return 'TensorLayout($dimensions)';
  }
}

/// Complete type description for a ranked tensor: its [elementType] and
/// [layout].
@immutable
final class TensorType {
  /// Creates a [TensorType] with the given [elementType] and [layout].
  const TensorType({required this.elementType, required this.layout});

  /// Creates a [TensorType] from a native [bindings.LiteRtRankedTensorType].
  @internal
  factory TensorType.fromNative(bindings.LiteRtRankedTensorType native) {
    return TensorType(
      elementType: ElementType.fromNative(native.element_type),
      layout: TensorLayout.fromNative(native.layout),
    );
  }

  /// The primitive element type of the tensor.
  final ElementType elementType;

  /// The shape and optional stride layout of the tensor.
  final TensorLayout layout;

  /// The packed byte size of the tensor, or `null` if [elementType] has no
  /// fixed byte size or [layout] has dynamic dimensions.
  int? get byteSize {
    final elemBytes = elementType.byteSize;
    final count = layout.elementCount;
    if (elemBytes == null || count == null) {
      return null;
    }
    return elemBytes * count;
  }

  /// Writes this tensor type into a native [bindings.LiteRtRankedTensorType].
  @internal
  void writeToNative(bindings.LiteRtRankedTensorType native) {
    native.element_type = elementType.nativeValue;
    layout.writeToNative(native.layout);
  }

  @override
  bool operator ==(Object other) {
    if (identical(this, other)) {
      return true;
    }
    return other is TensorType &&
        elementType == other.elementType &&
        layout == other.layout;
  }

  @override
  int get hashCode => Object.hash(elementType, layout);

  @override
  String toString() =>
      'TensorType(elementType: ${elementType.name}, layout: $layout)';
}

/// Quantization scheme applied to a tensor.
enum QuantizationType {
  /// The tensor is not quantized.
  none(bindings.LiteRtQuantizationTypeId.kLiteRtQuantizationNone),

  /// Single scale and zero-point applied to the entire tensor.
  perTensor(bindings.LiteRtQuantizationTypeId.kLiteRtQuantizationPerTensor),

  /// Separate scale and zero-point values along a single dimension.
  perChannel(bindings.LiteRtQuantizationTypeId.kLiteRtQuantizationPerChannel),

  /// Quantization parameters applied across fixed-size blocks.
  blockWise(bindings.LiteRtQuantizationTypeId.kLiteRtQuantizationBlockWise),

  /// An unrecognized quantization scheme.
  unknown(-1);

  const QuantizationType(this.nativeValue);

  /// The underlying `LiteRtQuantizationTypeId` integer value, or `-1` for
  /// [unknown].
  final int nativeValue;

  /// Maps a native `LiteRtQuantizationTypeId` [value] to [QuantizationType].
  static QuantizationType fromNative(int value) => switch (value) {
    bindings.LiteRtQuantizationTypeId.kLiteRtQuantizationNone =>
      QuantizationType.none,
    bindings.LiteRtQuantizationTypeId.kLiteRtQuantizationPerTensor =>
      QuantizationType.perTensor,
    bindings.LiteRtQuantizationTypeId.kLiteRtQuantizationPerChannel =>
      QuantizationType.perChannel,
    bindings.LiteRtQuantizationTypeId.kLiteRtQuantizationBlockWise =>
      QuantizationType.blockWise,
    _ => QuantizationType.unknown,
  };
}

/// Per-tensor affine quantization parameters.
@immutable
final class PerTensorQuantization {
  /// Creates a [PerTensorQuantization] with [scale] and [zeroPoint].
  const PerTensorQuantization({required this.scale, required this.zeroPoint});

  /// Scaling factor for dequantization (`real = (quantized - zeroPoint) * scale`).
  final double scale;

  /// Quantized value corresponding to floating-point `0.0`.
  final int zeroPoint;

  @override
  bool operator ==(Object other) {
    if (identical(this, other)) {
      return true;
    }
    return other is PerTensorQuantization &&
        scale == other.scale &&
        zeroPoint == other.zeroPoint;
  }

  @override
  int get hashCode => Object.hash(scale, zeroPoint);

  @override
  String toString() =>
      'PerTensorQuantization(scale: $scale, zeroPoint: $zeroPoint)';
}

/// Per-channel affine quantization parameters along a single tensor dimension.
@immutable
final class PerChannelQuantization {
  /// Creates a [PerChannelQuantization].
  PerChannelQuantization({
    required List<double> scales,
    required List<int> zeroPoints,
    required this.quantizedDimension,
  }) : scales = List<double>.unmodifiable(scales),
       zeroPoints = List<int>.unmodifiable(zeroPoints);

  /// Unmodifiable list of per-channel scaling factors.
  final List<double> scales;

  /// Unmodifiable list of per-channel zero-points.
  final List<int> zeroPoints;

  /// Index of the dimension along which quantization parameters vary.
  final int quantizedDimension;

  @override
  bool operator ==(Object other) {
    if (identical(this, other)) {
      return true;
    }
    return other is PerChannelQuantization &&
        quantizedDimension == other.quantizedDimension &&
        _doubleListEquals(scales, other.scales) &&
        _intListEquals(zeroPoints, other.zeroPoints);
  }

  @override
  int get hashCode => Object.hash(
    quantizedDimension,
    Object.hashAll(scales),
    Object.hashAll(zeroPoints),
  );

  @override
  String toString() =>
      'PerChannelQuantization(quantizedDimension: $quantizedDimension, '
      'channels: ${scales.length})';
}

/// Metadata describing a model signature input or output tensor.
@immutable
final class TensorInfo {
  /// Creates a [TensorInfo].
  const TensorInfo({
    required this.name,
    required this.index,
    this.type,
    this.quantizationType = QuantizationType.none,
    this.perTensorQuantization,
    this.perChannelQuantization,
  });

  /// Tensor name within its signature.
  final String name;

  /// Zero-based position of this tensor in the signature's input or output
  /// list.
  final int index;

  /// Ranked tensor type, or `null` if the tensor is unranked.
  final TensorType? type;

  /// Quantization scheme applied to this tensor.
  final QuantizationType quantizationType;

  /// Per-tensor quantization parameters, when [quantizationType] is
  /// [QuantizationType.perTensor].
  final PerTensorQuantization? perTensorQuantization;

  /// Per-channel quantization parameters, when [quantizationType] is
  /// [QuantizationType.perChannel].
  final PerChannelQuantization? perChannelQuantization;

  @override
  bool operator ==(Object other) {
    if (identical(this, other)) {
      return true;
    }
    return other is TensorInfo &&
        name == other.name &&
        index == other.index &&
        type == other.type &&
        quantizationType == other.quantizationType &&
        perTensorQuantization == other.perTensorQuantization &&
        perChannelQuantization == other.perChannelQuantization;
  }

  @override
  int get hashCode => Object.hash(
    name,
    index,
    type,
    quantizationType,
    perTensorQuantization,
    perChannelQuantization,
  );

  @override
  String toString() => 'TensorInfo(name: $name, index: $index, type: $type)';
}

/// Metadata describing an executable signature of a LiteRT model.
@immutable
final class SignatureInfo {
  /// Creates a [SignatureInfo].
  SignatureInfo({
    required this.key,
    required this.index,
    required List<TensorInfo> inputs,
    required List<TensorInfo> outputs,
  }) : inputs = List<TensorInfo>.unmodifiable(inputs),
       outputs = List<TensorInfo>.unmodifiable(outputs);

  /// The signature key string (for example, `'serving_default'`).
  final String key;

  /// Zero-based index of this signature in the model.
  final int index;

  /// Unmodifiable list of input tensors for this signature.
  final List<TensorInfo> inputs;

  /// Unmodifiable list of output tensors for this signature.
  final List<TensorInfo> outputs;

  @override
  bool operator ==(Object other) {
    if (identical(this, other)) {
      return true;
    }
    return other is SignatureInfo &&
        key == other.key &&
        index == other.index &&
        _listEquals(inputs, other.inputs) &&
        _listEquals(outputs, other.outputs);
  }

  @override
  int get hashCode =>
      Object.hash(key, index, Object.hashAll(inputs), Object.hashAll(outputs));

  @override
  String toString() =>
      'SignatureInfo(key: $key, index: $index, '
      'inputs: ${inputs.length}, outputs: ${outputs.length})';
}

bool _intListEquals(List<int> a, List<int> b) {
  if (a.length != b.length) {
    return false;
  }
  for (var i = 0; i < a.length; i++) {
    if (a[i] != b[i]) {
      return false;
    }
  }
  return true;
}

bool _nullableIntListEquals(List<int>? a, List<int>? b) {
  if (a == null || b == null) {
    return a == b;
  }
  return _intListEquals(a, b);
}

bool _doubleListEquals(List<double> a, List<double> b) {
  if (a.length != b.length) {
    return false;
  }
  for (var i = 0; i < a.length; i++) {
    if (a[i] != b[i]) {
      return false;
    }
  }
  return true;
}

bool _listEquals<T>(List<T> a, List<T> b) {
  if (a.length != b.length) {
    return false;
  }
  for (var i = 0; i < a.length; i++) {
    if (a[i] != b[i]) {
      return false;
    }
  }
  return true;
}
