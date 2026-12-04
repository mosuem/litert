// Copyright (c) 2026, Moritz and litert Dart package contributors.
// Licensed under the Apache License, Version 2.0 (see LICENSE).

import 'dart:ffi' as ffi;
import 'dart:typed_data';

import 'package:ffi/ffi.dart';
import 'package:meta/meta.dart';

import 'bindings/litert_bindings.g.dart' as bindings;
import 'environment.dart';
import 'status.dart';
import 'tensor_type.dart';

/// Backing memory type of a LiteRT [TensorBuffer].
enum TensorBufferType {
  /// Unknown or unspecified buffer type.
  unknown(bindings.LiteRtTensorBufferType.kLiteRtTensorBufferTypeUnknown),

  /// Host CPU memory.
  hostMemory(bindings.LiteRtTensorBufferType.kLiteRtTensorBufferTypeHostMemory),

  /// Android `AHardwareBuffer`.
  ahwb(bindings.LiteRtTensorBufferType.kLiteRtTensorBufferTypeAhwb),

  /// Android ION memory buffer.
  ion(bindings.LiteRtTensorBufferType.kLiteRtTensorBufferTypeIon),

  /// Linux / Android DMA-BUF buffer.
  dmaBuf(bindings.LiteRtTensorBufferType.kLiteRtTensorBufferTypeDmaBuf),

  /// Qualcomm FastRPC shared memory buffer.
  fastRpc(bindings.LiteRtTensorBufferType.kLiteRtTensorBufferTypeFastRpc),

  /// OpenGL buffer object.
  glBuffer(bindings.LiteRtTensorBufferType.kLiteRtTensorBufferTypeGlBuffer),

  /// OpenGL texture object.
  glTexture(bindings.LiteRtTensorBufferType.kLiteRtTensorBufferTypeGlTexture),

  /// OpenCL buffer object.
  openClBuffer(
    bindings.LiteRtTensorBufferType.kLiteRtTensorBufferTypeOpenClBuffer,
  ),

  /// OpenCL FP16 buffer object.
  openClBufferFp16(
    bindings.LiteRtTensorBufferType.kLiteRtTensorBufferTypeOpenClBufferFp16,
  ),

  /// OpenCL texture object.
  openClTexture(
    bindings.LiteRtTensorBufferType.kLiteRtTensorBufferTypeOpenClTexture,
  ),

  /// OpenCL FP16 texture object.
  openClTextureFp16(
    bindings.LiteRtTensorBufferType.kLiteRtTensorBufferTypeOpenClTextureFp16,
  ),

  /// OpenCL packed buffer object.
  openClBufferPacked(
    bindings.LiteRtTensorBufferType.kLiteRtTensorBufferTypeOpenClBufferPacked,
  ),

  /// OpenCL image buffer object.
  openClImageBuffer(
    bindings.LiteRtTensorBufferType.kLiteRtTensorBufferTypeOpenClImageBuffer,
  ),

  /// OpenCL FP16 image buffer object.
  openClImageBufferFp16(
    bindings
        .LiteRtTensorBufferType
        .kLiteRtTensorBufferTypeOpenClImageBufferFp16,
  ),

  /// WebGPU buffer object.
  webGpuBuffer(
    bindings.LiteRtTensorBufferType.kLiteRtTensorBufferTypeWebGpuBuffer,
  ),

  /// WebGPU FP16 buffer object.
  webGpuBufferFp16(
    bindings.LiteRtTensorBufferType.kLiteRtTensorBufferTypeWebGpuBufferFp16,
  ),

  /// WebGPU texture object.
  webGpuTexture(
    bindings.LiteRtTensorBufferType.kLiteRtTensorBufferTypeWebGpuTexture,
  ),

  /// WebGPU FP16 texture object.
  webGpuTextureFp16(
    bindings.LiteRtTensorBufferType.kLiteRtTensorBufferTypeWebGpuTextureFp16,
  ),

  /// WebGPU image buffer object.
  webGpuImageBuffer(
    bindings.LiteRtTensorBufferType.kLiteRtTensorBufferTypeWebGpuImageBuffer,
  ),

  /// WebGPU FP16 image buffer object.
  webGpuImageBufferFp16(
    bindings
        .LiteRtTensorBufferType
        .kLiteRtTensorBufferTypeWebGpuImageBufferFp16,
  ),

  /// WebGPU packed buffer object.
  webGpuBufferPacked(
    bindings.LiteRtTensorBufferType.kLiteRtTensorBufferTypeWebGpuBufferPacked,
  ),

  /// Apple Metal buffer object.
  metalBuffer(
    bindings.LiteRtTensorBufferType.kLiteRtTensorBufferTypeMetalBuffer,
  ),

  /// Apple Metal FP16 buffer object.
  metalBufferFp16(
    bindings.LiteRtTensorBufferType.kLiteRtTensorBufferTypeMetalBufferFp16,
  ),

  /// Apple Metal texture object.
  metalTexture(
    bindings.LiteRtTensorBufferType.kLiteRtTensorBufferTypeMetalTexture,
  ),

  /// Apple Metal FP16 texture object.
  metalTextureFp16(
    bindings.LiteRtTensorBufferType.kLiteRtTensorBufferTypeMetalTextureFp16,
  ),

  /// Apple Metal packed buffer object.
  metalBufferPacked(
    bindings.LiteRtTensorBufferType.kLiteRtTensorBufferTypeMetalBufferPacked,
  ),

  /// Vulkan buffer object.
  vulkanBuffer(
    bindings.LiteRtTensorBufferType.kLiteRtTensorBufferTypeVulkanBuffer,
  ),

  /// Vulkan FP16 buffer object.
  vulkanBufferFp16(
    bindings.LiteRtTensorBufferType.kLiteRtTensorBufferTypeVulkanBufferFp16,
  ),

  /// Vulkan texture object.
  vulkanTexture(
    bindings.LiteRtTensorBufferType.kLiteRtTensorBufferTypeVulkanTexture,
  ),

  /// Vulkan FP16 texture object.
  vulkanTextureFp16(
    bindings.LiteRtTensorBufferType.kLiteRtTensorBufferTypeVulkanTextureFp16,
  ),

  /// Vulkan image buffer object.
  vulkanImageBuffer(
    bindings.LiteRtTensorBufferType.kLiteRtTensorBufferTypeVulkanImageBuffer,
  ),

  /// Vulkan FP16 image buffer object.
  vulkanImageBufferFp16(
    bindings
        .LiteRtTensorBufferType
        .kLiteRtTensorBufferTypeVulkanImageBufferFp16,
  ),

  /// Vulkan packed buffer object.
  vulkanBufferPacked(
    bindings.LiteRtTensorBufferType.kLiteRtTensorBufferTypeVulkanBufferPacked,
  ),

  /// User-defined custom tensor buffer type (`100..199`).
  userCustomBuffer(
    bindings.LiteRtTensorBufferType.kLiteRtTensorBufferTypeUserCustomBuffer,
  );

  const TensorBufferType(this.nativeValue);

  /// The underlying `LiteRtTensorBufferType` integer value.
  final int nativeValue;

  /// Maps a native `LiteRtTensorBufferType` integer [value] to
  /// [TensorBufferType].
  static TensorBufferType fromNative(int value) {
    if (value >=
            bindings
                .LiteRtTensorBufferType
                .kLiteRtTensorBufferTypeUserCustomBuffer &&
        value <=
            bindings
                .LiteRtTensorBufferType
                .kLiteRtTensorBufferTypeUserCustomBufferEnd) {
      return TensorBufferType.userCustomBuffer;
    }
    return switch (value) {
      bindings.LiteRtTensorBufferType.kLiteRtTensorBufferTypeUnknown =>
        TensorBufferType.unknown,
      bindings.LiteRtTensorBufferType.kLiteRtTensorBufferTypeHostMemory =>
        TensorBufferType.hostMemory,
      bindings.LiteRtTensorBufferType.kLiteRtTensorBufferTypeAhwb =>
        TensorBufferType.ahwb,
      bindings.LiteRtTensorBufferType.kLiteRtTensorBufferTypeIon =>
        TensorBufferType.ion,
      bindings.LiteRtTensorBufferType.kLiteRtTensorBufferTypeDmaBuf =>
        TensorBufferType.dmaBuf,
      bindings.LiteRtTensorBufferType.kLiteRtTensorBufferTypeFastRpc =>
        TensorBufferType.fastRpc,
      bindings.LiteRtTensorBufferType.kLiteRtTensorBufferTypeGlBuffer =>
        TensorBufferType.glBuffer,
      bindings.LiteRtTensorBufferType.kLiteRtTensorBufferTypeGlTexture =>
        TensorBufferType.glTexture,
      bindings.LiteRtTensorBufferType.kLiteRtTensorBufferTypeOpenClBuffer =>
        TensorBufferType.openClBuffer,
      bindings.LiteRtTensorBufferType.kLiteRtTensorBufferTypeOpenClBufferFp16 =>
        TensorBufferType.openClBufferFp16,
      bindings.LiteRtTensorBufferType.kLiteRtTensorBufferTypeOpenClTexture =>
        TensorBufferType.openClTexture,
      bindings
          .LiteRtTensorBufferType
          .kLiteRtTensorBufferTypeOpenClTextureFp16 =>
        TensorBufferType.openClTextureFp16,
      bindings
          .LiteRtTensorBufferType
          .kLiteRtTensorBufferTypeOpenClBufferPacked =>
        TensorBufferType.openClBufferPacked,
      bindings
          .LiteRtTensorBufferType
          .kLiteRtTensorBufferTypeOpenClImageBuffer =>
        TensorBufferType.openClImageBuffer,
      bindings
          .LiteRtTensorBufferType
          .kLiteRtTensorBufferTypeOpenClImageBufferFp16 =>
        TensorBufferType.openClImageBufferFp16,
      bindings.LiteRtTensorBufferType.kLiteRtTensorBufferTypeWebGpuBuffer =>
        TensorBufferType.webGpuBuffer,
      bindings.LiteRtTensorBufferType.kLiteRtTensorBufferTypeWebGpuBufferFp16 =>
        TensorBufferType.webGpuBufferFp16,
      bindings.LiteRtTensorBufferType.kLiteRtTensorBufferTypeWebGpuTexture =>
        TensorBufferType.webGpuTexture,
      bindings
          .LiteRtTensorBufferType
          .kLiteRtTensorBufferTypeWebGpuTextureFp16 =>
        TensorBufferType.webGpuTextureFp16,
      bindings
          .LiteRtTensorBufferType
          .kLiteRtTensorBufferTypeWebGpuImageBuffer =>
        TensorBufferType.webGpuImageBuffer,
      bindings
          .LiteRtTensorBufferType
          .kLiteRtTensorBufferTypeWebGpuImageBufferFp16 =>
        TensorBufferType.webGpuImageBufferFp16,
      bindings
          .LiteRtTensorBufferType
          .kLiteRtTensorBufferTypeWebGpuBufferPacked =>
        TensorBufferType.webGpuBufferPacked,
      bindings.LiteRtTensorBufferType.kLiteRtTensorBufferTypeMetalBuffer =>
        TensorBufferType.metalBuffer,
      bindings.LiteRtTensorBufferType.kLiteRtTensorBufferTypeMetalBufferFp16 =>
        TensorBufferType.metalBufferFp16,
      bindings.LiteRtTensorBufferType.kLiteRtTensorBufferTypeMetalTexture =>
        TensorBufferType.metalTexture,
      bindings.LiteRtTensorBufferType.kLiteRtTensorBufferTypeMetalTextureFp16 =>
        TensorBufferType.metalTextureFp16,
      bindings
          .LiteRtTensorBufferType
          .kLiteRtTensorBufferTypeMetalBufferPacked =>
        TensorBufferType.metalBufferPacked,
      bindings.LiteRtTensorBufferType.kLiteRtTensorBufferTypeVulkanBuffer =>
        TensorBufferType.vulkanBuffer,
      bindings.LiteRtTensorBufferType.kLiteRtTensorBufferTypeVulkanBufferFp16 =>
        TensorBufferType.vulkanBufferFp16,
      bindings.LiteRtTensorBufferType.kLiteRtTensorBufferTypeVulkanTexture =>
        TensorBufferType.vulkanTexture,
      bindings
          .LiteRtTensorBufferType
          .kLiteRtTensorBufferTypeVulkanTextureFp16 =>
        TensorBufferType.vulkanTextureFp16,
      bindings
          .LiteRtTensorBufferType
          .kLiteRtTensorBufferTypeVulkanImageBuffer =>
        TensorBufferType.vulkanImageBuffer,
      bindings
          .LiteRtTensorBufferType
          .kLiteRtTensorBufferTypeVulkanImageBufferFp16 =>
        TensorBufferType.vulkanImageBufferFp16,
      bindings
          .LiteRtTensorBufferType
          .kLiteRtTensorBufferTypeVulkanBufferPacked =>
        TensorBufferType.vulkanBufferPacked,
      _ => TensorBufferType.unknown,
    };
  }
}

/// Access mode when locking a [TensorBuffer] for host CPU access.
enum TensorBufferLockMode {
  /// Lock the buffer for reading on the host CPU.
  read(bindings.LiteRtTensorBufferLockMode.kLiteRtTensorBufferLockModeRead),

  /// Lock the buffer for writing from the host CPU.
  write(bindings.LiteRtTensorBufferLockMode.kLiteRtTensorBufferLockModeWrite),

  /// Lock the buffer for both reading and writing on the host CPU.
  readWrite(
    bindings.LiteRtTensorBufferLockMode.kLiteRtTensorBufferLockModeReadWrite,
  );

  const TensorBufferLockMode(this.nativeValue);

  /// The underlying `LiteRtTensorBufferLockMode` integer value.
  final int nativeValue;
}

/// Allocation requirements for an input or output tensor of a compiled model.
@immutable
final class TensorBufferRequirements {
  /// Creates a [TensorBufferRequirements].
  TensorBufferRequirements({
    required this.bufferSize,
    required this.alignment,
    required List<TensorBufferType> supportedTypes,
  }) : supportedTypes = List<TensorBufferType>.unmodifiable(supportedTypes);

  /// Required buffer allocation size in bytes.
  final int bufferSize;

  /// Required byte alignment for the backing buffer.
  final int alignment;

  /// Unmodifiable list of supported [TensorBufferType] values, in preference
  /// order.
  final List<TensorBufferType> supportedTypes;

  @override
  bool operator ==(Object other) {
    if (identical(this, other)) {
      return true;
    }
    return other is TensorBufferRequirements &&
        bufferSize == other.bufferSize &&
        alignment == other.alignment &&
        _typeListEquals(supportedTypes, other.supportedTypes);
  }

  @override
  int get hashCode =>
      Object.hash(bufferSize, alignment, Object.hashAll(supportedTypes));

  @override
  String toString() =>
      'TensorBufferRequirements(bufferSize: $bufferSize, '
      'alignment: $alignment, supportedTypes: $supportedTypes)';
}

final class _TensorBufferResources {
  _TensorBufferResources(this.handle, {this.keepEnvAlive});

  bindings.LiteRtTensorBuffer handle;
  // Keeps the creating Environment strongly reachable until this TensorBuffer
  // is destroyed (does not dispose it).
  Environment? keepEnvAlive;
  bool disposed = false;

  void dispose() {
    if (disposed) {
      return;
    }
    disposed = true;
    final current = handle;
    handle = ffi.nullptr;
    if (current != ffi.nullptr) {
      bindings.LiteRtDestroyTensorBuffer(current);
    }
    keepEnvAlive = null;
  }
}

/// A native LiteRT tensor buffer holding input or output tensor data.
///
/// Call [dispose] when finished to release native memory deterministically. A
/// GC [Finalizer] also releases the buffer if [dispose] is not called.
final class TensorBuffer implements ffi.Finalizable {
  TensorBuffer._(this._resources) {
    _finalizer.attach(this, _resources, detach: this);
  }

  /// Creates a managed [TensorBuffer] allocated by LiteRT for [tensorType].
  ///
  /// Defaults to [TensorBufferType.hostMemory]. If [bufferSize] is omitted,
  /// [TensorType.byteSize] is used; an [ArgumentError] is thrown if neither is
  /// available (for example, for a dynamic shape).
  factory TensorBuffer.managed(
    Environment environment,
    TensorType tensorType, {
    TensorBufferType bufferType = TensorBufferType.hostMemory,
    int? bufferSize,
  }) {
    final resolvedSize = bufferSize ?? tensorType.byteSize;
    if (resolvedSize == null) {
      throw ArgumentError.value(
        bufferSize,
        'bufferSize',
        'bufferSize is required when tensorType has dynamic dimensions or '
            'variable element size.',
      );
    }
    if (resolvedSize < 0) {
      throw ArgumentError.value(
        resolvedSize,
        'bufferSize',
        'Buffer size must be non-negative.',
      );
    }
    final envHandle = environment.pointer;
    final bufferHandle = using((arena) {
      final rankedPtr = arena<bindings.LiteRtRankedTensorType>();
      tensorType.writeToNative(rankedPtr.ref);
      final outBuf = arena<bindings.LiteRtTensorBuffer>();
      checkLiteRtStatus(
        bindings.LiteRtCreateManagedTensorBuffer(
          envHandle,
          bufferType.nativeValue,
          rankedPtr,
          resolvedSize,
          outBuf,
        ),
        'LiteRtCreateManagedTensorBuffer',
      );
      return outBuf.value;
    });
    return TensorBuffer._(
      _TensorBufferResources(bufferHandle, keepEnvAlive: environment),
    );
  }

  /// Wraps an already-created native `LiteRtTensorBuffer` handle.
  @internal
  factory TensorBuffer.fromHandle(
    bindings.LiteRtTensorBuffer handle, {
    Environment? environment,
  }) {
    if (handle == ffi.nullptr) {
      throw ArgumentError.value(
        handle,
        'handle',
        'Native LiteRtTensorBuffer handle must not be null.',
      );
    }
    return TensorBuffer._(
      _TensorBufferResources(handle, keepEnvAlive: environment),
    );
  }

  static final Finalizer<_TensorBufferResources> _finalizer = Finalizer(
    (resources) => resources.dispose(),
  );

  final _TensorBufferResources _resources;

  /// Whether [dispose] has been called on this tensor buffer.
  bool get isDisposed => _resources.disposed;

  /// The underlying native `LiteRtTensorBuffer` handle.
  ///
  /// Throws a [StateError] if this tensor buffer has been disposed.
  bindings.LiteRtTensorBuffer get pointer {
    _ensureNotDisposed();
    return _resources.handle;
  }

  /// The ranked [TensorType] of this buffer.
  TensorType get tensorType {
    final handle = pointer;
    return using((arena) {
      final typePtr = arena<bindings.LiteRtRankedTensorType>();
      checkLiteRtStatus(
        bindings.LiteRtGetTensorBufferTensorType(handle, typePtr),
        'LiteRtGetTensorBufferTensorType',
      );
      return TensorType.fromNative(typePtr.ref);
    });
  }

  /// The backing [TensorBufferType] of this buffer.
  TensorBufferType get bufferType {
    final handle = pointer;
    return using((arena) {
      final typePtr = arena<ffi.UnsignedInt>();
      checkLiteRtStatus(
        bindings.LiteRtGetTensorBufferType(handle, typePtr),
        'LiteRtGetTensorBufferType',
      );
      return TensorBufferType.fromNative(typePtr.value);
    });
  }

  /// The total underlying hardware buffer size in bytes (may include padding
  /// or strides).
  int get size {
    final handle = pointer;
    return using((arena) {
      final sizePtr = arena<ffi.Size>();
      checkLiteRtStatus(
        bindings.LiteRtGetTensorBufferSize(handle, sizePtr),
        'LiteRtGetTensorBufferSize',
      );
      return sizePtr.value;
    });
  }

  /// The packed byte size used when locking the buffer for host CPU access.
  int get packedSize {
    final handle = pointer;
    return using((arena) {
      final sizePtr = arena<ffi.Size>();
      checkLiteRtStatus(
        bindings.LiteRtGetTensorBufferPackedSize(handle, sizePtr),
        'LiteRtGetTensorBufferPackedSize',
      );
      return sizePtr.value;
    });
  }

  /// Locks this buffer for host memory access in [mode], invokes [action] with
  /// a [Uint8List] view of [packedSize] bytes, and unlocks the buffer before
  /// returning.
  ///
  /// The [Uint8List] passed to [action] is only valid during the callback and
  /// must not be retained after [withLockedBytes] returns.
  R withLockedBytes<R>(
    TensorBufferLockMode mode,
    R Function(Uint8List bytes) action,
  ) {
    final handle = pointer;
    final byteLength = packedSize;
    final hostPtr = using((arena) {
      final outPtr = arena<ffi.Pointer<ffi.Void>>();
      checkLiteRtStatus(
        bindings.LiteRtLockTensorBuffer(handle, outPtr, mode.nativeValue),
        'LiteRtLockTensorBuffer',
      );
      return outPtr.value;
    });

    var unlockStatus = bindings.LiteRtStatus.kLiteRtStatusOk;
    var actionThrew = true;
    late final R result;
    try {
      final view = byteLength == 0
          ? Uint8List(0)
          : hostPtr == ffi.nullptr
          ? throw StateError(
              'LiteRtLockTensorBuffer returned a null host memory pointer '
              'for a $byteLength-byte buffer.',
            )
          : hostPtr.cast<ffi.Uint8>().asTypedList(byteLength);
      result = action(view);
      actionThrew = false;
    } finally {
      unlockStatus = bindings.LiteRtUnlockTensorBuffer(handle);
    }

    if (!actionThrew) {
      checkLiteRtStatus(unlockStatus, 'LiteRtUnlockTensorBuffer');
    }
    return result;
  }

  /// Copies raw [data] bytes into this buffer.
  ///
  /// Throws an [ArgumentError] if `data.length` does not equal [packedSize].
  void writeBytes(Uint8List data) {
    final expected = packedSize;
    if (data.length != expected) {
      throw ArgumentError.value(
        data.length,
        'data.length',
        'Expected $expected bytes for tensor buffer, got ${data.length}.',
      );
    }
    withLockedBytes(TensorBufferLockMode.write, (bytes) {
      bytes.setAll(0, data);
    });
  }

  /// Reads a fresh Dart-owned copy of all [packedSize] bytes from this buffer.
  Uint8List readBytes() {
    return withLockedBytes(TensorBufferLockMode.read, Uint8List.fromList);
  }

  /// Copies the raw bytes of any [TypedData] view into this buffer.
  ///
  /// Throws an [ArgumentError] if `data.lengthInBytes` does not equal
  /// [packedSize].
  void writeTypedData(TypedData data) {
    final view = Uint8List.view(
      data.buffer,
      data.offsetInBytes,
      data.lengthInBytes,
    );
    writeBytes(view);
  }

  /// Copies 32-bit floating-point [data] into this buffer.
  void writeFloat32(Float32List data) => writeTypedData(data);

  /// Reads this buffer's contents as a new [Float32List].
  Float32List readFloat32() =>
      _readTypedData(Float32List.bytesPerElement, Float32List.new);

  /// Copies 64-bit floating-point [data] into this buffer.
  void writeFloat64(Float64List data) => writeTypedData(data);

  /// Reads this buffer's contents as a new [Float64List].
  Float64List readFloat64() =>
      _readTypedData(Float64List.bytesPerElement, Float64List.new);

  /// Copies 32-bit signed integer [data] into this buffer.
  void writeInt32(Int32List data) => writeTypedData(data);

  /// Reads this buffer's contents as a new [Int32List].
  Int32List readInt32() =>
      _readTypedData(Int32List.bytesPerElement, Int32List.new);

  /// Copies 64-bit signed integer [data] into this buffer.
  void writeInt64(Int64List data) => writeTypedData(data);

  /// Reads this buffer's contents as a new [Int64List].
  Int64List readInt64() =>
      _readTypedData(Int64List.bytesPerElement, Int64List.new);

  /// Copies 16-bit signed integer [data] into this buffer.
  void writeInt16(Int16List data) => writeTypedData(data);

  /// Reads this buffer's contents as a new [Int16List].
  Int16List readInt16() =>
      _readTypedData(Int16List.bytesPerElement, Int16List.new);

  /// Copies 16-bit unsigned integer [data] into this buffer.
  void writeUint16(Uint16List data) => writeTypedData(data);

  /// Reads this buffer's contents as a new [Uint16List].
  Uint16List readUint16() =>
      _readTypedData(Uint16List.bytesPerElement, Uint16List.new);

  /// Copies 8-bit signed integer [data] into this buffer.
  void writeInt8(Int8List data) => writeTypedData(data);

  /// Reads this buffer's contents as a new [Int8List].
  Int8List readInt8() => _readTypedData(Int8List.bytesPerElement, Int8List.new);

  /// Copies 8-bit unsigned integer [data] into this buffer.
  void writeUint8(Uint8List data) => writeBytes(data);

  /// Reads this buffer's contents as a new [Uint8List].
  Uint8List readUint8() => readBytes();

  /// Releases the native `LiteRtTensorBuffer`.
  ///
  /// Calling this method more than once is a safe no-op.
  void dispose() {
    if (_resources.disposed) {
      return;
    }
    _finalizer.detach(this);
    _resources.dispose();
  }

  T _readTypedData<T extends TypedData>(
    int bytesPerElement,
    T Function(int elementCount) allocate,
  ) {
    final byteLength = packedSize;
    if (byteLength % bytesPerElement != 0) {
      throw StateError(
        'Tensor buffer packed size ($byteLength bytes) is not a multiple of '
        '$bytesPerElement.',
      );
    }
    final result = allocate(byteLength ~/ bytesPerElement);
    withLockedBytes(TensorBufferLockMode.read, (bytes) {
      result.buffer.asUint8List(0, byteLength).setAll(0, bytes);
    });
    return result;
  }

  void _ensureNotDisposed() {
    if (_resources.disposed) {
      throw StateError('TensorBuffer has been disposed.');
    }
  }
}

bool _typeListEquals(List<TensorBufferType> a, List<TensorBufferType> b) {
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
