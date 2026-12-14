// Copyright (c) 2026, Moritz and litert Dart package contributors.
// Licensed under the Apache License, Version 2.0 (see LICENSE).

import 'dart:ffi' as ffi;
import 'dart:typed_data';

import 'package:ffi/ffi.dart';

import 'bindings/litert_bindings.g.dart' as bindings;
import 'environment.dart';
import 'status.dart';
import 'tensor_type.dart';

final class _ModelResources {
  _ModelResources({
    required this.handle,
    required Environment environment,
    required this.ownsEnvironment,
    this.ownedBuffer,
  }) : _environment = environment;

  bindings.LiteRtModel handle;
  ffi.Pointer<ffi.Uint8>? ownedBuffer;
  Environment? _environment;
  final bool ownsEnvironment;
  bool disposed = false;

  Environment get environment => _environment!;

  void dispose() {
    if (disposed) {
      return;
    }
    disposed = true;

    // 1. Destroy the LiteRtModel while its backing buffer and environment are
    //    still alive.
    final currentHandle = handle;
    handle = ffi.nullptr;
    if (currentHandle != ffi.nullptr) {
      bindings.LiteRtDestroyModel(currentHandle);
    }

    // 2. Free the copied flatbuffer memory if created from a byte buffer.
    final currentBuffer = ownedBuffer;
    ownedBuffer = null;
    if (currentBuffer != null && currentBuffer != ffi.nullptr) {
      calloc.free(currentBuffer);
    }

    // 3. Destroy the environment if this Model created it, then drop the
    //    reference so any caller-owned Environment can be finalized.
    final env = _environment;
    _environment = null;
    if (ownsEnvironment) {
      env?.dispose();
    }
  }
}

/// A loaded LiteRT model (`.tflite` flatbuffer) with inspectable signatures
/// and metadata.
///
/// Call [dispose] when finished to release native memory deterministically. A
/// GC [Finalizer] also frees the model, any owned flatbuffer copy, and any
/// internally created [Environment] in strict teardown order.
final class Model implements ffi.Finalizable {
  Model._(this._resources) {
    _finalizer.attach(this, _resources, detach: this);
  }

  /// Loads a LiteRT model from the file at [path].
  ///
  /// If [environment] is omitted, an internal [Environment] is created and
  /// disposed when this model is disposed. It registers all accelerators, as
  /// the model can be compiled for any of them, see
  /// [EnvironmentOptions.acceleratorsToRegister].
  factory Model.fromFile(String path, {Environment? environment}) {
    final ownsEnvironment = environment == null;
    final env = environment ?? Environment.create();
    try {
      final envHandle = env.pointer;
      final modelHandle = using((arena) {
        final pathPtr = path.toNativeUtf8(allocator: arena).cast<ffi.Char>();
        final outModel = arena<bindings.LiteRtModel>();
        checkLiteRtStatus(
          bindings.LiteRtCreateModelFromFile(envHandle, pathPtr, outModel),
          'LiteRtCreateModelFromFile',
          details: 'path: $path',
        );
        return outModel.value;
      });
      return Model._(
        _ModelResources(
          handle: modelHandle,
          environment: env,
          ownsEnvironment: ownsEnvironment,
        ),
      );
    } catch (_) {
      if (ownsEnvironment) {
        env.dispose();
      }
      rethrow;
    }
  }

  /// Loads a LiteRT model from an in-memory `.tflite` flatbuffer [bytes].
  ///
  /// Copies [bytes] into native memory that stays alive until this model is
  /// disposed. Throws an [ArgumentError] if [bytes] is empty.
  ///
  /// If [environment] is omitted, an internal [Environment] is created and
  /// disposed when this model is disposed. It registers all accelerators, as
  /// the model can be compiled for any of them, see
  /// [EnvironmentOptions.acceleratorsToRegister].
  factory Model.fromBuffer(Uint8List bytes, {Environment? environment}) {
    if (bytes.isEmpty) {
      throw ArgumentError.value(
        bytes,
        'bytes',
        'Model buffer must not be empty.',
      );
    }
    final ownsEnvironment = environment == null;
    final env = environment ?? Environment.create();
    ffi.Pointer<ffi.Uint8>? nativeBuffer;
    try {
      final envHandle = env.pointer;
      nativeBuffer = calloc<ffi.Uint8>(bytes.length);
      nativeBuffer.asTypedList(bytes.length).setAll(0, bytes);

      final modelHandle = using((arena) {
        final outModel = arena<bindings.LiteRtModel>();
        checkLiteRtStatus(
          bindings.LiteRtCreateModelFromBuffer(
            envHandle,
            nativeBuffer!.cast<ffi.Void>(),
            bytes.length,
            outModel,
          ),
          'LiteRtCreateModelFromBuffer',
        );
        return outModel.value;
      });
      return Model._(
        _ModelResources(
          handle: modelHandle,
          environment: env,
          ownsEnvironment: ownsEnvironment,
          ownedBuffer: nativeBuffer,
        ),
      );
    } catch (_) {
      if (nativeBuffer != null && nativeBuffer != ffi.nullptr) {
        calloc.free(nativeBuffer);
      }
      if (ownsEnvironment) {
        env.dispose();
      }
      rethrow;
    }
  }

  static final Finalizer<_ModelResources> _finalizer = Finalizer(
    (resources) => resources.dispose(),
  );

  final _ModelResources _resources;
  List<SignatureInfo>? _cachedSignatures;

  /// Whether [dispose] has been called on this model.
  bool get isDisposed => _resources.disposed;

  /// The underlying native `LiteRtModel` handle.
  ///
  /// Throws a [StateError] if this model has been disposed.
  bindings.LiteRtModel get pointer {
    _ensureNotDisposed();
    return _resources.handle;
  }

  /// The [Environment] associated with this model.
  ///
  /// Throws a [StateError] if this model has been disposed.
  Environment get environment {
    _ensureNotDisposed();
    return _resources.environment;
  }

  /// Unmodifiable list of all signatures defined in this model.
  List<SignatureInfo> get signatures {
    _ensureNotDisposed();
    final cached = _cachedSignatures;
    if (cached != null) {
      return cached;
    }
    final loaded = _loadSignatures(_resources.handle);
    _cachedSignatures = loaded;
    return loaded;
  }

  /// Returns the signature with the given [key], or the default signature (at
  /// index `0`) when [key] is `null`.
  ///
  /// Throws an [ArgumentError] if [key] does not match any signature, or a
  /// [StateError] if the model has no signatures.
  SignatureInfo signature([String? key]) {
    final all = signatures;
    if (key == null) {
      if (all.isEmpty) {
        throw StateError('Model defines no signatures.');
      }
      return all.first;
    }
    for (final sig in all) {
      if (sig.key == key) {
        return sig;
      }
    }
    throw ArgumentError.value(
      key,
      'key',
      'No signature found with key "$key". '
          'Available keys: ${all.map((s) => s.key).toList()}.',
    );
  }

  /// Reads the raw metadata bytes stored under [key], or returns `null` if no
  /// metadata entry exists for [key].
  Uint8List? metadata(String key) {
    final handle = pointer;
    return using((arena) {
      final keyPtr = key.toNativeUtf8(allocator: arena).cast<ffi.Char>();
      final bufPtr = arena<ffi.Pointer<ffi.Void>>();
      final sizePtr = arena<ffi.Size>();
      final status = bindings.LiteRtGetModelMetadata(
        handle,
        keyPtr,
        bufPtr,
        sizePtr,
      );
      if (status == bindings.LiteRtStatus.kLiteRtStatusErrorNotFound) {
        return null;
      }
      checkLiteRtStatus(status, 'LiteRtGetModelMetadata');
      final size = sizePtr.value;
      final rawBuf = bufPtr.value;
      if (size == 0 || rawBuf == ffi.nullptr) {
        return Uint8List(0);
      }
      return Uint8List.fromList(rawBuf.cast<ffi.Uint8>().asTypedList(size));
    });
  }

  /// Releases the native `LiteRtModel` and any buffer or [Environment] owned
  /// by this model.
  ///
  /// Calling this method more than once is a safe no-op.
  void dispose() {
    if (_resources.disposed) {
      return;
    }
    _finalizer.detach(this);
    _cachedSignatures = null;
    _resources.dispose();
  }

  void _ensureNotDisposed() {
    if (_resources.disposed) {
      throw StateError('Model has been disposed.');
    }
  }

  static List<SignatureInfo> _loadSignatures(bindings.LiteRtModel model) {
    return using((arena) {
      final numSignaturesPtr = arena<bindings.LiteRtParamIndex>();
      checkLiteRtStatus(
        bindings.LiteRtGetNumModelSignatures(model, numSignaturesPtr),
        'LiteRtGetNumModelSignatures',
      );
      final numSignatures = numSignaturesPtr.value;
      final result = <SignatureInfo>[];

      final sigPtr = arena<bindings.LiteRtSignature>();
      final keyPtr = arena<ffi.Pointer<ffi.Char>>();
      final countPtr = arena<bindings.LiteRtParamIndex>();
      final namePtr = arena<ffi.Pointer<ffi.Char>>();
      final tensorPtr = arena<bindings.LiteRtTensor>();

      for (var sigIdx = 0; sigIdx < numSignatures; sigIdx++) {
        checkLiteRtStatus(
          bindings.LiteRtGetModelSignature(model, sigIdx, sigPtr),
          'LiteRtGetModelSignature',
        );
        final sig = sigPtr.value;

        checkLiteRtStatus(
          bindings.LiteRtGetSignatureKey(sig, keyPtr),
          'LiteRtGetSignatureKey',
        );
        final key = keyPtr.value == ffi.nullptr
            ? ''
            : keyPtr.value.cast<Utf8>().toDartString();

        // Inputs.
        checkLiteRtStatus(
          bindings.LiteRtGetNumSignatureInputs(sig, countPtr),
          'LiteRtGetNumSignatureInputs',
        );
        final numInputs = countPtr.value;
        final inputs = <TensorInfo>[];
        for (var i = 0; i < numInputs; i++) {
          checkLiteRtStatus(
            bindings.LiteRtGetSignatureInputName(sig, i, namePtr),
            'LiteRtGetSignatureInputName',
          );
          final sigName = namePtr.value == ffi.nullptr
              ? ''
              : namePtr.value.cast<Utf8>().toDartString();
          checkLiteRtStatus(
            bindings.LiteRtGetSignatureInputTensorByIndex(sig, i, tensorPtr),
            'LiteRtGetSignatureInputTensorByIndex',
          );
          inputs.add(_readTensorInfo(tensorPtr.value, i, sigName, arena));
        }

        // Outputs.
        checkLiteRtStatus(
          bindings.LiteRtGetNumSignatureOutputs(sig, countPtr),
          'LiteRtGetNumSignatureOutputs',
        );
        final numOutputs = countPtr.value;
        final outputs = <TensorInfo>[];
        for (var i = 0; i < numOutputs; i++) {
          checkLiteRtStatus(
            bindings.LiteRtGetSignatureOutputName(sig, i, namePtr),
            'LiteRtGetSignatureOutputName',
          );
          final sigName = namePtr.value == ffi.nullptr
              ? ''
              : namePtr.value.cast<Utf8>().toDartString();
          checkLiteRtStatus(
            bindings.LiteRtGetSignatureOutputTensorByIndex(sig, i, tensorPtr),
            'LiteRtGetSignatureOutputTensorByIndex',
          );
          outputs.add(_readTensorInfo(tensorPtr.value, i, sigName, arena));
        }

        result.add(
          SignatureInfo(
            key: key,
            index: sigIdx,
            inputs: inputs,
            outputs: outputs,
          ),
        );
      }

      return List<SignatureInfo>.unmodifiable(result);
    });
  }

  static TensorInfo _readTensorInfo(
    bindings.LiteRtTensor tensor,
    int index,
    String signatureName,
    Arena arena,
  ) {
    var name = signatureName;
    if (name.isEmpty) {
      final tensorNamePtr = arena<ffi.Pointer<ffi.Char>>();
      final nameStatus = bindings.LiteRtGetTensorName(tensor, tensorNamePtr);
      if (nameStatus == bindings.LiteRtStatus.kLiteRtStatusOk &&
          tensorNamePtr.value != ffi.nullptr) {
        name = tensorNamePtr.value.cast<Utf8>().toDartString();
      }
    }

    TensorType? tensorType;
    final typeIdPtr = arena<ffi.UnsignedInt>();
    checkLiteRtStatus(
      bindings.LiteRtGetTensorTypeId(tensor, typeIdPtr),
      'LiteRtGetTensorTypeId',
    );
    if (typeIdPtr.value ==
        bindings.LiteRtTensorTypeId.kLiteRtRankedTensorType) {
      final rankedPtr = arena<bindings.LiteRtRankedTensorType>();
      checkLiteRtStatus(
        bindings.LiteRtGetRankedTensorType(tensor, rankedPtr),
        'LiteRtGetRankedTensorType',
      );
      tensorType = TensorType.fromNative(rankedPtr.ref);
    }

    final qTypeIdPtr = arena<ffi.UnsignedInt>();
    checkLiteRtStatus(
      bindings.LiteRtGetQuantizationTypeId(tensor, qTypeIdPtr),
      'LiteRtGetQuantizationTypeId',
    );
    final quantizationType = QuantizationType.fromNative(qTypeIdPtr.value);

    PerTensorQuantization? perTensor;
    PerChannelQuantization? perChannel;
    if (quantizationType == QuantizationType.perTensor) {
      final ptPtr = arena<bindings.LiteRtQuantizationPerTensor>();
      checkLiteRtStatus(
        bindings.LiteRtGetPerTensorQuantization(tensor, ptPtr),
        'LiteRtGetPerTensorQuantization',
      );
      perTensor = PerTensorQuantization(
        scale: ptPtr.ref.scale,
        zeroPoint: ptPtr.ref.zero_point,
      );
    } else if (quantizationType == QuantizationType.perChannel) {
      final pcPtr = arena<bindings.LiteRtQuantizationPerChannel>();
      checkLiteRtStatus(
        bindings.LiteRtGetPerChannelQuantization(tensor, pcPtr),
        'LiteRtGetPerChannelQuantization',
      );
      final ref = pcPtr.ref;
      final count = ref.num_channels;
      final scales = count == 0 || ref.scales == ffi.nullptr
          ? const <double>[]
          : List<double>.generate(count, (i) => ref.scales[i], growable: false);
      final zeroPoints = count == 0 || ref.zero_points == ffi.nullptr
          ? const <int>[]
          : List<int>.generate(
              count,
              (i) => ref.zero_points[i],
              growable: false,
            );
      perChannel = PerChannelQuantization(
        scales: scales,
        zeroPoints: zeroPoints,
        quantizedDimension: ref.quantized_dimension,
      );
    }

    return TensorInfo(
      name: name,
      index: index,
      type: tensorType,
      quantizationType: quantizationType,
      perTensorQuantization: perTensor,
      perChannelQuantization: perChannel,
    );
  }
}
