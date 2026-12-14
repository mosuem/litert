// Copyright (c) 2026, Moritz and litert Dart package contributors.
// Licensed under the Apache License, Version 2.0 (see LICENSE).

import 'dart:ffi' as ffi;
import 'dart:io' show Platform;
import 'dart:typed_data';

import 'package:ffi/ffi.dart';

import 'bindings/litert_bindings.g.dart' as bindings;
import 'environment.dart';
import 'model.dart';
import 'options.dart';
import 'status.dart';
import 'tensor_buffer.dart';
import 'tensor_type.dart';

final class _CompiledModelResources {
  _CompiledModelResources({
    required this.handle,
    required Model model,
    required Environment environment,
    required this.ownsModel,
    required this.ownsEnvironment,
  }) : _model = model,
       _environment = environment;

  bindings.LiteRtCompiledModel handle;
  Model? _model;
  Environment? _environment;
  final bool ownsModel;
  final bool ownsEnvironment;
  bool disposed = false;

  Model get model => _model!;
  Environment get environment => _environment!;

  void dispose() {
    if (disposed) {
      return;
    }
    disposed = true;

    // Strict teardown order: CompiledModel -> owned Model -> owned Environment.
    final currentHandle = handle;
    handle = ffi.nullptr;
    if (currentHandle != ffi.nullptr) {
      bindings.LiteRtDestroyCompiledModel(currentHandle);
    }

    final currentModel = _model;
    _model = null;
    if (ownsModel) {
      currentModel?.dispose();
    }

    final currentEnv = _environment;
    _environment = null;
    if (ownsEnvironment) {
      currentEnv?.dispose();
    }
  }
}

/// A compiled LiteRT model ready for hardware-accelerated inference.
///
/// Create an instance using [CompiledModel.fromFile],
/// [CompiledModel.fromBuffer], or [CompiledModel.fromModel], then allocate
/// input/output [TensorBuffer]s and invoke [run], or use the one-shot
/// [runFloat32] and [runBytes] helpers.
///
/// Call [dispose] when finished to release native resources deterministically.
/// A GC [Finalizer] also destroys the compiled model and any internally owned
/// [Model] and [Environment] in strict teardown order.
final class CompiledModel implements ffi.Finalizable {
  CompiledModel._(this._resources) {
    _finalizer.attach(this, _resources, detach: this);
  }

  /// Compiles an already-loaded [model] with optional [environment] and
  /// [options].
  ///
  /// If [environment] is omitted, `model.environment` is used. Neither [model]
  /// nor [environment] is disposed when this [CompiledModel] is disposed.
  ///
  /// The environment has to have registered the accelerators of [options], see
  /// [EnvironmentOptions.acceleratorsToRegister].
  factory CompiledModel.fromModel(
    Model model, {
    Environment? environment,
    CompiledModelOptions? options,
  }) {
    final env = environment ?? model.environment;
    final envHandle = env.pointer;
    final modelHandle = model.pointer;
    final handle = _createCompiledModelHandle(envHandle, modelHandle, options);
    return CompiledModel._(
      _CompiledModelResources(
        handle: handle,
        model: model,
        environment: env,
        ownsModel: false,
        ownsEnvironment: false,
      ),
    );
  }

  /// Loads and compiles a LiteRT model directly from the file at [path].
  ///
  /// The internally loaded [Model] (and internally created [Environment], when
  /// [environment] is omitted) are disposed automatically when this
  /// [CompiledModel] is disposed. The internally created [Environment] only
  /// registers the accelerators of [options], see
  /// [EnvironmentOptions.acceleratorsToRegister].
  factory CompiledModel.fromFile(
    String path, {
    Environment? environment,
    CompiledModelOptions? options,
  }) {
    final ownsEnvironment = environment == null;
    final env = environment ?? _createEnvironmentFor(options);
    Model? model;
    try {
      model = Model.fromFile(path, environment: env);
      final handle = _createCompiledModelHandle(
        env.pointer,
        model.pointer,
        options,
      );
      return CompiledModel._(
        _CompiledModelResources(
          handle: handle,
          model: model,
          environment: env,
          ownsModel: true,
          ownsEnvironment: ownsEnvironment,
        ),
      );
    } catch (_) {
      model?.dispose();
      if (ownsEnvironment) {
        env.dispose();
      }
      rethrow;
    }
  }

  /// Loads and compiles a LiteRT model directly from flatbuffer [bytes].
  ///
  /// The internally loaded [Model] (and internally created [Environment], when
  /// [environment] is omitted) are disposed automatically when this
  /// [CompiledModel] is disposed. The internally created [Environment] only
  /// registers the accelerators of [options], see
  /// [EnvironmentOptions.acceleratorsToRegister].
  factory CompiledModel.fromBuffer(
    Uint8List bytes, {
    Environment? environment,
    CompiledModelOptions? options,
  }) {
    final ownsEnvironment = environment == null;
    final env = environment ?? _createEnvironmentFor(options);
    Model? model;
    try {
      model = Model.fromBuffer(bytes, environment: env);
      final handle = _createCompiledModelHandle(
        env.pointer,
        model.pointer,
        options,
      );
      return CompiledModel._(
        _CompiledModelResources(
          handle: handle,
          model: model,
          environment: env,
          ownsModel: true,
          ownsEnvironment: ownsEnvironment,
        ),
      );
    } catch (_) {
      model?.dispose();
      if (ownsEnvironment) {
        env.dispose();
      }
      rethrow;
    }
  }

  static final Finalizer<_CompiledModelResources> _finalizer = Finalizer(
    (resources) => resources.dispose(),
  );

  final _CompiledModelResources _resources;

  /// Whether [dispose] has been called on this compiled model.
  bool get isDisposed => _resources.disposed;

  /// The underlying native `LiteRtCompiledModel` handle.
  ///
  /// Throws a [StateError] if this compiled model has been disposed.
  bindings.LiteRtCompiledModel get pointer {
    _ensureNotDisposed();
    return _resources.handle;
  }

  /// Unmodifiable list of all signatures defined in the underlying model.
  List<SignatureInfo> get signatures {
    _ensureNotDisposed();
    return _resources.model.signatures;
  }

  /// Returns the signature with the given [key], or the default signature (at
  /// index `0`) when [key] is `null`.
  SignatureInfo signature([String? key]) {
    _ensureNotDisposed();
    return _resources.model.signature(key);
  }

  /// Whether the model is fully accelerated by the selected hardware
  /// accelerator(s).
  bool get isFullyAccelerated {
    final handle = pointer;
    return using((arena) {
      final outBool = arena<ffi.Bool>();
      checkLiteRtStatus(
        bindings.LiteRtCompiledModelIsFullyAccelerated(handle, outBool),
        'LiteRtCompiledModelIsFullyAccelerated',
      );
      return outBool.value;
    });
  }

  /// The native duration of the most recent successful inference, or `null` if
  /// no inference has succeeded yet.
  Duration? get lastInferenceDuration {
    final handle = pointer;
    return using((arena) {
      final outNanoseconds = arena<ffi.Int64>();
      checkLiteRtStatus(
        bindings.LiteRtGetCompiledModelLastInferenceDuration(
          handle,
          outNanoseconds,
        ),
        'LiteRtGetCompiledModelLastInferenceDuration',
      );
      final ns = outNanoseconds.value;
      if (ns < 0) {
        return null;
      }
      return Duration(microseconds: ns ~/ 1000);
    });
  }

  /// Returns the buffer allocation requirements for input [inputIndex].
  TensorBufferRequirements inputBufferRequirements(
    int inputIndex, {
    int signatureIndex = 0,
    String? signatureKey,
  }) {
    final handle = pointer;
    final sigIdx = _resolveSignatureIndex(signatureIndex, signatureKey);
    _checkInputIndex(sigIdx, inputIndex);
    return using((arena) {
      final reqPtr = arena<bindings.LiteRtTensorBufferRequirements>();
      checkLiteRtStatus(
        bindings.LiteRtGetCompiledModelInputBufferRequirements(
          handle,
          sigIdx,
          inputIndex,
          reqPtr,
        ),
        'LiteRtGetCompiledModelInputBufferRequirements',
      );
      return _readRequirements(reqPtr.value, arena);
    });
  }

  /// Returns the buffer allocation requirements for output [outputIndex].
  TensorBufferRequirements outputBufferRequirements(
    int outputIndex, {
    int signatureIndex = 0,
    String? signatureKey,
  }) {
    final handle = pointer;
    final sigIdx = _resolveSignatureIndex(signatureIndex, signatureKey);
    _checkOutputIndex(sigIdx, outputIndex);
    return using((arena) {
      final reqPtr = arena<bindings.LiteRtTensorBufferRequirements>();
      checkLiteRtStatus(
        bindings.LiteRtGetCompiledModelOutputBufferRequirements(
          handle,
          sigIdx,
          outputIndex,
          reqPtr,
        ),
        'LiteRtGetCompiledModelOutputBufferRequirements',
      );
      return _readRequirements(reqPtr.value, arena);
    });
  }

  /// Creates a managed [TensorBuffer] matching the current shape and buffer
  /// requirements of input [inputIndex].
  TensorBuffer createInputBuffer(
    int inputIndex, {
    int signatureIndex = 0,
    String? signatureKey,
  }) {
    final handle = pointer;
    final sigIdx = _resolveSignatureIndex(signatureIndex, signatureKey);
    final info = _checkInputIndex(sigIdx, inputIndex);
    final elementType = info.type?.elementType;
    if (elementType == null) {
      throw StateError(
        'Input tensor $inputIndex ("${info.name}") is unranked and cannot '
        'allocate a managed TensorBuffer.',
      );
    }

    final currentLayout = inputTensorLayout(inputIndex, signatureIndex: sigIdx);
    final currentType = TensorType(
      elementType: elementType,
      layout: currentLayout,
    );
    final env = _resources.environment;

    return using((arena) {
      final reqPtr = arena<bindings.LiteRtTensorBufferRequirements>();
      checkLiteRtStatus(
        bindings.LiteRtGetCompiledModelInputBufferRequirements(
          handle,
          sigIdx,
          inputIndex,
          reqPtr,
        ),
        'LiteRtGetCompiledModelInputBufferRequirements',
      );
      final rankedPtr = arena<bindings.LiteRtRankedTensorType>();
      currentType.writeToNative(rankedPtr.ref);
      final outBuffer = arena<bindings.LiteRtTensorBuffer>();
      checkLiteRtStatus(
        bindings.LiteRtCreateManagedTensorBufferFromRequirements(
          env.pointer,
          rankedPtr,
          reqPtr.value,
          outBuffer,
        ),
        'LiteRtCreateManagedTensorBufferFromRequirements',
      );
      return TensorBuffer.fromHandle(outBuffer.value, environment: env);
    });
  }

  /// Creates a managed [TensorBuffer] matching the current shape and buffer
  /// requirements of output [outputIndex].
  TensorBuffer createOutputBuffer(
    int outputIndex, {
    int signatureIndex = 0,
    String? signatureKey,
  }) {
    final handle = pointer;
    final sigIdx = _resolveSignatureIndex(signatureIndex, signatureKey);
    final info = _checkOutputIndex(sigIdx, outputIndex);
    final elementType = info.type?.elementType;
    if (elementType == null) {
      throw StateError(
        'Output tensor $outputIndex ("${info.name}") is unranked and cannot '
        'allocate a managed TensorBuffer.',
      );
    }

    final layouts = outputTensorLayouts(
      signatureIndex: sigIdx,
      updateAllocation: true,
    );
    final currentType = TensorType(
      elementType: elementType,
      layout: layouts[outputIndex],
    );
    final env = _resources.environment;

    return using((arena) {
      final reqPtr = arena<bindings.LiteRtTensorBufferRequirements>();
      checkLiteRtStatus(
        bindings.LiteRtGetCompiledModelOutputBufferRequirements(
          handle,
          sigIdx,
          outputIndex,
          reqPtr,
        ),
        'LiteRtGetCompiledModelOutputBufferRequirements',
      );
      final rankedPtr = arena<bindings.LiteRtRankedTensorType>();
      currentType.writeToNative(rankedPtr.ref);
      final outBuffer = arena<bindings.LiteRtTensorBuffer>();
      checkLiteRtStatus(
        bindings.LiteRtCreateManagedTensorBufferFromRequirements(
          env.pointer,
          rankedPtr,
          reqPtr.value,
          outBuffer,
        ),
        'LiteRtCreateManagedTensorBufferFromRequirements',
      );
      return TensorBuffer.fromHandle(outBuffer.value, environment: env);
    });
  }

  /// Creates managed [TensorBuffer]s for all inputs of the selected signature.
  List<TensorBuffer> createInputBuffers({
    int signatureIndex = 0,
    String? signatureKey,
  }) {
    _ensureNotDisposed();
    final sigIdx = _resolveSignatureIndex(signatureIndex, signatureKey);
    final count = _resources.model.signatures[sigIdx].inputs.length;
    final buffers = <TensorBuffer>[];
    try {
      for (var i = 0; i < count; i++) {
        buffers.add(createInputBuffer(i, signatureIndex: sigIdx));
      }
      return buffers;
    } catch (_) {
      for (final buffer in buffers) {
        buffer.dispose();
      }
      rethrow;
    }
  }

  /// Creates managed [TensorBuffer]s for all outputs of the selected signature.
  List<TensorBuffer> createOutputBuffers({
    int signatureIndex = 0,
    String? signatureKey,
  }) {
    final handle = pointer;
    final sigIdx = _resolveSignatureIndex(signatureIndex, signatureKey);
    final outputs = _resources.model.signatures[sigIdx].outputs;
    if (outputs.isEmpty) {
      return <TensorBuffer>[];
    }

    final layouts = outputTensorLayouts(
      signatureIndex: sigIdx,
      updateAllocation: true,
    );
    final env = _resources.environment;
    final buffers = <TensorBuffer>[];
    try {
      using((arena) {
        final reqPtr = arena<bindings.LiteRtTensorBufferRequirements>();
        final rankedPtr = arena<bindings.LiteRtRankedTensorType>();
        final outBuffer = arena<bindings.LiteRtTensorBuffer>();
        for (var i = 0; i < outputs.length; i++) {
          final elementType = outputs[i].type?.elementType;
          if (elementType == null) {
            throw StateError(
              'Output tensor $i ("${outputs[i].name}") is unranked and cannot '
              'allocate a managed TensorBuffer.',
            );
          }
          checkLiteRtStatus(
            bindings.LiteRtGetCompiledModelOutputBufferRequirements(
              handle,
              sigIdx,
              i,
              reqPtr,
            ),
            'LiteRtGetCompiledModelOutputBufferRequirements',
          );
          final currentType = TensorType(
            elementType: elementType,
            layout: layouts[i],
          );
          currentType.writeToNative(rankedPtr.ref);
          checkLiteRtStatus(
            bindings.LiteRtCreateManagedTensorBufferFromRequirements(
              env.pointer,
              rankedPtr,
              reqPtr.value,
              outBuffer,
            ),
            'LiteRtCreateManagedTensorBufferFromRequirements',
          );
          buffers.add(
            TensorBuffer.fromHandle(outBuffer.value, environment: env),
          );
        }
      });
      return buffers;
    } catch (_) {
      for (final buffer in buffers) {
        buffer.dispose();
      }
      rethrow;
    }
  }

  /// Resizes input tensor [inputIndex] to [dimensions].
  ///
  /// Set [nonStrict] to `true` to resize tensors whose model signature does
  /// not declare dynamic (`-1`) dimensions.
  void resizeInputTensor(
    int inputIndex,
    List<int> dimensions, {
    int signatureIndex = 0,
    String? signatureKey,
    bool nonStrict = false,
  }) {
    final handle = pointer;
    final sigIdx = _resolveSignatureIndex(signatureIndex, signatureKey);
    _checkInputIndex(sigIdx, inputIndex);
    using((arena) {
      final dimsPtr = dimensions.isEmpty
          ? ffi.nullptr
          : arena<ffi.Int>(dimensions.length);
      for (var i = 0; i < dimensions.length; i++) {
        dimsPtr[i] = dimensions[i];
      }
      final status = nonStrict
          ? bindings.LiteRtCompiledModelResizeInputTensorNonStrict(
              handle,
              sigIdx,
              inputIndex,
              dimsPtr,
              dimensions.length,
            )
          : bindings.LiteRtCompiledModelResizeInputTensor(
              handle,
              sigIdx,
              inputIndex,
              dimsPtr,
              dimensions.length,
            );
      if (status != bindings.LiteRtStatus.kLiteRtStatusOk) {
        checkLiteRtStatus(
          status,
          nonStrict
              ? 'LiteRtCompiledModelResizeInputTensorNonStrict'
              : 'LiteRtCompiledModelResizeInputTensor',
          details: _tryGetErrorMessages(handle),
        );
      }
    });
  }

  /// Returns the current [TensorLayout] of input tensor [inputIndex],
  /// reflecting any prior [resizeInputTensor] calls.
  TensorLayout inputTensorLayout(
    int inputIndex, {
    int signatureIndex = 0,
    String? signatureKey,
  }) {
    final handle = pointer;
    final sigIdx = _resolveSignatureIndex(signatureIndex, signatureKey);
    _checkInputIndex(sigIdx, inputIndex);
    return using((arena) {
      final layoutPtr = arena<bindings.LiteRtLayout>();
      checkLiteRtStatus(
        bindings.LiteRtGetCompiledModelInputTensorLayout(
          handle,
          sigIdx,
          inputIndex,
          layoutPtr,
        ),
        'LiteRtGetCompiledModelInputTensorLayout',
      );
      return TensorLayout.fromNative(layoutPtr.ref);
    });
  }

  /// Returns the current [TensorLayout] for every output tensor of the
  /// selected signature.
  ///
  /// When [updateAllocation] is `true` (the default), propagates any prior
  /// input tensor resizes to the output allocations before returning.
  List<TensorLayout> outputTensorLayouts({
    int signatureIndex = 0,
    String? signatureKey,
    bool updateAllocation = true,
  }) {
    final handle = pointer;
    final sigIdx = _resolveSignatureIndex(signatureIndex, signatureKey);
    final numOutputs = _resources.model.signatures[sigIdx].outputs.length;
    if (numOutputs == 0) {
      return const <TensorLayout>[];
    }
    return using((arena) {
      final layoutsPtr = arena<bindings.LiteRtLayout>(numOutputs);
      checkLiteRtStatus(
        bindings.LiteRtGetCompiledModelOutputTensorLayouts(
          handle,
          sigIdx,
          numOutputs,
          layoutsPtr,
          updateAllocation,
        ),
        'LiteRtGetCompiledModelOutputTensorLayouts',
      );
      return List<TensorLayout>.unmodifiable(
        List<TensorLayout>.generate(
          numOutputs,
          (i) => TensorLayout.fromNative(layoutsPtr[i]),
          growable: false,
        ),
      );
    });
  }

  /// Runs synchronous inference using the provided [inputs] and [outputs]
  /// buffers.
  void run({
    required List<TensorBuffer> inputs,
    required List<TensorBuffer> outputs,
    int signatureIndex = 0,
    String? signatureKey,
  }) {
    final handle = pointer;
    final sigIdx = _resolveSignatureIndex(signatureIndex, signatureKey);
    using((arena) {
      final inputPtrs = inputs.isEmpty
          ? ffi.nullptr
          : arena<bindings.LiteRtTensorBuffer>(inputs.length);
      for (var i = 0; i < inputs.length; i++) {
        inputPtrs[i] = inputs[i].pointer;
      }

      final outputPtrs = outputs.isEmpty
          ? ffi.nullptr
          : arena<bindings.LiteRtTensorBuffer>(outputs.length);
      for (var i = 0; i < outputs.length; i++) {
        outputPtrs[i] = outputs[i].pointer;
      }

      final status = bindings.LiteRtRunCompiledModel(
        handle,
        sigIdx,
        inputs.length,
        inputPtrs,
        outputs.length,
        outputPtrs,
      );
      if (status != bindings.LiteRtStatus.kLiteRtStatusOk) {
        checkLiteRtStatus(
          status,
          'LiteRtRunCompiledModel',
          details: _tryGetErrorMessages(handle),
        );
      }
    });
  }

  /// Convenience one-shot inference accepting raw [TypedData] inputs and
  /// returning raw output byte buffers.
  ///
  /// Allocates temporary input and output [TensorBuffer]s and disposes them
  /// automatically before returning.
  List<Uint8List> runBytes(
    List<TypedData> inputs, {
    int signatureIndex = 0,
    String? signatureKey,
  }) {
    _ensureNotDisposed();
    final sigIdx = _resolveSignatureIndex(signatureIndex, signatureKey);
    final expectedInputs = _resources.model.signatures[sigIdx].inputs.length;
    if (inputs.length != expectedInputs) {
      throw ArgumentError.value(
        inputs.length,
        'inputs.length',
        'Expected $expectedInputs input(s) for signature $sigIdx, '
            'got ${inputs.length}.',
      );
    }

    final inputBuffers = createInputBuffers(signatureIndex: sigIdx);
    List<TensorBuffer>? outputBuffers;
    try {
      outputBuffers = createOutputBuffers(signatureIndex: sigIdx);
      for (var i = 0; i < inputs.length; i++) {
        inputBuffers[i].writeTypedData(inputs[i]);
      }
      run(inputs: inputBuffers, outputs: outputBuffers, signatureIndex: sigIdx);
      return [for (final out in outputBuffers) out.readBytes()];
    } finally {
      for (final buffer in inputBuffers) {
        buffer.dispose();
      }
      if (outputBuffers != null) {
        for (final buffer in outputBuffers) {
          buffer.dispose();
        }
      }
    }
  }

  /// Convenience one-shot inference accepting [Float32List] inputs and
  /// returning [Float32List] outputs.
  ///
  /// Allocates temporary input and output [TensorBuffer]s and disposes them
  /// automatically before returning.
  List<Float32List> runFloat32(
    List<Float32List> inputs, {
    int signatureIndex = 0,
    String? signatureKey,
  }) {
    _ensureNotDisposed();
    final sigIdx = _resolveSignatureIndex(signatureIndex, signatureKey);
    final expectedInputs = _resources.model.signatures[sigIdx].inputs.length;
    if (inputs.length != expectedInputs) {
      throw ArgumentError.value(
        inputs.length,
        'inputs.length',
        'Expected $expectedInputs input(s) for signature $sigIdx, '
            'got ${inputs.length}.',
      );
    }

    final inputBuffers = createInputBuffers(signatureIndex: sigIdx);
    List<TensorBuffer>? outputBuffers;
    try {
      outputBuffers = createOutputBuffers(signatureIndex: sigIdx);
      for (var i = 0; i < inputs.length; i++) {
        inputBuffers[i].writeFloat32(inputs[i]);
      }
      run(inputs: inputBuffers, outputs: outputBuffers, signatureIndex: sigIdx);
      return [for (final out in outputBuffers) out.readFloat32()];
    } finally {
      for (final buffer in inputBuffers) {
        buffer.dispose();
      }
      if (outputBuffers != null) {
        for (final buffer in outputBuffers) {
          buffer.dispose();
        }
      }
    }
  }

  /// Releases the native `LiteRtCompiledModel` and any [Model] or
  /// [Environment] owned by this instance.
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
      throw StateError('CompiledModel has been disposed.');
    }
  }

  int _resolveSignatureIndex(int signatureIndex, String? signatureKey) {
    if (signatureKey != null) {
      return _resources.model.signature(signatureKey).index;
    }
    final sigs = _resources.model.signatures;
    if (signatureIndex < 0 || signatureIndex >= sigs.length) {
      throw RangeError.index(signatureIndex, sigs, 'signatureIndex');
    }
    return signatureIndex;
  }

  TensorInfo _checkInputIndex(int signatureIndex, int inputIndex) {
    final inputs = _resources.model.signatures[signatureIndex].inputs;
    if (inputIndex < 0 || inputIndex >= inputs.length) {
      throw RangeError.index(inputIndex, inputs, 'inputIndex');
    }
    return inputs[inputIndex];
  }

  TensorInfo _checkOutputIndex(int signatureIndex, int outputIndex) {
    final outputs = _resources.model.signatures[signatureIndex].outputs;
    if (outputIndex < 0 || outputIndex >= outputs.length) {
      throw RangeError.index(outputIndex, outputs, 'outputIndex');
    }
    return outputs[outputIndex];
  }

  /// Creates the environment of a model which is compiled without one.
  ///
  /// It only registers the accelerators which the model is compiled for, so
  /// that LiteRT does not look for the others.
  static Environment _createEnvironmentFor(CompiledModelOptions? options) =>
      Environment.create(
        EnvironmentOptions(
          acceleratorsToRegister:
              (options ?? CompiledModelOptions()).accelerators,
        ),
      );

  static bindings.LiteRtCompiledModel _createCompiledModelHandle(
    bindings.LiteRtEnvironment envHandle,
    bindings.LiteRtModel modelHandle,
    CompiledModelOptions? options,
  ) {
    return withNativeCompiledModelOptions(options, (nativeOptions) {
      return using((arena) {
        final outCompiled = arena<bindings.LiteRtCompiledModel>();
        checkLiteRtStatus(
          bindings.LiteRtCreateCompiledModel(
            envHandle,
            modelHandle,
            nativeOptions,
            outCompiled,
          ),
          'LiteRtCreateCompiledModel',
        );
        return outCompiled.value;
      });
    });
  }

  static TensorBufferRequirements _readRequirements(
    bindings.LiteRtTensorBufferRequirements requirements,
    Arena arena,
  ) {
    final sizePtr = arena<ffi.Size>();
    checkLiteRtStatus(
      bindings.LiteRtGetTensorBufferRequirementsBufferSize(
        requirements,
        sizePtr,
      ),
      'LiteRtGetTensorBufferRequirementsBufferSize',
    );

    final alignPtr = arena<ffi.Size>();
    checkLiteRtStatus(
      bindings.LiteRtGetTensorBufferRequirementsAlignment(
        requirements,
        alignPtr,
      ),
      'LiteRtGetTensorBufferRequirementsAlignment',
    );

    final numTypesPtr = arena<ffi.Int>();
    checkLiteRtStatus(
      bindings.LiteRtGetNumTensorBufferRequirementsSupportedBufferTypes(
        requirements,
        numTypesPtr,
      ),
      'LiteRtGetNumTensorBufferRequirementsSupportedBufferTypes',
    );

    final typePtr = arena<ffi.UnsignedInt>();
    final supportedTypes = <TensorBufferType>[];
    for (var i = 0; i < numTypesPtr.value; i++) {
      checkLiteRtStatus(
        bindings.LiteRtGetTensorBufferRequirementsSupportedTensorBufferType(
          requirements,
          i,
          typePtr,
        ),
        'LiteRtGetTensorBufferRequirementsSupportedTensorBufferType',
      );
      supportedTypes.add(TensorBufferType.fromNative(typePtr.value));
    }

    return TensorBufferRequirements(
      bufferSize: sizePtr.value,
      alignment: alignPtr.value,
      supportedTypes: supportedTypes,
    );
  }

  static String? _tryGetErrorMessages(bindings.LiteRtCompiledModel handle) {
    return using((arena) {
      final msgPtr = arena<ffi.Pointer<ffi.Char>>();
      final status = bindings.LiteRtCompiledModelGetErrorMessages(
        handle,
        msgPtr,
      );
      if (status != bindings.LiteRtStatus.kLiteRtStatusOk) {
        return null;
      }
      final raw = msgPtr.value;
      if (raw == ffi.nullptr) {
        return null;
      }
      try {
        final text = raw.cast<Utf8>().toDartString().trim();
        return text.isEmpty ? null : text;
      } finally {
        // LiteRtCompiledModelGetErrorMessages allocates with C malloc(); on
        // POSIX platforms package:ffi's malloc.free calls libc free(), while
        // on Windows it calls CoTaskMemFree which would corrupt the CRT heap.
        if (!Platform.isWindows) {
          malloc.free(raw);
        }
      }
    });
  }
}
