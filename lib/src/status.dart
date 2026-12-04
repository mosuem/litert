// Copyright (c) 2026, Moritz and litert Dart package contributors.
// Licensed under the Apache License, Version 2.0 (see LICENSE).

import 'package:meta/meta.dart';

import 'bindings/litert_bindings.g.dart' as bindings;

/// Status codes returned by the LiteRT C API.
enum LiteRtStatus {
  /// Operation completed successfully.
  ok(bindings.LiteRtStatus.kLiteRtStatusOk, 'kLiteRtStatusOk'),

  /// One or more arguments were invalid.
  errorInvalidArgument(
    bindings.LiteRtStatus.kLiteRtStatusErrorInvalidArgument,
    'kLiteRtStatusErrorInvalidArgument',
  ),

  /// Native memory allocation failed.
  errorMemoryAllocationFailure(
    bindings.LiteRtStatus.kLiteRtStatusErrorMemoryAllocationFailure,
    'kLiteRtStatusErrorMemoryAllocationFailure',
  ),

  /// A runtime error occurred during model execution or setup.
  errorRuntimeFailure(
    bindings.LiteRtStatus.kLiteRtStatusErrorRuntimeFailure,
    'kLiteRtStatusErrorRuntimeFailure',
  ),

  /// A required input tensor was not provided.
  errorMissingInputTensor(
    bindings.LiteRtStatus.kLiteRtStatusErrorMissingInputTensor,
    'kLiteRtStatusErrorMissingInputTensor',
  ),

  /// The requested operation or configuration is unsupported.
  errorUnsupported(
    bindings.LiteRtStatus.kLiteRtStatusErrorUnsupported,
    'kLiteRtStatusErrorUnsupported',
  ),

  /// The requested item was not found.
  errorNotFound(
    bindings.LiteRtStatus.kLiteRtStatusErrorNotFound,
    'kLiteRtStatusErrorNotFound',
  ),

  /// The operation timed out.
  errorTimeoutExpired(
    bindings.LiteRtStatus.kLiteRtStatusErrorTimeoutExpired,
    'kLiteRtStatusErrorTimeoutExpired',
  ),

  /// Incompatible LiteRT API or artifact version.
  errorWrongVersion(
    bindings.LiteRtStatus.kLiteRtStatusErrorWrongVersion,
    'kLiteRtStatusErrorWrongVersion',
  ),

  /// An unknown or unclassified error occurred.
  errorUnknown(
    bindings.LiteRtStatus.kLiteRtStatusErrorUnknown,
    'kLiteRtStatusErrorUnknown',
  ),

  /// The resource or option already exists.
  errorAlreadyExists(
    bindings.LiteRtStatus.kLiteRtStatusErrorAlreadyExists,
    'kLiteRtStatusErrorAlreadyExists',
  ),

  /// A required precondition was not satisfied.
  errorFailedPrecondition(
    bindings.LiteRtStatus.kLiteRtStatusErrorFailedPrecondition,
    'kLiteRtStatusErrorFailedPrecondition',
  ),

  /// Inference or operation was cancelled.
  cancelled(
    bindings.LiteRtStatus.kLiteRtStatusCancelled,
    'kLiteRtStatusCancelled',
  ),

  /// A file I/O error occurred.
  errorFileIO(
    bindings.LiteRtStatus.kLiteRtStatusErrorFileIO,
    'kLiteRtStatusErrorFileIO',
  ),

  /// The model flatbuffer is invalid or malformed.
  errorInvalidFlatbuffer(
    bindings.LiteRtStatus.kLiteRtStatusErrorInvalidFlatbuffer,
    'kLiteRtStatusErrorInvalidFlatbuffer',
  ),

  /// Loading a dynamic library or plugin failed.
  errorDynamicLoading(
    bindings.LiteRtStatus.kLiteRtStatusErrorDynamicLoading,
    'kLiteRtStatusErrorDynamicLoading',
  ),

  /// Model or artifact serialization failed.
  errorSerialization(
    bindings.LiteRtStatus.kLiteRtStatusErrorSerialization,
    'kLiteRtStatusErrorSerialization',
  ),

  /// Model compilation failed.
  errorCompilation(
    bindings.LiteRtStatus.kLiteRtStatusErrorCompilation,
    'kLiteRtStatusErrorCompilation',
  ),

  /// An index was out of bounds.
  errorIndexOOB(
    bindings.LiteRtStatus.kLiteRtStatusErrorIndexOOB,
    'kLiteRtStatusErrorIndexOOB',
  ),

  /// An invalid IR type was encountered.
  errorInvalidIrType(
    bindings.LiteRtStatus.kLiteRtStatusErrorInvalidIrType,
    'kLiteRtStatusErrorInvalidIrType',
  ),

  /// A graph invariant was violated.
  errorInvalidGraphInvariant(
    bindings.LiteRtStatus.kLiteRtStatusErrorInvalidGraphInvariant,
    'kLiteRtStatusErrorInvalidGraphInvariant',
  ),

  /// A graph modification error occurred.
  errorGraphModification(
    bindings.LiteRtStatus.kLiteRtStatusErrorGraphModification,
    'kLiteRtStatusErrorGraphModification',
  ),

  /// Tool configuration is invalid.
  errorInvalidToolConfig(
    bindings.LiteRtStatus.kLiteRtStatusErrorInvalidToolConfig,
    'kLiteRtStatusErrorInvalidToolConfig',
  ),

  /// No legalization pattern matched.
  legalizeNoMatch(
    bindings.LiteRtStatus.kLiteRtStatusLegalizeNoMatch,
    'kLiteRtStatusLegalizeNoMatch',
  ),

  /// Legalization failed with an invalid result.
  errorInvalidLegalization(
    bindings.LiteRtStatus.kLiteRtStatusErrorInvalidLegalization,
    'kLiteRtStatusErrorInvalidLegalization',
  ),

  /// No transformation pattern matched.
  patternNoMatch(
    bindings.LiteRtStatus.kLiteRtStatusPatternNoMatch,
    'kLiteRtStatusPatternNoMatch',
  ),

  /// A graph transformation was invalid.
  invalidTransformation(
    bindings.LiteRtStatus.kLiteRtStatusInvalidTransformation,
    'kLiteRtStatusInvalidTransformation',
  ),

  /// The LiteRT runtime version is unsupported.
  errorUnsupportedRuntimeVersion(
    bindings.LiteRtStatus.kLiteRtStatusErrorUnsupportedRuntimeVersion,
    'kLiteRtStatusErrorUnsupportedRuntimeVersion',
  ),

  /// The LiteRT compiler version is unsupported.
  errorUnsupportedCompilerVersion(
    bindings.LiteRtStatus.kLiteRtStatusErrorUnsupportedCompilerVersion,
    'kLiteRtStatusErrorUnsupportedCompilerVersion',
  ),

  /// The bytecode version is incompatible.
  errorIncompatibleByteCodeVersion(
    bindings.LiteRtStatus.kLiteRtStatusErrorIncompatibleByteCodeVersion,
    'kLiteRtStatusErrorIncompatibleByteCodeVersion',
  ),

  /// Shape inference is unsupported for an operator.
  errorUnsupportedOpShapeInferer(
    bindings.LiteRtStatus.kLiteRtStatusErrorUnsupportedOpShapeInferer,
    'kLiteRtStatusErrorUnsupportedOpShapeInferer',
  ),

  /// Shape inference failed.
  errorShapeInferenceFailed(
    bindings.LiteRtStatus.kLiteRtStatusErrorShapeInferenceFailed,
    'kLiteRtStatusErrorShapeInferenceFailed',
  );

  const LiteRtStatus(this.code, this.description);

  /// The raw integer status code from `litert_common.h`.
  final int code;

  /// The canonical status name (equivalent to `LiteRtGetStatusString`).
  final String description;

  /// Maps a raw native status [code] to its [LiteRtStatus] enum value.
  ///
  /// Returns [LiteRtStatus.errorUnknown] if [code] is not recognized.
  static LiteRtStatus fromCode(int code) => switch (code) {
    bindings.LiteRtStatus.kLiteRtStatusOk => LiteRtStatus.ok,
    bindings.LiteRtStatus.kLiteRtStatusErrorInvalidArgument =>
      LiteRtStatus.errorInvalidArgument,
    bindings.LiteRtStatus.kLiteRtStatusErrorMemoryAllocationFailure =>
      LiteRtStatus.errorMemoryAllocationFailure,
    bindings.LiteRtStatus.kLiteRtStatusErrorRuntimeFailure =>
      LiteRtStatus.errorRuntimeFailure,
    bindings.LiteRtStatus.kLiteRtStatusErrorMissingInputTensor =>
      LiteRtStatus.errorMissingInputTensor,
    bindings.LiteRtStatus.kLiteRtStatusErrorUnsupported =>
      LiteRtStatus.errorUnsupported,
    bindings.LiteRtStatus.kLiteRtStatusErrorNotFound =>
      LiteRtStatus.errorNotFound,
    bindings.LiteRtStatus.kLiteRtStatusErrorTimeoutExpired =>
      LiteRtStatus.errorTimeoutExpired,
    bindings.LiteRtStatus.kLiteRtStatusErrorWrongVersion =>
      LiteRtStatus.errorWrongVersion,
    bindings.LiteRtStatus.kLiteRtStatusErrorUnknown =>
      LiteRtStatus.errorUnknown,
    bindings.LiteRtStatus.kLiteRtStatusErrorAlreadyExists =>
      LiteRtStatus.errorAlreadyExists,
    bindings.LiteRtStatus.kLiteRtStatusErrorFailedPrecondition =>
      LiteRtStatus.errorFailedPrecondition,
    bindings.LiteRtStatus.kLiteRtStatusCancelled => LiteRtStatus.cancelled,
    bindings.LiteRtStatus.kLiteRtStatusErrorFileIO => LiteRtStatus.errorFileIO,
    bindings.LiteRtStatus.kLiteRtStatusErrorInvalidFlatbuffer =>
      LiteRtStatus.errorInvalidFlatbuffer,
    bindings.LiteRtStatus.kLiteRtStatusErrorDynamicLoading =>
      LiteRtStatus.errorDynamicLoading,
    bindings.LiteRtStatus.kLiteRtStatusErrorSerialization =>
      LiteRtStatus.errorSerialization,
    bindings.LiteRtStatus.kLiteRtStatusErrorCompilation =>
      LiteRtStatus.errorCompilation,
    bindings.LiteRtStatus.kLiteRtStatusErrorIndexOOB =>
      LiteRtStatus.errorIndexOOB,
    bindings.LiteRtStatus.kLiteRtStatusErrorInvalidIrType =>
      LiteRtStatus.errorInvalidIrType,
    bindings.LiteRtStatus.kLiteRtStatusErrorInvalidGraphInvariant =>
      LiteRtStatus.errorInvalidGraphInvariant,
    bindings.LiteRtStatus.kLiteRtStatusErrorGraphModification =>
      LiteRtStatus.errorGraphModification,
    bindings.LiteRtStatus.kLiteRtStatusErrorInvalidToolConfig =>
      LiteRtStatus.errorInvalidToolConfig,
    bindings.LiteRtStatus.kLiteRtStatusLegalizeNoMatch =>
      LiteRtStatus.legalizeNoMatch,
    bindings.LiteRtStatus.kLiteRtStatusErrorInvalidLegalization =>
      LiteRtStatus.errorInvalidLegalization,
    bindings.LiteRtStatus.kLiteRtStatusPatternNoMatch =>
      LiteRtStatus.patternNoMatch,
    bindings.LiteRtStatus.kLiteRtStatusInvalidTransformation =>
      LiteRtStatus.invalidTransformation,
    bindings.LiteRtStatus.kLiteRtStatusErrorUnsupportedRuntimeVersion =>
      LiteRtStatus.errorUnsupportedRuntimeVersion,
    bindings.LiteRtStatus.kLiteRtStatusErrorUnsupportedCompilerVersion =>
      LiteRtStatus.errorUnsupportedCompilerVersion,
    bindings.LiteRtStatus.kLiteRtStatusErrorIncompatibleByteCodeVersion =>
      LiteRtStatus.errorIncompatibleByteCodeVersion,
    bindings.LiteRtStatus.kLiteRtStatusErrorUnsupportedOpShapeInferer =>
      LiteRtStatus.errorUnsupportedOpShapeInferer,
    bindings.LiteRtStatus.kLiteRtStatusErrorShapeInferenceFailed =>
      LiteRtStatus.errorShapeInferenceFailed,
    _ => LiteRtStatus.errorUnknown,
  };
}

/// Exception thrown when a LiteRT C API call returns a non-OK status.
@immutable
final class LiteRtException implements Exception {
  /// Creates a [LiteRtException].
  const LiteRtException({
    required this.status,
    required this.rawCode,
    required this.operation,
    this.details,
  });

  /// The decoded [LiteRtStatus] value.
  final LiteRtStatus status;

  /// The exact raw integer status code returned by the C API.
  final int rawCode;

  /// The C API function or high-level operation that failed.
  final String operation;

  /// Optional additional diagnostic details, if available.
  final String? details;

  @override
  String toString() {
    final base =
        'LiteRtException($operation failed with ${status.description} [$rawCode])';
    if (details != null && details!.isNotEmpty) {
      return '$base: $details';
    }
    return base;
  }
}

/// Throws a [LiteRtException] if [code] is not `kLiteRtStatusOk`.
@internal
void checkLiteRtStatus(int code, String operation, {String? details}) {
  if (code == bindings.LiteRtStatus.kLiteRtStatusOk) {
    return;
  }
  throw LiteRtException(
    status: LiteRtStatus.fromCode(code),
    rawCode: code,
    operation: operation,
    details: details,
  );
}
