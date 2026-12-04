// Copyright (c) 2026, Moritz and litert Dart package contributors.
// Licensed under the Apache License, Version 2.0 (see LICENSE).

import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:path/path.dart' as p;

/// Exit code emitted by `tool/oracle/oracle.py` when `ai_edge_litert` or
/// `numpy` is unavailable in the active Python environment.
const int oracleMissingDependencyExitCode = 3;

/// Exception thrown when the Python LiteRT / NumPy differential oracle fails
/// to start, exits unexpectedly, or returns an error payload.
final class OracleException implements Exception {
  /// Creates an [OracleException].
  const OracleException(
    this.message, {
    required this.exitCode,
    this.code,
    this.stderr = '',
    this.stdout = '',
  });

  /// Human-readable error description.
  final String message;

  /// Process exit code (or `0` when the process remained alive and returned an
  /// error JSON payload).
  final int exitCode;

  /// Optional machine-readable error code returned by `oracle.py`.
  final String? code;

  /// Captured stderr output from the oracle process.
  final String stderr;

  /// Captured stdout output or offending JSON line.
  final String stdout;

  @override
  String toString() {
    final preview = stdout.length <= 500
        ? stdout
        : '${stdout.substring(0, 500)}... '
              '[truncated ${stdout.length - 500} chars]';
    final codePart = code == null ? '' : ', code=$code';
    return 'OracleException(exitCode=$exitCode$codePart): $message\n'
        'stderr: $stderr\n'
        'stdout: $preview';
  }
}

/// Lossless tensor payload exchanged with `tool/oracle/oracle.py` using
/// little-endian base64-encoded bytes.
final class OracleTensor {
  /// Creates an [OracleTensor].
  OracleTensor({
    required this.dtype,
    required List<int> shape,
    required Uint8List bytes,
    this.name,
  }) : shape = List<int>.unmodifiable(shape),
       bytes = Uint8List.fromList(bytes);

  /// Creates a `float32` [OracleTensor] from [data].
  factory OracleTensor.float32(
    Float32List data,
    List<int> shape, {
    String? name,
  }) => OracleTensor(
    dtype: 'float32',
    shape: shape,
    bytes: _copyTypedDataBytes(data),
    name: name,
  );

  /// Creates an `int32` [OracleTensor] from [data].
  factory OracleTensor.int32(Int32List data, List<int> shape, {String? name}) =>
      OracleTensor(
        dtype: 'int32',
        shape: shape,
        bytes: _copyTypedDataBytes(data),
        name: name,
      );

  /// Creates an `int64` [OracleTensor] from [data].
  factory OracleTensor.int64(Int64List data, List<int> shape, {String? name}) =>
      OracleTensor(
        dtype: 'int64',
        shape: shape,
        bytes: _copyTypedDataBytes(data),
        name: name,
      );

  /// Creates an `int8` [OracleTensor] from [data].
  factory OracleTensor.int8(Int8List data, List<int> shape, {String? name}) =>
      OracleTensor(
        dtype: 'int8',
        shape: shape,
        bytes: _copyTypedDataBytes(data),
        name: name,
      );

  /// Creates an `int16` [OracleTensor] from [data].
  factory OracleTensor.int16(Int16List data, List<int> shape, {String? name}) =>
      OracleTensor(
        dtype: 'int16',
        shape: shape,
        bytes: _copyTypedDataBytes(data),
        name: name,
      );

  /// Creates a `uint8` [OracleTensor] from [data].
  factory OracleTensor.uint8(Uint8List data, List<int> shape, {String? name}) =>
      OracleTensor(dtype: 'uint8', shape: shape, bytes: data, name: name);

  /// Decodes an [OracleTensor] from an oracle JSON tensor object.
  factory OracleTensor.fromJson(Map<String, Object?> json) {
    final dtype = json['dtype'];
    if (dtype is! String) {
      throw StateError('Oracle tensor missing string "dtype": $json');
    }
    final shape = _parseIntList(json['shape'], 'shape');
    final b64 = json['data_b64'];
    if (b64 is! String) {
      throw StateError('Oracle tensor missing string "data_b64": $json');
    }
    final name = json['name'];
    if (name != null && name is! String) {
      throw StateError('Oracle tensor "name" must be a string or null: $json');
    }
    return OracleTensor(
      dtype: dtype,
      shape: shape,
      bytes: base64Decode(b64),
      name: name as String?,
    );
  }

  /// NumPy-style dtype name (e.g. `'float32'`, `'int32'`, `'int8'`, `'int16'`).
  final String dtype;

  /// Unmodifiable tensor shape dimensions.
  final List<int> shape;

  /// Raw packed little-endian tensor bytes.
  final Uint8List bytes;

  /// Optional tensor name within its model signature.
  final String? name;

  /// Total number of elements implied by [shape].
  int get elementCount {
    var count = 1;
    for (final d in shape) {
      count *= d;
    }
    return count;
  }

  /// Returns a freshly aligned [Float32List] view over a copy of [bytes].
  Float32List asFloat32() => Uint8List.fromList(bytes).buffer.asFloat32List();

  /// Returns a freshly aligned [Int32List] view over a copy of [bytes].
  Int32List asInt32() => Uint8List.fromList(bytes).buffer.asInt32List();

  /// Returns a freshly aligned [Int64List] view over a copy of [bytes].
  Int64List asInt64() => Uint8List.fromList(bytes).buffer.asInt64List();

  /// Returns a freshly aligned [Int8List] view over a copy of [bytes].
  Int8List asInt8() => Uint8List.fromList(bytes).buffer.asInt8List();

  /// Returns a freshly aligned [Int16List] view over a copy of [bytes].
  Int16List asInt16() => Uint8List.fromList(bytes).buffer.asInt16List();

  /// Returns a fresh [Uint8List] copy of [bytes].
  Uint8List asUint8() => Uint8List.fromList(bytes);

  /// Serializes this tensor to the JSON wire format expected by `oracle.py`.
  Map<String, Object?> toJson() => <String, Object?>{
    'dtype': dtype,
    'shape': shape,
    'data_b64': base64Encode(bytes),
    if (name != null) 'name': name,
  };

  static Uint8List _copyTypedDataBytes(TypedData data) => Uint8List.fromList(
    Uint8List.view(data.buffer, data.offsetInBytes, data.lengthInBytes),
  );
}

/// Quantization parameters reported by `oracle.py` `inspect`.
final class OracleQuantization {
  /// Creates an [OracleQuantization].
  OracleQuantization({
    required List<double> scales,
    required List<int> zeroPoints,
    required this.quantizedDimension,
    this.scale,
    this.zeroPoint,
  }) : scales = List<double>.unmodifiable(scales),
       zeroPoints = List<int>.unmodifiable(zeroPoints);

  /// Decodes an [OracleQuantization] from JSON.
  factory OracleQuantization.fromJson(Map<String, Object?> json) {
    final scales = _parseDoubleList(json['scales'], 'scales');
    final zeroPoints = _parseIntList(json['zero_points'], 'zero_points');
    final quantizedDimension = _parseInt(
      json['quantized_dimension'],
      'quantized_dimension',
    );
    final rawScale = json['scale'];
    final rawZeroPoint = json['zero_point'];
    return OracleQuantization(
      scales: scales,
      zeroPoints: zeroPoints,
      quantizedDimension: quantizedDimension,
      scale: rawScale == null ? null : (rawScale as num).toDouble(),
      zeroPoint: rawZeroPoint == null ? null : (rawZeroPoint as num).toInt(),
    );
  }

  /// Scale factors (length 1 for per-tensor, `N` for per-channel).
  final List<double> scales;

  /// Zero-points (length 1 for per-tensor, `N` for per-channel).
  final List<int> zeroPoints;

  /// Quantized dimension index for per-channel quantization.
  final int quantizedDimension;

  /// Single scale when per-tensor quantized, or `null` otherwise.
  final double? scale;

  /// Single zero-point when per-tensor quantized, or `null` otherwise.
  final int? zeroPoint;
}

/// Tensor metadata reported by `oracle.py` `inspect`.
final class OracleTensorDetails {
  /// Creates an [OracleTensorDetails].
  OracleTensorDetails({
    required this.name,
    required this.tensorName,
    required this.index,
    required List<int> shape,
    required List<int> shapeSignature,
    required this.dtype,
    this.quantization,
  }) : shape = List<int>.unmodifiable(shape),
       shapeSignature = List<int>.unmodifiable(shapeSignature);

  /// Decodes an [OracleTensorDetails] from JSON.
  factory OracleTensorDetails.fromJson(Map<String, Object?> json) {
    final rawQuant = json['quantization'];
    final quantization = rawQuant == null
        ? null
        : OracleQuantization.fromJson(
            (rawQuant as Map<Object?, Object?>).cast<String, Object?>(),
          );
    return OracleTensorDetails(
      name: json['name']! as String,
      tensorName: (json['tensor_name'] as String?) ?? (json['name']! as String),
      index: _parseInt(json['index'], 'index'),
      shape: _parseIntList(json['shape'], 'shape'),
      shapeSignature: _parseIntList(json['shape_signature'], 'shape_signature'),
      dtype: json['dtype']! as String,
      quantization: quantization,
    );
  }

  /// Signature input/output argument name.
  final String name;

  /// Underlying subgraph tensor name.
  final String tensorName;

  /// Tensor index in the subgraph.
  final int index;

  /// Concrete tensor shape.
  final List<int> shape;

  /// Shape signature (dynamic dimensions represented as `-1`).
  final List<int> shapeSignature;

  /// NumPy-style dtype string.
  final String dtype;

  /// Optional quantization metadata, or `null` if unquantized.
  final OracleQuantization? quantization;
}

/// Signature metadata reported by `oracle.py` `inspect`.
final class OracleSignatureDetails {
  /// Creates an [OracleSignatureDetails].
  OracleSignatureDetails({
    required this.index,
    required this.key,
    required List<OracleTensorDetails> inputs,
    required List<OracleTensorDetails> outputs,
  }) : inputs = List<OracleTensorDetails>.unmodifiable(inputs),
       outputs = List<OracleTensorDetails>.unmodifiable(outputs);

  /// Decodes an [OracleSignatureDetails] from JSON.
  factory OracleSignatureDetails.fromJson(Map<String, Object?> json) {
    final rawInputs = json['inputs']! as List<Object?>;
    final rawOutputs = json['outputs']! as List<Object?>;
    return OracleSignatureDetails(
      index: _parseInt(json['index'], 'index'),
      key: json['key']! as String,
      inputs: [
        for (final item in rawInputs)
          OracleTensorDetails.fromJson(
            (item! as Map<Object?, Object?>).cast<String, Object?>(),
          ),
      ],
      outputs: [
        for (final item in rawOutputs)
          OracleTensorDetails.fromJson(
            (item! as Map<Object?, Object?>).cast<String, Object?>(),
          ),
      ],
    );
  }

  /// Zero-based signature index.
  final int index;

  /// Signature key string (e.g. `'serving_default'`).
  final String key;

  /// Ordered input tensor descriptors.
  final List<OracleTensorDetails> inputs;

  /// Ordered output tensor descriptors.
  final List<OracleTensorDetails> outputs;
}

/// Result of an `oracle.py` `inspect` operation.
final class OracleInspectResult {
  /// Creates an [OracleInspectResult].
  OracleInspectResult({
    required this.backend,
    required List<OracleSignatureDetails> signatures,
  }) : signatures = List<OracleSignatureDetails>.unmodifiable(signatures);

  /// Decodes an [OracleInspectResult] from JSON.
  factory OracleInspectResult.fromJson(Map<String, Object?> json) {
    final rawSigs = json['signatures']! as List<Object?>;
    return OracleInspectResult(
      backend: json['backend']! as String,
      signatures: [
        for (final item in rawSigs)
          OracleSignatureDetails.fromJson(
            (item! as Map<Object?, Object?>).cast<String, Object?>(),
          ),
      ],
    );
  }

  /// Backend used (`'compiled_model'` or `'interpreter'`).
  final String backend;

  /// Inspected signatures in model order.
  final List<OracleSignatureDetails> signatures;
}

/// Result of an `oracle.py` `run` operation.
final class OracleRunResult {
  /// Creates an [OracleRunResult].
  OracleRunResult({required this.backend, required List<OracleTensor> outputs})
    : outputs = List<OracleTensor>.unmodifiable(outputs);

  /// Decodes an [OracleRunResult] from JSON.
  factory OracleRunResult.fromJson(Map<String, Object?> json) {
    final rawOutputs = json['outputs']! as List<Object?>;
    return OracleRunResult(
      backend: json['backend']! as String,
      outputs: [
        for (final item in rawOutputs)
          OracleTensor.fromJson(
            (item! as Map<Object?, Object?>).cast<String, Object?>(),
          ),
      ],
    );
  }

  /// Backend used (`'compiled_model'` or `'interpreter'`).
  final String backend;

  /// Output tensors in signature output order.
  final List<OracleTensor> outputs;
}

/// Persistent line-delimited JSON IPC client for `tool/oracle/oracle.py`.
///
/// Spawns a single Python process running `oracle.py` and keeps stdin/stdout
/// open across requests to amortize `ai_edge_litert` and NumPy import cost
/// across an entire conformance test suite.
final class OracleClient {
  OracleClient._({
    required this.pythonExecutable,
    required this.oracleScriptPath,
    required this.litertVersion,
    required this.numpyVersion,
    required Process process,
    required StreamIterator<String> stdoutLines,
    required StreamSubscription<String> stderrSub,
    required StringBuffer stderrBuffer,
  }) : _process = process,
       _stdoutLines = stdoutLines,
       _stderrSub = stderrSub,
       _stderrBuffer = stderrBuffer;

  /// Python executable used for this session.
  final String pythonExecutable;

  /// Resolved path to `tool/oracle/oracle.py`.
  final String oracleScriptPath;

  /// `ai_edge_litert` version reported by the oracle's `ping` handshake.
  final String litertVersion;

  /// NumPy version reported by the oracle's `ping` handshake.
  final String numpyVersion;

  final Process _process;
  final StreamIterator<String> _stdoutLines;
  final StreamSubscription<String> _stderrSub;
  final StringBuffer _stderrBuffer;

  Future<void> _queue = Future<void>.value();
  bool _closed = false;

  /// Whether [close] has been called on this client.
  bool get isClosed => _closed;

  /// Resolves the Python interpreter: `ORACLE_PYTHON` if set and non-empty,
  /// otherwise `'python3'` from `PATH`.
  static String resolvePythonExecutable() {
    final envPython = Platform.environment['ORACLE_PYTHON'];
    if (envPython != null && envPython.trim().isNotEmpty) {
      return envPython.trim();
    }
    return 'python3';
  }

  /// Resolves the reference oracle script: `ORACLE_SCRIPT` if set and
  /// non-empty, otherwise `tool/oracle/oracle.py` under [Directory.current].
  static String resolveOracleScript() {
    final probed = <String>[];
    final envScript = Platform.environment['ORACLE_SCRIPT'];
    if (envScript != null && envScript.trim().isNotEmpty) {
      final path = envScript.trim();
      probed.add('ORACLE_SCRIPT=$path');
      if (File(path).existsSync()) {
        return path;
      }
    }
    final packageCandidate = p.join(
      Directory.current.path,
      'tool',
      'oracle',
      'oracle.py',
    );
    probed.add(packageCandidate);
    if (File(packageCandidate).existsSync()) {
      return packageCandidate;
    }
    throw StateError(
      'Unable to locate oracle.py (run `dart test` from the package root). '
      'Probed paths: ${probed.join(', ')}',
    );
  }

  /// Attempts to start a persistent `oracle.py` session and verify it with a
  /// `ping` handshake.
  ///
  /// - If `ORACLE_PYTHON` is set and non-empty in the environment (or
  ///   [pythonExecutable] is explicitly passed), ANY startup, dependency, or
  ///   ping failure throws [OracleException] so CI never silently skips.
  /// - If `ORACLE_PYTHON` is unset and system `python3` cannot be started or
  ///   exits with code `3` ([oracleMissingDependencyExitCode]), returns `null`
  ///   so local runs can gracefully skip oracle-backed tests.
  static Future<OracleClient?> tryStart({
    String? pythonExecutable,
    String? oracleScriptPath,
  }) async {
    final envPython = Platform.environment['ORACLE_PYTHON'];
    final explicitPython =
        pythonExecutable != null ||
        (envPython != null && envPython.trim().isNotEmpty);
    final py = pythonExecutable ?? resolvePythonExecutable();
    final script = oracleScriptPath ?? resolveOracleScript();

    final Process process;
    try {
      process = await Process.start(py, [script]);
    } on ProcessException catch (e) {
      if (!explicitPython) {
        return null;
      }
      throw OracleException(
        'Failed to start oracle interpreter "$py": ${e.message}',
        exitCode: e.errorCode,
      );
    }

    final stderrBuffer = StringBuffer();
    final stderrSub = process.stderr
        .transform(utf8.decoder)
        .listen(stderrBuffer.write);
    final stdoutLines = StreamIterator<String>(
      process.stdout.transform(utf8.decoder).transform(const LineSplitter()),
    );

    Future<void> teardown() async {
      try {
        await process.stdin.close();
      } catch (_) {
        // Ignore broken pipe during failed startup teardown.
      }
      process.kill();
      await stdoutLines.cancel();
      await stderrSub.cancel();
    }

    try {
      process.stdin.writeln(jsonEncode({'op': 'ping'}));
      await process.stdin.flush();

      final hasLine = await stdoutLines.moveNext();
      if (!hasLine) {
        final code = await process.exitCode;
        await teardown();
        if (!explicitPython && code == oracleMissingDependencyExitCode) {
          return null;
        }
        throw OracleException(
          'Oracle exited before responding to ping',
          exitCode: code,
          stderr: stderrBuffer.toString(),
        );
      }

      final line = stdoutLines.current;
      final Object? decoded;
      try {
        decoded = jsonDecode(line);
      } on FormatException catch (e) {
        final code = await _tryExitCode(process);
        await teardown();
        throw OracleException(
          'Oracle returned invalid JSON during ping: ${e.message}',
          exitCode: code,
          stderr: stderrBuffer.toString(),
          stdout: line,
        );
      }

      if (decoded is! Map<Object?, Object?>) {
        await teardown();
        throw OracleException(
          'Expected JSON object from oracle ping, got ${decoded.runtimeType}',
          exitCode: 0,
          stderr: stderrBuffer.toString(),
          stdout: line,
        );
      }

      final map = decoded.cast<String, Object?>();
      final ok = map['ok'] == true;
      if (!ok) {
        final errCode = map['code'] as String?;
        final errMsg = (map['error'] as String?) ?? 'Unknown oracle ping error';
        if (errCode == 'MISSING_DEPENDENCY') {
          final exitCode = await process.exitCode;
          await teardown();
          if (!explicitPython && exitCode == oracleMissingDependencyExitCode) {
            return null;
          }
          throw OracleException(
            errMsg,
            exitCode: exitCode,
            code: errCode,
            stderr: stderrBuffer.toString(),
            stdout: line,
          );
        }
        await teardown();
        throw OracleException(
          errMsg,
          exitCode: 0,
          code: errCode,
          stderr: stderrBuffer.toString(),
          stdout: line,
        );
      }

      final litertVersion = (map['ai_edge_litert'] as String?) ?? 'unknown';
      final numpyVersion = (map['numpy'] as String?) ?? 'unknown';

      return OracleClient._(
        pythonExecutable: py,
        oracleScriptPath: script,
        litertVersion: litertVersion,
        numpyVersion: numpyVersion,
        process: process,
        stdoutLines: stdoutLines,
        stderrSub: stderrSub,
        stderrBuffer: stderrBuffer,
      );
    } catch (_) {
      await teardown();
      rethrow;
    }
  }

  static Future<int> _tryExitCode(Process process) async {
    try {
      return await process.exitCode.timeout(const Duration(seconds: 1));
    } on TimeoutException {
      return -1;
    }
  }

  /// Sends a raw JSON [request] over the persistent connection and returns the
  /// decoded JSON response object.
  Future<Map<String, Object?>> call(Map<String, Object?> request) =>
      _enqueue(() => _sendAndReceive(request));

  /// Sends a `ping` request to verify the oracle is responsive and inspect
  /// package versions.
  Future<Map<String, Object?>> ping() => call(const {'op': 'ping'});

  /// Inspects signatures, tensor shapes/dtypes, and quantization metadata for
  /// [modelPath] via the requested [backend] (`'compiled_model'` or
  /// `'interpreter'`).
  Future<OracleInspectResult> inspect(
    String modelPath, {
    String backend = 'compiled_model',
  }) async {
    final resp = await call(<String, Object?>{
      'op': 'inspect',
      'model_path': modelPath,
      'backend': backend,
    });
    return OracleInspectResult.fromJson(resp);
  }

  /// Runs inference on [modelPath] with [inputs] via the requested [backend]
  /// (`'compiled_model'` or `'interpreter'`).
  Future<OracleRunResult> run(
    String modelPath,
    List<OracleTensor> inputs, {
    String backend = 'compiled_model',
    String? signatureKey,
    int signatureIndex = 0,
    Map<int, List<int>>? resizeInputs,
    bool resizeStrict = true,
    int? numThreads,
    String? kernelMode,
  }) async {
    final hasCpuOptions = numThreads != null || kernelMode != null;
    final req = <String, Object?>{
      'op': 'run',
      'model_path': modelPath,
      'backend': backend,
      'inputs': [for (final tensor in inputs) tensor.toJson()],
      'signature_key': ?signatureKey,
      'signature_index': signatureIndex,
      if (resizeInputs != null && resizeInputs.isNotEmpty)
        'resize_inputs': <String, Object?>{
          for (final entry in resizeInputs.entries) '${entry.key}': entry.value,
        },
      'resize_strict': resizeStrict,
      if (hasCpuOptions)
        'cpu_options': <String, Object?>{
          'num_threads': ?numThreads,
          'kernel_mode': ?kernelMode,
        },
    };
    final resp = await call(req);
    return OracleRunResult.fromJson(resp);
  }

  /// Computes pure-NumPy analytical reference outputs for [fn] (zero LiteRT
  /// calls).
  Future<List<OracleTensor>> numpyRef(
    String fn,
    List<OracleTensor> inputs, {
    Map<String, Object?>? params,
  }) async {
    final req = <String, Object?>{
      'op': 'numpy_ref',
      'fn': fn,
      'inputs': [for (final tensor in inputs) tensor.toJson()],
      'params': ?params,
    };
    final resp = await call(req);
    final rawOutputs = resp['outputs']! as List<Object?>;
    return [
      for (final item in rawOutputs)
        OracleTensor.fromJson(
          (item! as Map<Object?, Object?>).cast<String, Object?>(),
        ),
    ];
  }

  /// Sends a batch of [requests] as a single `{'batch': requests}` message and
  /// returns each individual response object.
  Future<List<Map<String, Object?>>> batch(
    List<Map<String, Object?>> requests,
  ) async {
    if (requests.isEmpty) {
      return const [];
    }
    final resp = await call({'batch': requests});
    final rawResults = resp['results'];
    if (rawResults is! List<Object?>) {
      throw OracleException(
        'Oracle batch response missing "results" list',
        exitCode: 0,
        stdout: jsonEncode(resp),
      );
    }
    if (rawResults.length != requests.length) {
      throw OracleException(
        'Oracle batch length mismatch: expected ${requests.length}, '
        'got ${rawResults.length}',
        exitCode: 0,
        stdout: jsonEncode(resp),
      );
    }
    final out = <Map<String, Object?>>[];
    for (var i = 0; i < rawResults.length; i++) {
      final item = rawResults[i];
      if (item is! Map<Object?, Object?>) {
        throw OracleException(
          'Oracle batch item $i is not a JSON object: ${item.runtimeType}',
          exitCode: 0,
          stdout: item.toString(),
        );
      }
      final typed = item.cast<String, Object?>();
      if (typed['ok'] != true) {
        throw OracleException(
          'Oracle batch item $i failed: ${typed['error']}',
          exitCode: 0,
          code: typed['code'] as String?,
          stdout: jsonEncode(typed),
        );
      }
      out.add(typed);
    }
    return out;
  }

  /// Closes stdin (sending EOF) and shuts down the persistent Python oracle
  /// process cleanly.
  ///
  /// Safe to call multiple times (idempotent).
  Future<void> close() async {
    if (_closed) {
      return;
    }
    _closed = true;
    try {
      await _process.stdin.close();
    } catch (_) {
      // Ignore if already closed.
    }
    try {
      await _process.exitCode.timeout(const Duration(seconds: 5));
    } on TimeoutException {
      _process.kill();
      await _process.exitCode;
    }
    await _stdoutLines.cancel();
    await _stderrSub.cancel();
  }

  Future<T> _enqueue<T>(Future<T> Function() action) {
    final completer = Completer<T>();
    _queue = _queue.then((_) async {
      try {
        completer.complete(await action());
      } catch (e, st) {
        completer.completeError(e, st);
      }
    });
    return completer.future;
  }

  Future<Map<String, Object?>> _sendAndReceive(
    Map<String, Object?> payload,
  ) async {
    if (_closed) {
      throw StateError('OracleClient has already been closed.');
    }
    _process.stdin.writeln(jsonEncode(payload));
    await _process.stdin.flush();

    final hasLine = await _stdoutLines.moveNext();
    if (!hasLine) {
      final exitCode = await _process.exitCode;
      throw OracleException(
        'Oracle process terminated unexpectedly while awaiting response',
        exitCode: exitCode,
        stderr: _stderrBuffer.toString(),
      );
    }

    final line = _stdoutLines.current;
    final Object? decoded;
    try {
      decoded = jsonDecode(line);
    } on FormatException catch (e) {
      throw OracleException(
        'Oracle returned invalid JSON: ${e.message}',
        exitCode: 0,
        stderr: _stderrBuffer.toString(),
        stdout: line,
      );
    }

    if (decoded is! Map<Object?, Object?>) {
      throw OracleException(
        'Expected JSON object response from oracle, got ${decoded.runtimeType}',
        exitCode: 0,
        stderr: _stderrBuffer.toString(),
        stdout: line,
      );
    }

    final map = decoded.cast<String, Object?>();
    if (map['ok'] != true) {
      throw OracleException(
        'Oracle returned error: ${map['error']}',
        exitCode: 0,
        code: map['code'] as String?,
        stderr: _stderrBuffer.toString(),
        stdout: line,
      );
    }
    return map;
  }
}

int _parseInt(Object? value, String field) {
  if (value is! num) {
    throw StateError(
      'Expected integer field "$field", got ${value.runtimeType}: $value',
    );
  }
  return value.toInt();
}

List<int> _parseIntList(Object? value, String field) {
  if (value is! List<Object?>) {
    throw StateError(
      'Expected integer list field "$field", got ${value.runtimeType}: $value',
    );
  }
  return [for (final item in value) (item! as num).toInt()];
}

List<double> _parseDoubleList(Object? value, String field) {
  if (value is! List<Object?>) {
    throw StateError(
      'Expected numeric list field "$field", got ${value.runtimeType}: $value',
    );
  }
  return [for (final item in value) (item! as num).toDouble()];
}
