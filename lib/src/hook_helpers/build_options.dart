// Copyright (c) 2026, Moritz and litert Dart package contributors.
// Licensed under the Apache License, Version 2.0 (see LICENSE).

import 'dart:io';

import 'package:hooks/hooks.dart';
import 'package:meta/meta.dart';

/// Default base URL of the prebuilt LiteRT libraries, the GitHub releases of
/// `mosuem/litert` built by `artifacts-build.yml`.
const String defaultReleaseBaseUrl =
    'https://github.com/mosuem/litert/releases/download';

/// Native library resolution mode for `package:litert`.
enum LiteRtBuildMode {
  /// Download the prebuilt libraries of the pinned GitHub release with SHA-256
  /// verification.
  fetch,

  /// Resolve a system-installed shared library dynamically at runtime.
  system,

  /// Bundle a locally provided shared library.
  local,
}

/// The prebuilt libraries which `buildMode: fetch` bundles, selected with the
/// `accelerator` user-define.
enum LiteRtLibraryVariant {
  /// The CPU-only `libLiteRt`, which cannot load accelerators. Selected with
  /// `accelerator: cpu`.
  cpu,

  /// The `libLiteRt` with GPU and NPU support, without an accelerator, on
  /// targets which have one, and [cpu] on the others. The default, when
  /// `accelerator` is not set.
  ///
  /// It runs models on the CPU, and loads a GPU accelerator at runtime if
  /// another package bundles one next to it.
  accelerated,

  /// The `libLiteRt` with GPU and NPU support plus the upstream GPU
  /// accelerator, on targets which have one, and [cpu] on the others. Selected
  /// with `accelerator: gpu`.
  gpu,
}

/// Parsed user-defines controlling `package:litert` `hook/build.dart`.
@immutable
final class LiteRtBuildOptions {
  /// Selected native library resolution mode.
  final LiteRtBuildMode buildMode;

  /// Optional override for the system library name or absolute path.
  final String? library;

  /// Optional normalized directory URI containing local shared libraries.
  final Uri? localPath;

  /// Optional explicit file URI for the local LiteRT shared library.
  final Uri? localLibraryPath;

  /// Base URL from which prebuilt release artifacts are fetched.
  final Uri releaseBaseUrl;

  /// The prebuilt libraries which [LiteRtBuildMode.fetch] bundles.
  final LiteRtLibraryVariant accelerator;

  /// Creates validated build options.
  const LiteRtBuildOptions({
    required this.buildMode,
    required this.releaseBaseUrl,
    this.accelerator = LiteRtLibraryVariant.accelerated,
    this.library,
    this.localPath,
    this.localLibraryPath,
  });

  /// Parses `hooks.user_defines.litert` with strict validation.
  ///
  /// Defaults to [LiteRtBuildMode.fetch] only when `buildMode` is omitted
  /// (`null`). Throws [FormatException] with actionable configuration
  /// instructions on invalid types, empty values, or unrecognized modes.
  ///
  /// Never reads expected SHA-256 hash overrides from user-defines.
  factory LiteRtBuildOptions.fromDefines(HookInputUserDefines defines) {
    final buildMode = _parseBuildMode(defines['buildMode']);
    final accelerator = _parseAccelerator(defines['accelerator']);
    final library = _readOptionalString(defines, 'library');
    final rawBaseUrl = _readOptionalString(defines, 'releaseBaseUrl');
    final releaseBaseUrl = parseReleaseBaseUrl(
      rawBaseUrl ?? defaultReleaseBaseUrl,
    );
    final localPath = _readOptionalPath(
      defines,
      'localPath',
      isDirectory: true,
    );
    final localLibraryPath = _readOptionalPath(defines, 'localLibraryPath');

    if (buildMode == LiteRtBuildMode.local &&
        localPath == null &&
        localLibraryPath == null) {
      throw FormatException(
        _formatUsageError(
          'buildMode "local" requires either "localPath" (directory) or '
          '"localLibraryPath" (file).',
        ),
      );
    }

    return LiteRtBuildOptions(
      buildMode: buildMode,
      accelerator: accelerator,
      library: library,
      localPath: localPath,
      localLibraryPath: localLibraryPath,
      releaseBaseUrl: releaseBaseUrl,
    );
  }

  /// Resolves the download [Uri] for [artifactPath] under [version].
  Uri artifactUri(String version, String artifactPath) {
    final normalizedVersion = validateReleaseVersion(version);
    final normalizedArtifact = artifactPath.replaceAll(RegExp(r'^/+'), '');
    final baseWithSlash = releaseBaseUrl.path.endsWith('/')
        ? releaseBaseUrl
        : releaseBaseUrl.replace(path: '${releaseBaseUrl.path}/');
    return baseWithSlash.resolve('$normalizedVersion/$normalizedArtifact');
  }

  /// Parses and validates an HTTP(S) release base URL.
  static Uri parseReleaseBaseUrl(String rawUrl) {
    final uri = Uri.tryParse(rawUrl.trim());
    if (uri == null ||
        !uri.hasScheme ||
        (uri.scheme != 'http' && uri.scheme != 'https') ||
        uri.host.isEmpty ||
        uri.hasQuery ||
        uri.hasFragment ||
        (uri.hasPort && (uri.port < 1 || uri.port > 65535))) {
      throw FormatException(
        _formatUsageError(
          'Invalid user-define "releaseBaseUrl": "$rawUrl". '
          'Expected an http:// or https:// URL with a non-empty host and no '
          'query or fragment.',
        ),
      );
    }
    final normalizedPath = uri.path.replaceFirst(RegExp(r'/+$'), '');
    return uri.replace(path: normalizedPath);
  }

  static final RegExp _releaseTagPattern = RegExp(
    r'^[A-Za-z0-9][A-Za-z0-9._+-]*$',
  );

  /// Validates and trims a release version tag.
  static String validateReleaseVersion(String rawVersion) {
    final trimmed = rawVersion.trim();
    if (trimmed.isEmpty ||
        trimmed.contains('..') ||
        !_releaseTagPattern.hasMatch(trimmed)) {
      throw FormatException(
        'Invalid release version "$rawVersion". Expected characters '
        '[A-Za-z0-9._+-] without "..", slashes, whitespace, or control chars.',
      );
    }
    return trimmed;
  }

  static LiteRtBuildMode _parseBuildMode(Object? raw) {
    if (raw == null) {
      return LiteRtBuildMode.fetch;
    }
    if (raw is! String) {
      throw FormatException(
        _formatUsageError(
          'Invalid user-define "buildMode": expected String, '
          'got ${raw.runtimeType}.',
        ),
      );
    }
    return switch (raw.trim()) {
      'fetch' => LiteRtBuildMode.fetch,
      'system' => LiteRtBuildMode.system,
      'local' => LiteRtBuildMode.local,
      _ => throw FormatException(
        _formatUsageError(
          'Unsupported buildMode "$raw". Expected one of: '
          '${LiteRtBuildMode.values.map((m) => m.name).join(', ')}.',
        ),
      ),
    };
  }

  /// The values of the `accelerator` user-define. Leaving it out selects
  /// [LiteRtLibraryVariant.accelerated].
  static const Map<String, LiteRtLibraryVariant> _accelerators =
      <String, LiteRtLibraryVariant>{
        'cpu': LiteRtLibraryVariant.cpu,
        'gpu': LiteRtLibraryVariant.gpu,
      };

  static LiteRtLibraryVariant _parseAccelerator(Object? raw) {
    if (raw == null) {
      return LiteRtLibraryVariant.accelerated;
    }
    if (raw is! String) {
      throw FormatException(
        _formatUsageError(
          'Invalid user-define "accelerator": expected String, '
          'got ${raw.runtimeType}.',
        ),
      );
    }
    final accelerator = _accelerators[raw.trim()];
    if (accelerator == null) {
      throw FormatException(
        _formatUsageError(
          'Unsupported accelerator "$raw". Expected one of: '
          '${_accelerators.keys.join(', ')}, or leave it out for the default.',
        ),
      );
    }
    return accelerator;
  }

  static String? _readOptionalString(HookInputUserDefines defines, String key) {
    final raw = defines[key];
    if (raw == null) {
      return null;
    }
    if (raw is! String) {
      throw FormatException(
        _formatUsageError(
          'Invalid user-define "$key": expected String, '
          'got ${raw.runtimeType}.',
        ),
      );
    }
    final trimmed = raw.trim();
    if (trimmed.isEmpty) {
      throw FormatException(
        _formatUsageError('Invalid user-define "$key": must not be empty.'),
      );
    }
    return trimmed;
  }

  static Uri? _readOptionalPath(
    HookInputUserDefines defines,
    String key, {
    bool isDirectory = false,
  }) {
    // Inspect the raw value first so non-Strings and empty Strings fail
    // explicitly instead of silently resolving to null or basePath.
    final raw = defines[key];
    if (raw == null) {
      return null;
    }
    if (raw is! String) {
      throw FormatException(
        _formatUsageError(
          'Invalid user-define "$key": expected path String, '
          'got ${raw.runtimeType}.',
        ),
      );
    }
    if (raw.trim().isEmpty) {
      throw FormatException(
        _formatUsageError('Invalid user-define "$key": must not be empty.'),
      );
    }
    final resolved = defines.path(key);
    if (resolved == null) {
      throw FormatException(
        _formatUsageError('Failed to resolve path user-define "$key".'),
      );
    }
    return isDirectory ? Directory.fromUri(resolved).uri : resolved;
  }

  static String _formatUsageError(String detail) =>
      '''
$detail

Configure `litert` build mode in your root pubspec.yaml:

* fetch (default): Download prebuilt libraries from GitHub releases with SHA-256 verification.
```yaml
hooks:
  user_defines:
    litert:
      buildMode: fetch
      # Optional. By default, the library can load a GPU accelerator where
      # available, but none is bundled. `gpu` also bundles the GPU accelerator,
      # `cpu` bundles the smaller CPU-only library:
      # accelerator: gpu
```

* system: Use a system-installed LiteRT dynamic library.
```yaml
hooks:
  user_defines:
    litert:
      buildMode: system
      # Optional library name or absolute path override:
      # library: libLiteRt.so
```

* local: Bundle a locally built LiteRT shared library.
```yaml
hooks:
  user_defines:
    litert:
      buildMode: local
      localPath: path/to/libs/
      # Or specify the file explicitly:
      # localLibraryPath: path/to/libLiteRt.so
```
''';

  @override
  String toString() =>
      'LiteRtBuildOptions('
      'buildMode: ${buildMode.name}, '
      'accelerator: ${accelerator.name}, '
      'library: $library, '
      'localPath: $localPath, '
      'localLibraryPath: $localLibraryPath, '
      'releaseBaseUrl: $releaseBaseUrl)';
}
