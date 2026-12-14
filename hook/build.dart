// Copyright (c) 2026, Moritz and litert Dart package contributors.
// Licensed under the Apache License, Version 2.0 (see LICENSE).

import 'dart:io';

import 'package:code_assets/code_assets.dart';
import 'package:hooks/hooks.dart';
import 'package:litert/src/hook_helpers/build_options.dart';
import 'package:litert/src/hook_helpers/fetcher.dart';
import 'package:litert/src/hook_helpers/hashes.dart' show fileHashes, version;
import 'package:litert/src/hook_helpers/target.dart';
import 'package:meta/meta.dart';

/// Entry point for the `litert` native build hook.
Future<void> main(List<String> args) => runLiteRtBuildHook(args);

/// Executes the `litert` native build hook.
///
/// Optional overrides are strictly for in-process testing via
/// `testCodeBuildHook` and are never populated from user-defines.
@visibleForTesting
Future<void> runLiteRtBuildHook(
  List<String> args, {
  @visibleForTesting Map<String, String>? fileHashesOverride,
  @visibleForTesting String? versionOverride,
  @visibleForTesting ArtifactFetcher? fetcherOverride,
}) async {
  await build(args, (input, output) async {
    if (!input.config.buildCodeAssets) {
      return;
    }

    final codeConfig = input.config.code;
    if (codeConfig.linkModePreference == LinkModePreference.static) {
      throw UnsupportedError(
        'package:litert currently supports dynamic linking only '
        '(LinkModePreference.static is unsupported).',
      );
    }

    final options = LiteRtBuildOptions.fromDefines(input.userDefines);
    final target = LiteRtTarget.fromCodeConfig(codeConfig);

    switch (options.buildMode) {
      case LiteRtBuildMode.system:
        _addSystemAsset(
          input: input,
          output: output,
          target: target,
          options: options,
        );
      case LiteRtBuildMode.local:
        await _addLocalAsset(
          input: input,
          output: output,
          target: target,
          options: options,
        );
      case LiteRtBuildMode.fetch:
        await _addFetchedAsset(
          input: input,
          output: output,
          target: target,
          options: options,
          hashes: fileHashesOverride ?? fileHashes,
          releaseVersion: versionOverride ?? version,
          fetcher: fetcherOverride ?? ArtifactFetcher(),
        );
    }

    output.dependencies.add(input.packageRoot.resolve('pubspec.yaml'));
  });
}

void _addSystemAsset({
  required BuildInput input,
  required BuildOutputBuilder output,
  required LiteRtTarget target,
  required LiteRtBuildOptions options,
}) {
  final lib = options.library ?? target.defaultSystemLibrary;
  output.assets.code.add(
    CodeAsset(
      package: input.packageName,
      name: litertAssetName,
      linkMode: DynamicLoadingSystem(Uri.file(lib)),
    ),
  );
}

Future<void> _addLocalAsset({
  required BuildInput input,
  required BuildOutputBuilder output,
  required LiteRtTarget target,
  required LiteRtBuildOptions options,
}) async {
  final sourceUri = _resolveLocalLibraryUri(
    explicitPath: options.localLibraryPath,
    directoryPath: options.localPath,
    candidates: [
      target.canonicalName,
      target.artifactPath,
      ?target.upstreamArtifactPath,
    ],
  );

  final outDir = Directory.fromUri(input.outputDirectory);
  await outDir.create(recursive: true);

  final dest = File.fromUri(outDir.uri.resolve(target.canonicalName));
  await _copyIfDifferent(File.fromUri(sourceUri), dest);

  output.dependencies.add(sourceUri);

  output.assets.code.add(
    CodeAsset(
      package: input.packageName,
      name: litertAssetName,
      linkMode: DynamicLoadingBundled(),
      file: dest.uri,
    ),
  );
}

Future<void> _copyIfDifferent(File source, File destination) async {
  final resolvedSource = await source.resolveSymbolicLinks();
  if (await destination.exists()) {
    final resolvedDest = await destination.resolveSymbolicLinks();
    if (resolvedSource == resolvedDest) {
      return;
    }
  }
  final tempDest = File(
    '${destination.path}.tmp.$pid.${DateTime.now().microsecondsSinceEpoch}',
  );
  var renamed = false;
  try {
    await File(resolvedSource).copy(tempDest.path);
    await tempDest.rename(destination.path);
    renamed = true;
  } finally {
    if (!renamed && await tempDest.exists()) {
      try {
        await tempDest.delete();
      } catch (_) {}
    }
  }
}

Uri _resolveLocalLibraryUri({
  required Uri? explicitPath,
  required Uri? directoryPath,
  required List<String> candidates,
}) {
  if (explicitPath != null) {
    final file = File.fromUri(explicitPath);
    if (!file.existsSync()) {
      throw FileSystemException(
        'Local LiteRT shared library not found.',
        file.path,
      );
    }
    return file.uri;
  }

  if (directoryPath == null) {
    throw ArgumentError(
      'Missing local path configuration for LiteRT shared library.',
    );
  }

  final normalizedDir = Directory.fromUri(directoryPath).uri;
  for (final candidate in candidates) {
    final file = File.fromUri(normalizedDir.resolve(candidate));
    if (file.existsSync()) {
      return file.uri;
    }
  }

  throw FileSystemException(
    'Local LiteRT shared library not found in '
    '${Directory.fromUri(normalizedDir).path} '
    '(checked ${candidates.join(', ')}).',
    File.fromUri(normalizedDir.resolve(candidates.first)).path,
  );
}

Future<void> _addFetchedAsset({
  required BuildInput input,
  required BuildOutputBuilder output,
  required LiteRtTarget target,
  required LiteRtBuildOptions options,
  required Map<String, String> hashes,
  required String releaseVersion,
  required ArtifactFetcher fetcher,
}) async {
  final validatedVersion = LiteRtBuildOptions.validateReleaseVersion(
    releaseVersion,
  );

  // Targets without a libLiteRt with GPU and NPU support get the CPU-only
  // library, so one configuration works for all targets of an app.
  final acceleratedArtifactPath =
      options.accelerator == LiteRtLibraryVariant.cpu
      ? null
      : target.acceleratedArtifactPath;
  final gpu =
      acceleratedArtifactPath != null &&
      options.accelerator == LiteRtLibraryVariant.gpu;
  // The accelerated libLiteRt has the same file name as the CPU-only one, and
  // loads the accelerator from its own directory. So each variant gets a
  // directory of its own, and only the one of `accelerator: gpu` has an
  // accelerator in it.
  final cacheKey = acceleratedArtifactPath == null
      ? target.targetKey
      : '${target.targetKey}-${gpu ? 'gpu' : 'accelerated'}';

  Future<Uri> fetch(String artifactPath, String canonicalFileName) {
    final expectedHash = hashes[artifactPath];
    if (expectedHash == null) {
      throw StateError(
        'Missing pinned SHA-256 digest for $artifactPath '
        'in hashes.dart (version: $validatedVersion).',
      );
    }
    return fetcher.fetchVerified(
      outputDirectoryShared: input.outputDirectoryShared,
      version: validatedVersion,
      targetKey: cacheKey,
      artifactPath: artifactPath,
      canonicalFileName: canonicalFileName,
      downloadUri: options.artifactUri(validatedVersion, artifactPath),
      expectedSha256: expectedHash,
    );
  }

  final libLiteRt = await fetch(
    acceleratedArtifactPath ?? target.artifactPath,
    target.canonicalName,
  );
  output.assets.code.add(
    CodeAsset(
      package: input.packageName,
      name: litertAssetName,
      linkMode: DynamicLoadingBundled(),
      file: libLiteRt,
    ),
  );

  if (gpu) {
    final accelerator = await fetch(
      target.gpuAcceleratorArtifactPath!,
      target.gpuAcceleratorName!,
    );
    output.assets.code.add(
      CodeAsset(
        package: input.packageName,
        name: gpuAcceleratorAssetName,
        linkMode: DynamicLoadingBundled(),
        file: accelerator,
      ),
    );
  }
}
