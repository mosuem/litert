// Copyright (c) 2026, Moritz and litert Dart package contributors.
// Licensed under the Apache License, Version 2.0 (see LICENSE).

import 'dart:io';
import 'dart:math';

import 'package:litert/src/hook_helpers/build_options.dart';
import 'package:litert/src/hook_helpers/fetcher.dart';
import 'package:litert/src/hook_helpers/target.dart';
import 'package:path/path.dart' as p;

const String _defaultOutputPath = 'lib/src/hook_helpers/hashes.dart';

Future<void> main(List<String> args) async {
  final _CliArgs parsed;
  try {
    parsed = _parseArgs(args);
  } on FormatException catch (e) {
    stderr.writeln('Error: ${e.message}');
    _printUsage(stderr);
    exitCode = 2;
    return;
  }
  if (parsed.showHelp) {
    _printUsage();
    return;
  }

  if (parsed.localDir != null && parsed.baseUrl != null) {
    stderr.writeln('Error: --dir is mutually exclusive with --base-url.');
    _printUsage(stderr);
    exitCode = 2;
    return;
  }

  final String version;
  try {
    version = LiteRtBuildOptions.validateReleaseVersion(parsed.version ?? '');
  } on FormatException catch (e) {
    stderr.writeln('Error: ${e.message}');
    _printUsage(stderr);
    exitCode = 2;
    return;
  }

  final outputFile = File(parsed.outputPath);
  if (parsed.outputPath.trim().isEmpty ||
      await Directory(parsed.outputPath).exists()) {
    stderr.writeln(
      'Error: invalid --output path "${parsed.outputPath}" '
      '(must be a non-empty file path, not an existing directory).',
    );
    exitCode = 2;
    return;
  }

  final artifacts = allArtifactPaths;
  final hashes = <String, String>{};
  final missing = <String>[];

  if (parsed.localDir != null) {
    final dir = Directory(parsed.localDir!);
    if (!await dir.exists()) {
      stderr.writeln('Error: directory does not exist: ${dir.path}');
      exitCode = 1;
      return;
    }

    for (final artifact in artifacts) {
      final file = File(p.joinAll(<String>[dir.path, ...artifact.split('/')]));
      if (!await file.exists()) {
        stderr.writeln('Missing local artifact: ${file.path}');
        missing.add(artifact);
        continue;
      }
      final digest = await computeFileSha256(file);
      hashes[artifact] = digest;
      stdout.writeln('$digest  $artifact');
    }
  } else {
    final Uri baseUri;
    try {
      baseUri = LiteRtBuildOptions.parseReleaseBaseUrl(
        parsed.baseUrl ?? defaultReleaseBaseUrl,
      );
    } on FormatException catch (e) {
      stderr.writeln('Error: ${e.message}');
      exitCode = 2;
      return;
    }
    final options = LiteRtBuildOptions(
      buildMode: LiteRtBuildMode.fetch,
      releaseBaseUrl: baseUri,
    );

    final tempDir = await Directory.systemTemp.createTemp('litert_hashes_');
    final httpClient = HttpClient();
    httpClient.connectionTimeout = const Duration(seconds: 15);
    try {
      for (var i = 0; i < artifacts.length; i++) {
        final artifact = artifacts[i];
        final uri = options.artifactUri(version, artifact);
        final tempFile = File(p.join(tempDir.path, 'artifact_$i.bin'));
        try {
          final request = await httpClient
              .getUrl(uri)
              .timeout(const Duration(seconds: 60));
          request.followRedirects = true;
          request.maxRedirects = 5;
          final response = await request.close().timeout(
            const Duration(seconds: 60),
          );
          if (response.statusCode != HttpStatus.ok) {
            try {
              await response.drain<void>().timeout(const Duration(seconds: 60));
            } catch (_) {}
            stderr.writeln(
              'Missing remote artifact (HTTP ${response.statusCode}): $uri',
            );
            missing.add(artifact);
            continue;
          }
          final sink = tempFile.openWrite();
          try {
            await Future<void>(() async {
              await for (final chunk in response) {
                sink.add(chunk);
              }
              await sink.flush();
            }).timeout(const Duration(seconds: 120));
          } finally {
            await sink.close();
          }
          final digest = await computeFileSha256(tempFile);
          hashes[artifact] = digest;
          stdout.writeln('$digest  $artifact');
        } on Exception catch (e) {
          stderr.writeln('Failed fetching artifact $uri: $e');
          missing.add(artifact);
        } finally {
          if (await tempFile.exists()) {
            try {
              await tempFile.delete();
            } catch (_) {}
          }
        }
      }
    } finally {
      httpClient.close(force: true);
      if (await tempDir.exists()) {
        try {
          await tempDir.delete(recursive: true);
        } catch (_) {}
      }
    }
  }

  if (missing.isNotEmpty && !parsed.allowPartial) {
    stderr.writeln(
      'Error: ${missing.length}/${artifacts.length} artifacts missing; '
      'refusing to overwrite ${parsed.outputPath}. '
      'Pass --allow-partial to write a partial manifest.',
    );
    exitCode = 1;
    return;
  }

  final content = _renderHashesFile(version: version, hashes: hashes);
  await _writeFileAtomically(outputFile, content);
  stdout.writeln(
    'Wrote ${hashes.length}/${artifacts.length} hashes for $version to '
    '${parsed.outputPath}.',
  );
}

String _renderHashesFile({
  required String version,
  required Map<String, String> hashes,
}) {
  final escapedVersion = version
      .replaceAll(r'\', r'\\')
      .replaceAll("'", r"\'")
      .replaceAll(r'$', r'\$');
  final buffer = StringBuffer()
    ..writeln(
      '// Copyright (c) 2026, Moritz and litert Dart package contributors.',
    )
    ..writeln(
      '// Licensed under the Apache License, Version 2.0 (see LICENSE).',
    )
    ..writeln()
    ..writeln('// ignore_for_file: public_member_api_docs')
    ..writeln()
    ..writeln(
      '// THIS FILE IS AUTOGENERATED BY `tool/regenerate_hashes.dart`. '
      'TO UPDATE, RUN',
    )
    ..writeln('//')
    ..writeln('//    dart run tool/regenerate_hashes.dart --version <tag>')
    ..writeln('//')
    ..writeln()
    ..writeln("const String version = '$escapedVersion';")
    ..writeln();

  if (hashes.isEmpty) {
    buffer.writeln(
      'const Map<String, String> fileHashes = <String, String>{};',
    );
    return buffer.toString();
  }

  buffer.writeln('const Map<String, String> fileHashes = <String, String>{');
  for (final entry in hashes.entries) {
    buffer
      ..writeln("  '${entry.key}':")
      ..writeln("      '${entry.value}',");
  }
  buffer.writeln('};');
  return buffer.toString();
}

Future<void> _writeFileAtomically(File destination, String content) async {
  await destination.parent.create(recursive: true);
  final random = Random();
  final tempFile = File(
    p.join(
      destination.parent.path,
      '.${p.basename(destination.path)}.tmp.$pid.'
      '${DateTime.now().microsecondsSinceEpoch}.'
      '${random.nextInt(1 << 32)}',
    ),
  );

  var renamed = false;
  try {
    await tempFile.writeAsString(content);
    await tempFile.rename(destination.path);
    renamed = true;
  } finally {
    if (!renamed && await tempFile.exists()) {
      try {
        await tempFile.delete();
      } catch (_) {
        // Best-effort cleanup.
      }
    }
  }
}

final class _CliArgs {
  final String? version;
  final String? localDir;
  final String? baseUrl;
  final String outputPath;
  final bool allowPartial;
  final bool showHelp;

  const _CliArgs({
    required this.version,
    required this.localDir,
    required this.baseUrl,
    required this.outputPath,
    required this.allowPartial,
    required this.showHelp,
  });
}

_CliArgs _parseArgs(List<String> args) {
  String? version;
  String? localDir;
  String? baseUrl;
  var outputPath = _defaultOutputPath;
  var allowPartial = false;
  var showHelp = false;

  String requireValue(int index, String flag) {
    if (index + 1 >= args.length) {
      throw FormatException('Missing value for $flag.');
    }
    return args[index + 1];
  }

  for (var i = 0; i < args.length; i++) {
    final arg = args[i];
    if (arg == '-h' || arg == '--help') {
      showHelp = true;
    } else if (arg == '--version') {
      version = requireValue(i, arg);
      i++;
    } else if (arg.startsWith('--version=')) {
      version = arg.substring('--version='.length);
    } else if (arg == '--dir') {
      localDir = requireValue(i, arg);
      i++;
    } else if (arg.startsWith('--dir=')) {
      localDir = arg.substring('--dir='.length);
    } else if (arg == '--base-url') {
      baseUrl = requireValue(i, arg);
      i++;
    } else if (arg.startsWith('--base-url=')) {
      baseUrl = arg.substring('--base-url='.length);
    } else if (arg == '--output') {
      outputPath = requireValue(i, arg);
      i++;
    } else if (arg.startsWith('--output=')) {
      outputPath = arg.substring('--output='.length);
    } else if (arg == '--allow-partial') {
      allowPartial = true;
    } else if (arg.startsWith('-')) {
      throw FormatException('Unknown flag: $arg');
    } else if (version == null) {
      version = arg;
    } else {
      throw FormatException('Unexpected positional argument: $arg');
    }
  }

  return _CliArgs(
    version: version,
    localDir: localDir,
    baseUrl: baseUrl,
    outputPath: outputPath,
    allowPartial: allowPartial,
    showHelp: showHelp,
  );
}

void _printUsage([IOSink? sink]) {
  (sink ?? stdout).writeln('''
Usage: dart run tool/regenerate_hashes.dart --version <tag> [options]

Pins the prebuilt libraries of a `binaries-*` GitHub release of mosuem/litert,
as published by artifacts-build.yml.

Options:
  --version <tag>      Release tag (also accepted as positional arg).
  --dir <local_dir>    Compute hashes from local artifact files instead of HTTP.
  --base-url <url>     Custom download base URL (default: $defaultReleaseBaseUrl).
  --output <path>      Output Dart file (default: $_defaultOutputPath).
  --allow-partial      Allow writing manifest even if some artifacts are missing.
  -h, --help           Show this usage text.
''');
}
