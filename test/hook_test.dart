// Copyright (c) 2026, Moritz and litert Dart package contributors.
// Licensed under the Apache License, Version 2.0 (see LICENSE).

import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:code_assets/code_assets.dart';
import 'package:crypto/crypto.dart' show sha256;
import 'package:hooks/hooks.dart';
import 'package:litert/src/hook_helpers/build_options.dart';
import 'package:litert/src/hook_helpers/fetcher.dart';
import 'package:litert/src/hook_helpers/hashes.dart' as manifest;
import 'package:litert/src/hook_helpers/target.dart';
import 'package:path/path.dart' as p;
import 'package:test/test.dart';

import '../hook/build.dart' as build_hook;

/// Produces minimal native library bytes with a valid target-matching binary
/// header (ELF32/ELF64 LE, thin Mach-O 64 LE, or PE/COFF) so `code_assets`'s
/// `validateNativeLibrary` returns `matched()` with zero errors or warnings.
Uint8List syntheticBinaryPayload(LiteRtTarget target, String label) {
  final tagBytes = utf8.encode('litert-test:${target.targetKey}:$label');

  if (target.os == OS.linux || target.os == OS.android) {
    final bytes = Uint8List(64 + tagBytes.length);
    bytes[0] = 0x7f;
    bytes[1] = 0x45; // 'E'
    bytes[2] = 0x4c; // 'L'
    bytes[3] = 0x46; // 'F'
    bytes[4] = target.architecture == Architecture.arm
        ? 1 // ELFCLASS32
        : 2; // ELFCLASS64
    bytes[5] = 1; // ELFDATA2LSB
    bytes[6] = 1; // EV_CURRENT
    // e_type = ET_DYN (3)
    bytes[16] = 3;
    // e_machine (uint16 LE): 40 = EM_ARM, 62 = EM_X86_64, 183 = EM_AARCH64,
    // 243 = EM_RISCV
    final machine = switch (target.architecture) {
      Architecture.arm => 40,
      Architecture.arm64 => 183,
      Architecture.x64 => 62,
      Architecture.riscv64 => 243,
      _ => throw StateError('Unexpected ELF arch: ${target.architecture}'),
    };
    bytes[18] = machine & 0xff;
    bytes[19] = (machine >> 8) & 0xff;
    bytes.setRange(64, 64 + tagBytes.length, tagBytes);
    return bytes;
  }

  if (target.os == OS.macOS || target.os == OS.iOS) {
    final bytes = Uint8List(32 + tagBytes.length);
    // MH_MAGIC_64 (0xfeedfacf) in little-endian.
    bytes[0] = 0xcf;
    bytes[1] = 0xfa;
    bytes[2] = 0xed;
    bytes[3] = 0xfe;
    // cputype (uint32 LE): 0x01000007 (x64), 0x0100000c (arm64).
    bytes[4] = target.architecture == Architecture.arm64 ? 0x0c : 0x07;
    bytes[5] = 0x00;
    bytes[6] = 0x00;
    bytes[7] = 0x01;
    // cpusubtype = 0 (must not be arm64e subtype 2).
    bytes.setRange(32, 32 + tagBytes.length, tagBytes);
    return bytes;
  }

  if (target.os == OS.windows) {
    final bytes = Uint8List(96 + tagBytes.length);
    // DOS header 'MZ'
    bytes[0] = 0x4d;
    bytes[1] = 0x5a;
    // e_lfanew = 0x40 (64) at offset 0x3c (uint32 LE)
    bytes[0x3c] = 0x40;
    // PE\0\0 signature at 0x40
    bytes[0x40] = 0x50;
    bytes[0x41] = 0x45;
    bytes[0x42] = 0x00;
    bytes[0x43] = 0x00;
    // COFF Machine at 0x44 (uint16 LE): 0x8664 (x64), 0xaa64 (arm64).
    if (target.architecture == Architecture.arm64) {
      bytes[0x44] = 0x64;
      bytes[0x45] = 0xaa;
    } else {
      bytes[0x44] = 0x64;
      bytes[0x45] = 0x86;
    }
    bytes.setRange(96, 96 + tagBytes.length, tagBytes);
    return bytes;
  }

  throw StateError('Unexpected target OS: ${target.os}');
}

PackageUserDefines _userDefines(
  Map<String, Object?> defines, {
  Uri? basePath,
}) => PackageUserDefines(
  workspacePubspec: PackageUserDefinesSource(
    defines: defines,
    basePath: basePath ?? Directory.current.uri,
  ),
);

CodeConfig _makeCodeConfig({
  required OS targetOS,
  required Architecture targetArchitecture,
  IOSSdk targetIOSSdk = IOSSdk.iPhoneOS,
}) {
  final tempDir = Directory.systemTemp.createTempSync('litert_code_config_');
  try {
    final inputBuilder = BuildInputBuilder()
      ..setupShared(
        packageRoot: Directory.current.uri,
        packageName: 'litert',
        outputFile: tempDir.uri.resolve('output.json'),
        outputDirectoryShared: tempDir.uri,
      )
      ..setupBuildInput()
      ..config.setupBuild(linkingEnabled: false);

    final extension = CodeAssetExtension(
      targetOS: targetOS,
      targetArchitecture: targetArchitecture,
      linkModePreference: LinkModePreference.dynamic,
      iOS: targetOS == OS.iOS
          ? IOSCodeConfig(
              targetSdk: targetIOSSdk,
              deploymentVersion: AppleVersion(17),
            )
          : null,
      macOS: targetOS == OS.macOS
          ? MacOSCodeConfig(deploymentVersion: AppleVersion(13))
          : null,
      android: targetOS == OS.android
          ? AndroidCodeConfig(targetNdkApi: 30)
          : null,
    );
    extension.setupBuildInput(inputBuilder);
    return inputBuilder.build().config.code;
  } finally {
    tempDir.deleteSync(recursive: true);
  }
}

/// Runs `runLiteRtBuildHook` against an explicit shared cache directory so
/// multi-invocation cache reuse and corrupt-cache recovery can be tested
/// end-to-end (unlike `testCodeBuildHook`, which creates a fresh temp dir per
/// invocation).
Future<BuildOutput> _invokeHookWithSharedDir({
  required Directory workspaceDir,
  required Uri outputDirectoryShared,
  required LiteRtTarget target,
  required PackageUserDefines userDefines,
  required Map<String, String> fileHashesOverride,
  required String versionOverride,
  required String runId,
  ArtifactFetcher? fetcherOverride,
}) async {
  final runDir = await Directory(
    p.join(workspaceDir.path, runId),
  ).create(recursive: true);
  final outputFile = runDir.uri.resolve('output.json');
  final inputFile = runDir.uri.resolve('input.json');

  final inputBuilder = BuildInputBuilder()
    ..setupShared(
      packageRoot: Directory.current.uri,
      packageName: 'litert',
      outputFile: outputFile,
      outputDirectoryShared: outputDirectoryShared,
      userDefines: userDefines,
    )
    ..setupBuildInput()
    ..config.setupBuild(linkingEnabled: false);

  final extension = CodeAssetExtension(
    targetOS: target.os,
    targetArchitecture: target.architecture,
    linkModePreference: LinkModePreference.dynamic,
    iOS: target.os == OS.iOS
        ? IOSCodeConfig(
            targetSdk: target.iosSdk!,
            deploymentVersion: AppleVersion(17),
          )
        : null,
    macOS: target.os == OS.macOS
        ? MacOSCodeConfig(deploymentVersion: AppleVersion(13))
        : null,
    android: target.os == OS.android
        ? AndroidCodeConfig(targetNdkApi: 30)
        : null,
  );
  extension.setupBuildInput(inputBuilder);
  final input = inputBuilder.build();

  final inputErrors = await extension.validateBuildInput(input);
  expect(inputErrors, isEmpty);

  await File.fromUri(inputFile).writeAsString(jsonEncode(input.json));

  await build_hook.runLiteRtBuildHook(
    <String>['--config=${inputFile.toFilePath()}'],
    fileHashesOverride: fileHashesOverride,
    versionOverride: versionOverride,
    fetcherOverride: fetcherOverride,
  );

  final outputJson =
      jsonDecode(await File.fromUri(outputFile).readAsString())
          as Map<String, Object?>;
  final output = BuildOutput(outputJson);

  final protocolErrors = await ProtocolBase.validateBuildOutput(input, output);
  final appErrors = await extension.validateApplicationAssets(
    output.assets.encodedAssets,
  );
  expect(protocolErrors, isEmpty);
  expect(appErrors, isEmpty);
  return output;
}

void main() {
  group('LiteRtTarget', () {
    test('defines all 13 targets with prebuilt libraries and sorted artifact '
        'paths', () {
      expect(supportedLiteRtTargets, hasLength(13));
      expect(LiteRtTarget.allTargets, equals(supportedLiteRtTargets));
      expect(prebuiltLiteRtTargets, equals(supportedLiteRtTargets));
      expect(LiteRtTarget.prebuiltTargets, equals(supportedLiteRtTargets));
      expect(allArtifactPaths, hasLength(31));
      expect(LiteRtTarget.allArtifactPaths, equals(allArtifactPaths));

      final sortedCopy = List<String>.of(allArtifactPaths)..sort();
      expect(allArtifactPaths, equals(sortedCopy));

      expect(
        allArtifactPaths,
        equals(<String>[
          'libLiteRt-accelerated-android-arm.so',
          'libLiteRt-accelerated-android-arm64.so',
          'libLiteRt-accelerated-android-x64.so',
          'libLiteRt-accelerated-ios-arm64-sim.dylib',
          'libLiteRt-accelerated-ios-arm64.dylib',
          'libLiteRt-accelerated-linux-arm64.so',
          'libLiteRt-accelerated-linux-x64.so',
          'libLiteRt-accelerated-macos-arm64.dylib',
          'libLiteRt-accelerated-windows-x64.dll',
          'libLiteRt-android-arm.so',
          'libLiteRt-android-arm64.so',
          'libLiteRt-android-riscv64.so',
          'libLiteRt-android-x64.so',
          'libLiteRt-ios-arm64-sim.dylib',
          'libLiteRt-ios-arm64.dylib',
          'libLiteRt-ios-x64-sim.dylib',
          'libLiteRt-linux-arm64.so',
          'libLiteRt-linux-x64.so',
          'libLiteRt-macos-arm64.dylib',
          'libLiteRt-macos-x64.dylib',
          'libLiteRt-windows-arm64.dll',
          'libLiteRt-windows-x64.dll',
          'libLiteRtClGlAccelerator-android-arm.so',
          'libLiteRtClGlAccelerator-android-arm64.so',
          'libLiteRtClGlAccelerator-android-x64.so',
          'libLiteRtMetalAccelerator-ios-arm64-sim.dylib',
          'libLiteRtMetalAccelerator-ios-arm64.dylib',
          'libLiteRtMetalAccelerator-macos-arm64.dylib',
          'libLiteRtWebGpuAccelerator-linux-arm64.so',
          'libLiteRtWebGpuAccelerator-linux-x64.so',
          'libLiteRtWebGpuAccelerator-windows-x64.dll',
        ]),
      );

      // macOS x64, Windows arm64, Android riscv64, and the x64 iOS simulator
      // have no upstream GPU accelerator.
      expect(
        <String>[
          for (final target in supportedLiteRtTargets)
            if (!target.hasGpuAccelerator) target.targetKey,
        ],
        unorderedEquals(<String>[
          'macos-x64',
          'windows-arm64',
          'android-riscv64',
          'ios-x64-sim',
        ]),
      );
      for (final target in supportedLiteRtTargets) {
        expect(
          target.artifactPaths,
          target.hasGpuAccelerator
              ? hasLength(3)
              : equals(<String>[target.artifactPath]),
        );
        expect(
          target.acceleratedArtifactPath == null,
          !target.hasGpuAccelerator,
        );
        expect(
          target.gpuAcceleratorArtifactPath == null,
          !target.hasGpuAccelerator,
        );
      }

      for (final target in supportedLiteRtTargets) {
        final expectedCanonical = switch (target.os) {
          OS.linux || OS.android => 'libLiteRt.so',
          OS.macOS || OS.iOS => 'libLiteRt.dylib',
          OS.windows => 'libLiteRt.dll',
          _ => throw StateError('Unexpected OS: ${target.os}'),
        };
        expect(target.canonicalName, equals(expectedCanonical));
        expect(target.defaultSystemLibrary, equals(target.canonicalName));
        expect(
          target.artifactPath,
          equals(
            'libLiteRt-${target.targetKey}.${expectedCanonical.split('.').last}',
          ),
        );

        final hasUpstream = !const <String>{
          'macos-x64',
          'ios-x64-sim',
          'android-riscv64',
        }.contains(target.targetKey);
        expect(target.upstreamArtifactPath != null, equals(hasUpstream));

        final code = _makeCodeConfig(
          targetOS: target.os,
          targetArchitecture: target.architecture,
          targetIOSSdk: target.iosSdk ?? IOSSdk.iPhoneOS,
        );
        expect(LiteRtTarget.fromCodeConfig(code), same(target));
        expect(LiteRtTarget.tryFromCodeConfig(code), same(target));
      }
    });

    test('rejects unsupported OS, architecture, and iOS SDK tuples', () {
      final unsupportedCases = <(OS, Architecture, IOSSdk)>[
        (OS.fuchsia, Architecture.x64, IOSSdk.iPhoneOS),
        (OS.linux, Architecture.ia32, IOSSdk.iPhoneOS),
        (OS.windows, Architecture.ia32, IOSSdk.iPhoneOS),
        (OS.iOS, Architecture.x64, IOSSdk.iPhoneOS),
      ];

      for (final (os, arch, iosSdk) in unsupportedCases) {
        final code = _makeCodeConfig(
          targetOS: os,
          targetArchitecture: arch,
          targetIOSSdk: iosSdk,
        );
        expect(LiteRtTarget.tryFromCodeConfig(code), isNull);
        expect(
          () => LiteRtTarget.fromCodeConfig(code),
          throwsUnsupportedError,
          reason: 'Expected UnsupportedError for ($os, $arch, $iosSdk)',
        );
      }
    });
  });

  group('Manifest and LiteRtBuildOptions validation', () {
    test('hashes.dart pins all 31 libraries with valid SHA-256s', () {
      expect(
        manifest.version,
        matches(RegExp(r'^binaries-\d+\.\d+\.\d+-\d{8}-[0-9a-f]{12}$')),
      );
      expect(
        LiteRtBuildOptions.validateReleaseVersion(manifest.version),
        equals(manifest.version),
      );
      expect(manifest.fileHashes, hasLength(31));
      expect(
        manifest.fileHashes.keys.toList(),
        equals(LiteRtTarget.allArtifactPaths),
      );

      final prebuiltPaths = <String>[
        for (final target in LiteRtTarget.prebuiltTargets)
          ...target.artifactPaths,
      ]..sort();
      expect(manifest.fileHashes.keys.toList(), equals(prebuiltPaths));

      final sha256Regex = RegExp(r'^[0-9a-f]{64}$');
      for (final entry in manifest.fileHashes.entries) {
        expect(
          sha256Regex.hasMatch(entry.value),
          isTrue,
          reason: 'Invalid digest for ${entry.key}: ${entry.value}',
        );
      }
    });

    test('default release URL points to the GitHub releases', () {
      final options = LiteRtBuildOptions(
        buildMode: LiteRtBuildMode.fetch,
        releaseBaseUrl: LiteRtBuildOptions.parseReleaseBaseUrl(
          defaultReleaseBaseUrl,
        ),
      );
      final uri = options.artifactUri(
        'binaries-2.4.1-20261207-0123456789ab',
        LiteRtTarget.linuxX64.artifactPath,
      );
      expect(
        uri.toString(),
        equals(
          'https://github.com/mosuem/litert/releases/download/'
          'binaries-2.4.1-20261207-0123456789ab/libLiteRt-linux-x64.so',
        ),
      );
    });

    test(
      'parseReleaseBaseUrl validates schemes, hosts, queries, fragments, ports',
      () {
        expect(
          LiteRtBuildOptions.parseReleaseBaseUrl(
            'https://example.com/binaries///',
          ).toString(),
          equals('https://example.com/binaries'),
        );
        expect(
          LiteRtBuildOptions.parseReleaseBaseUrl(
            'http://127.0.0.1:8080/dl/',
          ).toString(),
          equals('http://127.0.0.1:8080/dl'),
        );

        for (final bad in <String>[
          '',
          'ftp://example.com/binaries',
          'file:///tmp/binaries',
          'https:///no-host',
          'https://example.com/binaries?token=abc',
          'https://example.com/binaries#frag',
          'https://example.com:0/binaries',
        ]) {
          expect(
            () => LiteRtBuildOptions.parseReleaseBaseUrl(bad),
            throwsFormatException,
            reason: 'Should reject $bad',
          );
        }
      },
    );

    test('validateReleaseVersion accepts valid tags and rejects traversal', () {
      for (final good in <String>['2.4.1', '2.5.0-rc1', 'v0.1.0+1']) {
        expect(
          LiteRtBuildOptions.validateReleaseVersion('  $good  '),
          equals(good),
        );
      }

      for (final bad in <String>[
        '',
        '   ',
        '../../evil',
        '2.4.1/sub',
        '2.4 1',
        '.leadingdot',
        '-leadingdash',
      ]) {
        expect(
          () => LiteRtBuildOptions.validateReleaseVersion(bad),
          throwsFormatException,
          reason: 'Should reject version "$bad"',
        );
      }
    });
  });

  group('Real hook/build.dart main — system mode', () {
    test('Linux system default emits libLiteRt.so with file=null', () async {
      await testCodeBuildHook(
        mainMethod: build_hook.main,
        targetOS: OS.linux,
        targetArchitecture: Architecture.x64,
        userDefines: _userDefines(<String, Object?>{'buildMode': 'system'}),
        check: (input, output) {
          expect(output.assets.code, hasLength(1));
          final asset = output.assets.code.single;
          expect(asset.id, equals('package:litert/$litertAssetName'));
          expect(asset.file, isNull);
          expect(
            asset.linkMode,
            equals(DynamicLoadingSystem(Uri.file('libLiteRt.so'))),
          );
          expect(
            output.dependencies,
            contains(input.packageRoot.resolve('pubspec.yaml')),
          );
        },
      );
    });

    test(
      'macOS arm64 and macOS x64 system defaults emit libLiteRt.dylib',
      () async {
        for (final arch in <Architecture>[
          Architecture.arm64,
          Architecture.x64,
        ]) {
          await testCodeBuildHook(
            mainMethod: build_hook.main,
            targetOS: OS.macOS,
            targetArchitecture: arch,
            userDefines: _userDefines(<String, Object?>{'buildMode': 'system'}),
            check: (input, output) {
              expect(output.assets.code, hasLength(1));
              final asset = output.assets.code.single;
              expect(asset.file, isNull);
              expect(
                asset.linkMode,
                equals(DynamicLoadingSystem(Uri.file('libLiteRt.dylib'))),
              );
            },
          );
        }
      },
    );

    test('Windows system default emits libLiteRt.dll with file=null', () async {
      await testCodeBuildHook(
        mainMethod: build_hook.main,
        targetOS: OS.windows,
        targetArchitecture: Architecture.x64,
        userDefines: _userDefines(<String, Object?>{'buildMode': 'system'}),
        check: (input, output) {
          expect(output.assets.code, hasLength(1));
          final asset = output.assets.code.single;
          expect(asset.file, isNull);
          expect(
            asset.linkMode,
            equals(DynamicLoadingSystem(Uri.file('libLiteRt.dll'))),
          );
        },
      );
    });

    test('Android and iOS system defaults emit platform dylib names', () async {
      await testCodeBuildHook(
        mainMethod: build_hook.main,
        targetOS: OS.android,
        targetArchitecture: Architecture.arm,
        userDefines: _userDefines(<String, Object?>{'buildMode': 'system'}),
        check: (input, output) {
          final asset = output.assets.code.single;
          expect(asset.file, isNull);
          expect(
            asset.linkMode,
            equals(DynamicLoadingSystem(Uri.file('libLiteRt.so'))),
          );
        },
      );

      for (final (arch, sdk) in <(Architecture, IOSSdk)>[
        (Architecture.arm64, IOSSdk.iPhoneOS),
        (Architecture.arm64, IOSSdk.iPhoneSimulator),
        (Architecture.x64, IOSSdk.iPhoneSimulator),
      ]) {
        await testCodeBuildHook(
          mainMethod: build_hook.main,
          targetOS: OS.iOS,
          targetArchitecture: arch,
          targetIOSSdk: sdk,
          userDefines: _userDefines(<String, Object?>{'buildMode': 'system'}),
          check: (input, output) {
            final asset = output.assets.code.single;
            expect(asset.file, isNull);
            expect(
              asset.linkMode,
              equals(DynamicLoadingSystem(Uri.file('libLiteRt.dylib'))),
            );
          },
        );
      }
    });

    test('custom library override applies in system mode', () async {
      await testCodeBuildHook(
        mainMethod: build_hook.main,
        targetOS: OS.linux,
        targetArchitecture: Architecture.x64,
        userDefines: _userDefines(<String, Object?>{
          'buildMode': 'system',
          'library': '/opt/litert/lib/libLiteRt_custom.so',
        }),
        check: (input, output) {
          final asset = output.assets.code.single;
          expect(
            asset.linkMode,
            equals(
              DynamicLoadingSystem(
                Uri.file('/opt/litert/lib/libLiteRt_custom.so'),
              ),
            ),
          );
        },
      );
    });

    test(
      'invalid non-String or empty library throws FormatException',
      () async {
        await expectLater(
          () => testCodeBuildHook(
            mainMethod: build_hook.main,
            targetOS: OS.linux,
            targetArchitecture: Architecture.x64,
            userDefines: _userDefines(<String, Object?>{
              'buildMode': 'system',
              'library': 42,
            }),
            check: (_, _) {},
          ),
          throwsA(isA<FormatException>()),
        );

        await expectLater(
          () => testCodeBuildHook(
            mainMethod: build_hook.main,
            targetOS: OS.linux,
            targetArchitecture: Architecture.x64,
            userDefines: _userDefines(<String, Object?>{
              'buildMode': 'system',
              'library': '   ',
            }),
            check: (_, _) {},
          ),
          throwsA(isA<FormatException>()),
        );
      },
    );
  });

  group('Real hook/build.dart main — local mode', () {
    late Directory tempDir;

    setUp(() async {
      tempDir = await Directory.systemTemp.createTemp('litert_local_test_');
    });

    tearDown(() async {
      if (await tempDir.exists()) {
        await tempDir.delete(recursive: true);
      }
    });

    test(
      'localLibraryPath (relative) copies to canonical name and tracks dependency',
      () async {
        final libDir = await Directory(
          p.join(tempDir.path, 'custom_dir'),
        ).create(recursive: true);
        final srcFile = File(p.join(libDir.path, 'libmy_litert_build.so'));
        final payload = syntheticBinaryPayload(
          LiteRtTarget.linuxX64,
          'explicit-local',
        );
        await srcFile.writeAsBytes(payload);

        await testCodeBuildHook(
          mainMethod: build_hook.main,
          targetOS: OS.linux,
          targetArchitecture: Architecture.x64,
          userDefines: _userDefines(<String, Object?>{
            'buildMode': 'local',
            'localLibraryPath': 'custom_dir/libmy_litert_build.so',
          }, basePath: tempDir.uri),
          check: (input, output) {
            expect(output.assets.code, hasLength(1));
            final asset = output.assets.code.single;
            expect(asset.id, equals('package:litert/$litertAssetName'));
            expect(asset.linkMode, equals(DynamicLoadingBundled()));
            expect(
              p.basename(asset.file!.toFilePath()),
              equals('libLiteRt.so'),
            );
            expect(
              File.fromUri(asset.file!).readAsBytesSync(),
              equals(payload),
            );
            expect(output.dependencies, contains(srcFile.uri));
            expect(
              output.dependencies,
              contains(input.packageRoot.resolve('pubspec.yaml')),
            );
          },
        );
      },
    );

    test(
      'localPath without trailing slash prefers canonical name over artifactPath and falls back to artifactPath',
      () async {
        final bothDir = await Directory(
          p.join(tempDir.path, 'libs_both'),
        ).create(recursive: true);
        final artifactOnlyDir = await Directory(
          p.join(tempDir.path, 'libs_artifact'),
        ).create(recursive: true);

        final canonicalBytes = syntheticBinaryPayload(
          LiteRtTarget.linuxX64,
          'canonical-wins',
        );
        final artifactBytes = syntheticBinaryPayload(
          LiteRtTarget.linuxX64,
          'artifact-fallback',
        );

        await File(
          p.join(bothDir.path, 'libLiteRt.so'),
        ).writeAsBytes(canonicalBytes);
        await Directory(
          p.join(bothDir.path, 'linux_x86_64'),
        ).create(recursive: true);
        await File(
          p.join(bothDir.path, 'linux_x86_64', 'libLiteRt.so'),
        ).writeAsBytes(artifactBytes);

        // Canonical name wins when both exist.
        await testCodeBuildHook(
          mainMethod: build_hook.main,
          targetOS: OS.linux,
          targetArchitecture: Architecture.x64,
          userDefines: _userDefines(<String, Object?>{
            'buildMode': 'local',
            'localPath': 'libs_both',
          }, basePath: tempDir.uri),
          check: (input, output) {
            final asset = output.assets.code.single;
            expect(
              File.fromUri(asset.file!).readAsBytesSync(),
              equals(canonicalBytes),
            );
          },
        );

        // Falls back to GCS artifactPath layout when canonical name is absent.
        await Directory(
          p.join(artifactOnlyDir.path, 'linux_x86_64'),
        ).create(recursive: true);
        await File(
          p.join(artifactOnlyDir.path, 'linux_x86_64', 'libLiteRt.so'),
        ).writeAsBytes(artifactBytes);

        await testCodeBuildHook(
          mainMethod: build_hook.main,
          targetOS: OS.linux,
          targetArchitecture: Architecture.x64,
          userDefines: _userDefines(<String, Object?>{
            'buildMode': 'local',
            'localPath': 'libs_artifact',
          }, basePath: tempDir.uri),
          check: (input, output) {
            final asset = output.assets.code.single;
            expect(
              p.basename(asset.file!.toFilePath()),
              equals('libLiteRt.so'),
            );
            expect(
              File.fromUri(asset.file!).readAsBytesSync(),
              equals(artifactBytes),
            );
          },
        );
      },
    );

    test('macos-x64 and ios-x64-sim work cleanly in local mode', () async {
      final macDir = await Directory(
        p.join(tempDir.path, 'macos_x64'),
      ).create(recursive: true);
      final macPayload = syntheticBinaryPayload(
        LiteRtTarget.macosX64,
        'local-macos-x64',
      );
      await File(
        p.join(macDir.path, 'libLiteRt.dylib'),
      ).writeAsBytes(macPayload);

      await testCodeBuildHook(
        mainMethod: build_hook.main,
        targetOS: OS.macOS,
        targetArchitecture: Architecture.x64,
        userDefines: _userDefines(<String, Object?>{
          'buildMode': 'local',
          'localPath': macDir.path,
        }),
        check: (input, output) {
          final asset = output.assets.code.single;
          expect(asset.linkMode, equals(DynamicLoadingBundled()));
          expect(
            p.basename(asset.file!.toFilePath()),
            equals('libLiteRt.dylib'),
          );
          expect(
            File.fromUri(asset.file!).readAsBytesSync(),
            equals(macPayload),
          );
        },
      );

      final iosSimFile = File(p.join(tempDir.path, 'libLiteRt_sim.dylib'));
      final iosSimPayload = syntheticBinaryPayload(
        LiteRtTarget.iosX64Sim,
        'local-ios-x64-sim',
      );
      await iosSimFile.writeAsBytes(iosSimPayload);

      await testCodeBuildHook(
        mainMethod: build_hook.main,
        targetOS: OS.iOS,
        targetArchitecture: Architecture.x64,
        targetIOSSdk: IOSSdk.iPhoneSimulator,
        userDefines: _userDefines(<String, Object?>{
          'buildMode': 'local',
          'localLibraryPath': iosSimFile.path,
        }),
        check: (input, output) {
          final asset = output.assets.code.single;
          expect(asset.linkMode, equals(DynamicLoadingBundled()));
          expect(
            p.basename(asset.file!.toFilePath()),
            equals('libLiteRt.dylib'),
          );
          expect(
            File.fromUri(asset.file!).readAsBytesSync(),
            equals(iosSimPayload),
          );
        },
      );
    });

    test('local mode copies symlinked shared library cleanly', () async {
      final realFile = File(p.join(tempDir.path, 'libLiteRt.so.2.4.1'));
      final payload = syntheticBinaryPayload(
        LiteRtTarget.linuxX64,
        'symlink-target',
      );
      await realFile.writeAsBytes(payload);

      final linkPath = p.join(tempDir.path, 'libLiteRt.so');
      await Link(linkPath).create(realFile.path);

      await testCodeBuildHook(
        mainMethod: build_hook.main,
        targetOS: OS.linux,
        targetArchitecture: Architecture.x64,
        userDefines: _userDefines(<String, Object?>{
          'buildMode': 'local',
          'localLibraryPath': linkPath,
        }),
        check: (input, output) {
          final asset = output.assets.code.single;
          expect(asset.linkMode, equals(DynamicLoadingBundled()));
          expect(File.fromUri(asset.file!).readAsBytesSync(), equals(payload));
        },
      );
    });

    test(
      'missing local files and missing path options fail explicitly',
      () async {
        await expectLater(
          () => testCodeBuildHook(
            mainMethod: build_hook.main,
            targetOS: OS.linux,
            targetArchitecture: Architecture.x64,
            userDefines: _userDefines(<String, Object?>{'buildMode': 'local'}),
            check: (_, _) {},
          ),
          throwsA(isA<FormatException>()),
        );

        await expectLater(
          () => testCodeBuildHook(
            mainMethod: build_hook.main,
            targetOS: OS.linux,
            targetArchitecture: Architecture.x64,
            userDefines: _userDefines(<String, Object?>{
              'buildMode': 'local',
              'localPath': 'does_not_exist',
            }, basePath: tempDir.uri),
            check: (_, _) {},
          ),
          throwsA(isA<FileSystemException>()),
        );

        await expectLater(
          () => testCodeBuildHook(
            mainMethod: build_hook.main,
            targetOS: OS.linux,
            targetArchitecture: Architecture.x64,
            userDefines: _userDefines(<String, Object?>{
              'buildMode': 'local',
              'localLibraryPath': 'missing.so',
            }, basePath: tempDir.uri),
            check: (_, _) {},
          ),
          throwsA(isA<FileSystemException>()),
        );
      },
    );
  });

  group('Real hook/build.dart main — fail-closed, errors, and edge cases', () {
    test(
      'omitted buildMode defaults to fetch, ignores injected hash defines, and fails closed',
      () async {
        final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
        addTearDown(() => server.close(force: true));

        final requestedPaths = <String>[];
        final untrustedBytes = syntheticBinaryPayload(
          LiteRtTarget.linuxX64,
          'untrusted',
        );
        final untrustedHash = sha256.convert(untrustedBytes).toString();

        server.listen((request) async {
          requestedPaths.add(request.uri.path);
          request.response
            ..statusCode = HttpStatus.ok
            ..add(untrustedBytes);
          await request.response.close();
        });

        // 1. Test against pinned override: hash mismatch rejects untrusted
        // bytes even when user-defines try to inject matching hash keys.
        const testVersion = '2.4.1-test';
        // Without `accelerator`, the hook fetches the accelerated library.
        const artifactPath = 'libLiteRt-accelerated-linux-x64.so';
        await expectLater(
          () => testCodeBuildHook(
            mainMethod: (args) => build_hook.runLiteRtBuildHook(
              args,
              fileHashesOverride: <String, String>{artifactPath: '0' * 64},
              versionOverride: testVersion,
            ),
            targetOS: OS.linux,
            targetArchitecture: Architecture.x64,
            userDefines: _userDefines(<String, Object?>{
              'releaseBaseUrl': 'http://127.0.0.1:${server.port}',
              'fileHashes': <String, String>{artifactPath: untrustedHash},
              'sha256': untrustedHash,
            }),
            check: (_, _) {},
          ),
          throwsA(isA<ArtifactHashMismatchException>()),
        );
        expect(requestedPaths, equals(<String>['/$testVersion/$artifactPath']));

        // 2. Test real build_hook.main directly against pinned hashes.dart.
        await expectLater(
          () => testCodeBuildHook(
            mainMethod: build_hook.main,
            targetOS: OS.linux,
            targetArchitecture: Architecture.x64,
            userDefines: _userDefines(<String, Object?>{
              'releaseBaseUrl': 'http://127.0.0.1:${server.port}',
              'fileHashes': <String, String>{artifactPath: untrustedHash},
              'sha256': untrustedHash,
            }),
            check: (_, _) {},
          ),
          throwsA(isA<ArtifactHashMismatchException>()),
        );
      },
    );

    test('missing hash in manifest throws StateError', () async {
      await expectLater(
        () => testCodeBuildHook(
          mainMethod: (args) => build_hook.runLiteRtBuildHook(
            args,
            fileHashesOverride: const <String, String>{},
            versionOverride: '2.4.1-test',
          ),
          targetOS: OS.linux,
          targetArchitecture: Architecture.x64,
          userDefines: _userDefines(<String, Object?>{'buildMode': 'fetch'}),
          check: (_, _) {},
        ),
        throwsA(isA<StateError>()),
      );
    });

    test(
      'invalid buildMode, URL, and path types throw FormatException',
      () async {
        await expectLater(
          () => testCodeBuildHook(
            mainMethod: build_hook.main,
            targetOS: OS.linux,
            targetArchitecture: Architecture.x64,
            userDefines: _userDefines(<String, Object?>{'buildMode': 'bogus'}),
            check: (_, _) {},
          ),
          throwsA(
            isA<FormatException>().having(
              (e) => e.message,
              'message',
              allOf(
                contains('Unsupported buildMode'),
                contains('user_defines'),
              ),
            ),
          ),
        );

        for (final badDefines in <Map<String, Object?>>[
          <String, Object?>{'buildMode': 123},
          <String, Object?>{
            'buildMode': 'fetch',
            'releaseBaseUrl': 'ftp://example.com/binaries',
          },
          <String, Object?>{'buildMode': 'fetch', 'releaseBaseUrl': 99},
          <String, Object?>{'buildMode': 'local', 'localPath': 42},
          <String, Object?>{'buildMode': 'local', 'localPath': '   '},
          <String, Object?>{'buildMode': 'local', 'localLibraryPath': true},
          <String, Object?>{'buildMode': 'local', 'localLibraryPath': ''},
          <String, Object?>{'accelerator': 'npu'},
          <String, Object?>{'accelerator': true},
        ]) {
          await expectLater(
            () => testCodeBuildHook(
              mainMethod: build_hook.main,
              targetOS: OS.linux,
              targetArchitecture: Architecture.x64,
              userDefines: _userDefines(badDefines),
              check: (_, _) {},
            ),
            throwsA(isA<FormatException>()),
            reason: 'Should reject defines $badDefines',
          );
        }
      },
    );

    test('unsupported accelerator names the accepted values', () async {
      // The default has no value of its own, it is selected by leaving
      // `accelerator` out.
      for (final value in <String>['npu', 'accelerated', '']) {
        await expectLater(
          () => testCodeBuildHook(
            mainMethod: build_hook.main,
            targetOS: OS.linux,
            targetArchitecture: Architecture.x64,
            userDefines: _userDefines(<String, Object?>{'accelerator': value}),
            check: (_, _) {},
          ),
          throwsA(
            isA<FormatException>().having(
              (e) => e.message,
              'message',
              allOf(
                contains('Unsupported accelerator "$value"'),
                contains('Expected one of: cpu, gpu, or leave it out'),
                contains('user_defines'),
              ),
            ),
          ),
          reason: 'Should reject accelerator "$value"',
        );
      }
    });

    test('LinkModePreference.static throws UnsupportedError', () async {
      await expectLater(
        () => testCodeBuildHook(
          mainMethod: build_hook.main,
          targetOS: OS.linux,
          targetArchitecture: Architecture.x64,
          linkModePreference: LinkModePreference.static,
          userDefines: _userDefines(<String, Object?>{'buildMode': 'system'}),
          check: (_, _) {},
        ),
        throwsA(isA<UnsupportedError>()),
      );
    });

    test('unsupported targets throw UnsupportedError', () async {
      final unsupportedCases = <(OS, Architecture, IOSSdk)>[
        (OS.fuchsia, Architecture.x64, IOSSdk.iPhoneOS),
        (OS.linux, Architecture.ia32, IOSSdk.iPhoneOS),
        (OS.iOS, Architecture.x64, IOSSdk.iPhoneOS),
      ];

      for (final (os, arch, iosSdk) in unsupportedCases) {
        await expectLater(
          () => testCodeBuildHook(
            mainMethod: build_hook.main,
            targetOS: os,
            targetArchitecture: arch,
            targetIOSSdk: iosSdk,
            userDefines: _userDefines(<String, Object?>{'buildMode': 'system'}),
            check: (_, _) {},
          ),
          throwsA(isA<UnsupportedError>()),
          reason: 'Expected UnsupportedError for ($os, $arch, $iosSdk)',
        );
      }
    });

    test('buildCodeAssets == false returns cleanly with 0 assets', () async {
      await testBuildHook(
        mainMethod: build_hook.main,
        extensions: const <ProtocolExtension>[],
        check: (input, output) {
          expect(input.config.buildCodeAssets, isFalse);
          expect(output.assets.encodedAssets, isEmpty);
        },
      );
    });
  });

  group('End-to-end fetch mode across all 13 prebuilt targets & redirects', () {
    const testVersion = '2.4.1-test';
    late HttpServer server;
    late Map<String, Uint8List> payloads;
    late Map<String, String> testHashes;
    late List<String> requestedPaths;

    setUp(() async {
      payloads = <String, Uint8List>{};
      testHashes = <String, String>{};
      requestedPaths = <String>[];

      for (final target in prebuiltLiteRtTargets) {
        for (final artifactPath in target.artifactPaths) {
          final bytes = syntheticBinaryPayload(target, artifactPath);
          payloads[artifactPath] = bytes;
          testHashes[artifactPath] = sha256.convert(bytes).toString();
        }
      }

      server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
      server.listen((request) async {
        final reqPath = request.uri.path;
        requestedPaths.add(reqPath);

        if (reqPath.startsWith('/redirect/$testVersion/')) {
          final artifact = reqPath.substring('/redirect/$testVersion/'.length);
          request.response
            ..statusCode = HttpStatus.found
            ..headers.set(HttpHeaders.locationHeader, '/cdn/$artifact');
          await request.response.close();
          return;
        }

        String? artifact;
        if (reqPath.startsWith('/$testVersion/')) {
          artifact = reqPath.substring('/$testVersion/'.length);
        } else if (reqPath.startsWith('/cdn/')) {
          artifact = reqPath.substring('/cdn/'.length);
        }

        final bytes = artifact == null ? null : payloads[artifact];
        if (bytes == null) {
          request.response.statusCode = HttpStatus.notFound;
          await request.response.close();
          return;
        }

        request.response
          ..statusCode = HttpStatus.ok
          ..add(bytes);
        await request.response.close();
      });
    });

    tearDown(() async {
      await server.close(force: true);
    });

    // Without `accelerator`, the hook fetches the libLiteRt with GPU and NPU
    // support, without the accelerator, and the CPU-only one for the targets
    // which have none.
    for (final target in prebuiltLiteRtTargets) {
      test('fetch + verify succeeds for ${target.targetKey}', () async {
        requestedPaths.clear();
        final artifactPath =
            target.acceleratedArtifactPath ?? target.artifactPath;
        final cacheKey = target.hasGpuAccelerator
            ? '${target.targetKey}-accelerated'
            : target.targetKey;
        await testCodeBuildHook(
          mainMethod: (args) => build_hook.runLiteRtBuildHook(
            args,
            fileHashesOverride: testHashes,
            versionOverride: testVersion,
          ),
          targetOS: target.os,
          targetArchitecture: target.architecture,
          targetIOSSdk: target.iosSdk ?? IOSSdk.iPhoneOS,
          userDefines: _userDefines(<String, Object?>{
            'buildMode': 'fetch',
            'releaseBaseUrl': 'http://127.0.0.1:${server.port}',
          }),
          check: (input, output) {
            expect(
              requestedPaths,
              equals(<String>['/$testVersion/$artifactPath']),
            );

            expect(output.assets.code, hasLength(1));
            final asset = output.assets.code.single;
            expect(asset.id, equals('package:litert/$litertAssetName'));
            expect(asset.linkMode, equals(DynamicLoadingBundled()));
            expect(
              p.basename(asset.file!.toFilePath()),
              equals(target.canonicalName),
            );
            expect(
              p.dirname(asset.file!.toFilePath()),
              endsWith(p.join('litert-$testVersion', cacheKey)),
            );
            expect(
              File.fromUri(asset.file!).readAsBytesSync(),
              equals(payloads[artifactPath]),
            );
          },
        );
      });
    }

    for (final target in prebuiltLiteRtTargets) {
      test('accelerator: gpu fetches the GPU libraries for '
          '${target.targetKey}', () async {
        requestedPaths.clear();
        await testCodeBuildHook(
          mainMethod: (args) => build_hook.runLiteRtBuildHook(
            args,
            fileHashesOverride: testHashes,
            versionOverride: testVersion,
          ),
          targetOS: target.os,
          targetArchitecture: target.architecture,
          targetIOSSdk: target.iosSdk ?? IOSSdk.iPhoneOS,
          userDefines: _userDefines(<String, Object?>{
            'accelerator': 'gpu',
            'releaseBaseUrl': 'http://127.0.0.1:${server.port}',
          }),
          check: (input, output) {
            if (!target.hasGpuAccelerator) {
              // Falls back to the CPU-only library.
              expect(
                requestedPaths,
                equals(<String>['/$testVersion/${target.artifactPath}']),
              );
              expect(output.assets.code, hasLength(1));
              expect(
                File.fromUri(output.assets.code.single.file!).readAsBytesSync(),
                equals(payloads[target.artifactPath]),
              );
              return;
            }

            expect(
              requestedPaths,
              equals(<String>[
                '/$testVersion/${target.acceleratedArtifactPath}',
                '/$testVersion/${target.gpuAcceleratorArtifactPath}',
              ]),
            );
            expect(output.assets.code, hasLength(2));
            final [litert, accelerator] = output.assets.code;
            expect(litert.id, equals('package:litert/$litertAssetName'));
            expect(
              accelerator.id,
              equals('package:litert/$gpuAcceleratorAssetName'),
            );
            for (final asset in output.assets.code) {
              expect(asset.linkMode, equals(DynamicLoadingBundled()));
            }
            expect(
              p.basename(litert.file!.toFilePath()),
              equals(target.canonicalName),
            );
            expect(
              p.basename(accelerator.file!.toFilePath()),
              equals(target.gpuAcceleratorName),
            );
            // libLiteRt looks for the accelerator in its own directory, and
            // the other variants of libLiteRt have directories of their own.
            expect(
              p.dirname(litert.file!.toFilePath()),
              equals(p.dirname(accelerator.file!.toFilePath())),
            );
            expect(
              p.dirname(litert.file!.toFilePath()),
              endsWith(
                p.join('litert-$testVersion', '${target.targetKey}-gpu'),
              ),
            );
            expect(
              File.fromUri(litert.file!).readAsBytesSync(),
              equals(payloads[target.acceleratedArtifactPath]),
            );
            expect(
              File.fromUri(accelerator.file!).readAsBytesSync(),
              equals(payloads[target.gpuAcceleratorArtifactPath]),
            );
          },
        );
      });
    }

    for (final target in prebuiltLiteRtTargets) {
      test('accelerator: cpu fetches the CPU-only library for '
          '${target.targetKey}', () async {
        requestedPaths.clear();
        await testCodeBuildHook(
          mainMethod: (args) => build_hook.runLiteRtBuildHook(
            args,
            fileHashesOverride: testHashes,
            versionOverride: testVersion,
          ),
          targetOS: target.os,
          targetArchitecture: target.architecture,
          targetIOSSdk: target.iosSdk ?? IOSSdk.iPhoneOS,
          userDefines: _userDefines(<String, Object?>{
            'accelerator': 'cpu',
            'releaseBaseUrl': 'http://127.0.0.1:${server.port}',
          }),
          check: (input, output) {
            expect(
              requestedPaths,
              equals(<String>['/$testVersion/${target.artifactPath}']),
            );
            expect(output.assets.code, hasLength(1));
            final asset = output.assets.code.single;
            expect(asset.id, equals('package:litert/$litertAssetName'));
            expect(
              p.dirname(asset.file!.toFilePath()),
              endsWith(p.join('litert-$testVersion', target.targetKey)),
            );
            expect(
              File.fromUri(asset.file!).readAsBytesSync(),
              equals(payloads[target.artifactPath]),
            );
          },
        );
      });
    }

    // Runs the hook for [target] with the given `accelerator` in
    // [workspaceDir], with the cache which the runs of a project share.
    Future<List<CodeAsset>> fetchWithSharedCache(
      Directory workspaceDir,
      LiteRtTarget target,
      String? accelerator,
    ) async {
      final output = await _invokeHookWithSharedDir(
        workspaceDir: workspaceDir,
        outputDirectoryShared: workspaceDir.uri.resolve('shared/'),
        target: target,
        userDefines: _userDefines(<String, Object?>{
          'accelerator': ?accelerator,
          'releaseBaseUrl': 'http://127.0.0.1:${server.port}',
        }),
        fileHashesOverride: testHashes,
        versionOverride: testVersion,
        runId: 'run-${accelerator ?? 'default'}',
      );
      return output.assets.code;
    }

    List<String> siblings(CodeAsset asset) => <String>[
      for (final entity in File.fromUri(asset.file!).parent.listSync())
        p.basename(entity.path),
    ]..sort();

    test('only accelerator: gpu has the accelerator next to libLiteRt, also '
        'after fetching it', () async {
      const target = LiteRtTarget.linuxX64;
      final workspaceDir = await Directory.systemTemp.createTemp(
        'litert_variants_test_',
      );
      addTearDown(() => workspaceDir.delete(recursive: true));

      // The accelerated libLiteRt loads the accelerator from its own
      // directory. `accelerator: gpu` runs first, so that a shared directory
      // would leave the accelerator next to the libLiteRt of the others.
      final gpu = await fetchWithSharedCache(workspaceDir, target, 'gpu');
      final unset = await fetchWithSharedCache(workspaceDir, target, null);
      final cpu = await fetchWithSharedCache(workspaceDir, target, 'cpu');

      expect(gpu, hasLength(2));
      expect(unset, hasLength(1));
      expect(cpu, hasLength(1));
      expect(
        siblings(gpu.first),
        equals(<String>[target.canonicalName, target.gpuAcceleratorName!]),
      );
      expect(siblings(unset.single), equals(<String>[target.canonicalName]));
      expect(siblings(cpu.single), equals(<String>[target.canonicalName]));

      expect(
        File.fromUri(unset.single.file!).readAsBytesSync(),
        equals(payloads[target.acceleratedArtifactPath]),
      );
      expect(
        File.fromUri(gpu.first.file!).readAsBytesSync(),
        equals(payloads[target.acceleratedArtifactPath]),
      );
      expect(
        File.fromUri(cpu.single.file!).readAsBytesSync(),
        equals(payloads[target.artifactPath]),
      );
      expect(
        requestedPaths,
        equals(<String>[
          '/$testVersion/${target.acceleratedArtifactPath}',
          '/$testVersion/${target.gpuAcceleratorArtifactPath}',
          '/$testVersion/${target.acceleratedArtifactPath}',
          '/$testVersion/${target.artifactPath}',
        ]),
      );
    });

    test('targets without an accelerated library get the CPU-only library '
        'with every accelerator', () async {
      final targets = <LiteRtTarget>[
        for (final target in prebuiltLiteRtTargets)
          if (target.acceleratedArtifactPath == null) target,
      ];
      expect(
        targets,
        equals(<LiteRtTarget>[
          LiteRtTarget.macosX64,
          LiteRtTarget.windowsArm64,
          LiteRtTarget.androidRiscv64,
          LiteRtTarget.iosX64Sim,
        ]),
      );

      for (final target in targets) {
        requestedPaths.clear();
        final workspaceDir = await Directory.systemTemp.createTemp(
          'litert_variants_test_',
        );
        addTearDown(() => workspaceDir.delete(recursive: true));

        final files = <Uri>{};
        for (final accelerator in <String?>[null, 'gpu', 'cpu']) {
          final assets = await fetchWithSharedCache(
            workspaceDir,
            target,
            accelerator,
          );
          expect(assets, hasLength(1), reason: '$target with $accelerator');
          expect(
            File.fromUri(assets.single.file!).readAsBytesSync(),
            equals(payloads[target.artifactPath]),
            reason: '$target with $accelerator',
          );
          files.add(assets.single.file!);
        }
        // One file, downloaded once.
        expect(files, hasLength(1), reason: '$target');
        expect(
          requestedPaths,
          equals(<String>['/$testVersion/${target.artifactPath}']),
        );
      }
    });

    test('follows HTTP 302 redirects and verifies SHA-256', () async {
      requestedPaths.clear();
      await testCodeBuildHook(
        mainMethod: (args) => build_hook.runLiteRtBuildHook(
          args,
          fileHashesOverride: testHashes,
          versionOverride: testVersion,
        ),
        targetOS: OS.linux,
        targetArchitecture: Architecture.x64,
        userDefines: _userDefines(<String, Object?>{
          'releaseBaseUrl': 'http://127.0.0.1:${server.port}/redirect',
        }),
        check: (input, output) {
          expect(
            requestedPaths,
            equals(<String>[
              '/redirect/$testVersion/libLiteRt-accelerated-linux-x64.so',
              '/cdn/libLiteRt-accelerated-linux-x64.so',
            ]),
          );
          expect(output.assets.code, hasLength(1));
        },
      );
    });
  });

  group('ArtifactFetcher retries, cache reuse, corruption & timeouts', () {
    const testVersion = '2.4.1-cache';
    late Directory tempDir;

    setUp(() async {
      tempDir = await Directory.systemTemp.createTemp('litert_cache_test_');
    });

    tearDown(() async {
      if (await tempDir.exists()) {
        await tempDir.delete(recursive: true);
      }
    });

    test('SHA-256 mismatch throws and leaves 0 files in cache dir', () async {
      final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
      addTearDown(() => server.close(force: true));

      server.listen((request) async {
        request.response
          ..statusCode = HttpStatus.ok
          ..add(utf8.encode('tampered-artifact-bytes'));
        await request.response.close();
      });

      final sharedDir = await Directory(
        p.join(tempDir.path, 'shared_mismatch'),
      ).create(recursive: true);

      final fetcher = ArtifactFetcher(
        initialRetryDelay: const Duration(milliseconds: 5),
      );
      await expectLater(
        () => fetcher.fetchVerified(
          outputDirectoryShared: sharedDir.uri,
          version: testVersion,
          targetKey: 'linux-x64',
          artifactPath: 'linux_x86_64/libLiteRt.so',
          canonicalFileName: 'libLiteRt.so',
          downloadUri: Uri.parse(
            'http://127.0.0.1:${server.port}/$testVersion/linux_x86_64/libLiteRt.so',
          ),
          expectedSha256: 'a' * 64,
        ),
        throwsA(isA<ArtifactHashMismatchException>()),
      );

      final remainingFiles = sharedDir
          .listSync(recursive: true)
          .whereType<File>()
          .toList();
      expect(remainingFiles, isEmpty);
    });

    test('HTTP 404 fails immediately without retry and leaves 0 files', () async {
      var requestCount = 0;
      final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
      addTearDown(() => server.close(force: true));

      server.listen((request) async {
        requestCount++;
        request.response.statusCode = HttpStatus.notFound;
        await request.response.close();
      });

      final sharedDir = await Directory(
        p.join(tempDir.path, 'shared_404'),
      ).create(recursive: true);

      final fetcher = ArtifactFetcher(
        maxAttempts: 3,
        initialRetryDelay: const Duration(milliseconds: 5),
      );
      await expectLater(
        () => fetcher.fetchVerified(
          outputDirectoryShared: sharedDir.uri,
          version: testVersion,
          targetKey: 'linux-x64',
          artifactPath: 'linux_x86_64/libLiteRt.so',
          canonicalFileName: 'libLiteRt.so',
          downloadUri: Uri.parse(
            'http://127.0.0.1:${server.port}/$testVersion/linux_x86_64/libLiteRt.so',
          ),
          expectedSha256: 'b' * 64,
        ),
        throwsA(
          isA<ArtifactDownloadException>().having(
            (e) => e.statusCode,
            'statusCode',
            equals(HttpStatus.notFound),
          ),
        ),
      );

      expect(requestCount, equals(1));
      expect(sharedDir.listSync(recursive: true).whereType<File>(), isEmpty);
    });

    test(
      'HTTP 503 retries with backoff and succeeds when server recovers',
      () async {
        final goodBytes = syntheticBinaryPayload(
          LiteRtTarget.linuxX64,
          'retry-ok',
        );
        final goodHash = sha256.convert(goodBytes).toString();
        var requestCount = 0;

        final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
        addTearDown(() => server.close(force: true));

        server.listen((request) async {
          requestCount++;
          if (requestCount < 3) {
            request.response.statusCode = HttpStatus.serviceUnavailable;
          } else {
            request.response
              ..statusCode = HttpStatus.ok
              ..add(goodBytes);
          }
          await request.response.close();
        });

        final sharedDir = await Directory(
          p.join(tempDir.path, 'shared_retry_ok'),
        ).create(recursive: true);

        final fetcher = ArtifactFetcher(
          maxAttempts: 3,
          initialRetryDelay: const Duration(milliseconds: 5),
        );
        final cachedUri = await fetcher.fetchVerified(
          outputDirectoryShared: sharedDir.uri,
          version: testVersion,
          targetKey: 'linux-x64',
          artifactPath: 'linux_x86_64/libLiteRt.so',
          canonicalFileName: 'libLiteRt.so',
          downloadUri: Uri.parse(
            'http://127.0.0.1:${server.port}/$testVersion/linux_x86_64/libLiteRt.so',
          ),
          expectedSha256: goodHash,
        );

        expect(requestCount, equals(3));
        expect(File.fromUri(cachedUri).readAsBytesSync(), equals(goodBytes));
      },
    );

    test(
      'persistent HTTP 503 exhausts retries and throws ArtifactDownloadException',
      () async {
        var requestCount = 0;
        final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
        addTearDown(() => server.close(force: true));

        server.listen((request) async {
          requestCount++;
          request.response.statusCode = HttpStatus.serviceUnavailable;
          await request.response.close();
        });

        final sharedDir = await Directory(
          p.join(tempDir.path, 'shared_retry_fail'),
        ).create(recursive: true);

        final fetcher = ArtifactFetcher(
          maxAttempts: 3,
          initialRetryDelay: const Duration(milliseconds: 5),
        );
        await expectLater(
          () => fetcher.fetchVerified(
            outputDirectoryShared: sharedDir.uri,
            version: testVersion,
            targetKey: 'linux-x64',
            artifactPath: 'linux_x86_64/libLiteRt.so',
            canonicalFileName: 'libLiteRt.so',
            downloadUri: Uri.parse(
              'http://127.0.0.1:${server.port}/$testVersion/linux_x86_64/libLiteRt.so',
            ),
            expectedSha256: 'c' * 64,
          ),
          throwsA(
            isA<ArtifactDownloadException>().having(
              (e) => e.statusCode,
              'statusCode',
              equals(HttpStatus.serviceUnavailable),
            ),
          ),
        );

        expect(requestCount, equals(3));
        expect(sharedDir.listSync(recursive: true).whereType<File>(), isEmpty);
      },
    );

    test(
      'ArtifactFetcher reuses verified cache (0 HTTP) and heals or deletes corrupt cache',
      () async {
        final goodBytes = syntheticBinaryPayload(LiteRtTarget.linuxX64, 'good');
        final goodHash = sha256.convert(goodBytes).toString();
        var serveMode = 'good';
        var requestCount = 0;

        final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
        addTearDown(() => server.close(force: true));

        server.listen((request) async {
          requestCount++;
          if (serveMode == '404') {
            request.response.statusCode = HttpStatus.notFound;
          } else if (serveMode == 'bad-hash') {
            request.response
              ..statusCode = HttpStatus.ok
              ..add(utf8.encode('remote-tampered-bytes'));
          } else {
            request.response
              ..statusCode = HttpStatus.ok
              ..add(goodBytes);
          }
          await request.response.close();
        });

        final sharedDir = await Directory(
          p.join(tempDir.path, 'shared_unit'),
        ).create(recursive: true);
        final fetcher = ArtifactFetcher(
          initialRetryDelay: const Duration(milliseconds: 5),
        );
        final downloadUri = Uri.parse(
          'http://127.0.0.1:${server.port}/$testVersion/linux_x86_64/libLiteRt.so',
        );

        // 1. Cold fetch downloads once.
        final cachedUri = await fetcher.fetchVerified(
          outputDirectoryShared: sharedDir.uri,
          version: testVersion,
          targetKey: 'linux-x64',
          artifactPath: 'linux_x86_64/libLiteRt.so',
          canonicalFileName: 'libLiteRt.so',
          downloadUri: downloadUri,
          expectedSha256: goodHash,
        );
        expect(requestCount, equals(1));
        expect(File.fromUri(cachedUri).readAsBytesSync(), equals(goodBytes));

        // 2. Warm cache hit makes 0 HTTP requests.
        final secondUri = await fetcher.fetchVerified(
          outputDirectoryShared: sharedDir.uri,
          version: testVersion,
          targetKey: 'linux-x64',
          artifactPath: 'linux_x86_64/libLiteRt.so',
          canonicalFileName: 'libLiteRt.so',
          downloadUri: downloadUri,
          expectedSha256: goodHash,
        );
        expect(secondUri, equals(cachedUri));
        expect(requestCount, equals(1));

        // 3. Corrupt cache with healthy server: re-fetches and heals.
        await File.fromUri(cachedUri).writeAsBytes(utf8.encode('corrupted!'));
        final healedUri = await fetcher.fetchVerified(
          outputDirectoryShared: sharedDir.uri,
          version: testVersion,
          targetKey: 'linux-x64',
          artifactPath: 'linux_x86_64/libLiteRt.so',
          canonicalFileName: 'libLiteRt.so',
          downloadUri: downloadUri,
          expectedSha256: goodHash,
        );
        expect(healedUri, equals(cachedUri));
        expect(requestCount, equals(2));
        expect(File.fromUri(healedUri).readAsBytesSync(), equals(goodBytes));

        // 4. Corrupt cache with 404 server: deletes corrupt file AND throws.
        await File.fromUri(cachedUri).writeAsBytes(utf8.encode('poisoned!'));
        serveMode = '404';
        await expectLater(
          () => fetcher.fetchVerified(
            outputDirectoryShared: sharedDir.uri,
            version: testVersion,
            targetKey: 'linux-x64',
            artifactPath: 'linux_x86_64/libLiteRt.so',
            canonicalFileName: 'libLiteRt.so',
            downloadUri: downloadUri,
            expectedSha256: goodHash,
          ),
          throwsA(isA<ArtifactDownloadException>()),
        );
        expect(File.fromUri(cachedUri).existsSync(), isFalse);

        // 5. Corrupt cache with bad-hash server: deletes corrupt file AND
        // throws ArtifactHashMismatchException, leaving 0 files on disk.
        await File.fromUri(cachedUri).writeAsBytes(utf8.encode('poisoned-2!'));
        serveMode = 'bad-hash';
        await expectLater(
          () => fetcher.fetchVerified(
            outputDirectoryShared: sharedDir.uri,
            version: testVersion,
            targetKey: 'linux-x64',
            artifactPath: 'linux_x86_64/libLiteRt.so',
            canonicalFileName: 'libLiteRt.so',
            downloadUri: downloadUri,
            expectedSha256: goodHash,
          ),
          throwsA(isA<ArtifactHashMismatchException>()),
        );
        expect(sharedDir.listSync(recursive: true).whereType<File>(), isEmpty);
      },
    );

    test(
      'end-to-end 3-invocation hook run shares cache (0 GETs on run 2) and recovers corrupt cache',
      () async {
        const target = LiteRtTarget.linuxX64;
        final artifactPath = target.acceleratedArtifactPath!;
        final libBytes = syntheticBinaryPayload(target, 'e2e-litert');
        final hashes = <String, String>{
          artifactPath: sha256.convert(libBytes).toString(),
        };

        final requestedPaths = <String>[];
        final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
        addTearDown(() => server.close(force: true));

        server.listen((request) async {
          requestedPaths.add(request.uri.path);
          if (request.uri.path == '/$testVersion/$artifactPath') {
            request.response
              ..statusCode = HttpStatus.ok
              ..add(libBytes);
          } else {
            request.response.statusCode = HttpStatus.notFound;
          }
          await request.response.close();
        });

        final sharedDir = await Directory(
          p.join(tempDir.path, 'shared_e2e'),
        ).create(recursive: true);
        final defines = _userDefines(<String, Object?>{
          'buildMode': 'fetch',
          'releaseBaseUrl': 'http://127.0.0.1:${server.port}',
        });

        // Invocation 1: downloads once.
        final out1 = await _invokeHookWithSharedDir(
          workspaceDir: tempDir,
          outputDirectoryShared: sharedDir.uri,
          target: target,
          userDefines: defines,
          fileHashesOverride: hashes,
          versionOverride: testVersion,
          runId: 'run1',
        );
        expect(requestedPaths, hasLength(1));
        expect(out1.assets.code, hasLength(1));

        // Invocation 2: warm cache hit (0 additional GETs).
        final out2 = await _invokeHookWithSharedDir(
          workspaceDir: tempDir,
          outputDirectoryShared: sharedDir.uri,
          target: target,
          userDefines: defines,
          fileHashesOverride: hashes,
          versionOverride: testVersion,
          runId: 'run2',
        );
        expect(requestedPaths, hasLength(1));
        expect(out2.assets.code, hasLength(1));

        // Invocation 3: corrupt cache -> re-fetches and heals (+1 GET).
        final cachedAsset = out2.assets.code.single;
        await File.fromUri(
          cachedAsset.file!,
        ).writeAsBytes(utf8.encode('tampered-in-cache'));

        final out3 = await _invokeHookWithSharedDir(
          workspaceDir: tempDir,
          outputDirectoryShared: sharedDir.uri,
          target: target,
          userDefines: defines,
          fileHashesOverride: hashes,
          versionOverride: testVersion,
          runId: 'run3',
        );
        expect(requestedPaths, hasLength(2));
        expect(requestedPaths.last, endsWith('/$artifactPath'));
        expect(
          File.fromUri(out3.assets.code.single.file!).readAsBytesSync(),
          equals(libBytes),
        );
      },
    );

    test(
      'stalled HTTP 404 body respects requestTimeout and concurrent corrupt-cache self-heals',
      () async {
        // 1. Stalled HTTP 404 body does not hang past requestTimeout.
        final socketServer = await ServerSocket.bind(
          InternetAddress.loopbackIPv4,
          0,
        );
        addTearDown(socketServer.close);
        socketServer.listen((client) {
          client.write(
            'HTTP/1.1 404 Not Found\r\nContent-Length: 1024\r\n\r\nhello',
          );
        });

        final sharedDir = await Directory(
          p.join(tempDir.path, 'stalled_404'),
        ).create(recursive: true);
        final fastFetcher = ArtifactFetcher(
          maxAttempts: 1,
          requestTimeout: const Duration(milliseconds: 150),
        );
        await expectLater(
          fastFetcher
              .fetchVerified(
                outputDirectoryShared: sharedDir.uri,
                version: '2.4.1',
                targetKey: 'linux-x64',
                artifactPath: 'linux_x86_64/libLiteRt.so',
                canonicalFileName: 'libLiteRt.so',
                downloadUri: Uri.parse(
                  'http://127.0.0.1:${socketServer.port}/2.4.1/linux_x86_64/libLiteRt.so',
                ),
                expectedSha256: 'a' * 64,
              )
              .timeout(const Duration(seconds: 2)),
          throwsA(isA<ArtifactDownloadException>()),
        );

        // 2. Concurrent corrupt-cache self-heal recovers without
        // PathNotFoundException.
        final goodBytes = syntheticBinaryPayload(LiteRtTarget.linuxX64, 'conc');
        final goodHash = sha256.convert(goodBytes).toString();
        final httpServer = await HttpServer.bind(
          InternetAddress.loopbackIPv4,
          0,
        );
        addTearDown(() => httpServer.close(force: true));
        httpServer.listen((req) async {
          req.response
            ..statusCode = HttpStatus.ok
            ..add(goodBytes);
          await req.response.close();
        });

        final concShared = await Directory(
          p.join(tempDir.path, 'conc_shared'),
        ).create(recursive: true);
        final fetcher = ArtifactFetcher();
        final cacheUri = fetcher.cacheFileUri(
          outputDirectoryShared: concShared.uri,
          version: '2.4.1',
          targetKey: 'linux-x64',
          canonicalFileName: 'libLiteRt.so',
        );
        await File.fromUri(cacheUri).parent.create(recursive: true);
        await File.fromUri(cacheUri).writeAsBytes(utf8.encode('corrupt'));

        final uris = await Future.wait(<Future<Uri>>[
          for (var i = 0; i < 6; i++)
            fetcher.fetchVerified(
              outputDirectoryShared: concShared.uri,
              version: '2.4.1',
              targetKey: 'linux-x64',
              artifactPath: 'linux_x86_64/libLiteRt.so',
              canonicalFileName: 'libLiteRt.so',
              downloadUri: Uri.parse(
                'http://127.0.0.1:${httpServer.port}/2.4.1/linux_x86_64/libLiteRt.so',
              ),
              expectedSha256: goodHash,
            ),
        ]);
        expect(uris, hasLength(6));
        expect(File.fromUri(cacheUri).readAsBytesSync(), equals(goodBytes));
      },
    );
  });

  group('tool/regenerate_hashes.dart CLI', () {
    late Directory tempDir;

    setUp(() async {
      tempDir = await Directory.systemTemp.createTemp('litert_regen_test_');
    });

    tearDown(() async {
      if (await tempDir.exists()) {
        await tempDir.delete(recursive: true);
      }
    });

    test(
      '--dir and --base-url emit identical valid hashes.dart; incomplete dir fails unless --allow-partial',
      () async {
        final artifactDir = await Directory(
          p.join(tempDir.path, 'artifacts'),
        ).create(recursive: true);
        final expectedHashes = <String, String>{};
        final payloadByPath = <String, Uint8List>{};

        for (final target in prebuiltLiteRtTargets) {
          for (final artifactPath in target.artifactPaths) {
            final bytes = syntheticBinaryPayload(target, 'regen-$artifactPath');
            payloadByPath[artifactPath] = bytes;
            expectedHashes[artifactPath] = sha256.convert(bytes).toString();
            final file = File(
              p.joinAll(<String>[artifactDir.path, ...artifactPath.split('/')]),
            );
            await file.parent.create(recursive: true);
            await file.writeAsBytes(bytes);
          }
        }

        // 1. Test --dir mode.
        final dirOutputPath = p.join(tempDir.path, 'hashes_dir.dart');
        final dirResult =
            await Process.run(Platform.resolvedExecutable, <String>[
              'tool/regenerate_hashes.dart',
              '--version',
              '2.4.1-test',
              '--dir',
              artifactDir.path,
              '--output',
              dirOutputPath,
            ]);
        expect(
          dirResult.exitCode,
          equals(0),
          reason: 'stderr: ${dirResult.stderr}',
        );
        final dirGenerated = await File(dirOutputPath).readAsString();
        expect(dirGenerated, contains("const String version = '2.4.1-test';"));
        for (final entry in expectedHashes.entries) {
          expect(dirGenerated, contains("'${entry.key}':"));
          expect(dirGenerated, contains("'${entry.value}',"));
        }

        // Verify generated file passes `dart analyze --fatal-infos`.
        final analyzeResult = await Process.run(
          Platform.resolvedExecutable,
          <String>['analyze', '--fatal-infos', dirOutputPath],
        );
        expect(
          analyzeResult.exitCode,
          equals(0),
          reason:
              'stdout: ${analyzeResult.stdout}\nstderr: ${analyzeResult.stderr}',
        );

        // 2. Test --base-url mode against local HttpServer.
        final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
        addTearDown(() => server.close(force: true));
        server.listen((request) async {
          const prefix = '/2.4.1-test/';
          final reqPath = request.uri.path;
          final artifactPath = reqPath.startsWith(prefix)
              ? reqPath.substring(prefix.length)
              : null;
          final bytes = artifactPath == null
              ? null
              : payloadByPath[artifactPath];
          if (bytes == null) {
            request.response.statusCode = HttpStatus.notFound;
          } else {
            request.response
              ..statusCode = HttpStatus.ok
              ..add(bytes);
          }
          await request.response.close();
        });

        final httpOutputPath = p.join(tempDir.path, 'hashes_http.dart');
        final httpResult =
            await Process.run(Platform.resolvedExecutable, <String>[
              'tool/regenerate_hashes.dart',
              '--version',
              '2.4.1-test',
              '--base-url',
              'http://127.0.0.1:${server.port}',
              '--output',
              httpOutputPath,
            ]);
        expect(
          httpResult.exitCode,
          equals(0),
          reason: 'stderr: ${httpResult.stderr}',
        );
        expect(await File(httpOutputPath).readAsString(), equals(dirGenerated));

        // 3. Test incomplete directory (one file missing) refuses to overwrite.
        await File(
          p.joinAll(<String>[
            artifactDir.path,
            ...allArtifactPaths.last.split('/'),
          ]),
        ).delete();
        final sentinelFile = File(p.join(tempDir.path, 'sentinel_hashes.dart'));
        const sentinelContent = '// DO NOT OVERWRITE\n';
        await sentinelFile.writeAsString(sentinelContent);

        final incompleteResult =
            await Process.run(Platform.resolvedExecutable, <String>[
              'tool/regenerate_hashes.dart',
              '--version',
              '2.4.1-test',
              '--dir',
              artifactDir.path,
              '--output',
              sentinelFile.path,
            ]);
        expect(incompleteResult.exitCode, isNot(equals(0)));
        expect(await sentinelFile.readAsString(), equals(sentinelContent));

        // 4. --allow-partial writes partial manifest.
        final partialOutputPath = p.join(tempDir.path, 'hashes_partial.dart');
        final partialResult =
            await Process.run(Platform.resolvedExecutable, <String>[
              'tool/regenerate_hashes.dart',
              '--version',
              '2.4.1-test',
              '--dir',
              artifactDir.path,
              '--output',
              partialOutputPath,
              '--allow-partial',
            ]);
        expect(
          partialResult.exitCode,
          equals(0),
          reason: 'stderr: ${partialResult.stderr}',
        );
        final partialContent = await File(partialOutputPath).readAsString();
        expect(partialContent, isNot(contains(allArtifactPaths.last)));
        expect(partialContent, contains(allArtifactPaths.first));
      },
    );

    test(
      'CLI rejects invalid flag combinations cleanly with exit code 2',
      () async {
        final badCli1 = await Process.run(Platform.resolvedExecutable, <String>[
          'tool/regenerate_hashes.dart',
          '--dir',
          tempDir.path,
          '--base-url',
          'https://example.com/binaries',
          '--version',
          '2.4.1',
        ]);
        expect(badCli1.exitCode, equals(2));

        final badCli2 = await Process.run(Platform.resolvedExecutable, <String>[
          'tool/regenerate_hashes.dart',
          '--dir',
          tempDir.path,
          '--version',
          '../../evil',
        ]);
        expect(badCli2.exitCode, equals(2));

        final badCli3 = await Process.run(Platform.resolvedExecutable, <String>[
          'tool/regenerate_hashes.dart',
          '--dir',
          tempDir.path,
          '--version',
          '2.4.1',
          '--output',
          tempDir.path,
        ]);
        expect(badCli3.exitCode, equals(2));
      },
    );
  });
}
