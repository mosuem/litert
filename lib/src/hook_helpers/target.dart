// Copyright (c) 2026, Moritz and litert Dart package contributors.
// Licensed under the Apache License, Version 2.0 (see LICENSE).

import 'package:code_assets/code_assets.dart';
import 'package:meta/meta.dart';

/// Relative code asset name for the LiteRT native bindings.
const String litertAssetName = 'src/bindings/litert_bindings.g.dart';

/// Supported native build/distribution target for `package:litert`.
@immutable
final class LiteRtTarget {
  /// Stable target identifier (e.g. `linux-x64`, `ios-arm64-sim`).
  final String targetKey;

  /// Target operating system.
  final OS os;

  /// Target CPU architecture.
  final Architecture architecture;

  /// Target iOS SDK when [os] is [OS.iOS], otherwise `null`.
  final IOSSdk? iosSdk;

  /// Relative artifact path under `<baseUrl>/<version>/` on Google Cloud
  /// Storage (e.g. `linux_x86_64/libLiteRt.so`), or `null` when upstream
  /// LiteRT does not publish a prebuilt binary for this target.
  final String? artifactPath;

  /// Canonical OS-native dynamic library filename for this target.
  final String canonicalName;

  const LiteRtTarget._({
    required this.targetKey,
    required this.os,
    required this.architecture,
    required this.artifactPath,
    required this.canonicalName,
    this.iosSdk,
  });

  /// Whether upstream LiteRT publishes a prebuilt binary for this target.
  bool get hasPrebuilt => artifactPath != null;

  /// Default dynamic library name used in `system` build mode.
  String get defaultSystemLibrary => canonicalName;

  /// Linux x86_64 target.
  static const LiteRtTarget linuxX64 = LiteRtTarget._(
    targetKey: 'linux-x64',
    os: OS.linux,
    architecture: Architecture.x64,
    artifactPath: 'linux_x86_64/libLiteRt.so',
    canonicalName: 'libLiteRt.so',
  );

  /// Linux AArch64 target.
  static const LiteRtTarget linuxArm64 = LiteRtTarget._(
    targetKey: 'linux-arm64',
    os: OS.linux,
    architecture: Architecture.arm64,
    artifactPath: 'linux_arm64/libLiteRt.so',
    canonicalName: 'libLiteRt.so',
  );

  /// macOS Apple Silicon (ARM64) target.
  static const LiteRtTarget macosArm64 = LiteRtTarget._(
    targetKey: 'macos-arm64',
    os: OS.macOS,
    architecture: Architecture.arm64,
    artifactPath: 'macos_arm64/libLiteRt.dylib',
    canonicalName: 'libLiteRt.dylib',
  );

  /// macOS Intel (x64) target (supported in `local` and `system` modes only;
  /// no upstream prebuilt binary is published on GCS).
  static const LiteRtTarget macosX64 = LiteRtTarget._(
    targetKey: 'macos-x64',
    os: OS.macOS,
    architecture: Architecture.x64,
    artifactPath: null,
    canonicalName: 'libLiteRt.dylib',
  );

  /// Windows x64 target.
  static const LiteRtTarget windowsX64 = LiteRtTarget._(
    targetKey: 'windows-x64',
    os: OS.windows,
    architecture: Architecture.x64,
    artifactPath: 'windows_x86_64/libLiteRt.dll',
    canonicalName: 'libLiteRt.dll',
  );

  /// Windows ARM64 target.
  static const LiteRtTarget windowsArm64 = LiteRtTarget._(
    targetKey: 'windows-arm64',
    os: OS.windows,
    architecture: Architecture.arm64,
    artifactPath: 'windows_arm64/libLiteRt.dll',
    canonicalName: 'libLiteRt.dll',
  );

  /// Android ARM64 (arm64-v8a) target.
  static const LiteRtTarget androidArm64 = LiteRtTarget._(
    targetKey: 'android-arm64',
    os: OS.android,
    architecture: Architecture.arm64,
    artifactPath: 'android_arm64/libLiteRt.so',
    canonicalName: 'libLiteRt.so',
  );

  /// Android 32-bit ARM (armeabi-v7a) target.
  static const LiteRtTarget androidArm = LiteRtTarget._(
    targetKey: 'android-arm',
    os: OS.android,
    architecture: Architecture.arm,
    artifactPath: 'android_arm32/libLiteRt.so',
    canonicalName: 'libLiteRt.so',
  );

  /// Android x86_64 target.
  static const LiteRtTarget androidX64 = LiteRtTarget._(
    targetKey: 'android-x64',
    os: OS.android,
    architecture: Architecture.x64,
    artifactPath: 'android_x86_64/libLiteRt.so',
    canonicalName: 'libLiteRt.so',
  );

  /// iOS device ARM64 target.
  static const LiteRtTarget iosArm64 = LiteRtTarget._(
    targetKey: 'ios-arm64',
    os: OS.iOS,
    architecture: Architecture.arm64,
    iosSdk: IOSSdk.iPhoneOS,
    artifactPath: 'ios_arm64/libLiteRt.dylib',
    canonicalName: 'libLiteRt.dylib',
  );

  /// iOS Simulator ARM64 target.
  static const LiteRtTarget iosArm64Sim = LiteRtTarget._(
    targetKey: 'ios-arm64-sim',
    os: OS.iOS,
    architecture: Architecture.arm64,
    iosSdk: IOSSdk.iPhoneSimulator,
    artifactPath: 'ios_sim_arm64/libLiteRt.dylib',
    canonicalName: 'libLiteRt.dylib',
  );

  /// iOS Simulator x64 target (supported in `local` and `system` modes only;
  /// no upstream prebuilt binary is published on GCS).
  static const LiteRtTarget iosX64Sim = LiteRtTarget._(
    targetKey: 'ios-x64-sim',
    os: OS.iOS,
    architecture: Architecture.x64,
    iosSdk: IOSSdk.iPhoneSimulator,
    artifactPath: null,
    canonicalName: 'libLiteRt.dylib',
  );

  /// All 10 targets with upstream prebuilt binaries on Google Cloud Storage.
  static const List<LiteRtTarget> prebuiltTargets = prebuiltLiteRtTargets;

  /// All 12 supported targets (including `macos-x64` and `ios-x64-sim`, which
  /// require `buildMode: local` or `buildMode: system`).
  static const List<LiteRtTarget> allTargets = supportedLiteRtTargets;

  /// All 10 sorted upstream prebuilt artifact paths.
  static final List<String> allArtifactPaths = List<String>.unmodifiable(
    <String>[for (final target in prebuiltLiteRtTargets) target.artifactPath!]
      ..sort(),
  );

  /// Resolves the target descriptor for [code], or returns `null` if
  /// unsupported.
  static LiteRtTarget? tryFromCodeConfig(CodeConfig code) {
    final os = code.targetOS;
    final arch = code.targetArchitecture;

    if (os == OS.iOS) {
      final sdk = code.iOS.targetSdk;
      return switch ((arch, sdk)) {
        (Architecture.arm64, IOSSdk.iPhoneOS) => iosArm64,
        (Architecture.arm64, IOSSdk.iPhoneSimulator) => iosArm64Sim,
        (Architecture.x64, IOSSdk.iPhoneSimulator) => iosX64Sim,
        _ => null,
      };
    }

    return switch ((os, arch)) {
      (OS.linux, Architecture.x64) => linuxX64,
      (OS.linux, Architecture.arm64) => linuxArm64,
      (OS.macOS, Architecture.arm64) => macosArm64,
      (OS.macOS, Architecture.x64) => macosX64,
      (OS.windows, Architecture.x64) => windowsX64,
      (OS.windows, Architecture.arm64) => windowsArm64,
      (OS.android, Architecture.arm64) => androidArm64,
      (OS.android, Architecture.arm) => androidArm,
      (OS.android, Architecture.x64) => androidX64,
      _ => null,
    };
  }

  /// Resolves the target descriptor for the requested [CodeConfig].
  ///
  /// Throws [UnsupportedError] for unsupported OS/architecture/SDK tuples.
  factory LiteRtTarget.fromCodeConfig(CodeConfig code) {
    final target = tryFromCodeConfig(code);
    if (target != null) {
      return target;
    }

    final os = code.targetOS;
    final arch = code.targetArchitecture;
    if (os == OS.iOS) {
      final sdk = code.iOS.targetSdk;
      throw UnsupportedError(
        'Unsupported iOS target: architecture=${arch.name}, '
        'sdk=${sdk.type}. Supported iOS targets are: '
        'ios-arm64 (iphoneos), ios-arm64-sim (iphonesimulator), '
        'and ios-x64-sim (iphonesimulator, local/system only).',
      );
    }

    throw UnsupportedError(
      'Unsupported LiteRT target: os=${os.name}, '
      'architecture=${arch.name}. Supported targets: '
      '${supportedLiteRtTargets.map((t) => t.targetKey).join(', ')}.',
    );
  }

  @override
  String toString() => 'LiteRtTarget($targetKey)';
}

/// Complete list of all 10 upstream prebuilt LiteRT targets on GCS.
const List<LiteRtTarget> prebuiltLiteRtTargets = <LiteRtTarget>[
  LiteRtTarget.linuxX64,
  LiteRtTarget.linuxArm64,
  LiteRtTarget.macosArm64,
  LiteRtTarget.windowsX64,
  LiteRtTarget.windowsArm64,
  LiteRtTarget.androidArm64,
  LiteRtTarget.androidArm,
  LiteRtTarget.androidX64,
  LiteRtTarget.iosArm64,
  LiteRtTarget.iosArm64Sim,
];

/// Complete list of all 12 supported LiteRT targets.
const List<LiteRtTarget> supportedLiteRtTargets = <LiteRtTarget>[
  LiteRtTarget.linuxX64,
  LiteRtTarget.linuxArm64,
  LiteRtTarget.macosArm64,
  LiteRtTarget.macosX64,
  LiteRtTarget.windowsX64,
  LiteRtTarget.windowsArm64,
  LiteRtTarget.androidArm64,
  LiteRtTarget.androidArm,
  LiteRtTarget.androidX64,
  LiteRtTarget.iosArm64,
  LiteRtTarget.iosArm64Sim,
  LiteRtTarget.iosX64Sim,
];

/// Sorted list of all 10 expected prebuilt LiteRT artifact paths.
final List<String> allArtifactPaths = LiteRtTarget.allArtifactPaths;
