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

  /// Canonical OS-native dynamic library filename for this target.
  final String canonicalName;

  /// Path of the official prebuilt library of this target in the LiteRT
  /// Google Cloud Storage bucket (e.g. `linux_x86_64/libLiteRt.so`), or
  /// `null` if there is none.
  ///
  /// `buildMode: local` also looks for this path in `localPath`.
  final String? upstreamArtifactPath;

  const LiteRtTarget._({
    required this.targetKey,
    required this.os,
    required this.architecture,
    required this.canonicalName,
    this.upstreamArtifactPath,
    this.iosSdk,
  });

  /// File name of the prebuilt library of this target in the GitHub releases
  /// of `mosuem/litert` (e.g. `libLiteRt-linux-x64.so`).
  String get artifactPath =>
      'libLiteRt-$targetKey.${canonicalName.split('.').last}';

  /// Default dynamic library name used in `system` build mode.
  String get defaultSystemLibrary => canonicalName;

  /// Linux x86_64 target.
  static const LiteRtTarget linuxX64 = LiteRtTarget._(
    targetKey: 'linux-x64',
    os: OS.linux,
    architecture: Architecture.x64,
    canonicalName: 'libLiteRt.so',
    upstreamArtifactPath: 'linux_x86_64/libLiteRt.so',
  );

  /// Linux AArch64 target.
  static const LiteRtTarget linuxArm64 = LiteRtTarget._(
    targetKey: 'linux-arm64',
    os: OS.linux,
    architecture: Architecture.arm64,
    canonicalName: 'libLiteRt.so',
    upstreamArtifactPath: 'linux_arm64/libLiteRt.so',
  );

  /// macOS Apple Silicon (ARM64) target.
  static const LiteRtTarget macosArm64 = LiteRtTarget._(
    targetKey: 'macos-arm64',
    os: OS.macOS,
    architecture: Architecture.arm64,
    canonicalName: 'libLiteRt.dylib',
    upstreamArtifactPath: 'macos_arm64/libLiteRt.dylib',
  );

  /// macOS Intel (x64) target.
  static const LiteRtTarget macosX64 = LiteRtTarget._(
    targetKey: 'macos-x64',
    os: OS.macOS,
    architecture: Architecture.x64,
    canonicalName: 'libLiteRt.dylib',
  );

  /// Windows x64 target.
  static const LiteRtTarget windowsX64 = LiteRtTarget._(
    targetKey: 'windows-x64',
    os: OS.windows,
    architecture: Architecture.x64,
    canonicalName: 'libLiteRt.dll',
    upstreamArtifactPath: 'windows_x86_64/libLiteRt.dll',
  );

  /// Windows ARM64 target.
  static const LiteRtTarget windowsArm64 = LiteRtTarget._(
    targetKey: 'windows-arm64',
    os: OS.windows,
    architecture: Architecture.arm64,
    canonicalName: 'libLiteRt.dll',
    upstreamArtifactPath: 'windows_arm64/libLiteRt.dll',
  );

  /// Android ARM64 (arm64-v8a) target.
  static const LiteRtTarget androidArm64 = LiteRtTarget._(
    targetKey: 'android-arm64',
    os: OS.android,
    architecture: Architecture.arm64,
    canonicalName: 'libLiteRt.so',
    upstreamArtifactPath: 'android_arm64/libLiteRt.so',
  );

  /// Android 32-bit ARM (armeabi-v7a) target.
  static const LiteRtTarget androidArm = LiteRtTarget._(
    targetKey: 'android-arm',
    os: OS.android,
    architecture: Architecture.arm,
    canonicalName: 'libLiteRt.so',
    upstreamArtifactPath: 'android_arm32/libLiteRt.so',
  );

  /// Android x86_64 target.
  static const LiteRtTarget androidX64 = LiteRtTarget._(
    targetKey: 'android-x64',
    os: OS.android,
    architecture: Architecture.x64,
    canonicalName: 'libLiteRt.so',
    upstreamArtifactPath: 'android_x86_64/libLiteRt.so',
  );

  /// Android RISC-V 64 target (Android 15 and later).
  static const LiteRtTarget androidRiscv64 = LiteRtTarget._(
    targetKey: 'android-riscv64',
    os: OS.android,
    architecture: Architecture.riscv64,
    canonicalName: 'libLiteRt.so',
  );

  /// iOS device ARM64 target.
  static const LiteRtTarget iosArm64 = LiteRtTarget._(
    targetKey: 'ios-arm64',
    os: OS.iOS,
    architecture: Architecture.arm64,
    iosSdk: IOSSdk.iPhoneOS,
    canonicalName: 'libLiteRt.dylib',
    upstreamArtifactPath: 'ios_arm64/libLiteRt.dylib',
  );

  /// iOS Simulator ARM64 target.
  static const LiteRtTarget iosArm64Sim = LiteRtTarget._(
    targetKey: 'ios-arm64-sim',
    os: OS.iOS,
    architecture: Architecture.arm64,
    iosSdk: IOSSdk.iPhoneSimulator,
    canonicalName: 'libLiteRt.dylib',
    upstreamArtifactPath: 'ios_sim_arm64/libLiteRt.dylib',
  );

  /// iOS Simulator x64 target.
  static const LiteRtTarget iosX64Sim = LiteRtTarget._(
    targetKey: 'ios-x64-sim',
    os: OS.iOS,
    architecture: Architecture.x64,
    iosSdk: IOSSdk.iPhoneSimulator,
    canonicalName: 'libLiteRt.dylib',
  );

  /// All supported targets, which all have prebuilt libraries.
  static const List<LiteRtTarget> allTargets = supportedLiteRtTargets;

  /// All targets with prebuilt libraries, which are all supported targets.
  static const List<LiteRtTarget> prebuiltTargets = prebuiltLiteRtTargets;

  /// All sorted prebuilt artifact file names.
  static final List<String> allArtifactPaths = List<String>.unmodifiable(
    <String>[for (final target in supportedLiteRtTargets) target.artifactPath]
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
      (OS.android, Architecture.riscv64) => androidRiscv64,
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
        'and ios-x64-sim (iphonesimulator).',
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

/// All supported LiteRT targets, which all have prebuilt libraries.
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
  LiteRtTarget.androidRiscv64,
  LiteRtTarget.iosArm64,
  LiteRtTarget.iosArm64Sim,
  LiteRtTarget.iosX64Sim,
];

/// All targets with prebuilt libraries, which are all supported targets.
const List<LiteRtTarget> prebuiltLiteRtTargets = supportedLiteRtTargets;

/// Sorted list of all prebuilt artifact file names.
final List<String> allArtifactPaths = LiteRtTarget.allArtifactPaths;
