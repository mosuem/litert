#!/usr/bin/env python3
# Copyright (c) 2026, Moritz and litert Dart package contributors.
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Fetches the official upstream GPU accelerator shared library for a target.

Usage: fetch_accelerators.py <out-dir> <target-key>

Environment:
  LITERT_VERSION  LiteRT release version (e.g. 2.4.1)

The GPU accelerator libraries (WebGPU on Linux/Windows, Metal on Apple,
OpenCL/OpenGL on Android) are not built by LiteRT's CMake build, so this script
extracts them from Google's official release artifacts matching LITERT_VERSION:
  - Linux / Windows: ai-edge-litert PyPI wheel (verified against PyPI SHA-256)
  - macOS / iOS:     LiteRtMetalAccelerator.xcframework.zip on GitHub Releases
  - Android:         com.google.ai.edge.litert:litert-gpu AAR on Google Maven

Targets without an upstream GPU accelerator (macos-x64, ios-x64-sim,
android-riscv64) exit 0 without writing a file.
"""

import hashlib
import io
import json
import os
import pathlib
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile

PYPI_TARGETS = {
    'linux-x64': (
        lambda fn: 'manylinux_' in fn and fn.endswith('_x86_64.whl'),
        'ai_edge_litert/libLiteRtWebGpuAccelerator.so',
        'libLiteRtWebGpuAccelerator-linux-x64.so',
    ),
    'linux-arm64': (
        lambda fn: 'manylinux_' in fn and fn.endswith('_aarch64.whl'),
        'ai_edge_litert/libLiteRtWebGpuAccelerator.so',
        'libLiteRtWebGpuAccelerator-linux-arm64.so',
    ),
    'windows-x64': (
        lambda fn: fn.endswith('-win_amd64.whl'),
        'ai_edge_litert/libLiteRtWebGpuAccelerator.dll',
        'libLiteRtWebGpuAccelerator-windows-x64.dll',
    ),
}

MAVEN_TARGETS = {
    'android-arm64': (
        'jni/arm64-v8a/libLiteRtClGlAccelerator.so',
        'libLiteRtClGlAccelerator-android-arm64.so',
    ),
    'android-arm': (
        'jni/armeabi-v7a/libLiteRtClGlAccelerator.so',
        'libLiteRtClGlAccelerator-android-arm.so',
    ),
    'android-x64': (
        'jni/x86_64/libLiteRtClGlAccelerator.so',
        'libLiteRtClGlAccelerator-android-x64.so',
    ),
}

APPLE_TARGETS = {
    'macos-arm64': (
        'LiteRtMetalAccelerator.xcframework/macos-arm64/'
        'LiteRtMetalAccelerator.framework/Versions/A/LiteRtMetalAccelerator',
        'libLiteRtMetalAccelerator-macos-arm64.dylib',
    ),
    'ios-arm64': (
        'LiteRtMetalAccelerator.xcframework/ios-arm64/'
        'LiteRtMetalAccelerator.framework/LiteRtMetalAccelerator',
        'libLiteRtMetalAccelerator-ios-arm64.dylib',
    ),
    'ios-arm64-sim': (
        'LiteRtMetalAccelerator.xcframework/ios-arm64-simulator/'
        'LiteRtMetalAccelerator.framework/LiteRtMetalAccelerator',
        'libLiteRtMetalAccelerator-ios-arm64-sim.dylib',
    ),
}

# The target whose job also writes the license and notices of the accelerators.
NOTICE_TARGET = 'android-arm64'

# Targets without a self-contained upstream GPU accelerator binary:
# - macos-x64, ios-x64-sim, android-riscv64: no upstream GPU accelerator shipped.
# - windows-arm64: upstream ai-edge-litert win_arm64 wheel dynamically links
#   against webgpu_dawn.dll (not shipped in the wheel) and MSVC runtime DLLs.
UNSUPPORTED_GPU_TARGETS = {
    'macos-x64',
    'ios-x64-sim',
    'android-riscv64',
    'windows-arm64',
}


def download(url: str, *, expected_sha256: str | None = None) -> bytes:
    delay = 2.0
    last_error: Exception | None = None
    for attempt in range(1, 6):
        try:
            req = urllib.request.Request(
                url,
                headers={'User-Agent': 'litert-dart-artifacts-build/1.0'},
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = resp.read()
            if expected_sha256 is not None:
                actual = hashlib.sha256(data).hexdigest()
                if actual != expected_sha256.lower():
                    raise ValueError(
                        f'SHA-256 mismatch for {url}: '
                        f'expected {expected_sha256}, got {actual}'
                    )
            return data
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last_error = e
            if attempt == 5:
                break
            print(
                f'Download attempt {attempt} failed for {url}: {e}; '
                f'retrying in {delay:.0f}s...',
                file=sys.stderr,
            )
            time.sleep(delay)
            delay *= 2
    raise RuntimeError(f'Failed to download {url}: {last_error}')


def extract_member(archive_bytes: bytes, member: str, out_file: pathlib.Path) -> None:
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as zf:
        try:
            payload = zf.read(member)
        except KeyError as e:
            names = '\n  '.join(zf.namelist()[:30])
            sys.exit(
                f'Expected {member!r} in archive, not found.\n'
                f'First entries:\n  {names}'
            )
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_bytes(payload)
    print(f'Extracted {member} -> {out_file} ({len(payload)} bytes)')


def fetch_pypi(version: str, target_key: str, out_dir: pathlib.Path) -> pathlib.Path:
    matcher, member, out_name = PYPI_TARGETS[target_key]
    meta_url = f'https://pypi.org/pypi/ai-edge-litert/{version}/json'
    meta = json.loads(download(meta_url).decode('utf-8'))
    matches = [u for u in meta.get('urls', []) if matcher(u['filename'])]
    if not matches:
        sys.exit(
            f'No ai-edge-litert {version} wheel matched target {target_key} '
            f'at {meta_url}.'
        )
    # Prefer the highest Python tag deterministically; the native accelerator
    # binary is identical across CPython ABIs.
    wheel = sorted(matches, key=lambda u: u['filename'])[-1]
    print(f'Fetching {wheel["filename"]} from PyPI...')
    data = download(wheel['url'], expected_sha256=wheel['digests']['sha256'])
    out_file = out_dir / out_name
    extract_member(data, member, out_file)
    return out_file


def fetch_maven(version: str, target_key: str, out_dir: pathlib.Path) -> pathlib.Path:
    member, out_name = MAVEN_TARGETS[target_key]
    url = (
        'https://dl.google.com/dl/android/maven2/com/google/ai/edge/litert/'
        f'litert-gpu/{version}/litert-gpu-{version}.aar'
    )
    print(f'Fetching {url}...')
    data = download(url)
    out_file = out_dir / out_name
    extract_member(data, member, out_file)
    if target_key == NOTICE_TARGET:
        # The accelerator binaries are redistributed, so their license and
        # notices are, too. The AAR has the notices of the whole GPU stack
        # (Dawn, Vulkan, OpenCL, ...), the wheel and the xcframework have none.
        extract_member(data, 'LICENSE', out_dir / 'LICENSE-litert-gpu.txt')
        extract_member(
            data,
            'THIRD_PARTY_NOTICE.txt',
            out_dir / 'THIRD_PARTY_NOTICE-litert-gpu.txt',
        )
    return out_file


def fetch_apple(version: str, target_key: str, out_dir: pathlib.Path) -> pathlib.Path:
    member, out_name = APPLE_TARGETS[target_key]
    url = (
        'https://github.com/google-ai-edge/LiteRT/releases/download/'
        f'v{version}/LiteRtMetalAccelerator.xcframework.zip'
    )
    print(f'Fetching {url}...')
    data = download(url)
    out_file = out_dir / out_name
    extract_member(data, member, out_file)
    os.chmod(out_file, 0o755)
    subprocess.run(
        [
            'install_name_tool',
            '-id',
            '@rpath/libLiteRtMetalAccelerator.dylib',
            str(out_file),
        ],
        check=True,
    )
    subprocess.run(['codesign', '--force', '--sign', '-', str(out_file)], check=True)
    return out_file


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit('Usage: fetch_accelerators.py <out-dir> <target-key>')
    out_dir = pathlib.Path(sys.argv[1]).resolve()
    target_key = sys.argv[2]
    version = os.environ.get('LITERT_VERSION', '').strip()
    if not version:
        sys.exit('LITERT_VERSION environment variable is required.')

    if target_key in UNSUPPORTED_GPU_TARGETS:
        print(f'No upstream GPU accelerator for {target_key}; skipping.')
        return
    if target_key in PYPI_TARGETS:
        fetch_pypi(version, target_key, out_dir)
    elif target_key in MAVEN_TARGETS:
        fetch_maven(version, target_key, out_dir)
    elif target_key in APPLE_TARGETS:
        fetch_apple(version, target_key, out_dir)
    else:
        sys.exit(f'Unknown target_key: {target_key}')


if __name__ == '__main__':
    main()
