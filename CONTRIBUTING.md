# Contributing to litert

## Setup

The default `fetch` build mode downloads the official prebuilt `libLiteRt`
library automatically on the first build and caches it, so no system install is
needed on Linux (`arm64`, `x64`), macOS (`arm64`), or Windows (`arm64`, `x64`):

```bash
dart pub get
```

To test against a system or local build of `libLiteRt` instead, configure
`hooks.user_defines.litert` in `pubspec.yaml` as described in
[README.md](README.md).

## Tests

Run the test suite and the runnable example with:

```bash
dart test
dart run example/litert_example.dart
```

Before opening a pull request, also check formatting and static analysis:

```bash
dart format --output=none --set-exit-if-changed .
dart analyze --fatal-infos
```

## Bindings

The bindings in `lib/src/bindings/litert_bindings.g.dart` are generated from the
LiteRT C headers in `third_party/headers/` with:

```bash
dart run tool/ffigen.dart
```

## Prebuilt binary hashes

The pinned LiteRT version and SHA-256 digests for the official GCS binaries live
in `lib/src/hook_helpers/hashes.dart`. To refresh them for a new LiteRT release,
run:

```bash
dart run tool/regenerate_hashes.dart --version <version>
```

## Pull requests

- Add an entry to `CHANGELOG.md` for changes to published files, under a `-wip`
  version when working on unreleased changes.
- The `Health` workflow runs [dart_apitool](https://pub.dev/packages/dart_apitool)
  against the latest version on pub.dev and fails if the version in
  `pubspec.yaml` is too low for the API changes.
- `main` requires CI and the health checks to pass.
