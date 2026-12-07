# Contributing to litert

## Setup

The default `fetch` build mode downloads the prebuilt `libLiteRt` library
automatically on the first build and caches it, so no system install is needed
on Linux (`arm64`, `x64`), macOS (`arm64`, `x64`), or Windows (`arm64`, `x64`):

```bash
dart pub get
```

To test against a system or local build of `libLiteRt` instead, configure
`hooks.user_defines.litert` in `pubspec.yaml` as described in
[README.md](README.md).

## Tests

Run the test suite and the runnable examples with:

```bash
dart test
dart run example/litert_example.dart
dart run example/cnn_classifier_example.dart
dart run example/transformer_attention_example.dart
dart run example/dynamic_multi_signature_example.dart
```

The differential conformance tests compare Dart inference against Python
`ai-edge-litert` (`CompiledModel` and `Interpreter`) and NumPy. They are split
into `tier1` through `tier4` tags in `dart_test.yaml` and use the Python
interpreter pointed to by `ORACLE_PYTHON` (install the `ai-edge-litert` release
matching `LITERT_VERSION` in `.github/workflows/artifacts-build.yml`, and
`numpy`, in a virtualenv first):

```bash
ORACLE_PYTHON=.venv/bin/python3 dart test -t tier1
ORACLE_PYTHON=.venv/bin/python3 dart test -t tier2
ORACLE_PYTHON=.venv/bin/python3 dart test -t tier3
ORACLE_PYTHON=.venv/bin/python3 dart test -t tier4
```

To regenerate the synthetic `.tflite` models in `test/testdata/conformance/`,
run:

```bash
.venv/bin/python3 tool/generate_models.py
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

## Prebuilt libraries

`artifacts-build.yml` builds the libraries from the LiteRT sources, see
[RELEASING.md](RELEASING.md). The scripts it runs are in `.github/scripts/`.
To build a library locally, for example for Linux:

```bash
LITERT_VERSION=2.4.1 LITERT_COMMIT=<commit> \
  bash .github/scripts/fetch_litert.sh /tmp/litert-src
bash .github/scripts/build_litert.sh /tmp/litert-src /tmp/out linux-x64
```

Then use it with `buildMode: local`. The release tag and the SHA-256 digests of
the pinned libraries are in `lib/src/hook_helpers/hashes.dart`. To pin a
release by hand, run:

```bash
dart run tool/regenerate_hashes.dart --version <tag>
```

## Pull requests

- Add an entry to `CHANGELOG.md` for changes to published files, under a `-wip`
  version when working on unreleased changes.
- The `Health` workflow runs [dart_apitool](https://pub.dev/packages/dart_apitool)
  against the latest version on pub.dev and fails if the version in
  `pubspec.yaml` is too low for the API changes.
- `main` requires CI and the health checks to pass.
- Releases are automated, see [RELEASING.md](RELEASING.md).
