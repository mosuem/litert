# Releasing litert

Prebuilt `libLiteRt` binaries come directly from Google's official LiteRT GCS
bucket (`https://storage.googleapis.com/litert/binaries/<version>/`), and
publishing to pub.dev is handled by GitHub Actions.

## Updating LiteRT

1. Update the LiteRT C headers in `third_party/headers/` if the C API changed,
   and regenerate the bindings with `dart run tool/ffigen.dart`.
2. Refresh the pinned version and SHA-256 digests in
   `lib/src/hook_helpers/hashes.dart` with:
   ```bash
   dart run tool/regenerate_hashes.dart --version <litert-version>
   ```
3. Run `dart analyze --fatal-infos`, `dart test`, and
   `dart run example/litert_example.dart`, update `CHANGELOG.md`, and open a pull
   request.

## Publishing a release

1. Set the target release version in `pubspec.yaml` and `CHANGELOG.md` (dropping
   any `-wip` suffix), and merge that pull request to `main`.
2. Once CI is green on `main`, create and push a `v<version>` tag:
   ```bash
   git tag v<version>
   git push origin v<version>
   ```
3. `.github/workflows/publish.yaml` triggers on `v[0-9]+.[0-9]+.[0-9]+*` tags
   and publishes the package to pub.dev through pub.dev's automated publishing
   (GitHub OIDC, no stored credentials).

## Setup

- Automated publishing must be enabled on the pub.dev admin page of `litert`,
  for the repository `mosuem/litert` and the tag pattern `v{{version}}`.
