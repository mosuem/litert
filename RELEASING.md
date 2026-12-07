# Releasing litert

Prebuilt `libLiteRt` binaries come directly from Google's official LiteRT GCS
bucket (`https://storage.googleapis.com/litert/binaries/<version>/`). New
LiteRT releases and new versions of the package on pub.dev are handled by
GitHub Actions. Nothing needs to be done by hand as long as the checks pass.

## Updates and releases

1. Every day, `upstream-update.yml` checks for a new LiteRT release
   (`v<major>.<minor>.<patch>` tags of google-ai-edge/LiteRT, other releases
   such as `litert-quantizer-*` are ignored). If there is one and its prebuilt
   libraries are on GCS, it runs `tool/regenerate_hashes.dart`, adds a
   changelog entry under a `-wip` version, and opens a pull request. CI tests
   the new libraries there. If the C API changed, the pull request needs the
   updated headers and bindings, see [CONTRIBUTING.md](CONTRIBUTING.md).
2. Once that is merged, `release.yml` opens a pull request which turns the
   `-wip` version into a release version.
3. Once that is merged, `release.yml` tags `v<version>`, and `publish.yaml`
   publishes the tag to pub.dev with pub.dev's automated publishing.

All of these bot pull requests merge themselves once the required checks pass.
Jobs which GitHub cancels because no runner picked them up are re-run by
`rerun-cancelled.yml`.

To release other changes, run `release.yml` by hand. To update to a specific
LiteRT version, run `upstream-update.yml` by hand with that version.

`ci.yml` checks that the hashes in `lib/src/hook_helpers/hashes.dart` match the
official libraries of the pinned release.

## Setup

- The `PR_TOKEN` repository secret holds a fine-grained token with contents and
  pull-requests write access. Pull requests and tags created with the default
  `GITHUB_TOKEN` do not trigger other workflows and cannot be auto-merged.
- Auto-merge is enabled in the repository settings.
- Automated publishing is enabled on the pub.dev admin page of `litert`, for
  the repository `mosuem/litert` and the tag pattern `v{{version}}`.
