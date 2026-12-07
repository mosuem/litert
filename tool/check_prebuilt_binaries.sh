#!/usr/bin/env bash
# Checks that the prebuilt libraries pinned in lib/src/hook_helpers/hashes.dart
# were built from the LiteRT release that artifacts-build.yml pins.
#
# After an upstream update lands, artifacts-build.yml builds new libraries and
# opens a pull request that pins them. A release of the package must not ship
# missing or stale libraries, so this fails once pubspec.yaml has a release
# version (no `-wip` suffix), and only warns before that.
#
# Needs `gh` (with GH_TOKEN in CI) to read the release notes of the pinned tag.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
repo="${GITHUB_REPOSITORY:-mosuem/litert}"

upstream="$(sed -nE "s/^  LITERT_VERSION: '([^']+)'$/\1/p" .github/workflows/artifacts-build.yml)"
commit="$(sed -nE "s/^  LITERT_COMMIT: '([^']+)'$/\1/p" .github/workflows/artifacts-build.yml)"
tag="$(sed -nE "s/^const String version = '([^']+)';$/\1/p" lib/src/hook_helpers/hashes.dart)"
package_version="$(sed -nE 's/^version: *([^ ]+) *$/\1/p' pubspec.yaml)"
if [[ -z "$upstream" || -z "$commit" || -z "$tag" || -z "$package_version" ]]; then
  echo "::error::Could not read the LiteRT version and commit, pinned tag, or package version."
  exit 1
fi

warn_or_fail() {
  if [[ "$package_version" == *-wip ]]; then
    echo "::warning::$1"
    exit 0
  fi
  echo "::error::$1 A release ($package_version) must not ship missing or stale libraries."
  exit 1
}

if ! notes="$(gh release view "$tag" --repo "$repo" --json body --jq .body 2>&1)"; then
  warn_or_fail "Pinned release $tag was not found in $repo (${notes}). Run artifacts-build.yml on main and merge the pull request that pins the libraries."
fi

if grep -qF "LiteRT ${upstream} " <<<"$notes" && grep -qF "/commit/${commit}" <<<"$notes"; then
  echo "The pinned release $tag was built from LiteRT $upstream ($commit)."
  exit 0
fi

warn_or_fail "The pinned release $tag was not built from LiteRT $upstream ($commit), see its release notes. Merge the pull request that pins the new libraries, or run artifacts-build.yml on main."
