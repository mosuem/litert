#!/usr/bin/env bash
# Updates the LiteRT release pinned in lib/src/hook_helpers/hashes.dart to the
# latest GitHub release of google-ai-edge/LiteRT, or to the given version, by
# running tool/regenerate_hashes.dart.
#
# Only `v<major>.<minor>.<patch>` releases count. Other releases of the
# repository, such as `litert-quantizer-*`, and pre-releases are ignored.
#
# The prebuilt libraries are downloaded from the official LiteRT bucket, which
# can lag behind the GitHub release. If they are not all there yet, nothing is
# changed and the next run tries again.
#
# Usage: bump_litert.sh [<version>]
#
# Writes `previous`, `version` and `changed` (true/false) to $GITHUB_OUTPUT
# when it is set. Set ALLOW_DOWNGRADE=1 to pin an older version.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
hashes=lib/src/hook_helpers/hashes.dart

output() {
  echo "$1=$2"
  if [[ -n "${GITHUB_OUTPUT:-}" ]]; then
    echo "$1=$2" >>"$GITHUB_OUTPUT"
  fi
}

current="$(sed -nE "s/^const String version = '([^']+)';$/\1/p" "$hashes")"
if [[ -z "$current" ]]; then
  echo "Could not find the pinned version in $hashes" >&2
  exit 1
fi

version="${1:-}"
if [[ -z "$version" ]]; then
  version="$(gh api --paginate 'repos/google-ai-edge/LiteRT/releases?per_page=100' \
    --jq '.[] | select(.draft == false and .prerelease == false) | .tag_name' |
    sed -nE 's/^v([0-9]+\.[0-9]+\.[0-9]+)$/\1/p' | sort -V | tail -n1)"
fi
version="${version#v}"
if [[ ! "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
  echo "Unexpected LiteRT version '$version'" >&2
  exit 1
fi

output previous "$current"
output version "$version"

if [[ "$version" == "$current" ]]; then
  echo "LiteRT is already at $current."
  output changed false
  exit 0
fi
newest="$(printf '%s\n%s\n' "$current" "$version" | sort -V | tail -n1)"
if [[ "$newest" != "$version" && "${ALLOW_DOWNGRADE:-0}" != 1 ]]; then
  echo "Refusing to downgrade LiteRT from $current to $version." >&2
  exit 1
fi

# Exits with 1 (and leaves hashes.dart alone) if an artifact is missing.
status=0
dart run tool/regenerate_hashes.dart --version "$version" || status=$?
if [[ "$status" == 1 ]]; then
  echo "::warning::The prebuilt libraries of LiteRT $version are not all published yet, trying again on the next run."
  output changed false
  exit 0
elif [[ "$status" != 0 ]]; then
  exit "$status"
fi
grep -qxF "const String version = '${version}';" "$hashes"

echo "Updated LiteRT from $current to $version."
output changed true
