#!/usr/bin/env bash
# Updates the LiteRT release that artifacts-build.yml builds to the latest
# GitHub release of google-ai-edge/LiteRT, or to the given version, by
# setting LITERT_VERSION and LITERT_COMMIT in the workflow.
#
# Only `v<major>.<minor>.<patch>` releases count. Other releases of the
# repository, such as `litert-quantizer-*`, and pre-releases are ignored.
#
# Usage: bump_litert.sh [<version>]
#
# Writes `previous`, `version` and `changed` (true/false) to $GITHUB_OUTPUT
# when it is set. Set ALLOW_DOWNGRADE=1 to pin an older version.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
workflow=.github/workflows/artifacts-build.yml

output() {
  echo "$1=$2"
  if [[ -n "${GITHUB_OUTPUT:-}" ]]; then
    echo "$1=$2" >>"$GITHUB_OUTPUT"
  fi
}

current="$(sed -nE "s/^  LITERT_VERSION: '([^']+)'$/\1/p" "$workflow")"
if [[ -z "$current" ]]; then
  echo "Could not find LITERT_VERSION in $workflow" >&2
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

# The commit of the tag, peeled if it is an annotated tag.
commit="$(git ls-remote https://github.com/google-ai-edge/LiteRT.git \
  "refs/tags/v${version}" "refs/tags/v${version}^{}" | awk '{print $1}' | tail -n1)"
if [[ ! "$commit" =~ ^[0-9a-f]{40}$ ]]; then
  echo "Could not find the commit of v${version}." >&2
  exit 1
fi

sed -i -E \
  -e "s/^  LITERT_VERSION: '[^']+'$/  LITERT_VERSION: '${version}'/" \
  -e "s/^  LITERT_COMMIT: '[^']+'$/  LITERT_COMMIT: '${commit}'/" \
  "$workflow"
grep -qxF "  LITERT_VERSION: '${version}'" "$workflow"
grep -qxF "  LITERT_COMMIT: '${commit}'" "$workflow"

echo "Updated LiteRT from $current to $version ($commit)."
output changed true
