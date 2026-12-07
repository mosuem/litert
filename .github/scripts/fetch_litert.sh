#!/usr/bin/env bash
# Checks out the LiteRT sources pinned by LITERT_VERSION and LITERT_COMMIT
# (set in artifacts-build.yml) into <dest-dir>, and fails if the tag does not
# point to the pinned commit.
#
# Usage: fetch_litert.sh <dest-dir>
set -euo pipefail

dest="$1"
: "${LITERT_VERSION:?}" "${LITERT_COMMIT:?}"

rm -rf "$dest"
# The global git configuration of a developer machine may rewrite GitHub URLs
# to SSH, which does not work without keys.
GIT_CONFIG_GLOBAL=/dev/null git -c advice.detachedHead=false clone --quiet \
  --depth 1 --branch "v${LITERT_VERSION}" \
  https://github.com/google-ai-edge/LiteRT.git "$dest"
actual="$(git -C "$dest" rev-parse HEAD)"
if [[ "$actual" != "$LITERT_COMMIT" ]]; then
  echo "v${LITERT_VERSION} is at ${actual}, expected ${LITERT_COMMIT}." >&2
  exit 1
fi
echo "Checked out LiteRT v${LITERT_VERSION} (${actual}) into ${dest}."
