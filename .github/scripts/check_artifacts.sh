#!/usr/bin/env bash
# Checks the exported functions and the dynamic dependencies of a prebuilt
# libLiteRt or GPU accelerator library, so that broken libraries are never
# released.
#
# Usage:
#   check_artifacts.sh <format> <libLiteRt> <symbols.txt>
#   check_artifacts.sh <format> <accelerator-lib> --accelerator
#
#   format: elf | macho | pe
#   symbols.txt: the functions libLiteRt must export, one per line, as written
#     by patch_litert.py
#   --accelerator: checks that a GPU accelerator plugin exports
#     LiteRtAcceleratorImpl (and imports no LiteRt/TfLite symbols on ELF/Mach-O)
#
# Environment:
#   NM                    nm-compatible tool (default: nm)
#   READELF               readelf-compatible tool for ELF (default: readelf)
#   MAX_GLIBC             newest allowed GLIBC_x.y symbol version for ELF (optional)
#   PAGE_ALIGN            minimum alignment of ELF LOAD segments (optional, e.g. 16384)
#   EXPECTED_INSTALL_NAME expected Mach-O install name (default: @rpath/libLiteRt.dylib
#                         or @rpath/libLiteRtMetalAccelerator.dylib for --accelerator)
set -euo pipefail

format="$1"
lib="$2"
symbols_arg="$3"
NM="${NM:-nm}"
READELF="${READELF:-readelf}"

fail() {
  echo "FAIL: $*" >&2
  exit 1
}

exported_symbols() {
  case "$format" in
    elf) "$NM" -D --defined-only "$lib" | awk '{print $NF}' | sed 's/@.*//' ;;
    macho) nm -gU "$lib" | awk '{print $NF}' | sed 's/^_//' ;;
    pe)
      MSYS_NO_PATHCONV=1 dumpbin /NOLOGO /EXPORTS "$lib" | tr -d '\r' |
        awk '/ordinal +hint +RVA +name/{flag=1; next} /^ *Summary *$/{flag=0} flag && NF>=4 {print $4}'
      ;;
  esac
}

actual="$(exported_symbols | LC_ALL=C sort -u)"
if [[ "$symbols_arg" == "--accelerator" ]]; then
  if ! grep -qx 'LiteRtAcceleratorImpl' <<<"$actual"; then
    fail "$lib does not export LiteRtAcceleratorImpl"
  fi
  case "$format" in
    elf)
      if "$NM" -D -u "$lib" | grep -E '\b(LiteRt|TfLite)'; then
        fail "$lib imports LiteRt/TfLite symbols (above)"
      fi
      ;;
    macho)
      if nm -u "$lib" | grep -E '_?(LiteRt|TfLite)'; then
        fail "$lib imports LiteRt/TfLite symbols (above)"
      fi
      ;;
  esac
  expected_install_name="${EXPECTED_INSTALL_NAME:-@rpath/libLiteRtMetalAccelerator.dylib}"
  echo "OK: $lib exports LiteRtAcceleratorImpl"
else
  expected="$(tr -d '\r' <"$symbols_arg" | LC_ALL=C sort -u)"
  missing="$(LC_ALL=C comm -13 <(echo "$actual") <(echo "$expected"))"
  extra="$(LC_ALL=C comm -23 <(echo "$actual") <(echo "$expected") | grep -E '^(LiteRt|Lrt)' || true)"
  if [[ -n "$missing" ]]; then
    echo "$missing" >&2
    fail "$lib does not export the functions above"
  fi
  if [[ -n "$extra" ]]; then
    echo "$extra" >&2
    fail "$lib exports LiteRT functions which the bindings do not use (above)"
  fi
  expected_install_name="${EXPECTED_INSTALL_NAME:-@rpath/libLiteRt.dylib}"
  echo "OK: $lib exports all $(wc -l <<<"$expected" | tr -d ' ') bound functions"
fi

case "$format" in
  elf)
    "$READELF" -d "$lib" | grep NEEDED
    if "$READELF" -d "$lib" | grep NEEDED | grep -E 'libstdc\+\+|libc\+\+|libgcc_s'; then
      fail "$lib depends on a C++ runtime library (above)"
    fi
    if [[ -n "${MAX_GLIBC:-}" ]]; then
      newest="$(
        "$NM" -D "$lib" | grep -o 'GLIBC_[0-9.]*' | sed 's/GLIBC_//' |
          sort -t. -k1,1n -k2,2n -k3,3n | tail -n1
      )"
      echo "Newest GLIBC symbol version: ${newest:-none}"
      if [[ -n "$newest" ]] &&
        [[ "$(printf '%s\n%s\n' "$newest" "$MAX_GLIBC" | sort -t. -k1,1n -k2,2n -k3,3n | tail -n1)" != "$MAX_GLIBC" ]]; then
        fail "$lib requires GLIBC_$newest > GLIBC_$MAX_GLIBC"
      fi
    fi
    if [[ -n "${PAGE_ALIGN:-}" ]]; then
      "$READELF" -lW "$lib" | awk '$1=="LOAD"{print $NF}' | while read -r align; do
        if (($((align)) < PAGE_ALIGN)); then
          fail "$lib has LOAD segment alignment $align < $PAGE_ALIGN"
        fi
      done
      echo "OK: LOAD segments are aligned to >= $PAGE_ALIGN"
    fi
    ;;
  macho)
    otool -D "$lib" | tail -n +2 | grep -qx "$expected_install_name" ||
      fail "$lib install name is not $expected_install_name"
    otool -L "$lib"
    if otool -L "$lib" | tail -n +2 | awk '{print $1}' |
      grep -Ev '^(@rpath/libLiteRt(MetalAccelerator)?\.dylib|/usr/lib/|/System/)'; then
      fail "$lib links against non-system libraries (above)"
    fi
    otool -l "$lib" | grep -A4 LC_BUILD_VERSION
    lipo -info "$lib"
    codesign --verify --verbose "$lib"
    ;;
  pe)
    deps="$(
      MSYS_NO_PATHCONV=1 dumpbin /NOLOGO /DEPENDENTS "$lib" | tr -d '\r' |
        awk '/Image has the following dependencies:/{flag=1; next} /^ *Summary *$/{flag=0} flag && NF==1 {print $1}'
    )"
    echo "$deps"
    # Static CRT (/MT): no Visual C++ redistributable needed.
    if grep -Eiv '^(kernel32|advapi32|user32|ws2_32|dbghelp|shell32|ole32|bcrypt|ntdll|opengl32|api-ms-win-.*)\.dll$' <<<"$deps"; then
      fail "$lib imports non-system DLLs (above)"
    fi
    ;;
  *)
    fail "unknown format: $format"
    ;;
esac

echo "Artifact checks passed for $lib"
