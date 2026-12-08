#!/usr/bin/env bash
# Builds libLiteRt for a single target from the LiteRT sources and copies it
# into <out-dir> under its release file name, for example
# libLiteRt-linux-x64.so (VARIANT=cpu) or libLiteRt-accelerated-linux-x64.so
# (VARIANT=accelerated).
#
# VARIANT=cpu (default) builds CPU only (XNNPACK). VARIANT=accelerated enables
# GPU and NPU accelerator loading (without downloading vendor NPU SDKs) and
# sets an $ORIGIN / @loader_path rpath so sibling accelerator libraries are
# found automatically. In both variants, patch_litert.py makes the library
# export exactly the functions of the Dart bindings, and drops the code they
# do not reach.
#
# Usage:
#   build_litert.sh <litert-src-dir> <out-dir> <target-key> [cmake-args...]
#
# Environment:
#   VARIANT     cpu (default) | accelerated
#   STRIP       strip binary for ELF targets (default: strip)
#   BUILD_DIR   build directory (default: a temporary directory)
set -euo pipefail

src_dir="$(cd "$1" && pwd)"
out_dir="$2"
target_key="$3"
shift 3

variant="${VARIANT:-cpu}"
case "$variant" in
  cpu)
    enable_gpu=OFF
    enable_npu=OFF
    out_prefix="libLiteRt-${target_key}"
    ;;
  accelerated)
    enable_gpu=ON
    enable_npu=ON
    out_prefix="libLiteRt-accelerated-${target_key}"
    ;;
  *)
    echo "Unknown VARIANT '$variant' (expected 'cpu' or 'accelerated')." >&2
    exit 1
    ;;
esac

mkdir -p "$out_dir"
out_dir="$(cd "$out_dir" && pwd)"
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd "$script_dir/../.." && pwd)"

build_dir="${BUILD_DIR:-}"
if [[ -z "$build_dir" ]]; then
  build_dir="$(mktemp -d)"
  trap 'rm -rf "$build_dir"' EXIT
fi
mkdir -p "$build_dir"
exports_dir="$build_dir/exports"

# Native Windows tools do not understand MSYS paths such as /d/a/litert.
native_path() {
  if command -v cygpath >/dev/null 2>&1; then cygpath -m "$1"; else echo "$1"; fi
}
src_dir="$(native_path "$src_dir")"
build_dir="$(native_path "$build_dir")"
exports_dir="$(native_path "$exports_dir")"
repo_dir="$(native_path "$repo_dir")"

python_bin="$(command -v python3 || command -v python)"
"$python_bin" "$script_dir/patch_litert.py" "$src_dir" \
  "$repo_dir/lib/src/bindings/litert_bindings.g.dart" "$exports_dir"

# The vendored CMake dependencies are fetched with git. A developer machine
# may rewrite GitHub URLs to SSH in its global git configuration.
export GIT_CONFIG_GLOBAL=/dev/null

cmake_args=(
  -S "$src_dir/litert"
  -B "$build_dir"
  -G Ninja
  -DCMAKE_BUILD_TYPE=Release
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5
  "-DLITERT_ENABLE_GPU=${enable_gpu}"
  "-DLITERT_ENABLE_NPU=${enable_npu}"
  -DLITERT_ENABLE_ALL_VENDORS=OFF
  -DLITERT_BUILD_TESTS=OFF
)
case "$target_key" in
  windows-*)
    # -Gy and -Gw let the linker drop unused functions and data. Static CRT,
    # so that no Visual C++ redistributable is needed. The options are
    # written with dashes, which MSYS bash does not mistake for paths.
    cmake_args+=(
      "-DCMAKE_C_FLAGS=-DWIN32 -D_WINDOWS -Gy -Gw"
      "-DCMAKE_CXX_FLAGS=-DWIN32 -D_WINDOWS -EHsc -Gy -Gw"
      -DCMAKE_POLICY_DEFAULT_CMP0091=NEW
      -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded
      # Abseil picks its runtime library itself.
      -DABSL_MSVC_STATIC_RUNTIME=ON
    )
    ;;
  *)
    # -O2 like the upstream Bazel builds instead of the -O3 of CMake, and
    # sections per function and data, so that --gc-sections can drop them.
    cmake_args+=(
      "-DCMAKE_C_FLAGS=-ffunction-sections -fdata-sections"
      "-DCMAKE_CXX_FLAGS=-ffunction-sections -fdata-sections"
      "-DCMAKE_C_FLAGS_RELEASE=-O2 -DNDEBUG"
      "-DCMAKE_CXX_FLAGS_RELEASE=-O2 -DNDEBUG"
    )
    ;;
esac
case "$target_key" in
  linux-*)
    # No dependency on the C++ runtime of the build machine.
    cmake_args+=("-DCMAKE_SHARED_LINKER_FLAGS=-static-libstdc++ -static-libgcc -Wl,--as-needed")
    if [[ "$variant" == "accelerated" ]]; then
      # Allow dlopen of sibling accelerator libraries (e.g.
      # libLiteRtWebGpuAccelerator.so) bundled in the same directory.
      # Passing $ORIGIN via CMAKE_BUILD_RPATH lets CMake escape it properly
      # for Ninja (unlike raw -Wl,-rpath,$ORIGIN in CMAKE_SHARED_LINKER_FLAGS).
      cmake_args+=('-DCMAKE_BUILD_RPATH=$ORIGIN')
    fi
    ;;
  android-*)
    # 16 KB pages are required for Android 15+ devices.
    cmake_args+=(
      -DANDROID_STL=c++_static
      -DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON
      "-DCMAKE_SHARED_LINKER_FLAGS=-Wl,--as-needed -Wl,-z,max-page-size=16384 -Wl,-z,common-page-size=16384"
    )
    ;;
  macos-* | ios-*)
    # Reserve Mach-O header space so Flutter's framework bundler can rewrite
    # install names to @rpath/LiteRt.framework/LiteRt and we can add rpaths.
    cmake_args+=("-DCMAKE_SHARED_LINKER_FLAGS=-Wl,-headerpad_max_install_names")
    ;;
esac
if [[ $# -gt 0 ]]; then
  cmake_args+=("$@")
fi

cmake "${cmake_args[@]}"
cmake --build "$build_dir" --target litert_runtime_c_api_shared_lib \
  --config Release --parallel

case "$target_key" in
  linux-* | android-*)
    built="$build_dir/c/libLiteRt.so"
    out_file="$out_dir/${out_prefix}.so"
    cp "$built" "$out_file"
    "${STRIP:-strip}" --strip-unneeded "$out_file"
    ;;
  macos-* | ios-*)
    built="$build_dir/c/libLiteRt.dylib"
    out_file="$out_dir/${out_prefix}.dylib"
    cp "$built" "$out_file"
    install_name_tool -id "@rpath/libLiteRt.dylib" "$out_file"
    if [[ "$variant" == "accelerated" ]]; then
      # Allow @rpath dlopen of sibling accelerator libraries both in flat pure
      # Dart directories (@loader_path) and inside Flutter Frameworks bundles:
      # - iOS:   Frameworks/LiteRt.framework/LiteRt -> @loader_path/..
      # - macOS: Frameworks/LiteRt.framework/Versions/A/LiteRt -> @loader_path/../../..
      install_name_tool -add_rpath "@loader_path" "$out_file"
      if [[ "$target_key" == ios-* ]]; then
        install_name_tool -add_rpath "@loader_path/.." "$out_file"
      else
        install_name_tool -add_rpath "@loader_path/../../.." "$out_file"
      fi
    fi
    strip -x "$out_file"
    # install_name_tool and strip invalidate the signature. Arm64 code needs
    # at least an ad hoc signature to load, and Xcode re-signs it when it
    # embeds it into an app.
    codesign --force --sign - "$out_file"
    ;;
  windows-*)
    built="$(find "$build_dir/c" -maxdepth 2 \( -name LiteRt.dll -o -name libLiteRt.dll \) | head -n1)"
    out_file="$out_dir/${out_prefix}.dll"
    cp "$built" "$out_file"
    ;;
  *)
    echo "Unknown target ${target_key}" >&2
    exit 1
    ;;
esac

ls -l "$out_file"
