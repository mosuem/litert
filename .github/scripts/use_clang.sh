#!/usr/bin/env bash
# Makes build_litert.sh compile with clang instead of the default compiler,
# with the C++ standard library and libgcc of the GCC on the PATH. Source it
# before calling build_litert.sh:
#
#   source .github/scripts/use_clang.sh
#
# XNNPACK's xnn_f32_igemm_minmax_ukernel_5x16__fma3_broadcast_prfm needs all
# 16 ymm registers, and GCC (15.2, at -O2 and -O3) keeps one of its
# accumulators on the stack in the inner loop. With that kernel, yolov8n takes
# about 2x as long on an x64 CPU without AVX-512 as with a clang build or with
# the official LiteRT libraries. check_kernel_loops.py checks the libraries
# for such loops.
#
# The wrappers make clang use the installation of the GCC on the PATH, and not
# another one that it may find by itself. --gcc-install-dir needs clang 16.

gcc_install_dir="$(dirname "$(gcc -print-libgcc-file-name)")"
clang_wrapper_dir="$(mktemp -d)"
for compiler in clang clang++; do
  compiler_path="$(command -v "$compiler")"
  printf '#!/bin/sh\nexec "%s" --gcc-install-dir="%s" "$@"\n' \
    "$compiler_path" "$gcc_install_dir" >"$clang_wrapper_dir/$compiler"
  chmod +x "$clang_wrapper_dir/$compiler"
done
export CC="$clang_wrapper_dir/clang"
export CXX="$clang_wrapper_dir/clang++"
echo "Compiling with $("$CC" --version | head -n 1), GCC installation ${gcc_install_dir}."
