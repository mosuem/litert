#!/usr/bin/env python3
# Copyright (c) 2026, Moritz and litert Dart package contributors.
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Patches the LiteRT CMake build to link a smaller libLiteRt.

Usage: patch_litert.py <litert source dir> <bindings file> <output dir>

Upstream links libLiteRt with --whole-archive (-all_load on Apple), which
keeps every object file of TFLite, XNNPACK, Abseil and LiteRT, whether it is
reachable or not. This replaces that with a normal link that only pulls in
what the C functions of package:litert need, plus --gc-sections (-dead_strip
on Apple), and exports exactly the functions that the generated Dart bindings
use. On Windows, the module-definition file lists the same functions. It also
drops the OpenGL framework, which iOS does not have.

Writes the export lists to <output dir>:
  symbols.txt   one function per line
  exports.lds   GNU version script (Linux, Android)
  exports.txt   ld64 exported symbols list (macOS, iOS)
  exports.def   module-definition file (Windows)
"""

import pathlib
import re
import sys


def bound_functions(bindings: pathlib.Path) -> list[str]:
    source = bindings.read_text()
    names = re.findall(r'^external\s[^;{]*?\b(LiteRt\w+)\(', source, re.M)
    if len(names) < 100:
        sys.exit(f'Found only {len(names)} functions in {bindings}.')
    return sorted(set(names))


def replace_once(text: str, old: str, new: str, path: pathlib.Path) -> str:
    if text.count(old) != 1:
        sys.exit(f'Expected exactly one occurrence of {old!r} in {path}.')
    return text.replace(old, new)


def main() -> None:
    source, bindings, out = (pathlib.Path(arg).resolve() for arg in sys.argv[1:4])
    out.mkdir(parents=True, exist_ok=True)
    symbols = bound_functions(bindings)

    (out / 'symbols.txt').write_text(''.join(f'{s}\n' for s in symbols))
    (out / 'exports.lds').write_text(
        '{\n  global:\n'
        + ''.join(f'    {s};\n' for s in symbols)
        + '  local:\n    *;\n};\n'
    )
    (out / 'exports.txt').write_text(''.join(f'_{s}\n' for s in symbols))
    (out / 'exports.def').write_text(
        'EXPORTS\n' + ''.join(f'    {s}\n' for s in symbols)
    )

    cmake = source / 'litert' / 'c' / 'CMakeLists.txt'
    # Keeps the original, so that the script can run again with other paths.
    original = cmake.with_name('CMakeLists.txt.orig')
    if not original.exists():
        original.write_text(cmake.read_text())
    text = original.read_text()
    lds = (out / 'exports.lds').as_posix()
    txt = (out / 'exports.txt').as_posix()
    deff = (out / 'exports.def').as_posix()

    # Apple: no -all_load. -u pulls in the objects defining the functions,
    # the exported symbols list hides everything else, and -dead_strip drops
    # what is unreachable from them.
    text = replace_once(
        text,
        'target_link_options(litert_runtime_c_api_shared_lib PRIVATE -Wl,-all_load)',
        'target_link_options(litert_runtime_c_api_shared_lib PRIVATE\n'
        '      -Wl,-dead_strip\n'
        f'      "-Wl,-exported_symbols_list,{txt}"\n'
        + ''.join(f'      -Wl,-u,_{s}\n' for s in symbols)
        + '  )',
        cmake,
    )

    # Windows: export the bound functions. link.exe only pulls in the objects
    # which define them, and /OPT:REF (the default for release builds) drops
    # unreferenced functions.
    text = replace_once(
        text,
        '${CMAKE_CURRENT_SOURCE_DIR}/windows_exported_symbols.def)',
        f'"{deff}")',
        cmake,
    )

    # Linux and Android: no --whole-archive, a group instead so that the
    # order of the archives does not matter, and our version script.
    text = replace_once(
        text,
        '        -Wl,--whole-archive\n'
        '        ${_litert_runtime_c_api_private_archives}\n'
        '        ${_litert_runtime_c_api_public_deps}\n'
        '        -Wl,--no-whole-archive)',
        '        -Wl,--start-group\n'
        '        ${_litert_runtime_c_api_private_archives}\n'
        '        ${_litert_runtime_c_api_public_deps}\n'
        '        -Wl,--end-group)\n'
        '  target_link_options(litert_runtime_c_api_shared_lib PRIVATE\n'
        '      -Wl,--gc-sections\n'
        + ''.join(f'      -Wl,-u,{s}\n' for s in symbols)
        + '  )',
        cmake,
    )
    text = replace_once(
        text,
        '"-Wl,--version-script=${PROJECT_SOURCE_DIR}/build_common/export_litert_runtime_cmake_linux.lds")',
        f'"-Wl,--version-script={lds}")',
        cmake,
    )
    text = replace_once(
        text,
        'LINK_DEPENDS "${PROJECT_SOURCE_DIR}/build_common/export_litert_runtime_cmake_linux.lds")',
        f'LINK_DEPENDS "{lds}")',
        cmake,
    )
    cmake.write_text(text)
    print(f'Patched {cmake} to export {len(symbols)} functions.')

    # The runtime links the OpenGL framework on all Apple platforms, but iOS
    # has none, and the CPU-only build does not use OpenGL.
    runtime = source / 'litert' / 'runtime' / 'CMakeLists.txt'
    original = runtime.with_name('CMakeLists.txt.orig')
    if not original.exists():
        original.write_text(runtime.read_text())
    runtime.write_text(
        replace_once(
            original.read_text(),
            '"-framework Metal" "-framework Foundation" "-framework OpenGL")',
            '"-framework Metal" "-framework Foundation")',
            runtime,
        )
    )


if __name__ == '__main__':
    main()
