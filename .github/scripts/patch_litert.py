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


# External accelerator plugins (such as custom Core ML / NPU delegates)
# register themselves at runtime through LiteRT's C accelerator-registration
# API and re-register the built-in XNNPACK CPU accelerator definition for
# ordering. Export these alongside the Dart-bound C API functions.
EXTRA_FUNCTION_EXPORTS = (
    'LiteRtCreateAccelerator',
    'LiteRtDestroyAccelerator',
    'LiteRtRegisterAccelerator',
    'LiteRtSetAcceleratorGetHardwareSupport',
    'LiteRtSetAcceleratorGetName',
    'LiteRtSetAcceleratorGetVersion',
    'LiteRtSetDelegateFunction',
    'LiteRtSetIsAcceleratorDelegateResponsibleForJitCompilation',
    'LiteRtWrapDelegate',
)
EXTRA_DATA_EXPORTS = (
    'LiteRtStaticLinkedAcceleratorXnnpackDef',
)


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
    data_exports = set(EXTRA_DATA_EXPORTS)
    symbols = sorted(
        set(bound_functions(bindings))
        | set(EXTRA_FUNCTION_EXPORTS)
        | data_exports
    )

    (out / 'symbols.txt').write_text(''.join(f'{s}\n' for s in symbols))
    (out / 'exports.lds').write_text(
        '{\n  global:\n'
        + ''.join(f'    {s};\n' for s in symbols)
        + '  local:\n    *;\n};\n'
    )
    (out / 'exports.txt').write_text(''.join(f'_{s}\n' for s in symbols))
    (out / 'exports.def').write_text(
        'EXPORTS\n'
        + ''.join(
            f'    {s} DATA\n' if s in data_exports else f'    {s}\n'
            for s in symbols
        )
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
    # iOS has no OpenGL framework, and Apple targets use Metal rather than
    # OpenGL even when LITERT_ENABLE_GPU=ON.
    text = replace_once(
        text,
        'INTERFACE "-framework Metal" "-framework Foundation" "-framework OpenGL")',
        'INTERFACE "-framework Metal" "-framework Foundation")',
        cmake,
    )
    text = replace_once(
        text,
        '  if(APPLE)\n'
        '    target_link_libraries(litert_runtime_c_api_shared_lib PRIVATE "-framework OpenGL")',
        '  if(APPLE)\n'
        '    # OpenGL is absent on iOS; Apple GPU builds use Metal instead.\n'
        '    target_link_libraries(litert_runtime_c_api_shared_lib PRIVATE "-framework Metal" "-framework Foundation")',
        cmake,
    )
    # ahwb_wrapper.cc loads libnativewindow.so via dlopen at runtime; linking
    # -lnativewindow breaks Android API 24 builds where the NDK stub does not
    # exist yet (it was added in API 26).
    text = replace_once(
        text,
        'target_link_libraries(litert_runtime_c_api_static INTERFACE ${LOG_LIB} log nativewindow ${ANDROID_EGL_LIB} ${ANDROID_GLESV3_LIB} ${ANDROID_GLESV2_LIB})',
        'target_link_libraries(litert_runtime_c_api_static INTERFACE ${LOG_LIB} log ${ANDROID_EGL_LIB} ${ANDROID_GLESV3_LIB} ${ANDROID_GLESV2_LIB})',
        cmake,
    )
    text = replace_once(
        text,
        'target_link_libraries(litert_runtime_c_api_shared_lib PRIVATE ${LOG_LIB} log nativewindow ${ANDROID_EGL_LIB} ${ANDROID_GLESV3_LIB} ${ANDROID_GLESV2_LIB})',
        'target_link_libraries(litert_runtime_c_api_shared_lib PRIVATE ${LOG_LIB} log ${ANDROID_EGL_LIB} ${ANDROID_GLESV3_LIB} ${ANDROID_GLESV2_LIB})',
        cmake,
    )
    cmake.write_text(text)
    print(f'Patched {cmake} to export {len(symbols)} functions.')

    # The runtime links the OpenGL framework on all Apple platforms, but iOS
    # has none, and the CPU-only build does not use OpenGL. Likewise, Android
    # loads libnativewindow.so via dlopen so linking it directly blocks API 24.
    runtime = source / 'litert' / 'runtime' / 'CMakeLists.txt'
    original = runtime.with_name('CMakeLists.txt.orig')
    if not original.exists():
        original.write_text(runtime.read_text())
    runtime_text = replace_once(
        original.read_text(),
        '"-framework Metal" "-framework Foundation" "-framework OpenGL")',
        '"-framework Metal" "-framework Foundation")',
        runtime,
    )
    runtime_text = replace_once(
        runtime_text,
        'target_link_libraries(litert_runtime PUBLIC ${LOG_LIB} nativewindow ${ANDROID_EGL_LIB} ${ANDROID_GLESV3_LIB})',
        'target_link_libraries(litert_runtime PUBLIC ${LOG_LIB} ${ANDROID_EGL_LIB} ${ANDROID_GLESV3_LIB})',
        runtime,
    )
    runtime.write_text(runtime_text)

    # Make GPU accelerator discovery work out of the box across Dart and
    # Flutter native-asset layouts without requiring callers to pass
    # kLiteRtEnvOptionTagRuntimeLibraryDir:
    # - On iOS and macOS, Flutter packages bundled code assets as
    #   Frameworks/<Name>.framework/<Name>, whereas pure Dart places bare
    #   dylibs side by side. Adding @rpath entries lets dyld resolve both
    #   layouts (via the app's Frameworks rpath and libLiteRt's @loader_path).
    # - On Windows, LoadLibraryA does not search libLiteRt.dll's own directory
    #   (e.g. .dart_tool/hooks_runner/shared/... during `dart run`), so resolve
    #   libLiteRt.dll's directory via GetModuleHandleExA when no explicit
    #   runtime_lib_path was configured.
    gpu_registry = (
        source / 'litert' / 'runtime' / 'accelerators' / 'gpu_registry.cc'
    )
    original_gpu = gpu_registry.with_name('gpu_registry.cc.orig')
    if not original_gpu.exists():
        original_gpu.write_text(gpu_registry.read_text())
    gpu_text = original_gpu.read_text()
    gpu_text = replace_once(
        gpu_text,
        '#include "litert/runtime/accelerators/registration_helper.h"\n',
        '#include "litert/runtime/accelerators/registration_helper.h"\n'
        '#if defined(LITERT_WINDOWS_OS)\n'
        '#include <windows.h>\n'
        '#endif\n',
        gpu_registry,
    )
    gpu_text = replace_once(
        gpu_text,
        '#elif TARGET_OS_IPHONE\n'
        '#if LITERT_HAS_METAL_SUPPORT\n'
        '      "libLiteRtMetalAccelerator" SO_EXT,\n'
        '      // Inside an Apple framework bundle the executable is named after the\n'
        '      // bundle, so the accelerator ships as\n'
        '      // LiteRtMetalAccelerator.framework/LiteRtMetalAccelerator.\n'
        '      "LiteRtMetalAccelerator",\n'
        '#endif  // LITERT_HAS_METAL_SUPPORT',
        '#elif TARGET_OS_IPHONE\n'
        '#if LITERT_HAS_METAL_SUPPORT\n'
        '      "libLiteRtMetalAccelerator" SO_EXT,\n'
        '      "@rpath/LiteRtMetalAccelerator.framework/LiteRtMetalAccelerator",\n'
        '      "@rpath/libLiteRtMetalAccelerator" SO_EXT,\n'
        '      "LiteRtMetalAccelerator.framework/LiteRtMetalAccelerator",\n'
        '      // Inside an Apple framework bundle the executable is named after the\n'
        '      // bundle, so the accelerator ships as\n'
        '      // LiteRtMetalAccelerator.framework/LiteRtMetalAccelerator.\n'
        '      "LiteRtMetalAccelerator",\n'
        '#endif  // LITERT_HAS_METAL_SUPPORT',
        gpu_registry,
    )
    gpu_text = replace_once(
        gpu_text,
        '#if LITERT_HAS_METAL_SUPPORT\n'
        '      "libLiteRtMetalAccelerator" SO_EXT,\n'
        '      // As on iOS, the macOS framework bundle ships the accelerator as\n'
        '      // LiteRtMetalAccelerator.framework/LiteRtMetalAccelerator.\n'
        '      "LiteRtMetalAccelerator",\n'
        '#endif  // LITERT_HAS_METAL_SUPPORT',
        '#if LITERT_HAS_METAL_SUPPORT\n'
        '      "libLiteRtMetalAccelerator" SO_EXT,\n'
        '      "@rpath/LiteRtMetalAccelerator.framework/LiteRtMetalAccelerator",\n'
        '      "@rpath/libLiteRtMetalAccelerator" SO_EXT,\n'
        '      "LiteRtMetalAccelerator.framework/LiteRtMetalAccelerator",\n'
        '      // As on iOS, the macOS framework bundle ships the accelerator as\n'
        '      // LiteRtMetalAccelerator.framework/LiteRtMetalAccelerator.\n'
        '      "LiteRtMetalAccelerator",\n'
        '#endif  // LITERT_HAS_METAL_SUPPORT',
        gpu_registry,
    )
    gpu_text = replace_once(
        gpu_text,
        '    if (option.has_value() && option->type == kLiteRtAnyTypeString) {\n'
        '      runtime_lib_path = option->str_value;\n'
        '    }\n',
        '    if (option.has_value() && option->type == kLiteRtAnyTypeString) {\n'
        '      runtime_lib_path = option->str_value;\n'
        '    }\n'
        '#if defined(LITERT_WINDOWS_OS)\n'
        '    if (runtime_lib_path.empty()) {\n'
        '      HMODULE self_module = nullptr;\n'
        '      if (GetModuleHandleExA(\n'
        '              GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |\n'
        '                  GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,\n'
        '              reinterpret_cast<LPCSTR>(&RegisterGpuAccelerator),\n'
        '              &self_module)) {\n'
        '        std::string module_path(4096, \'\\0\');\n'
        '        DWORD length = GetModuleFileNameA(\n'
        '            self_module, module_path.data(),\n'
        '            static_cast<DWORD>(module_path.size()));\n'
        '        if (length > 0 && length < module_path.size()) {\n'
        '          module_path.resize(length);\n'
        '          runtime_lib_path = std::filesystem::path(module_path).parent_path();\n'
        '        }\n'
        '      }\n'
        '    }\n'
        '#endif  // defined(LITERT_WINDOWS_OS)\n',
        gpu_registry,
    )
    gpu_registry.write_text(gpu_text)


if __name__ == '__main__':
    main()
