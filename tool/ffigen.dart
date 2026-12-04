// Copyright 2026, Moritz and litert Dart package contributors.
// Licensed under the Apache License, Version 2.0 (see LICENSE).

/// Generates the raw FFI bindings in `lib/src/bindings/litert_bindings.g.dart`.
///
/// Run from the package root with `dart run tool/ffigen.dart`.
library;

import 'dart:io';

import 'package:ffigen/ffigen.dart';

const _preamble = '''
// Copyright 2026, Moritz and litert Dart package contributors.
// Licensed under the Apache License, Version 2.0 (see LICENSE).
''';

/// Functions declared in the LiteRT public C headers that are header-inline
/// helpers or otherwise not exported by `libLiteRt.so` / `libLiteRt.dylib` /
/// `LiteRt.dll` in LiteRT v2.4.1.
const _excludedFunctions = <String>{
  'LiteRtGetStatusString',
  'LiteRtCompareApiVersion',
  'LiteRtGetNumLayoutElements',
  'LiteRtIsSameLayout',
  'LiteRtAnyTypeToString',
  'LiteRtIsSameUnrankedTensorType',
};

/// Constant value macros to include in the generated bindings.
const _includedMacros = <String>{
  'LITERT_API_VERSION_MAJOR',
  'LITERT_API_VERSION_MINOR',
  'LITERT_API_VERSION_PATCH',
  'LITERT_HOST_MEMORY_BUFFER_ALIGNMENT',
  'LITERT_TENSOR_MAX_RANK',
};

Future<void> main() async {
  final packageRoot = Platform.script.resolve('../');
  final headers = packageRoot.resolve('third_party/headers/');
  final bindings = packageRoot.resolve(
    'lib/src/bindings/litert_bindings.g.dart',
  );

  await FfiGenerator(
    input: Input(
      entryPoints: [headers.resolve('litert_c_api.h')],
      include: (header) => header.path.startsWith(headers.path),
      compilerOptions: ['-I${headers.toFilePath()}'],
    ),
    output: Output(
      dart: DartOutput(path: bindings),
      style: const NativeExternalBindings(
        assetId: 'package:litert/src/bindings/litert_bindings.g.dart',
      ),
      preamble: _preamble,
    ),
    visitors: [
      Visitor(
        func: (node) {
          final name = node.originalName;
          node.isIncluded =
              name.startsWith('LiteRt') &&
              !name.contains('Logger') &&
              !_excludedFunctions.contains(name);
        },
        struct: (node) {
          final name = node.originalName;
          if (name.startsWith('LiteRt') || name == 'ProfiledEventData') {
            node.isIncluded = true;
          } else if (name == '_cl_mem') {
            node.name = 'ClMem';
          } else if (name == '_cl_event') {
            node.name = 'ClEvent';
          }
        },
        union: (node) {
          final name = node.originalName;
          if (name.startsWith('LiteRt')) {
            node.isIncluded = true;
          }
        },
        enumClass: (node) {
          final name = node.originalName;
          if (name.startsWith('LiteRt') || name == 'ProfiledEventSource') {
            node.isIncluded = true;
          }
          node.style = EnumStyle.intConstants;
          node.silenceWarning = true;
        },
        unnamedEnumConstant: (node) {
          if (node.originalName.startsWith('kLiteRt')) {
            node.isIncluded = true;
          }
        },
        macroConstant: (node) {
          node.isIncluded = _includedMacros.contains(node.originalName);
        },
        typealias: (node) {
          if (node.originalName.startsWith('LiteRt')) {
            node.isIncluded = TypealiasInclude.always;
          }
        },
      ),
    ],
  ).generate();
}
