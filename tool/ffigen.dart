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
      commentType: const CommentType(CommentStyle.any, CommentLength.full),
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

  final file = File.fromUri(bindings);
  file.writeAsStringSync(_cleanDocComments(file.readAsStringSync()));
}

final _docLine = RegExp(r'^(\s*)///(.*)$');

/// Lint suppressions and separator lines from the C headers, which are not
/// useful as dartdoc.
final _noise = RegExp(r'^\s*(NOLINT\S*|=+)\s*$');

/// Removes [_noise] lines from the doc comments copied from the C headers, and
/// trims empty lines at the start and end of each doc comment.
String _cleanDocComments(String source) {
  final output = <String>[];
  final block = <String>[];
  void flush() {
    final kept = block.where((line) {
      final text = _docLine.firstMatch(line)!.group(2)!;
      return !_noise.hasMatch(text);
    }).toList();
    bool isEmpty(String line) =>
        _docLine.firstMatch(line)!.group(2)!.trim().isEmpty;
    while (kept.isNotEmpty && isEmpty(kept.first)) {
      kept.removeAt(0);
    }
    while (kept.isNotEmpty && isEmpty(kept.last)) {
      kept.removeLast();
    }
    final lines = <String>[];
    for (var i = 0; i < kept.length; i++) {
      if (i > 0 && isEmpty(kept[i]) && isEmpty(kept[i - 1])) continue;
      lines.add(kept[i]);
    }
    output.addAll(_escapeBrackets(lines));
    block.clear();
  }

  for (final line in source.split('\n')) {
    if (_docLine.hasMatch(line)) {
      block.add(line);
    } else {
      flush();
      output.add(line);
    }
  }
  flush();
  return output.join('\n');
}

final _reference = RegExp(r'^[A-Za-z_]\w*(\.\w+)*$');

/// Escapes square brackets in the doc comment [lines] which dartdoc would
/// otherwise read as unresolvable references, such as `[offset, size]`.
///
/// Brackets inside code spans and around plain identifiers are kept.
List<String> _escapeBrackets(List<String> lines) {
  if (lines.isEmpty) return lines;
  final prefixes = <String>[];
  final texts = <String>[];
  for (final line in lines) {
    final match = _docLine.firstMatch(line)!;
    prefixes.add('${match.group(1)}///');
    texts.add(match.group(2)!);
  }
  final text = texts.join('\n');
  final result = StringBuffer();
  var inCode = false;
  for (var i = 0; i < text.length; i++) {
    final char = text[i];
    if (char == '`') {
      inCode = !inCode;
    } else if (char == '[' && !inCode) {
      final end = text.indexOf(']', i);
      final isLink = end != -1 && text.startsWith('(', end + 1);
      if (end != -1 &&
          !isLink &&
          !_reference.hasMatch(text.substring(i + 1, end))) {
        result.write('\\[${text.substring(i + 1, end)}\\]');
        i = end;
        continue;
      }
    }
    result.write(char);
  }
  final escaped = result.toString().split('\n');
  return [for (var i = 0; i < escaped.length; i++) prefixes[i] + escaped[i]];
}
