// Copyright (c) 2026, Moritz and litert Dart package contributors.
// Licensed under the Apache License, Version 2.0 (see LICENSE).

// Runs the examples, which only use the CPU, and checks what LiteRT logs.
// LiteRT writes its log to stderr, so each example runs in a process of its
// own.

import 'dart:io';

import 'package:test/test.dart';

void main() {
  // The default library looks for the GPU and NPU accelerators when an
  // environment registers them, and logs a warning for each one it does not
  // find. The examples only register the CPU.
  for (final example in [
    // Compiles without an environment.
    'litert_example.dart',
    // Create an environment with `acceleratorsToRegister`.
    'cnn_classifier_example.dart',
    'transformer_attention_example.dart',
    'dynamic_multi_signature_example.dart',
  ]) {
    test(
      '$example does not look for accelerators',
      timeout: const Timeout(Duration(minutes: 5)),
      () async {
        final result = await Process.run(Platform.resolvedExecutable, [
          'run',
          'example/$example',
        ]);
        expect(result.exitCode, equals(0), reason: '${result.stderr}');
        expect(
          result.stderr,
          isNot(contains('could not be loaded and registered')),
        );
        expect(result.stderr, isNot(contains('Attempting to load')));
      },
    );
  }
}
