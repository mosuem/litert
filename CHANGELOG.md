## 0.1.3-wip

- Move `path` to `dev_dependencies`, as only the tests and tools use it.
- Copy the documentation comments of the LiteRT C headers into the generated
  bindings in `package:litert/ffi.dart`.

## 0.1.2

- Add more examples, and benchmark results against Python LiteRT and NumPy to the README.

## 0.1.1

- Publish via GitHub Actions automated publishing.

## 0.1.0

- Initial release wrapping LiteRT (`libLiteRt`) 2.4.1.
- Raw FFI bindings for the LiteRT CompiledModel C API in
  `package:litert/ffi.dart`.
- High-level API in `package:litert/litert.dart` with `CompiledModel`,
  `CompiledModelOptions`, `CpuOptions`, `TensorBuffer`, signature and tensor
  metadata inspection, quantization parameters, dynamic input resizing, one-shot
  helpers (`runFloat32`, `runBytes`), and zero-copy reusable buffers
  (`withLockedBytes`, `run`).
- Native assets build hook with `fetch`, `system`, and `local` modes, shipping
  official prebuilt binaries verified against pinned SHA-256 digests for 10
  targets (Android, iOS, Linux, macOS arm64, and Windows).
