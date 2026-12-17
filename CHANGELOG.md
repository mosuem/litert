## 0.1.8-wip

- Update the prebuilt libraries to LiteRT [2.5.0](https://github.com/google-ai-edge/LiteRT/releases/tag/v2.5.0).
- Use the prebuilt libraries of `binaries-2.5.0-20261217-c345e53696b7`.

## 0.1.7

- Pass `CompiledModelOptions.cpuOptions` to LiteRT under both identifiers which
  it has used for the CPU options, `xnnpack` and `cpu_options`. LiteRT 2.4.0
  and 2.4.1 read `cpu_options`, and LiteRT 2.4.2 reads `xnnpack` again, where
  the CPU options such as `numThreads` would have been ignored without an
  error.
- Pass an entry of `opaqueOptions` for only one of these identifiers under
  both, and throw an `ArgumentError` when `opaqueOptions` has one of them while
  `cpuOptions` is set.
- Bundle the `libLiteRt` with GPU and NPU support by default, on the targets
  which have one, so that it can load a GPU accelerator which another package
  bundles. It is 0.6 to 1.2 MB larger than the CPU-only library. Set
  `accelerator: cpu` to bundle the CPU-only library as before.
  `accelerator: gpu` still bundles the GPU accelerator as well.
- Add `EnvironmentOptions.acceleratorsToRegister`, and only register the
  accelerators a model is compiled for in the environments which
  `CompiledModel.fromFile` and `fromBuffer` create. With the default library,
  an environment which registers the GPU and the NPU looks for their
  accelerators, which takes a few milliseconds, and LiteRT logs two warnings
  if there are none. Compiling another model with the `environment` of such a
  model now fails for accelerators which that model was not compiled for.
  Create the environment yourself with those accelerators instead.

## 0.1.6

- Export LiteRT's C accelerator-registration symbols and
  `LiteRtStaticLinkedAcceleratorXnnpackDef` so external accelerator plugins can
  register against `libLiteRt`, and lower Android `arm`, `arm64`, and `x64`
  builds to API 24.
- Document how to stage `dxcompiler.dll` and `dxil.dll` for WebGPU on Windows,
  and expand GPU CI coverage across Windows, iOS simulator, Apple frameworks,
  and Android emulator.
- Build the prebuilt Linux `x64` libraries with clang instead of GCC. GCC
  compiled a convolution kernel of XNNPACK so that models such as yolov8n took
  about 2x as long on CPUs without AVX-512 as with the official LiteRT
  libraries.
- Use the prebuilt libraries of `binaries-2.4.1-20261211-aa3e8fd93a3a`.

## 0.1.5

- Add the `accelerator: gpu` user-define, which bundles a `libLiteRt` with GPU
  support and the GPU accelerator of upstream LiteRT, for running models with
  `Accelerator.gpu`: WebGPU on Linux and Windows `x64`, Metal on macOS `arm64`
  and iOS, and OpenCL or OpenGL on Android. The default stays CPU only.
- Use the prebuilt libraries of `binaries-2.4.1-20261209-689dac1adfdb`.

## 0.1.4

- Build the prebuilt libraries from the LiteRT sources instead of downloading
  the official ones, and download them from the GitHub releases of this
  package. They support the CPU only and export only the functions of the
  bindings, which makes them smaller.
- Add prebuilt libraries for macOS `x64`, the `x64` iOS simulator, and Android
  `riscv64`.
- Use the prebuilt libraries of `binaries-2.4.1-20261207-2613699743a3`.

## 0.1.3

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
