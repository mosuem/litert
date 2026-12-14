# Releasing litert

New LiteRT releases, the prebuilt libraries, and new versions of the package on
pub.dev are all handled by GitHub Actions. Nothing needs to be done by hand as
long as the checks pass.

## Prebuilt libraries

`artifacts-build.yml` builds `libLiteRt` from the pinned LiteRT source release
(`LITERT_VERSION` and `LITERT_COMMIT`) with CMake for 13 targets: Android
`arm`, `arm64`, `riscv64` and `x64`, iOS `arm64` and the `arm64` and `x64`
simulators, Linux `arm64` and `x64` (in a `manylinux_2_28` container), macOS
`arm64` and `x64`, and Windows `arm64` and `x64`. Linux `x64` is compiled with
clang, as GCC makes a convolution kernel of XNNPACK about 2x slower there, see
`.github/scripts/use_clang.sh`.

These libraries support the CPU only. The nine targets for which upstream
LiteRT has a GPU accelerator also get `libLiteRt-accelerated-<target>`, built
with GPU and NPU support, and a copy of that accelerator, which
`.github/scripts/fetch_accelerators.py` takes from the LiteRT release of
Google: WebGPU for Linux and Windows x64 from the `ai-edge-litert` wheels,
Metal for macOS arm64 and iOS from `LiteRtMetalAccelerator.xcframework.zip`,
and OpenCL and OpenGL for Android from the `litert-gpu` AAR. The license and
third-party notices of the AAR are added to the release as
`LICENSE-litert-gpu.txt` and `THIRD_PARTY_NOTICE-litert-gpu.txt`. That makes
31 libraries, two notices, and a `SHA256SUMS.txt`.

By default, the build hook bundles `libLiteRt-accelerated-<target>` without
the accelerator, so that another package can bundle one. With
`accelerator: gpu` it bundles the accelerator as well, and with
`accelerator: cpu` the CPU-only library, which is also what the four targets
without a GPU accelerator get.

`.github/scripts/patch_litert.py` changes
the upstream link of the library from `--whole-archive` (`-all_load` on Apple)
to `--gc-sections` (`-dead_strip`) with an export list of exactly the functions
of the Dart bindings. With `-O2` and per-function sections, the linux-x64
library is 8.0 MB, compared to 9.5 MB for the official one and 11.2 MB for the
upstream CMake build without GPU support. In a test with the same object
files, exporting only the 79 functions that `package:litert/litert.dart` uses
made it 2% smaller, and only the four needed to run a model 2.5%, as the
kernels are all reachable through the op resolver. So there is no link hook
for tree-shaking.

On pull requests which touch the native build, it only builds and tests them:
a C smoke test runs a model on Linux, macOS and in the iOS simulators, also on
the GPU with Metal on macOS arm64 and with WebGPU on Mesa's software Vulkan
driver on Linux, and the examples run through the build hook in `local` mode
on all six desktop targets. The `gpu` job of `ci.yml` runs `test/gpu_test.dart`
with the pinned libraries of `accelerator: gpu` on Linux and macOS, and the
other tests on the CPU on Windows, where WebGPU does not work on the runners. On `main`, it publishes them as an immutable
`binaries-<LiteRT version>-<date>-<commit>` release and opens a pull request
which pins their tag and hashes in `lib/src/hook_helpers/hashes.dart`.

`ci.yml` fails for a release version whose pinned libraries were not built from
the LiteRT version that `artifacts-build.yml` pins.

## Updates and releases

1. Every six hours and after each push to `main`, `upstream-update.yml` checks
   for a new LiteRT release (`v<major>.<minor>.<patch>` tags of
   google-ai-edge/LiteRT, other releases such as `litert-quantizer-*` are
   ignored). If there is one, it opens a pull request which updates
   `LITERT_VERSION` and `LITERT_COMMIT` in `artifacts-build.yml` and the
   changelog. If the C API changed, the pull request needs the updated headers
   and bindings, see [CONTRIBUTING.md](CONTRIBUTING.md).
2. Once that is merged, `artifacts-build.yml` publishes the new libraries and
   opens the pin pull request.
3. Once the pin pull request is merged, `release.yml` opens a pull request
   which turns the `-wip` version into a release version.
4. Once that is merged, `release.yml` tags `v<version>`, and `publish.yaml`
   publishes the tag to pub.dev with pub.dev's automated publishing.

All of these bot pull requests merge themselves once the required checks pass.
Jobs which GitHub cancels because no runner picked them up are re-run by
`rerun-cancelled.yml`.

To release other changes, run `release.yml` by hand. To update to a specific
LiteRT version, run `upstream-update.yml` by hand with that version.

## Setup

- The `PR_TOKEN` repository secret holds a fine-grained token with contents,
  pull-requests, and workflows write access. Pull requests and tags created
  with the default `GITHUB_TOKEN` do not trigger other workflows and cannot be
  auto-merged, and the update pull request edits a workflow file.
- Auto-merge is enabled in the repository settings.
- Automated publishing is enabled on the pub.dev admin page of `litert`, for
  the repository `mosuem/litert` and the tag pattern `v{{version}}`.
