// Copyright (c) 2026, Moritz and litert Dart package contributors.
// Licensed under the Apache License, Version 2.0 (see LICENSE).

// Smoke test for a prebuilt libLiteRt: loads it at runtime, compiles
// example/add_simple.tflite (out = in + in on a 2x2 float32 tensor) for the
// CPU (or with `gpu`, for the GPU only), runs it and checks the result.
//
// Usage: smoke_test <libLiteRt> <add_simple.tflite> [cpu|gpu]
//
// Build against the C headers in third_party/headers, for example:
//   cc -I third_party/headers -o smoke_test .github/scripts/smoke_test.c -ldl

#include <dlfcn.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litert_c_api.h"

static void* library;

static void* load(const char* name) {
  void* symbol = dlsym(library, name);
  if (symbol == NULL) {
    fprintf(stderr, "Missing symbol %s: %s\n", name, dlerror());
    exit(1);
  }
  return symbol;
}

#define LOAD(name) __typeof__(&name) p##name = load(#name)

#define CHECK(call)                                              \
  do {                                                           \
    LiteRtStatus status_ = (call);                               \
    if (status_ != kLiteRtStatusOk) {                            \
      fprintf(stderr, "%s failed with status %d\n", #call,       \
              (int)status_);                                     \
      exit(1);                                                   \
    }                                                            \
  } while (0)

int main(int argc, char** argv) {
  if (argc != 3 && argc != 4) {
    fprintf(stderr, "Usage: %s <libLiteRt> <add_simple.tflite> [cpu|gpu]\n",
            argv[0]);
    return 2;
  }
  const char* accelerator = argc == 4 ? argv[3] : "cpu";
  LiteRtHwAcceleratorSet accelerators;
  if (strcmp(accelerator, "cpu") == 0) {
    accelerators = kLiteRtHwAcceleratorCpu;
  } else if (strcmp(accelerator, "gpu") == 0) {
    // No CPU fallback, so this fails unless the GPU accelerator loads.
    accelerators = kLiteRtHwAcceleratorGpu;
  } else {
    fprintf(stderr, "Unknown accelerator %s\n", accelerator);
    return 2;
  }
  library = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  if (library == NULL) {
    fprintf(stderr, "dlopen(%s) failed: %s\n", argv[1], dlerror());
    return 1;
  }

  LOAD(LiteRtCreateEnvironment);
  LOAD(LiteRtCreateModelFromFile);
  LOAD(LiteRtCreateOptions);
  LOAD(LiteRtSetOptionsHardwareAccelerators);
  LOAD(LiteRtCreateCompiledModel);
  LOAD(LiteRtGetModelSignature);
  LOAD(LiteRtGetSignatureInputTensorByIndex);
  LOAD(LiteRtGetRankedTensorType);
  LOAD(LiteRtGetCompiledModelInputBufferRequirements);
  LOAD(LiteRtGetTensorBufferRequirementsBufferSize);
  LOAD(LiteRtCreateManagedTensorBuffer);
  LOAD(LiteRtLockTensorBuffer);
  LOAD(LiteRtUnlockTensorBuffer);
  LOAD(LiteRtRunCompiledModel);
  LOAD(LiteRtDestroyTensorBuffer);
  LOAD(LiteRtDestroyCompiledModel);
  LOAD(LiteRtDestroyOptions);
  LOAD(LiteRtDestroyModel);
  LOAD(LiteRtDestroyEnvironment);

  LiteRtEnvironment env;
  CHECK(pLiteRtCreateEnvironment(0, NULL, &env));
  LiteRtModel model;
  CHECK(pLiteRtCreateModelFromFile(env, argv[2], &model));
  LiteRtOptions options;
  CHECK(pLiteRtCreateOptions(&options));
  CHECK(pLiteRtSetOptionsHardwareAccelerators(options, accelerators));
  LiteRtCompiledModel compiled;
  CHECK(pLiteRtCreateCompiledModel(env, model, options, &compiled));

  // The input and the output have the same type and size.
  LiteRtSignature signature;
  CHECK(pLiteRtGetModelSignature(model, 0, &signature));
  LiteRtTensor tensor;
  CHECK(pLiteRtGetSignatureInputTensorByIndex(signature, 0, &tensor));
  LiteRtRankedTensorType type;
  CHECK(pLiteRtGetRankedTensorType(tensor, &type));
  LiteRtTensorBufferRequirements requirements;
  CHECK(pLiteRtGetCompiledModelInputBufferRequirements(compiled, 0, 0,
                                                       &requirements));
  size_t size;
  CHECK(pLiteRtGetTensorBufferRequirementsBufferSize(requirements, &size));
  if (size != 4 * sizeof(float)) {
    fprintf(stderr, "Unexpected buffer size %zu\n", size);
    return 1;
  }

  LiteRtTensorBuffer input, output;
  CHECK(pLiteRtCreateManagedTensorBuffer(env, kLiteRtTensorBufferTypeHostMemory,
                                         &type, size, &input));
  CHECK(pLiteRtCreateManagedTensorBuffer(env, kLiteRtTensorBufferTypeHostMemory,
                                         &type, size, &output));
  const float values[4] = {1.0f, 2.0f, 3.0f, 4.0f};
  void* memory;
  CHECK(pLiteRtLockTensorBuffer(input, &memory, kLiteRtTensorBufferLockModeWrite));
  memcpy(memory, values, sizeof(values));
  CHECK(pLiteRtUnlockTensorBuffer(input));

  CHECK(pLiteRtRunCompiledModel(compiled, 0, 1, &input, 1, &output));

  CHECK(pLiteRtLockTensorBuffer(output, &memory, kLiteRtTensorBufferLockModeRead));
  float result[4];
  memcpy(result, memory, sizeof(result));
  CHECK(pLiteRtUnlockTensorBuffer(output));
  for (int i = 0; i < 4; i++) {
    if (fabsf(result[i] - 2.0f * values[i]) > 1e-6f) {
      fprintf(stderr, "result[%d] = %f, expected %f\n", i, result[i],
              2.0f * values[i]);
      return 1;
    }
  }
  printf("add_simple([1, 2, 3, 4]) = [%g, %g, %g, %g]\n", result[0], result[1],
         result[2], result[3]);

  pLiteRtDestroyTensorBuffer(output);
  pLiteRtDestroyTensorBuffer(input);
  pLiteRtDestroyCompiledModel(compiled);
  pLiteRtDestroyOptions(options);
  pLiteRtDestroyModel(model);
  pLiteRtDestroyEnvironment(env);
  printf("Smoke test passed for %s on the %s\n", argv[1], accelerator);
  return 0;
}
