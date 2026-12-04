// Copyright 2026, Moritz and litert Dart package contributors.
// Licensed under the Apache License, Version 2.0 (see LICENSE).
//
// Umbrella header for generating LiteRT v2.4.1 C API FFI bindings.

#ifndef LITERT_C_API_UMBRELLA_H_
#define LITERT_C_API_UMBRELLA_H_

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "litert/c/litert_common.h"
#include "litert/c/litert_any.h"

// dart:ffi does not support C bitfields; ffigen turns any struct containing a
// bitfield (and any struct embedding it, such as LiteRtRankedTensorType) into
// ffi.Opaque.
//
// Upstream litert/c/litert_layout.h defines:
//   typedef struct {
//     unsigned int rank : 7;
//     unsigned int has_strides : 1;
//     int32_t dimensions[LITERT_TENSOR_MAX_RANK];
//     uint32_t strides[LITERT_TENSOR_MAX_RANK];
//   } LiteRtLayout;
// and enforces across GCC/Clang/MSVC (issue google-ai-edge/LiteRT#7459):
//   sizeof(LiteRtLayout) == 68
//   offsetof(LiteRtLayout, dimensions) == 4
//   offsetof(LiteRtLayout, strides) == 36
//
// On all little-endian targets (every supported Dart architecture), both
// `unsigned int` bitfields pack into a single 32-bit storage unit at offset 0:
//   rank        = rank_and_has_strides & 0x7F
//   has_strides = (rank_and_has_strides & 0x80) != 0
//
// Pre-define the include guard of litert/c/litert_layout.h so the vendored
// upstream header remains untouched while ffigen emits concrete ffi.Struct
// layouts for LiteRtLayout (68 bytes) and LiteRtRankedTensorType (72 bytes).
#define ODML_LITERT_LITERT_C_LITERT_LAYOUT_H_
#define LITERT_TENSOR_MAX_RANK 8

typedef struct {
  // Bitfield storage unit: bits [6:0] = rank, bit [7] = has_strides.
  uint32_t rank_and_has_strides;
  int32_t dimensions[LITERT_TENSOR_MAX_RANK];
  uint32_t strides[LITERT_TENSOR_MAX_RANK];
} LiteRtLayout;

#if defined(__cplusplus)
#define LITERT_UMBRELLA_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#else
#define LITERT_UMBRELLA_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#endif

LITERT_UMBRELLA_STATIC_ASSERT(sizeof(LiteRtLayout) == 68,
                              "LiteRtLayout size mismatch");
LITERT_UMBRELLA_STATIC_ASSERT(offsetof(LiteRtLayout, dimensions) == 4,
                              "LiteRtLayout dimensions offset mismatch");
LITERT_UMBRELLA_STATIC_ASSERT(offsetof(LiteRtLayout, strides) == 36,
                              "LiteRtLayout strides offset mismatch");

#include "litert/c/litert_model_types.h"

LITERT_UMBRELLA_STATIC_ASSERT(sizeof(LiteRtRankedTensorType) == 72,
                              "LiteRtRankedTensorType size mismatch");
LITERT_UMBRELLA_STATIC_ASSERT(offsetof(LiteRtRankedTensorType, layout) == 4,
                              "LiteRtRankedTensorType layout offset mismatch");

#include "litert/c/litert_environment_options.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/c/litert_options.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/c/litert_tensor_buffer_requirements.h"
#include "litert/c/litert_tensor_buffer.h"
#include "litert/c/litert_event_type.h"
#include "litert/c/litert_event.h"
#include "litert/c/litert_metrics.h"
#include "litert/c/litert_profiler_event.h"
#include "litert/c/litert_profiler.h"
#include "litert/c/litert_compiled_model.h"
#include "litert/c/litert_custom_op_kernel.h"
#include "litert/c/litert_custom_tensor_buffer.h"
#include "litert/c/litert_op_code.h"
#include "litert/c/litert_op_options.h"
#include "litert/c/litert_builder.h"
#include "litert/c/litert_platform_support.h"

#endif  // LITERT_C_API_UMBRELLA_H_
