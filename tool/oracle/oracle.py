#!/usr/bin/env python3
"""Differential numerical reference oracle for LiteRT conformance tests.

Runs LiteRT models via the official Python `ai_edge_litert` package (both
`CompiledModel` and `Interpreter` backends) and computes pure-NumPy analytical
reference outputs for canonical ops and synthetic conformance models.

Protocol (line-delimited JSON on stdin/stdout):
  - Reads one JSON request object per line from stdin (supporting persistent
    interactive sessions as well as single-request or batch invocations).
  - Writes one JSON response object per line to stdout and flushes immediately.
  - Also supports `--input <path>` / `-i <path>` for one-shot file requests and
    `-h` / `--help` (which does not require numpy or ai_edge_litert).

Supported operations (`"op"`):
  - `"ping"`:
      Returns `{"ok": true, "ai_edge_litert": "<ver>", "numpy": "<ver>"}`.
  - `"inspect"`:
      Inspects signatures, input/output tensor metadata, shapes, dtypes, and
      quantization parameters for a `.tflite` model via `compiled_model` or
      `interpreter`.
  - `"run"`:
      Runs inference on a `.tflite` model via `"compiled_model"` or
      `"interpreter"`, supporting named/indexed signatures, dynamic input
      resizing (`resize_inputs`), CPU options (`num_threads`, `kernel_mode`),
      and lossless little-endian base64 tensor I/O (`data_b64`).
  - `"numpy_ref"`:
      Computes pure-NumPy reference outputs (zero LiteRT calls) for canonical
      ops (`softmax`, `gelu`, `rms_norm`, `l2_norm`, `topk`, `batch_matmul`,
      `fully_connected_3d`, `conv2d_relu`, `depthwise_conv2d_relu`) and the
      synthetic conformance models (`cnn_classifier`, `dynamic_mlp`,
      `multi_signature_affine`, `quantized_int8_mlp`).
  - Batch envelope `{"batch": [req1, req2, ...]}`:
      Processes each request in order and returns `{"ok": true, "results": [...]}`.

Exit codes:
  0: Success (or clean EOF in interactive stdin mode)
  1: Request/computation error in `--input` mode
  2: CLI argument error or missing/unreadable `--input` file
  3: Missing required dependency (`numpy` or `ai_edge_litert`)
"""

from __future__ import annotations

import argparse
import base64
import json
import math
from pathlib import Path
import sys
from typing import Any, Callable

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_MISSING_DEP = 3

VALID_BACKENDS = frozenset({"compiled_model", "interpreter"})

_DEPS: dict[str, Any] | None = None


# ---------------------------------------------------------------------------
# Exceptions & Error Contract
# ---------------------------------------------------------------------------


class OracleError(Exception):
    """Structured error serializable as single-line JSON."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "ORACLE_ERROR",
        exit_code: int = EXIT_ERROR,
        op: str | None = None,
        batch_index: int | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.exit_code = exit_code
        self.op = op
        self.batch_index = batch_index

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "ok": False,
            "error": self.message,
            "code": self.code,
        }
        if self.op is not None:
            payload["op"] = self.op
        if self.batch_index is not None:
            payload["batch_index"] = self.batch_index
        return payload

    def to_json_line(self) -> str:
        return json.dumps(self.to_dict(), allow_nan=False)


class OracleValidationError(OracleError):
    """Raised when request schema or argument validation fails."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "VALIDATION_ERROR",
        op: str | None = None,
        batch_index: int | None = None,
    ) -> None:
        super().__init__(
            message,
            code=code,
            exit_code=EXIT_ERROR,
            op=op,
            batch_index=batch_index,
        )


class OracleComputationError(OracleError):
    """Raised on model load, inference, or numerical failure."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "COMPUTATION_ERROR",
        op: str | None = None,
        batch_index: int | None = None,
    ) -> None:
        super().__init__(
            message,
            code=code,
            exit_code=EXIT_ERROR,
            op=op,
            batch_index=batch_index,
        )


class OracleDependencyError(OracleError):
    """Raised when numpy or ai_edge_litert cannot be imported."""

    def __init__(self, message: str) -> None:
        super().__init__(
            message,
            code="MISSING_DEPENDENCY",
            exit_code=EXIT_MISSING_DEP,
        )


# ---------------------------------------------------------------------------
# Lazy Dependency Loading
# ---------------------------------------------------------------------------


def _load_deps() -> dict[str, Any]:
    """Import numpy and ai_edge_litert lazily so `--help` works without them."""
    global _DEPS
    if _DEPS is not None:
        return _DEPS

    missing: list[str] = []
    np_mod = None
    litert_mod = None
    cm_mod = None
    interp_mod = None
    schema_mod = None

    try:
        import numpy as np  # type: ignore[import-not-found]

        np_mod = np
    except Exception as exc:
        missing.append(f"numpy ({exc})")

    try:
        import ai_edge_litert  # type: ignore[import-not-found]
        import ai_edge_litert.compiled_model as cm  # type: ignore[import-not-found]
        import ai_edge_litert.interpreter as interp  # type: ignore[import-not-found]
        import ai_edge_litert.schema_py_generated as schema  # type: ignore[import-not-found]

        litert_mod = ai_edge_litert
        cm_mod = cm
        interp_mod = interp
        schema_mod = schema
    except Exception as exc:
        missing.append(f"ai_edge_litert ({exc})")

    if missing:
        raise OracleDependencyError(
            "Required Python dependency missing: " + "; ".join(missing)
        )

    _DEPS = {
        "np": np_mod,
        "litert": litert_mod,
        "cm": cm_mod,
        "interp": interp_mod,
        "schema": schema_mod,
    }
    return _DEPS


# ---------------------------------------------------------------------------
# JSON & Tensor Serialization Helpers
# ---------------------------------------------------------------------------


def parse_json_text(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise OracleValidationError(
            f"Invalid JSON input: {exc.msg} (line {exc.lineno}, col {exc.colno})",
            code="INVALID_JSON",
        ) from exc


def serialize_response(obj: dict[str, Any]) -> str:
    try:
        return json.dumps(obj, allow_nan=False, separators=(",", ":"))
    except ValueError as exc:
        raise OracleComputationError(
            f"Response contains non-finite value: {exc}",
            code="NON_FINITE_OUTPUT",
        ) from exc


_DTYPE_NAME_MAP = {
    "float32": "float32",
    "f32": "float32",
    "float64": "float64",
    "f64": "float64",
    "float16": "float16",
    "f16": "float16",
    "int8": "int8",
    "i8": "int8",
    "uint8": "uint8",
    "u8": "uint8",
    "int16": "int16",
    "i16": "int16",
    "uint16": "uint16",
    "u16": "uint16",
    "int32": "int32",
    "i32": "int32",
    "uint32": "uint32",
    "u32": "uint32",
    "int64": "int64",
    "i64": "int64",
    "uint64": "uint64",
    "u64": "uint64",
    "bool": "bool",
    "bool_": "bool",
}


def _resolve_np_dtype(np: Any, dtype_str: str) -> Any:
    if not isinstance(dtype_str, str):
        raise OracleValidationError(
            f"Tensor dtype must be a string, got {type(dtype_str).__name__}"
        )
    canon = _DTYPE_NAME_MAP.get(dtype_str.strip().lower())
    if canon is None:
        raise OracleValidationError(f"Unsupported tensor dtype {dtype_str!r}")
    return np.dtype(canon)


def _dtype_to_str(np: Any, dtype_obj: Any) -> str:
    dt = np.dtype(dtype_obj)
    name = dt.name
    if name == "bool":
        return "bool"
    return name


def _decode_tensor(np: Any, spec: Any, *, field: str = "input") -> Any:
    if not isinstance(spec, dict):
        raise OracleValidationError(
            f"{field} tensor spec must be an object, got {type(spec).__name__}"
        )
    dtype = _resolve_np_dtype(np, spec.get("dtype"))
    shape = spec.get("shape")
    if not isinstance(shape, list) or not all(
        isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in shape
    ):
        raise OracleValidationError(
            f"{field} 'shape' must be a list of non-negative integers, got {shape!r}"
        )

    expected_elems = 1
    for d in shape:
        expected_elems *= d

    if "data_b64" in spec and spec["data_b64"] is not None:
        b64_str = spec["data_b64"]
        if not isinstance(b64_str, str):
            raise OracleValidationError(f"{field} 'data_b64' must be a string")
        try:
            raw = base64.b64decode(b64_str.encode("ascii"), validate=True)
        except Exception as exc:
            raise OracleValidationError(
                f"{field} invalid base64 payload: {exc}"
            ) from exc
        expected_bytes = expected_elems * dtype.itemsize
        if len(raw) != expected_bytes:
            raise OracleValidationError(
                f"{field} byte length mismatch: expected {expected_bytes} bytes "
                f"for shape {shape} ({dtype.name}), got {len(raw)}"
            )
        le_dtype = dtype.newbyteorder("<") if dtype.itemsize > 1 else dtype
        arr = np.frombuffer(raw, dtype=le_dtype).astype(dtype, copy=True)
        return np.ascontiguousarray(arr.reshape(shape))

    if "data" in spec and spec["data"] is not None:
        arr = np.asarray(spec["data"], dtype=dtype)
        if list(arr.shape) != shape:
            try:
                arr = arr.reshape(shape)
            except ValueError as exc:
                raise OracleValidationError(
                    f"{field} data cannot be reshaped to {shape}: {exc}"
                ) from exc
        return np.ascontiguousarray(arr)

    raise OracleValidationError(
        f"{field} tensor must specify either 'data_b64' or 'data'"
    )


def _encode_tensor(np: Any, arr: Any, *, name: str | None = None) -> dict[str, Any]:
    arr = np.ascontiguousarray(arr)
    dt = arr.dtype
    le_dt = dt.newbyteorder("<") if dt.itemsize > 1 else dt
    raw = arr.astype(le_dt, copy=False).tobytes()
    out: dict[str, Any] = {
        "dtype": _dtype_to_str(np, dt),
        "shape": [int(d) for d in arr.shape],
        "data_b64": base64.b64encode(raw).decode("ascii"),
    }
    if name is not None:
        out["name"] = name
    return out


# ---------------------------------------------------------------------------
# FlatBuffer Quantization & Metadata Extraction
# ---------------------------------------------------------------------------


def _read_flatbuffer_quant_map(
    schema: Any, model_path: str
) -> dict[tuple[int, int], dict[str, Any]]:
    """Return {(subgraph_idx, tensor_idx): {quantization, shape_signature}}."""
    raw = Path(model_path).read_bytes()
    model = schema.Model.GetRootAs(raw, 0)
    info: dict[tuple[int, int], dict[str, Any]] = {}
    for sg_idx in range(model.SubgraphsLength()):
        sg = model.Subgraphs(sg_idx)
        for ti in range(sg.TensorsLength()):
            t = sg.Tensors(ti)
            shape_sig = (
                [int(t.ShapeSignature(j)) for j in range(t.ShapeSignatureLength())]
                if t.ShapeSignatureLength() > 0
                else [int(t.Shape(j)) for j in range(t.ShapeLength())]
            )
            q = t.Quantization()
            q_dict: dict[str, Any] | None = None
            if q is not None and (q.ScaleLength() > 0 or q.ZeroPointLength() > 0):
                scales = [float(q.Scale(j)) for j in range(q.ScaleLength())]
                zps = [int(q.ZeroPoint(j)) for j in range(q.ZeroPointLength())]
                q_dict = {
                    "scales": scales,
                    "zero_points": zps,
                    "quantized_dimension": int(q.QuantizedDimension()),
                    "scale": scales[0] if len(scales) == 1 else None,
                    "zero_point": zps[0] if len(zps) == 1 else None,
                }
            info[(sg_idx, ti)] = {
                "shape_signature": shape_sig,
                "quantization": q_dict,
            }
    return info


def _read_signature_subgraphs(schema: Any, model_path: str) -> dict[str, int]:
    """Return {signature_key: subgraph_index} from the TFLite FlatBuffer."""
    raw = Path(model_path).read_bytes()
    model = schema.Model.GetRootAs(raw, 0)
    out: dict[str, int] = {}
    for i in range(model.SignatureDefsLength()):
        sd = model.SignatureDefs(i)
        key = sd.SignatureKey().decode("utf-8") if sd.SignatureKey() else ""
        out[key] = int(sd.SubgraphIndex())
    return out


# ---------------------------------------------------------------------------
# Deterministic Synthetic Model Weights & Pure-NumPy Reference Forward Passes
# (Shared single source of truth used by `tool/generate_models.py` as well!)
# ---------------------------------------------------------------------------


def build_multi_signature_affine_weights(np: Any) -> dict[str, Any]:
    """Deterministic weights for `multi_signature_affine.tflite`."""
    # Closed-form deterministic float32 arrays (independent of RNG version).
    idx_w = np.arange(6 * 4, dtype=np.float64).reshape(6, 4)
    w_enc = (0.65 * np.sin(0.7 * idx_w + 0.3) + 0.2 * np.cos(1.1 * idx_w)).astype(
        np.float32
    )
    b_enc = np.array([0.15, -0.25, 0.35, -0.10, 0.20, -0.30], dtype=np.float32)
    scale_cst = np.array([1.5, -2.0, 0.5, 3.25], dtype=np.float32)
    return {
        "w_enc": w_enc,
        "b_enc": b_enc,
        "scale_cst": scale_cst,
    }


def build_cnn_classifier_weights(np: Any) -> dict[str, Any]:
    """Analytically designed 4-class 8x8 CNN weights for `cnn_classifier.tflite`.

    Classes:
      0: horizontal edges/stripes
      1: vertical edges/stripes
      2: checkerboard
      3: uniform bright region
    """
    # Layer 1: CONV_2D OHWI [4, 3, 3, 1], stride=1, VALID, RELU -> [1, 6, 6, 4]
    k_horiz = np.array(
        [[-1.0, -1.0, -1.0], [2.0, 2.0, 2.0], [-1.0, -1.0, -1.0]], dtype=np.float32
    ) / np.float32(6.0)
    k_vert = np.array(
        [[-1.0, 2.0, -1.0], [-1.0, 2.0, -1.0], [-1.0, 2.0, -1.0]], dtype=np.float32
    ) / np.float32(6.0)
    k_checker = np.array(
        [[1.0, -1.0, 1.0], [-1.0, 1.0, -1.0], [1.0, -1.0, 1.0]], dtype=np.float32
    ) / np.float32(5.0)
    k_uniform = np.ones((3, 3), dtype=np.float32) / np.float32(9.0)

    w1 = np.stack([k_horiz, k_vert, k_checker, k_uniform], axis=0)[
        ..., np.newaxis
    ].astype(np.float32)
    b1 = np.array([0.0, 0.0, 0.0, -0.6], dtype=np.float32)

    # Layer 3: CONV_2D OHWI [4, 3, 3, 4], stride=1, VALID, RELU -> [1, 1, 1, 4]
    # Channel-mixing matrix M[out_c, in_c] averaged over the 3x3 pooled map.
    mix = np.array(
        [
            [1.5, -0.8, -0.4, -0.5],  # horizontal
            [-0.8, 1.5, -0.4, -0.5],  # vertical
            [-0.6, -0.6, 1.5, -0.8],  # checkerboard
            [-0.8, -0.8, -0.5, 3.0],  # uniform bright
        ],
        dtype=np.float32,
    )
    w3 = np.broadcast_to(mix[:, np.newaxis, np.newaxis, :] / np.float32(9.0), (4, 3, 3, 4)).copy()
    b3 = np.zeros((4,), dtype=np.float32)

    # Layer 5: FULLY_CONNECTED [4, 4] with sharp logit scaling
    w5 = np.array(
        [
            [6.0, -0.2, -0.2, -0.2],
            [-0.2, 6.0, -0.2, -0.2],
            [-0.2, -0.2, 6.0, -0.2],
            [-0.2, -0.2, -0.2, 6.0],
        ],
        dtype=np.float32,
    )
    b5 = np.zeros((4,), dtype=np.float32)

    return {
        "w1": w1,
        "b1": b1,
        "w3": w3,
        "b3": b3,
        "w5": w5,
        "b5": b5,
    }


def build_dynamic_mlp_weights(np: Any) -> dict[str, Any]:
    """Deterministic weights for `dynamic_mlp.tflite` (8 -> 16 -> 4 + softmax)."""
    idx1 = np.arange(16 * 8, dtype=np.float64).reshape(16, 8)
    w1 = (0.45 * np.sin(0.53 * idx1 + 0.17) + 0.15 * np.cos(0.91 * idx1)).astype(
        np.float32
    )
    b1 = (0.12 * np.cos(0.6 * np.arange(16, dtype=np.float64))).astype(np.float32)

    idx2 = np.arange(4 * 16, dtype=np.float64).reshape(4, 16)
    w2 = (0.55 * np.cos(0.41 * idx2 - 0.25) + 0.18 * np.sin(0.83 * idx2)).astype(
        np.float32
    )
    b2 = np.array([0.1, -0.05, 0.08, -0.12], dtype=np.float32)
    return {"w1": w1, "b1": b1, "w2": w2, "b2": b2}


def build_quantized_int8_mlp_weights(np: Any) -> dict[str, Any]:
    """Deterministic per-tensor int8 weights & quant params for `quantized_int8_mlp.tflite`."""
    w_q = np.array(
        [
            [45, -30, 20, 15, -40, 25, -10, 35],
            [-25, 50, -35, 30, 10, -45, 20, -15],
            [15, -20, 55, -25, 35, 10, -50, 25],
            [-35, 10, -15, 45, -20, 30, 40, -55],
        ],
        dtype=np.int8,
    )
    b_q = np.array([120, -85, 40, -150], dtype=np.int32)
    return {
        "w_q": w_q,
        "b_q": b_q,
        "in_scale": 0.05,
        "in_zp": 0,
        "w_scale": 0.02,
        "w_zp": 0,
        "b_scale": 0.001,  # in_scale * w_scale
        "b_zp": 0,
        "out_scale": 0.08,
        "out_zp": -4,
    }


# ---------------------------------------------------------------------------
# Pure-NumPy Reference Operators (Zero LiteRT calls)
# ---------------------------------------------------------------------------


def _np_softmax(np: Any, x: Any, beta: float = 1.0) -> Any:
    xf = x.astype(np.float64) * float(beta)
    shifted = xf - np.max(xf, axis=-1, keepdims=True)
    ex = np.exp(shifted)
    return (ex / np.sum(ex, axis=-1, keepdims=True)).astype(np.float32)


def _np_gelu(np: Any, x: Any, approximate: bool = False) -> Any:
    xf = x.astype(np.float64)
    if approximate:
        c = math.sqrt(2.0 / math.pi)
        out = 0.5 * xf * (1.0 + np.tanh(c * (xf + 0.044715 * xf**3)))
        return out.astype(np.float32)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    flat = xf.ravel()
    erf_vals = np.fromiter(
        (math.erf(float(v) * inv_sqrt2) for v in flat),
        dtype=np.float64,
        count=flat.size,
    ).reshape(xf.shape)
    return (0.5 * xf * (1.0 + erf_vals)).astype(np.float32)


def _np_rms_norm(np: Any, x: Any, eps: float = 1e-6) -> Any:
    xf = x.astype(np.float64)
    ms = np.mean(xf * xf, axis=-1, keepdims=True)
    return (xf / np.sqrt(ms + float(eps))).astype(np.float32)


def _np_l2_norm(np: Any, x: Any, eps: float = 1e-6) -> Any:
    xf = x.astype(np.float64)
    ss = np.sum(xf * xf, axis=-1, keepdims=True)
    return (xf / np.sqrt(ss + float(eps))).astype(np.float32)


def _np_topk(np: Any, x: Any, k: int) -> tuple[Any, Any]:
    if k < 0 or k > x.shape[-1]:
        raise OracleValidationError(
            f"topk k={k} out of range for last dim {x.shape[-1]}",
            op="numpy_ref",
        )
    # Stable descending sort ensures ties break by smaller index (matching TFLite TOPK_V2).
    order = np.argsort(-x.astype(np.float64), axis=-1, kind="stable")
    idx = order[..., :k].astype(np.int32)
    vals = np.take_along_axis(x, idx, axis=-1).astype(np.float32)
    return vals, idx


def _compute_same_pad(in_size: int, eff_k: int, stride: int) -> tuple[int, int]:
    out_size = (in_size + stride - 1) // stride
    pad_total = max(0, (out_size - 1) * stride + eff_k - in_size)
    pad_before = pad_total // 2
    pad_after = pad_total - pad_before
    return pad_before, pad_after


def _np_conv2d_nhwc(
    np: Any,
    x: Any,
    w: Any,
    b: Any | None = None,
    *,
    padding: str = "VALID",
    strides: tuple[int, int] = (1, 1),
    dilations: tuple[int, int] = (1, 1),
    relu: bool = False,
) -> Any:
    """Vectorized pure-NumPy NHWC 2D convolution (weights in OHWI layout)."""
    n, ih, iw, ic = x.shape
    oc, kh, kw, wic = w.shape
    if ic != wic:
        raise OracleValidationError(
            f"conv2d channel mismatch: input C={ic}, filter C={wic}",
            op="numpy_ref",
        )
    sh, sw = strides
    dh, dw = dilations
    eff_kh = (kh - 1) * dh + 1
    eff_kw = (kw - 1) * dw + 1

    pad_mode = padding.upper()
    if pad_mode == "SAME":
        pt, pb = _compute_same_pad(ih, eff_kh, sh)
        pl, pr = _compute_same_pad(iw, eff_kw, sw)
        x_pad = np.pad(
            x.astype(np.float64), ((0, 0), (pt, pb), (pl, pr), (0, 0)), mode="constant"
        )
    elif pad_mode == "VALID":
        x_pad = x.astype(np.float64)
    else:
        raise OracleValidationError(
            f"Unsupported padding {padding!r}; expected 'SAME' or 'VALID'",
            op="numpy_ref",
        )

    _, ph, pw, _ = x_pad.shape
    oh = (ph - eff_kh) // sh + 1
    ow = (pw - eff_kw) // sw + 1

    # Gather strided patches [N, OH, OW, KH, KW, IC] via numpy stride_tricks
    s_n, s_h, s_w, s_c = x_pad.strides
    patches = np.lib.stride_tricks.as_strided(
        x_pad,
        shape=(n, oh, ow, kh, kw, ic),
        strides=(s_n, s_h * sh, s_w * sw, s_h * dh, s_w * dw, s_c),
    )
    w64 = w.astype(np.float64).reshape(oc, kh * kw * ic)
    out = patches.reshape(n * oh * ow, kh * kw * ic) @ w64.T
    out = out.reshape(n, oh, ow, oc)
    if b is not None:
        out = out + b.astype(np.float64).reshape(1, 1, 1, oc)
    if relu:
        out = np.maximum(out, 0.0)
    return out.astype(np.float32)


def _np_depthwise_conv2d_nhwc(
    np: Any,
    x: Any,
    w: Any,
    b: Any | None = None,
    *,
    padding: str = "VALID",
    strides: tuple[int, int] = (1, 1),
    dilations: tuple[int, int] = (1, 1),
    depth_multiplier: int = 1,
    relu: bool = False,
) -> Any:
    """Vectorized pure-NumPy NHWC depthwise conv2d (filter [1, KH, KW, C*M])."""
    n, ih, iw, ic = x.shape
    _, kh, kw, oc = w.shape
    if oc != ic * depth_multiplier:
        raise OracleValidationError(
            f"depthwise_conv2d channel mismatch: input C={ic}, M={depth_multiplier}, filter OC={oc}",
            op="numpy_ref",
        )
    sh, sw = strides
    dh, dw = dilations
    eff_kh = (kh - 1) * dh + 1
    eff_kw = (kw - 1) * dw + 1

    pad_mode = padding.upper()
    if pad_mode == "SAME":
        pt, pb = _compute_same_pad(ih, eff_kh, sh)
        pl, pr = _compute_same_pad(iw, eff_kw, sw)
        x_pad = np.pad(
            x.astype(np.float64), ((0, 0), (pt, pb), (pl, pr), (0, 0)), mode="constant"
        )
    elif pad_mode == "VALID":
        x_pad = x.astype(np.float64)
    else:
        raise OracleValidationError(
            f"Unsupported padding {padding!r}; expected 'SAME' or 'VALID'",
            op="numpy_ref",
        )

    _, ph, pw, _ = x_pad.shape
    oh = (ph - eff_kh) // sh + 1
    ow = (pw - eff_kw) // sw + 1

    s_n, s_h, s_w, s_c = x_pad.strides
    patches = np.lib.stride_tricks.as_strided(
        x_pad,
        shape=(n, oh, ow, kh, kw, ic),
        strides=(s_n, s_h * sh, s_w * sw, s_h * dh, s_w * dw, s_c),
    )
    # w: [kh, kw, ic, m], patches: [n, oh, ow, kh, kw, ic]
    w64 = w.astype(np.float64).reshape(kh, kw, ic, depth_multiplier)
    out = np.einsum("nhwijc,ijcm->nhwcm", patches, w64).reshape(n, oh, ow, oc)
    if b is not None:
        out = out + b.astype(np.float64).reshape(1, 1, 1, oc)
    if relu:
        out = np.maximum(out, 0.0)
    return out.astype(np.float32)


def _np_max_pool2d_nhwc(
    np: Any,
    x: Any,
    *,
    pool_size: tuple[int, int] = (2, 2),
    strides: tuple[int, int] = (2, 2),
    padding: str = "VALID",
) -> Any:
    n, ih, iw, c = x.shape
    kh, kw = pool_size
    sh, sw = strides
    if padding.upper() != "VALID":
        raise OracleValidationError(
            f"Only VALID padding supported in reference max_pool2d, got {padding!r}",
            op="numpy_ref",
        )
    oh = (ih - kh) // sh + 1
    ow = (iw - kw) // sw + 1
    x64 = x.astype(np.float64)
    s_n, s_h, s_w, s_c = x64.strides
    patches = np.lib.stride_tricks.as_strided(
        x64,
        shape=(n, oh, ow, kh, kw, c),
        strides=(s_n, s_h * sh, s_w * sw, s_h, s_w, s_c),
    )
    return np.max(patches, axis=(3, 4)).astype(np.float32)


def ref_cnn_classifier(np: Any, image: Any) -> Any:
    """Exact pure-NumPy forward pass matching `cnn_classifier.tflite`."""
    w = build_cnn_classifier_weights(np)
    h1 = _np_conv2d_nhwc(
        np, image, w["w1"], w["b1"], padding="VALID", strides=(1, 1), relu=True
    )
    h2 = _np_max_pool2d_nhwc(np, h1, pool_size=(2, 2), strides=(2, 2), padding="VALID")
    h3 = _np_conv2d_nhwc(
        np, h2, w["w3"], w["b3"], padding="VALID", strides=(1, 1), relu=True
    )
    h4 = h3.reshape(image.shape[0], 4)
    logits = (h4.astype(np.float64) @ w["w5"].astype(np.float64).T + w["b5"].astype(np.float64)).astype(
        np.float32
    )
    return _np_softmax(np, logits, beta=1.0)


def ref_dynamic_mlp(np: Any, features: Any) -> Any:
    """Exact pure-NumPy forward pass matching `dynamic_mlp.tflite`."""
    w = build_dynamic_mlp_weights(np)
    h1 = np.maximum(
        features.astype(np.float64) @ w["w1"].astype(np.float64).T + w["b1"].astype(np.float64),
        0.0,
    ).astype(np.float32)
    logits = (
        h1.astype(np.float64) @ w["w2"].astype(np.float64).T + w["b2"].astype(np.float64)
    ).astype(np.float32)
    return _np_softmax(np, logits, beta=1.0)


def ref_multi_signature_affine(np: Any, signature: str, inputs: list[Any]) -> Any:
    """Exact pure-NumPy forward pass matching `multi_signature_affine.tflite`."""
    w = build_multi_signature_affine_weights(np)
    if signature == "encode":
        if len(inputs) != 1:
            raise OracleValidationError(
                f"multi_signature_affine['encode'] expects 1 input, got {len(inputs)}",
                op="numpy_ref",
            )
        x = inputs[0].astype(np.float64)
        out = np.maximum(x @ w["w_enc"].astype(np.float64).T + w["b_enc"].astype(np.float64), 0.0)
        return out.astype(np.float32)
    if signature == "affine":
        if len(inputs) != 2:
            raise OracleValidationError(
                f"multi_signature_affine['affine'] expects 2 inputs, got {len(inputs)}",
                op="numpy_ref",
            )
        a = inputs[0].astype(np.float64)
        b = inputs[1].astype(np.float64)
        return (a * w["scale_cst"].astype(np.float64) + b).astype(np.float32)
    if signature == "energy":
        if len(inputs) != 1:
            raise OracleValidationError(
                f"multi_signature_affine['energy'] expects 1 input, got {len(inputs)}",
                op="numpy_ref",
            )
        v = inputs[0].astype(np.float64)
        return np.sum(v * v, axis=-1, keepdims=False).astype(np.float32)
    raise OracleValidationError(
        f"Unknown multi_signature_affine signature {signature!r}; expected 'encode', 'affine', or 'energy'",
        op="numpy_ref",
    )


def ref_quantized_int8_mlp(np: Any, x_q: Any) -> Any:
    """Exact pure-NumPy reference for `quantized_int8_mlp.tflite` (int8)."""
    w = build_quantized_int8_mlp_weights(np)
    x_i32 = x_q.astype(np.int32) - int(w["in_zp"])
    w_i32 = w["w_q"].astype(np.int32) - int(w["w_zp"])
    acc = x_i32 @ w_i32.T + w["b_q"].astype(np.int32)
    real_mult = (float(w["in_scale"]) * float(w["w_scale"])) / float(w["out_scale"])
    scaled = np.rint(acc.astype(np.float64) * real_mult) + int(w["out_zp"])
    return np.clip(scaled, -128, 127).astype(np.int8)


# ---------------------------------------------------------------------------
# Operations
# ---------------------------------------------------------------------------


def _op_ping(_req: dict[str, Any]) -> dict[str, Any]:
    deps = _load_deps()
    return {
        "ok": True,
        "ai_edge_litert": str(getattr(deps["litert"], "__version__", "unknown")),
        "numpy": str(deps["np"].__version__),
    }


def _validate_model_path(req: dict[str, Any], op: str) -> str:
    model_path = req.get("model_path")
    if not isinstance(model_path, str) or not model_path:
        raise OracleValidationError(
            "Field 'model_path' must be a non-empty string", op=op
        )
    if not Path(model_path).is_file():
        raise OracleValidationError(
            f"Model file not found: {model_path!r}",
            code="MODEL_NOT_FOUND",
            op=op,
        )
    return model_path


def _validate_backend(req: dict[str, Any], op: str) -> str:
    backend = req.get("backend", "compiled_model")
    if not isinstance(backend, str) or backend not in VALID_BACKENDS:
        raise OracleValidationError(
            f"Unsupported backend {backend!r}; expected one of {sorted(VALID_BACKENDS)}",
            op=op,
        )
    return backend


def _op_inspect(req: dict[str, Any]) -> dict[str, Any]:
    deps = _load_deps()
    np = deps["np"]
    cm = deps["cm"]
    interp = deps["interp"]
    schema = deps["schema"]

    model_path = _validate_model_path(req, "inspect")
    backend = _validate_backend(req, "inspect")
    fb_quant = _read_flatbuffer_quant_map(schema, model_path)
    sig_subgraphs = _read_signature_subgraphs(schema, model_path)

    signatures_out: list[dict[str, Any]] = []

    if backend == "compiled_model":
        model = None
        try:
            model = cm.CompiledModel.from_file(model_path)
            num_sigs = model.get_num_signatures()
            for sig_idx in range(num_sigs):
                sig_info = model.get_signature_by_index(sig_idx)
                sig_key = sig_info["key"]
                sg_idx = sig_subgraphs.get(sig_key, sig_idx if sig_idx < len(sig_subgraphs) else 0)
                in_details = model.get_input_tensor_details(sig_key)
                out_details = model.get_output_tensor_details(sig_key)

                ins: list[dict[str, Any]] = []
                for name in sig_info["inputs"]:
                    d = in_details[name]
                    ti = int(d["index"])
                    fb = fb_quant.get((sg_idx, ti), {})
                    ins.append(
                        {
                            "name": name,
                            "tensor_name": d.get("name", name),
                            "index": ti,
                            "shape": [int(v) for v in d["shape"]],
                            "shape_signature": fb.get("shape_signature", [int(v) for v in d["shape"]]),
                            "dtype": str(d["dtype"]),
                            "quantization": fb.get("quantization"),
                        }
                    )

                outs: list[dict[str, Any]] = []
                for name in sig_info["outputs"]:
                    d = out_details[name]
                    ti = int(d["index"])
                    fb = fb_quant.get((sg_idx, ti), {})
                    outs.append(
                        {
                            "name": name,
                            "tensor_name": d.get("name", name),
                            "index": ti,
                            "shape": [int(v) for v in d["shape"]],
                            "shape_signature": fb.get("shape_signature", [int(v) for v in d["shape"]]),
                            "dtype": str(d["dtype"]),
                            "quantization": fb.get("quantization"),
                        }
                    )

                signatures_out.append(
                    {
                        "index": sig_idx,
                        "key": sig_key,
                        "inputs": ins,
                        "outputs": outs,
                    }
                )
        except OracleError:
            raise
        except Exception as exc:
            raise OracleComputationError(
                f"CompiledModel inspect failed for {model_path!r}: {exc}",
                code="INSPECT_FAILED",
                op="inspect",
            ) from exc
        finally:
            if model is not None:
                model.close()
    else:
        try:
            it = interp.Interpreter(model_path=model_path)
            sig_list = it.get_signature_list()

            def _fmt_interp_detail(sig_name: str, d: dict[str, Any]) -> dict[str, Any]:
                qp = d.get("quantization_parameters") or {}
                scales = [float(s) for s in qp.get("scales", [])]
                zps = [int(z) for z in qp.get("zero_points", [])]
                q_dict: dict[str, Any] | None = None
                if scales or zps:
                    q_dict = {
                        "scales": scales,
                        "zero_points": zps,
                        "quantized_dimension": int(qp.get("quantized_dimension", 0)),
                        "scale": scales[0] if len(scales) == 1 else None,
                        "zero_point": zps[0] if len(zps) == 1 else None,
                    }
                return {
                    "name": sig_name,
                    "tensor_name": str(d["name"]),
                    "index": int(d["index"]),
                    "shape": [int(v) for v in d["shape"].tolist()],
                    "shape_signature": [int(v) for v in d["shape_signature"].tolist()],
                    "dtype": _dtype_to_str(np, d["dtype"]),
                    "quantization": q_dict,
                }

            if sig_list:
                for sig_idx, sig_key in enumerate(sig_list.keys()):
                    sr = it.get_signature_runner(sig_key)
                    in_map = sr.get_input_details()
                    out_map = sr.get_output_details()
                    ins = [
                        _fmt_interp_detail(name, det)
                        for name, det in sorted(in_map.items(), key=lambda kv: int(kv[1]["index"]))
                    ]
                    outs = [
                        _fmt_interp_detail(name, det)
                        for name, det in sorted(out_map.items(), key=lambda kv: int(kv[1]["index"]))
                    ]
                    signatures_out.append(
                        {
                            "index": sig_idx,
                            "key": sig_key,
                            "inputs": ins,
                            "outputs": outs,
                        }
                    )
            else:
                ins = [_fmt_interp_detail(str(d["name"]), d) for d in it.get_input_details()]
                outs = [_fmt_interp_detail(str(d["name"]), d) for d in it.get_output_details()]
                signatures_out.append(
                    {
                        "index": 0,
                        "key": "<placeholder signature>",
                        "inputs": ins,
                        "outputs": outs,
                    }
                )
        except OracleError:
            raise
        except Exception as exc:
            raise OracleComputationError(
                f"Interpreter inspect failed for {model_path!r}: {exc}",
                code="INSPECT_FAILED",
                op="inspect",
            ) from exc

    return {
        "ok": True,
        "backend": backend,
        "signatures": signatures_out,
    }


def _parse_resize_inputs(
    raw_resize: Any,
    input_names: list[str],
    op: str,
) -> dict[int, list[int]]:
    """Parse `resize_inputs` into {positional_input_index: dims}."""
    if raw_resize is None:
        return {}
    if not isinstance(raw_resize, dict):
        raise OracleValidationError(
            f"'resize_inputs' must be an object, got {type(raw_resize).__name__}",
            op=op,
        )
    result: dict[int, list[int]] = {}
    for k, dims in raw_resize.items():
        if not isinstance(dims, list) or not all(
            isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in dims
        ):
            raise OracleValidationError(
                f"resize_inputs[{k!r}] must be a list of non-negative ints, got {dims!r}",
                op=op,
            )
        idx: int | None = None
        if isinstance(k, int) and not isinstance(k, bool):
            idx = k
        elif isinstance(k, str):
            if k in input_names:
                idx = input_names.index(k)
            else:
                try:
                    idx = int(k)
                except ValueError:
                    idx = None
        if idx is None or idx < 0 or idx >= len(input_names):
            raise OracleValidationError(
                f"resize_inputs key {k!r} does not match any input (expected 0..{len(input_names) - 1} or {input_names})",
                op=op,
            )
        result[idx] = [int(d) for d in dims]
    return result


def _parse_run_inputs(
    np: Any,
    raw_inputs: Any,
    input_names: list[str],
    op: str,
) -> list[Any]:
    """Decode `inputs` (list or {name: spec} dict) into positional numpy arrays."""
    if isinstance(raw_inputs, dict):
        arrays: list[Any] = []
        for name in input_names:
            if name not in raw_inputs:
                raise OracleValidationError(
                    f"Missing input {name!r}; expected {input_names}", op=op
                )
            arrays.append(_decode_tensor(np, raw_inputs[name], field=f"input[{name!r}]"))
        return arrays

    if isinstance(raw_inputs, list):
        if len(raw_inputs) != len(input_names):
            raise OracleValidationError(
                f"Expected {len(input_names)} inputs ({input_names}), got {len(raw_inputs)}",
                op=op,
            )
        # If every entry carries a matching 'name', bind by name; otherwise positional.
        if all(isinstance(x, dict) and isinstance(x.get("name"), str) for x in raw_inputs):
            by_name = {x["name"]: x for x in raw_inputs}
            if set(by_name.keys()) == set(input_names):
                return [
                    _decode_tensor(np, by_name[name], field=f"input[{name!r}]")
                    for name in input_names
                ]
        return [
            _decode_tensor(np, spec, field=f"inputs[{i}]")
            for i, spec in enumerate(raw_inputs)
        ]

    raise OracleValidationError(
        f"'inputs' must be a list or object, got {type(raw_inputs).__name__}",
        op=op,
    )


def _build_cm_options(cm: Any, cpu_options: Any) -> Any | None:
    if cpu_options is None:
        return None
    if not isinstance(cpu_options, dict):
        raise OracleValidationError(
            f"'cpu_options' must be an object, got {type(cpu_options).__name__}",
            op="run",
        )
    kwargs: dict[str, Any] = {}
    if "num_threads" in cpu_options and cpu_options["num_threads"] is not None:
        nt = cpu_options["num_threads"]
        if not isinstance(nt, int) or isinstance(nt, bool) or nt <= 0:
            raise OracleValidationError(
                f"cpu_options.num_threads must be a positive int, got {nt!r}",
                op="run",
            )
        kwargs["num_threads"] = nt
    if "kernel_mode" in cpu_options and cpu_options["kernel_mode"] is not None:
        km = cpu_options["kernel_mode"]
        if not isinstance(km, str):
            raise OracleValidationError(
                f"cpu_options.kernel_mode must be a string, got {km!r}",
                op="run",
            )
        mode_map = {
            "delegate": cm.CpuKernelMode.DELEGATE,
            "builtin": cm.CpuKernelMode.BUILTIN,
            "reference": cm.CpuKernelMode.REFERENCE,
        }
        mode = mode_map.get(km.strip().lower())
        if mode is None:
            raise OracleValidationError(
                f"Unsupported kernel_mode {km!r}; expected one of {sorted(mode_map)}",
                op="run",
            )
        kwargs["kernel_mode"] = mode

    return cm.Options(
        hardware_accelerators=cm.HardwareAccelerator.CPU,
        cpu_options=cm.CpuOptions(**kwargs),
    )


def _op_run(req: dict[str, Any]) -> dict[str, Any]:
    deps = _load_deps()
    np = deps["np"]
    cm = deps["cm"]
    interp = deps["interp"]

    model_path = _validate_model_path(req, "run")
    backend = _validate_backend(req, "run")

    signature_key = req.get("signature_key")
    if signature_key is not None and not isinstance(signature_key, str):
        raise OracleValidationError(
            f"'signature_key' must be a string or null, got {type(signature_key).__name__}",
            op="run",
        )
    signature_index = req.get("signature_index", 0)
    if not isinstance(signature_index, int) or isinstance(signature_index, bool) or signature_index < 0:
        raise OracleValidationError(
            f"'signature_index' must be a non-negative integer, got {signature_index!r}",
            op="run",
        )

    resize_strict = req.get("resize_strict", True)
    if not isinstance(resize_strict, bool):
        raise OracleValidationError(
            f"'resize_strict' must be a boolean, got {resize_strict!r}", op="run"
        )

    cpu_options = req.get("cpu_options")

    if backend == "compiled_model":
        options = _build_cm_options(cm, cpu_options)
        model = None
        try:
            if options is not None:
                model = cm.CompiledModel.from_file(model_path, options=options)
            else:
                model = cm.CompiledModel.from_file(model_path)

            if signature_key is not None:
                sig_idx = model.get_signature_index(signature_key)
            else:
                num_sigs = model.get_num_signatures()
                if signature_index >= num_sigs:
                    raise OracleValidationError(
                        f"signature_index {signature_index} out of range (model has {num_sigs} signatures)",
                        op="run",
                    )
                sig_idx = signature_index

            sig_info = model.get_signature_by_index(sig_idx)
            input_names: list[str] = list(sig_info["inputs"])
            output_names: list[str] = list(sig_info["outputs"])

            resize_map = _parse_resize_inputs(req.get("resize_inputs"), input_names, "run")
            input_arrays = _parse_run_inputs(np, req.get("inputs"), input_names, "run")

            for idx, dims in resize_map.items():
                model.resize_input_tensor(
                    idx, dims, signature_index=sig_idx, strict=resize_strict
                )

            in_buffers = model.create_input_buffers(sig_idx)
            out_buffers = model.create_output_buffers(sig_idx)

            for i, (buf, arr) in enumerate(zip(in_buffers, input_arrays)):
                det = buf.get_tensor_details()
                expected_shape = [int(d) for d in det["shape"]]
                if list(arr.shape) != expected_shape:
                    raise OracleValidationError(
                        f"Input {i} ({input_names[i]}) shape mismatch: model expects {expected_shape}, got {list(arr.shape)}",
                        op="run",
                    )
                buf.write(np.ascontiguousarray(arr))

            model.run_by_index(sig_idx, in_buffers, out_buffers)

            outputs_out: list[dict[str, Any]] = []
            for name, buf in zip(output_names, out_buffers):
                det = buf.get_tensor_details()
                shape = [int(d) for d in det["shape"]]
                out_dtype = _resolve_np_dtype(np, det["dtype"])
                num_elems = 1
                for d in shape:
                    num_elems *= d
                flat = buf.read(num_elems, out_dtype.type)
                arr = np.asarray(flat, dtype=out_dtype).reshape(shape)
                outputs_out.append(_encode_tensor(np, arr, name=name))

            return {
                "ok": True,
                "backend": "compiled_model",
                "outputs": outputs_out,
            }
        except OracleError:
            raise
        except Exception as exc:
            raise OracleComputationError(
                f"CompiledModel run failed for {model_path!r}: {exc}",
                code="INFERENCE_FAILED",
                op="run",
            ) from exc
        finally:
            if model is not None:
                model.close()

    # backend == "interpreter"
    num_threads: int | None = None
    if cpu_options is not None:
        if not isinstance(cpu_options, dict):
            raise OracleValidationError(
                f"'cpu_options' must be an object, got {type(cpu_options).__name__}",
                op="run",
            )
        if "num_threads" in cpu_options and cpu_options["num_threads"] is not None:
            nt = cpu_options["num_threads"]
            if not isinstance(nt, int) or isinstance(nt, bool) or nt <= 0:
                raise OracleValidationError(
                    f"cpu_options.num_threads must be a positive int, got {nt!r}",
                    op="run",
                )
            num_threads = nt

    try:
        it_kwargs: dict[str, Any] = {"model_path": model_path}
        if num_threads is not None:
            it_kwargs["num_threads"] = num_threads
        it = interp.Interpreter(**it_kwargs)
        sig_list = it.get_signature_list()

        use_sig_runner = bool(sig_list) and (
            signature_key is not None or signature_index > 0 or len(sig_list) > 0
        )

        if use_sig_runner:
            if signature_key is not None:
                if signature_key not in sig_list:
                    raise OracleValidationError(
                        f"Unknown signature_key {signature_key!r}; available: {list(sig_list.keys())}",
                        op="run",
                    )
                resolved_key = signature_key
            else:
                sig_keys = list(sig_list.keys())
                if signature_index >= len(sig_keys):
                    raise OracleValidationError(
                        f"signature_index {signature_index} out of range (model has {len(sig_keys)} signatures)",
                        op="run",
                    )
                resolved_key = sig_keys[signature_index]

            sr = it.get_signature_runner(resolved_key)
            # Sort by subgraph tensor index so positional order matches CompiledModel.
            in_items = sorted(sr.get_input_details().items(), key=lambda kv: int(kv[1]["index"]))
            out_items = sorted(sr.get_output_details().items(), key=lambda kv: int(kv[1]["index"]))
            input_names = [name for name, _ in in_items]
            output_names = [name for name, _ in out_items]

            resize_map = _parse_resize_inputs(req.get("resize_inputs"), input_names, "run")
            input_arrays = _parse_run_inputs(np, req.get("inputs"), input_names, "run")

            for idx, dims in resize_map.items():
                if list(input_arrays[idx].shape) != dims:
                    raise OracleValidationError(
                        f"Input {idx} ({input_names[idx]}) shape {list(input_arrays[idx].shape)} "
                        f"does not match resize_inputs target {dims}",
                        op="run",
                    )

            kwargs = {
                name: np.ascontiguousarray(arr)
                for name, arr in zip(input_names, input_arrays)
            }
            raw_outputs = sr(**kwargs)
            outputs_out = [
                _encode_tensor(np, np.asarray(raw_outputs[name]), name=name)
                for name in output_names
            ]
        else:
            if signature_key is not None:
                raise OracleValidationError(
                    f"Model has no named signatures; cannot select signature_key={signature_key!r}",
                    op="run",
                )
            if signature_index != 0:
                raise OracleValidationError(
                    f"Model has no named signatures; signature_index must be 0, got {signature_index}",
                    op="run",
                )
            in_details = it.get_input_details()
            out_details = it.get_output_details()
            input_names = [str(d["name"]) for d in in_details]
            output_names = [str(d["name"]) for d in out_details]

            resize_map = _parse_resize_inputs(req.get("resize_inputs"), input_names, "run")
            input_arrays = _parse_run_inputs(np, req.get("inputs"), input_names, "run")

            for idx, dims in resize_map.items():
                it.resize_tensor_input(in_details[idx]["index"], dims, strict=False)

            it.allocate_tensors()

            for i, (d, arr) in enumerate(zip(in_details, input_arrays)):
                it.set_tensor(d["index"], np.ascontiguousarray(arr))

            it.invoke()

            out_details = it.get_output_details()
            outputs_out = [
                _encode_tensor(np, np.asarray(it.get_tensor(d["index"])), name=name)
                for name, d in zip(output_names, out_details)
            ]

        return {
            "ok": True,
            "backend": "interpreter",
            "outputs": outputs_out,
        }
    except OracleError:
        raise
    except Exception as exc:
        raise OracleComputationError(
            f"Interpreter run failed for {model_path!r}: {exc}",
            code="INFERENCE_FAILED",
            op="run",
        ) from exc


def _get_param(req: dict[str, Any], name: str, default: Any = None) -> Any:
    params = req.get("params")
    if isinstance(params, dict) and name in params:
        return params[name]
    if name in req:
        return req[name]
    return default


def _op_numpy_ref(req: dict[str, Any]) -> dict[str, Any]:
    deps = _load_deps()
    np = deps["np"]

    fn = req.get("fn") or req.get("ref") or req.get("name")
    if not isinstance(fn, str) or not fn:
        raise OracleValidationError(
            "Field 'fn' must be a non-empty string", op="numpy_ref"
        )

    raw_inputs = req.get("inputs")
    if not isinstance(raw_inputs, list):
        raise OracleValidationError(
            f"'inputs' must be a list of tensor specs, got {type(raw_inputs).__name__}",
            op="numpy_ref",
        )
    tensors = [
        _decode_tensor(np, spec, field=f"inputs[{i}]")
        for i, spec in enumerate(raw_inputs)
    ]

    if fn == "softmax":
        if len(tensors) != 1:
            raise OracleValidationError("softmax expects 1 input", op="numpy_ref")
        beta = float(_get_param(req, "beta", 1.0))
        outs = [_np_softmax(np, tensors[0], beta=beta)]
    elif fn == "gelu":
        if len(tensors) != 1:
            raise OracleValidationError("gelu expects 1 input", op="numpy_ref")
        approximate = bool(_get_param(req, "approximate", False))
        outs = [_np_gelu(np, tensors[0], approximate=approximate)]
    elif fn == "rms_norm":
        if len(tensors) != 1:
            raise OracleValidationError("rms_norm expects 1 input", op="numpy_ref")
        eps = float(_get_param(req, "eps", 1e-6))
        outs = [_np_rms_norm(np, tensors[0], eps=eps)]
    elif fn == "l2_norm":
        if len(tensors) != 1:
            raise OracleValidationError("l2_norm expects 1 input", op="numpy_ref")
        eps = float(_get_param(req, "eps", 1e-6))
        outs = [_np_l2_norm(np, tensors[0], eps=eps)]
    elif fn == "topk":
        if len(tensors) != 1:
            raise OracleValidationError("topk expects 1 input", op="numpy_ref")
        k_val = _get_param(req, "k")
        if not isinstance(k_val, int) or isinstance(k_val, bool):
            raise OracleValidationError("topk requires integer parameter 'k'", op="numpy_ref")
        vals, idx = _np_topk(np, tensors[0], k_val)
        outs = [vals, idx]
    elif fn == "batch_matmul":
        if len(tensors) != 2:
            raise OracleValidationError("batch_matmul expects 2 inputs", op="numpy_ref")
        adj_x = bool(_get_param(req, "adj_x", False))
        adj_y = bool(_get_param(req, "adj_y", False))
        a = tensors[0].astype(np.float64)
        b = tensors[1].astype(np.float64)
        if adj_x:
            a = np.swapaxes(a, -1, -2)
        if adj_y:
            b = np.swapaxes(b, -1, -2)
        outs = [np.matmul(a, b).astype(np.float32)]
    elif fn == "fully_connected_3d":
        if len(tensors) not in (2, 3):
            raise OracleValidationError(
                "fully_connected_3d expects 2 or 3 inputs (x, w[, b])", op="numpy_ref"
            )
        x = tensors[0].astype(np.float64)
        w = tensors[1].astype(np.float64)
        y = np.matmul(x, w.T)
        if len(tensors) == 3:
            y = y + tensors[2].astype(np.float64)
        outs = [y.astype(np.float32)]
    elif fn == "conv2d_relu":
        if len(tensors) not in (2, 3):
            raise OracleValidationError(
                "conv2d_relu expects 2 or 3 inputs (x, w[, b])", op="numpy_ref"
            )
        padding = str(_get_param(req, "padding", "SAME"))
        strides = tuple(int(s) for s in _get_param(req, "strides", [1, 1]))
        dilations = tuple(int(d) for d in _get_param(req, "dilations", [1, 1]))
        relu = bool(_get_param(req, "relu", True))
        b = tensors[2] if len(tensors) == 3 else None
        outs = [
            _np_conv2d_nhwc(
                np,
                tensors[0],
                tensors[1],
                b,
                padding=padding,
                strides=strides,  # type: ignore[arg-type]
                dilations=dilations,  # type: ignore[arg-type]
                relu=relu,
            )
        ]
    elif fn == "depthwise_conv2d_relu":
        if len(tensors) not in (2, 3):
            raise OracleValidationError(
                "depthwise_conv2d_relu expects 2 or 3 inputs (x, w[, b])", op="numpy_ref"
            )
        padding = str(_get_param(req, "padding", "VALID"))
        strides = tuple(int(s) for s in _get_param(req, "strides", [1, 1]))
        dilations = tuple(int(d) for d in _get_param(req, "dilations", [1, 1]))
        depth_multiplier = int(_get_param(req, "depth_multiplier", 1))
        relu = bool(_get_param(req, "relu", True))
        b = tensors[2] if len(tensors) == 3 else None
        outs = [
            _np_depthwise_conv2d_nhwc(
                np,
                tensors[0],
                tensors[1],
                b,
                padding=padding,
                strides=strides,  # type: ignore[arg-type]
                dilations=dilations,  # type: ignore[arg-type]
                depth_multiplier=depth_multiplier,
                relu=relu,
            )
        ]
    elif fn == "cnn_classifier":
        if len(tensors) != 1:
            raise OracleValidationError("cnn_classifier expects 1 input", op="numpy_ref")
        outs = [ref_cnn_classifier(np, tensors[0])]
    elif fn == "dynamic_mlp":
        if len(tensors) != 1:
            raise OracleValidationError("dynamic_mlp expects 1 input", op="numpy_ref")
        outs = [ref_dynamic_mlp(np, tensors[0])]
    elif fn == "multi_signature_affine":
        sig = _get_param(req, "signature")
        if not isinstance(sig, str):
            raise OracleValidationError(
                "multi_signature_affine requires string parameter 'signature'",
                op="numpy_ref",
            )
        outs = [ref_multi_signature_affine(np, sig, tensors)]
    elif fn == "quantized_int8_mlp":
        if len(tensors) != 1:
            raise OracleValidationError(
                "quantized_int8_mlp expects 1 input", op="numpy_ref"
            )
        outs = [ref_quantized_int8_mlp(np, tensors[0])]
    else:
        raise OracleValidationError(
            f"Unsupported numpy_ref function {fn!r}", op="numpy_ref"
        )

    return {
        "ok": True,
        "outputs": [_encode_tensor(np, arr) for arr in outs],
    }


_OPERATIONS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "ping": _op_ping,
    "inspect": _op_inspect,
    "run": _op_run,
    "numpy_ref": _op_numpy_ref,
}


def dispatch_request(req: Any) -> dict[str, Any]:
    if not isinstance(req, dict):
        raise OracleValidationError(
            f"Request must be a JSON object, got {type(req).__name__}",
            code="INVALID_PAYLOAD",
        )
    op = req.get("op")
    if not isinstance(op, str) or op not in _OPERATIONS:
        raise OracleValidationError(
            f"Unsupported operation {op!r}; expected one of {sorted(_OPERATIONS)}",
            code="UNKNOWN_OP",
        )
    try:
        return _OPERATIONS[op](req)
    except OracleError as err:
        if err.op is None:
            err.op = op
        raise
    except ValueError as exc:
        raise OracleValidationError(
            f"Invalid input for '{op}': {exc}",
            code="VALIDATION_ERROR",
            op=op,
        ) from exc


def process_payload(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise OracleValidationError(
            f"Top-level JSON payload must be an object, got {type(payload).__name__}",
            code="INVALID_PAYLOAD",
        )
    if "batch" in payload:
        items = payload["batch"]
        if not isinstance(items, list):
            raise OracleValidationError(
                f"Field 'batch' must be a list, got {type(items).__name__}",
                code="INVALID_PAYLOAD",
            )
        results: list[dict[str, Any]] = []
        for idx, item in enumerate(items):
            try:
                results.append(dispatch_request(item))
            except OracleError as err:
                err.batch_index = idx
                if (
                    err.op is None
                    and isinstance(item, dict)
                    and isinstance(item.get("op"), str)
                ):
                    err.op = item["op"]
                raise
        return {"ok": True, "results": results}
    return dispatch_request(payload)


# ---------------------------------------------------------------------------
# CLI Entrypoint (Line-Delimited Interactive Session + One-Shot --input)
# ---------------------------------------------------------------------------


class _OracleArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:  # type: ignore[override]
        raise OracleError(message, code="CLI_ERROR", exit_code=EXIT_USAGE)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = _OracleArgumentParser(
        prog="oracle.py",
        description=(
            "Differential ai_edge_litert & NumPy reference oracle for LiteRT "
            "conformance tests. Reads line-delimited JSON requests on stdin "
            "and writes one JSON response per line to stdout."
        ),
    )
    parser.add_argument(
        "-i",
        "--input",
        metavar="PATH",
        help="Read a single JSON request or batch envelope from PATH instead of stdin.",
    )
    return parser


def _run_input_file(path_str: str) -> int:
    input_path = Path(path_str)
    try:
        raw_text = input_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise OracleError(
            f"Cannot read input file '{path_str}': {exc}",
            code="INPUT_FILE_ERROR",
            exit_code=EXIT_USAGE,
        ) from exc

    payload = parse_json_text(raw_text)
    _load_deps()
    response = process_payload(payload)
    sys.stdout.write(serialize_response(response) + "\n")
    sys.stdout.flush()
    return EXIT_OK


def _run_stdin_session() -> int:
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            payload = parse_json_text(line)
            response = process_payload(payload)
            encoded = serialize_response(response)
            sys.stdout.write(encoded + "\n")
            sys.stdout.flush()
        except OracleDependencyError as dep_err:
            sys.stdout.write(dep_err.to_json_line() + "\n")
            sys.stdout.flush()
            return dep_err.exit_code
        except OracleError as err:
            sys.stdout.write(err.to_json_line() + "\n")
            sys.stdout.flush()
        except Exception as exc:  # pragma: no cover - defensive catch-all
            err = OracleError(
                f"Unexpected internal oracle error: {type(exc).__name__}: {exc}",
                code="INTERNAL_ERROR",
                exit_code=EXIT_ERROR,
            )
            sys.stdout.write(err.to_json_line() + "\n")
            sys.stdout.flush()
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    try:
        parser = build_arg_parser()
        args = parser.parse_args(argv)
        if args.input is not None:
            return _run_input_file(args.input)
        return _run_stdin_session()
    except OracleError as err:
        sys.stderr.write(err.to_json_line() + "\n")
        sys.stderr.flush()
        return err.exit_code
    except Exception as exc:  # pragma: no cover - defensive catch-all
        err = OracleError(
            f"Unexpected internal oracle error: {type(exc).__name__}: {exc}",
            code="INTERNAL_ERROR",
            exit_code=EXIT_ERROR,
        )
        sys.stderr.write(err.to_json_line() + "\n")
        sys.stderr.flush()
        return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
