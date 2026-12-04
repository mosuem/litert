#!/usr/bin/env python3
"""Deterministic synthetic `.tflite` model generator for LiteRT conformance tests.

Uses pure Python (`flatbuffers` + `ai_edge_litert.schema_py_generated` + `numpy`)
with zero TensorFlow dependency and 100% deterministic closed-form weights shared
with `tool/oracle/oracle.py`.

Generates into `test/testdata/conformance/`:
  1. `multi_signature_affine.tflite`: 3 subgraphs & 3 named SignatureDefs
     (`encode`, `affine`, `energy`).
  2. `cnn_classifier.tflite`: 4-class 8x8 single-channel CNN image classifier
     (CONV_2D+RELU -> MAX_POOL_2D -> CONV_2D+RELU -> RESHAPE -> FC -> SOFTMAX).
  3. `dynamic_mlp.tflite`: Dynamic-batch 2-layer MLP (`shape_signature=[-1, 8]`).
  4. `quantized_int8_mlp.tflite`: Per-tensor quantized `int8` classifier.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import flatbuffers
import numpy as np
import ai_edge_litert.schema_py_generated as schema

# Import deterministic weight builders from the single source of truth in oracle.py.
_TOOL_DIR = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(_TOOL_DIR / "oracle"))
import oracle as _oracle  # noqa: E402


# ---------------------------------------------------------------------------
# FlatBuffer Model Builder Helpers
# ---------------------------------------------------------------------------


_NP_TO_TFLITE_TYPE = {
    np.dtype("float32"): schema.TensorType.FLOAT32,
    np.dtype("int32"): schema.TensorType.INT32,
    np.dtype("int8"): schema.TensorType.INT8,
    np.dtype("uint8"): schema.TensorType.UINT8,
    np.dtype("int64"): schema.TensorType.INT64,
}


class _ModelBuilder:
    def __init__(self, description: str) -> None:
        self.model = schema.ModelT()
        self.model.version = 3
        self.model.description = description.encode("utf-8")
        # Buffer 0 must always be the empty sentinel buffer in TFLite.
        self.model.buffers = [schema.BufferT()]
        self.model.operatorCodes = []
        self.model.subgraphs = []
        self.model.signatureDefs = []
        self._opcode_map: dict[tuple[int, int], int] = {}

    def add_buffer(self, arr: np.ndarray | None = None) -> int:
        buf = schema.BufferT()
        if arr is not None:
            dt = arr.dtype
            le_dt = dt.newbyteorder("<") if dt.itemsize > 1 else dt
            raw = np.ascontiguousarray(arr, dtype=le_dt).tobytes()
            buf.data = np.frombuffer(raw, dtype=np.uint8).copy()
        idx = len(self.model.buffers)
        self.model.buffers.append(buf)
        return idx

    def opcode(self, builtin_code: int, version: int = 1) -> int:
        key = (builtin_code, version)
        if key in self._opcode_map:
            return self._opcode_map[key]
        oc = schema.OperatorCodeT()
        oc.builtinCode = builtin_code
        oc.deprecatedBuiltinCode = min(builtin_code, 127)
        oc.version = version
        idx = len(self.model.operatorCodes)
        self.model.operatorCodes.append(oc)
        self._opcode_map[key] = idx
        return idx

    def make_tensor(
        self,
        name: str,
        shape: list[int],
        tensor_type: int,
        *,
        buffer_idx: int = 0,
        shape_signature: list[int] | None = None,
        scale: list[float] | None = None,
        zero_point: list[int] | None = None,
        quantized_dimension: int = 0,
    ) -> schema.TensorT:
        t = schema.TensorT()
        t.name = name.encode("utf-8")
        t.shape = list(shape)
        t.type = tensor_type
        t.buffer = buffer_idx
        t.hasRank = True
        if shape_signature is not None:
            t.shapeSignature = list(shape_signature)
        if scale is not None or zero_point is not None:
            q = schema.QuantizationParametersT()
            if scale is not None:
                q.scale = list(scale)
            if zero_point is not None:
                q.zeroPoint = list(zero_point)
            q.quantizedDimension = quantized_dimension
            t.quantization = q
        return t

    def make_const_tensor(
        self,
        name: str,
        arr: np.ndarray,
        *,
        scale: list[float] | None = None,
        zero_point: list[int] | None = None,
        quantized_dimension: int = 0,
    ) -> schema.TensorT:
        buf_idx = self.add_buffer(arr)
        t_type = _NP_TO_TFLITE_TYPE[arr.dtype]
        return self.make_tensor(
            name=name,
            shape=[int(d) for d in arr.shape],
            tensor_type=t_type,
            buffer_idx=buf_idx,
            scale=scale,
            zero_point=zero_point,
            quantized_dimension=quantized_dimension,
        )

    def make_op(
        self,
        builtin_code: int,
        inputs: list[int],
        outputs: list[int],
        *,
        version: int = 1,
        options_type: int = schema.BuiltinOptions.NONE,
        options: Any = None,
    ) -> schema.OperatorT:
        op = schema.OperatorT()
        op.opcodeIndex = self.opcode(builtin_code, version=version)
        op.inputs = list(inputs)
        op.outputs = list(outputs)
        op.builtinOptionsType = options_type
        op.builtinOptions = options
        return op

    def add_signature(
        self,
        key: str,
        subgraph_idx: int,
        inputs: list[tuple[str, int]],
        outputs: list[tuple[str, int]],
    ) -> None:
        sd = schema.SignatureDefT()
        sd.signatureKey = key.encode("utf-8")
        sd.subgraphIndex = subgraph_idx
        sd.inputs = []
        for name, ti in inputs:
            tm = schema.TensorMapT()
            tm.name = name.encode("utf-8")
            tm.tensorIndex = ti
            sd.inputs.append(tm)
        sd.outputs = []
        for name, ti in outputs:
            tm = schema.TensorMapT()
            tm.name = name.encode("utf-8")
            tm.tensorIndex = ti
            sd.outputs.append(tm)
        self.model.signatureDefs.append(sd)

    def serialize(self) -> bytes:
        builder = flatbuffers.Builder(2048)
        offset = self.model.Pack(builder)
        builder.Finish(offset, file_identifier=b"TFL3")
        return bytes(builder.Output())


# ---------------------------------------------------------------------------
# Model Generators
# ---------------------------------------------------------------------------


def generate_multi_signature_affine() -> bytes:
    """Build `multi_signature_affine.tflite` (3 subgraphs & 3 SignatureDefs)."""
    weights = _oracle.build_multi_signature_affine_weights(np)
    mb = _ModelBuilder("LiteRT conformance: multi_signature_affine (encode, affine, energy)")

    # --- Subgraph 0: 'encode' ---
    sg0 = schema.SubGraphT()
    sg0.name = b"encode"
    sg0.tensors = [
        mb.make_tensor("encode_x:0", [2, 4], schema.TensorType.FLOAT32),
        mb.make_const_tensor("w_enc", weights["w_enc"]),
        mb.make_const_tensor("b_enc", weights["b_enc"]),
        mb.make_tensor("encode_embedding:0", [2, 6], schema.TensorType.FLOAT32),
    ]
    sg0.inputs = [0]
    sg0.outputs = [3]
    fc_opt = schema.FullyConnectedOptionsT()
    fc_opt.fusedActivationFunction = schema.ActivationFunctionType.RELU
    sg0.operators = [
        mb.make_op(
            schema.BuiltinOperator.FULLY_CONNECTED,
            [0, 1, 2],
            [3],
            options_type=schema.BuiltinOptions.FullyConnectedOptions,
            options=fc_opt,
        )
    ]
    mb.model.subgraphs.append(sg0)
    mb.add_signature("encode", 0, [("x", 0)], [("embedding", 3)])

    # --- Subgraph 1: 'affine' ---
    sg1 = schema.SubGraphT()
    sg1.name = b"affine"
    sg1.tensors = [
        mb.make_tensor("affine_a:0", [2, 4], schema.TensorType.FLOAT32),
        mb.make_tensor("affine_b:0", [2, 4], schema.TensorType.FLOAT32),
        mb.make_const_tensor("scale_cst", weights["scale_cst"]),
        mb.make_tensor("affine_mul", [2, 4], schema.TensorType.FLOAT32),
        mb.make_tensor("affine_y:0", [2, 4], schema.TensorType.FLOAT32),
    ]
    sg1.inputs = [0, 1]
    sg1.outputs = [4]
    mul_opt = schema.MulOptionsT()
    mul_opt.fusedActivationFunction = schema.ActivationFunctionType.NONE
    add_opt = schema.AddOptionsT()
    add_opt.fusedActivationFunction = schema.ActivationFunctionType.NONE
    sg1.operators = [
        mb.make_op(
            schema.BuiltinOperator.MUL,
            [0, 2],
            [3],
            options_type=schema.BuiltinOptions.MulOptions,
            options=mul_opt,
        ),
        mb.make_op(
            schema.BuiltinOperator.ADD,
            [3, 1],
            [4],
            options_type=schema.BuiltinOptions.AddOptions,
            options=add_opt,
        ),
    ]
    mb.model.subgraphs.append(sg1)
    mb.add_signature("affine", 1, [("a", 0), ("b", 1)], [("y", 4)])

    # --- Subgraph 2: 'energy' ---
    sg2 = schema.SubGraphT()
    sg2.name = b"energy"
    sg2.tensors = [
        mb.make_tensor("energy_v:0", [2, 6], schema.TensorType.FLOAT32),
        mb.make_tensor("energy_v_sq", [2, 6], schema.TensorType.FLOAT32),
        mb.make_const_tensor("energy_axis", np.array([1], dtype=np.int32)),
        mb.make_tensor("energy_norm_sq:0", [2], schema.TensorType.FLOAT32),
    ]
    sg2.inputs = [0]
    sg2.outputs = [3]
    mul_opt2 = schema.MulOptionsT()
    mul_opt2.fusedActivationFunction = schema.ActivationFunctionType.NONE
    red_opt = schema.ReducerOptionsT()
    red_opt.keepDims = False
    sg2.operators = [
        mb.make_op(
            schema.BuiltinOperator.MUL,
            [0, 0],
            [1],
            options_type=schema.BuiltinOptions.MulOptions,
            options=mul_opt2,
        ),
        mb.make_op(
            schema.BuiltinOperator.SUM,
            [1, 2],
            [3],
            options_type=schema.BuiltinOptions.ReducerOptions,
            options=red_opt,
        ),
    ]
    mb.model.subgraphs.append(sg2)
    mb.add_signature("energy", 2, [("v", 0)], [("norm_sq", 3)])

    return mb.serialize()


def generate_cnn_classifier() -> bytes:
    """Build `cnn_classifier.tflite` (4-class 8x8 single-channel CNN)."""
    w = _oracle.build_cnn_classifier_weights(np)
    mb = _ModelBuilder("LiteRT conformance: 4-class 8x8 CNN image classifier")

    sg = schema.SubGraphT()
    sg.name = b"main"
    sg.tensors = [
        mb.make_tensor("serving_default_image:0", [1, 8, 8, 1], schema.TensorType.FLOAT32),  # 0
        mb.make_const_tensor("conv1_w", w["w1"]),  # 1
        mb.make_const_tensor("conv1_b", w["b1"]),  # 2
        mb.make_tensor("conv1_out", [1, 6, 6, 4], schema.TensorType.FLOAT32),  # 3
        mb.make_tensor("pool1_out", [1, 3, 3, 4], schema.TensorType.FLOAT32),  # 4
        mb.make_const_tensor("conv2_w", w["w3"]),  # 5
        mb.make_const_tensor("conv2_b", w["b3"]),  # 6
        mb.make_tensor("conv2_out", [1, 1, 1, 4], schema.TensorType.FLOAT32),  # 7
        mb.make_const_tensor("reshape_shape", np.array([1, 4], dtype=np.int32)),  # 8
        mb.make_tensor("reshape_out", [1, 4], schema.TensorType.FLOAT32),  # 9
        mb.make_const_tensor("fc_w", w["w5"]),  # 10
        mb.make_const_tensor("fc_b", w["b5"]),  # 11
        mb.make_tensor("fc_out", [1, 4], schema.TensorType.FLOAT32),  # 12
        mb.make_tensor("StatefulPartitionedCall:0", [1, 4], schema.TensorType.FLOAT32),  # 13
    ]
    sg.inputs = [0]
    sg.outputs = [13]

    conv1_opt = schema.Conv2DOptionsT()
    conv1_opt.padding = schema.Padding.VALID
    conv1_opt.strideW = 1
    conv1_opt.strideH = 1
    conv1_opt.dilationWFactor = 1
    conv1_opt.dilationHFactor = 1
    conv1_opt.fusedActivationFunction = schema.ActivationFunctionType.RELU

    pool_opt = schema.Pool2DOptionsT()
    pool_opt.padding = schema.Padding.VALID
    pool_opt.strideW = 2
    pool_opt.strideH = 2
    pool_opt.filterWidth = 2
    pool_opt.filterHeight = 2
    pool_opt.fusedActivationFunction = schema.ActivationFunctionType.NONE

    conv2_opt = schema.Conv2DOptionsT()
    conv2_opt.padding = schema.Padding.VALID
    conv2_opt.strideW = 1
    conv2_opt.strideH = 1
    conv2_opt.dilationWFactor = 1
    conv2_opt.dilationHFactor = 1
    conv2_opt.fusedActivationFunction = schema.ActivationFunctionType.RELU

    reshape_opt = schema.ReshapeOptionsT()
    reshape_opt.newShape = [1, 4]

    fc_opt = schema.FullyConnectedOptionsT()
    fc_opt.fusedActivationFunction = schema.ActivationFunctionType.NONE

    sm_opt = schema.SoftmaxOptionsT()
    sm_opt.beta = 1.0

    sg.operators = [
        mb.make_op(
            schema.BuiltinOperator.CONV_2D,
            [0, 1, 2],
            [3],
            options_type=schema.BuiltinOptions.Conv2DOptions,
            options=conv1_opt,
        ),
        mb.make_op(
            schema.BuiltinOperator.MAX_POOL_2D,
            [3],
            [4],
            options_type=schema.BuiltinOptions.Pool2DOptions,
            options=pool_opt,
        ),
        mb.make_op(
            schema.BuiltinOperator.CONV_2D,
            [4, 5, 6],
            [7],
            options_type=schema.BuiltinOptions.Conv2DOptions,
            options=conv2_opt,
        ),
        mb.make_op(
            schema.BuiltinOperator.RESHAPE,
            [7, 8],
            [9],
            options_type=schema.BuiltinOptions.ReshapeOptions,
            options=reshape_opt,
        ),
        mb.make_op(
            schema.BuiltinOperator.FULLY_CONNECTED,
            [9, 10, 11],
            [12],
            options_type=schema.BuiltinOptions.FullyConnectedOptions,
            options=fc_opt,
        ),
        mb.make_op(
            schema.BuiltinOperator.SOFTMAX,
            [12],
            [13],
            options_type=schema.BuiltinOptions.SoftmaxOptions,
            options=sm_opt,
        ),
    ]
    mb.model.subgraphs.append(sg)
    mb.add_signature("serving_default", 0, [("image", 0)], [("probabilities", 13)])
    return mb.serialize()


def generate_dynamic_mlp() -> bytes:
    """Build `dynamic_mlp.tflite` (dynamic-batch 8 -> 16 -> 4 MLP + softmax)."""
    w = _oracle.build_dynamic_mlp_weights(np)
    mb = _ModelBuilder("LiteRT conformance: dynamic-batch 2-layer MLP classifier")

    sg = schema.SubGraphT()
    sg.name = b"main"
    sg.tensors = [
        mb.make_tensor(
            "serving_default_features:0",
            [1, 8],
            schema.TensorType.FLOAT32,
            shape_signature=[-1, 8],
        ),  # 0
        mb.make_const_tensor("fc1_w", w["w1"]),  # 1
        mb.make_const_tensor("fc1_b", w["b1"]),  # 2
        mb.make_tensor(
            "fc1_out",
            [1, 16],
            schema.TensorType.FLOAT32,
            shape_signature=[-1, 16],
        ),  # 3
        mb.make_const_tensor("fc2_w", w["w2"]),  # 4
        mb.make_const_tensor("fc2_b", w["b2"]),  # 5
        mb.make_tensor(
            "fc2_out",
            [1, 4],
            schema.TensorType.FLOAT32,
            shape_signature=[-1, 4],
        ),  # 6
        mb.make_tensor(
            "StatefulPartitionedCall:0",
            [1, 4],
            schema.TensorType.FLOAT32,
            shape_signature=[-1, 4],
        ),  # 7
    ]
    sg.inputs = [0]
    sg.outputs = [7]

    fc1_opt = schema.FullyConnectedOptionsT()
    fc1_opt.fusedActivationFunction = schema.ActivationFunctionType.RELU

    fc2_opt = schema.FullyConnectedOptionsT()
    fc2_opt.fusedActivationFunction = schema.ActivationFunctionType.NONE

    sm_opt = schema.SoftmaxOptionsT()
    sm_opt.beta = 1.0

    sg.operators = [
        mb.make_op(
            schema.BuiltinOperator.FULLY_CONNECTED,
            [0, 1, 2],
            [3],
            options_type=schema.BuiltinOptions.FullyConnectedOptions,
            options=fc1_opt,
        ),
        mb.make_op(
            schema.BuiltinOperator.FULLY_CONNECTED,
            [3, 4, 5],
            [6],
            options_type=schema.BuiltinOptions.FullyConnectedOptions,
            options=fc2_opt,
        ),
        mb.make_op(
            schema.BuiltinOperator.SOFTMAX,
            [6],
            [7],
            options_type=schema.BuiltinOptions.SoftmaxOptions,
            options=sm_opt,
        ),
    ]
    mb.model.subgraphs.append(sg)
    mb.add_signature("serving_default", 0, [("features", 0)], [("probabilities", 7)])
    return mb.serialize()


def generate_quantized_int8_mlp() -> bytes:
    """Build `quantized_int8_mlp.tflite` (end-to-end per-tensor quantized int8)."""
    w = _oracle.build_quantized_int8_mlp_weights(np)
    mb = _ModelBuilder("LiteRT conformance: per-tensor quantized int8 MLP classifier")

    sg = schema.SubGraphT()
    sg.name = b"main"
    sg.tensors = [
        mb.make_tensor(
            "serving_default_x:0",
            [1, 8],
            schema.TensorType.INT8,
            scale=[w["in_scale"]],
            zero_point=[w["in_zp"]],
        ),  # 0
        mb.make_const_tensor(
            "fc_w",
            w["w_q"],
            scale=[w["w_scale"]],
            zero_point=[w["w_zp"]],
        ),  # 1
        mb.make_const_tensor(
            "fc_b",
            w["b_q"],
            scale=[w["b_scale"]],
            zero_point=[w["b_zp"]],
        ),  # 2
        mb.make_tensor(
            "StatefulPartitionedCall:0",
            [1, 4],
            schema.TensorType.INT8,
            scale=[w["out_scale"]],
            zero_point=[w["out_zp"]],
        ),  # 3
    ]
    sg.inputs = [0]
    sg.outputs = [3]

    fc_opt = schema.FullyConnectedOptionsT()
    fc_opt.fusedActivationFunction = schema.ActivationFunctionType.NONE

    sg.operators = [
        mb.make_op(
            schema.BuiltinOperator.FULLY_CONNECTED,
            [0, 1, 2],
            [3],
            version=4,
            options_type=schema.BuiltinOptions.FullyConnectedOptions,
            options=fc_opt,
        )
    ]
    mb.model.subgraphs.append(sg)
    mb.add_signature("serving_default", 0, [("x", 0)], [("logits", 3)])
    return mb.serialize()


def main(argv: list[str] | None = None) -> int:
    default_out = _TOOL_DIR.parent / "test" / "testdata" / "conformance"
    parser = argparse.ArgumentParser(
        description="Generate deterministic synthetic `.tflite` conformance models."
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=default_out,
        help=f"Output directory (default: {default_out})",
    )
    args = parser.parse_args(argv)
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    generators = [
        ("multi_signature_affine.tflite", generate_multi_signature_affine),
        ("cnn_classifier.tflite", generate_cnn_classifier),
        ("dynamic_mlp.tflite", generate_dynamic_mlp),
        ("quantized_int8_mlp.tflite", generate_quantized_int8_mlp),
    ]
    for filename, fn in generators:
        data = fn()
        target = out_dir / filename
        target.write_bytes(data)
        print(f"Wrote {target} ({len(data)} bytes)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
