#!/usr/bin/env python3
"""Python benchmark runner for package:litert vs ai_edge_litert & NumPy.

Mirrors `benchmark/dart/bin/litert_bench.dart` with bit-identical deterministic
inputs, the same adaptive warmup + inner-repeat sampling harness, and output
verification statistics for cross-runtime correctness checks.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import platform
import sys
import time
from typing import Any, Callable

# Keep NumPy/BLAS single-threaded so the `numpy` baseline is apples-to-apples
# with 1-thread LiteRT runs (LiteRT's pthreadpool ignores BLAS env vars).
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import ai_edge_litert  # noqa: E402
import ai_edge_litert.compiled_model as cm  # noqa: E402
import ai_edge_litert.environment as env_mod  # noqa: E402
import ai_edge_litert.interpreter as interp  # noqa: E402


class TimingConfig:
    def __init__(
        self,
        *,
        warmup_ms: float,
        min_sample_ms: float,
        samples: int,
        min_samples: int,
        max_seconds_per_case: float,
    ) -> None:
        self.warmup_ms = warmup_ms
        self.min_sample_ms = min_sample_ms
        self.samples = samples
        self.min_samples = min_samples
        self.max_seconds_per_case = max_seconds_per_case

    @classmethod
    def from_json(cls, data: dict[str, Any], *, quick: bool = False) -> TimingConfig:
        warmup_ms = float(data.get("warmup_ms", 100.0))
        min_sample_ms = float(data.get("min_sample_ms", 20.0))
        samples = int(data.get("samples", 15))
        min_samples = int(data.get("min_samples", 5))
        max_seconds = float(data.get("max_seconds_per_case", 3.0))
        if quick:
            return cls(
                warmup_ms=min(warmup_ms, 20.0),
                min_sample_ms=min(min_sample_ms, 5.0),
                samples=min(samples, 5),
                min_samples=min(min_samples, 3),
                max_seconds_per_case=min(max_seconds, 0.5),
            )
        return cls(
            warmup_ms=warmup_ms,
            min_sample_ms=min_sample_ms,
            samples=samples,
            min_samples=min_samples,
            max_seconds_per_case=max_seconds,
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "warmup_ms": self.warmup_ms,
            "min_sample_ms": self.min_sample_ms,
            "samples": self.samples,
            "min_samples": self.min_samples,
            "max_seconds_per_case": self.max_seconds_per_case,
        }


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _summarize_samples(
    samples: list[float],
    iters_per_sample: int,
    outputs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    s = sorted(samples)
    median = _percentile(s, 0.5)
    q25 = _percentile(s, 0.25)
    q75 = _percentile(s, 0.75)
    res: dict[str, Any] = {
        "median_ns": median,
        "iqr_ns": q75 - q25,
        "q25_ns": q25,
        "q75_ns": q75,
        "min_ns": s[0],
        "max_ns": s[-1],
        "iterations_per_sample": iters_per_sample,
        "sample_count": len(samples),
        "samples_ns": samples,
    }
    if outputs is not None:
        res["outputs"] = outputs
    return res


def _measure_loop(fn: Callable[[], Any], cfg: TimingConfig) -> dict[str, Any]:
    warmup_target_ns = cfg.warmup_ms * 1e6
    max_warmup_ns = cfg.max_seconds_per_case * 0.25 * 1e9
    min_sample_ns = cfg.min_sample_ms * 1e6
    max_measure_ns = cfg.max_seconds_per_case * 1e9

    warmup_iters = 0
    t_start = time.perf_counter_ns()
    while True:
        fn()
        warmup_iters += 1
        elapsed = time.perf_counter_ns() - t_start
        if elapsed >= warmup_target_ns or elapsed >= max_warmup_ns:
            break
    est_per_call_ns = max(1.0, elapsed / warmup_iters)

    target_iters = math.ceil(min_sample_ns / est_per_call_ns)
    max_iters_for_budget = math.floor(
        (max_measure_ns / max(1, cfg.min_samples)) / est_per_call_ns
    )
    iters = max(
        1,
        min(target_iters, max_iters_for_budget) if max_iters_for_budget > 0 else 1,
    )

    samples: list[float] = []
    wall_start = time.perf_counter_ns()
    for _ in range(cfg.samples):
        t0 = time.perf_counter_ns()
        for _ in range(iters):
            fn()
        t1 = time.perf_counter_ns()
        samples.append((t1 - t0) / iters)
        if (
            len(samples) >= cfg.min_samples
            and (time.perf_counter_ns() - wall_start) >= max_measure_ns
        ):
            break

    return _summarize_samples(samples, iters)


def _measure_with_teardown(
    op: Callable[[], Any],
    teardown: Callable[[Any], None],
    cfg: TimingConfig,
) -> dict[str, Any]:
    warmup_target_ns = cfg.warmup_ms * 1e6
    max_warmup_ns = cfg.max_seconds_per_case * 0.25 * 1e9
    min_sample_ns = cfg.min_sample_ms * 1e6
    max_measure_ns = cfg.max_seconds_per_case * 1e9

    warmup_iters = 0
    warmup_op_ns = 0.0
    wall_start = time.perf_counter_ns()
    while True:
        t0 = time.perf_counter_ns()
        res = op()
        t1 = time.perf_counter_ns()
        warmup_op_ns += t1 - t0
        teardown(res)
        warmup_iters += 1
        if (
            warmup_op_ns >= warmup_target_ns
            or (time.perf_counter_ns() - wall_start) >= max_warmup_ns
        ):
            break

    est_per_call_ns = max(1.0, warmup_op_ns / warmup_iters)
    target_iters = math.ceil(min_sample_ns / est_per_call_ns)
    max_iters_for_budget = math.floor(
        (max_measure_ns / max(1, cfg.min_samples)) / est_per_call_ns
    )
    iters = max(
        1,
        min(
            20,
            min(target_iters, max_iters_for_budget) if max_iters_for_budget > 0 else 1,
        ),
    )

    samples: list[float] = []
    wall_start = time.perf_counter_ns()
    for _ in range(cfg.samples):
        sample_op_ns = 0.0
        for _ in range(iters):
            t0 = time.perf_counter_ns()
            res = op()
            t1 = time.perf_counter_ns()
            sample_op_ns += t1 - t0
            teardown(res)
        samples.append(sample_op_ns / iters)
        if (
            len(samples) >= cfg.min_samples
            and (time.perf_counter_ns() - wall_start) >= max_measure_ns
        ):
            break

    return _summarize_samples(samples, iters)


def _generate_input(dtype_str: str, shape: list[int], input_index: int) -> np.ndarray:
    """Bit-identical deterministic input generator matching `litert_bench.dart`."""
    count = 1
    for d in shape:
        count *= d
    idx = np.arange(count, dtype=np.int64)
    raw_u = (idx * np.int64(1103515245) + np.int64((input_index + 1) * 12345)) >> np.int64(16)
    if dtype_str == "float32":
        u = raw_u & np.int64(0x3FF)
        arr = ((u - np.int64(512)).astype(np.float64) / 512.0).astype(np.float32)
    elif dtype_str == "int8":
        u = (raw_u % np.int64(121)) - np.int64(60)
        arr = u.astype(np.int8)
    elif dtype_str == "int32":
        arr = (raw_u & np.int64(0x7F)).astype(np.int32)
    else:
        raise ValueError(f"Unsupported input dtype: {dtype_str}")
    return np.ascontiguousarray(arr.reshape(shape))


def _summarize_output_array(arr: np.ndarray) -> dict[str, Any]:
    arr = np.ascontiguousarray(arr)
    flat = arr.ravel()
    dt = arr.dtype
    if np.issubdtype(dt, np.floating):
        if not np.all(np.isfinite(flat)):
            raise RuntimeError(f"Non-finite floating output detected (dtype={dt.name})")
        f64 = flat.astype(np.float64)
        first_vals: list[int | float] = [float(v) for v in flat[:8]]
        min_v: int | float = float(np.min(flat)) if flat.size else 0.0
        max_v: int | float = float(np.max(flat)) if flat.size else 0.0
    else:
        f64 = flat.astype(np.float64)
        first_vals = [int(v) for v in flat[:8]]
        min_v = int(np.min(flat)) if flat.size else 0
        max_v = int(np.max(flat)) if flat.size else 0

    return {
        "dtype": dt.name,
        "shape": [int(d) for d in arr.shape],
        "num_elements": int(flat.size),
        "first_values": first_vals,
        "l2_norm": float(math.sqrt(float(np.dot(f64, f64)))),
        "checksum_sum": float(np.sum(f64)),
        "min_val": min_v,
        "max_val": max_v,
    }


def _load_oracle_module(repo_root: Path) -> Any:
    oracle_dir = str(repo_root / "tool" / "oracle")
    if oracle_dir not in sys.path:
        sys.path.insert(0, oracle_dir)
    import oracle  # type: ignore[import-not-found]

    return oracle


def _build_numpy_runner(
    oracle: Any,
    ref_name: str,
    params: dict[str, Any],
    inputs: list[np.ndarray],
) -> Callable[[], list[np.ndarray]]:
    """Build a pure-NumPy forward pass using `tool/oracle/oracle.py` definitions.

    Model weights are pre-built once outside the timed loop so we benchmark
    pure forward-pass computation rather than repeated weight synthesis.
    """
    if ref_name == "cnn_classifier":
        w = oracle.build_cnn_classifier_weights(np)
        x = inputs[0]

        def _run() -> list[np.ndarray]:
            h1 = oracle._np_conv2d_nhwc(
                np, x, w["w1"], w["b1"], padding="VALID", strides=(1, 1), relu=True
            )
            h2 = oracle._np_max_pool2d_nhwc(
                np, h1, pool_size=(2, 2), strides=(2, 2), padding="VALID"
            )
            h3 = oracle._np_conv2d_nhwc(
                np, h2, w["w3"], w["b3"], padding="VALID", strides=(1, 1), relu=True
            )
            h4 = h3.reshape(x.shape[0], 4)
            logits = (
                h4.astype(np.float64) @ w["w5"].astype(np.float64).T
                + w["b5"].astype(np.float64)
            ).astype(np.float32)
            return [oracle._np_softmax(np, logits, beta=1.0)]

        return _run

    if ref_name == "dynamic_mlp":
        w = oracle.build_dynamic_mlp_weights(np)
        w1_t = w["w1"].astype(np.float32).T
        b1 = w["b1"].astype(np.float32)
        w2_t = w["w2"].astype(np.float32).T
        b2 = w["b2"].astype(np.float32)
        x = inputs[0]

        def _run() -> list[np.ndarray]:
            h1 = np.maximum(x @ w1_t + b1, 0.0)
            logits = h1 @ w2_t + b2
            return [oracle._np_softmax(np, logits, beta=1.0)]

        return _run

    if ref_name == "quantized_int8_mlp":
        w = oracle.build_quantized_int8_mlp_weights(np)
        w_t = (w["w_q"].astype(np.int32) - int(w["w_zp"])).T
        b_q = w["b_q"].astype(np.int32)
        in_zp = int(w["in_zp"])
        out_zp = int(w["out_zp"])
        real_mult = (float(w["in_scale"]) * float(w["w_scale"])) / float(w["out_scale"])
        x = inputs[0]

        def _run() -> list[np.ndarray]:
            acc = (x.astype(np.int32) - in_zp) @ w_t + b_q
            scaled = np.rint(acc.astype(np.float64) * real_mult) + out_zp
            return [np.clip(scaled, -128, 127).astype(np.int8)]

        return _run

    if ref_name == "multi_signature_affine":
        sig = str(params.get("signature", "encode"))
        w = oracle.build_multi_signature_affine_weights(np)
        if sig == "encode":
            w_t = w["w_enc"].astype(np.float32).T
            b = w["b_enc"].astype(np.float32)
            x = inputs[0]

            def _run() -> list[np.ndarray]:
                return [np.maximum(x @ w_t + b, 0.0).astype(np.float32)]

            return _run
        return lambda: [oracle.ref_multi_signature_affine(np, sig, inputs)]

    if ref_name == "softmax":
        beta = float(params.get("beta", 1.0))
        x = inputs[0]
        return lambda: [oracle._np_softmax(np, x, beta=beta)]

    if ref_name == "rms_norm":
        eps = float(params.get("eps", 1e-6))
        x = inputs[0]
        return lambda: [oracle._np_rms_norm(np, x, eps=eps)]

    if ref_name == "fully_connected_3d":
        x, w_mat = inputs[0], inputs[1]
        w_t = np.ascontiguousarray(w_mat.T)
        return lambda: [np.matmul(x, w_t)]

    if ref_name == "batch_matmul":
        a, b = inputs[0], inputs[1]
        return lambda: [np.matmul(a, b)]

    raise ValueError(f"Unsupported numpy_ref: {ref_name!r}")


def _cm_buffer_meta(bufs: list[Any]) -> list[tuple[int, Any, list[int]]]:
    meta: list[tuple[int, Any, list[int]]] = []
    for buf in bufs:
        det = buf.get_tensor_details()
        shape = [int(d) for d in det["shape"]]
        dt = np.dtype(det["dtype"])
        n_elems = 1
        for d in shape:
            n_elems *= d
        meta.append((n_elems, dt.type, shape))
    return meta


def _benchmark_workload(
    workload: dict[str, Any],
    repo_root: Path,
    env: Any,
    oracle: Any,
    cfg: TimingConfig,
) -> dict[str, Any]:
    wid = str(workload["id"])
    rel_model = str(workload["model"])
    model_path = str((repo_root / rel_model).resolve())
    sig_key = workload.get("signature_key")
    raw_resize = workload.get("resize_inputs") or {}
    input_specs = workload["inputs"]

    input_arrays = [
        _generate_input(str(spec["dtype"]), [int(d) for d in spec["shape"]], i)
        for i, spec in enumerate(input_specs)
    ]

    opts_1t = cm.Options(
        hardware_accelerators=cm.HardwareAccelerator.CPU,
        cpu_options=cm.CpuOptions(num_threads=1),
    )
    opts_4t = cm.Options(
        hardware_accelerators=cm.HardwareAccelerator.CPU,
        cpu_options=cm.CpuOptions(num_threads=4),
    )

    variants: dict[str, Any] = {}

    # --- 1-thread Python CompiledModel ---
    model_1t = cm.CompiledModel.from_file(model_path, environment=env, options=opts_1t)
    try:
        sig_idx = model_1t.get_signature_index(sig_key) if sig_key is not None else 0
        for k_str, dims in raw_resize.items():
            model_1t.resize_input_tensor(
                int(k_str), [int(d) for d in dims], signature_index=sig_idx
            )
        in_bufs = model_1t.create_input_buffers(sig_idx)
        out_bufs = model_1t.create_output_buffers(sig_idx)
        out_meta = _cm_buffer_meta(out_bufs)

        # 1. py_cm_reusable_1t: write -> run_by_index -> read
        last_outs: list[np.ndarray] = []

        def _cm_reusable_1t() -> None:
            nonlocal last_outs
            for buf, arr in zip(in_bufs, input_arrays):
                buf.write(arr)
            model_1t.run_by_index(sig_idx, in_bufs, out_bufs)
            last_outs = [
                buf.read(n_elems, np_type).reshape(shape)
                for buf, (n_elems, np_type, shape) in zip(out_bufs, out_meta)
            ]

        res = _measure_loop(_cm_reusable_1t, cfg)
        res["outputs"] = [_summarize_output_array(a) for a in last_outs]
        variants["py_cm_reusable_1t"] = res

        # 2. py_cm_run_only_1t: pre-populated buffers, pure run_by_index
        for buf, arr in zip(in_bufs, input_arrays):
            buf.write(arr)

        def _cm_run_only_1t() -> None:
            model_1t.run_by_index(sig_idx, in_bufs, out_bufs)

        res_run = _measure_loop(_cm_run_only_1t, cfg)
        run_outs = [
            buf.read(n_elems, np_type).reshape(shape)
            for buf, (n_elems, np_type, shape) in zip(out_bufs, out_meta)
        ]
        res_run["outputs"] = [_summarize_output_array(a) for a in run_outs]
        variants["py_cm_run_only_1t"] = res_run
    finally:
        model_1t.close()

    # --- 4-thread Python CompiledModel ---
    model_4t = cm.CompiledModel.from_file(model_path, environment=env, options=opts_4t)
    try:
        sig_idx = model_4t.get_signature_index(sig_key) if sig_key is not None else 0
        for k_str, dims in raw_resize.items():
            model_4t.resize_input_tensor(
                int(k_str), [int(d) for d in dims], signature_index=sig_idx
            )
        in_bufs_4t = model_4t.create_input_buffers(sig_idx)
        out_bufs_4t = model_4t.create_output_buffers(sig_idx)
        out_meta_4t = _cm_buffer_meta(out_bufs_4t)

        last_outs_4t: list[np.ndarray] = []

        def _cm_reusable_4t() -> None:
            nonlocal last_outs_4t
            for buf, arr in zip(in_bufs_4t, input_arrays):
                buf.write(arr)
            model_4t.run_by_index(sig_idx, in_bufs_4t, out_bufs_4t)
            last_outs_4t = [
                buf.read(n_elems, np_type).reshape(shape)
                for buf, (n_elems, np_type, shape) in zip(out_bufs_4t, out_meta_4t)
            ]

        res_4t = _measure_loop(_cm_reusable_4t, cfg)
        res_4t["outputs"] = [_summarize_output_array(a) for a in last_outs_4t]
        variants["py_cm_reusable_4t"] = res_4t
    finally:
        model_4t.close()

    # --- 1-thread Python Interpreter ---
    it = interp.Interpreter(model_path=model_path, num_threads=1)
    sig_list = it.get_signature_list()
    use_direct_subgraph0 = True
    if sig_key is not None and sig_list:
        sig_keys = list(sig_list.keys())
        if sig_key in sig_keys and sig_keys.index(sig_key) != 0:
            use_direct_subgraph0 = False

    if use_direct_subgraph0:
        in_details = it.get_input_details()
        for k_str, dims in raw_resize.items():
            it.resize_tensor_input(
                in_details[int(k_str)]["index"], [int(d) for d in dims], strict=False
            )
        it.allocate_tensors()
        in_indices = [int(d["index"]) for d in it.get_input_details()]
        out_indices = [int(d["index"]) for d in it.get_output_details()]
        last_interp_outs: list[np.ndarray] = []

        def _interp_1t() -> None:
            nonlocal last_interp_outs
            for tidx, arr in zip(in_indices, input_arrays):
                it.set_tensor(tidx, arr)
            it.invoke()
            last_interp_outs = [it.get_tensor(tidx) for tidx in out_indices]

        res_it = _measure_loop(_interp_1t, cfg)
        res_it["outputs"] = [_summarize_output_array(a) for a in last_interp_outs]
        variants["py_interp_1t"] = res_it
    else:
        sr = it.get_signature_runner(sig_key)
        in_items = sorted(
            sr.get_input_details().items(), key=lambda kv: int(kv[1]["index"])
        )
        out_items = sorted(
            sr.get_output_details().items(), key=lambda kv: int(kv[1]["index"])
        )
        in_names = [name for name, _ in in_items]
        out_names = [name for name, _ in out_items]
        kwargs = {name: arr for name, arr in zip(in_names, input_arrays)}
        last_sr_outs: list[np.ndarray] = []

        def _interp_sr_1t() -> None:
            nonlocal last_sr_outs
            raw_out = sr(**kwargs)
            last_sr_outs = [np.asarray(raw_out[n]) for n in out_names]

        res_it = _measure_loop(_interp_sr_1t, cfg)
        res_it["outputs"] = [_summarize_output_array(a) for a in last_sr_outs]
        variants["py_interp_1t"] = res_it

    # --- Optional Pure NumPy reference ---
    numpy_ref = workload.get("numpy_ref")
    if numpy_ref:
        np_params = workload.get("numpy_params") or {}
        np_fn = _build_numpy_runner(oracle, str(numpy_ref), np_params, input_arrays)
        last_np_outs: list[np.ndarray] = []

        def _np_run() -> None:
            nonlocal last_np_outs
            last_np_outs = np_fn()

        res_np = _measure_loop(_np_run, cfg)
        res_np["outputs"] = [_summarize_output_array(a) for a in last_np_outs]
        variants["numpy"] = res_np

    return {
        "id": wid,
        "category": workload.get("category", "misc"),
        "description": workload.get("description", ""),
        "model": rel_model,
        "variants": variants,
    }


def _benchmark_compile(
    entry: dict[str, Any],
    repo_root: Path,
    env: Any,
    cfg: TimingConfig,
) -> dict[str, Any]:
    cid = str(entry["id"])
    rel_model = str(entry["model"])
    model_path = str((repo_root / rel_model).resolve())
    opts_1t = cm.Options(
        hardware_accelerators=cm.HardwareAccelerator.CPU,
        cpu_options=cm.CpuOptions(num_threads=1),
    )

    res_cm = _measure_with_teardown(
        lambda: cm.CompiledModel.from_file(model_path, environment=env, options=opts_1t),
        lambda m: m.close(),
        cfg,
    )

    def _load_interp() -> Any:
        it = interp.Interpreter(model_path=model_path, num_threads=1)
        it.allocate_tensors()
        return it

    res_interp = _measure_with_teardown(_load_interp, lambda _it: None, cfg)

    return {
        "id": cid,
        "description": entry.get("description", ""),
        "model": rel_model,
        "variants": {
            "py_cm_compile_1t": res_cm,
            "py_interp_compile_1t": res_interp,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Python benchmark runner for ai_edge_litert & NumPy."
    )
    parser.add_argument("--workloads", required=True, help="Path to workloads.json")
    parser.add_argument("--repo-root", required=True, help="Path to repository root")
    parser.add_argument("--out", required=True, help="Output JSON file path")
    parser.add_argument("--quick", action="store_true", help="Run shortened timing mode")
    parser.add_argument(
        "--no-compile", action="store_true", help="Skip compile_workloads benchmarks"
    )
    args = parser.parse_args(argv)

    repo_root = Path(args.repo_root).resolve()
    spec = json.loads(Path(args.workloads).read_text(encoding="utf-8"))
    cfg = TimingConfig.from_json(spec.get("timing", {}), quick=args.quick)
    oracle = _load_oracle_module(repo_root)

    env = env_mod.Environment.create()
    try:
        workload_results: dict[str, Any] = {}
        for w in spec["workloads"]:
            wid = str(w["id"])
            sys.stderr.write(f"[python] benchmarking {wid} ...\n")
            sys.stderr.flush()
            workload_results[wid] = _benchmark_workload(w, repo_root, env, oracle, cfg)

        compile_results: dict[str, Any] = {}
        if not args.no_compile:
            for c in spec.get("compile_workloads", []):
                cid = str(c["id"])
                sys.stderr.write(f"[python] benchmarking compile {cid} ...\n")
                sys.stderr.flush()
                compile_results[cid] = _benchmark_compile(c, repo_root, env, cfg)

        payload = {
            "schema_version": 1,
            "runner": "python",
            "python_version": platform.python_version(),
            "ai_edge_litert_version": str(getattr(ai_edge_litert, "__version__", "unknown")),
            "numpy_version": str(np.__version__),
            "quick": args.quick,
            "timing": cfg.to_json(),
            "workloads": workload_results,
            "compile": compile_results,
        }

        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        sys.stderr.write(f"[python] wrote {out_path}\n")
        sys.stderr.flush()
    finally:
        env.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
