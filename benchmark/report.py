#!/usr/bin/env python3
"""Machine metadata recorder and Markdown report renderer for litert benchmarks."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
from typing import Any


# ---------------------------------------------------------------------------
# Formatting Helpers
# ---------------------------------------------------------------------------


def _fmt_ns(ns: float | None) -> str:
    if ns is None or math.isnan(ns):
        return "—"
    if ns < 1_000.0:
        return f"{ns:.0f} ns"
    if ns < 10_000.0:
        return f"{ns / 1e3:.2f} µs"
    if ns < 100_000.0:
        return f"{ns / 1e3:.1f} µs"
    if ns < 1_000_000.0:
        return f"{ns / 1e3:.0f} µs"
    if ns < 10_000_000.0:
        return f"{ns / 1e6:.2f} ms"
    if ns < 100_000_000.0:
        return f"{ns / 1e6:.1f} ms"
    if ns < 1_000_000_000.0:
        return f"{ns / 1e6:.0f} ms"
    return f"{ns / 1e9:.2f} s"


def _fmt_signed_ns(ns: float | None) -> str:
    if ns is None or math.isnan(ns):
        return "—"
    sign = "+" if ns >= 0 else "-"
    return f"{sign}{_fmt_ns(abs(ns))}"


def _fmt_cell(ns: float | None, baseline_ns: float | None = None) -> str:
    if ns is None:
        return "—"
    base = _fmt_ns(ns)
    if baseline_ns is None or baseline_ns <= 0:
        return base
    ratio = ns / baseline_ns
    if ratio < 10.0:
        return f"{base} ({ratio:.2f}×)"
    if ratio < 100.0:
        return f"{base} ({ratio:.1f}×)"
    return f"{base} ({ratio:.0f}×)"


def _median(vals: list[float]) -> float:
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return math.nan
    mid = n // 2
    if n % 2 == 1:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


# ---------------------------------------------------------------------------
# Subcommand: machine
# ---------------------------------------------------------------------------


def _run_cmd(cmd: list[str]) -> str:
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True, timeout=10)
        return out.strip()
    except Exception:
        return ""


def _parse_cpuinfo() -> dict[str, Any]:
    info: dict[str, Any] = {
        "cpu_model": platform.processor() or "unknown",
        "logical_cpus": os.cpu_count() or 0,
        "physical_cores": None,
        "caches": {},
        "simd_flags": [],
    }

    interesting_flags = [
        "sse4_1",
        "sse4_2",
        "avx",
        "avx2",
        "fma",
        "f16c",
        "avx512f",
        "avx512bw",
        "avx512vl",
        "avx512_vnni",
        "avx512_bf16",
        "amx_bf16",
        "neon",
        "asimd",
        "asimddp",
        "sve",
    ]

    cpuinfo_path = Path("/proc/cpuinfo")
    if cpuinfo_path.is_file():
        text = cpuinfo_path.read_text(encoding="utf-8", errors="replace")
        m_model = re.search(r"^model name\s*:\s*(.+)$", text, re.MULTILINE)
        if m_model:
            info["cpu_model"] = m_model.group(1).strip()
        m_flags = re.search(r"^(?:flags|Features)\s*:\s*(.+)$", text, re.MULTILINE)
        if m_flags:
            present = set(m_flags.group(1).split())
            info["simd_flags"] = [f for f in interesting_flags if f in present]

    lscpu_out = _run_cmd(["lscpu"])
    if lscpu_out:
        kv: dict[str, str] = {}
        for line in lscpu_out.splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                kv[k.strip()] = v.strip()
        if "Model name" in kv and kv["Model name"]:
            info["cpu_model"] = kv["Model name"]
        try:
            cps = int(kv.get("Core(s) per socket", "0"))
            socks = int(kv.get("Socket(s)", "0"))
            if cps > 0 and socks > 0:
                info["physical_cores"] = cps * socks
        except ValueError:
            pass
        caches: dict[str, str] = {}
        for label in ("L1d cache", "L1i cache", "L2 cache", "L3 cache"):
            if label in kv:
                caches[label.replace(" cache", "")] = kv[label]
        if caches:
            info["caches"] = caches

    return info


def _read_package_version(repo_root: Path | None) -> str | None:
    if repo_root is None:
        return None
    pubspec = repo_root / "pubspec.yaml"
    if not pubspec.is_file():
        return None
    m = re.search(
        r"^version:\s*([^\s#]+)",
        pubspec.read_text(encoding="utf-8", errors="replace"),
        re.MULTILINE,
    )
    return m.group(1).strip() if m else None


def _cmd_machine(args: argparse.Namespace) -> int:
    cpu = _parse_cpuinfo()
    load_avg: list[float] | None = None
    try:
        load_avg = [round(v, 2) for v in os.getloadavg()]
    except OSError:
        load_avg = None

    dart_version = _run_cmd(["dart", "--version"])

    ai_edge_litert_ver = "not installed"
    numpy_ver = "not installed"
    try:
        import ai_edge_litert  # type: ignore[import-not-found]

        ai_edge_litert_ver = str(getattr(ai_edge_litert, "__version__", "unknown"))
    except Exception:
        pass
    try:
        import numpy as np  # type: ignore[import-not-found]

        numpy_ver = str(np.__version__)
    except Exception:
        pass

    repo_root = Path(args.repo_root).resolve() if args.repo_root else None
    payload = {
        "schema_version": 1,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hostname": platform.node(),
        "os": platform.platform(),
        "kernel": platform.release(),
        "arch": platform.machine(),
        "cpu_model": cpu["cpu_model"],
        "logical_cpus": cpu["logical_cpus"],
        "physical_cores": cpu["physical_cores"],
        "caches": cpu["caches"],
        "simd_flags": cpu["simd_flags"],
        "load_avg": load_avg,
        "dart_version": dart_version,
        "package_litert_version": _read_package_version(repo_root),
        "python_version": platform.python_version(),
        "ai_edge_litert_version": ai_edge_litert_ver,
        "numpy_version": numpy_ver,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    sys.stderr.write(f"[report] wrote machine info to {out_path}\n")
    return 0


# ---------------------------------------------------------------------------
# Subcommand: render
# ---------------------------------------------------------------------------


def _load_rounds(results_dir: Path, prefix: str) -> list[dict[str, Any]]:
    files = sorted(results_dir.glob(f"{prefix}-*.json"))
    # Sort numerically by suffix if present (e.g., dart-1.json, dart-2.json, dart-10.json)
    def _sort_key(p: Path) -> tuple[int, str]:
        m = re.search(r"-(\d+)\.json$", p.name)
        return (int(m.group(1)) if m else 0, p.name)

    files.sort(key=_sort_key)
    return [json.loads(p.read_text(encoding="utf-8")) for p in files]


def _aggregate_variant(
    rounds: list[dict[str, Any]],
    section: str,
    item_id: str,
    variant: str,
) -> dict[str, Any] | None:
    medians: list[float] = []
    rel_iqrs: list[float] = []
    iters_list: list[int] = []
    first_outputs: list[dict[str, Any]] | None = None

    for r in rounds:
        sec = r.get(section) or {}
        entry = sec.get(item_id)
        if not entry:
            continue
        v = (entry.get("variants") or {}).get(variant)
        if not v:
            continue
        med = float(v["median_ns"])
        iqr = float(v.get("iqr_ns", 0.0))
        medians.append(med)
        if med > 0:
            rel_iqrs.append((iqr / med) * 100.0)
        iters_list.append(int(v.get("iterations_per_sample", 1)))
        if first_outputs is None and "outputs" in v:
            first_outputs = v["outputs"]

    if not medians:
        return None

    agg_med = _median(medians)
    round_spread_pct = (
        ((max(medians) - min(medians)) / agg_med) * 100.0
        if len(medians) >= 2 and agg_med > 0
        else 0.0
    )
    return {
        "median_ns": agg_med,
        "round_medians_ns": medians,
        "round_spread_pct": round_spread_pct,
        "within_round_iqr_pct": _median(rel_iqrs) if rel_iqrs else 0.0,
        "iterations_per_sample": int(round(_median([float(x) for x in iters_list]))),
        "rounds": len(medians),
        "outputs": first_outputs,
    }


def _compare_outputs(
    ref_outputs: list[dict[str, Any]],
    cand_outputs: list[dict[str, Any]],
    *,
    atol: float,
    rtol: float,
    int_tol: int,
) -> tuple[bool, float, float, str]:
    """Compare output digests. Returns (ok, max_abs_err, max_rel_l2_err, reason)."""
    if len(ref_outputs) != len(cand_outputs):
        return (
            False,
            math.inf,
            math.inf,
            f"output tensor count mismatch: {len(ref_outputs)} vs {len(cand_outputs)}",
        )

    max_abs = 0.0
    max_rel_l2 = 0.0

    for idx, (r, c) in enumerate(zip(ref_outputs, cand_outputs)):
        if r.get("dtype") != c.get("dtype"):
            return (
                False,
                math.inf,
                math.inf,
                f"out[{idx}] dtype mismatch: {r.get('dtype')} vs {c.get('dtype')}",
            )
        if r.get("shape") != c.get("shape"):
            return (
                False,
                math.inf,
                math.inf,
                f"out[{idx}] shape mismatch: {r.get('shape')} vs {c.get('shape')}",
            )
        dtype = str(r["dtype"])
        n_elems = int(r["num_elements"])
        r_vals = r.get("first_values") or []
        c_vals = c.get("first_values") or []
        if len(r_vals) != len(c_vals):
            return (
                False,
                math.inf,
                math.inf,
                f"out[{idx}] sampled length mismatch: {len(r_vals)} vs {len(c_vals)}",
            )

        is_float = dtype.startswith("float")
        for j, (rv, cv) in enumerate(zip(r_vals, c_vals)):
            diff = abs(float(rv) - float(cv))
            if diff > max_abs:
                max_abs = diff
            if is_float:
                tol = atol + rtol * max(abs(float(rv)), abs(float(cv)))
                if diff > tol:
                    return (
                        False,
                        max_abs,
                        max_rel_l2,
                        f"out[{idx}][{j}] mismatch: {rv} vs {cv} (diff={diff:.3e} > tol={tol:.3e})",
                    )
            else:
                if diff > int_tol:
                    return (
                        False,
                        max_abs,
                        max_rel_l2,
                        f"out[{idx}][{j}] int mismatch: {rv} vs {cv} (diff={diff} > {int_tol})",
                    )

        r_l2 = float(r["l2_norm"])
        c_l2 = float(c["l2_norm"])
        l2_diff = abs(r_l2 - c_l2)
        denom = max(abs(r_l2), abs(c_l2), 1e-12)
        rel_l2 = l2_diff / denom if max(abs(r_l2), abs(c_l2)) > 1e-12 else l2_diff
        if rel_l2 > max_rel_l2:
            max_rel_l2 = rel_l2

        if is_float:
            l2_tol = atol * math.sqrt(max(1, n_elems)) + rtol * max(abs(r_l2), abs(c_l2))
            if l2_diff > l2_tol:
                return (
                    False,
                    max_abs,
                    max_rel_l2,
                    f"out[{idx}] L2 norm mismatch: {r_l2:.6g} vs {c_l2:.6g} (diff={l2_diff:.3e} > tol={l2_tol:.3e})",
                )
        else:
            l2_int_tol = int_tol * math.sqrt(max(1, n_elems)) + 1e-6
            if l2_diff > l2_int_tol:
                return (
                    False,
                    max_abs,
                    max_rel_l2,
                    f"out[{idx}] int L2 norm mismatch: {r_l2:.6g} vs {c_l2:.6g}",
                )

    return True, max_abs, max_rel_l2, "ok"


def _cmd_render(args: argparse.Namespace) -> int:
    results_dir = Path(args.dir).resolve()
    dart_rounds = _load_rounds(results_dir, "dart")
    py_rounds = _load_rounds(results_dir, "python")
    if not dart_rounds and not py_rounds:
        sys.stderr.write(f"ERROR: no dart-*.json or python-*.json found in {results_dir}\n")
        return 1

    machine_path = results_dir / "machine.json"
    machine: dict[str, Any] = (
        json.loads(machine_path.read_text(encoding="utf-8"))
        if machine_path.is_file()
        else {}
    )

    # Determine workload & compile ID order.
    workload_ids: list[str] = []
    compile_ids: list[str] = []
    if args.workloads and Path(args.workloads).is_file():
        spec = json.loads(Path(args.workloads).read_text(encoding="utf-8"))
        workload_ids = [str(w["id"]) for w in spec.get("workloads", [])]
        compile_ids = [str(c["id"]) for c in spec.get("compile_workloads", [])]
    else:
        src = dart_rounds[0] if dart_rounds else py_rounds[0]
        workload_ids = list((src.get("workloads") or {}).keys())
        compile_ids = list((src.get("compile") or {}).keys())

    # Aggregate inference results.
    dart_variants = [
        "dart_reusable_1t",
        "dart_run_only_1t",
        "dart_oneshot_1t",
        "dart_raw_ffi_1t",
        "dart_reusable_4t",
    ]
    py_variants = [
        "py_cm_reusable_1t",
        "py_cm_run_only_1t",
        "py_cm_reusable_4t",
        "py_interp_1t",
        "numpy",
    ]

    agg: dict[str, dict[str, dict[str, Any] | None]] = {}
    for wid in workload_ids:
        row: dict[str, dict[str, Any] | None] = {}
        for v in dart_variants:
            row[v] = _aggregate_variant(dart_rounds, "workloads", wid, v)
        for v in py_variants:
            row[v] = _aggregate_variant(py_rounds, "workloads", wid, v)
        agg[wid] = row

    # Aggregate compile results.
    compile_agg: dict[str, dict[str, dict[str, Any] | None]] = {}
    for cid in compile_ids:
        compile_agg[cid] = {
            "dart_compile_1t": _aggregate_variant(dart_rounds, "compile", cid, "dart_compile_1t"),
            "py_cm_compile_1t": _aggregate_variant(py_rounds, "compile", cid, "py_cm_compile_1t"),
            "py_interp_compile_1t": _aggregate_variant(py_rounds, "compile", cid, "py_interp_compile_1t"),
        }

    # --- Correctness cross-checks ---
    check_groups = [
        ("Dart `run()` / raw FFI / one-shot vs Dart reusable 1t", ["dart_run_only_1t", "dart_raw_ffi_1t", "dart_oneshot_1t"], 1e-5, 1e-5, 0),
        ("Dart reusable 4t vs Dart reusable 1t", ["dart_reusable_4t"], 5e-4, 2e-3, 0),
        ("Python `CompiledModel` 1t vs Dart reusable 1t", ["py_cm_reusable_1t", "py_cm_run_only_1t"], 1e-4, 1e-4, 0),
        ("Python `CompiledModel` 4t vs Dart reusable 1t", ["py_cm_reusable_4t"], 5e-4, 2e-3, 0),
        ("Python `Interpreter` 1t vs Dart reusable 1t", ["py_interp_1t"], 5e-4, 2e-3, 1),
        ("Pure NumPy oracle vs Dart reusable 1t", ["numpy"], 5e-4, 2e-3, 1),
    ]

    correctness_rows: list[dict[str, Any]] = []
    failures: list[str] = []
    total_checks = 0
    passed_checks = 0

    for label, variants_to_check, atol, rtol, int_tol in check_groups:
        grp_checked = 0
        grp_passed = 0
        grp_max_abs = 0.0
        grp_max_rel_l2 = 0.0
        for wid in workload_ids:
            ref = agg[wid].get("dart_reusable_1t")
            if not ref or not ref.get("outputs"):
                continue
            for vname in variants_to_check:
                cand = agg[wid].get(vname)
                if not cand or not cand.get("outputs"):
                    continue
                grp_checked += 1
                total_checks += 1
                ok, max_abs, max_rel_l2, reason = _compare_outputs(
                    ref["outputs"],
                    cand["outputs"],
                    atol=atol,
                    rtol=rtol,
                    int_tol=int_tol,
                )
                if max_abs > grp_max_abs:
                    grp_max_abs = max_abs
                if max_rel_l2 > grp_max_rel_l2:
                    grp_max_rel_l2 = max_rel_l2
                if ok:
                    grp_passed += 1
                    passed_checks += 1
                else:
                    failures.append(f"{wid} [{vname}]: {reason}")
        correctness_rows.append(
            {
                "label": label,
                "passed": grp_passed,
                "checked": grp_checked,
                "max_abs": grp_max_abs,
                "max_rel_l2": grp_max_rel_l2,
            }
        )

    # --- Build Markdown Report ---
    lines: list[str] = []
    n_rounds = max(len(dart_rounds), len(py_rounds))
    is_quick = any(r.get("quick") for r in dart_rounds + py_rounds)
    mode_label = "quick smoke run" if is_quick else f"{n_rounds}-round benchmark"

    lines.append("# `package:litert` Benchmark Results")
    lines.append("")
    lines.append(
        f"Generated from {mode_label} (`{len(dart_rounds)}` Dart AOT round(s), "
        f"`{len(py_rounds)}` Python round(s), `{len(workload_ids)}` workloads)."
    )
    lines.append("")

    # Table 1: End-to-end inference
    lines.append("## End-to-End Inference Latency (write + run + read)")
    lines.append("")
    lines.append(
        "Median time per call across rounds. Ratios in parentheses are relative to "
        "`ours reusable 1t` (`< 1.00×` = faster, `> 1.00×` = slower)."
    )
    lines.append("")
    lines.append(
        "| Workload | ours reusable 1t | ours one-shot 1t | ours reusable 4t | "
        "py CompiledModel 1t | py CompiledModel 4t | py Interpreter 1t | numpy |"
    )
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for wid in workload_ids:
        r = agg[wid]
        base = r["dart_reusable_1t"]["median_ns"] if r["dart_reusable_1t"] else None
        cols = [
            f"`{wid}`",
            _fmt_ns(base),
            _fmt_cell(r["dart_oneshot_1t"]["median_ns"] if r["dart_oneshot_1t"] else None, base),
            _fmt_cell(r["dart_reusable_4t"]["median_ns"] if r["dart_reusable_4t"] else None, base),
            _fmt_cell(r["py_cm_reusable_1t"]["median_ns"] if r["py_cm_reusable_1t"] else None, base),
            _fmt_cell(r["py_cm_reusable_4t"]["median_ns"] if r["py_cm_reusable_4t"] else None, base),
            _fmt_cell(r["py_interp_1t"]["median_ns"] if r["py_interp_1t"] else None, base),
            _fmt_cell(r["numpy"]["median_ns"] if r["numpy"] else None, base),
        ]
        lines.append("| " + " | ".join(cols) + " |")
    lines.append("")

    # Table 2: Pure dispatch & kernel execution
    lines.append("## Pure Dispatch & Kernel Execution (`run()` only, no host copy, 1 thread)")
    lines.append("")
    lines.append(
        "Pre-populated `TensorBuffer`s, timing pure inference dispatch without host copy. "
        "Ratios in parentheses are relative to `ours run() 1t`."
    )
    lines.append("")
    lines.append(
        "| Workload | ours run() 1t | ours raw FFI 1t | py CompiledModel run() 1t | "
        "Dart wrapper overhead (`run()` − raw FFI) |"
    )
    lines.append("| :--- | ---: | ---: | ---: | ---: |")
    for wid in workload_ids:
        r = agg[wid]
        run1 = r["dart_run_only_1t"]["median_ns"] if r["dart_run_only_1t"] else None
        raw1 = r["dart_raw_ffi_1t"]["median_ns"] if r["dart_raw_ffi_1t"] else None
        py1 = r["py_cm_run_only_1t"]["median_ns"] if r["py_cm_run_only_1t"] else None
        overhead = (run1 - raw1) if (run1 is not None and raw1 is not None) else None
        cols = [
            f"`{wid}`",
            _fmt_ns(run1),
            _fmt_cell(raw1, run1),
            _fmt_cell(py1, run1),
            _fmt_signed_ns(overhead),
        ]
        lines.append("| " + " | ".join(cols) + " |")
    lines.append("")

    # Table 3: Model load + compile time
    if compile_ids and any(
        any(v is not None for v in compile_agg[cid].values()) for cid in compile_ids
    ):
        lines.append("## Model Load + Compile Latency (1 thread)")
        lines.append("")
        lines.append(
            "One-time model load + compilation latency (`Model.fromFile` + `CompiledModel.fromModel` "
            "in Dart vs `CompiledModel.from_file` and `Interpreter` + `allocate_tensors` in Python; "
            "disposal excluded from timing). Ratios relative to `ours CompiledModel`."
        )
        lines.append("")
        lines.append("| Model | ours CompiledModel | py CompiledModel | py Interpreter |")
        lines.append("| :--- | ---: | ---: | ---: |")
        for cid in compile_ids:
            c = compile_agg[cid]
            base = c["dart_compile_1t"]["median_ns"] if c["dart_compile_1t"] else None
            py_cm = c["py_cm_compile_1t"]["median_ns"] if c["py_cm_compile_1t"] else None
            py_it = c["py_interp_compile_1t"]["median_ns"] if c["py_interp_compile_1t"] else None
            lines.append(
                f"| `{cid}` | {_fmt_ns(base)} | {_fmt_cell(py_cm, base)} | {_fmt_cell(py_it, base)} |"
            )
        lines.append("")

    # Correctness Summary
    lines.append("## Correctness Verification")
    lines.append("")
    status_str = "PASS" if not failures else f"FAIL ({len(failures)} failure(s))"
    lines.append(
        f"Status: **{status_str}** ({passed_checks}/{total_checks} cross-runtime output checks passed "
        f"on bit-identical deterministic inputs)."
    )
    lines.append("")
    lines.append("| Comparison | Passed | Max Sampled Abs Diff | Max Rel L2 Diff |")
    lines.append("| :--- | :---: | ---: | ---: |")
    for row in correctness_rows:
        if row["checked"] == 0:
            continue
        lines.append(
            f"| {row['label']} | {row['passed']}/{row['checked']} | "
            f"{row['max_abs']:.2e} | {row['max_rel_l2']:.2e} |"
        )
    lines.append("")
    if failures:
        lines.append("### Failures")
        lines.append("")
        for f in failures:
            lines.append(f"- `{f}`")
        lines.append("")

    # Noise & Stability
    lines.append("## Measurement Stability")
    lines.append("")
    all_variants = dart_variants + py_variants
    lines.append("| Variant | Median Within-Round IQR | Median Round-to-Round Spread |")
    lines.append("| :--- | ---: | ---: |")
    for v in all_variants:
        iqrs = [
            agg[w][v]["within_round_iqr_pct"]
            for w in workload_ids
            if agg[w].get(v) is not None
        ]
        spreads = [
            agg[w][v]["round_spread_pct"]
            for w in workload_ids
            if agg[w].get(v) is not None and agg[w][v]["rounds"] >= 2
        ]
        if not iqrs:
            continue
        iqr_s = f"{_median(iqrs):.2f}%"
        spr_s = f"{_median(spreads):.2f}%" if spreads else "—"
        lines.append(f"| `{v}` | {iqr_s} | {spr_s} |")
    lines.append("")

    # Machine and Versions
    lines.append("## Machine and Versions")
    lines.append("")
    abi_ver = (
        dart_rounds[0].get("litert_abi_version")
        if dart_rounds
        else machine.get("litert_abi_version")
    )
    dart_ver = machine.get("dart_version") or (
        dart_rounds[0].get("dart_version") if dart_rounds else "unknown"
    )
    py_ver = machine.get("python_version") or (
        py_rounds[0].get("python_version") if py_rounds else "unknown"
    )
    ai_edge_ver = machine.get("ai_edge_litert_version") or (
        py_rounds[0].get("ai_edge_litert_version") if py_rounds else "unknown"
    )
    np_ver = machine.get("numpy_version") or (
        py_rounds[0].get("numpy_version") if py_rounds else "unknown"
    )
    caches = machine.get("caches") or {}
    cache_str = ", ".join(f"{k}: {v}" for k, v in caches.items()) if caches else "unknown"
    simd_str = ", ".join(machine.get("simd_flags") or []) or "unknown"
    cores_str = str(machine.get("logical_cpus", "unknown"))
    if machine.get("physical_cores"):
        cores_str = f"{machine['physical_cores']} physical / {cores_str} logical"
    load_str = (
        ", ".join(f"{x:.2f}" for x in machine["load_avg"])
        if machine.get("load_avg")
        else "unknown"
    )

    lines.append(f"- **Timestamp (UTC)**: {machine.get('timestamp_utc', 'unknown')}")
    lines.append(f"- **CPU**: {machine.get('cpu_model', 'unknown')} ({cores_str})")
    lines.append(f"- **Caches**: {cache_str}")
    lines.append(f"- **SIMD flags**: `{simd_str}`")
    lines.append(f"- **OS / Kernel**: {machine.get('os', 'unknown')} (`{machine.get('arch', 'unknown')}`)")
    lines.append(f"- **Load average at start**: {load_str}")
    lines.append(f"- **Dart SDK**: {dart_ver}")
    if machine.get("package_litert_version"):
        lines.append(f"- **`package:litert`**: `{machine['package_litert_version']}`")
    if abi_ver:
        lines.append(f"- **LiteRT runtime ABI**: `{abi_ver}`")
    lines.append(f"- **Python**: `{py_ver}`")
    lines.append(f"- **`ai-edge-litert`**: `{ai_edge_ver}`")
    lines.append(f"- **NumPy**: `{np_ver}` (BLAS constrained to 1 thread)")
    lines.append("")

    # Methodology
    timing_meta = (
        dart_rounds[0].get("timing")
        if dart_rounds
        else (py_rounds[0].get("timing") if py_rounds else {})
    )
    lines.append("## Methodology")
    lines.append("")
    lines.append(
        "- **AOT Dart binary**: `benchmark/dart/bin/litert_bench.dart` is compiled ahead-of-time "
        "via `dart build cli` (bundling the `libLiteRt` native asset) so no JIT warmup or "
        "`dart run` overhead is measured."
    )
    lines.append(
        "- **Bit-identical inputs**: Both Dart and Python synthesize identical deterministic inputs "
        "using 64-bit integer arithmetic mapped to exact dyadic `float32` rationals, `int8` values "
        "in `[-60, 60]`, and `int32` indices in `[0, 127]`."
    )
    lines.append(
        f"- **Adaptive sampling**: Each variant warms up for ≥ {timing_meta.get('warmup_ms', 100)} ms, "
        f"calibrates an inner repeat count targeting ≥ {timing_meta.get('min_sample_ms', 20)} ms per sample, "
        f"and collects up to {timing_meta.get('samples', 15)} samples "
        f"(minimum {timing_meta.get('min_samples', 5)}, capped at {timing_meta.get('max_seconds_per_case', 3.0)} s/case)."
    )
    lines.append(
        f"- **Multi-round aggregation & serialization**: `benchmark/run.sh` acquires an exclusive `flock` "
        f"lock, runs {n_rounds} independent round(s) of Dart and Python, and reports the median of round medians."
    )
    lines.append(
        "- **Fair single-thread NumPy baseline**: `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, and "
        "`MKL_NUM_THREADS=1` keep NumPy single-threaded in the 1-thread comparison while LiteRT's "
        "pthreadpool remains controlled exclusively by `num_threads`."
    )
    lines.append("")

    # Interpretation (inlined if provided and exists)
    if args.interpretation:
        interp_path = Path(args.interpretation)
        if interp_path.is_file():
            interp_text = interp_path.read_text(encoding="utf-8").strip()
            if interp_text:
                lines.append("## Interpretation")
                lines.append("")
                lines.append(interp_text)
                lines.append("")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    sys.stderr.write(
        f"[report] rendered {out_path} ({passed_checks}/{total_checks} correctness checks passed)\n"
    )
    if failures:
        for f in failures:
            sys.stderr.write(f"[report] CORRECTNESS FAILURE: {f}\n")
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Machine metadata & Markdown report generator for litert benchmarks."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_mach = sub.add_parser("machine", help="Record machine and version metadata JSON")
    p_mach.add_argument("--out", required=True, help="Output machine.json path")
    p_mach.add_argument("--repo-root", default=None, help="Repository root path")
    p_mach.set_defaults(func=_cmd_machine)

    p_rend = sub.add_parser("render", help="Render RESULTS.md from benchmark JSON outputs")
    p_rend.add_argument("--dir", required=True, help="Directory containing dart-*.json & python-*.json")
    p_rend.add_argument("--out", required=True, help="Output RESULTS.md path")
    p_rend.add_argument("--interpretation", default=None, help="Optional interpretation.md to inline")
    p_rend.add_argument("--workloads", default=None, help="Optional workloads.json for ordering")
    p_rend.set_defaults(func=_cmd_render)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
