#!/usr/bin/env python3
"""Benchmark the original full-dimensional S1--S7 implementations.

The script imports the standalone experiment files without changing their
algorithms. In particular, no synchronized scalar reduction is used. Each
system evaluates all n components and uses the same structured linear solver
as its corresponding standalone implementation.

Wall-clock times depend on hardware, software, precision, and system load.
For the reference high-precision configurations, S5 and S6 can take a long
time. Use --systems to benchmark a subset.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import importlib.util
import io
from pathlib import Path
import statistics
import sys
from typing import Any

import mpmath as mp

ROOT = Path(__file__).resolve().parent

DEFAULTS = {
    "S1": {"n": 20, "x0": "0.64", "tol": "1e-1023", "dps": 1400, "maxit": 20},
    "S2": {"n": 50, "x0": "0.9", "tol": "1e-1023", "dps": 1400, "maxit": 20},
    "S3": {"n": 200, "x0": "0.1", "tol": "1e-1999", "dps": 2200, "maxit": 20},
    "S4": {"n": 500, "x0": "0.001", "tol": "1e-1023", "dps": 1200, "maxit": 20},
    "S5": {"n": 1079, "x0": "1", "tol": "1e-1024", "dps": 1300, "maxit": 200},
    "S6": {"n": 2024, "x0": "0.1", "tol": "1e-2000", "dps": 2200, "maxit": 200},
    "S7": {"n": 4, "x0": "asymmetric", "tol": "1e-100", "dps": 500, "maxit": 20},
}


def load_module(system: str) -> Any:
    path = ROOT / f"{system.lower()}_m1_m2_m3.py"
    spec = importlib.util.spec_from_file_location(f"faithful_{system.lower()}", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def run_s1_to_s4(module: Any, settings: dict[str, Any]) -> dict[str, dict[str, Any]]:
    with contextlib.redirect_stdout(io.StringIO()):
        r1, r2, r3 = module.run_all(
            settings["n"], settings["x0"], settings["tol"],
            settings["dps"], settings["maxit"],
        )
    return {"M1": r1, "M2": r2, "M3": r3}


def run_s5(module: Any, settings: dict[str, Any]) -> dict[str, dict[str, Any]]:
    module.set_precision(settings["dps"])
    x0 = [mp.mpf(settings["x0"])] * settings["n"]
    tol = mp.mpf(settings["tol"])
    return {
        "M1": module.run_M1(x0, tol, settings["maxit"]),
        "M2": module.run_M2(x0, tol, settings["maxit"]),
        "M3": module.run_M3(x0, tol, settings["maxit"]),
    }


def run_s6(module: Any, settings: dict[str, Any]) -> dict[str, dict[str, Any]]:
    module.set_precision(settings["dps"])
    x0 = [mp.mpf(settings["x0"])] * settings["n"]
    tol = mp.mpf(settings["tol"])
    return {
        "M1": module.run_M1(x0, tol, settings["maxit"]),
        "M2": module.run_M2(x0, tol, settings["maxit"]),
        "M3": module.run_M3(x0, tol, settings["maxit"]),
    }


def run_s7(module: Any, settings: dict[str, Any]) -> dict[str, dict[str, Any]]:
    mp.mp.dps = settings["dps"]
    tol = mp.mpf(settings["tol"])
    output: dict[str, dict[str, Any]] = {}
    for method in ("M1", "M2", "M3"):
        history, elapsed = module.run_method(method, tol, settings["maxit"])
        final = history[-1]
        coc_values = [record.coc for record in history if record.coc is not None]
        output[method] = {
            "iterations": final.iteration,
            "time_sec": elapsed,
            "final_residual_norm": final.residual,
            "order_est": coc_values[-1] if coc_values else mp.nan,
        }
    return output


def normalize(system: str, result: dict[str, Any]) -> dict[str, Any]:
    if system in {"S1", "S2", "S3", "S4"}:
        return {
            "iterations": result["iters"],
            "order": result["p_est"],
            "elapsed": result["time"],
            "residual": result["Fx_norm"],
        }
    if system == "S5":
        return {
            "iterations": result["iterations"],
            "order": result["order_est"],
            "elapsed": result["time_sec"],
            "residual": result["final_residual_norm"],
        }
    if system == "S6":
        return {
            "iterations": result["iterations"],
            "order": result["order_dx"],
            "elapsed": result["time_sec"],
            "residual": result["resnorm"],
        }
    return {
        "iterations": result["iterations"],
        "order": result["order_est"],
        "elapsed": result["time_sec"],
        "residual": result["final_residual_norm"],
    }


def parse_systems(text: str) -> list[str]:
    systems = [item.strip().upper() for item in text.split(",") if item.strip()]
    invalid = [item for item in systems if item not in DEFAULTS]
    if invalid:
        raise argparse.ArgumentTypeError(f"Unknown systems: {', '.join(invalid)}")
    return systems


def mp_text(value: Any, digits: int = 16) -> str:
    if isinstance(value, mp.mpf):
        return mp.nstr(value, digits, min_fixed=0, max_fixed=0)
    return str(value)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--systems", type=parse_systems, default=parse_systems("S1,S2,S3,S4,S5,S6,S7"),
        help="Comma-separated systems. Default: S1,S2,S3,S4,S5,S6,S7.",
    )
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument(
        "--output", type=Path,
        default=ROOT.parent / "results" / "timings" / "execution_time_summary.csv",
    )
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("--repetitions must be positive.")

    rows: list[dict[str, Any]] = []
    for system in args.systems:
        module = load_module(system)
        settings = DEFAULTS[system]
        runner = (
            run_s1_to_s4 if system in {"S1", "S2", "S3", "S4"}
            else run_s5 if system == "S5"
            else run_s6 if system == "S6"
            else run_s7
        )

        per_method_times = {name: [] for name in ("M1", "M2", "M3")}
        reference: dict[str, dict[str, Any]] | None = None
        for repetition in range(1, args.repetitions + 1):
            raw = runner(module, settings)
            reference = {method: normalize(system, value) for method, value in raw.items()}
            for method in ("M1", "M2", "M3"):
                elapsed = float(reference[method]["elapsed"])
                per_method_times[method].append(elapsed)
                print(
                    f"{system} {method}, repetition {repetition}/{args.repetitions}: "
                    f"{elapsed:.6f} s",
                    flush=True,
                )

        assert reference is not None
        for method in ("M1", "M2", "M3"):
            values = per_method_times[method]
            rows.append({
                "System": system,
                "Dimension": settings["n"],
                "Method": method,
                "Repetitions": args.repetitions,
                "Iterations": reference[method]["iterations"],
                "Order_estimate": mp_text(reference[method]["order"]),
                "Final_residual_norm": mp_text(reference[method]["residual"]),
                "Median_elapsed_seconds": f"{statistics.median(values):.9f}",
                "Mean_elapsed_seconds": f"{statistics.mean(values):.9f}",
                "Minimum_elapsed_seconds": f"{min(values):.9f}",
                "Maximum_elapsed_seconds": f"{max(values):.9f}",
            })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Summary written to {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
