#!/usr/bin/env python3
"""Generate logarithmic error plots for S1 and S7.

The S1 computation uses the full 20-dimensional vector implementation and
its Sherman--Morrison Jacobian solver. It does not reduce the problem to a
scalar synchronized equation. The reference scalar root is used only to
measure the error after the iterations have been computed.
"""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path
import sys
from typing import Any, Callable, Sequence

import matplotlib.pyplot as plt
import mpmath as mp

ROOT = Path(__file__).resolve().parent
REPOSITORY = ROOT.parent
FIGURES = REPOSITORY / "figures"
RESULTS = REPOSITORY / "results" / "log_plots"

MP_DPS = 500
TOLERANCE = mp.mpf("1e-100")
MAX_ITERATIONS = 10


def load_module(filename: str, module_name: str) -> Any:
    path = ROOT / filename
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def norm2(vector: Sequence[mp.mpf]) -> mp.mpf:
    return mp.sqrt(mp.fsum(value * value for value in vector))


def coc(errors: list[mp.mpf]) -> mp.mpf | None:
    if len(errors) < 3:
        return None
    e0, e1, e2 = errors[-3:]
    if min(e0, e1, e2) <= 0:
        return None
    denominator = mp.log(e1 / e0)
    if denominator == 0:
        return None
    return mp.log(e2 / e1) / denominator


def s1_reference_root(n: int, initial_value: mp.mpf) -> mp.mpf:
    function = lambda t: t - mp.cos((2 - n) * t)
    # Select the root reached from the synchronized initial value.
    return mp.findroot(function, (initial_value - mp.mpf("0.02"), initial_value + mp.mpf("0.02")))


def s1_step(module: Any, method: str, x: list[mp.mpf], fx: list[mp.mpf]) -> tuple[list[mp.mpf], list[mp.mpf]]:
    y, _ = module.newton_step(x, fx)
    fy = module.F_vec(y)

    if method == "M1":
        weight = module.elemwise_div(module.vec_add(fx, module.vec_scale(fy, 2)), fx)
        direction_y = module.solve_Jx_b_via_sherman(x, fy)
        z = module.vec_sub(y, module.elemwise_mul(weight, direction_y))
        fz = module.F_vec(z)
        direction_z = module.solve_Jx_b_via_sherman(x, fz)
        x_next = module.vec_sub(z, module.elemwise_mul(weight, direction_z))

    elif method == "M2":
        direction_y = module.solve_Jx_b_via_sherman(x, fy)
        z = module.vec_sub(y, module.vec_scale(direction_y, 5))
        fz = module.F_vec(z)
        combined = module.vec_add(module.vec_scale(fy, 9), fz)
        x_next = module.vec_sub(
            y,
            module.vec_scale(module.solve_Jx_b_via_sherman(x, combined), mp.mpf(1) / 5),
        )

    elif method == "M3":
        def apply_weight(right_hand_side: list[mp.mpf]) -> list[mp.mpf]:
            q = module.solve_Jx_b_via_sherman(x, right_hand_side)
            sine_y, _ = module.J_struct_s_and_Dinv(y)
            diagonal_product = [(1 + 2 * sine_y[i]) * q[i] for i in range(len(x))]
            sum_q = mp.fsum(q)
            jy_q = [diagonal_product[i] - sine_y[i] * sum_q for i in range(len(x))]
            transformed = module.solve_Jx_b_via_sherman(x, jy_q)
            return module.vec_sub(module.vec_scale(q, 2), transformed)

        z = module.vec_sub(y, apply_weight(fy))
        fz = module.F_vec(z)
        x_next = module.vec_sub(z, apply_weight(fz))

    else:
        raise ValueError(method)

    return x_next, module.F_vec(x_next)


def run_s1(module: Any, method: str) -> list[dict[str, mp.mpf | int | None]]:
    n = 20
    x = [mp.mpf("0.64") for _ in range(n)]
    root_scalar = s1_reference_root(n, mp.mpf("0.64"))
    root = [root_scalar for _ in range(n)]
    fx = module.F_vec(x)
    history: list[dict[str, mp.mpf | int | None]] = []
    errors: list[mp.mpf] = []

    for iteration in range(MAX_ITERATIONS + 1):
        error = norm2([x[i] - root[i] for i in range(n)])
        residual = norm2(fx)
        errors.append(error)
        history.append({"iteration": iteration, "error": error, "residual": residual, "coc": coc(errors)})
        if residual <= TOLERANCE:
            break
        x, fx = s1_step(module, method, x, fx)
    return history


def run_s7(module: Any, method: str) -> list[dict[str, mp.mpf | int | None]]:
    x = [mp.mpf("0.22"), mp.mpf("-0.32"), mp.mpf("0.44"), mp.mpf("-0.52")]
    root = module.reference_root()
    fx = module.F(x)
    step = {"M1": module.m1_step, "M2": module.m2_step, "M3": module.m3_step}[method]
    history: list[dict[str, mp.mpf | int | None]] = []
    errors: list[mp.mpf] = []

    for iteration in range(MAX_ITERATIONS + 1):
        error = norm2([x[i] - root[i] for i in range(4)])
        residual = norm2(fx)
        errors.append(error)
        history.append({"iteration": iteration, "error": error, "residual": residual, "coc": coc(errors)})
        if residual <= TOLERANCE:
            break
        x, fx = step(x, fx)
    return history


def write_csv(problem: str, results: dict[str, list[dict[str, Any]]]) -> None:
    path = RESULTS / f"log_error_{problem}.csv"
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["Problem", "Method", "Iteration", "Error_2_norm", "Log10_error", "Residual_2_norm", "COC"])
        for method, history in results.items():
            for row in history:
                error = row["error"]
                writer.writerow([
                    problem,
                    method,
                    row["iteration"],
                    mp.nstr(error, 25),
                    mp.nstr(mp.log10(error), 25),
                    mp.nstr(row["residual"], 25),
                    "" if row["coc"] is None else mp.nstr(row["coc"], 25),
                ])


def plot(problem: str, title: str, results: dict[str, list[dict[str, Any]]]) -> None:
    figure, axis = plt.subplots(figsize=(7.0, 4.6))
    for method, history in results.items():
        axis.plot(
            [int(row["iteration"]) for row in history],
            [float(mp.log10(row["error"])) for row in history],
            marker="o",
            linewidth=1.6,
            label=method,
        )
    axis.set_title(title)
    axis.set_xlabel("Iteration")
    axis.set_ylabel(r"$\log_{10}\|x_k-x_\ast\|_2$")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(FIGURES / f"log_error_{problem}.png", dpi=300, bbox_inches="tight")
    figure.savefig(FIGURES / f"log_error_{problem}.pdf", bbox_inches="tight")
    plt.close(figure)


def main() -> int:
    mp.mp.dps = MP_DPS
    FIGURES.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    s1 = load_module("s1_m1_m2_m3.py", "faithful_s1_plots")
    s7 = load_module("s7_m1_m2_m3.py", "faithful_s7_plots")

    s1_results = {method: run_s1(s1, method) for method in ("M1", "M2", "M3")}
    s7_results = {method: run_s7(s7, method) for method in ("M1", "M2", "M3")}

    write_csv("S1", s1_results)
    write_csv("S7", s7_results)
    plot("S1", "S1 (n = 20): logarithmic error", s1_results)
    plot("S7", "S7: logarithmic error", s7_results)

    print(f"Figures written to {FIGURES.resolve()}")
    print(f"Data written to {RESULTS.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
