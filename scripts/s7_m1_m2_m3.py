#!/usr/bin/env python3
"""Run methods M1, M2, and M3 on the coupled system S7.

System S7 is four-dimensional and uses an asymmetric initial approximation.
The code uses arbitrary precision, one dense LU factorization per iteration,
and reference-error computational orders of convergence.
"""

from __future__ import annotations

import argparse
import csv
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import mpmath as mp

Vector = List[mp.mpf]

GAMMA_TEXT = ("0.5", "-0.75", "1", "-1.25")
BETA_TEXT = ("0.1", "0.2", "0.3", "0.4")
COUPLING_TEXT = (
    ("0", "1", "0.5", "1/3"),
    ("0.5", "0", "1", "0.25"),
    ("1/3", "0.5", "0", "1"),
    ("1", "1/3", "0.5", "0"),
)


def number(value: str) -> mp.mpf:
    """Convert a decimal or simple rational at the active precision."""
    if "/" in value:
        numerator, denominator = value.split("/", maxsplit=1)
        return mp.mpf(numerator) / mp.mpf(denominator)
    return mp.mpf(value)


def gamma() -> Vector:
    return [number(value) for value in GAMMA_TEXT]


def beta() -> Vector:
    return [number(value) for value in BETA_TEXT]


def coupling() -> Tuple[Tuple[mp.mpf, ...], ...]:
    return tuple(
        tuple(number(value) for value in row)
        for row in COUPLING_TEXT
    )


def add(a: Sequence[mp.mpf], b: Sequence[mp.mpf]) -> Vector:
    return [a[i] + b[i] for i in range(len(a))]


def subtract(a: Sequence[mp.mpf], b: Sequence[mp.mpf]) -> Vector:
    return [a[i] - b[i] for i in range(len(a))]


def scale(a: Sequence[mp.mpf], scalar: mp.mpf) -> Vector:
    return [scalar * value for value in a]


def hadamard(a: Sequence[mp.mpf], b: Sequence[mp.mpf]) -> Vector:
    return [a[i] * b[i] for i in range(len(a))]


def hadamard_divide(a: Sequence[mp.mpf], b: Sequence[mp.mpf]) -> Vector:
    result = []
    for i in range(len(a)):
        if b[i] == 0:
            raise ZeroDivisionError(
                f"The M1 Hadamard quotient is undefined in component {i}."
            )
        result.append(a[i] / b[i])
    return result


def norm2(vector: Sequence[mp.mpf]) -> mp.mpf:
    return mp.sqrt(mp.fsum(value * value for value in vector))


def residual_coordinates(x: Sequence[mp.mpf]) -> Vector:
    gamma_values = gamma()
    return [
        2 * x[i] + mp.sin(x[i]) - gamma_values[i]
        for i in range(4)
    ]


def F(x: Sequence[mp.mpf]) -> Vector:
    r = residual_coordinates(x)
    beta_values = beta()
    coupling_values = coupling()
    values = []
    for i in range(4):
        quadratic_coupling = mp.fsum(
            coupling_values[i][j] * r[j] ** 2
            for j in range(4)
        )
        phi_i = (
            1
            + beta_values[i] * r[i]
            + mp.mpf("0.1") * quadratic_coupling
        )
        values.append(r[i] * phi_i)
    return values


def jacobian(x: Sequence[mp.mpf]) -> mp.matrix:
    r = residual_coordinates(x)
    dr = [2 + mp.cos(x[i]) for i in range(4)]
    beta_values = beta()
    coupling_values = coupling()
    matrix = mp.matrix(4, 4)

    for i in range(4):
        quadratic_coupling = mp.fsum(
            coupling_values[i][j] * r[j] ** 2
            for j in range(4)
        )
        phi_i = (
            1
            + beta_values[i] * r[i]
            + mp.mpf("0.1") * quadratic_coupling
        )
        for j in range(4):
            dphi_ij = mp.mpf("0")
            if i == j:
                dphi_ij += beta_values[i] * dr[i]
            dphi_ij += (
                mp.mpf("0.2")
                * coupling_values[i][j]
                * r[j]
                * dr[j]
            )
            matrix[i, j] = r[i] * dphi_ij
            if i == j:
                matrix[i, j] += dr[i] * phi_i
    return matrix


class DenseLU:
    """Reusable dense LU factorization with partial pivoting."""

    def __init__(self, matrix: mp.matrix):
        self.permutation, self.lower, self.upper = mp.lu(matrix)

    def solve(self, right_hand_side: Sequence[mp.mpf]) -> Vector:
        b = self.permutation * mp.matrix([[value] for value in right_hand_side])
        n = self.lower.rows

        y = mp.matrix(n, 1)
        for i in range(n):
            subtotal = mp.fsum(self.lower[i, j] * y[j] for j in range(i))
            y[i] = (b[i] - subtotal) / self.lower[i, i]

        x = mp.matrix(n, 1)
        for i in range(n - 1, -1, -1):
            subtotal = mp.fsum(
                self.upper[i, j] * x[j]
                for j in range(i + 1, n)
            )
            x[i] = (y[i] - subtotal) / self.upper[i, i]
        return [x[i] for i in range(n)]


def apply_jacobian(x: Sequence[mp.mpf], vector: Sequence[mp.mpf]) -> Vector:
    product = jacobian(x) * mp.matrix([[value] for value in vector])
    return [product[i] for i in range(4)]


def m1_step(x: Vector, fx: Vector) -> Tuple[Vector, Vector]:
    factorization = DenseLU(jacobian(x))
    y = subtract(x, factorization.solve(fx))
    fy = F(y)
    weight = hadamard_divide(add(fx, scale(fy, mp.mpf("2"))), fx)
    z = subtract(y, hadamard(weight, factorization.solve(fy)))
    fz = F(z)
    x_next = subtract(z, hadamard(weight, factorization.solve(fz)))
    return x_next, F(x_next)


def m2_step(x: Vector, fx: Vector) -> Tuple[Vector, Vector]:
    factorization = DenseLU(jacobian(x))
    y = subtract(x, factorization.solve(fx))
    fy = F(y)
    z = subtract(y, scale(factorization.solve(fy), mp.mpf("5")))
    fz = F(z)
    combined = add(scale(fy, mp.mpf("9")), fz)
    x_next = subtract(y, scale(factorization.solve(combined), mp.mpf("0.2")))
    return x_next, F(x_next)


def m3_step(x: Vector, fx: Vector) -> Tuple[Vector, Vector]:
    factorization = DenseLU(jacobian(x))
    y = subtract(x, factorization.solve(fx))
    fy = F(y)

    def apply_weight(right_hand_side: Sequence[mp.mpf]) -> Vector:
        q = factorization.solve(right_hand_side)
        jy_q = apply_jacobian(y, q)
        return subtract(
            scale(q, mp.mpf("2")),
            factorization.solve(jy_q),
        )

    z = subtract(y, apply_weight(fy))
    fz = F(z)
    x_next = subtract(z, apply_weight(fz))
    return x_next, F(x_next)


METHODS: Dict[str, Callable[[Vector, Vector], Tuple[Vector, Vector]]] = {
    "M1": m1_step,
    "M2": m2_step,
    "M3": m3_step,
}


def reference_root() -> Vector:
    gamma_values = gamma()
    brackets = ((0, 0.4), (-0.5, 0), (0, 0.6), (-0.7, 0))
    roots = []
    for i in range(4):
        function = lambda t, index=i: 2 * t + mp.sin(t) - gamma_values[index]
        roots.append(mp.findroot(function, brackets[i]))
    return roots


def computational_order(errors: Sequence[mp.mpf], index: int) -> Optional[mp.mpf]:
    if index < 2:
        return None
    e0, e1, e2 = errors[index - 2], errors[index - 1], errors[index]
    if e0 <= 0 or e1 <= 0 or e2 <= 0:
        return None
    denominator = mp.log(e1 / e0)
    if denominator == 0:
        return None
    return mp.log(e2 / e1) / denominator


@dataclass
class Record:
    iteration: int
    error: mp.mpf
    residual: mp.mpf
    coc: Optional[mp.mpf]


def run_method(
    method_name: str,
    tolerance: mp.mpf,
    maximum_iterations: int,
) -> Tuple[List[Record], float]:
    x = [mp.mpf("0.22"), mp.mpf("-0.32"), mp.mpf("0.44"), mp.mpf("-0.52")]
    root = reference_root()
    fx = F(x)
    errors: List[mp.mpf] = []
    history: List[Record] = []

    def record(iteration: int) -> None:
        error = norm2(subtract(x, root))
        residual = norm2(fx)
        errors.append(error)
        history.append(
            Record(
                iteration=iteration,
                error=error,
                residual=residual,
                coc=computational_order(errors, len(errors) - 1),
            )
        )

    record(0)
    start = time.perf_counter()
    iteration = 0
    while history[-1].residual > tolerance:
        if iteration >= maximum_iterations:
            raise RuntimeError(
                f"{method_name} did not converge after {maximum_iterations} iterations."
            )
        x, fx = METHODS[method_name](x, fx)
        iteration += 1
        record(iteration)
    return history, time.perf_counter() - start


def format_number(value: Optional[mp.mpf], digits: int = 14) -> str:
    if value is None:
        return ""
    return mp.nstr(value, digits, min_fixed=0, max_fixed=0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tol", default="1e-100", help="Residual tolerance.")
    parser.add_argument("--dps", type=int, default=500, help="mpmath decimal digits.")
    parser.add_argument("--max-iterations", type=int, default=20)
    parser.add_argument("--csv", type=Path, default=None)
    args = parser.parse_args()

    mp.mp.dps = args.dps
    tolerance = mp.mpf(args.tol)
    results = {}
    for method_name in ("M1", "M2", "M3"):
        results[method_name] = run_method(
            method_name,
            tolerance,
            args.max_iterations,
        )

    print("\n=== Results S7 ===")
    print(f"Initial point      : (0.22, -0.32, 0.44, -0.52)^T")
    print(f"Tolerance          : {args.tol}")
    print(f"Precision digits   : {args.dps}")
    print("Methods            : M1 / M2 / M3")
    print(
        "Iterations         : "
        + " / ".join(str(len(results[name][0]) - 1) for name in ("M1", "M2", "M3"))
    )
    print(
        "Final COC          : "
        + " / ".join(
            format_number(results[name][0][-1].coc)
            for name in ("M1", "M2", "M3")
        )
    )
    print(
        "Elapsed time [s]   : "
        + " / ".join(f"{results[name][1]:.6f}" for name in ("M1", "M2", "M3"))
    )
    print(
        "Final ||F(x_k)||_2 : "
        + " / ".join(
            format_number(results[name][0][-1].residual)
            for name in ("M1", "M2", "M3")
        )
    )

    if args.csv is not None:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(
                [
                    "System",
                    "Method",
                    "Iteration",
                    "Error_2_norm",
                    "Log10_error",
                    "Residual_2_norm",
                    "COC",
                ]
            )
            for method_name in ("M1", "M2", "M3"):
                for record in results[method_name][0]:
                    writer.writerow(
                        [
                            "S7",
                            method_name,
                            record.iteration,
                            format_number(record.error, 25),
                            format_number(mp.log10(record.error), 20),
                            format_number(record.residual, 25),
                            format_number(record.coc, 20),
                        ]
                    )
        print(f"CSV written to: {args.csv.resolve()}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
