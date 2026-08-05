
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
System S5 with odd dimension and methods M1, M2, and M3
----------------------------------------------------------------

System S5:
  For i=1,...,n-1:  F_i(x) = x_i x_{i+1} - exp(-x_i) - exp(-x_{i+1})
  For i=n:          F_n(x) = x_n x_1     - exp(-x_n) - exp(-x_1)

The Jacobian is upper bidiagonal with a cyclic entry in position (n,1).
The linear system J(x)s=b is solved in O(n) operations by:
  1) backward substitution in the upper bidiagonal matrix B;
  2) a Sherman--Morrison correction for c e_n e_1^T:
     s = y - (c*y_1)/(1 + c*z_1) * z,
     where B y = b and B z = e_n.

The default dimension is n=1079. The odd dimension avoids the singularity
that occurs at the synchronized initial point when n is even.

Typical usage:
  python s5_m1_m2_m3.py --x0 1 --tol 1e-1024 --dps 1300 --maxit 200 --csv s5_res.csv

Parameters:
  --n N         Dimension (default: 1079)
  --x0 VAL      constant initial value in all components (default: 1)
  --tol TOL     Residual tolerance (default: 1e-1024)
  --dps D       mpmath decimal precision (default: 1300)
  --maxit K     maximum number of iterations (default: 200)
  --csv PATH    save results to a CSV file (optional)
"""

import argparse
import csv
import time
from mpmath import mp

# ---------- Utilities ----------
def set_precision(dps: int) -> None:
    mp.dps = int(dps)

def to_vec(x):
    if isinstance(x, mp.matrix):
        return x.copy()
    return mp.matrix([mp.mpf(xx) for xx in x])

def norm2(v):
    return mp.sqrt(mp.fdot(v, v))

def order_from_diffs(diffs):
    if len(diffs) < 3:
        return mp.nan
    a,b,c = diffs[-3], diffs[-2], diffs[-1]
    if a>0 and b>0 and c>0:
        return mp.log(c/b)/mp.log(b/a)
    return mp.nan

# ---------- System S5 ----------
def F5(x):
    n = x.rows
    fx = [None]*n
    for i in range(n-1):
        fx[i] = x[i]*x[i+1] - mp.e**(-x[i]) - mp.e**(-x[i+1])
    fx[n-1] = x[n-1]*x[0] - mp.e**(-x[n-1]) - mp.e**(-x[0])
    return mp.matrix(fx)

def jac_params(x):
    n = x.rows
    d = [None]*n
    u = [None]*(n-1)
    for i in range(n-1):
        d[i] = x[i+1] + mp.e**(-x[i])
        u[i] = x[i] + mp.e**(-x[i+1])
    d[n-1] = x[0] + mp.e**(-x[n-1])
    c = x[n-1] + mp.e**(-x[0])  # elemento (n,1)
    return d,u,c

def solve_cyclic_upper_bidiag(x, b):
    """
    Solve J(x)s=b in O(n) operations.
    1) Solve B y = b, where B is upper bidiagonal.
    2) Solve B z = e_n.
    3) Apply s = y - (c*y_1)/(1 + c*z_1) z.
    """
    n = x.rows
    d,u,c = jac_params(x)
    # Paso 1: back-substitution en B
    y = mp.matrix(n,1)
    y[n-1] = b[n-1]/d[n-1]
    for i in range(n-2,-1,-1):
        y[i] = (b[i] - u[i]*y[i+1]) / d[i]
    # Paso 2: columna de B^{-1} asociada a e_n
    z = mp.matrix(n,1)
    z[n-1] = 1/d[n-1]
    for i in range(n-2,-1,-1):
        z[i] = (-u[i]*z[i+1]) / d[i]
    denom = 1 + c*z[0]
    if abs(denom) < mp.mpf('1e-60'):
        raise ZeroDivisionError(f"Nearly zero denominator in the Sherman--Morrison correction: {denom}")
    coeff = (c*y[0]) / denom
    s = y - coeff*z
    return s

def J_times_vec(y, v):
    """Compute J(y)v in O(n) operations."""
    n = y.rows
    out = mp.matrix(n,1)
    for i in range(n-1):
        d = y[i+1] + mp.e**(-y[i])
        u = y[i]   + mp.e**(-y[i+1])
        out[i] = d*v[i] + u*v[i+1]
    dn = y[0] + mp.e**(-y[n-1])
    c  = y[n-1] + mp.e**(-y[0])
    out[n-1] = dn*v[n-1] + c*v[0]
    return out

# ---------- Methods ----------
def run_M1(x0, tol, maxit):
    x = to_vec(x0)
    fx = F5(x); res = norm2(fx)
    k = 0; diffs = []; t0 = time.perf_counter()
    while res > tol and k < maxit:
        s1 = solve_cyclic_upper_bidiag(x, fx);  y = x - s1
        fy = F5(y)
        ratios = [ (fx[i] + 2*fy[i]) / fx[i] for i in range(x.rows) ]
        v = solve_cyclic_upper_bidiag(x, fy)
        z = mp.matrix([ y[i] - ratios[i]*v[i] for i in range(x.rows) ])
        fz = F5(z); w = solve_cyclic_upper_bidiag(x, fz)
        x_new = mp.matrix([ z[i] - ratios[i]*w[i] for i in range(x.rows) ])
        diffs.append(norm2(x_new - x))
        x = x_new; fx = F5(x); res = norm2(fx); k += 1
    elapsed = time.perf_counter() - t0
    return {"iterations": k, "order_est": order_from_diffs(diffs),
            "time_sec": elapsed, "final_residual_norm": res, "x_star": x}

def run_M2(x0, tol, maxit):
    x = to_vec(x0)
    fx = F5(x); res = norm2(fx)
    k = 0; diffs = []; t0 = time.perf_counter()
    while res > tol and k < maxit:
        s1 = solve_cyclic_upper_bidiag(x, fx);  y = x - s1
        fy = F5(y); v = solve_cyclic_upper_bidiag(x, fy)
        z = y - 5*v
        fz = F5(z); combo = 9*fy + fz
        w = solve_cyclic_upper_bidiag(x, combo)
        x_new = y - (mp.mpf(1)/5)*w
        diffs.append(norm2(x_new - x))
        x = x_new; fx = F5(x); res = norm2(fx); k += 1
    elapsed = time.perf_counter() - t0
    return {"iterations": k, "order_est": order_from_diffs(diffs),
            "time_sec": elapsed, "final_residual_norm": res, "x_star": x}

def run_M3(x0, tol, maxit):
    """
    Apply M3 without explicitly forming W=A^{-1}J(y).
    Products of the form A^{-1}J(y)v are evaluated with the same O(n) solver.
    """
    x = to_vec(x0)
    fx = F5(x); res = norm2(fx)
    k = 0; diffs = []; t0 = time.perf_counter()
    while res > tol and k < maxit:
        s1 = solve_cyclic_upper_bidiag(x, fx);  y = x - s1
        fy = F5(y)
        v  = solve_cyclic_upper_bidiag(x, fy)                 # v = A^{-1}F(y)
        t  = solve_cyclic_upper_bidiag(x, J_times_vec(y, v))  # t = A^{-1}J(y)v
        z = y - (2*v - t)
        fz = F5(z)
        w  = solve_cyclic_upper_bidiag(x, fz)
        t2 = solve_cyclic_upper_bidiag(x, J_times_vec(y, w))  # t2 = A^{-1}J(y)w
        x_new = z - (2*w - t2)
        diffs.append(norm2(x_new - x))
        x = x_new; fx = F5(x); res = norm2(fx); k += 1
    elapsed = time.perf_counter() - t0
    return {"iterations": k, "order_est": order_from_diffs(diffs),
            "time_sec": elapsed, "final_residual_norm": res, "x_star": x}

# ---------- CLI ----------
def main():
    ap = argparse.ArgumentParser(description="System S5 with odd dimension: M1/M2/M3")
    ap.add_argument("--n", type=int, default=1079, help="dimension (default: 1079)")
    ap.add_argument("--x0", type=str, default="1", help="constant initial value (default: 1)")
    ap.add_argument("--tol", type=str, default="1e-1024", help="residual tolerance (default: 1e-1024)")
    ap.add_argument("--dps", type=int, default=1300, help="mpmath decimal precision (default: 1300)")
    ap.add_argument("--maxit", type=int, default=200, help="maximum number of iterations (default: 200)")
    ap.add_argument("--csv", type=str, default="", help="CSV output path (optional)")
    args = ap.parse_args()

    set_precision(args.dps)
    n = args.n
    x0 = [mp.mpf(args.x0)] * n
    tol = mp.mpf(args.tol)

    r1 = run_M1(x0, tol, args.maxit)
    r2 = run_M2(x0, tol, args.maxit)
    r3 = run_M3(x0, tol, args.maxit)

    def fmt(x, digits=12):
        if isinstance(x, mp.mpf):
            return mp.nstr(x, n=digits, min_fixed=0, max_fixed=0)
        return f"{x:.6e}"

    print("System: S5 (odd dimension)")
    print(f"n = {n}, x0 = {args.x0}, tol = {args.tol}, dps = {args.dps}")
    print("Iterations: M1/M2/M3       :", f"{r1['iterations']}/{r2['iterations']}/{r3['iterations']}")
    print("Order: M1/M2/M3      :", f"{fmt(r1['order_est'])}/{fmt(r2['order_est'])}/{fmt(r3['order_est'])}")
    print("Time [s]: M1/M2/M3 :", f"{r1['time_sec']:.4f}/{r2['time_sec']:.4f}/{r3['time_sec']:.4f}")
    print("||F(x*)||            :", f"{fmt(r1['final_residual_norm'])} (M1) | {fmt(r2['final_residual_norm'])} (M2) | {fmt(r3['final_residual_norm'])} (M3)")

    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["System","Iterations: M1/M2/M3","Order: M1/M2/M3","Time [s]: M1/M2/M3","||F(x*)||"])
            writer.writerow([
                "S5 (odd dimension)",
                f"{r1['iterations']}/{r2['iterations']}/{r3['iterations']}",
                f"{fmt(r1['order_est'])}/{fmt(r2['order_est'])}/{fmt(r3['order_est'])}",
                f"{r1['time_sec']:.4f}/{r2['time_sec']:.4f}/{r3['time_sec']:.4f}",
                f"{fmt(r1['final_residual_norm'])} (M1) | {fmt(r2['final_residual_norm'])} (M2) | {fmt(r3['final_residual_norm'])} (M3)"
            ])
        print(f"\nCSV written to: {args.csv}")

if __name__ == "__main__":
    main()
