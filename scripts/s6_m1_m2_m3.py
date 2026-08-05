
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
s6_run_n2024_tol2000.py
-----------------------
Run methods M1, M2, and M3 on system S6.
Default configuration: n=2024, x0=(0.1,...,0.1), tol=1e-2000, and dps=2200.
"""
import argparse, csv, time
from mpmath import mp

# -------- Utilities --------
def set_precision(dps:int): mp.dps = int(dps)
def norm2(v): return mp.sqrt(mp.fdot(v, v))
def to_vec(lst): return mp.matrix([mp.mpf(z) for z in lst])

def order_from_diffs(diffs):
    if len(diffs) < 3: return mp.nan
    a,b,c = diffs[-3], diffs[-2], diffs[-1]
    if a>0 and b>0 and c>0: return mp.log(c/b)/mp.log(b/a)
    return mp.nan

# -------- S6 --------
def F6(x):
    n = x.rows
    fx = [None]*n
    for i in range(n-1):
        fx[i] = x[i] + mp.log(2 + x[i] + x[i+1])
    fx[n-1] = x[n-1] + mp.log(2 + x[n-1] + x[0])
    return mp.matrix(fx)

def jac_params(x):
    n = x.rows
    d = [None]*n
    u = [None]*(n-1)
    for i in range(n-1):
        inv = 1/(2 + x[i] + x[i+1])
        d[i] = 1 + inv
        u[i] = inv
    invn = 1/(2 + x[n-1] + x[0])
    d[n-1] = 1 + invn
    c = invn
    return d,u,c

def solve_cyclic_upper_bidiag(x, b):
    n = x.rows
    d,u,c = jac_params(x)
    y = mp.matrix(n,1)
    y[n-1] = b[n-1]/d[n-1]
    for i in range(n-2,-1,-1):
        y[i] = (b[i] - u[i]*y[i+1]) / d[i]
    z = mp.matrix(n,1)
    z[n-1] = 1/d[n-1]
    for i in range(n-2,-1,-1):
        z[i] = (-u[i]*z[i+1]) / d[i]
    denom = 1 + c*z[0]
    if abs(denom) < mp.mpf('1e-80'):
        raise ZeroDivisionError(f"Nearly zero denominator in the Sherman--Morrison correction: {denom}")
    coeff = (c*y[0]) / denom
    s = y - coeff*z
    return s

def J_times_vec(y, v):
    n = y.rows
    out = mp.matrix(n,1)
    for i in range(n-1):
        inv = 1/(2 + y[i] + y[i+1])
        d = 1 + inv
        u = inv
        out[i] = d*v[i] + u*v[i+1]
    invn = 1/(2 + y[n-1] + y[0])
    dn = 1 + invn
    c  = invn
    out[n-1] = dn*v[n-1] + c*v[0]
    return out

# -------- Methods --------
def run_M1(x0, tol, maxit):
    x = to_vec(x0); fx = F6(x); res = norm2(fx); diffs=[]; k=0; t0=time.perf_counter()
    while res > tol and k < maxit:
        s1 = solve_cyclic_upper_bidiag(x, fx);  y = x - s1
        fy = F6(y)
        ratios = [(fx[i] + 2*fy[i]) / fx[i] if fx[i] != 0 else 1 for i in range(x.rows)]
        v = solve_cyclic_upper_bidiag(x, fy)
        z = mp.matrix([ y[i] - ratios[i]*v[i] for i in range(x.rows) ])
        fz = F6(z); w = solve_cyclic_upper_bidiag(x, fz)
        x_new = mp.matrix([ z[i] - ratios[i]*w[i] for i in range(x.rows) ])
        diffs.append(norm2(x_new - x))
        x = x_new; fx = F6(x); res = norm2(fx); k += 1
    return {"iterations":k,"order_dx":order_from_diffs(diffs),
            "time_sec": time.perf_counter()-t0,"resnorm":res}

def run_M2(x0, tol, maxit):
    x = to_vec(x0); fx = F6(x); res = norm2(fx); diffs=[]; k=0; t0=time.perf_counter()
    while res > tol and k < maxit:
        s1 = solve_cyclic_upper_bidiag(x, fx);  y = x - s1
        fy = F6(y); v = solve_cyclic_upper_bidiag(x, fy)
        z = y - 5*v
        fz = F6(z); combo = 9*fy + fz
        w = solve_cyclic_upper_bidiag(x, combo)
        x_new = y - (mp.mpf(1)/5)*w
        diffs.append(norm2(x_new - x))
        x = x_new; fx = F6(x); res = norm2(fx); k += 1
    return {"iterations":k,"order_dx":order_from_diffs(diffs),
            "time_sec": time.perf_counter()-t0,"resnorm":res}

def run_M3(x0, tol, maxit):
    x = to_vec(x0); fx = F6(x); res = norm2(fx); diffs=[]; k=0; t0=time.perf_counter()
    while res > tol and k < maxit:
        s1 = solve_cyclic_upper_bidiag(x, fx);  y = x - s1
        fy = F6(y)
        v  = solve_cyclic_upper_bidiag(x, fy)
        t  = solve_cyclic_upper_bidiag(x, J_times_vec(y, v))
        z = y - (2*v - t)
        fz = F6(z)
        w  = solve_cyclic_upper_bidiag(x, fz)
        t2 = solve_cyclic_upper_bidiag(x, J_times_vec(y, w))
        x_new = z - (2*w - t2)
        diffs.append(norm2(x_new - x))
        x = x_new; fx = F6(x); res = norm2(fx); k += 1
    return {"iterations":k,"order_dx":order_from_diffs(diffs),
            "time_sec": time.perf_counter()-t0,"resnorm":res}

# -------- Main --------
def main():
    ap = argparse.ArgumentParser(description="S6 with M1/M2/M3 (default: n=2024, tol=1e-2000)")
    ap.add_argument("--n", type=int, default=2024, help="system dimension (default: 2024)")
    ap.add_argument("--x0", type=str, default="0.1", help="constant initial value (default: 0.1)")
    ap.add_argument("--tol", type=str, default="1e-2000", help="residual tolerance (default: 1e-2000)")
    ap.add_argument("--dps", type=int, default=2200, help="mpmath decimal precision (default: 2200)")
    ap.add_argument("--maxit", type=int, default=200, help="maximum number of iterations (default: 200)")
    ap.add_argument("--csv", type=str, default="", help="CSV output path")
    args = ap.parse_args()

    set_precision(args.dps)
    n = args.n
    x0 = [mp.mpf(args.x0) for _ in range(n)]
    tol = mp.mpf(args.tol)

    r1 = run_M1(x0, tol, args.maxit)
    r2 = run_M2(x0, tol, args.maxit)
    r3 = run_M3(x0, tol, args.maxit)

    def fmt(x, digits=14):
        if isinstance(x, mp.mpf):
            return mp.nstr(x, n=digits, min_fixed=0, max_fixed=0)
        return f"{x:.6e}"

    print(f"System: S6 | n={n} | tol={args.tol} | dps={args.dps}")
    print("Iterations: M1/M2/M3   :", f"{r1['iterations']}/{r2['iterations']}/{r3['iterations']}")
    print("Order from steps: M1/M2/M3   :", f"{fmt(r1['order_dx'])}/{fmt(r2['order_dx'])}/{fmt(r3['order_dx'])}")
    print("Time [s]: M1/M2/M3   :", f"{r1['time_sec']:.4f}/{r2['time_sec']:.4f}/{r3['time_sec']:.4f}")
    print("||F(x*)||            :", f"{fmt(r1['resnorm'])} (M1) | {fmt(r2['resnorm'])} (M2) | {fmt(r3['resnorm'])} (M3)")

    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["System","n","Iter M1/M2/M3","Order from steps M1/M2/M3","Time[s] M1/M2/M3","||F(x*)||"])
            w.writerow([
                "S6", n,
                f"{r1['iterations']}/{r2['iterations']}/{r3['iterations']}",
                f"{fmt(r1['order_dx'])}/{fmt(r2['order_dx'])}/{fmt(r3['order_dx'])}",
                f"{r1['time_sec']:.4f}/{r2['time_sec']:.4f}/{r3['time_sec']:.4f}",
                f"{fmt(r1['resnorm'])} (M1) | {fmt(r2['resnorm'])} (M2) | {fmt(r3['resnorm'])} (M3)"
            ])
        print(f"\nCSV written to: {args.csv}")

if __name__ == "__main__":
    main()
