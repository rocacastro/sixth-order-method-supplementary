#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Run methods M1, M2 and M3 on system S3 with high precision.

System S3 (dimension n):
    F_i(x) = 1 + arctan(x_i) - 2 * sum_{j != i} x_j
           = 1 + arctan(x_i) - 2*S + 2*x_i,   where S = sum_j x_j

Jacobian structure:
    J(x) = diag(1/(1+x_i^2)) - 2*(11^T - I) = (diag(1/(1+x_i^2)) + 2I) - 2*11^T
which is diagonal minus rank-1. We solve J s = b via Sherman–Morrison.

CLI examples:
  python s3_m1_m2_m3.py                            # n=200, x0=0.1, tol=1e-1999, dps=2200
  python s3_m1_m2_m3.py --x0 0.2 --n 200           # change initial point
  python s3_m1_m2_m3.py --tol 1e-1200 --dps 1500   # custom tolerance and precision
"""
import argparse
import time
from typing import List, Dict
import mpmath as mp

# --------------- Utilities for S3 ---------------

def F_vec_S3(x: List[mp.mpf]) -> List[mp.mpf]:
    S = mp.fsum(x)
    return [1 + mp.atan(x[i]) - 2*S + 2*x[i] for i in range(len(x))]

def solve_Jx_b_S3(x: List[mp.mpf], b: List[mp.mpf]) -> List[mp.mpf]:
    """Solve ( (diag(1/(1+x_i^2))+2I) - 2*11^T ) s = b using Sherman-Morrison."""
    n = len(x)
    Dtilde = [1/(1 + x[i]*x[i]) + 2 for i in range(n)]   # diagonal entries of Dtilde
    Dinv = [1/Dtilde[i] for i in range(n)]
    Dinvb = [Dinv[i]*b[i] for i in range(n)]
    alpha = mp.fsum(Dinvb)                 # v^T D^{-1} b, v = 1
    num2 = mp.mpf('2') * mp.fsum(Dinv)     # v^T D^{-1} u, u = 2*1
    den = 1 - num2
    # s = D^{-1} b + D^{-1} u * (alpha / (1 - v^T D^{-1} u)), where u = 2*1
    return [Dinvb[i] + (2*Dinv[i])*(alpha/den) for i in range(n)]

def apply_Jy_to_vec_S3(y: List[mp.mpf], q: List[mp.mpf]) -> List[mp.mpf]:
    """Compute Jy * q = (Dtilde_y - 2*11^T) q efficiently."""
    Dtilde = [1/(1 + y[i]*y[i]) + 2 for i in range(len(y))]
    sumq = mp.fsum(q)
    return [Dtilde[i]*q[i] - 2*sumq for i in range(len(q))]

def norm2(v: List[mp.mpf]) -> mp.mpf:
    return mp.sqrt(mp.fsum(e*e for e in v))

def vec_add(a,b): return [a[i]+b[i] for i in range(len(a))]
def vec_sub(a,b): return [a[i]-b[i] for i in range(len(a))]
def vec_scale(a,s): return [a[i]*s for i in range(len(a))]
def elemwise_mul(a,b): return [a[i]*b[i] for i in range(len(a))]
def elemwise_div(a,b): return [a[i]/b[i] for i in range(len(a))]

def newton_step_S3(x: List[mp.mpf], Fx=None):
    if Fx is None:
        Fx = F_vec_S3(x)
    s = solve_Jx_b_S3(x, Fx)
    return vec_sub(x, s), Fx

def estimate_order(seq: List[mp.mpf]) -> mp.mpf:
    if len(seq) < 3:
        return mp.ninf
    a, b, c = seq[-3], seq[-2], seq[-1]
    if a>0 and b>0 and c>0 and b!=a and c!=b:
        return mp.log(c/b)/mp.log(b/a)
    return mp.ninf

# --------------- Methods ---------------

def method_M1_S3(x0: List[mp.mpf], tol: mp.mpf, max_iter: int = 20) -> Dict:
    xk = x0[:]
    Fx = F_vec_S3(xk)
    res_norms, step_norms = [], []
    it = 0
    t0 = time.perf_counter()
    step_tol = tol**(mp.mpf('2')/3)
    while it < max_iter:
        yk, Fx = newton_step_S3(xk, Fx)
        Fy = F_vec_S3(yk)
        ratio = elemwise_div(vec_add(Fx, vec_scale(Fy, 2)), Fx)
        Jy_inv_Fy = solve_Jx_b_S3(xk, Fy)
        zk = vec_sub(yk, elemwise_mul(ratio, Jy_inv_Fy))
        Fz = F_vec_S3(zk)
        Jy_inv_Fz = solve_Jx_b_S3(xk, Fz)
        x_next = vec_sub(zk, elemwise_mul(ratio, Jy_inv_Fz))
        Fx_next = F_vec_S3(x_next)
        res = norm2(Fx_next); step = norm2(vec_sub(x_next, xk))
        res_norms.append(res); step_norms.append(step); it += 1
        xk, Fx = x_next, Fx_next
        if res <= tol or step <= step_tol:
            break
    elapsed = time.perf_counter() - t0
    p = estimate_order(step_norms) if step_norms else estimate_order(res_norms)
    return {"iters": it, "p_est": p, "time": elapsed, "Fx_norm": res_norms[-1] if res_norms else mp.nan}

def method_M2_S3(x0: List[mp.mpf], tol: mp.mpf, max_iter: int = 20) -> Dict:
    xk = x0[:]
    Fx = F_vec_S3(xk)
    res_norms, step_norms = [], []
    it = 0
    t0 = time.perf_counter()
    step_tol = tol**(mp.mpf('2')/3)
    while it < max_iter:
        yk, Fx = newton_step_S3(xk, Fx)
        Fy = F_vec_S3(yk)
        Jy_inv_Fy = solve_Jx_b_S3(xk, Fy)
        zk = vec_sub(yk, vec_scale(Jy_inv_Fy, 5))
        Fz = F_vec_S3(zk)
        combo = vec_add(vec_scale(Fy, 9), Fz)
        Jy_inv_combo = solve_Jx_b_S3(xk, combo)
        x_next = vec_sub(yk, vec_scale(Jy_inv_combo, mp.mpf(1)/5))
        Fx_next = F_vec_S3(x_next)
        res = norm2(Fx_next); step = norm2(vec_sub(x_next, xk))
        res_norms.append(res); step_norms.append(step); it += 1
        xk, Fx = x_next, Fx_next
        if res <= tol or step <= step_tol:
            break
    elapsed = time.perf_counter() - t0
    p = estimate_order(step_norms) if step_norms else estimate_order(res_norms)
    return {"iters": it, "p_est": p, "time": elapsed, "Fx_norm": res_norms[-1] if res_norms else mp.nan}

def method_M3_S3(x0: List[mp.mpf], tol: mp.mpf, max_iter: int = 20) -> Dict:
    xk = x0[:]
    Fx = F_vec_S3(xk)
    res_norms, step_norms = [], []
    it = 0
    t0 = time.perf_counter()
    step_tol = tol**(mp.mpf('2')/3)
    while it < max_iter:
        yk, Fx = newton_step_S3(xk, Fx)
        Fy = F_vec_S3(yk)
        def apply_A_to(r: List[mp.mpf]) -> List[mp.mpf]:
            q = solve_Jx_b_S3(xk, r)                 # q = Jx^{-1} r
            Jyq = apply_Jy_to_vec_S3(yk, q)          # Jy q
            u_vec = solve_Jx_b_S3(xk, Jyq)           # Jx^{-1} Jy q
            return vec_sub(vec_scale(q, 2), u_vec)   # (2I - Jx^{-1} Jy) q
        A_Fy = apply_A_to(Fy)
        zk = vec_sub(yk, A_Fy)
        Fz = F_vec_S3(zk)
        A_Fz = apply_A_to(Fz)
        x_next = vec_sub(zk, A_Fz)
        Fx_next = F_vec_S3(x_next)
        res = norm2(Fx_next); step = norm2(vec_sub(x_next, xk))
        res_norms.append(res); step_norms.append(step); it += 1
        xk, Fx = x_next, Fx_next
        if res <= tol or step <= step_tol:
            break
    elapsed = time.perf_counter() - t0
    p = estimate_order(step_norms) if step_norms else estimate_order(res_norms)
    return {"iters": it, "p_est": p, "time": elapsed, "Fx_norm": res_norms[-1] if res_norms else mp.nan}

# --------------- Runner / CLI ---------------

def run_all(n: int, x0_const: str, tol_str: str, dps: int, max_iter: int = 20):
    mp.mp.dps = dps
    x0_val = mp.mpf(x0_const)
    tol = mp.mpf(tol_str)
    x0 = [x0_val for _ in range(n)]
    r1 = method_M1_S3(x0, tol, max_iter=max_iter)
    r2 = method_M2_S3(x0, tol, max_iter=max_iter)
    r3 = method_M3_S3(x0, tol, max_iter=max_iter)
    def fmt(x, digits=6):
        return mp.nstr(x, digits) if isinstance(x, mp.mpf) else str(x)
    print("\n=== Results S3 ===")
    print(f"n={n}, x0=({x0_const})*1, tol={tol_str}, dps={dps}, max_iter={max_iter}")
    print(f"Iters      : M1/M2/M3 = {r1['iters']}/{r2['iters']}/{r3['iters']}")
    print(f"Order (COC): M1/M2/M3 = {fmt(r1['p_est'])}/{fmt(r2['p_est'])}/{fmt(r3['p_est'])}")
    print(f"Time [s]   : M1/M2/M3 = {r1['time']:.3f}/{r2['time']:.3f}/{r3['time']:.3f}")
    print(f"||F(x*)||  : M1/M2/M3 = {fmt(r1['Fx_norm'])}/{fmt(r2['Fx_norm'])}/{fmt(r3['Fx_norm'])}")
    return r1, r2, r3

def main():
    p = argparse.ArgumentParser(description="Run M1, M2 and M3 on system S3 with high precision.")
    p.add_argument("--n", type=int, default=200, help="System dimension (default: 200)")
    p.add_argument("--x0", type=str, default="0.1", help="Constant initial value for all components (default: 0.1)")
    p.add_argument("--tol", type=str, default="1e-1999", help="Tolerance on ||F|| (default: 1e-1999, i.e., 10e-2000)")
    p.add_argument("--dps", type=int, default=2200, help="mpmath precision digits (default: 2200)")
    p.add_argument("--max_iter", type=int, default=20, help="Max iterations (default: 20)")
    args = p.parse_args()
    run_all(args.n, args.x0, args.tol, args.dps, args.max_iter)

if __name__ == "__main__":
    main()
