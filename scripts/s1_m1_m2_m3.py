#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Run methods M1, M2, and M3 on the n-dimensional system S1.
S1: F_i(x) = x_i - cos(2*x_i - sum_j x_j), i=1,...,n.
Jacobian: J(x) = diag(1 + 2*sin(2*x_i - S)) - sin(2*x_i - S) * 1^T, S = sum_j x_j.
The linear system J*s = b is solved by the Sherman--Morrison identity, without forming an inverse.

Examples:
  python s1_m1_m2_m3.py                      # n=20, x0=0.64, tol=1e-1023, dps=1400
  python s1_m1_m2_m3.py --x0 0.6             # x0=(0.6,...,0.6)
  python s1_m1_m2_m3.py --x0 0.65018932705   # point very close to the root
  python s1_m1_m2_m3.py --tol 1e-700 --dps 800
"""
import argparse
import time
from typing import List, Dict
import mpmath as mp

def F_vec(x: List[mp.mpf]) -> List[mp.mpf]:
    S = mp.fsum(x)
    return [x[i] - mp.cos(2*x[i] - S) for i in range(len(x))]

def J_struct_s_and_Dinv(x: List[mp.mpf]):
    S = mp.fsum(x)
    s = [mp.sin(2*x[i] - S) for i in range(len(x))]
    Dinv = [1/(1 + 2*s[i]) for i in range(len(x))]
    return s, Dinv

def solve_Jx_b_via_sherman(x: List[mp.mpf], b: List[mp.mpf]) -> List[mp.mpf]:
    n = len(x)
    s, Dinv = J_struct_s_and_Dinv(x)
    Dinvb = [Dinv[i]*b[i] for i in range(n)]
    num2 = mp.fsum(Dinv[i]*s[i] for i in range(n))  # 1^T D^{-1} s
    den = 1 - num2
    alpha = mp.fsum(Dinvb)                          # 1^T D^{-1} b
    Dinv_s = [Dinv[i]*s[i] for i in range(n)]
    correction_factor = alpha/den
    return [Dinvb[i] + Dinv_s[i]*correction_factor for i in range(n)]

def norm2(v: List[mp.mpf]) -> mp.mpf:
    return mp.sqrt(mp.fsum(e*e for e in v))

def vec_sub(a, b): return [a[i]-b[i] for i in range(len(a))]
def vec_add(a, b): return [a[i]+b[i] for i in range(len(a))]
def vec_scale(a, s): return [a[i]*s for i in range(len(a))]
def elemwise_mul(a, b): return [a[i]*b[i] for i in range(len(a))]
def elemwise_div(a, b): return [a[i]/b[i] for i in range(len(a))]

def newton_step(x: List[mp.mpf], Fx=None):
    if Fx is None:
        Fx = F_vec(x)
    s = solve_Jx_b_via_sherman(x, Fx)
    return vec_sub(x, s), Fx

def estimate_order(last_steps):
    if len(last_steps) < 3:
        return mp.ninf
    a, b, c = last_steps[-3], last_steps[-2], last_steps[-1]
    if a>0 and b>0 and c>0 and b!=a and c!=b:
        return mp.log(c/b)/mp.log(b/a)
    return mp.ninf

def method_M1(x0: List[mp.mpf], tol: mp.mpf, max_iter: int = 20):
    xk = x0[:]
    Fx = F_vec(xk)
    res_norms, step_norms = [], []
    it = 0
    t0 = time.perf_counter()
    step_tol = tol**(mp.mpf('2')/3)
    while it < max_iter:
        yk, Fx = newton_step(xk, Fx)
        Fy = F_vec(yk)
        ratio = elemwise_div(vec_add(Fx, vec_scale(Fy, 2)), Fx)
        Jy_inv_Fy = solve_Jx_b_via_sherman(xk, Fy)
        zk = vec_sub(yk, elemwise_mul(ratio, Jy_inv_Fy))
        Fz = F_vec(zk)
        Jy_inv_Fz = solve_Jx_b_via_sherman(xk, Fz)
        x_next = vec_sub(zk, elemwise_mul(ratio, Jy_inv_Fz))
        Fx_next = F_vec(x_next)
        res = norm2(Fx_next)
        step = norm2(vec_sub(x_next, xk))
        res_norms.append(res); step_norms.append(step)
        it += 1
        xk, Fx = x_next, Fx_next
        if res <= tol or step <= step_tol: break
    elapsed = time.perf_counter() - t0
    p = estimate_order(step_norms) if step_norms else estimate_order(res_norms)
    return {"iters": it, "p_est": p, "time": elapsed, "Fx_norm": res_norms[-1] if res_norms else mp.nan}

def method_M2(x0: List[mp.mpf], tol: mp.mpf, max_iter: int = 20):
    xk = x0[:]
    Fx = F_vec(xk)
    res_norms, step_norms = [], []
    it = 0
    t0 = time.perf_counter()
    step_tol = tol**(mp.mpf('2')/3)
    while it < max_iter:
        yk, Fx = newton_step(xk, Fx)
        Fy = F_vec(yk)
        Jy_inv_Fy = solve_Jx_b_via_sherman(xk, Fy)
        zk = vec_sub(yk, vec_scale(Jy_inv_Fy, 5))
        Fz = F_vec(zk)
        combo = vec_add(vec_scale(Fy, 9), Fz)
        Jy_inv_combo = solve_Jx_b_via_sherman(xk, combo)
        x_next = vec_sub(yk, vec_scale(Jy_inv_combo, mp.mpf(1)/5))
        Fx_next = F_vec(x_next)
        res = norm2(Fx_next)
        step = norm2(vec_sub(x_next, xk))
        res_norms.append(res); step_norms.append(step)
        it += 1
        xk, Fx = x_next, Fx_next
        if res <= tol or step <= step_tol: break
    elapsed = time.perf_counter() - t0
    p = estimate_order(step_norms) if step_norms else estimate_order(res_norms)
    return {"iters": it, "p_est": p, "time": elapsed, "Fx_norm": res_norms[-1] if res_norms else mp.nan}

def method_M3(x0: List[mp.mpf], tol: mp.mpf, max_iter: int = 20):
    xk = x0[:]
    Fx = F_vec(xk)
    res_norms, step_norms = [], []
    it = 0
    t0 = time.perf_counter()
    step_tol = tol**(mp.mpf('2')/3)
    while it < max_iter:
        yk, Fx = newton_step(xk, Fx)
        Fy = F_vec(yk)
        def apply_A_to(r):
            q = solve_Jx_b_via_sherman(xk, r)
            s_y, _ = J_struct_s_and_Dinv(yk)
            Dq = [(1 + 2*s_y[i]) * q[i] for i in range(len(xk))]
            sumq = mp.fsum(q)
            Jyq = [Dq[i] - s_y[i] * sumq for i in range(len(xk))]
            u = solve_Jx_b_via_sherman(xk, Jyq)
            return vec_sub(vec_scale(q, 2), u)
        A_Fy = apply_A_to(Fy)
        zk = vec_sub(yk, A_Fy)
        Fz = F_vec(zk)
        A_Fz = apply_A_to(Fz)
        x_next = vec_sub(zk, A_Fz)
        Fx_next = F_vec(x_next)
        res = norm2(Fx_next)
        step = norm2(vec_sub(x_next, xk))
        res_norms.append(res); step_norms.append(step)
        it += 1
        xk, Fx = x_next, Fx_next
        if res <= tol or step <= step_tol: break
    elapsed = time.perf_counter() - t0
    p = estimate_order(step_norms) if step_norms else estimate_order(res_norms)
    return {"iters": it, "p_est": p, "time": elapsed, "Fx_norm": res_norms[-1] if res_norms else mp.nan}

def run_all(n: int, x0_const: str, tol_str: str, dps: int, max_iter: int = 20):
    mp.mp.dps = dps
    x0_val = mp.mpf(x0_const)
    tol = mp.mpf(tol_str)
    x0 = [x0_val for _ in range(n)]
    r1 = method_M1(x0, tol, max_iter=max_iter)
    r2 = method_M2(x0, tol, max_iter=max_iter)
    r3 = method_M3(x0, tol, max_iter=max_iter)
    def fmt(x, digits=6):
        return mp.nstr(x, digits) if isinstance(x, mp.mpf) else str(x)
    print("\n=== Results S1 ===")
    print(f"n={n}, x0=({x0_const})*1, tol={tol_str}, dps={dps}, max_iter={max_iter}")
    print(f"Iters      : M1/M2/M3 = {r1['iters']}/{r2['iters']}/{r3['iters']}")
    print(f"Order (COC): M1/M2/M3 = {fmt(r1['p_est'])}/{fmt(r2['p_est'])}/{fmt(r3['p_est'])}")
    print(f"Time [s]   : M1/M2/M3 = {r1['time']:.3f}/{r2['time']:.3f}/{r3['time']:.3f}")
    print(f"||F(x*)||  : M1/M2/M3 = {fmt(r1['Fx_norm'])}/{fmt(r2['Fx_norm'])}/{fmt(r3['Fx_norm'])}")
    return r1, r2, r3

def main():
    p = argparse.ArgumentParser(description="Run M1, M2, and M3 on the n-dimensional system S1 with high precision.")
    p.add_argument("--n", type=int, default=20, help="System dimension (default: 20)")
    p.add_argument("--x0", type=str, default="0.64", help="Constant initial value in every component (default: 0.64)")
    p.add_argument("--tol", type=str, default="1e-1023", help="Residual-norm tolerance (default: 1e-1023)")
    p.add_argument("--dps", type=int, default=1400, help="mpmath decimal precision (default: 1400)")
    p.add_argument("--max_iter", type=int, default=20, help="Maximum number of iterations (default: 20)")
    args = p.parse_args()
    run_all(args.n, args.x0, args.tol, args.dps, args.max_iter)

if __name__ == "__main__":
    main()
