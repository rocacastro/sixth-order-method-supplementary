#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Run methods M1, M2 and M3 on system S2 (n-dimensional) with high precision.
S2:  F_i(x) = 2e-5*(x_i - 1) + 4*x_i*(sum_j x_j^2 - n*x_i).
Jacobian:
    J(x) = D + u v^T
    D_ii = 2e-5 + 4*sum(x_j^2) - 8*n*x_i
    u_i  = 8*x_i
    v    = x
We solve (D + u v^T) s = b by Sherman-Morrison (no matrix inversion).

CLI examples:
  python s2_m1_m2_m3.py                           # n=50, x0=0.9, tol=1e-1023, dps=1400
  python s2_m1_m2_m3.py --x0 0.8 --n 50           # change initial point
  python s2_m1_m2_m3.py --tol 1e-700 --dps 800    # custom tolerance and precision
"""
import argparse
import time
from typing import List, Dict
import mpmath as mp

# ------------------------- Utilities -------------------------

def F_vec_S2(x: List[mp.mpf]) -> List[mp.mpf]:
    n = len(x)
    sumsq = mp.fsum(xx*xx for xx in x)
    return [mp.mpf('2e-5')*(x[i] - 1) + 4*x[i]*(sumsq - n*x[i]) for i in range(n)]

def J_diag_u_v_S2(x: List[mp.mpf]):
    n = len(x)
    sumsq = mp.fsum(xx*xx for xx in x)
    D = [mp.mpf('2e-5') + 4*sumsq - 8*n*x[i] for i in range(n)]
    u = [8*x[i] for i in range(n)]
    v = x[:]  # v = x
    return D, u, v

def solve_Jx_b_rank1(D: List[mp.mpf], u: List[mp.mpf], v: List[mp.mpf], b: List[mp.mpf]) -> List[mp.mpf]:
    """Solve (D + u v^T) s = b by Sherman-Morrison."""
    n = len(D)
    Dinv = [1/D[i] for i in range(n)]
    Dinvb = [Dinv[i]*b[i] for i in range(n)]
    vT_Dinv_u = mp.fsum(v[i]*Dinv[i]*u[i] for i in range(n))
    tau = 1 + vT_Dinv_u
    alpha = mp.fsum(v[i]*Dinvb[i] for i in range(n))
    Dinv_u = [Dinv[i]*u[i] for i in range(n)]
    factor = alpha/tau
    return [Dinvb[i] - Dinv_u[i]*factor for i in range(n)]

def apply_Jy_to_vec_S2(y: List[mp.mpf], q: List[mp.mpf]) -> List[mp.mpf]:
    """Compute Jy * q quickly using D_y q + u_y (v_y^T q)."""
    D, u, v = J_diag_u_v_S2(y)
    Dq = [D[i]*q[i] for i in range(len(q))]
    vtq = mp.fsum(v[i]*q[i] for i in range(len(q)))
    return [Dq[i] + u[i]*vtq for i in range(len(q))]

def norm2(v: List[mp.mpf]) -> mp.mpf:
    return mp.sqrt(mp.fsum(e*e for e in v))

def vec_add(a,b): return [a[i]+b[i] for i in range(len(a))]
def vec_sub(a,b): return [a[i]-b[i] for i in range(len(a))]
def vec_scale(a,s): return [a[i]*s for i in range(len(a))]
def elemwise_mul(a,b): return [a[i]*b[i] for i in range(len(a))]
def elemwise_div(a,b): return [a[i]/b[i] for i in range(len(a))]

def newton_step_S2(x: List[mp.mpf], Fx=None):
    if Fx is None:
        Fx = F_vec_S2(x)
    D,u,v = J_diag_u_v_S2(x)
    s = solve_Jx_b_rank1(D,u,v,Fx)
    return vec_sub(x, s), Fx, (D,u,v)

def estimate_order(seq: List[mp.mpf]) -> mp.mpf:
    if len(seq) < 3:
        return mp.ninf
    a, b, c = seq[-3], seq[-2], seq[-1]
    if a>0 and b>0 and c>0 and b!=a and c!=b:
        return mp.log(c/b)/mp.log(b/a)
    return mp.ninf

# ------------------------- Methods -------------------------

def method_M1_S2(x0: List[mp.mpf], tol: mp.mpf, max_iter: int = 20) -> Dict:
    xk = x0[:]
    Fx = F_vec_S2(xk)
    res_norms, step_norms = [], []
    it = 0
    t0 = time.perf_counter()
    step_tol = tol**(mp.mpf('2')/3)
    while it < max_iter:
        yk, Fx, Jx = newton_step_S2(xk, Fx)
        Fy = F_vec_S2(yk)
        ratio = elemwise_div(vec_add(Fx, vec_scale(Fy, 2)), Fx)
        Jy_inv_Fy = solve_Jx_b_rank1(*Jx, Fy)
        zk = vec_sub(yk, elemwise_mul(ratio, Jy_inv_Fy))
        Fz = F_vec_S2(zk)
        Jy_inv_Fz = solve_Jx_b_rank1(*Jx, Fz)
        x_next = vec_sub(zk, elemwise_mul(ratio, Jy_inv_Fz))
        Fx_next = F_vec_S2(x_next)
        res = norm2(Fx_next); step = norm2(vec_sub(x_next, xk))
        res_norms.append(res); step_norms.append(step)
        it += 1
        xk, Fx = x_next, Fx_next
        if res <= tol or step <= step_tol: break
    elapsed = time.perf_counter() - t0
    p = estimate_order(step_norms) if step_norms else estimate_order(res_norms)
    return {"iters": it, "p_est": p, "time": elapsed, "Fx_norm": res_norms[-1] if res_norms else mp.nan}

def method_M2_S2(x0: List[mp.mpf], tol: mp.mpf, max_iter: int = 20) -> Dict:
    xk = x0[:]
    Fx = F_vec_S2(xk)
    res_norms, step_norms = [], []
    it = 0
    t0 = time.perf_counter()
    step_tol = tol**(mp.mpf('2')/3)
    while it < max_iter:
        yk, Fx, Jx = newton_step_S2(xk, Fx)
        Fy = F_vec_S2(yk)
        Jy_inv_Fy = solve_Jx_b_rank1(*Jx, Fy)
        zk = vec_sub(yk, vec_scale(Jy_inv_Fy, 5))
        Fz = F_vec_S2(zk)
        combo = vec_add(vec_scale(Fy, 9), Fz)
        Jy_inv_combo = solve_Jx_b_rank1(*Jx, combo)
        x_next = vec_sub(yk, vec_scale(Jy_inv_combo, mp.mpf(1)/5))
        Fx_next = F_vec_S2(x_next)
        res = norm2(Fx_next); step = norm2(vec_sub(x_next, xk))
        res_norms.append(res); step_norms.append(step)
        it += 1
        xk, Fx = x_next, Fx_next
        if res <= tol or step <= step_tol: break
    elapsed = time.perf_counter() - t0
    p = estimate_order(step_norms) if step_norms else estimate_order(res_norms)
    return {"iters": it, "p_est": p, "time": elapsed, "Fx_norm": res_norms[-1] if res_norms else mp.nan}

def method_M3_S2(x0: List[mp.mpf], tol: mp.mpf, max_iter: int = 20) -> Dict:
    xk = x0[:]
    Fx = F_vec_S2(xk)
    res_norms, step_norms = [], []
    it = 0
    t0 = time.perf_counter()
    step_tol = tol**(mp.mpf('2')/3)
    while it < max_iter:
        yk, Fx, Jx = newton_step_S2(xk, Fx)
        Fy = F_vec_S2(yk)
        D,u,v = Jx
        def apply_A_to(r: List[mp.mpf]) -> List[mp.mpf]:
            q = solve_Jx_b_rank1(D,u,v,r)                # q = Jx^{-1} r
            Jyq = apply_Jy_to_vec_S2(yk, q)              # Jy q
            u_vec = solve_Jx_b_rank1(D,u,v,Jyq)          # Jx^{-1} Jy q
            return vec_sub(vec_scale(q, 2), u_vec)       # (2I - Jx^{-1}Jy) q
        A_Fy = apply_A_to(Fy)
        zk = vec_sub(yk, A_Fy)
        Fz = F_vec_S2(zk)
        A_Fz = apply_A_to(Fz)
        x_next = vec_sub(zk, A_Fz)
        Fx_next = F_vec_S2(x_next)
        res = norm2(Fx_next); step = norm2(vec_sub(x_next, xk))
        res_norms.append(res); step_norms.append(step)
        it += 1
        xk, Fx = x_next, Fx_next
        if res <= tol or step <= step_tol: break
    elapsed = time.perf_counter() - t0
    p = estimate_order(step_norms) if step_norms else estimate_order(res_norms)
    return {"iters": it, "p_est": p, "time": elapsed, "Fx_norm": res_norms[-1] if res_norms else mp.nan}

# ------------------------- Runner / CLI -------------------------

def run_all(n: int, x0_const: str, tol_str: str, dps: int, max_iter: int = 20):
    mp.mp.dps = dps
    x0_val = mp.mpf(x0_const)
    tol = mp.mpf(tol_str)
    x0 = [x0_val for _ in range(n)]
    r1 = method_M1_S2(x0, tol, max_iter=max_iter)
    r2 = method_M2_S2(x0, tol, max_iter=max_iter)
    r3 = method_M3_S2(x0, tol, max_iter=max_iter)
    def fmt(x, digits=6):
        return mp.nstr(x, digits) if isinstance(x, mp.mpf) else str(x)
    print("\n=== Results S2 ===")
    print(f"n={n}, x0=({x0_const})*1, tol={tol_str}, dps={dps}, max_iter={max_iter}")
    print(f"Iters      : M1/M2/M3 = {r1['iters']}/{r2['iters']}/{r3['iters']}")
    print(f"Order (COC): M1/M2/M3 = {fmt(r1['p_est'])}/{fmt(r2['p_est'])}/{fmt(r3['p_est'])}")
    print(f"Time [s]   : M1/M2/M3 = {r1['time']:.3f}/{r2['time']:.3f}/{r3['time']:.3f}")
    print(f"||F(x*)||  : M1/M2/M3 = {fmt(r1['Fx_norm'])}/{fmt(r2['Fx_norm'])}/{fmt(r3['Fx_norm'])}")
    return r1, r2, r3

def main():
    p = argparse.ArgumentParser(description="Run M1, M2 and M3 on system S2 with high precision.")
    p.add_argument("--n", type=int, default=50, help="System dimension (default: 50)")
    p.add_argument("--x0", type=str, default="0.9", help="Constant initial value for all components (default: 0.9)")
    p.add_argument("--tol", type=str, default="1e-1023", help="Tolerance on ||F|| (default: 1e-1023)")
    p.add_argument("--dps", type=int, default=1400, help="mpmath precision digits (default: 1400)")
    p.add_argument("--max_iter", type=int, default=20, help="Max iterations (default: 20)")
    args = p.parse_args()
    run_all(args.n, args.x0, args.tol, args.dps, args.max_iter)

if __name__ == "__main__":
    main()
