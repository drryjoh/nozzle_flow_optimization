"""One-parameter sweeps around Case 10 in the paper's design family (cone angle, inlet length, wall curvature),
reached by continuation from Case 10.

Usage: python studies/sweep_family.py DATA_DIR
Reads  case10_state.npy
Writes family_sweep.json, family_sweep_cone_theta{30,40,50,60}_state.npy  (examples/07_nozzle_bo_gradient.py starts from the cone states)"""
import sys, json, time, numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from nozzle_opt.nozzle import *
from nozzle_opt.particles import *
S = sys.argv[1]; st = NozzleSetup(); sol = Solver(st); d = log_spaced_diameters(20)
hard = jax.jit(lambda q, x: score_hard(q, x, st, d, 64)); paper = jax.jit(lambda q, x: score_paper(q, x, st, d))
mm = 1e-3 / R_N; out = []
def go(q, xa, xb, n):
    for t in np.linspace(0, 1, n + 1)[1:]:
        x = jnp.asarray(xa + t * (xb - xa)); ok = False
        for cfl0 in (1e6, 1e3, 50.0):
            qq, lu, hist, ok = sol.solve(x, q, 1.0, cfl0=cfl0, max_iter=80)
            if ok: break
        if not ok: return None
        q = qq
    return q
def record(tag, q, x):
    x = jnp.asarray(x); sh, Ph = hard(jnp.asarray(q), x); sp, Pp = paper(jnp.asarray(q), x); dg = diagnostics(q, x, st)
    r = dict(tag=tag, beta=float(x[0]), L_in_mm=float(x[1] / mm), theta_deg=float(np.degrees(x[2])), kappa=float(mid_diameter_ratio(x)), score_count=float(sh), score_paper=float(sp),
             P_count=np.asarray(Ph).tolist(), P_paper=np.asarray(Pp).tolist(), **dg)
    out.append(r); json.dump(out, open(S + "/family_sweep.json", "w"))
    print(f"{tag}: beta {r['beta']:.2f} L {r['L_in_mm']:.1f} th {r['theta_deg']:.0f} kappa {r['kappa']:.2f} | Score paper-P {sp:.2f} count {sh:.2f} | p_in {dg['p_inlet_kPa']:.1f} M_exit {dg['mach_exit_axis']:.3f} mdot_err {dg['mdot_error']:.3f}", flush=True)
x0 = np.array([0.0, 5 * mm, np.pi / 9]); q0 = np.load(S + "/case10_state.npy")
record("cone", q0, x0)
q, x = q0, x0
for th in (30, 40, 50, 60):                       # angle family at L_in = 5 mm
    xn = np.array([0.0, 5 * mm, np.radians(th)]); qn = go(q, x, xn, 5)
    if qn is None: print("FAILED toward theta", th, flush=True); break
    q, x = qn, xn; record("cone", q, x); np.save(S + f"/family_sweep_cone_theta{th}_state.npy", q)
for Ls in ((2.5, 1.0), (10.0, 15.0, 20.0)):       # length family at theta = 20 deg
    q, x = q0, x0
    for Lv in Ls:
        xn = np.array([0.0, Lv * mm, np.pi / 9]); qn = go(q, x, xn, 6)
        if qn is None: print("FAILED toward L", Lv, flush=True); break
        q, x = qn, xn; record("cone", q, x)
for bs in ((0.5, 1.0), (-0.5, -1.0)):             # curvature family at Case 10
    q, x = q0, x0
    for b in bs:
        xn = np.array([b, 5 * mm, np.pi / 9]); qn = go(q, x, xn, 4)
        if qn is None: print("FAILED toward beta", b, flush=True); break
        q, x = qn, xn; record("arc", q, x)
print("DONE", flush=True)
