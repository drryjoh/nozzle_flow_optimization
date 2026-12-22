"""Free-form wall (eight shape values + L_in + θ): maximize the smoothed counting Score from Case 10, with a penalty
that keeps the local wall angle at or below 45 degrees. Two stages of smoothing width (eps 0.1, then 0.03).
Then verification of the optimum on the fine mesh, reached by stepping the design from Case 10.

Usage: python studies/optimize_freeform.py DATA_DIR
Reads  case10_state.npy, case10_state_fine.npy
Writes freeform.json (per stage, one record per evaluation), freeform_fine.json,
       freeform_eps{0.1,0.03}_state.npy, freeform_eps{0.1,0.03}_design.npy, freeform_state_fine.npy"""
import json, sys, time
import numpy as np, jax, jax.numpy as jnp
from scipy.optimize import minimize
from nozzle_opt.nozzle import *
from nozzle_opt.particles import *
from nozzle_opt.optimize import *
out_dir = sys.argv[1]
setup = NozzleSetup(); S = Solver(setup)
d = log_spaced_diameters(20); NS = 64
ANG_MAX, W = np.deg2rad(45.0), 500.0
def wall_angles(x, st=setup):
    z = axial_nodes(x, st)[: st.n_conv + 1]; R = wall_radius(z, x)
    return jnp.arctan(-(R[1:] - R[:-1]) / (z[1:] - z[:-1]))
penalty = lambda x: W * jnp.mean(jax.nn.relu(wall_angles(x) - ANG_MAX) ** 2)
hard = jax.jit(lambda q, x: score_hard(q, x, setup, d, NS))
def extra(q, x):
    s, P = hard(q, x)
    return dict(score_hard=float(s), P=np.asarray(P).tolist(), max_angle=float(np.degrees(wall_angles(x).max())), penalty=float(penalty(x)))
obj = lambda eps: (lambda q, x: -score_smooth(q, x, setup, d, NS, eps)[0] + penalty(x))
y = np.concatenate([np.zeros(N_SHAPE), [1.0, 1.0]]); q = np.load(out_dir + "/case10_state.npy")
MOVE = np.concatenate([0.4 * np.ones(N_SHAPE), [0.25, 0.12]])
C = []
def save():
    json.dump(C, open(out_dir + "/freeform.json", "w"))
for eps, rounds in ((0.1, 14), (0.03, 8)):
    pb = Problem(obj(eps), S); pb.q = q; pb.cold_fallback = False
    stage = dict(eps=eps, log=pb.log); C.append(stage)
    best = dict(J=np.inf)
    def f(yy):
        J, g = pb.value_and_grad(yy, extra)
        if J < 1e2:
            r = pb.log[-1]; r["round"] = rnd
            if J < best["J"]:
                best.update(J=J, y=np.array(yy), q=pb.q.copy())
            print(f"eps={eps} round {rnd} eval {len(pb.log)} J={-J:.4f} hard={r['score_hard']:.4f} L_in={yy[-2]*5:.2f}mm theta={yy[-1]*20:.2f}deg maxang={r['max_angle']:.1f} mdot_err={r['mdot_error']:.3f} {r['seconds']:.0f}s", flush=True)
            save()
        else:
            pb.q = best["q"].copy()
        return J, g
    rnd = 0; f(y); stall = 0
    for rnd in range(1, rounds + 1):
        J_before = best["J"]
        bnds = [(max(lo, v - m), min(hi, v + m)) for (lo, hi), v, m in zip(BOUNDS, y, MOVE)]
        res = minimize(f, y, jac=True, method="L-BFGS-B", bounds=bnds, options=dict(maxiter=6, ftol=1e-10, gtol=1e-8))
        y = best["y"]; pb.q = best["q"].copy()
        print(f"  round {rnd}: {-J_before:.4f} -> {-best['J']:.4f}  ({res.message})", flush=True)
        stall = stall + 1 if J_before - best["J"] < 2e-3 else 0
        if stall >= 2:
            break
    q = best["q"]
    stage.update(y=y.tolist(), J=float(-best["J"]))
    np.save(out_dir + f"/freeform_eps{eps}_state.npy", q); np.save(out_dir + f"/freeform_eps{eps}_design.npy", y); save()
    print("stage done", eps, np.round(y, 4), flush=True)
print("OPT DONE", flush=True)

# ---- fine-mesh verification by stepping the design from Case 10 --------------------------------
fine = NozzleSetup(n_conv=144, n_throat=96, nr=40); SF = Solver(fine)
y0 = np.concatenate([np.zeros(N_SHAPE), [1.0, 1.0]]); qf = np.load(out_dir + "/case10_state_fine.npy")
t, dt = 0.0, 0.2
while t < 1.0 - 1e-12:
    tn = min(1.0, t + dt); ok = False
    for cfl0 in (1e6, 1e3, 50.0):
        qn, lu, hist, ok = SF.solve(to_x(y0 + tn * (y - y0)), qf, 1.0, cfl0=cfl0, max_iter=80)
        if ok: break
    if ok:
        qf, t = qn, tn; print(f"fine t={t:.3f} ok ({len(hist)-1} its)", flush=True)
    else:
        dt *= 0.5; print(f"fine step to {tn:.3f} failed, dt -> {dt}", flush=True)
        if dt < 0.01: break
V = dict(reached=t, y=y.tolist())
if t >= 1.0 - 1e-12:
    np.save(out_dir + "/freeform_state_fine.npy", qf); x = to_x(y)
    for tag, qq, st in (("work", q, setup), ("fine", qf, fine)):
        for n in (64, 256):
            s, P = score_hard(jnp.asarray(qq), x, st, d, n_seeds=n)
            V[f"{tag}_score_{n}"] = float(s); V[f"{tag}_P_{n}"] = np.asarray(P).tolist()
        V[tag + "_diag"] = diagnostics(qq, x, st)
        print(tag, V[f"{tag}_score_64"], V[f"{tag}_score_256"], V[tag + "_diag"], flush=True)
        print("  P256", np.round(V[f"{tag}_P_256"], 3).tolist(), flush=True)
json.dump(V, open(out_dir + "/freeform_fine.json", "w"))
print("ALL DONE", flush=True)
