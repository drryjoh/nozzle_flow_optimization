"""Fine-mesh (240 x 40) check of the optima found on the working mesh (160 x 28) by examples/06_nozzle_gradient.py and
examples/07_nozzle_bo_gradient.py.

Each optimum is reached on the fine mesh by walking the fine-mesh flow there in steps, starting from Case 10, and its
Score is recomputed (the paper's Score, and the counting Score with 256 particles per size).

Usage: python studies/verify_fine_mesh.py DATA_DIR
Reads  case10_state.npy, case10_state_fine.npy               (studies/baseline_case10.py)
       family_gradient_theta{20,5}_best_design.npy, family_gradient_theta20_best_state.npy
       family_bo_theta{20,5}_polish.json
Writes family_gradient_theta20_fine.json   Case 10 and the gradient-only optimum (θ ≥ 20°), on both meshes
       family_bo_theta20_fine.json         the three polished BO designs (θ ≥ 20°), keyed by design
       family_theta5_fine.json             θ ≥ 5°: gradient-only optimum (grad_low) and best BO design (bo_low)
       family_gradient_theta20_best_state_fine.npy
"""
import json
import sys

import jax.numpy as jnp
import numpy as np

import nozzle_opt  # noqa: F401
from nozzle_opt.nozzle import NozzleSetup, Solver, diagnostics, mid_diameter_ratio
from nozzle_opt.optimize import ARC_SCALE, Y_CASE10
from nozzle_opt.particles import log_spaced_diameters, score_hard, score_paper

S = sys.argv[1]
diameters = log_spaced_diameters(20)
work, fine = NozzleSetup(), NozzleSetup(n_conv=144, n_throat=96, nr=40)
fine_solver = Solver(fine)


def scores(q, y, setup):
    """(paper Score, its P(d_p), counting Score with 256 particles, its P(d_p), diagnostics) for design y."""
    q, x = jnp.asarray(q), jnp.asarray(np.asarray(y) * ARC_SCALE)
    sp, Pp = score_paper(q, x, setup, diameters)
    sh, Ph = score_hard(q, x, setup, diameters, 256)
    return float(sp), np.asarray(Pp).tolist(), float(sh), np.asarray(Ph).tolist(), diagnostics(np.asarray(q), x, setup)


def walk(q, y_from, y_to, fractions):
    """Fine-mesh flow at y_to, from the flow q at y_from, through the intermediate designs at the given fractions of
    the way. Returns None if a step does not converge."""
    for t in fractions:
        for cfl0 in (1e6, 1e3, 50.0):
            q_next, lu, history, ok = fine_solver.solve(jnp.asarray((y_from + t * (y_to - y_from)) * ARC_SCALE), q, 1.0,
                                                        cfl0=cfl0, max_iter=80)
            if ok:
                break
        if not ok:
            return None
        q = q_next
    return q


# ---- 1. gradient only, θ ≥ 20° -------------------------------------------------------------------------
y_grad20 = np.load(S + "/family_gradient_theta20_best_design.npy")
out = {}
def add(key, q, y, setup):
    sp, Pp, sh, Ph, diag = scores(q, y, setup)
    out[key] = dict(score=sp, score_count=sh, P=Pp, P_count=Ph, **diag)
    print(key, round(sp, 3), round(sh, 3), diag["p_inlet_kPa"], diag["mach_exit_axis"], diag["mdot_error"], flush=True)
    json.dump(out, open(S + "/family_gradient_theta20_fine.json", "w"))

add("case10_work", np.load(S + "/case10_state.npy"), Y_CASE10, work)
add("opt_work", np.load(S + "/family_gradient_theta20_best_state.npy"), y_grad20, work)
q_case10_fine = np.load(S + "/case10_state_fine.npy")
add("case10_fine", q_case10_fine, Y_CASE10, fine)
q_grad20_fine = walk(q_case10_fine, Y_CASE10, y_grad20, (0.34, 0.67, 1.0))
assert q_grad20_fine is not None, "could not reach the gradient-only optimum on the fine mesh"
np.save(S + "/family_gradient_theta20_best_state_fine.npy", q_grad20_fine)
add("opt_fine", q_grad20_fine, y_grad20, fine)

# ---- 2. Bayesian optimization then gradient, θ ≥ 20°: the three polished designs, one after the other ---
out = {}
y_at, q = y_grad20, q_grad20_fine
for g in json.load(open(S + "/family_bo_theta20_polish.json")):
    y_to = np.array(g["y"])
    n = int(np.ceil(np.abs(y_to - y_at).max() / 0.15))
    q_new = walk(q, y_at, y_to, np.linspace(0, 1, n + 1)[1:])
    if q_new is None:
        print("could not reach", y_to)
        continue
    y_at, q = y_to, q_new
    sp, Pp, sh, _, diag = scores(q, y_to, fine)
    out[str(np.round(y_to, 4).tolist())] = dict(y=y_to.tolist(), work=g["score"], fine=sp, fine_count=sh, P=Pp, **diag)
    print(np.round(y_to, 3), "work", round(g["score"], 3), "fine", round(sp, 3), "count256", round(sh, 3), flush=True)
    json.dump(out, open(S + "/family_bo_theta20_fine.json", "w"))

# ---- 3. θ ≥ 5°: gradient-only optimum, then the best polished BO design ----------------------------------
out = {}
targets = [("grad_low", np.load(S + "/family_gradient_theta5_best_design.npy")),
           ("bo_low", np.array(json.load(open(S + "/family_bo_theta5_polish.json"))[0]["y"]))]
y_at, q = y_grad20, q_grad20_fine
for key, y_to in targets:
    n = int(np.ceil(np.abs(y_to - y_at).max() / 0.1))
    q_new = walk(q, y_at, y_to, np.linspace(0, 1, n + 1)[1:])
    if q_new is None:
        print("could not reach", key)
        continue
    y_at, q = y_to, q_new
    sp, Pp, sh, _, diag = scores(q, y_to, fine)
    kappa = float(mid_diameter_ratio(jnp.asarray(y_to * ARC_SCALE)))
    out[key] = dict(y=y_to.tolist(), score=sp, score_count=sh, P=Pp, kappa=kappa, **diag)
    print(key, np.round(y_to, 3), "fine", round(sp, 3), "count256", round(sh, 3), flush=True)
    json.dump(out, open(S + "/family_theta5_fine.json", "w"))
print("DONE", flush=True)
