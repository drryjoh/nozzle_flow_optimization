"""Export the paper-family optimizations for the results page (first tab).

Usage: python studies/export_page_family.py DATA_DIR      (about 30 minutes; after the optimizations and verify_fine_mesh.py)
Reads  family_gradient_theta20.json, family_gradient_theta20_states.npy     gradient-only run, θ ≥ 20°
       family_bo_theta5_polish.json, family_bo_theta5_polish0_states.npy    polish of the best BO design, θ ≥ 5°
       family_bo_theta5_search.json, family_bo_theta20_polish.json, family_gradient_theta5.json,
       family_gradient_theta{20,5}_best_design.npy, family_sweep.json, and the three *_fine.json checks
Writes page/family_gradient_theta20.json   the gradient-only run: wall, Mach field and trajectories at every distinct design
       page/family_bo_theta5.json          the same for the polish of the best BO design
       page/family_search.json             every BO evaluation and the table of runs
"""
import base64
import json
import os
import sys

import jax.numpy as jnp
import numpy as np

import nozzle_opt  # noqa: F401
from nozzle_opt.gas import T, U, V
from nozzle_opt.mesh import wall_clustering
from nozzle_opt.nozzle import FLOW, R_N, NozzleSetup, axial_nodes, mid_diameter_ratio, wall_radius
from nozzle_opt.optimize import ARC_SCALE
from nozzle_opt.particles import log_spaced_diameters, trajectories

PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "page")
S = sys.argv[1]
st = NozzleSetup()
mm = R_N * 1e3                      # throat radii -> mm


def traj_record(q, x, diam_m=(0.1e-6, 1e-6, 10e-6), n_lines=32, keep=160):
    """Per diameter: particle paths as polylines in mm (z from the throat entrance, |r|), cut at wall contact or at
    the exit plane and thinned to `keep` points, with each particle's fate (dep: deposited, foc: focused)."""
    q, x = jnp.asarray(q), jnp.asarray(x)
    L_in, z_end, out = float(x[-2]), float(axial_nodes(x, st)[-1]), []
    for d in diam_m:
        r0, z, r, r_exit, margin = [np.asarray(a) for a in trajectories(q, x, st, d, n_lines)]
        lines = []
        for i in range(n_lines):
            zz, rr = np.concatenate([[0.0], z[i]]), np.concatenate([[r0[i]], r[i]])
            Rw = np.asarray(wall_radius(jnp.asarray(np.minimum(zz, z_end)), x))
            hit, left = np.nonzero(np.abs(rr) >= Rw)[0], np.nonzero(zz >= z_end)[0]
            n = len(zz)
            if len(left):
                n = left[0] + 1
            dep = bool(len(hit) and hit[0] < n)
            if dep:
                n = hit[0] + 1
            zz, rr = zz[:n].copy(), rr[:n].copy()
            if not dep and len(left):       # end exactly on the exit plane
                f = (z_end - zz[-2]) / (zz[-1] - zz[-2])
                rr[-1], zz[-1] = rr[-2] + f * (rr[-1] - rr[-2]), z_end
            idx = np.unique(np.concatenate([np.linspace(0, n - 1, min(n, keep)).round().astype(int), [n - 1]]))
            lines.append(dict(z=np.round((zz[idx] - L_in) * mm, 4).tolist(), r=np.round(rr[idx] * mm, 4).tolist(), dep=dep,
                              foc=bool((not dep) and abs(r_exit[i]) <= 0.1 ** 0.5)))
        out.append(dict(d_um=d * 1e6, lines=lines))
    return out


def run_records(log, states):
    """One page record per distinct design of an optimization run (log: its evaluations, states: their flow states)."""
    assert len(log) == len(states)
    recs, prev, best = [], None, np.inf
    for r, q in zip(log, states):
        y = np.array(r["y"])
        if prev is not None and np.abs(y - prev).max() < 1e-9:
            continue                        # the optimizer evaluated the same design again
        prev = y
        x = jnp.asarray(y * ARC_SCALE)
        accepted = r["J"] < best - 1e-12
        best = min(best, r["J"])
        z = np.asarray(axial_nodes(x, st))
        R = np.asarray(wall_radius(jnp.asarray(z), x))
        mach = np.sqrt(q[..., U] ** 2 + q[..., V] ** 2) / np.sqrt(FLOW.gamma * q[..., T])
        kappa, R_in = float(mid_diameter_ratio(x)), float(R[0])
        recs.append(dict(
            best=bool(accepted), beta=round(float(y[0]), 4), kappa=round(kappa, 4),
            dc=round(2 * mm * (1 + kappa * (R_in - 1)), 4), din=round(2 * mm * R_in, 4),
            L_in=round(float(y[1]) * 5, 4), theta=round(float(y[2]) * 20, 3),
            score=round(r["score"], 4), score_count=round(r["score_count"], 4), P=np.round(r["P"], 4).tolist(),
            mdot_err=round(r["mdot_error"], 4), p_in=round(r["p_inlet_kPa"], 2), mach_exit=round(r["mach_exit_axis"], 4),
            zn=np.round(z * mm, 4).tolist(), rw=np.round(R * mm, 4).tolist(),
            m=base64.b64encode(np.clip(np.round(mach * 255), 0, 255).astype(np.uint8).tobytes()).decode(),   # Mach field as bytes
            traj=[dict(d_um=t["d_um"], lines=[dict(z=np.round(l["z"], 3).tolist(), r=np.round(np.abs(l["r"]), 3).tolist(),
                                                   f=(2 if l["dep"] else (0 if l["foc"] else 1))) for l in t["lines"]])
                  for t in traj_record(q, x, n_lines=24, keep=56)]))
        print(len(recs), recs[-1]["score"], flush=True)
    return recs


def write(name, rows):
    with open(PAGE + "/" + name, "w") as f:
        f.write("[\n" + ",\n".join(json.dumps(r, separators=(",", ":")) for r in rows) + "\n]\n")


load = lambda name: json.load(open(S + "/" + name))
fine_grad20, fine_bo20, fine_theta5 = load("family_gradient_theta20_fine.json"), load("family_bo_theta20_fine.json"), load("family_theta5_fine.json")

# ---- 1. gradient-only run, θ ≥ 20° ------------------------------------------------------------------------
log = load("family_gradient_theta20.json")
recs = run_records(log, np.load(S + "/family_gradient_theta20_states.npy"))
meta = dict(nz=st.nz, nr=st.nr, L_n=2.0, r_throat=mm, r_focus=mm * 0.1 ** 0.5, n_evals=len(log),
            i_best=int(np.argmax([r["score"] for r in recs])),
            s_nodes=np.round(np.asarray(wall_clustering(jnp.linspace(0, 1, st.nr + 1), st.beta)), 5).tolist(),
            d_um=np.round(np.asarray(log_spaced_diameters(20)) * 1e6, 4).tolist(),
            sweep=[dict(tag=s["tag"], beta=s["beta"], L_in=round(s["L_in_mm"], 3), theta=round(s["theta_deg"], 2),
                        kappa=round(s["kappa"], 4), score=round(s["score_paper"], 4), score_count=round(s["score_count"], 4),
                        mdot_err=round(s["mdot_error"], 4)) for s in load("family_sweep.json")],
            verify={k: {kk: vv for kk, vv in v.items() if not kk.startswith("P")} | dict(P=np.round(v["P"], 4).tolist())
                    for k, v in fine_grad20.items()})
write("family_gradient_theta20.json", [meta] + recs)

# ---- 2. gradient polish of the best BO design, θ ≥ 5° -----------------------------------------------------
polish5 = load("family_bo_theta5_polish.json")
log = polish5[0]["log"]
recs = run_records(log, np.load(S + "/family_bo_theta5_polish0_states.npy"))
write("family_bo_theta5.json", [dict(n_evals=len(log), i_best=int(np.argmax([r["score"] for r in recs])))] + recs)

# ---- 3. search summary: every BO evaluation, and the table of runs ----------------------------------------
points = []
for i, r in enumerate(load("family_bo_theta5_search.json")):
    if not r["ok"]:
        continue
    y = r["y"]
    stage = "known" if i < 4 else ("space" if (i < 20 or r["tag"] == "init") else "bo")
    points.append(dict(n=len(points) + 1, stage=stage, low=i >= 60, beta=round(y[0], 4), kappa=round(r["kappa"], 4),
                       L_in=round(y[1] * 5, 3), theta=round(y[2] * 20, 2), score=round(r["score"], 4), mdot_err=round(r["mdot_error"], 4)))

design = lambda y, kappa: dict(L_in=round(y[1] * 5, 2), theta=round(y[2] * 20, 1), kappa=round(kappa, 3))
kappa_of = lambda y: float(mid_diameter_ratio(jnp.asarray(np.array(y) * ARC_SCALE)))
polish20, grad5 = load("family_bo_theta20_polish.json"), load("family_gradient_theta5.json")
y_grad20 = np.load(S + "/family_gradient_theta20_best_design.npy").tolist()
y_grad5 = np.load(S + "/family_gradient_theta5_best_design.npy").tolist()
b20, b5 = polish20[0], polish5[0]
runs = [dict(name="Case 10 (start; the paper's best)", **design([0, 1, 1], 0.5),
             work=fine_grad20["case10_work"]["score"], fine=fine_grad20["case10_fine"]["score"], cost="—"),
        dict(name="Gradient only, θ ≥ 20°", **design(y_grad20, kappa_of(y_grad20)),
             work=fine_grad20["opt_work"]["score"], fine=fine_grad20["opt_fine"]["score"], cost="125 evaluations"),
        dict(name="BO then gradient, θ ≥ 20°", **design(b20["y"], kappa_of(b20["y"])), work=b20["score"],
             fine=fine_bo20[str(np.round(b20["y"], 4).tolist())]["fine"],
             cost=f"56 BO solves + {sum(len(g['log']) for g in polish20)} gradient evaluations (3 starts)"),
        dict(name="Gradient only, θ ≥ 5°", **design(y_grad5, kappa_of(y_grad5)), work=max(r["score"] for r in grad5),
             fine=fine_theta5["grad_low"]["score"], cost=f"{len(grad5)} evaluations"),
        dict(name="BO then gradient, θ ≥ 5°", **design(b5["y"], kappa_of(b5["y"])), work=b5["score"],
             fine=fine_theta5["bo_low"]["score"],
             cost=f"52 more BO solves + {sum(len(g['log']) for g in polish5)} gradient evaluations (3 starts)")]
write("family_search.json", [dict(runs=runs, best_fine=dict(fine_theta5["bo_low"], P=np.round(fine_theta5["bo_low"]["P"], 4).tolist()))] + points)
for r in runs:
    print(json.dumps(r))
print("DONE", flush=True)
