"""Export the free-form run for the results page: every evaluation with its wall, plus Case 10 and the optimum with
Mach fields and fine-mesh checks.

Usage: python studies/export_page_freeform.py DATA_DIR
Reads  freeform.json, freeform_fine.json, case10_baseline.json, case10_state.npy, freeform_eps0.03_state.npy
Writes page/freeform.json"""
import sys, json, numpy as np, jax, jax.numpy as jnp
import os; PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "page")
jax.config.update("jax_enable_x64", True)
from nozzle_opt.nozzle import *
from nozzle_opt.optimize import to_x, BOUNDS
from nozzle_opt.gas import P, T, U, V
from nozzle_opt.mesh import wall_clustering
from nozzle_opt.particles import log_spaced_diameters
S = sys.argv[1]
st = NozzleSetup(); mm = R_N * 1e3
C = json.load(open(S + "/freeform.json")); Vf = json.load(open(S + "/freeform_fine.json"))
ver10 = json.load(open(S + "/case10_baseline.json"))
def field(q, x):
    q = np.asarray(q); z = np.asarray(axial_nodes(x, st)); R = np.asarray(wall_radius(jnp.asarray(z), x))
    mach = np.sqrt(q[..., U]**2 + q[..., V]**2) / np.sqrt(FLOW.gamma * q[..., T])
    return dict(zn=np.round(z*mm, 4).tolist(), rw=np.round(R*mm, 4).tolist(), mach=np.round(mach, 3).ravel().tolist(), L_in=round(float(x[-2])*mm, 4))
zeta = np.linspace(0, 1, 49)
def wall(y):
    x = to_x(np.array(y)); L = float(x[-2])
    return np.round(np.asarray(wall_radius(jnp.asarray(zeta * L), x)) * mm, 4).tolist()
y0 = [0.0]*8 + [1.0, 1.0]; yf = Vf["y"]
meta = dict(nz=st.nz, nr=st.nr, L_n=2.0, r_throat=mm, s_nodes=np.round(np.asarray(wall_clustering(jnp.linspace(0, 1, st.nr + 1), st.beta)), 5).tolist(),
            d_um=np.round(np.asarray(log_spaced_diameters(20))*1e6, 4).tolist(), zeta=np.round(zeta, 5).tolist(),
            bounds=[[float(a), float(b)] for a, b in BOUNDS],
            case10=dict(field(np.load(S + "/case10_state.npy"), design_vector()), y=y0, wall=wall(y0), P256=ver10["case10_work"]["P_256"], P256_fine=ver10["case10_fine"]["P_256"],
                        work=[ver10["case10_work"]["score_64"], ver10["case10_work"]["score_256"]], fine=[ver10["case10_fine"]["score_64"], ver10["case10_fine"]["score_256"]],
                        diag=ver10["case10_fine"]),
            opt=dict(field(np.load(S + "/freeform_eps0.03_state.npy"), to_x(np.array(yf))), y=yf, wall=wall(yf), P256=Vf["work_P_256"], P256_fine=Vf["fine_P_256"],
                     work=[Vf["work_score_64"], Vf["work_score_256"]], fine=[Vf["fine_score_64"], Vf["fine_score_256"]], diag=Vf["fine_diag"]),
            failed=4)
for k in ("P_64", "P_256"): meta["case10"]["diag"].pop(k, None)
recs = [meta]
for stg in C:
    best = np.inf
    for r in stg["log"]:
        acc = r["J"] < best; best = min(best, r["J"])
        recs.append(dict(eps=stg["eps"], round=r.get("round", 0), best=bool(acc), y=np.round(r["y"], 5).tolist(), J=round(-r["J"], 5), score=round(r["score_hard"], 5),
                         P=np.round(r["P"], 4).tolist(), L_in=round(r["y"][8]*5, 4), theta=round(r["y"][9]*20, 3), max_angle=round(r["max_angle"], 2),
                         penalty=round(r["penalty"], 5), mdot_err=round(r["mdot_error"], 4), p_in=round(r["p_inlet_kPa"], 2), mach_exit=round(r["mach_exit_axis"], 4),
                         newton=r["newton"], wall=wall(r["y"])))
with open(PAGE + "/freeform.json", "w") as f:
    f.write("[\n" + ",\n".join(json.dumps(r, separators=(",", ":")) for r in recs) + "\n]\n")
print(len(recs) - 1, "evals; L_in range", min(r["L_in"] for r in recs[1:]), max(r["L_in"] for r in recs[1:]), "rmax", max(max(r["wall"]) for r in recs[1:]),
      "score range", min(r["score"] for r in recs[1:]), max(r["score"] for r in recs[1:]), "theta", min(r["theta"] for r in recs[1:]), max(r["theta"] for r in recs[1:]))
print(meta["case10"]["diag"], meta["opt"]["diag"])
