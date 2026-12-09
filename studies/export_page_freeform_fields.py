"""Re-solve the flow at every logged design of the free-form run and store the Mach field (uint8, base64) per evaluation.

Usage: python studies/export_page_freeform_fields.py DATA_DIR      (about 45 minutes)
Reads  freeform.json, case10_state.npy
Writes page/freeform_fields.json"""
import sys, json, base64, time, numpy as np, jax, jax.numpy as jnp
import os; PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "page")
jax.config.update("jax_enable_x64", True)
from nozzle_opt.nozzle import *
from nozzle_opt.optimize import to_x
from nozzle_opt.gas import P, T, U, V
S = sys.argv[1]
st = NozzleSetup(); sol = Solver(st); mm = R_N * 1e3
C = json.load(open(S + "/freeform.json"))
out = []; q = np.load(S + "/case10_state.npy"); qbest = q.copy(); t0 = time.time()
def attempt(x, q0):
    for cfl0 in (1e6, 1e3, 50.0):
        qq, lu, hist, ok = sol.solve(x, q0, 1.0, cfl0=cfl0, max_iter=60)
        if ok: return qq
    return None
for stg in C:
    best = np.inf
    for r in stg["log"]:
        x = to_x(np.array(r["y"]))
        qq = attempt(x, q)
        if qq is None: qq = attempt(x, qbest)
        if qq is None:
            qq, lu, hist, ok = sol.solve_cold(x); qq = qq if ok else None
        if qq is None:
            print("FAILED eval", len(out) + 1, flush=True); out.append(None); continue
        q = qq
        if r["J"] < best: best = r["J"]; qbest = q.copy()
        d = diagnostics(q, x, st)
        chk = abs(d["mach_exit_axis"] - r["mach_exit_axis"])
        mach = np.sqrt(q[..., U]**2 + q[..., V]**2) / np.sqrt(FLOW.gamma * q[..., T])
        z = np.asarray(axial_nodes(x, st)); R = np.asarray(wall_radius(jnp.asarray(z), x))
        out.append(dict(m=base64.b64encode(np.clip(np.round(mach * 255), 0, 255).astype(np.uint8).tobytes()).decode(),
                        zn=np.round(z * mm, 4).tolist(), rw=np.round(R * mm, 4).tolist()))
        if chk > 2e-3: print("MISMATCH eval", len(out), chk, flush=True)
        if len(out) % 20 == 0: print(len(out), round(time.time() - t0), flush=True)
json.dump(out, open(PAGE + "/freeform_fields.json", "w"), separators=(",", ":"))
print("DONE", len(out), sum(o is None for o in out), flush=True)
