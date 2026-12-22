"""Case 10 baseline (the paper's best nozzle, a straight cone): solve the flow from a cold start on the working mesh
(160 x 28) and the fine mesh (240 x 40), and record the counting Score with 64 and 256 particles per size plus flow
diagnostics. Every other script starts from these two flow states. An existing state file is reused, not re-solved.

Usage: python studies/baseline_case10.py DATA_DIR
Writes case10_state.npy, case10_state_fine.npy, case10_baseline.json"""
import sys, os, json, time
import numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from nozzle_opt.nozzle import NozzleSetup, Solver, diagnostics, design_vector
from nozzle_opt.particles import score_hard, log_spaced_diameters
S = sys.argv[1]
d = log_spaced_diameters(20); x10 = design_vector(); out = {}
for tag, name, setup in (("case10_work", "/case10_state.npy", NozzleSetup()),
                         ("case10_fine", "/case10_state_fine.npy", NozzleSetup(n_conv=144, n_throat=96, nr=40))):
    if os.path.exists(S + name):
        q = np.load(S + name)
    else:
        t = time.time(); q, lu, hist, ok = Solver(setup).solve_cold(x10, verbose=True)
        print(tag, "cold solve ok", ok, round(time.time() - t), "s", flush=True)
        assert ok, "cold solve failed"
        np.save(S + name, q)
    r = {}
    for n in (64, 256):
        s, P = score_hard(jnp.asarray(q), x10, setup, d, n_seeds=n)
        r[f"score_{n}"] = float(s); r[f"P_{n}"] = np.asarray(P).tolist()
    r.update(diagnostics(q, x10, setup))
    print(tag, {k: v for k, v in r.items() if not k.startswith("P_")}, flush=True)
    print("   P256", np.round(r["P_256"], 3).tolist(), flush=True)
    out[tag] = r
    json.dump(out, open(S + "/case10_baseline.json", "w"))
print("DONE", flush=True)
