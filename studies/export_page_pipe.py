"""Re-run the pipe inverse-design test (examples/05_pipe_inverse_design.py) and export every evaluation for the results page.

Usage: python studies/export_page_pipe.py
Writes page/pipe.json"""
import importlib.util
import json
import os
import time

import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
spec = importlib.util.spec_from_file_location("inv", os.path.join(ROOT, "examples", "05_pipe_inverse_design.py"))
inv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inv)
from nozzle_opt.adjoint import adjoint_gradient
from nozzle_opt.gas import P, U

N = inv.N_CTRL
alpha_true = jnp.asarray(1.0 - 0.3 * np.sin(0.5 * np.pi * np.arange(1, N + 1) / N) ** 2)
alpha_init = jnp.ones(N)
true = inv.solve(alpha_true)
p_target = jnp.asarray(true.q[:, 0, P])
objective = inv.make_objective(p_target)


def sig(a, n=5):
    return [float(f"{x:.{n}g}") for x in np.asarray(a).ravel()]


evals, state = [], {"q": None}


def f(a):
    a = jnp.asarray(a)
    out = inv.solve(a, state["q"])
    if not out.converged:
        out = inv.solve(a)
    assert out.converged
    state["q"] = out.q
    J, dJ = adjoint_gradient(objective, inv.residual_of, jnp.asarray(out.q), a, out.lu)
    dJ = np.asarray(dJ, dtype=np.float64)
    evals.append(dict(alpha=sig(a, 9), J=J, grad=sig(dJ, 6), gnorm=float(np.linalg.norm(dJ)),
                      err=float(jnp.max(jnp.abs(a - alpha_true))), newton=len(out.history) - 1,
                      p_axis=sig(out.q[:, 0, P]), u=sig(out.q[..., U], 4), accepted=False))
    print(len(evals), J, flush=True)
    return J, dJ


# gradient check
J0, g0 = f(alpha_init)
h, fd = 1e-5, []
for k in range(N):
    e = jnp.zeros(N).at[k].set(h)
    Jp = float(objective(jnp.asarray(inv.solve(alpha_init + e).q), alpha_init + e))
    Jm = float(objective(jnp.asarray(inv.solve(alpha_init - e).q), alpha_init - e))
    fd.append((Jp - Jm) / (2 * h))
evals.clear()
state["q"] = None

accepted = []
t0 = time.time()
res = minimize(f, np.asarray(alpha_init), jac=True, method="L-BFGS-B", bounds=[(0.4, 1.6)] * N,
               options={"maxiter": 100, "ftol": 1e-16, "gtol": 1e-12},
               callback=lambda xk: accepted.append(np.array(xk)))
wall = time.time() - t0
evals[0]["accepted"] = True
for xk in accepted:
    for ev in evals:
        if np.allclose(ev["alpha"], xk, rtol=0, atol=1e-8):
            ev["accepted"] = True

eta = np.arange(inv.NR + 1) / inv.NR
data = dict(
    nz=inv.NZ, nr=inv.NR, length=inv.LENGTH, mean_u=inv.MEAN_U, re=50,
    z_nodes=sig(inv.Z_NODES, 6), z_ctrl=sig(inv.Z_CTRL, 6),
    s_nodes=sig(np.tanh(inv.BETA * eta) / np.tanh(inv.BETA), 6),
    alpha_true=sig(alpha_true, 9), p_target=sig(p_target), u_true=sig(true.q[..., U], 4),
    grad_adjoint=sig(g0, 10), grad_fd=sig(fd, 10),
    nit=int(res.nit), nfev=int(res.nfev), wall_time=wall, message=str(res.message), evals=evals)
with open(os.path.join(ROOT, "page", "pipe.json"), "w") as fh:
    json.dump(data, fh, separators=(",", ":"))
print("done", res.nit, res.nfev, wall)
