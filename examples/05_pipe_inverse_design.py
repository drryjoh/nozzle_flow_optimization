"""First gradient-based shape optimization: inverse design of a duct wall (known answer).

1. Pick a "true" wall (a smooth contraction), solve the flow, and record the axis pressure p_target(z).
2. Start from a straight pipe and minimize

       J(α) = Σ_i (p_axis,i(α) - p_target,i)^2 Δz_i / Σ_i p_target,i^2 Δz_i

   with L-BFGS-B, using the discrete-adjoint gradient.
3. The optimizer must recover the true wall and drive J to ~0.

Wall parameterization: α holds the wall radii at K equally spaced control stations z_k (k = 1..K);
the inlet radius is fixed at 1 and the wall is piecewise linear between stations.

Non-dimensional set-up as in 01_pipe.py: length 6, inlet radius 1, Re_D = 50, mean inlet velocity 0.01.

Run:  python examples/05_pipe_inverse_design.py   ->  examples/output/inverse_design.png
"""

import time
from pathlib import Path

import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

import nozzle_opt  # noqa: F401   (importing the package switches JAX to float64)
from nozzle_opt.adjoint import adjoint_gradient
from nozzle_opt.boundary import BoundaryData
from nozzle_opt.cases import initial_state
from nozzle_opt.gas import P, FlowParams
from nozzle_opt.geometry import geometric_nodes
from nozzle_opt.jacobian import build_coloring
from nozzle_opt.mesh import make_mesh
from nozzle_opt.residual import residual, spectral_radius
from nozzle_opt.solver import solve_steady

# ---------------------------------------------------------------------------------------------------------
# Set-up (all non-dimensional: lengths in inlet radii, p = rho * T, velocities in units of sqrt(R_gas T_ref))
# ---------------------------------------------------------------------------------------------------------
LENGTH, NZ, NR, BETA = 6.0, 48, 16, 1.5         # duct length; axial and radial cell counts; wall clustering of the radial nodes
N_CTRL = 6                                      # K: number of design variables (wall radii)
MEAN_U = 0.01                                   # mean inlet velocity; sound speed is sqrt(1.4), so Mach is about 0.008
# Re_D = rho * MEAN_U * D / mu with rho = 1 and inlet diameter D = 2, so mu = MEAN_U * 2 / Re_D.
# The other FlowParams keep their defaults: gamma 1.4, Pr 0.71, constant viscosity, p_offset = 1 (p = 1 + p').
FLOW = FlowParams(mu_ref=MEAN_U * 2.0 / 50.0)   # Re_D = 50 at the inlet
# Sparsity pattern and seed directions for the exact Jacobian dR/dq. It depends only on the grid size (NZ, NR),
# not on the wall shape, so it is built once and reused for every design.
COLORING = build_coloring(NZ, NR)
Z_NODES = geometric_nodes(0.0, LENGTH, NZ)      # NZ + 1 axial node positions from 0 to LENGTH (fixed; α does not move them)
Z_CTRL = jnp.linspace(0.0, LENGTH, N_CTRL + 1)  # station 0 is the fixed inlet


def wall_radius(alpha):
    """Piecewise-linear wall through (z_0, 1), (z_1, α_1), ..., (z_K, α_K).

    Returns the wall radius at the NZ + 1 axial nodes. jnp.interp is linear in the values being interpolated,
    so this is differentiable in α. The wall has slope kinks at the control stations.
    """
    return jnp.interp(Z_NODES, Z_CTRL, jnp.concatenate([jnp.ones(1), alpha]))


def problem(alpha):
    """Mesh and boundary data for design α. Everything here is a differentiable function of α."""
    # Structured mesh: at each axial node the radial nodes run from the axis to the wall radius, clustered at the wall.
    mesh = make_mesh(Z_NODES, wall_radius(alpha), NR, BETA)
    r_face = mesh.face_center_i[0, :, 1]            # radial coordinate of the NR inlet-face centres
    # Inlet: fully developed (Poiseuille) profile u = 2 U_mean (1 - r^2) for inlet radius 1, no radial velocity,
    # T = 1. The inlet radius is fixed, so the inlet profile, and with it the mass flow, is the same for every α.
    # Outlet: gauge pressure p' = 0. Wall (no-slip, adiabatic) and axis (symmetry) are built into the residual.
    bc = BoundaryData(inlet_u=2.0 * MEAN_U * (1.0 - r_face ** 2), inlet_v=jnp.zeros(NR),
                      inlet_T=jnp.ones(NR), outlet_p=0.0)
    return mesh, bc


def residual_of(q, alpha):
    """Steady finite-volume residual R(q, α) of the compressible Navier-Stokes equations, same shape as q.

    q has shape (NZ, NR, 4) and holds (p', u, v, T) per cell. The flow solution satisfies R(q, α) = 0. The adjoint
    differentiates this function with respect to α at fixed q; that derivative passes through the mesh and the inlet data.
    """
    mesh, bc = problem(alpha)
    return residual(q, mesh, bc, FLOW)


def solve(alpha, q0=None):
    """Solve R(q, α) = 0 by Newton with pseudo-transient continuation, from q0 (cold start if q0 is None).

    Returns a SteadyResult: .q (the state), .lu (LU factors of the exact dR/dq at .q, reused by the adjoint),
    .history (residual norm per iteration) and .converged (residual reduced by 1e-11 relative to its starting value).
    """
    mesh, bc = problem(alpha)
    # Cold start: uniform p' = 0 and T = 1, with the inlet velocity profile copied to every axial station.
    q0 = initial_state(mesh, bc) if q0 is None else q0
    # The second lambda gives each cell's spectral radius, which sets its pseudo-time step.
    return solve_steady(lambda q: residual_of(q, alpha), q0, COLORING,
                        lambda q: spectral_radius(q, mesh, FLOW), FLOW)


DZ = Z_NODES[1:] - Z_NODES[:-1]                 # axial length of each of the NZ cell columns


def make_objective(p_target):
    """J(q, α) = Σ_i (p'_i - p_target,i)^2 Δz_i / Σ_i p_target,i^2 Δz_i, the squared relative L2 mismatch.

    p'_i = q[i, 0, P] is the gauge pressure in the cell next to the axis (radial index 0) of axial column i. It is a
    cell-centre value, so it sits half a cell off the axis, not exactly at r = 0.
    """
    norm = jnp.sum(p_target ** 2 * DZ)

    def objective(q, alpha):
        # α is unused: J depends on the design only through the flow state q (so ∂J/∂α = 0 in the adjoint formula).
        return jnp.sum((q[:, 0, P] - p_target) ** 2 * DZ) / norm
    return objective


def main():
    # Known answer: α*_k = 1 - 0.3 sin^2(π k / (2K)), k = 1..K, a smooth contraction from radius 1 down to 0.7 at the outlet.
    alpha_true = jnp.asarray(1.0 - 0.3 * np.sin(0.5 * np.pi * np.arange(1, N_CTRL + 1) / N_CTRL) ** 2)
    alpha_init = jnp.ones(N_CTRL)                           # starting design: straight pipe

    # The target is produced by the same solver on the same mesh, so J = 0 is reachable exactly (no model or mesh error).
    true = solve(alpha_true)
    assert true.converged
    p_target = jnp.asarray(true.q[:, 0, P])
    objective = make_objective(p_target)

    state = {"q": None, "n": 0}     # last converged flow state (the next warm start) and the number of evaluations
    history = []                    # per evaluation: (J, max |α - α_true|, Newton iterations)

    def value_and_grad(a):
        """One evaluation for the optimizer: flow solve, then adjoint. Returns (J, dJ/dα)."""
        a = jnp.asarray(a)
        out = solve(a, state["q"])                      # warm start from the previous design
        if not out.converged:
            out = solve(a)                              # fall back to a cold start
        # If the cold start fails too, this stops the whole run; the optimizer gets no chance to try a shorter step.
        assert out.converged, "Newton failed"
        state["q"], state["n"] = out.q, state["n"] + 1
        # Discrete adjoint: solve (dR/dq)^T λ = -(∂J/∂q)^T with the transposed LU factors, then
        # dJ/dα = ∂J/∂α + λ^T ∂R/∂α by one reverse-mode pass through residual_of. The cost is one linear solve,
        # whatever the number of design variables.
        J, dJ = adjoint_gradient(objective, residual_of, jnp.asarray(out.q), a, out.lu)
        history.append((J, float(jnp.max(jnp.abs(a - alpha_true))), len(out.history) - 1))
        print(f"  eval {state['n']:3d}  J = {J:.3e}  max|α-α*| = {history[-1][1]:.2e}  newton its = {history[-1][2]}")
        return J, np.asarray(dJ, dtype=np.float64)

    # --- gradient check at the starting design (all components, central differences) ---
    J0, g0 = value_and_grad(alpha_init)
    q_init = state["q"].copy()                              # flow in the straight pipe, kept for the figure
    # Finite differences: perturb one radius at a time by ±h and re-solve the flow from a cold start each time
    # (2K = 12 solves). This is independent of the adjoint and of the LU factors.
    h, fd = 1e-5, []
    for k in range(N_CTRL):
        e = jnp.zeros(N_CTRL).at[k].set(h)                  # h in component k, zero elsewhere
        Jp = float(objective(jnp.asarray(solve(alpha_init + e).q), alpha_init + e))
        Jm = float(objective(jnp.asarray(solve(alpha_init - e).q), alpha_init - e))
        fd.append((Jp - Jm) / (2 * h))
    fd = np.array(fd)
    print("\ngradient check at the straight pipe")
    print("  adjoint:", np.array2string(g0, precision=8))
    print("  FD     :", np.array2string(fd, precision=8))
    print(f"  max rel. diff = {np.max(np.abs(g0 / fd - 1)):.1e}\n")

    # --- optimization ---
    # L-BFGS-B minimizes J using value_and_grad for both the value and the gradient (jac=True). Each radius is boxed
    # to [0.4, 1.6]; there is no other constraint (no smoothness or monotonicity). ftol and gtol are set very tight
    # so the run continues until J is at round-off level. state["q"] still holds the straight-pipe flow from the
    # gradient check, so the first evaluation warm-starts from the exact solution.
    history.clear()
    state["n"] = 0
    t0 = time.time()
    res = minimize(value_and_grad, np.asarray(alpha_init), jac=True, method="L-BFGS-B",
                   bounds=[(0.4, 1.6)] * N_CTRL, options={"maxiter": 100, "ftol": 1e-16, "gtol": 1e-12})
    wall_time = time.time() - t0
    # res.nit counts accepted iterations; res.nfev counts every call of value_and_grad, including line-search trials.
    print(f"\n{res.message}")
    print(f"iterations {res.nit}, flow+adjoint solves {res.nfev}, {wall_time:.0f} s")
    print(f"J: {J0:.3e} -> {res.fun:.3e}")
    print("α true :", np.array2string(np.asarray(alpha_true), precision=6))
    print("α found:", np.array2string(res.x, precision=6))
    print(f"max |α - α_true| = {np.max(np.abs(res.x - np.asarray(alpha_true))):.2e}")

    # --- figure: wall shape, axis pressure, convergence ---
    zc = 0.5 * np.asarray(Z_NODES[1:] + Z_NODES[:-1])       # axial cell centres
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    ax[0].plot(Z_NODES, wall_radius(alpha_init), "--", color="gray", label="start (straight pipe)")
    ax[0].plot(Z_NODES, wall_radius(alpha_true), "k-", lw=3, label="true wall")
    ax[0].plot(Z_NODES, wall_radius(jnp.asarray(res.x)), "o", color="C3", ms=3, label="recovered")
    ax[0].set_ylim(0, 1.1)
    ax[0].set_xlabel("z")
    ax[0].set_ylabel("wall radius")
    ax[0].set_title("Wall shape")
    ax[0].legend()

    ax[1].plot(zc, q_init[:, 0, P], "--", color="gray", label="start")
    ax[1].plot(zc, p_target, "k-", lw=3, label="target")
    # state["q"] is the flow of the last evaluation, which is not necessarily the returned optimum res.x.
    ax[1].plot(zc, state["q"][:, 0, P], "o", color="C3", ms=3, label="optimized")
    ax[1].set_xlabel("z")
    ax[1].set_ylabel("axis gauge pressure p'")
    ax[1].set_title("Axis pressure")
    ax[1].legend()

    # One point per evaluation (including line-search trials), in the order the optimizer made them.
    Js = np.array([h_[0] for h_ in history])
    err = np.array([h_[1] for h_ in history])
    ax[2].semilogy(Js, "o-", label="J (pressure mismatch)")
    ax[2].semilogy(err, "s-", label="max |α - α_true|")
    ax[2].set_xlabel("flow + adjoint solve")
    ax[2].set_title("L-BFGS-B convergence")
    ax[2].grid(True, which="both", alpha=0.3)
    ax[2].legend()
    fig.tight_layout()

    outdir = Path(__file__).parent / "output"
    outdir.mkdir(exist_ok=True)
    fig.savefig(outdir / "inverse_design.png", dpi=150)
    print(f"wrote {outdir / 'inverse_design.png'}")


if __name__ == "__main__":
    main()
