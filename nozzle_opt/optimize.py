"""Adjoint-gradient evaluation of an objective J(q, x) on the nozzle, for use with scipy optimizers.

The optimizer works in scaled variables y (all of order one):

    y[:N_SHAPE] = α_k,      y[-2] = L_in / L_in(Case 10),      y[-1] = θ / θ(Case 10)

so y = [0, ..., 0, 1, 1] is Case 10. For the three-parameter arc family, pass Problem a scale of
[1, L_REF, THETA_REF]; then y = [β, L_in / 5 mm, θ / 20°].

Objectives are MINIMIZED. To maximize a Score, pass its negative.
"""

import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from .nozzle import N_SHAPE, R_N, NozzleSetup, Solver, diagnostics

L_REF = 5e-3 / R_N              # Case 10 converging length, 5 mm, in throat radii
THETA_REF = np.pi / 9           # Case 10 half-angle, 20°
SCALE = np.concatenate([np.ones(N_SHAPE), [L_REF, THETA_REF]])      # x = y * SCALE for the free-form family

# Ranges for the free-form family, in y: α in [-2, 2], L_in in [1, 20] mm, θ in [10°, 50°]. These are choices made
# for this study, not the paper's. The arc-family studies define their own bounds.
BOUNDS = [(-2.0, 2.0)] * N_SHAPE + [(1e-3 / R_N / L_REF, 20e-3 / R_N / L_REF),
                                    (np.deg2rad(10) / THETA_REF, np.deg2rad(50) / THETA_REF)]


def to_x(y):
    """Scaled optimizer variables y -> solver design vector x (free-form family)."""
    return jnp.asarray(y) * SCALE


class Problem:
    """Flow solve (warm-started) + discrete adjoint for one objective J(q, x).

    objective : (q, x) -> scalar, written in JAX; it may depend on x directly as well as through q
    solver    : nozzle.Solver for the chosen mesh
    scale     : x = y * scale (default: the free-form SCALE)

    Attributes the caller may read or set:
    q             last converged flow state, used as the next warm start. It follows the latest successful
                  evaluation, good or bad, so a caller that wants to restart from its best design must reset it.
    log           one dict per successful evaluation: y, J, gradient, Newton iterations, seconds, flow diagnostics
    cold_fallback if False, a design whose warm start fails is reported as failed at once (no cold start)
    """

    def __init__(self, objective, solver: Solver, scale=None):
        self.solver, self.setup = solver, solver.setup
        self.scale = SCALE if scale is None else np.asarray(scale)
        self.grad_fn = jax.jit(jax.value_and_grad(objective, argnums=(0, 1)))      # J, ∂J/∂q and ∂J/∂x in one reverse pass
        res = solver.res
        # λ^T ∂R/∂x at full mass flow: one reverse-mode product through the mesh and the boundary conditions.
        self.vjp_x = jax.jit(lambda q, x, lam: jax.vjp(lambda xx: res(q, xx, 1.0), x)[1](lam)[0])
        self.q = None
        self.log = []
        self.cold_fallback = True

    def flow(self, x):
        """Converged state and LU for design x: warm start first, cold continuation as fallback."""
        if self.q is not None:
            # Warm start from the last state: first as nearly pure Newton (large CFL), then more cautiously.
            for cfl0 in (1e6, 1e3, 50.0):
                q, lu, hist, ok = self.solver.solve(x, self.q, 1.0, cfl0=cfl0, max_iter=60)
                if ok:
                    return q, lu, len(hist) - 1
            if not self.cold_fallback:          # cheap rejection: let the line search shorten the step
                return None, None, 0
        q, lu, hist, ok = self.solver.solve_cold(x)
        return (q, lu, len(hist) - 1) if ok else (None, None, 0)

    def value_and_grad(self, y, extra=None):
        """J and dJ/dy. Returns (inf-like, 0) if the flow solve fails, so a line search backs off.

        "inf-like" is J = 1e3 with a zero gradient. L-BFGS-B can read a zero gradient as convergence, so callers
        should treat J >= 1e2 as a failed evaluation and not accept it as a result. A failed evaluation is not logged.
        extra, if given, is a function (q, x) -> dict whose entries are added to this evaluation's log record."""
        t0 = time.time()
        x = jnp.asarray(y) * self.scale
        q, lu, its = self.flow(x)
        if q is None:
            print("  flow solve FAILED for this design", flush=True)
            return 1e3, np.zeros(len(y))
        self.q = q
        qj = jnp.asarray(q)
        J, (dJdq, dJdx) = self.grad_fn(qj, x)
        # Adjoint solve (dR/dq)^T λ = -(∂J/∂q)^T, reusing the LU factors of the converged Newton Jacobian.
        lam = lu.solve(-np.asarray(dJdq).ravel(), trans="T").reshape(q.shape)
        # dJ/dx = ∂J/∂x + λ^T ∂R/∂x, then the chain rule to the scaled variables: dJ/dy = dJ/dx * scale.
        g = (np.asarray(dJdx) + np.asarray(self.vjp_x(qj, x, jnp.asarray(lam)))) * self.scale
        rec = dict(y=np.array(y, dtype=float).tolist(), J=float(J), grad=g.tolist(), newton=its,
                   seconds=time.time() - t0, **diagnostics(q, x, self.setup))
        if extra is not None:
            rec.update(extra(qj, x))
        self.log.append(rec)
        return float(J), g


# ---------------------------------------------------------------------------------------------------------
# Helpers shared by the nozzle optimization examples (examples/06_nozzle_gradient.py, 07_nozzle_bo_gradient.py)
# ---------------------------------------------------------------------------------------------------------

ARC_SCALE = np.array([1.0, L_REF, THETA_REF])       # x = y * ARC_SCALE for the paper's family, y = [β, L_in / 5 mm, θ / 20°]
Y_CASE10 = np.array([0.0, 1.0, 1.0])                # Case 10 in those variables: straight cone, 5 mm, 20°
FAILED = 1e2                                        # Problem.value_and_grad returns J = 1e3 when the flow solve fails


def arc_bounds(theta_min_deg=20.0, theta_max_deg=58.0):
    """Lower and upper bounds on y = [β, L_in / 5 mm, θ / 20°]: −1 ≤ β ≤ 1, 1 mm ≤ L_in ≤ 20 mm, θ_min ≤ θ ≤ θ_max.

    The paper's grid has θ from 20° to 80°. 58° is the upper limit here because the wall angle along the arc is kept
    at or below 60° (nozzle.WALL_ANGLE_MAX)."""
    lower = np.array([-1.0, 1e-3 / R_N / L_REF, np.deg2rad(theta_min_deg) / THETA_REF])
    upper = np.array([1.0, 20e-3 / R_N / L_REF, np.deg2rad(theta_max_deg) / THETA_REF])
    return lower, upper


def case10_flow(solver: Solver, cache_file):
    """Flow state of Case 10 on the solver's mesh. Loaded from cache_file if it exists; otherwise solved from a cold
    start (a few minutes) and saved there. Every optimization starts from this state."""
    try:
        return np.load(cache_file)
    except FileNotFoundError:
        print("solving the Case 10 flow from a cold start ...", flush=True)
        q, lu, history, ok = solver.solve_cold(jnp.asarray(Y_CASE10 * ARC_SCALE), verbose=True)
        assert ok, "cold start failed"
        np.save(cache_file, q)
        return q


def minimize_with_move_limits(problem: Problem, y0, q0, lower, upper, move, max_rounds, extra=None, on_eval=None):
    """Minimize problem's objective from design y0 (flow state q0) with L-BFGS-B, in rounds with move limits.

    Each round runs at most 6 L-BFGS-B iterations inside the box  best ± move  (clipped to [lower, upper]) and then
    restarts from the best design found so far. The move limits keep each step small enough for the warm-started flow
    solve; restarting discards the quasi-Newton history, which goes stale on a rough objective. The loop stops after
    max_rounds, or when two rounds in a row improve the objective by less than 2e-3.

    A design whose flow solve fails is reported to L-BFGS-B as a very large J, so its line search shortens the step.

    extra    optional (q, x) -> dict, added to each evaluation's record in problem.log
    on_eval  optional callback(record, states) after each successful evaluation; states is the list of flow states
             of all successful evaluations so far

    Returns (best y, its flow state, its J, the flow states of all successful evaluations).
    """
    best = dict(J=np.inf)
    states = []
    round_number = 0
    problem.q = q0

    def f(y):
        J, grad = problem.value_and_grad(y, extra)
        if J < FAILED:
            record = problem.log[-1]
            record["round"] = round_number
            record["best"] = bool(J < best["J"])
            states.append(problem.q.copy())
            if J < best["J"]:
                best.update(J=J, y=np.array(y), q=problem.q.copy())
            if on_eval is not None:
                on_eval(record, states)
        else:
            problem.q = best["q"].copy()            # failed design: go back to the best state for the next warm start
        return J, grad

    y = np.array(y0, dtype=float)
    f(y)
    assert np.isfinite(best["J"]), "the starting design could not be evaluated"
    stalled = 0
    for round_number in range(1, max_rounds + 1):
        J_before = best["J"]
        box = [(max(lo, v - m), min(hi, v + m)) for lo, hi, v, m in zip(lower, upper, y, move)]
        result = minimize(f, y, jac=True, method="L-BFGS-B", bounds=box, options=dict(maxiter=6, ftol=1e-10, gtol=1e-8))
        y = best["y"]
        problem.q = best["q"].copy()
        print(f"  round {round_number}: J {J_before:.4f} -> {best['J']:.4f}  ({result.message})", flush=True)
        stalled = stalled + 1 if J_before - best["J"] < 2e-3 else 0
        if stalled >= 2:
            break
    return y, best["q"], best["J"], states
