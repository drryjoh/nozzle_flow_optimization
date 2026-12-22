"""Checks for the particle-focusing optimization: the arc wall family, the Score, and the adjoint gradient of the
Score with respect to the three design variables."""

import jax.numpy as jnp
import numpy as np
import pytest

import nozzle_opt  # noqa: F401
from nozzle_opt.nozzle import NozzleSetup, Solver, mid_diameter_ratio, wall_radius
from nozzle_opt.optimize import ARC_SCALE, Y_CASE10, Problem
from nozzle_opt.particles import log_spaced_diameters, score_hard, score_paper, score_smooth

COARSE = NozzleSetup(n_conv=24, n_throat=14, nr=12)
DIAMETERS = log_spaced_diameters(4)             # 100 nm to 10 µm
X_CASE10 = jnp.asarray(Y_CASE10) * ARC_SCALE    # [β, L_in / R_n, θ]


def test_arc_wall_passes_through_its_three_points():
    """The arc starts at R_in = 1 + L_in tan θ, ends at the throat radius 1, and β = 0 is the straight cone."""
    L, theta = float(X_CASE10[1]), float(X_CASE10[2])
    R_in = 1.0 + L * np.tan(theta)
    z = jnp.linspace(0.0, L, 9)
    np.testing.assert_allclose(wall_radius(z, X_CASE10), R_in + (1.0 - R_in) * z / L, rtol=1e-12)
    assert float(mid_diameter_ratio(X_CASE10)) == pytest.approx(0.5, abs=1e-12)
    for beta in (-0.4, 0.4):
        x = X_CASE10.at[0].set(beta)
        assert float(wall_radius(jnp.zeros(()), x)) == pytest.approx(R_in, rel=1e-12)
        assert float(wall_radius(jnp.asarray(L), x)) == pytest.approx(1.0, rel=1e-12)


@pytest.fixture(scope="module")
def coarse_case10():
    solver = Solver(COARSE)
    q, lu, history, converged = solver.solve_cold(X_CASE10)
    assert converged
    return solver, q


def test_scores_agree_and_are_bounded(coarse_case10):
    """The differentiable Score and the particle-counting Score measure the same thing; both lie in [0, 10]."""
    _, q = coarse_case10
    paper, P = score_paper(jnp.asarray(q), X_CASE10, COARSE, DIAMETERS)
    count, _ = score_hard(jnp.asarray(q), X_CASE10, COARSE, DIAMETERS, n_seeds=256)
    assert 0.0 < float(paper) < 10.0
    assert np.all((np.asarray(P) >= 0.0) & (np.asarray(P) <= 1.0))
    assert float(paper) == pytest.approx(float(count), abs=0.15)


def test_score_gradient_matches_finite_differences(coarse_case10):
    """dJ/dy from the discrete adjoint (flow + particle tracker) vs central differences with re-solved flows.

    J is the smoothed Score, which has no jumps. The tracker samples the flow by bilinear interpolation, so J has
    small kinks where a particle path crosses a cell boundary; finite differences average over them. On this coarse
    mesh the two agree to 0.5% (L_in) and 0.01% (β, θ); on a 114 x 20 mesh all three agree to about 0.01%."""
    solver, q = coarse_case10
    problem = Problem(lambda q, x: -score_smooth(q, x, COARSE, DIAMETERS, n_seeds=32)[0], solver, scale=ARC_SCALE)
    problem.q = q
    y0 = np.array([0.05, 1.0, 1.1])             # slightly curved, θ = 22°
    J0, grad = problem.value_and_grad(y0)
    q0, h = problem.q, 1e-4
    for k in range(3):
        J = []
        for sign in (1.0, -1.0):
            y = y0.copy()
            y[k] += sign * h
            problem.q = q0
            J.append(problem.value_and_grad(y)[0])
        assert grad[k] == pytest.approx((J[0] - J[1]) / (2 * h), rel=1e-2)
