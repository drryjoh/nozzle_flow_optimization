"""Gradient-based shape optimization of the virtual-impactor nozzle of Li et al. (2025), from the paper's best design.

Problem
-------
    maximize    Score(L_in, θ, β)
    subject to  R(q, x) = 0                      steady compressible flow at 1.2 standard L/min in, 68 kPa out
                1 mm ≤ L_in ≤ 20 mm,   θ_min ≤ θ ≤ 58°,   −1 ≤ β ≤ 1

* Score: the paper's focusing Score, 10 × the average over log(d_p) of P(d_p), for 20 particle diameters from
  100 nm to 10 µm. P(d_p) = (2 r_f / d_in)^2 is the fraction of the inlet area from which particles of diameter
  d_p leave inside the focus radius without touching the wall (particles.score_paper).
* Design: the paper's three-parameter family. The converging wall is a circular arc through the inlet corner,
  a mid-length point and the throat corner (nozzle.arc_wall). L_in is the converging length and θ the inlet
  half-angle. β sets the curvature and replaces the paper's mid-length diameter d_c: β = 0 is a straight cone,
  β > 0 is concave. The throat (0.356 mm diameter, 2 mm long) is fixed.
* Start: Case 10, the paper's best nozzle (straight cone, L_in = 5 mm, θ = 20°).

Method
------
L-BFGS-B on the scaled variables y = [β, L_in / 5 mm, θ / 20°]. Every evaluation is one flow solve (Newton, warm
started from the previous design) and one adjoint solve, which gives the exact gradient of the Score with respect to
all three variables (optimize.Problem.value_and_grad). The optimizer runs in short rounds with move limits
(optimize.minimize_with_move_limits).

Run
---
    python examples/06_nozzle_gradient.py                    # θ ≥ 20°, the paper's range (about 20 minutes)
    python examples/06_nozzle_gradient.py --theta-min 5      # also allow shallower inlets

Output, with TAG = theta20 or theta5, in --data (default studies/results):
    family_gradient_TAG.json               one record per evaluation: design, Score, gradient, P(d_p), flow diagnostics
    family_gradient_TAG_states.npy         flow state of every evaluation       (not committed to git)
    family_gradient_TAG_best_design.npy    best y;  family_gradient_TAG_best_state.npy: its flow state
    examples/output/nozzle_gradient_TAG.png
"""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import nozzle_opt  # noqa: F401   (switches JAX to float64)
from nozzle_opt.nozzle import R_N, NozzleSetup, Solver, axial_nodes, mid_diameter_ratio, wall_radius
from nozzle_opt.optimize import ARC_SCALE, Y_CASE10, Problem, arc_bounds, case10_flow, minimize_with_move_limits
from nozzle_opt.particles import log_spaced_diameters, score_hard, score_paper

ROOT = Path(__file__).resolve().parent.parent
MOVE = np.array([0.3, 0.3, 0.15])       # largest change of [β, L_in / 5 mm, θ / 20°] within one round
MAX_ROUNDS = 15


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--theta-min", type=float, default=20.0, help="lower bound on the inlet half-angle [deg]")
    parser.add_argument("--data", default=str(ROOT / "studies" / "results"), help="directory for inputs and outputs")
    args = parser.parse_args()
    data = Path(args.data)
    tag = f"theta{args.theta_min:g}"

    # ---- flow solver and particle sizes -----------------------------------------------------------------
    setup = NozzleSetup()                       # working mesh, 160 x 28 cells
    solver = Solver(setup)
    diameters = log_spaced_diameters(20)        # 100 nm to 10 µm

    # ---- objective ---------------------------------------------------------------------------------------
    # q is the flow state and x = y * ARC_SCALE = [β, L_in / R_n, θ] the design. Problem minimizes, so return −Score.
    def objective(q, x):
        return -score_paper(q, x, setup, diameters)[0]

    # Extra numbers stored with every evaluation. score_count is the Score obtained by counting 64 particles per
    # size; it is an independent check on the differentiable Score.
    paper_score = jax.jit(lambda q, x: score_paper(q, x, setup, diameters))
    count_score = jax.jit(lambda q, x: score_hard(q, x, setup, diameters, 64))

    def describe(q, x):
        score, P = paper_score(q, x)
        return dict(score=float(score), score_count=float(count_score(q, x)[0]), P=np.asarray(P).tolist(),
                    kappa=float(mid_diameter_ratio(x)))

    problem = Problem(objective, solver, scale=ARC_SCALE)
    problem.cold_fallback = False               # a design whose warm-started solve fails is rejected, not re-solved cold

    def on_eval(record, states):                # print and save after every successful evaluation
        y = record["y"]
        print(f"eval {len(problem.log):3d}  round {record['round']:2d}  Score = {record['score']:.4f}  "
              f"(count {record['score_count']:.3f})  β = {y[0]:.3f}  κ = {record['kappa']:.3f}  "
              f"L_in = {y[1] * 5:.2f} mm  θ = {y[2] * 20:.2f}°  gradient = {np.round(record['grad'], 3)}  "
              f"{record['seconds']:.0f} s", flush=True)
        json.dump(problem.log, open(data / f"family_gradient_{tag}.json", "w"))
        np.save(data / f"family_gradient_{tag}_states.npy", np.array(states))

    # ---- optimize ----------------------------------------------------------------------------------------
    q_case10 = case10_flow(solver, data / "case10_state.npy")
    lower, upper = arc_bounds(args.theta_min)
    y_best, q_best, J_best, _ = minimize_with_move_limits(problem, Y_CASE10, q_case10, lower, upper, MOVE, MAX_ROUNDS,
                                                          extra=describe, on_eval=on_eval)
    np.save(data / f"family_gradient_{tag}_best_design.npy", y_best)
    np.save(data / f"family_gradient_{tag}_best_state.npy", q_best)

    first = problem.log[0]
    best = min(problem.log, key=lambda r: r["J"])
    print(f"\nScore {first['score']:.3f} (Case 10) -> {best['score']:.3f} after {len(problem.log)} evaluations")
    print(f"optimum: L_in = {y_best[1] * 5:.2f} mm, θ = {y_best[2] * 20:.2f}°, β = {y_best[0]:.3f} (κ = {best['kappa']:.3f})")

    # ---- figure: wall shape, focused fraction, convergence -------------------------------------------------
    mm = R_N * 1e3                              # throat radii -> mm
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for y, style, label in ((Y_CASE10, "k--", "Case 10"), (y_best, "C3-", "optimized")):
        x = jnp.asarray(y * ARC_SCALE)
        z = axial_nodes(x, setup)
        ax[0].plot((np.asarray(z) - float(x[1])) * mm, np.asarray(wall_radius(z, x)) * mm, style, label=label)
    ax[0].set_xlabel("z, from the throat entrance [mm]")
    ax[0].set_ylabel("wall radius [mm]")
    ax[0].set_title("Wall shape")
    ax[0].legend()

    d_um = np.asarray(diameters) * 1e6
    ax[1].semilogx(d_um, first["P"], "k--o", ms=3, label=f"Case 10 (Score {first['score']:.2f})")
    ax[1].semilogx(d_um, best["P"], "C3-o", ms=3, label=f"optimized (Score {best['score']:.2f})")
    ax[1].set_xlabel("particle diameter [µm]")
    ax[1].set_ylabel("focused fraction P")
    ax[1].set_title("Focusing by particle size")
    ax[1].legend()

    scores = np.array([r["score"] for r in problem.log])
    ax[2].plot(scores, ".", color="gray", label="every evaluation")
    ax[2].plot(np.maximum.accumulate(scores), "C3-", label="best so far")
    ax[2].set_xlabel("evaluation (flow + adjoint solve)")
    ax[2].set_ylabel("Score")
    ax[2].set_title("Convergence")
    ax[2].legend()
    fig.tight_layout()

    outdir = Path(__file__).parent / "output"
    outdir.mkdir(exist_ok=True)
    fig.savefig(outdir / f"nozzle_gradient_{tag}.png", dpi=150)
    print(f"wrote {outdir / f'nozzle_gradient_{tag}.png'}")


if __name__ == "__main__":
    main()
