"""Bayesian optimization followed by gradient-based polishing, for the virtual-impactor nozzle of Li et al. (2025).

Same problem as 06_nozzle_gradient.py (maximize the paper's Score over the paper's three-parameter family
[β, L_in, θ]; see that file for the definition). The difference is the search strategy:

1. Global search (Bayesian optimization). A Gaussian-process model of Score(y) is fitted to all designs evaluated so
   far, and the next design is the one with the largest expected improvement. This uses Scores only, no gradients,
   and covers the whole box, which a gradient search started at Case 10 does not.
2. Local polish (gradient). L-BFGS-B with adjoint gradients from the three best BO designs that are well separated
   from each other, exactly as in 06_nozzle_gradient.py.

A design far from any solved one cannot be reached by one warm-started flow solve, so every new design is reached by
walking the flow solution there in small steps from the nearest design already solved (`reach` below).

Run
---
    python examples/07_nozzle_bo_gradient.py                                  # θ ≥ 20°, the paper's range (about 1 hour)
    python examples/07_nozzle_bo_gradient.py --theta-min 5 --n-init 12 --resume-from theta20
                                               # widen the box to θ ≥ 5°, starting from the θ ≥ 20° search above
Needs scikit-learn in addition to the package's dependencies.

Output, with TAG = theta20 or theta5, in --data (default studies/results):
    family_bo_TAG_search.json      every search evaluation: design, Score, P(d_p), flow diagnostics
    family_bo_TAG_polish.json      the gradient polish: one entry per start, with its evaluations
    family_bo_TAG_*.npy            flow states (not committed to git); the archive files are what --resume-from reads
    examples/output/nozzle_bo_gradient_TAG.png
"""

import argparse
import json
import time
import warnings
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm, qmc
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

import nozzle_opt  # noqa: F401   (switches JAX to float64)
from nozzle_opt.nozzle import NozzleSetup, Solver, diagnostics, mid_diameter_ratio
from nozzle_opt.optimize import ARC_SCALE, Y_CASE10, Problem, arc_bounds, case10_flow, minimize_with_move_limits
from nozzle_opt.particles import log_spaced_diameters, score_hard, score_paper

warnings.filterwarnings("ignore")           # scikit-learn warns when a kernel length scale reaches its bound

ROOT = Path(__file__).resolve().parent.parent
N_STARTS = 3                                # gradient polishes, from the best mutually distant BO designs
MIN_SEPARATION = 0.15                       # distance between polish starts, in the unit box
MOVE = np.array([0.15, 0.15, 0.08])         # move limits of the polish, in [β, L_in / 5 mm, θ / 20°]
MAX_ROUNDS = 6
EI_MARGIN = 0.01                            # expected improvement is measured against best Score + this margin


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--theta-min", type=float, default=20.0, help="lower bound on the inlet half-angle [deg]")
    parser.add_argument("--n-init", type=int, default=16, help="space-filling designs before the BO loop")
    parser.add_argument("--n-bo", type=int, default=40, help="Bayesian-optimization iterations")
    parser.add_argument("--resume-from", default=None, metavar="TAG",
                        help="start from the evaluations of an earlier search (e.g. theta20) and put the new "
                             "space-filling designs only below 20°")
    parser.add_argument("--data", default=str(ROOT / "studies" / "results"), help="directory for inputs and outputs")
    args = parser.parse_args()
    data = Path(args.data)
    tag = f"theta{args.theta_min:g}"

    setup = NozzleSetup()                       # working mesh, 160 x 28 cells
    solver = Solver(setup)
    diameters = log_spaced_diameters(20)        # 100 nm to 10 µm
    paper_score = jax.jit(lambda q, x: score_paper(q, x, setup, diameters))
    count_score = jax.jit(lambda q, x: score_hard(q, x, setup, diameters, 64))

    # Designs are y = [β, L_in / 5 mm, θ / 20°]. The search works in the unit box u = (y − lower) / (upper − lower).
    lower, upper = arc_bounds(args.theta_min)
    unit = lambda y: (np.asarray(y) - lower) / (upper - lower)

    solved_y, solved_q = [], []                 # every design solved so far and its flow state (for warm starts)
    log = []                                    # one record per search evaluation

    # ---- flow at a new design, by continuation from the nearest solved one ---------------------------------
    def warm_solve(x, q0):
        for cfl0 in (1e6, 1e3, 50.0):           # nearly pure Newton first, then more cautious
            q, lu, history, ok = solver.solve(jnp.asarray(x), q0, 1.0, cfl0=cfl0, max_iter=60)
            if ok:
                return q
        return None

    def reach(y):
        """Flow state at design y, or None. Walks along the straight line from the nearest solved design in steps
        of 0.08 in the unit box; a step that fails to converge is halved, up to five times in total."""
        y = np.asarray(y, float)
        nearest = int(np.argmin([np.linalg.norm(unit(y) - unit(a)) for a in solved_y]))
        y_from, q = solved_y[nearest], solved_q[nearest]
        t, dt, failures = 0.0, min(1.0, 0.08 / max(np.linalg.norm(unit(y) - unit(y_from)), 1e-12)), 0
        while t < 1.0 - 1e-12:
            t_next = min(1.0, t + dt)
            q_next = warm_solve((y_from + t_next * (y - y_from)) * ARC_SCALE, q)
            if q_next is None:
                dt *= 0.5
                failures += 1
                if failures > 5:
                    return None
            else:
                q, t = q_next, t_next
        return q

    def record_of(y, q, label, seconds):
        """Score and diagnostics of a solved design; also adds it to the archive of solved designs."""
        x = jnp.asarray(np.asarray(y) * ARC_SCALE)
        score, P = paper_score(jnp.asarray(q), x)
        count, _ = count_score(jnp.asarray(q), x)
        solved_y.append(np.asarray(y, float))
        solved_q.append(q)
        return dict(tag=label, y=list(map(float, y)), ok=True, score=float(score), score_count=float(count),
                    P=np.asarray(P).tolist(), kappa=float(mid_diameter_ratio(x)), seconds=seconds, **diagnostics(q, x, setup))

    def evaluate(y, label):
        t0 = time.time()
        q = reach(y)
        if q is None:
            print(f"{label}: FAILED at y = {np.round(y, 3)}", flush=True)
            return dict(tag=label, y=list(map(float, y)), ok=False, seconds=time.time() - t0)
        rec = record_of(y, q, label, time.time() - t0)
        print(f"{label}: Score = {rec['score']:.3f}  β = {y[0]:.3f}  κ = {rec['kappa']:.3f}  L_in = {y[1] * 5:.2f} mm  "
              f"θ = {y[2] * 20:.1f}°  {rec['seconds']:.0f} s", flush=True)
        return rec

    def save_search():
        json.dump(log, open(data / f"family_bo_{tag}_search.json", "w"))

    # ---- 1. starting designs ---------------------------------------------------------------------------------
    if args.resume_from:
        # Reuse an earlier search: its flow states for warm starts and its Scores for the Gaussian process.
        previous = [r for r in json.load(open(data / f"family_bo_{args.resume_from}_search.json")) if r["ok"]]
        archive_y = np.load(data / f"family_bo_{args.resume_from}_archive_designs.npy")
        archive_q = np.load(data / f"family_bo_{args.resume_from}_archive_states.npy")
        for r in previous:
            k = int(np.argmin(np.abs(archive_y - np.array(r["y"])).max(axis=1)))
            assert np.abs(archive_y[k] - np.array(r["y"])).max() < 1e-9
            solved_y.append(archive_y[k])
            solved_q.append(archive_q[k])
            log.append(dict(r, tag="prev"))
        print("reused", len(log), "earlier designs", flush=True)
        # New space-filling designs only in the newly opened region θ < 20° (y[2] < 1).
        sobol_seed, init_upper = 2, np.array([upper[0], upper[1], 1.0])
    else:
        # Case 10 and three steeper straight cones (θ = 30°, 40°, 50°). The cone states are read from the sweep
        # (studies/sweep_family.py) if it has been run; otherwise they are reached by continuation from Case 10.
        log.append(record_of(Y_CASE10, case10_flow(solver, data / "case10_state.npy"), "known", 0.0))
        for theta in (30, 40, 50):
            y = np.array([0.0, 1.0, theta / 20.0])
            cone_file = data / f"family_sweep_cone_theta{theta}_state.npy"
            log.append(record_of(y, np.load(cone_file), "known", 0.0) if cone_file.exists() else evaluate(y, "known"))
        for r in log:
            print("known", np.round(r["y"], 3), round(r["score"], 3), flush=True)
        sobol_seed, init_upper = 1, upper

    # ---- 2. space-filling designs (Sobol sequence), nearest first so each is reached from a close neighbour ---
    todo = list(lower + qmc.Sobol(3, seed=sobol_seed).random(args.n_init) * (init_upper - lower))
    while todo:
        k = int(np.argmin([min(np.linalg.norm(unit(p) - unit(a)) for a in solved_y) for p in todo]))
        log.append(evaluate(todo.pop(k), "init"))
        save_search()

    # ---- 3. Bayesian optimization ------------------------------------------------------------------------------
    rng = np.random.default_rng(0)
    for it in range(args.n_bo):
        good = [r for r in log if r["ok"]]
        bad = [r for r in log if not r["ok"]]
        # Training data in the unit box. A design whose flow could not be solved gets the worst Score seen so far,
        # which steers the search away from it.
        X = np.array([unit(r["y"]) for r in good] + [unit(r["y"]) for r in bad])
        Y = np.array([r["score"] for r in good] + [min(r["score"] for r in good)] * len(bad))
        # Gaussian process: Matern 5/2 kernel with one length scale per variable, plus a noise term because the
        # Score is slightly rough.
        kernel = ConstantKernel(1.0) * Matern([0.3, 0.3, 0.3], (0.03, 3.0), nu=2.5) + WhiteKernel(1e-3, (1e-5, 1e-1))
        gp = GaussianProcessRegressor(kernel, normalize_y=True, n_restarts_optimizer=4, random_state=it).fit(X, Y)
        # Candidates: 20000 uniform in the box plus 6000 clustered around the best design so far.
        best_score, best_u = Y.max(), X[int(np.argmax(Y))]
        candidates = np.vstack([rng.random((20000, 3)), np.clip(best_u + 0.08 * rng.standard_normal((6000, 3)), 0, 1)])
        # Expected improvement  EI = (μ − f*) Φ(z) + σ φ(z),  z = (μ − f*) / σ,  f* = best Score + margin.
        mu, sigma = gp.predict(candidates, return_std=True)
        z = (mu - best_score - EI_MARGIN) / np.maximum(sigma, 1e-9)
        ei = (mu - best_score - EI_MARGIN) * norm.cdf(z) + sigma * norm.pdf(z)
        # Skip candidates within 0.02 of a design already evaluated.
        ei[np.min(np.linalg.norm(candidates[:, None, :] - X[None, :, :], axis=2), axis=1) < 0.02] = -1
        pick = int(np.argmax(ei))
        rec = evaluate(lower + candidates[pick] * (upper - lower), f"bo{it + 1}")
        rec["ei"], rec["gp_mu"] = float(ei[pick]), float(mu[pick])
        log.append(rec)
        save_search()

    ranked = sorted([r for r in log if r["ok"]], key=lambda r: -r["score"])
    print("best of the search:", [(round(r["score"], 3), np.round(r["y"], 3).tolist()) for r in ranked[:5]], flush=True)

    # ---- 4. gradient polish from the best, mutually distant designs ------------------------------------------
    starts = []
    for r in ranked:
        if all(np.linalg.norm(unit(r["y"]) - unit(s["y"])) > MIN_SEPARATION for s in starts):
            starts.append(r)
        if len(starts) == N_STARTS:
            break

    def objective(q, x):                        # Problem minimizes, so −Score
        return -score_paper(q, x, setup, diameters)[0]

    def describe(q, x):
        score, P = paper_score(q, x)
        return dict(score_count=float(count_score(q, x)[0]), score=float(score), P=np.asarray(P).tolist(),
                    kappa=float(mid_diameter_ratio(x)))

    polish = []
    for i, start in enumerate(starts):
        problem = Problem(objective, solver, scale=ARC_SCALE)
        problem.cold_fallback = False
        y0 = np.array(start["y"])
        q0 = solved_q[int(np.argmin([np.linalg.norm(y0 - a) for a in solved_y]))].copy()

        def on_eval(record, states):
            record["start"] = i
            y = record["y"]
            print(f"polish {i}  eval {len(problem.log):3d}  round {record['round']}  Score = {record['score']:.4f}  "
                  f"β = {y[0]:.3f}  L_in = {y[1] * 5:.2f} mm  θ = {y[2] * 20:.2f}°  gradient = {np.round(record['grad'], 2)}",
                  flush=True)

        y_best, q_best, J_best, states = minimize_with_move_limits(problem, y0, q0, lower, upper, MOVE, MAX_ROUNDS,
                                                                   extra=describe, on_eval=on_eval)
        polish.append(dict(start=start["y"], start_score=start["score"], y=y_best.tolist(), score=float(-J_best), log=problem.log))
        json.dump(polish, open(data / f"family_bo_{tag}_polish.json", "w"))
        np.save(data / f"family_bo_{tag}_polish{i}_states.npy", np.array(states))
        np.save(data / f"family_bo_{tag}_polish{i}_best_state.npy", q_best)
    np.save(data / f"family_bo_{tag}_archive_designs.npy", np.array(solved_y))
    np.save(data / f"family_bo_{tag}_archive_states.npy", np.array(solved_q))

    print("\nstart Score -> polished Score, polished design [β, L_in / 5 mm, θ / 20°]")
    for p in polish:
        print(f"  {p['start_score']:.3f} -> {p['score']:.3f}   {np.round(p['y'], 3).tolist()}")

    # ---- figure: where the search looked, and its progress ---------------------------------------------------
    good = [r for r in log if r["ok"]]
    scores = np.array([r["score"] for r in good])
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for a, (k, factor, label) in zip(ax[:2], ((1, 5.0, "L_in [mm]"), (0, 1.0, "β  (0 = straight, > 0 concave)"))):
        points = a.scatter([r["y"][2] * 20 for r in good], [r["y"][k] * factor for r in good], c=scores, cmap="viridis", s=18)
        a.plot([p["y"][2] * 20 for p in polish], [p["y"][k] * factor for p in polish], "r*", ms=14, label="after gradient polish")
        a.set_xlabel("inlet half-angle θ [deg]")
        a.set_ylabel(label)
        fig.colorbar(points, ax=a, label="Score")
        a.legend()
    ax[0].set_title("Designs evaluated by the search")
    ax[1].set_title("Same designs: curvature")
    ax[2].plot(scores, ".", color="gray", label="search evaluation")
    ax[2].plot(np.maximum.accumulate(scores), "C0-", label="best so far (search)")
    ax[2].axhline(max(p["score"] for p in polish), color="r", ls="--", label="best after gradient polish")
    ax[2].set_xlabel("search evaluation")
    ax[2].set_ylabel("Score")
    ax[2].set_title("Progress")
    ax[2].legend()
    fig.tight_layout()

    outdir = Path(__file__).parent / "output"
    outdir.mkdir(exist_ok=True)
    fig.savefig(outdir / f"nozzle_bo_gradient_{tag}.png", dpi=150)
    print(f"wrote {outdir / f'nozzle_bo_gradient_{tag}.png'}")


if __name__ == "__main__":
    main()
