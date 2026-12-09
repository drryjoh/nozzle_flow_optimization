# 2026-12-09 — Particle-focusing optimization of the paper's nozzle (contributed by Liwei)

**Summary.**
* The paper's Score is now an optimization objective: a differentiable particle tracker sits on top of the flow solver,
  and the discrete adjoint gives dScore/d(design) for one extra linear solve.
* Over the paper's own three-parameter family (inlet length, inlet half-angle, mid-length diameter), gradient-based
  optimization from Case 10 raises the Score from 5.51 to about 5.8. Bayesian optimization followed by gradient
  polishing lands on the same plateau.
* The optimum agrees with the paper's conclusion: a small inlet angle and a nearly straight wall.
* This work was developed on the solver as of commit `89645de` (Phases 0–1) and merged with Phases 2–3 afterwards.
  See "Open items" for what that means for the stored results.

## 1. What was added

| File | Contents |
|---|---|
| `nozzle_opt/nozzle.py` | Nozzle at the paper's stated conditions (1.2 slm in, 68 kPa out). Two wall families: the paper's circular arc through three points, and a free-form wall with eight shape values. Its own PTC-Newton loop with the design as a traced argument. |
| `nozzle_opt/particles.py` | Particle tracker (Stokes drag with Cunningham slip and Schiller–Naumann correction) and three versions of the Score: the paper's P = (2 r_f / d_in)² (differentiable through an implicit-function step), a particle count, and a sigmoid-smoothed count. |
| `nozzle_opt/optimize.py` | `Problem`: objective value and adjoint gradient with warm-started flow solves. `minimize_with_move_limits`: L-BFGS-B in rounds with move limits. |
| `examples/05_pipe_inverse_design.py` | Pipe test: recover a six-parameter wall from its axis pressure. |
| `examples/06_nozzle_gradient.py` | Gradient-only optimization of the Score from Case 10. |
| `examples/07_nozzle_bo_gradient.py` | Bayesian optimization over the whole design box, then gradient polishing from the three best designs (needs scikit-learn). |
| `studies/`, `studies/results/` | Supporting scripts (baseline, sweeps, fine-mesh checks, free-form run, page exports) and their JSON outputs. |
| `page/` | Interactive results page with flow fields and particle trajectories for every optimization step. |

## 2. Pipe inverse design
![Pipe inverse design](images/inverse_design.png)

The wall is recovered to 1.9×10⁻⁹ in 44 L-BFGS-B iterations (55 flow + adjoint solves); J falls from 0.62 to 1.2×10⁻¹⁸.
Run on the merged solver.

## 3. Gradient-only optimization of the Score (θ ≥ 20°)
![Gradient-only optimization](images/nozzle_gradient_theta20.png)

Run on the merged solver, working mesh (160 × 28):

| | L_in | θ | κ = (d_c − d_n)/(d_in − d_n) | Score |
|---|---|---|---|---|
| Case 10 | 5.00 mm | 20.0° | 0.500 | 5.510 |
| Optimum, 110 evaluations | 5.40 mm | 20.0° | 0.466 | 5.826 |

The same run on the pre-merge solver gave 5.514 → 5.829 at L_in = 5.42 mm, θ = 20.0°, κ = 0.466 in 125 evaluations.

## 4. Bayesian optimization, then gradient polishing (θ ≥ 5°)
![BO then gradient](images/nozzle_bo_gradient_theta5.png)

Pre-merge solver. 112 search evaluations, then three polishes from mutually distant starts. Fine-mesh (240 × 40) Scores
of all runs, pre-merge solver:

| Run | θ | L_in | κ | Score |
|---|---|---|---|---|
| Case 10 | 20.0° | 5.0 mm | 0.50 | 5.51 |
| Gradient only, θ ≥ 20° | 20.0° | 5.4 mm | 0.47 | 5.79 |
| BO then gradient, θ ≥ 20° | 20.0° | 11.7 mm | 0.47 | 5.83 |
| Gradient only, θ ≥ 5° | 18.9° | 5.3 mm | 0.47 | 5.80 |
| BO then gradient, θ ≥ 5° | 17.0° | 8.0 mm | 0.52 | 5.85 |
| Free-form wall (outside the paper's family) | — | — | — | 6.39 |

The Score is rough at about 0.03, so the four family optima are not distinguishable from each other.

## Tests
**31 tests pass** (about 2 min on a Windows laptop). New in this push, `tests/test_particle_optimization.py`:
- the arc wall passes through its three defining points, and β = 0 is the straight cone;
- the differentiable Score and the counting Score agree on a coarse Case 10 solution;
- the adjoint gradient of the smoothed Score (flow + tracker) matches central finite differences. On the 38 × 12 test
  mesh the agreement is 0.5% for L_in and 0.01% for β and θ; on a 114 × 20 mesh it is about 0.01% for all three.
  The remaining gap comes from kinks of the bilinear field interpolation in the tracker, which finite differences average over.

## Open items / decisions needed
1. **Stored results predate Phases 2–3.** Everything in `studies/results/` and `page/` was computed before the linear
   ghost-cell extrapolation. On the merged solver Case 10 moves by about 0.01 (working mesh: counting Score 5.531 → 5.519,
   mass-flow error 1.7% → 0.7%; fine mesh 5.534 → 5.529), and the gradient-only optimum is unchanged (table in §3).
   The Bayesian-optimization runs, the θ ≥ 5° runs, the fine-mesh checks and the free-form run have not been redone.
2. **Operating point.** These runs use the stated 1.2 slm with a velocity inlet, which gives about 124 kPa at the inlet
   and M ≈ 0.97 at the exit. The Phases 2–3 write-up recommends the paper's pressures (102 → 68 kPa, ≈0.84 slm) instead.
   The optimization has not been repeated at that operating point.
3. **Duplicate nozzle setup.** `nozzle_opt/nozzle.py` has its own `NozzleSetup`, boundary data and Newton loop, separate
   from `cases.nozzle_problem`, the mass-flow inlet and `make_steady_solver` added in Phases 2–3. They should be unified.
4. **Model vs paper.** This model gives 5.51 for Case 10; the paper's Fig. 7 shows about 5.85. The drag law differs
   from the paper's (Singh et al. 2022).
5. **Repository size.** `page/` is about 31 MB, mostly the single-file page with embedded data.

## Reproduce
```bash
.venv/bin/python -m pytest -q
.venv/bin/python examples/05_pipe_inverse_design.py
.venv/bin/pip install scikit-learn
.venv/bin/python examples/06_nozzle_gradient.py          # about 20 min
.venv/bin/python examples/07_nozzle_bo_gradient.py       # about 1 hour
python -m http.server -d page 8000                       # results page at http://localhost:8000
```
