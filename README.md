# Nozzle Flow Optimization

Adjoint-based shape optimization of axisymmetric aerosol nozzles, written in JAX.

## What this project is

Virtual impactors use a converging nozzle to concentrate airborne particles. The shape of the nozzle's converging wall decides
how well particles across a wide size range (≈100 nm–10 µm) are focused toward the axis. The reference study,
Li et al., *Optimization of nozzle geometry for virtual impaction across more than one decade in particle size*,
J. Aerosol Sci. 184 (2025) 106516 ([`hogan_optimization.pdf`](hogan_optimization.pdf)), screened about 150 nozzle geometries
by brute force with OpenFOAM.

This project replaces brute-force screening with **gradient-based optimization of the wall shape**:

- a compressible, axisymmetric, 2nd-order finite-volume flow solver written in JAX;
- steady solutions from Newton's method, with exact Jacobians from automatic differentiation;
- shape gradients from a **discrete adjoint**, so one gradient costs about one extra linear solve, however many shape parameters there are;
- a differentiable particle tracker, so particle focusing itself can be the optimization objective.

It runs in float64 on Apple-silicon CPUs (M-series Macs), and optionally on NVIDIA GPUs. The code is written to be read and modified by graduate students.

## Status and roadmap

**[ROADMAP.md](ROADMAP.md) is the solver's main working document**. It covers:

- what geometry information the paper provides;
- the solver design and the reasons behind each choice;
- the phased plan: pipe flow → convergent nozzle at the paper's conditions → plug-flow wall optimization → particle-focusing Score optimization;
- the validation test that gates each phase.

### Current status
- **Phase 0 (done):** differentiable structured axisymmetric mesh, with exact volumes and face areas.
- **Phase 1 (done):** compressible residual (low-Mach Roe + MUSCL + viscous terms), an exact coloured Jacobian, PTC-Newton, and the discrete adjoint.
  Hagen–Poiseuille is reproduced at 2nd order, independent of Mach; the adjoint matches finite differences to 5×10⁻¹⁰.
- **Phase 2 (done):** compressible pipe (M 0.3 → 0.43) vs 1D Fanno-type theory. The gap falls to discretization level as M → 0 and grows as ≈0.5 M² from compressibility effects the 1D theory omits.
- **Phase 3 (done):** the paper's Case 10 nozzle (straight cone) at its operating pressures (102 → 68 kPa), mesh-converged to 0.06%.
  The nozzle adjoint (d p_in / d θ) matches FD to 1.6×10⁻¹⁰. **Finding:** the paper's stated 1.2 slm exceeds the choked mass flow of the throat at 102 kPa; see the presentation.
- **Particle-focusing optimization (done):** nozzle setup at the paper's conditions, differentiable particle tracker, the paper's Score as objective, gradient and Bayesian optimization over the paper's design family. See [Optimization problem](#optimization-problem) and [Results](#results).
- **Next:** Phase 4, B-spline wall parameterization and the first adjoint-driven wall optimization.

See [presentation/](presentation/README.md) for figures from every push.

## Optimization problem

Maximize the paper's Score over the paper's design family:

- **Objective:** Score = (A_total / A_focus) · ∫ P d log d_p / ∫ d log d_p, with A_total / A_focus = 10 and
  d_p from 100 nm to 10 µm (20 log-spaced diameters). P(d_p) = (2 r_f / d_in)², where r_f is the inlet radius
  inside which particles leave within r ≤ √0.1 R_n without touching the wall.
- **Design variables:** inlet length L_in, inlet half-angle θ, mid-length diameter d_c. The wall is the circle
  through the inlet corner, the mid-length point and the throat corner, as in the paper's Supporting Information.
- **Ranges:** 1 mm ≤ L_in ≤ 20 mm; 20° ≤ θ ≤ 58° (a second set of runs uses 5° ≤ θ); wall angle between 0° and 60° along the arc.
- **Fixed:** throat diameter 0.356 mm, throat length 2 mm, 1.2 standard L/min of air in, 68 kPa out.

The page reports d_c as κ = (d_c − d_n) / (d_in − d_n): 0.5 is a straight cone, below 0.5 is concave.

## Results

Scores on the fine mesh (240 × 40 cells).
These results were computed before the Phases 2–3 solver changes; on the current solver Case 10 moves by about 0.01
and the gradient-only optimum is unchanged (see [presentation/](presentation/2026-12-09_particle-focusing-optimization/README.md)).

| Run | θ | L_in | κ | Score |
|---|---|---|---|---|
| Case 10, the paper's best | 20.0° | 5.0 mm | 0.50 | 5.51 |
| Gradient only, θ ≥ 20° | 20.0° | 5.4 mm | 0.47 | 5.79 |
| Bayesian optimization then gradient, θ ≥ 20° | 20.0° | 11.7 mm | 0.47 | 5.83 |
| Gradient only, θ ≥ 5° | 18.9° | 5.3 mm | 0.47 | 5.80 |
| Bayesian optimization then gradient, θ ≥ 5° | 17.0° | 8.0 mm | 0.52 | 5.85 |

- The optimum agrees with the paper: a small inlet angle and a nearly straight wall.
- The four optimized designs lie on one plateau near 5.8, about 0.3 above Case 10. The Score is rough at
  about 0.03, so differences between them are not significant.
- Single-parameter sweeps reproduce the paper's trends: the Score falls with inlet angle, and a straight
  wall beats strongly concave or convex ones.
- A free-form wall outside the paper's family reaches 6.39 (`optimize_freeform.py`), with a 45° wall-angle penalty.

## Known differences from the paper

- The paper reports about 5.85 for Case 10 (read from its Fig. 7); this model gives 5.51 for the same nozzle.
  Compare gains on this model's own scale, not against the paper's numbers.
- Particle drag is Stokes with Cunningham slip and the Schiller–Naumann correction, not the
  Singh et al. (2022) law the paper uses.
- At 1.2 standard L/min the solver gives about 124 kPa at the inlet; the paper's figures show about 102 kPa.
- The solver's mass-flow check degrades for wall angles above about 60°, so the paper's 70° and 80° cases are not covered.

## Quickstart

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[test]"
.venv/bin/python -m pytest -q            # full test suite (~1 min on an M5)
.venv/bin/python examples/00_mesh.py     # Case 10 mesh       -> examples/output/case10_mesh.png
.venv/bin/python examples/01_pipe.py     # pipe + adjoint demo -> examples/output/pipe.png
.venv/bin/python examples/02_pipe_fields.py  # CFD field plots -> examples/output/pipe_fields_*.png
.venv/bin/python examples/03_pipe_fanno.py   # compressible pipe vs Fanno -> examples/output/pipe_fanno*.png
.venv/bin/python examples/04_nozzle_case10.py # Case 10 nozzle (~4 min) -> examples/output/nozzle_case10_*.png
.venv/bin/python examples/05_pipe_inverse_design.py # pipe wall recovered from its axis pressure -> examples/output/inverse_design.png
```

## Reproducing the optimization

The two optimizations of the paper's nozzle are single, commented example files:

| File | What it does |
|---|---|
| [examples/06_nozzle_gradient.py](examples/06_nozzle_gradient.py) | Gradient-based optimization (L-BFGS-B with adjoint gradients) of the Score over (L_in, θ, curvature), starting from Case 10 |
| [examples/07_nozzle_bo_gradient.py](examples/07_nozzle_bo_gradient.py) | Bayesian optimization over the whole design box, then gradient polishing from the three best designs |

Install as in the Quickstart, then add scikit-learn for the Bayesian optimization, and run from the repository root:

```bash
.venv/bin/pip install scikit-learn
python examples/06_nozzle_gradient.py                    # gradient only, θ ≥ 20° (about 20 minutes)
python examples/06_nozzle_gradient.py --theta-min 5      # gradient only, θ ≥ 5°
python examples/07_nozzle_bo_gradient.py                 # BO then gradient, θ ≥ 20° (about 1 hour)
python examples/07_nozzle_bo_gradient.py --theta-min 5 --n-init 12 --resume-from theta20   # widen that search to θ ≥ 5°
```

Each writes its results to `studies/results/` and a figure to `examples/output/`. The first run solves the Case 10
flow from a cold start and caches it.

The supporting scripts in `studies/` take the data directory as their argument; the header of each lists the files
it reads and writes:

```bash
OUT=studies/results
python studies/baseline_case10.py $OUT       # Case 10 flow on both meshes, with its Score
python studies/sweep_family.py $OUT          # one-parameter sweeps around Case 10
python studies/verify_fine_mesh.py $OUT      # fine-mesh check of the optima from the two examples
python studies/optimize_freeform.py $OUT     # free-form wall, with its own fine-mesh check
```

Results in [studies/results/](studies/results/):

| File | Contents |
|---|---|
| `case10_baseline.json` | Case 10 on the working and fine meshes: counting Score, flow diagnostics |
| `family_sweep.json` | One-parameter sweeps of cone angle, inlet length and wall curvature |
| `family_gradient_theta20.json`, `family_gradient_theta5.json` | Gradient-only runs: one record per evaluation |
| `family_bo_theta20_search.json`, `family_bo_theta5_search.json` | Every Bayesian-optimization evaluation (the θ ≥ 5° file includes the 60 earlier ones) |
| `family_bo_theta20_polish.json`, `family_bo_theta5_polish.json` | Gradient polish from the three best BO designs |
| `family_gradient_theta20_fine.json`, `family_bo_theta20_fine.json`, `family_theta5_fine.json` | Fine-mesh checks of the optima |
| `freeform.json`, `freeform_fine.json` | Free-form wall run and its fine-mesh check |

The runs also write flow states as `.npy` files into the data directory. These are not committed (about 190 MB).
The θ ≥ 5° Bayesian optimization, `verify_fine_mesh.py` and the `export_page_*.py` scripts need them, so run the
corresponding optimization first.

## Results page

[page/index.html](page/index.html) shows the optimization problem, an animation of the flow field and particle
trajectories through each run, the global search, and the checks against the paper. It loads JSON files, so serve it locally:

```bash
python -m http.server -d page 8000    # then open http://localhost:8000
```

[page/standalone.html](page/standalone.html) is the same page as a single file with the data embedded (16 MB).
Download it and open it directly in a browser; no server is needed. It is the file to send to other people.

The page's data files are written by the `studies/export_page_*.py` scripts, and
`python studies/build_standalone_page.py` rebuilds the single-file version:

| Page data | Shown in | Written by |
|---|---|---|
| `family_gradient_theta20.json`, `family_bo_theta5.json`, `family_search.json` | First tab: gradient-only run, best run, global search | `export_page_family.py` |
| `freeform.json`, `freeform_fields.json` | Free-form tab | `export_page_freeform.py`, `export_page_freeform_fields.py` |
| `pipe.json` | Pipe test tab | `export_page_pipe.py` |

## Repository contents

| Path | Purpose |
|---|---|
| [ROADMAP.md](ROADMAP.md) | Feasibility study, design decisions, phased plan |
| [AGENTS.md](AGENTS.md) | Guidance for AI coding agents working in this repo |
| [nozzle_opt/](nozzle_opt/) | Solver package: `geometry`, `mesh`, `gas`, `reconstruct`, `fluxes`, `boundary`, `residual`, `jacobian`, `solver`, `adjoint`, `objectives`, `cases` |
| [tests/](tests/) | pytest suite: mesh identities, exact Jacobian, Poiseuille order of accuracy, Mach invariance, adjoint vs FD (pipe, nozzle, particle Score) |
| [examples/](examples/) | Runnable demos that write figures to `examples/output/` |
| [presentation/](presentation/README.md) | One summary folder per push, with figures; start here for progress |
| [hogan_optimization.pdf](hogan_optimization.pdf) | Reference paper (open access, CC BY 4.0) |
| [nozzle_opt/nozzle.py](nozzle_opt/nozzle.py) | Nozzle geometry and flow setup at the paper's conditions. Two wall parameterizations: the paper's circular arc through three points (`arc_wall`) and a free-form wall with eight shape values. |
| [nozzle_opt/particles.py](nozzle_opt/particles.py) | Differentiable particle tracker and the Score: the paper's Eq. (1) with P = (2 r_f / d_in)² (`score_paper`), plus counting and smoothed variants. |
| [nozzle_opt/optimize.py](nozzle_opt/optimize.py) | `Problem`: objective value and adjoint gradient for a design vector, with warm-started flow solves. `minimize_with_move_limits`: the L-BFGS-B loop both nozzle examples use. |
| [examples/05_pipe_inverse_design.py](examples/05_pipe_inverse_design.py) | Pipe test: recover a wall shape from its axis pressure. |
| [examples/06_nozzle_gradient.py](examples/06_nozzle_gradient.py) | The paper's nozzle: gradient-based optimization of the Score from Case 10. |
| [examples/07_nozzle_bo_gradient.py](examples/07_nozzle_bo_gradient.py) | The paper's nozzle: Bayesian optimization, then gradient polishing. |
| [studies/](studies/) | Supporting scripts: baseline, sweeps, fine-mesh checks, free-form run, page exports. |
| [studies/results/](studies/results/) | Their outputs (JSON). |
| [page/](page/) | Interactive results page. |

## Reference

L. Li, M. E. Relling, S. Islam, Y. Y. Knobloch, S. M. Eilts, B. A. Olson, C. J. Hogan Jr., T. Tamadate,
"Optimization of nozzle geometry for virtual impaction across more than one decade in particle size,"
*Journal of Aerosol Science* 184 (2025) 106516. https://doi.org/10.1016/j.jaerosci.2024.106516
