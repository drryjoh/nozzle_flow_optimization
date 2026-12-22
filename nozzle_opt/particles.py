"""Differentiable particle tracking in the nozzle flow, and the focusing Score of Li et al. (2025).

Equation of motion (inertia + drag only, as in the paper):

    dx/dt = v,     dv/dt = (u_f(x) - v) / τ,     τ = ρ_p d^2 C_c(Kn) / (18 μ(T)) / f(Re_p)

* C_c: Cunningham slip correction with the LOCAL mean free path λ ∝ μ(T) sqrt(T) / p.
* f = 1 + 0.15 Re_p^0.687 (Schiller-Naumann).
  NOTE: the paper uses the Singh et al. (2022) drag law. This slip + Schiller-Naumann form is a
  stand-in with the same two effects (Knudsen number, finite Reynolds number); it is not that law.

Time stepping: each step freezes the gas velocity and τ, for which the equation has an exact
solution (exponential integrator), so the scheme is stable for any τ (100 nm particles are very
stiff in the slow inlet region). A midpoint evaluation makes it 2nd order. The step length is a
fixed fraction of the local axial cell width, the number of steps is fixed, and finished particles
are frozen, so the whole tracker is one `lax.scan` that JAX can differentiate.

The radius r is signed: a particle that crosses the axis (overfocusing) continues with r < 0.

Units: positions in throat radii R_n, velocities in U_ref, time in R_n / U_ref; particle diameters d in metres.

Three versions of the Score are defined here, all 10 × the log-mean of the focused fraction P(d_p):

* score_hard    P = fraction of equal-area inlet seeds that end up focused (a count; not differentiable)
* score_smooth  the same count with sigmoids instead of yes/no tests (differentiable; used by the free-form run)
* score_paper   P = (r_f / R_in)^2 from the critical inlet radius r_f, as in the paper (differentiable; used by the
                arc-family runs)
"""

import jax
import jax.numpy as jnp

from .gas import P, T, U, V, viscosity
from .mesh import wall_clustering
from .nozzle import FLOW, MU_300, N_SHAPE, P_REF, R_N, RHO_REF, T_REF, U_REF, NozzleSetup, axial_nodes, wall_radius

RHO_P = 1000.0                      # unit-density particles [kg/m^3]
LAMBDA_REF = 67.3e-9                # mean free path of air at 296.15 K, 101.325 kPa [m]
R_FOCUS = 0.1 ** 0.5                # "focused" = exit radius within sqrt(0.1) R_n, i.e. the central 10% of the exit area


def mean_free_path(p_abs, T_):
    """λ [m] from non-dimensional absolute pressure and temperature: λ ∝ μ(T) sqrt(T) / p."""
    # p_abs is in units of P_REF = 101.325 kPa, the pressure at which LAMBDA_REF is given, so dividing by it is enough.
    mu_ratio = viscosity(T_, FLOW) / viscosity(jnp.asarray(296.15 / T_REF), FLOW)
    return LAMBDA_REF * mu_ratio * jnp.sqrt(T_ / (296.15 / T_REF)) / p_abs


def relaxation_time(d, p_abs, T_, rho, slip_speed):
    """Non-dimensional τ (in units of R_n / U_ref) for particle diameter d [m].

    p_abs, T_, rho and slip_speed are the local non-dimensional gas pressure, temperature and density and the
    gas-particle speed difference. The formula is evaluated in SI units and converted at the end."""
    mu = MU_300 * viscosity(T_, FLOW) / FLOW.mu_ref                 # [Pa s]
    kn = 2.0 * mean_free_path(p_abs, T_) / d                        # Knudsen number 2 λ / d
    c_c = 1.0 + kn * (1.257 + 0.4 * jnp.exp(-1.1 / kn))             # Cunningham slip correction
    re_p = rho * RHO_REF * slip_speed * U_REF * d / mu              # particle Reynolds number on the slip speed
    f = 1.0 + 0.15 * (re_p + 1e-12) ** 0.687                        # Schiller-Naumann; the 1e-12 keeps the derivative finite at Re_p = 0
    return RHO_P * d * d * c_c / (18.0 * mu) / f * U_REF / R_N      # Stokes τ [s] × C_c / f, then × U_ref / R_n


def make_field_sampler(q, x, setup: NozzleSetup):
    """Return sample(z, r) -> (u_z, u_r, p_abs, T): bilinear interpolation of the cell values in
    (axial index, wall-normalized radius) space. The gas velocity is zero at the wall (no-slip) and
    u_r is odd in r.

    Also returns cell_width(z), the local axial cell width, and the z of the exit plane. Because the radial coordinate
    is |r| / R_w(z), the sampler depends on the design x directly (through the wall) as well as through q; both
    dependencies are differentiated. Upstream of the first and downstream of the last cell centre the values are held
    constant in z."""
    zn = axial_nodes(x, setup)
    zc = 0.5 * (zn[1:] + zn[:-1])                               # axial cell centres
    eta = jnp.linspace(0.0, 1.0, setup.nr + 1)
    sn = wall_clustering(eta, setup.beta)                       # radial node positions as a fraction of the wall radius
    s_grid = jnp.concatenate([jnp.zeros(1), 0.5 * (sn[1:] + sn[:-1]), jnp.ones(1)])     # axis, centres, wall
    zero = jnp.zeros((setup.nz, 1))
    # Each field gets one extra value on the axis and one on the wall: u_z copies the first cell on the axis and is 0
    # on the wall; u_r is 0 on both; p and T copy the nearest cell on both.
    fields = jnp.stack([
        jnp.concatenate([q[:, :1, U], q[..., U], zero], axis=1),
        jnp.concatenate([zero, q[..., V], zero], axis=1),
        jnp.concatenate([q[:, :1, P], q[..., P], q[:, -1:, P]], axis=1) + FLOW.p_offset,
        jnp.concatenate([q[:, :1, T], q[..., T], q[:, -1:, T]], axis=1)], axis=-1)       # (nz, nr+2, 4)
    i_axis = jnp.arange(setup.nz, dtype=zc.dtype)
    j_axis = jnp.arange(setup.nr + 2, dtype=zc.dtype)
    dz_cell = zn[1:] - zn[:-1]

    def sample(z, r):
        fi = jnp.interp(z, zc, i_axis)                          # fractional axial index of z
        # fractional radial index; a position beyond the wall counts as on the wall
        fj = jnp.interp(jnp.clip(jnp.abs(r) / wall_radius(z, x), 0.0, 1.0), s_grid, j_axis)
        i0 = jnp.clip(jnp.floor(fi).astype(int), 0, setup.nz - 2)
        j0 = jnp.clip(jnp.floor(fj).astype(int), 0, setup.nr)
        a, b = fi - i0, fj - j0                                 # bilinear weights
        val = ((1 - a) * (1 - b) * fields[i0, j0] + a * (1 - b) * fields[i0 + 1, j0]
               + (1 - a) * b * fields[i0, j0 + 1] + a * b * fields[i0 + 1, j0 + 1])
        return val[0], jnp.sign(r) * val[1], val[2], val[3]

    def cell_width(z):
        return jnp.interp(z, zc, dz_cell)

    return sample, cell_width, zn[-1]


def track(q, x, setup: NozzleSetup, d, r0, step_fraction=0.5, n_steps=None, return_path=False):
    """Track one particle of diameter d [m] released at the inlet at radius r0 with the gas velocity.

    Returns (r_exit, margin): the signed radius where it crosses the exit plane (a large number if
    it never does) and the smallest wall clearance 1 - |r| / R_w along its path (< 0: hit the wall).

    A particle that reaches the wall is not stopped; tracking continues and the negative margin records the hit, so
    callers must test margin as well as r_exit. The clearance is checked at the end of each step only.
    With return_path=True also returns the (z, r) of every step.
    """
    sample, cell_width, z_end = make_field_sampler(q, x, setup)
    # Each step moves the particle about step_fraction of a cell, so nz / step_fraction steps cross the nozzle on a
    # straight path; the factor 1.5 is the allowance for longer paths.
    n_steps = n_steps or int(1.5 * setup.nz / step_fraction)

    def drag_step(z, r, vz, vr, dt, at_z, at_r):
        """Advance position and velocity by dt with the gas state frozen at (at_z, at_r): the exact solution of
        dv/dt = (u - v) / τ for constant u and τ, which is v(t) = u + (v0 - u) exp(-t / τ)."""
        uz, ur, p_abs, T_ = sample(at_z, at_r)
        slip = jnp.sqrt((uz - vz) ** 2 + (ur - vr) ** 2 + 1e-24)      # the 1e-24 keeps the derivative finite at zero slip
        tau = relaxation_time(d, p_abs, T_, p_abs / T_, slip)         # gas density ρ = p / T
        e = jnp.exp(-dt / tau)
        k = tau * (1.0 - e)                                   # ∫ exp(-t/τ) dt
        return (z + uz * dt + (vz - uz) * k, r + ur * dt + (vr - ur) * k,
                uz + (vz - uz) * e, ur + (vr - ur) * e)

    def step(state, _):
        z, r, vz, vr, done, r_exit, margin = state
        dt = step_fraction * cell_width(z) / jnp.sqrt(vz * vz + vr * vr + 1e-12)      # time to travel step_fraction of a cell
        zh, rh, _, _ = drag_step(z, r, vz, vr, 0.5 * dt, z, r)          # predictor to the midpoint
        z1, r1, vz1, vr1 = drag_step(z, r, vz, vr, dt, zh, rh)          # full step with midpoint gas state
        crossing = (z1 >= z_end) & (~done)                              # this step passes the exit plane
        frac = (z_end - z) / jnp.where(crossing, z1 - z, 1.0)           # the inner where avoids dividing by zero when not crossing
        r_exit = jnp.where(crossing, r + frac * (r1 - r), r_exit)       # radius on the exit plane, by linear interpolation
        clear = 1.0 - jnp.abs(r1) / wall_radius(jnp.minimum(z1, z_end), x)
        margin = jnp.where(done, margin, jnp.minimum(margin, clear))
        new_done = done | crossing
        keep = lambda old, new: jnp.where(done, old, new)               # a finished particle keeps its state
        return (keep(z, z1), keep(r, r1), keep(vz, vz1), keep(vr, vr1), new_done, r_exit, margin), (keep(z, z1), keep(r, r1))

    uz0, ur0, _, _ = sample(0.0, r0)                    # released at the inlet with the local gas velocity
    # state: z, r, v_z, v_r, done, r_exit (1e3 = has not left), margin
    init = (jnp.zeros(()), r0, uz0, ur0, jnp.asarray(False), jnp.asarray(1e3), jnp.asarray(1.0))
    (z, r, vz, vr, done, r_exit, margin), path = jax.lax.scan(step, init, None, length=n_steps)
    return (r_exit, margin, path) if return_path else (r_exit, margin)


def seed_radii(x, n_seeds):
    """Inlet radii that split the inlet area into n_seeds equal-area rings (ring mid-areas). With a uniform inlet
    velocity each seed then stands for the same share of the incoming particles."""
    R_in = wall_radius(jnp.zeros(()), x)
    return R_in * jnp.sqrt((jnp.arange(n_seeds) + 0.5) / n_seeds)


def log_spaced_diameters(n=20, lo=0.1e-6, hi=10e-6):
    """n particle diameters [m], equally spaced in log d from 100 nm to 10 µm (the paper's range)."""
    return jnp.logspace(jnp.log10(lo), jnp.log10(hi), n)


def exit_table(q, x, setup: NozzleSetup, diameters, n_seeds=64):
    """r_exit and margin for every (diameter, seed): arrays of shape (n_d, n_seeds)."""
    r0 = seed_radii(x, n_seeds)
    one = lambda d, r: track(q, x, setup, d, r)
    return jax.vmap(lambda d: jax.vmap(lambda r: one(d, r))(r0))(diameters)


def _log_mean(P_of_d, diameters):
    """∫ P d(log d) / ∫ d(log d) by the trapezoid rule: the average of P over the size range on a log axis."""
    logd = jnp.log(diameters)
    return jnp.sum(0.5 * (P_of_d[1:] + P_of_d[:-1]) * (logd[1:] - logd[:-1])) / (logd[-1] - logd[0])


def score_hard(q, x, setup, diameters, n_seeds=64):
    """The paper's Score with hard cut-offs: 10 × log-mean of P(d_p). Returns (Score, P(d_p)).

    The factor 10 is A_total / A_focus = 1 / R_FOCUS^2, so the Score runs from 0 to 10. P here is counted from
    n_seeds particles per size, so it moves in steps of 1 / n_seeds and has no useful derivative."""
    r_exit, margin = exit_table(q, x, setup, diameters, n_seeds)
    ok = (jnp.abs(r_exit) <= R_FOCUS) & (margin > 0.0)          # focused: leaves inside the focus radius and never touched the wall
    P_d = jnp.mean(ok, axis=1)                                  # fraction of seeds, one value per diameter
    return 10.0 * _log_mean(P_d, diameters), P_d


def score_smooth(q, x, setup, diameters, n_seeds=64, eps=0.1):
    """Differentiable Score: each hard test is replaced by a sigmoid of relative width eps.

    focused  ≈ σ((r* - |r_exit|) / (eps r*)),    not deposited ≈ σ(margin / (0.1 eps))

    r* is R_FOCUS. Smaller eps is closer to score_hard but gives a rougher objective. A particle exactly on either
    limit counts as one half, so the value differs somewhat from score_hard at any eps.
    """
    r_exit, margin = exit_table(q, x, setup, diameters, n_seeds)
    focused = jax.nn.sigmoid((R_FOCUS - jnp.abs(r_exit)) / (eps * R_FOCUS))
    alive = jax.nn.sigmoid(margin / (0.1 * eps))
    P_d = jnp.mean(focused * alive, axis=1)
    return 10.0 * _log_mean(P_d, diameters), P_d


# ---- the paper's P: critical inlet radius r_f, P = (2 r_f / d_in)^2 -------------------------------

def focus_violation(q, x, setup, d, r0):
    """g(r0) < 0 exactly when the particle released at r0 is focused: it leaves within the focus radius
    and never touches the wall. Continuous in r0. It is the larger of the two violations: exit radius beyond the
    focus radius, and wall clearance below zero."""
    r_exit, margin = track(q, x, setup, d, r0)
    return jnp.maximum(jnp.abs(r_exit) - R_FOCUS, -margin)


def critical_radius(q, x, setup, d, n_scan=64, n_bisect=12):
    """r_f: the smallest inlet radius at which a particle of diameter d stops being focused (R_in if
    none does). Found by a scan and bisection (not differentiated); its derivative with respect to the
    flow and the design comes from one implicit-function step, dr_f = -dg / (∂g/∂r0).

    This assumes the focused particles are those released inside a single radius: the search stops at the first
    unfocused radius going outward from the axis and ignores anything beyond it. The scan can also miss an unfocused
    band narrower than R_in / n_scan."""
    R_in = wall_radius(jnp.zeros(()), x)
    rs = jax.lax.stop_gradient(R_in) * (jnp.arange(n_scan) + 0.5) / n_scan      # n_scan equally spaced trial radii
    qs, xs = jax.lax.stop_gradient(q), jax.lax.stop_gradient(x)                 # the search itself carries no derivative
    bad = jax.vmap(lambda r: focus_violation(qs, xs, setup, d, r))(rs) > 0.0
    i = jnp.argmax(bad)                                                         # index of the first unfocused radius (0 if there is none)
    lo, hi = jnp.where(i > 0, rs[jnp.maximum(i - 1, 0)], 0.0), rs[i]            # bracket: last focused radius (or the axis), first unfocused

    def bisect(_, b):
        lo, hi = b
        mid = 0.5 * (lo + hi)
        out = focus_violation(qs, xs, setup, d, mid) > 0.0
        return jnp.where(out, lo, mid), jnp.where(out, mid, hi)

    lo, hi = jax.lax.fori_loop(0, n_bisect, bisect, (lo, hi))                   # halves the bracket n_bisect times
    r_root = jax.lax.stop_gradient(0.5 * (lo + hi))
    # One Newton step r_f = r_root - g / (∂g/∂r0), with g evaluated on the differentiable q and x and everything else
    # held constant. Its value barely moves r_root (g is about 0 there); its derivative with respect to q and x is
    # -dg / (∂g/∂r0), the implicit-function derivative of the root.
    g, dg = jax.value_and_grad(lambda r: focus_violation(q, x, setup, d, r))(r_root)
    dg = jax.lax.stop_gradient(dg)
    # Guard: the step is skipped when g is not small or the slope is nearly zero. r_f then keeps its value but
    # contributes a ZERO derivative for this diameter.
    step = jnp.where((jnp.abs(g) < 1e-2) & (jnp.abs(dg) > 1e-8), g / jnp.where(jnp.abs(dg) > 1e-8, dg, 1.0), 0.0)
    return jnp.where(jnp.any(bad), r_root - step, R_in)                         # every trial radius focused: r_f = R_in


def score_paper(q, x, setup, diameters, n_scan=64):
    """Score with the paper's P = (r_f / R_in)^2 = (2 r_f / d_in)^2. Differentiable. Returns (Score, P(d_p)).

    P is the share of the inlet area inside r_f. The Score can still jump when a diameter's first unfocused radius
    moves discontinuously, so the objective is rough at a small scale."""
    R_in = wall_radius(jnp.zeros(()), x)
    r_f = jax.vmap(lambda d: critical_radius(q, x, setup, d, n_scan))(diameters)
    P_d = jnp.clip(r_f / R_in, 0.0, 1.0) ** 2
    return 10.0 * _log_mean(P_d, diameters), P_d


def trajectories(q, x, setup, d, n_lines=32):
    """Paths (z, r) of n_lines particles of diameter d released at equally spaced inlet radii (for plotting; the
    spacing is equal in radius here, not equal in area as in seed_radii)."""
    R_in = wall_radius(jnp.zeros(()), x)
    r0 = R_in * (jnp.arange(n_lines) + 0.5) / n_lines
    r_exit, margin, (z, r) = jax.vmap(lambda rr: track(q, x, setup, d, rr, return_path=True))(r0)
    return r0, z, r, r_exit, margin
