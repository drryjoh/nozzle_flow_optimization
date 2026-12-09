"""Convergent nozzle at the conditions of Li et al. (2025): case set-up, design variables and a
parameterized Newton solver (compiled once, reused for every design).

Units: lengths in throat radii R_n, reference state 300 K and 1 atm (see gas.py), so p = 1 is 1 atm.
Flow goes in +z: inlet at z = 0, throat entrance at z = L_in, exit at z = L_in + L_n.

Two wall families share this module; `wall_radius` picks one from the length of the design vector x:

* len(x) == 3            arc family x = [β, L_in, θ], the paper's three-parameter family (see arc_wall)
* len(x) == N_SHAPE + 2  free-form family, described next

Free-form design vector x (length N_SHAPE + 2)
----------------------------------------------
x[:N_SHAPE]  α_k   log of the wall slope relative to a straight cone, at N_SHAPE equally spaced
                    stations of the converging section (linear in between). α = 0 is the cone.
x[-2]        L_in  converging-section length [R_n]
x[-1]        θ     half-angle of the cone the shape is built on [rad]; R_in = 1 + L_in tan θ

    R_w(z) = 1 + (R_in - 1) g(z / L_in),    g(ζ) = 1 - ∫_0^ζ e^{a(s)} ds / ∫_0^1 e^{a(s)} ds,
    a(s) = linear interpolant of (α_k - mean α).

g falls monotonically from 1 to 0 for any α, so the wall is always monotone, stays between the
throat radius and the inlet radius, and has fixed end points.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse.linalg as spla

from .boundary import BoundaryData
from .gas import N_VAR, P, T, U, V, FlowParams, conservative_jacobian
from .geometry import geometric_nodes
from .jacobian import build_coloring, to_sparse
from .mesh import make_mesh
from .residual import residual, spectral_radius
from .solver import block_diagonal, limit_step

N_SHAPE = 8                     # number of free-form shape values α_k

# --- dimensional data of the paper -------------------------------------------------------------
R_N = 0.1778e-3                 # throat radius [m] (throat diameter 0.356 mm); the reference length
T_REF, P_REF, R_GAS = 300.0, 101325.0, 287.05       # reference temperature [K] and pressure [Pa]; gas constant of air [J/(kg K)]
RHO_REF = P_REF / (R_GAS * T_REF)                   # reference density [kg/m^3], about 1.18
U_REF = (R_GAS * T_REF) ** 0.5                      # reference velocity [m/s], about 293 (the sound speed is sqrt(1.4) times this)
MU_300 = 1.846e-5               # air viscosity at 300 K [Pa s]
RHO_STD = P_REF / (R_GAS * 294.26)          # "standard" litre: 21.11 C, 1 atm (TSI convention)
MDOT = 1.2e-3 / 60.0 * RHO_STD              # 1.2 slm in kg/s
MDOT_ND = MDOT / (RHO_REF * U_REF * R_N ** 2)       # non-dimensional mass flow (through the full 2π of the nozzle)
P_OUT = 68.0e3 / P_REF                              # outlet pressure 68 kPa, non-dimensional (about 0.671)


class NozzleSetup(NamedTuple):
    """Fixed geometry and mesh resolution. The defaults are the working mesh, 160 x 28 cells; the fine mesh used for
    checks is NozzleSetup(n_conv=144, n_throat=96, nr=40), 240 x 40 cells."""
    L_n: float = 2.0e-3 / R_N       # throat length [R_n]
    n_conv: int = 96                # axial cells in the converging section
    n_throat: int = 64              # axial cells in the throat
    nr: int = 28                    # radial cells
    beta: float = 2.0               # wall clustering
    size_ratio: float = 0.2         # last / first axial cell width in the converging section
    scheme: str = "van_albada"      # reconstruction scheme passed to residual(); a smooth limiter

    @property
    def nz(self):
        return self.n_conv + self.n_throat


# mu_ref = 1 / Re_ref with the throat radius as length. Viscosity follows Sutherland's law. The pressure unknown is
# the gauge pressure p' = p - P_OUT, so p' = 0 at the outlet.
FLOW = FlowParams(mu_ref=MU_300 / (RHO_REF * U_REF * R_N), sutherland_S=110.4 / T_REF, p_offset=P_OUT)


def design_vector(L_in_m=5e-3, half_angle=jnp.pi / 9, alpha=None):
    """Pack a free-form design [α_1..α_8, L_in / R_n, θ]; the defaults are the paper's Case 10 as a straight cone
    (L_in = 5 mm, half-angle 20°, α = 0)."""
    alpha = jnp.zeros(N_SHAPE) if alpha is None else jnp.asarray(alpha)
    return jnp.concatenate([alpha, jnp.array([L_in_m / R_N, half_angle])])


def wall_profile(zeta, alpha):
    """g(ζ): 1 at the inlet, 0 at the throat entrance, monotone (see module docstring)."""
    s = jnp.linspace(0.0, 1.0, 801)                                             # quadrature points along the converging section
    # a(s): the α_k interpolated linearly. Subtracting the mean changes nothing in g (it cancels in the ratio below);
    # it only keeps exp(a) of order one.
    a = jnp.interp(s, jnp.linspace(0.0, 1.0, N_SHAPE), alpha - jnp.mean(alpha))
    w = jnp.exp(a)                                                              # local slope relative to the cone, always > 0
    cum = jnp.concatenate([jnp.zeros(1), jnp.cumsum(0.5 * (w[1:] + w[:-1]))])   # trapezoid rule for ∫_0^s e^a
    return 1.0 - jnp.interp(zeta, s, cum / cum[-1])                             # normalized so that g(1) = 0 exactly


WALL_ANGLE_MAX = jnp.deg2rad(60.0)      # steepest local wall angle allowed in the arc family (solver validity)


def arc_half_angle(x):
    """φ for an arc design x = [β, L_in, θ]: the arc turns the wall by ±φ about the chord angle θ.

    φ = β · min(θ, WALL_ANGLE_MAX − θ), so for |β| <= 1 the wall angle stays within [0, WALL_ANGLE_MAX]
    at both ends (monotone wall, no overhang). β > 0: concave, flat at the throat and steep at the
    inlet (the trumpet of the paper's Fig. 1). β = 0: straight cone. β < 0: convex."""
    theta = x[-1]
    return x[0] * jnp.minimum(theta, WALL_ANGLE_MAX - theta)


def arc_wall(z, x):
    """Circular arc through the inlet corner, the throat corner and a mid-length point (the paper's
    family, parameterized by β instead of d_c; see arc_half_angle). Written so that β = 0 (infinite
    radius) is not singular: R is the root of a quadratic whose leading coefficient is the curvature."""
    L_in, theta = x[-2], x[-1]
    phi = arc_half_angle(x)
    chord = L_in / jnp.cos(theta)                       # straight distance from the inlet corner (0, R_in) to the throat corner (L_in, 1)
    k = 2.0 * jnp.sin(phi) / chord                      # signed curvature
    dz = jnp.clip(z, 0.0, L_in) - 0.5 * L_in            # axial distance from the chord midpoint; the clip gives radius 1 in the throat
    # u = R_w - (radius of the chord midpoint) solves k u^2 + b u + c0 = 0. The line for u below is that root written
    # with the square root in the denominator, which tends to the straight cone u = -c0 / b = -tan(θ) dz as k -> 0.
    b = -2.0 * jnp.cos(phi) * jnp.cos(theta)
    c0 = k * (dz * dz - 0.25 * chord ** 2) - 2.0 * jnp.cos(phi) * jnp.sin(theta) * dz
    u = 2.0 * c0 / (-b + jnp.sqrt(b * b - 4.0 * k * c0))
    return 1.0 + 0.5 * L_in * jnp.tan(theta) + u        # chord-midpoint radius 1 + (R_in - 1) / 2, plus u


def mid_diameter_ratio(x):
    """κ = (d_c − d_n) / (d_in − d_n) of an arc design: 0.5 is the straight cone, below 0.5 is concave (β > 0).
    d_c is the paper's mid-length diameter, so κ translates β back into the paper's third parameter."""
    L_in, theta = x[-2], x[-1]
    return (arc_wall(0.5 * L_in, x) - 1.0) / (L_in * jnp.tan(theta))


def wall_radius(z, x):
    """R_w(z) for design x; z may extend into the throat (radius 1 there).
    len(x) == 3: arc family [β, L_in, θ]; otherwise the free-form family [α_1..α_8, L_in, θ]."""
    if x.shape[0] == 3:                     # a test on a static array size, so it is resolved when JAX traces the function
        return arc_wall(z, x)
    alpha, L_in, theta = x[:N_SHAPE], x[-2], x[-1]
    R_in = 1.0 + L_in * jnp.tan(theta)
    zeta = jnp.clip(z / L_in, 0.0, 1.0)
    return 1.0 + (R_in - 1.0) * wall_profile(zeta, alpha)


def axial_nodes(x, setup: NozzleSetup):
    """Axial node positions: n_conv cells in the converging section, shrinking toward the throat (size_ratio), then
    n_throat uniform cells in the throat. One node sits exactly on the throat corner z = L_in. The nodes scale with
    L_in, so the mesh follows the design and stays differentiable in it."""
    L_in = x[-2]
    z_conv = geometric_nodes(0.0, 1.0, setup.n_conv, setup.size_ratio) * L_in
    z_thr = L_in + geometric_nodes(0.0, 1.0, setup.n_throat) * setup.L_n
    return jnp.concatenate([z_conv, z_thr[1:]])


def nozzle_mesh(x, setup: NozzleSetup):
    """Structured mesh for design x: at every axial node the radial nodes run from the axis to R_w(z), clustered at the wall."""
    z = axial_nodes(x, setup)
    return make_mesh(z, wall_radius(z, x), setup.nr, setup.beta)


def boundary_data(q, mesh, flow_scale, setup: NozzleSetup):
    """Paper BCs. Inlet: uniform axial velocity carrying mass flow flow_scale * 1.2 slm at 300 K
    (velocity follows the local inlet density, so the mass flow is fixed and the pressure floats).
    Outlet: 68 kPa (gauge 0)."""
    R_in = mesh.node[0, -1, 1]                          # inlet wall radius (last radial node of the first axial station)
    rho_in = (FLOW.p_offset + q[0, :, P]) / 1.0         # ρ = p / T with T = 1, from the pressure in the first cell column (one value per radial cell)
    u_in = flow_scale * MDOT_ND / (jnp.pi * R_in ** 2 * rho_in)     # u = mdot / (π R_in^2 ρ). It depends on q; the exact Jacobian includes that.
    return BoundaryData(inlet_u=u_in, inlet_v=jnp.zeros(setup.nr), inlet_T=jnp.ones(setup.nr), outlet_p=0.0)


def make_residual(setup: NozzleSetup):
    """R(q, x, flow_scale): the one function everything differentiates. Newton uses dR/dq; the adjoint uses dR/dq
    transposed and dR/dx. flow_scale multiplies the inlet mass flow (1.0 is the paper's 1.2 slm) and is only below 1
    during a cold start."""
    def res(q, x, flow_scale):
        mesh = nozzle_mesh(x, setup)
        return residual(q, mesh, boundary_data(q, mesh, flow_scale, setup), FLOW, scheme=setup.scheme)
    return res


def initial_state(x, setup: NozzleSetup, flow_scale):
    """Quasi-1D incompressible guess: u from continuity at outlet density, p' = 0, T = 1."""
    mesh = nozzle_mesh(x, setup)
    R = 0.5 * (mesh.node[1:, -1, 1] + mesh.node[:-1, -1, 1])        # wall radius at each cell column
    u = flow_scale * MDOT_ND / (jnp.pi * R ** 2 * P_OUT)            # uniform over each cross-section; ρ = P_OUT / 1
    q = jnp.zeros(mesh.shape + (N_VAR,))
    q = q.at[..., U].set(jnp.broadcast_to(u[:, None], mesh.shape))
    return np.asarray(q.at[..., T].set(1.0))


class Solver:
    """PTC-Newton for R(q, x, s) = 0 with everything compiled once for a given mesh size.

    Same method as solver.solve_steady, but the design x and the flow scale s are arguments of the compiled
    functions, so changing the design does not recompile. Differences from solve_steady: the CFL number may grow by at
    most 10x per iteration and never falls below cfl0 / 10; the update is limited to a 20% change of T and p; a
    non-finite residual ends the solve as a failure; no LU is returned when the solve has not converged."""

    def __init__(self, setup: NozzleSetup = NozzleSetup()):
        self.setup = setup
        self.coloring = build_coloring(setup.nz, setup.nr)      # sparsity pattern of dR/dq; depends only on the mesh size
        self.res = make_residual(setup)                         # un-jitted, for use inside other transformations (jvp, vjp)
        self.res_jit = jax.jit(self.res)
        gather = jnp.asarray(self.coloring.gather)
        seeds = self.coloring.seeds

        # Nonzeros of the exact dR/dq: one forward-mode product per seed direction (25 colours x 4 variables = 100),
        # batched with vmap, then the entries are picked out in sparse-matrix order.
        @jax.jit
        def jac_values(q, x, s):
            one = lambda seed: jax.jvp(lambda qq: self.res(qq, x, s), (q,), (seed,))[1]
            return jax.vmap(one)(seeds).reshape(-1)[gather]

        self.jac_values = jac_values
        self.lam = jax.jit(lambda q, x: spectral_radius(q, nozzle_mesh(x, setup), FLOW))    # per cell; sets the pseudo-time step
        self.M = jax.jit(lambda q: conservative_jacobian(q, FLOW))                          # dU/dq per cell, for the pseudo-time term

    def jacobian(self, q, x, s):
        """Exact dR/dq as a scipy sparse matrix."""
        return to_sparse(self.jac_values(q, x, s), self.coloring)

    def solve(self, x, q0, flow_scale=1.0, cfl0=50.0, cfl_max=1e12, rtol=1e-10, max_iter=150, verbose=False):
        """Return (q, lu, history, converged). lu factorizes the exact Jacobian at q (None if not converged).

        q0 is the starting state: a converged state of a nearby design (warm start) or an initial guess. history holds
        the residual norm at each iteration. Converged means the norm fell below max(rtol * first norm, 1e-9)."""
        x = jnp.asarray(x)
        q = np.array(q0, dtype=np.float64)
        history, cfl = [], cfl0
        for it in range(max_iter):
            R = np.asarray(self.res_jit(q, x, flow_scale))
            norm = float(np.linalg.norm(R))
            if not np.isfinite(norm):
                return q, None, history, False
            history.append(norm)
            if verbose:
                print(f"    it {it:3d} |R| = {norm:.3e} cfl = {cfl:.1e}", flush=True)
            # The absolute floor 1e-9 matters for warm starts: a start that is already converged cannot reduce its
            # residual by another factor rtol.
            if norm <= max(rtol * history[0], 1e-9):
                break
            if it > 0:
                # Switched evolution relaxation: CFL grows as the residual falls (and shrinks if it rises).
                cfl = min(cfl_max, max(cfl0 * 0.1, cfl * min(history[-2] / norm, 10.0)))
            J = self.jacobian(q, x, flow_scale)
            lam = np.asarray(self.lam(q, x)).reshape(-1)
            M = np.asarray(self.M(q)).reshape(-1, N_VAR, N_VAR)
            # Newton step with the pseudo-time term: (D / CFL + J) dq = -R, D = blockdiag(λ_c M_c). Large CFL is pure Newton.
            dq = spla.splu(J + block_diagonal(lam[:, None, None] / cfl * M)).solve(-R.ravel()).reshape(q.shape)
            q = q + limit_step(q, dq, FLOW.p_offset, 0.2) * dq
        converged = history[-1] <= max(rtol * history[0], 1e-9)
        # Factorize the exact Jacobian (no pseudo-time term) at the solution; the adjoint solve reuses these factors.
        lu = spla.splu(self.jacobian(q, x, flow_scale)) if converged else None
        return q, lu, history, converged

    def solve_cold(self, x, scales=(0.1, 0.3, 0.5, 0.7, 0.85, 0.95, 1.0), verbose=False):
        """Cold start with mass-flow continuation up to the paper's 1.2 slm: solve at 10% of the mass flow from the
        quasi-1D guess, then raise the flow in steps, each solve starting from the previous one."""
        q = initial_state(x, self.setup, scales[0])
        for s in scales:
            q, lu, hist, ok = self.solve(x, q, s, verbose=verbose)
            if verbose or not ok:
                print(f"  flow scale {s:4.2f}: {len(hist) - 1} iterations, converged = {ok}", flush=True)
            if not ok:
                return q, None, hist, False
        return q, lu, hist, True


def diagnostics(q, x, setup: NozzleSetup):
    """Dimensional summary numbers for comparison with the paper's Fig. 5.

    p_inlet_kPa     volume-weighted mean absolute pressure in the first cell column
    u_exit_axis     axial velocity in the last cell next to the axis [m/s];  u_max: largest speed anywhere [m/s]
    mach_max, mach_exit_axis, T_min_K
    mdot_error      largest relative deviation of the mass flow from the target over all axial stations. It is a
                    post-processing estimate (cell-centre ρu times the mean of the cell's two axial face areas), not
                    the solver's own flux, so it is not zero even for a converged flow.
    """
    mesh = nozzle_mesh(jnp.asarray(x), setup)
    q = np.asarray(q)
    p = (FLOW.p_offset + q[..., P]) * P_REF
    speed = np.sqrt(q[..., U] ** 2 + q[..., V] ** 2)
    mach = speed / np.sqrt(FLOW.gamma * q[..., T])
    rho_u = (FLOW.p_offset + q[..., P]) / q[..., T] * q[..., U]      # ρ u with ρ = p / T
    dA = np.asarray(mesh.S_i[1:, :, 0])                   # r-weighted axial face areas (per radian)
    mdot = 2 * np.pi * np.sum(rho_u * 0.5 * (dA + np.asarray(mesh.S_i[:-1, :, 0])), axis=1)
    vol0 = np.asarray(mesh.volume[0])
    return dict(p_inlet_kPa=float(np.sum(p[0] * vol0) / np.sum(vol0)) / 1e3,
                u_exit_axis=float(q[-1, 0, U] * U_REF), u_max=float(speed.max() * U_REF),
                mach_max=float(mach.max()), mach_exit_axis=float(mach[-1, 0]),
                T_min_K=float(q[..., T].min() * T_REF),
                mdot_error=float(np.max(np.abs(mdot / MDOT_ND - 1.0))))
