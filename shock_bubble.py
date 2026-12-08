"""2D shock wave / semicircular-bubble interaction (advisor task, problems 5 & 6).

A Mach-3 shock travels left to right over a light-gas (rho = 1/3) semicircular
bubble resting on a reflecting wall at y = 0.  The flow is integrated with two
schemes -- SHASTA and MacCormack-with-artificial-viscosity -- on a rectangular
grid.  The hot time-stepping functions are JIT-compiled with numba, so the
2000 x 1000 grid is tractable.

Outputs (written to --output-dir):
  * flow field at t_max for both schemes (density map + density contours),
  * a ~10-frame density evolution sequence,
  * P(x) and rho(x) profiles at t = 0.5 (along y = 0, the wall).

Every physical constant is collected in the "Parameters" block at the top.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numba import njit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from Euler2D import prim2cons, GAMMA, EPS  # noqa: E402

# ---------------------------------------------------------------------------
# Parameters (adjust these)
# ---------------------------------------------------------------------------
LX = 2.5           # domain length in x (the long side)
LY = 1.0           # domain height in y
X0 = 0.5           # initial shock position
MACH = 3.0         # incident shock Mach number
BUBBLE_R = 0.35    # semicircular bubble radius
BUBBLE_XC = 1.25   # bubble centre x (on the wall y = 0)
BUBBLE_RHO = 1.0 / 3.0
GAS_RHO = 1.0      # undisturbed gas density
GAS_P = 1.0        # undisturbed gas pressure
T_END = 0.55       # final time
T_PROFILE = 0.5    # time of the P / rho profiles
N_FRAMES = 10      # number of evolution-sequence frames
CFL = 0.4
VISCOSITY_B = 1.0
METHODS = ("shasta", "maccormack_viscous")


# ---------------------------------------------------------------------------
# numba kernels (compiled once, then run at near-C speed)
# ---------------------------------------------------------------------------
@njit(cache=True)
def _apply_bc_nb(U):
    """Bottom wall (reflecting) + zero-gradient on the other three sides."""
    ny2 = U.shape[1]
    nx2 = U.shape[2]
    for k in range(4):
        for i in range(nx2):
            U[k, 0, i] = U[k, 1, i]
    for i in range(nx2):
        U[2, 0, i] = -U[2, 1, i]
    for k in range(4):
        for i in range(nx2):
            U[k, ny2 - 1, i] = U[k, ny2 - 2, i]
    for k in range(4):
        for j in range(ny2):
            U[k, j, 0] = U[k, j, 1]
            U[k, j, nx2 - 1] = U[k, j, nx2 - 2]
    for k in range(4):
        U[k, 0, 0] = U[k, 1, 1]
        U[k, 0, nx2 - 1] = U[k, 1, nx2 - 2]
        U[k, ny2 - 1, 0] = U[k, ny2 - 2, 1]
        U[k, ny2 - 1, nx2 - 1] = U[k, ny2 - 2, nx2 - 2]


@njit(cache=True)
def _flux_nb(U, F, G, gamma):
    ny2 = U.shape[1]
    nx2 = U.shape[2]
    for j in range(ny2):
        for i in range(nx2):
            r = U[0, j, i]
            inv = 1.0 / r
            uu = U[1, j, i] * inv
            vv = U[2, j, i] * inv
            pp = (gamma - 1.0) * (U[3, j, i] - 0.5 * (U[1, j, i] * uu + U[2, j, i] * vv))
            F[0, j, i] = r * uu
            F[1, j, i] = r * uu * uu + pp
            F[2, j, i] = r * uu * vv
            F[3, j, i] = (U[3, j, i] + pp) * uu
            G[0, j, i] = r * vv
            G[1, j, i] = r * uu * vv
            G[2, j, i] = r * vv * vv + pp
            G[3, j, i] = (U[3, j, i] + pp) * vv


@njit(cache=True)
def _maccormack_nb(U, O, F, G, P, dx, dy, dt, gamma, b):
    ny2 = U.shape[1]
    nx2 = U.shape[2]
    lam_x = dt / dx
    lam_y = dt / dy

    _flux_nb(U, F, G, gamma)
    for k in range(4):
        for j in range(1, ny2 - 1):
            for i in range(1, nx2 - 1):
                P[k, j, i] = (U[k, j, i]
                              - lam_x * (F[k, j, i + 1] - F[k, j, i])
                              - lam_y * (G[k, j + 1, i] - G[k, j, i]))
    _apply_bc_nb(P)

    _flux_nb(P, F, G, gamma)
    for k in range(4):
        for j in range(1, ny2 - 1):
            for i in range(1, nx2 - 1):
                O[k, j, i] = 0.5 * (U[k, j, i] + P[k, j, i]
                                    - lam_x * (F[k, j, i] - F[k, j, i - 1])
                                    - lam_y * (G[k, j, i] - G[k, j - 1, i]))

    if b > 0.0:
        # x-viscosity: physical cols 1..nx-2, all physical rows
        for j in range(1, ny2 - 1):
            for i in range(2, nx2 - 2):
                r = U[0, j, i]
                inv = 1.0 / r
                uc = U[1, j, i] * inv
                rR = U[0, j, i + 1]
                uR = U[1, j, i + 1] / rR
                rL = U[0, j, i - 1]
                uL = U[1, j, i - 1] / rL
                nuR = abs(uR - uc)
                nuL = abs(uc - uL)
                for k in range(4):
                    wx = nuR * (U[k, j, i + 1] - U[k, j, i]) - nuL * (U[k, j, i] - U[k, j, i - 1])
                    O[k, j, i] += b * lam_x * wx
        # y-viscosity: physical rows 1..ny-2, all physical cols
        for j in range(2, ny2 - 2):
            for i in range(1, nx2 - 1):
                r = U[0, j, i]
                inv = 1.0 / r
                vc = U[2, j, i] * inv
                rU_ = U[0, j + 1, i]
                vU = U[2, j + 1, i] / rU_
                rD = U[0, j - 1, i]
                vD = U[2, j - 1, i] / rD
                nuU = abs(vU - vc)
                nuD = abs(vc - vD)
                for k in range(4):
                    wy = nuU * (U[k, j + 1, i] - U[k, j, i]) - nuD * (U[k, j, i] - U[k, j - 1, i])
                    O[k, j, i] += b * lam_y * wy

    _apply_bc_nb(O)


@njit(cache=True, inline='always')
def _limit1(prev, cur, nxt, wall_prev, wall_next):
    if cur > 0.0:
        scs = 1.0
    elif cur < 0.0:
        scs = -1.0
    else:
        scs = 0.0
    if prev > 0.0:
        sps = 1.0
    elif prev < 0.0:
        sps = -1.0
    else:
        sps = 0.0
    if nxt > 0.0:
        sns = 1.0
    elif nxt < 0.0:
        sns = -1.0
    else:
        sns = 0.0
    zero_prev = (sps == 0.0) and wall_prev
    zero_next = (sns == 0.0) and wall_next
    left_same = (scs == sns) if zero_prev else (sps == scs)
    right_same = (sps == scs) if zero_next else (scs == sns)
    lo = 1.0e300 if zero_prev else 8.0 * abs(prev)
    hi = 1.0e300 if zero_next else 8.0 * abs(nxt)
    if left_same and right_same:
        mag = min(min(lo, abs(cur)), hi)
        return mag * scs
    return 0.0


@njit(cache=True, inline='always')
def _limx(D, k, j, m, nx2):
    if m <= 0 or m >= nx2 - 2:
        return 0.0
    prev = D[k, j, m] - D[k, j, m - 1]
    cur = D[k, j, m + 1] - D[k, j, m]
    nxt = D[k, j, m + 2] - D[k, j, m + 1]
    return _limit1(prev, cur, nxt, m == 1, m == nx2 - 3)


@njit(cache=True, inline='always')
def _limy(D, k, m, i, ny2):
    if m <= 0 or m >= ny2 - 2:
        return 0.0
    prev = D[k, m, i] - D[k, m - 1, i]
    cur = D[k, m + 1, i] - D[k, m, i]
    nxt = D[k, m + 2, i] - D[k, m + 1, i]
    return _limit1(prev, cur, nxt, m == 1, m == ny2 - 3)


@njit(cache=True)
def _shasta_nb(U, O, T, D, F, G, P, dx, dy, dt, gamma, use_limiter):
    ny2 = U.shape[1]
    nx2 = U.shape[2]
    nu = 0.5 * (dt / dx) * (1.0 - dt / dx)
    if nu < 1.0 / 12.0:
        nu = 1.0 / 12.0

    _maccormack_nb(U, T, F, G, P, dx, dy, dt, gamma, 0.0)

    for k in range(4):
        for j in range(1, ny2 - 1):
            for i in range(1, nx2 - 1):
                lapx = T[k, j, i + 1] - 2.0 * T[k, j, i] + T[k, j, i - 1]
                lapy = T[k, j + 1, i] - 2.0 * T[k, j, i] + T[k, j - 1, i]
                D[k, j, i] = T[k, j, i] + nu * (lapx + lapy)
    _apply_bc_nb(D)

    for k in range(4):
        for j in range(1, ny2 - 1):
            for i in range(1, nx2 - 1):
                if use_limiter:
                    dxl = _limx(D, k, j, i - 1, nx2)
                    dxr = _limx(D, k, j, i, nx2)
                    dyd = _limy(D, k, j - 1, i, ny2)
                    dyu = _limy(D, k, j, i, ny2)
                else:
                    dxl = D[k, j, i] - D[k, j, i - 1]
                    dxr = D[k, j, i + 1] - D[k, j, i]
                    dyd = D[k, j, i] - D[k, j - 1, i]
                    dyu = D[k, j + 1, i] - D[k, j, i]
                O[k, j, i] = D[k, j, i] - nu * ((dxr - dxl) + (dyu - dyd))
    _apply_bc_nb(O)


@njit(cache=True)
def _max_signal_nb(U, dx, dy, gamma):
    ny2 = U.shape[1]
    nx2 = U.shape[2]
    mx = 0.0
    for j in range(1, ny2 - 1):
        for i in range(1, nx2 - 1):
            r = U[0, j, i]
            if r > 0.0:
                inv = 1.0 / r
                uu = U[1, j, i] * inv
                vv = U[2, j, i] * inv
                pp = (gamma - 1.0) * (U[3, j, i] - 0.5 * (U[1, j, i] * uu + U[2, j, i] * vv))
                if pp < 0.0:
                    pp = 0.0
                a = (gamma * pp * inv) ** 0.5
                s = abs(uu) / dx + abs(vv) / dy + a * (1.0 / dx + 1.0 / dy)
                if s > mx:
                    mx = s
    return mx


@njit(cache=True)
def _is_physical_nb(U, gamma):
    ny2 = U.shape[1]
    nx2 = U.shape[2]
    for j in range(1, ny2 - 1):
        for i in range(1, nx2 - 1):
            r = U[0, j, i]
            if not (r > 1.0e-12):
                return False
            inv = 1.0 / r
            uu = U[1, j, i] * inv
            vv = U[2, j, i] * inv
            pp = (gamma - 1.0) * (U[3, j, i] - 0.5 * (U[1, j, i] * uu + U[2, j, i] * vv))
            if not (pp > 1.0e-12):
                return False
    return True


def _add_ghost(U_phys):
    _, ny, nx = U_phys.shape
    out = np.zeros((4, ny + 2, nx + 2), dtype=U_phys.dtype)
    out[:, 1:-1, 1:-1] = U_phys
    return out


def _strip_ghost(U_ghost):
    return U_ghost[:, 1:-1, 1:-1].copy()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def post_shock(mach, gamma=GAMMA):
    a = float(np.sqrt(gamma))
    rho1 = (gamma + 1.0) * mach ** 2 / ((gamma - 1.0) * mach ** 2 + 2.0)
    p1 = (2.0 * gamma * mach ** 2 - (gamma - 1.0)) / (gamma + 1.0)
    u1 = (2.0 * a / (gamma + 1.0)) * (mach - 1.0 / mach)
    return rho1, u1, p1


def init(nx, ny):
    x = np.linspace(0.0, LX, nx)
    y = np.linspace(0.0, LY, ny)
    rho1, u1, p1 = post_shock(MACH)
    rho = np.full((ny, nx), GAS_RHO)
    u = np.zeros((ny, nx))
    v = np.zeros((ny, nx))
    p = np.full((ny, nx), GAS_P)
    left = x < X0
    rho[:, left] = rho1
    u[:, left] = u1
    p[:, left] = p1
    X, Y = np.meshgrid(x, y)
    bubble = (X - BUBBLE_XC) ** 2 + Y ** 2 < BUBBLE_R ** 2
    rho[bubble] = BUBBLE_RHO
    return x, y, rho, u, v, p


def advance(x, y, rho, u, v, p, method, t_end, snap_times=None):
    gamma = GAMMA
    dx = x[1] - x[0]
    dy = y[1] - y[0]
    U = _add_ghost(prim2cons(rho, u, v, p, gamma))
    _apply_bc_nb(U)
    # pre-allocate every work buffer ONCE (no per-step allocation)
    U1 = np.empty_like(U)
    F = np.empty_like(U)
    G = np.empty_like(U)
    P = np.empty_like(U)
    T = np.empty_like(U)
    D = np.empty_like(U)
    time = 0.0
    steps = 0
    snapshots = []
    snap_idx = 0
    if snap_times is not None and len(snap_times) > 0:
        snapshots.append((0.0, rho.copy()))
    while time < t_end - 1e-14:
        if not _is_physical_nb(U, gamma):
            return _strip_ghost(U), time, steps, False, snapshots
        sig = _max_signal_nb(U, dx, dy, gamma)
        dt = min(CFL / sig, t_end - time)
        if method == "shasta":
            _shasta_nb(U, U1, T, D, F, G, P, dx, dy, dt, gamma, True)
        else:
            _maccormack_nb(U, U1, F, G, P, dx, dy, dt, gamma, VISCOSITY_B)
        if not _is_physical_nb(U1, gamma):
            return _strip_ghost(U1), time + dt, steps + 1, False, snapshots
        U, U1 = U1, U
        time += dt
        steps += 1
        if snap_times is not None:
            while snap_idx < len(snap_times) and time >= snap_times[snap_idx] - 1e-14:
                rho_snap = np.ascontiguousarray(_strip_ghost(U)[0])
                snapshots.append((time, rho_snap))
                snap_idx += 1
    return _strip_ghost(U), time, steps, True, snapshots


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_flow_field(results, x, y, out):
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.2), constrained_layout=True)
    for ax, (method, U, time) in zip(axes, results):
        rho = U[0]
        cf = ax.pcolormesh(x, y, rho, cmap="magma", shading="auto")
        fig.colorbar(cf, ax=ax, shrink=0.8, label=r"$\rho$")
        ax.contour(x, y, rho, levels=np.linspace(float(rho.min()), float(rho.max()), 21),
                   colors="cyan", linewidths=0.4, alpha=0.6)
        ax.set_title(f"{method}  (t = {time:.3g})")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_aspect("equal")
    fig.suptitle(f"Shock (M={MACH}) / semicircular bubble (rho=1/3) at t_max", fontsize=13)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_evolution(snapshots, x, y, out, method):
    n = len(snapshots)
    cols = min(n, 5)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows),
                             squeeze=False, constrained_layout=True)
    rho_min = min(s.min() for _, s in snapshots)
    rho_max = max(s.max() for _, s in snapshots)
    for k, (t, s) in enumerate(snapshots):
        ax = axes[k // cols][k % cols]
        ax.pcolormesh(x, y, s, cmap="magma", shading="auto", vmin=rho_min, vmax=rho_max)
        ax.set_title(f"t = {t:.3g}", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal")
    for k in range(n, rows * cols):
        axes[k // cols][k % cols].axis("off")
    fig.suptitle(f"{method}: density evolution", fontsize=13)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_profiles(profiles, x, out):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2), constrained_layout=True)
    for method, rho_x, p_x in profiles:
        axes[0].plot(x, p_x, lw=1.3, label=method)
        axes[1].plot(x, rho_x, lw=1.3, label=method)
    axes[0].set_title(rf"Pressure $P(x)$ along wall, t = {T_PROFILE}")
    axes[1].set_title(rf"Density $\rho(x)$ along wall, t = {T_PROFILE}")
    for ax in axes:
        ax.set_xlabel("x")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=8)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="2D shock / semicircular-bubble interaction (numba)")
    ap.add_argument("--nx", type=int, default=2000)
    ap.add_argument("--ny", type=int, default=1000)
    ap.add_argument("--t-end", type=float, default=T_END)
    ap.add_argument("--frames", type=int, default=N_FRAMES)
    ap.add_argument("--methods", nargs="+", choices=["shasta", "maccormack_viscous", "both"],
                    default=["both"])
    ap.add_argument("--no-show", action="store_true")
    ap.add_argument("--output-dir", type=Path, default=Path("outputs_shock_bubble"))
    args = ap.parse_args()

    methods = list(METHODS) if args.methods == ["both"] else args.methods
    x, y, rho, u, v, p = init(args.nx, args.ny)

    # warm up the JIT (compile once, then run)
    t0 = time.time()
    Uw = _add_ghost(prim2cons(rho, u, v, p, GAMMA))
    _apply_bc_nb(Uw)
    Uw1 = np.empty_like(Uw)
    Fw = np.empty_like(Uw)
    Gw = np.empty_like(Uw)
    Pw = np.empty_like(Uw)
    Tw = np.empty_like(Uw)
    Dw = np.empty_like(Uw)
    _max_signal_nb(Uw, x[1] - x[0], y[1] - y[0], GAMMA)
    _maccormack_nb(Uw, Uw1, Fw, Gw, Pw, x[1] - x[0], y[1] - y[0], 1e-6, GAMMA, VISCOSITY_B)
    _shasta_nb(Uw, Uw1, Tw, Dw, Fw, Gw, Pw, x[1] - x[0], y[1] - y[0], 1e-6, GAMMA, True)
    print(f"JIT warm-up done ({time.time() - t0:.1f}s)")

    snap_times = np.linspace(0.0, args.t_end, args.frames)

    results = []
    profiles = []
    evolution_done = False
    for method in methods:
        t0 = time.time()
        U, t_final, steps, stable, snaps = advance(x, y, rho, u, v, p, method, args.t_end,
                                                   snap_times=snap_times)
        print(f"{method:22s} stable={stable} steps={steps} t={t_final:.5f} "
              f"({time.time() - t0:.1f}s)")
        if not stable:
            print(f"  -> {method} failed; skipping its figures.")
            continue
        results.append((method, U, t_final))
        if not evolution_done:
            plot_evolution(snaps, x, y, args.output_dir / "evolution.png", method)
            evolution_done = True
        if args.t_end >= T_PROFILE - 1e-12:
            U_p, _, _, stable_p, _ = advance(x, y, rho, u, v, p, method, T_PROFILE)
            if stable_p:
                rho_p = U_p[0]
                p_p = (GAMMA - 1.0) * (U_p[3] - 0.5 * (U_p[1] ** 2 + U_p[2] ** 2) / np.maximum(U_p[0], EPS))
                profiles.append((method, rho_p[0, :].copy(), p_p[0, :].copy()))

    if results:
        plot_flow_field(results, x, y, args.output_dir / "flow_field.png")
        print("flow field saved")
    if profiles:
        plot_profiles(profiles, x, args.output_dir / "profiles.png")
        print("profiles saved")


if __name__ == "__main__":
    main()
