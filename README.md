# 2D Euler Equations Numerical Solver

A two-dimensional finite-difference solver for the inviscid Euler equations, built directly on top of the [1D Lax-Friedrichs repository](https://github.com/WangBo663/Lax-Friedrichs). The same six initial/boundary-value tests as the 1D reference are kept so every scheme can be compared head-to-head against it, plus four 2D problems (three Liska & Wendroff Riemann cases and the homework Case 18). A one-cell ghost layer extends each scheme to a rectangular 2D domain without rewriting the time-marching loop.

Four numerical schemes are implemented in one file (`Euler2D.py`):

| Scheme | `method` flag | Description |
| --- | --- | --- |
| Lax–Friedrichs | `lax_friedrichs` | First-order, highly dissipative but unconditionally stable |
| MacCormack | `maccormack` | Predictor–corrector, equations (38)–(39), no artificial viscosity |
| MacCormack + artificial viscosity | `maccormack_viscous` | Adds equations (41)–(42) to the corrector |
| SHASTA / FCT | `shasta` | Strong diffusion followed by limited anti-diffusion, equations (43), (44) and (46) |

The MacCormack artificial viscosity and SHASTA are adapted from the comparative study of computational methods in cosmic gas dynamics by van Albada, van Leer and Roberts. The 2D extension is the textbook splitting: transport, diffusion and anti-diffusion in x, then in y, on a single `(4, ny+2, nx+2)` conservative array with a 1-cell ghost layer.

## Equations

The conservative vector has four components in 2D:

    U = (rho, rho*u, rho*v, E)
    dU/dt + dF/dx + dG/dy = 0

with the fluxes

    F = (rho*u,        rho*u^2 + p,  rho*u*v,      (E+p)*u)
    G = (rho*v,        rho*u*v,      rho*v^2 + p,  (E+p)*v)

and the equation of state `E = p/(gamma-1) + 0.5*rho*(u^2 + v^2)` with `gamma = 1.4`. The 2D CFL condition is

    dt <= cfl / (|u|/dx + |v|/dy + a*(1/dx + 1/dy))

where `a = sqrt(gamma*p/rho)` is the local sound speed. Artificial viscosity in x and y follows the paper's recipe:

    D_i = b * dt/dx * [nu_{i+1/2} (U_{i+1} - U_i) - nu_{i-1/2} (U_i - U_{i-1})],  nu_{i+1/2} = |u_{i+1} - u_i|

with `b` a dimensionless constant of order unity.

## Test cases

The 2D code keeps the same six initial-boundary-value tests as the 1D reference — so switching `--test N` reproduces the 1D plot in 2D — and adds four 2D problems (tests 7-10). Every test has its own default grid, CFL and end time.

| # | Name | Domain | BC | Default `(nx, ny, cfl, t_end, mach)` |
| --- | --- | --- | --- | --- |
| 1 | Stationary shock | [-0.5, 0.5] x [-0.5, 0.5] | none | `(300, 75, 0.4, 0.20, 2.0)` |
| 2 | Moving shock | [-0.5, 0.5] x [-0.5, 0.5] | none | `(300, 75, 0.4, 0.35/(M*sqrt(gamma)), 2.0)` |
| 3 | Sod shock tube | [-0.5, 0.5] x [-0.5, 0.5] | none | `(300, 75, 0.4, 0.20, --)` |
| 4 | Mach=2 reflection from a wall | [-0.5, 0.5] x [-0.5, 0.5] | right | `(300, 75, 0.4, 0.5/C + 0.3/Wr, 2.0)` |
| 5 | Explosion between two walls | [-0.5, 0.5] x [-0.5, 0.5] | both | three runs at `t_end = 0.01, 0.1, 0.2`, `nx = 200, ny = 50` |
| 6 | Shu–Osher entropy-wave interaction | [0, 1] x [0, 1] | none | `(300, 30, 0.4, 0.178, --)` |

Tests 7-9 are genuine 2D Riemann problems taken from Liska & Wendroff (2001), test 10 is the homework Case 18, and test 11 is the Noh problem (see below).

| # | Name | Domain | BC | Default `(nx, ny, cfl, t_end)` |
| --- | --- | --- | --- | --- |
| 7 | Liska & Wendroff case 3 (S,S,S,S) | [0, 1]² | none | `(400, 400, 0.9, 0.3)` |
| 8 | Liska & Wendroff case 4 (S,S,S,S) | [0, 1]² | none | `(400, 400, 0.9, 0.25)` |
| 9 | Implosion diamond | [0, 0.3]² | all | `(400, 400, 0.4, 0.045)` — late stage `T = 2.5` |
| 10 | **Homework Case 18** (four-quadrant shock + contact) | [0, 1]² | none | `(400, 400, 0.4, 0.2)` |
| 11 | **Noh problem** (γ = 5/3 implosion) | [0, 1]² | noh | `(400, 400, 0.4, 2.0)` |

End times for tests 2 and 4 are derived from the Rankine–Hugoniot relations (`shock_relations` in `Euler2D.py`), so the wave configuration is the intended one for any Mach number. With `rho = p = 1` ahead of the shock, the incident shock speed is `C = M*sqrt(gamma)`, the wall sits at `x = 0.5`, and the reflected shock travels back at speed `Wr = rho2*u2/(rho5-rho2)`:

    t_test_2 = 0.35 / C
    t_test_4 = 0.5  / C + 0.3 / Wr

For `M = 2` this gives `t_test_2 = 0.1479` and `t_test_4 = 0.4648` — the 1D README's Test 4 value. A fixed `t = 0.2` would be shorter than the 0.211 the shock needs to reach the wall, so no reflection would occur at all.

### Test 10 — homework Case 18 (a custom four-quadrant Riemann problem)

This is the assignment's own problem (no reference figure in the Liska & Wendroff paper). Like cases 3 and 4, it is a four-quadrant Riemann problem on the unit square `[0,1]²`: a vertical **Mach-3 shock** sits on `x = 0.5` (left column = post-shock state) and a horizontal **contact discontinuity** sits on `y = 0.5` in the right column:

| Quadrant | rho | p | u | v |
| --- | --- | --- | --- | --- |
| NW / SW (`x < 0.5`) | 3.85714 | 10.33333 | 2.62937 | 0 |
| NE (`x > 0.5, y > 0.5`) | 1 | 1 | 0 | 0 |
| SE (`x > 0.5, y < 0.5`) | 1/3 | 1 | 0 | 0 |

The post-shock state follows from the Rankine–Hugoniot relations for a Mach-3 shock running into gas at `rho = 1, p = 1` (with `a = sqrt(gamma)`):

    rho_1 = (gamma+1) M^2 / ((gamma-1) M^2 + 2)    = 3.85714
    p_1   = (2 gamma M^2 - (gamma-1)) / (gamma+1)  = 10.33333
    u_1   = (2 a / (gamma+1)) (M - 1/M)            = 2.62937

Boundary conditions are zero-gradient (outflow) on all four sides, exactly as for cases 3 and 4 — there is no wall. The default run uses a **400×400** grid and `T = 0.2`; use `--case18-nx 400 1000` to run the two resolutions and produce the grid-convergence comparison.

```bash
py ./Euler2D.py --test 10 --method all --no-show
```

### Test 11 — Noh problem (Liska & Wendroff sec. 4.5)

A classic strong-shock test for an ideal gas with **γ = 5/3**.  Cold gas
(`p = 1e-6`) at unit density flows radially inward toward the origin at unit
speed; an infinite-strength circular shock reflects from the origin.  On the
quadrant `[0,1]²`:

- initial state: `rho = 1`, `p = 1e-6`, `u = -x/r`, `v = -y/r` (with `r = sqrt(x²+y²)`);
- boundaries: reflecting (symmetry) at `x = 0` and `y = 0`, exact inflow
  (`rho = 1 + t/r`, `u = -x/r`, `v = -y/r`, `p = 1e-6`) at `x = 1` and `y = 1`;
- exact solution: shock at `r = t/3`; behind it `rho = 16`, `p = 16/3`, `u = 0`;
  ahead of it `rho = 1 + t/r`.

The default run is 400×400 to `T = 2`.  **This is the hardest case in the
suite**: the near-zero internal energy means only `lax_friedrichs` survives; the
MacCormack family all fail within one step (negative pressure), matching the
paper's remark that CFLF (Lax–Friedrichs) was best among its ten schemes.

```bash
py ./Euler2D.py --test 11 --method all --no-show
```

### Boundary tag per test

The 1D code applies per-test rules in a single `apply_bc`; the 2D code mirrors those rules with a per-test tag so changing one test's boundary never silently mutates another test's:

| Tag | Meaning | Used by |
| --- | --- | --- |
| `none` | zero-gradient on every side | tests 1, 2, 3, 6, 7, 8, 10 |
| `right` | reflecting wall on the right edge only | test 4 |
| `both` | reflecting walls on both edges in x | test 5 |
| `all` | reflecting walls on all four sides | test 9 (implosion) |
| `noh` | reflecting at x=0/y=0, exact inflow at x=1/y=1 | test 11 (Noh) |

A reflecting wall inverts the normal momentum in the ghost cell (`U[1, :, 0] = -U[1, :, 1]` for the left wall, the opposite index for the right wall; `U[2, 0, :] = -U[2, 1, :]` for the `all` tag's y walls) and copies the density, the tangential momentum and the energy. This is the 2D analogue of the 1D `if test_case in (4, 5): U[:, -1] = U[:, -2]; U[1, -1] = -U[1, -2]` rule.

## Quick start

Requires `numpy` and `matplotlib`:

```bash
pip install numpy matplotlib
```

Run directly. The program prompts for a test number (`1`-`11`, press Enter for the default `3`), then saves a PNG and opens a plot window when the computation finishes:

```bash
python Euler2D.py
```

Reproducible batch runs use the same flags as the 1D reference:

```bash
python Euler2D.py --test 4 --method all --nx 300 --cfl 0.4
python Euler2D.py --test 3 --method shasta
python Euler2D.py --test 5 --method lax_friedrichs --nx 200 --t-end 0.01 0.1 0.2
```

Several end times produce one block of plots per time, three columns per block. The `outputs/` directory holds the comparison CSV and PNG for each test:

```
outputs/
  test1_comparison.png
  test1_comparison.csv
  test2_comparison.png
  test2_comparison.csv
  test3_comparison.png
  test3_comparison.csv
  test4_comparison.png
  test4_comparison.csv
  test5_comparison.png
  test5_comparison.csv
  test6_comparison.png
  test6_comparison.csv
  test7_comparison.png
  test7_comparison.csv
  test8_comparison.png
  test8_comparison.csv
  test9_comparison.png
  test9_comparison.csv
  test10_comparison_nx300.png    (Case 18, 300x300 grid)
  test10_comparison.csv
  all_tests_overview.png   (regenerated by the post-test summary below)
```

The default matplotlib backend is `Agg` (no GUI window, just save the figure), so batch runs do not block. Pass `--show` to switch to `TkAgg` (or `Qt5Agg` if PyQt is installed) and pop up each figure for inspection.

## Command per test

Each test has its own useful configuration. The commands below use the 2D defaults that suit the corresponding wave pattern, mirroring the 1D README.

**Test 1, stationary shock.** Compare all schemes against the theoretical post-shock Mach number:

```bash
py ./Euler2D.py --test 1 --method all --nx 300 --cfl 0.4
```

**Test 2, moving shock.** Compare the computed shock speed with theory:

```bash
py ./Euler2D.py --test 2 --method all --nx 300 --cfl 0.4
```

**Test 3, Sod shock tube.** A single scheme reproduces the original marker plots:

```bash
py ./Euler2D.py --test 3 --method shasta
```

Comparing all four schemes shows that the bare MacCormack fails here — the pressure goes negative at step 12, while the other three survive:

```bash
py ./Euler2D.py --test 3 --method all --nx 300 --cfl 0.4 --b 1.0
```

**Test 4, shock reflection from a wall.** The CFL number and the end time default to the values this reflection needs:

```bash
py ./Euler2D.py --test 4 --method all --nx 300 --b 1.0
```

Other Mach numbers reuse the same command, since the end time follows from the shock relations:

```bash
py ./Euler2D.py --test 4 --method all --nx 300 --mach 10
```

**Test 5, explosion near a wall.** Three end times give the nine-panel figure of the time evolution:

```bash
py ./Euler2D.py --test 5 --method lax_friedrichs --nx 200 --t-end 0.01 0.1 0.2
```

**Test 6, Shu–Osher.** The 2D grid uses `nx = 300, ny = 30` by default (the 1D `nx = 10000` would need ~16 GB of RAM in 2D); the entropy waves are still visible at this resolution:

```bash
py ./Euler2D.py --test 6 --method lax_friedrichs --cfl 0.4
```

A second-order scheme on the same grid resolves the waves at full amplitude:

```bash
py ./Euler2D.py --test 6 --method shasta --cfl 0.4
```

**Test 7-9, the Liska & Wendroff 2D Riemann problems.** Each test is a genuine 2D problem with four quadrant states; the figures use the paper's presentation (pressure colour map, density contours, velocity arrows):

```bash
py ./Euler2D.py --test 7 --method lax_friedrichs --nx 400 --ny 400
py ./Euler2D.py --test 8 --method lax_friedrichs --nx 400 --ny 400
py ./Euler2D.py --test 9 --method lax_friedrichs --nx 400 --ny 400
```

The default is the paper's 400×400 resolution. The implosion's late stage (the jet along the axes) needs `--t-end 2.5`.

**Test 10, homework Case 18.** A four-quadrant shock + contact Riemann problem (see above). One picture per resolution, so a finer second run never overwrites the first:

```bash
py ./Euler2D.py --test 10 --method all --no-show
```

**Test 11, Noh problem.** The hardest case; only Lax–Friedrichs survives:

```bash
py ./Euler2D.py --test 11 --method all --no-show
```

**Viscosity sweep for tests 7 / 9 / 10.** Compare `maccormack_viscous` with
several `b` values side by side:

```bash
py ./Euler2D.py --test 7  --b-sweep 1.0 0.5 0.1 0.05 2.0 --no-show
py ./Euler2D.py --test 9  --b-sweep 1.0 0.5 0.1 0.05 2.0 --no-show
py ./Euler2D.py --test 10 --b-sweep 1.0 0.5 0.1 0.05 2.0 --no-show
```

produces

```
outputs/test10_comparison_nx400.png
outputs/test10_comparison_nx1000.png
outputs/test10_grid_convergence.png
outputs/test10_comparison.csv
```

**Choosing the artificial-viscosity coefficient.** The scan reports the value of `b` selected for the given test:

```bash
py ./Euler2D.py --test 3 --method maccormack_viscous --nx 300 --cfl 0.4 --scan-viscosity
```

**Effect of the SHASTA limiter.** Switching it off reproduces the unlimited case discussed in the paper:

```bash
py ./Euler2D.py --test 3 --method shasta --nx 300 --cfl 0.4 --no-limiter
```

**Regenerating the six-test summary figure.** After running tests 1 through 6 individually with `--no-show`, the post-processing step in `Euler2D.py --summary` writes `outputs/all_tests_overview.png`, a 3x2 grid of `rho(x)`, `u(x)`, `p(x)` snapshots with the per-test parameters annotated. This overview covers the six 1D-derived tests only — tests 7-10 are genuine 2D problems and have their own per-test figures in `outputs/`:

```bash
py ./Euler2D.py --test 1 --no-show
py ./Euler2D.py --test 2 --no-show
py ./Euler2D.py --test 3 --no-show
py ./Euler2D.py --test 4 --no-show
py ./Euler2D.py --test 5 --no-show
py ./Euler2D.py --test 6 --no-show
```

On Windows PowerShell the same loop is:

```powershell
1..6 | ForEach-Object { py ./Euler2D.py --test $_ --no-show }
```

On macOS / Linux:

```bash
for n in 1 2 3 4 5 6; do python Euler2D.py --test $n --no-show; done
```

## Command-line options

| Flag | Default | Meaning |
| --- | --- | --- |
| `--test` | prompt | test number 1-10; prompts interactively when omitted |
| `--method` | `all` | one of `lax_friedrichs`, `maccormack`, `maccormack_viscous`, `shasta`, `all` |
| `--nx` | per-test | number of x grid points |
| `--ny` | per-test | number of y grid points |
| `--cfl` | `0.4` | CFL number; the 2D bare MacCormack needs a smaller step than the 1D convective limit (it still fails at 0.4, just later) |
| `--t-end` | per-test | one or more final times; defaults are derived from the shock relations |
| `--mach` | per-test | Mach number for tests 1, 2 and 4 |
| `--b` | `1.0` | artificial-viscosity coefficient of equation (41) |
| `--b-sweep` | off | tests 7/9/10 only: run `maccormack_viscous` for each listed `b` and plot them side by side |
| `--case18-mode` | `contact` | deprecated; kept for backward compatibility and ignored (Case 18 is a fixed four-quadrant problem) |
| `--case18-nx` | `400` | test 10 only: list of square grid sizes; more than one additionally writes `test10_grid_convergence.png` |
| `--scan-viscosity` | off | scan `b in [0, 0.2, 0.5, 1.0, 1.5, 2.0]` and select the best physical case |
| `--no-limiter` | off | switch the SHASTA limiter off, reproducing the unlimited case discussed in the paper |
| `--no-show` | off | save the figure without opening a window, suitable for batch runs |
| `--show` | off | force the interactive `TkAgg` backend and pop up each figure |
| `--output-dir` | `outputs` | directory for the comparison CSV and PNG |

## Main numerical results

The diagnostics reproduce the theoretical values. For test 4 at `M = 2` the theory gives `P_w = 15`, `rho_w = 6` and `Delta P = 4`:

| Scheme | P_w | Delta P | rho_w | u_w |
| --- | ---: | ---: | ---: | ---: |
| `lax_friedrichs` | 14.96 | 3.999 | 5.94 | -0.0000 |
| `maccormack` | 15.00 | 3.999 | 6.03 | -0.0000 |
| `maccormack_viscous` | 15.00 | 3.999 | 6.16 | -0.0000 |
| `shasta` | 15.00 | 4.000 | 5.95 | -0.0000 |

For test 1 at `M = 2` the post-shock Mach number is `0.5774`; `maccormack` gives `0.5774`, while `lax_friedrichs` gives `0.5737` and `maccormack_viscous` gives `0.5766`, reflecting their stronger dissipation.

Stability on the 2D test suite (per-test default CFL: `0.4` for tests 1-6, 9, 10, 11; `0.9` for tests 7 and 8; `b = 1.0`):

| Test | LF | MC | MC_visc | SHASTA |
| --- | :---: | :---: | :---: | :---: |
| 1 | stable | stable | stable | stable |
| 2 | stable | stable | stable | stable |
| 3 | stable | **fails** (step 12) | stable | stable |
| 4 | stable | stable | stable | stable |
| 5 | stable | **fails** (step 20) | stable | stable |
| 6 | stable | stable | stable | stable |
| 7 | stable | **fails** (step 50) | stable | stable |
| 8 | stable | stable | stable | stable |
| 9 | stable | **fails** (step 6) | stable | stable |
| 10 | stable | **fails** | stable | stable |
| 11 | stable | **fails** (step 1) | **fails** (step 1) | **fails** (step 1) |

**42 / 52** combinations are stable (11 tests x 4 schemes, with test 5 contributing three end times, so 52 runs in total; each test uses its own default CFL). Every remaining instability is the bare `maccormack` scheme (except on the Noh problem, where `maccormack_viscous` and `shasta` also fail), and the failing cases do not share a single mechanism — see "Why the bare MacCormack fails" below for the measurements. In every failure the *pressure* goes negative first while the density stays positive; Lax–Friedrichs and `maccormack_viscous` survive every test in the suite, and SHASTA survives every test as well.

**SHASTA now survives every test in the suite**, because the FCT limiter restores the monotonicity that the bare MacCormack loses at a strong discontinuity. Test 7 (Liska case 3) used to fail at step 18; the cause was the lower clamp on the FCT diffusion factor, not the case itself — see "the clamp on the FCT diffusion factor" below. It now runs to completion in 281 steps.

A "fails" run is terminated by the `is_physical` check (`rho > 0` and `p > 0`); the diagnostic values in the CSV come from the last good step. The Lax–Friedrichs scheme and `maccormack_viscous` survive every test in the suite; that is the practical lower bound of this 2D code base. Test 9 (implosion) previously reported a SHASTA failure as well — that was caused by a boundary bug (the reflecting top and bottom walls did not flip the y-momentum); after the fix SHASTA completes all 253 steps and the flow matches Liska & Wendroff Fig. 29.

### Test 10 results — Case 18 (homework)

Case 18 is a four-quadrant Riemann problem (a Mach-3 shock meeting a `rho = 1/3`
contact), so — like cases 7-9 — it has **no exact solution**; the reference
comparison is the figure: pressure colour map, `dP = 0.1` pressure isolines,
density contours and velocity arrows (the `plot_case18_2d` panel).

The interesting physics happens around the centre `(0.5, 0.5)`: the Mach-3 shock
runs right into `rho = 1` gas in the top half, while the bottom half opens into
the lighter `rho = 1/3` gas, so the shock and the horizontal contact refract and
roll up into a jet. All four sides are open, so the waves leave the domain —
there is no wall in this problem.

With the strong shock the bare `maccormack` scheme fails (negative pressure), as
it does on the other strong-discontinuity tests; `lax_friedrichs`,
`maccormack_viscous` and `shasta` all run to completion. The picture is
reproduced with:

```bash
py ./Euler2D.py --test 10 --method all --no-show
```

**Grid convergence.** The assignment asked for a 300x300 and a 1000x1000
comparison; the default run uses only the 300x300 grid. The comparison can be
brought back on demand, which also writes `outputs/test10_grid_convergence.png`:

```bash
py ./Euler2D.py --test 10 --case18-nx 300 1000 --method lax_friedrichs --no-show
```

Note that the 1000x1000 run needs roughly 25x the wall-clock time of the 300x300
run.

---

### Why `cfl = 0.4` in 2D?

The 1D reference uses `cfl = 0.9` for tests 1, 2, 3, 5 and `cfl = 0.4` only for test 4. In 2D the same MacCormack scheme that runs at `cfl = 0.9` in 1D fails within 6-50 steps on tests 3, 5, 7 and 9. The conservative `cfl = 0.4` is therefore the default for every test whose initial data contains a strong x-discontinuity (1, 2, 3, 4, 5, 6, 9, 10); the two Liska quadrant problems (7 and 8) have no such discontinuity and keep the 1D value `0.9`. The 1D value would only be safe for the `lax_friedrichs` and `maccormack_viscous` runs.

Note that `cfl = 0.4` does **not** fix the bare MacCormack: it only postpones the failure. Sweeping the CFL number on test 3 gives a failure step of 12 at `cfl = 0.4`, 18 at 0.2, 29 at 0.1, 53 at 0.05 and 246 at 0.01 — the product `step * cfl` stays roughly constant, so the failure time scales as `1/cfl`. That is the signature of a scheme with too little dissipation, not of a coupling instability.

### Why the bare MacCormack fails

This section records a diagnosis that overturned an earlier, plausible-looking explanation, so the measurements are given in full.

**The wrong explanation.** An earlier version of this README claimed that the 2D failure comes from the antisymmetric forward/backward sweep treating the y-direction pressure gradient `G[2] = p` at a strong x-discontinuity as a real transverse velocity, and that the artificial viscosity of `maccormack_viscous` suppresses this "spurious transverse mode". Measurements do not support that story:

| Check | Result |
| --- | --- |
| Is `v` non-zero in test 3? | **No — `max abs(v) = 0.000e+00` over the entire run** |
| Are the y-flux differences non-zero in test 3? | **No — `max abs(d/dy G[k]) = 0` for all four components `k`, at every step** |
| Does test 3 still fail with `ny = 2` (essentially 1D)? | **Yes — step 12, identical to `ny = 75`** |
| Does test 3 still fail with the y-momentum frozen (`G[2]` dropped from the update)? | **Yes — step 12, identical** |
| Does test 5 still fail with the y-momentum frozen? | **Yes — step 20, identical** |
| Does test 9 still fail with the y-momentum frozen? | **Yes — step 9** |

Because the field of tests 3 and 5 is uniform in `y`, `G[2] = rho*v^2 + p` is never *differentiated* in `y`: the update term `lam_y * (G[2, 2:] - G[2, 1:-1])` is exactly zero. A flux term that is multiplied by exactly zero cannot produce a transverse velocity.

**What actually happens.** In tests 3 and 5 the bare MacCormack is a pure one-dimensional scheme, and it breaks the *pressure* monotonicity at a strong discontinuity:

| Step | `p_min` after predictor | `p_min` after corrector | `p_min` of `U_prev` |
| ---: | ---: | ---: | ---: |
| 1-6 | 0.100000 | 0.100000 | 0.100000 |
| 7 | 0.100000 | **0.093128** | 0.100000 |
| 8 | 0.086862 | 0.074778 | 0.093128 |
| 9 | 0.058087 | 0.054211 | 0.074778 |
| 10 | 0.027322 | 0.031942 | 0.054211 |
| 11 | -0.005223 | 0.008476 | 0.031942 |
| 12 | -0.040830 | **-0.015956** | 0.008476 |

The predictor is still exact at step 7; the **corrector** is what breaks the bound, and from step 8 on the error has propagated into the predictor as well. The density never leaves its initial range `[0.125, 1.0]` during the whole run — only the pressure decays, monotonically, until it goes negative. Lax–Friedrichs and `maccormack_viscous` keep `p_min = 0.100000` for every one of those steps. The mechanism is the well-known one: the antisymmetric predictor–corrector pair has **no dissipation**, so the overshoot it produces at a strong discontinuity is not damped and accumulates one-sidedly.

**Tests 7 and 9 are different.** They are genuinely two-dimensional, and there the y coupling does matter — but for different reasons in each case:

| Case | `max abs(d/dy G[2])` | Full 2D update | With `lam_y = 0` (pure 1D) |
| --- | ---: | --- | --- |
| 7 (Liska case 3) | 1.30 | fails at step 50 | **stable**, 233 steps |
| 9 (implosion) | 0.86 | fails at step 6 | **fails at step 9** |

For test 7 the y coupling is *required* for the failure: with `lam_y = 0` the run completes in 233 steps. (That is the same step count as the Lax–Friedrichs baseline on this case, but the two are different schemes — the agreement only says that dropping the y coupling is enough to keep this case within the time limit.) The generated transverse velocity is concentrated on the vertical quadrant interface (`max abs(v) = 1.22` on the `x = 1/2` line) and is much weaker on the horizontal one (0.091), and the failure is a pressure failure in a 3x3 cell patch at the centre of the square (`rows 94-96, cols 94-96`). For test 9 the x direction already breaks the scheme on its own — `lam_y = 0` still fails, only three steps later — so the y coupling accelerates an x-direction breakdown rather than causing it.

**Consequence for the fix.** Artificial viscosity repairs all four cases, but only because it adds the dissipation the bare scheme lacks: `maccormack_viscous` needs `b >= 0.05` on test 3 and `b >= 0.1` on tests 5 and 9 to survive, while `b <= 0.01` fails at step 12-13. Since `b` changes the *scheme* rather than fixing a bug, the bare `maccormack` is kept in the suite as a documented reference point, and the SHASTA and Lax–Friedrichs results are what the figures show.

## Repository layout

```
.
├── Euler2D.py              # the only solver file (≈ 1812 lines)
├── .gitignore
├── README.md               # this file
├── 代码导览.md              # Chinese code walkthrough
├── outputs/                # CSV + PNG for each test, committed
│   ├── test1_comparison.png
│   ├── test1_comparison.csv
│   ├── ...
│   ├── test9_comparison.png
│   ├── test9_comparison.csv
│   ├── test10_comparison.png
│   ├── test10_comparison.csv
│   ├── test10_comparison_nx300.png
│   └── all_tests_overview.png
```

The repository is intentionally a single-file solver to keep the diff with the 1D reference as small as possible: every function name, flag name and `default_*` constant is reused from `Lax-Friedrichs.py`, the only new layer is the 1-cell ghost in `apply_ghost_bc` and the `flux_x` / `flux_y` split.

## Differences from the 1D reference

| Aspect | 1D | 2D |
| --- | --- | --- |
| Domain | `[-0.5, 0.5]` (or `[0, 1]` for test 6) | `[-0.5, 0.5] x [-0.5, 0.5]` (or `[0, 1]^2` for test 6) |
| Ghost layer | 1 cell on each end | 1 cell on every side (4 sides) |
| `U` shape | `(3, nx)` | `(4, ny+2, nx+2)` |
| Flux | `F` only | `F` and `G` |
| CFL | `cfl / (|u|/dx + a/dx)` | `cfl / (|u|/dx + |v|/dy + a*(1/dx + 1/dy))` |
| Default `cfl` | `0.9` (1, 2, 3, 5, 6), `0.4` (4) | `0.4` for tests 1-6, 9, 10; `0.9` for tests 7, 8 |
| Default `nx` for test 6 | `10000` | `300` (limited by RAM) |
| Default `ny` | n/a | `max(50, nx//4)`, or `max(20, nx//10)` for test 6 |
| Default `t_end` for test 4 | `0.5/C + 0.3/Wr` | identical formula |
| Boundary tag | implicit in `apply_bc` | explicit per-test `boundary_kind` table |
| Plot output | `rho(x)`, `u(x)`, `p(x)` line plots | same `rho(x)`, `u(x)`, `p(x)` line plots (y-averaged) plus 2D field snapshot |

Everything else — the schemes, the `shock_relations` helper, the `--scan-viscosity` and `--no-limiter` flags — is a 1:1 translation.

## Note on test 4

The shock reflection off the right wall is the 2D code's flagship test. Four independent failure modes were chased before the final passing run:

1. **`boundary_kind(4)` was `"both"`** (left and right walls both reflect). The reflected shock hits the left wall, bounces, and the two waves collide before the right wall sees the reflection. The visible symptom was a monotonically rising `rho(x)` with no second plateau, and `Delta P > 1300` instead of `4`. The fix is a per-test `boundary_kind` table that only test 4 has the `right` tag.

2. **Wrong `t_end` formula.** A first attempt at `0.5/C + 0.5/Wr` gave `t = 1.056`, well after the reflected shock had left the right wall; the density at the wall had already relaxed back. The 1D value `0.5/C + 0.3/Wr = 0.4648` is the correct one and is now hard-coded as the default.

3. **`reflected_speed` was mis-defined as `u2 + rho2*u2/(rho5-rho2)`** (lab-frame correction). The 1D code uses the shock-frame value `rho2*u2/(rho5-rho2)` because `shock_relations` returns the wave speed in the frame where the wall is stationary, not the lab frame. The two formulas differ by `u2`; only the shock-frame value matches the 1D `t_end`.

4. **Visualization bug.** `plot_results_2d` showed a flat-line `p_y` for the y-averaged pressure on a y-uniform 2D field, which was misleading. It now shows `p_y - mean(p_y)`, a quantity at the level of float noise (~1e-16) that confirms the y direction is uniform, as the initial condition requires.

After these four fixes all four schemes give `Delta P in [3.999, 4.000]` for `M = 2`, matching the 1D table to four significant figures.

## Requirements

- Python 3.10+
- `numpy`
- `matplotlib`

`TkAgg` is needed for `--show`. On Windows `tkinter` ships with the standard Python installer; on Linux install `python3-tk` (`apt install python3-tk`); on macOS it ships with the official `python.org` installer.

## Reference

> van Albada, G. D., van Leer, B., & Roberts, W. W. (1982). A comparative study of computational methods in cosmic gas dynamics. *Astronomy and Astrophysics*, 108, 76-84.

Equations (38)-(39): MacCormack predictor–corrector. Equations (41)-(42): MacCormack artificial viscosity. Equations (43), (44), (46): SHASTA strong diffusion and limited anti-diffusion.
