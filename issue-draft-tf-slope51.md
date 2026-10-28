**Title:** Terrain-fitted anelastic: first-cell reversed flow grows without bound on a 51° lee slope

## Summary

A 2D smooth ridge with a 51° maximum slope runs on a terrain-fitted mesh with the anelastic solver. About 50 m behind the crest, the first cell above the ground develops reversed flow. That reversed flow keeps accelerating until the run stops on negative `rho theta`.

The same ridge at 32° stays attached and steady.

The growth does not depend on the time step. It is faster on finer grids. It also occurs with no turbulence model and a free-slip ground, so it does not come from the wall law or the k-equation. The checks below narrow it to the discretization near the ground on the steep slope. They do not identify the term at fault.

Tested on `development` at d1ca2caa8 (2026-12-04), Release, MPI, FFT on, 2 ranks.

![Ridge shape and the terrain-fitted mesh on the lee side](https://raw.githubusercontent.com/hgopalan/ERF/0176363c2d58a9aee1d3e7dc975b73a3d01fc0e6/tf51_terrain_mesh.png)

## Reproducer

This is an inviscid version of the case: no turbulence model and a free-slip ground. It runs to 44 s in a few minutes.

<details><summary>inputs</summary>

```
erf.prob_name = "ABL"
stop_time = 44.0
max_step  = -1
amrex.fpe_trap_invalid = 1

geometry.prob_lo     = 0.0 0.0 0.0
geometry.prob_hi     = 2400.0 4.0 896.0
amr.n_cell           = 600 1 224
amr.max_grid_size    = 150 1 224
amr.blocking_factor  = 1
amr.max_level        = 0
geometry.is_periodic = 0 1 0

erf.terrain_type      = StaticFittedMesh
erf.terrain_file_name = "terrain.txt"
erf.terrain_smoothing = 1
erf.terrain_gamma_m   = 0.3

xlo.type           = "Inflow"
xlo.dirichlet_file = "inflow_profile.txt"
xhi.type           = "Outflow"
zlo.type           = "SlipWall"
zhi.type           = "SlipWall"
zhi.theta_grad     = 0.0

erf.anelastic      = 1
erf.anelastic_type = MidPoint
erf.vert_implicit  = true
erf.use_fft        = true
erf.cfl            = 0.3

erf.init_type           = "input_sounding"
erf.input_sounding_file = "input_sounding"
erf.sounding_type       = "Ideal"

erf.dycore_horiz_adv_type  = "Upwind_3rd"
erf.dycore_vert_adv_type   = "Upwind_3rd"
erf.dryscal_horiz_adv_type = "Upwind_3rd"
erf.dryscal_vert_adv_type  = "Upwind_3rd"

erf.molec_diff_type = "None"
erf.les_type        = "None"
erf.rans_type       = "None"
erf.theta_ref       = 300.0
erf.use_gravity     = true

erf.v            = 1
erf.check_int    = -1
erf.plot_file_1  = plt
erf.plot_per_1   = 2.0
erf.plot_vars_1  = density x_velocity y_velocity z_velocity theta z_phys pert_pres
```
</details>

<details><summary>input_sounding</summary>

```
1000.0 300.0 0.0
0.5000 300.0 0.0 2.00372 0.0
1.0000 300.0 0.0 2.35875 0.0
2.0000 300.0 0.0 2.71377 0.0
3.0000 300.0 0.0 2.92145 0.0
4.0000 300.0 0.0 3.06880 0.0
5.0000 300.0 0.0 3.37210 0.0
7.0000 300.0 0.0 3.54450 0.0
10.0000 300.0 0.0 3.74630 0.0
15.0000 300.0 0.0 3.97280 0.0
20.0000 300.0 0.0 4.12880 0.0
30.0000 300.0 0.0 4.32850 0.0
40.0000 300.0 0.0 4.48750 0.0
45.0000 300.0 0.0 4.54620 0.0
50.0000 300.0 0.0 4.59190 0.0
60.0000 300.0 0.0 4.67090 0.0
80.0000 300.0 0.0 4.84300 0.0
100.0000 300.0 0.0 4.99640 0.0
120.0000 300.0 0.0 5.12120 0.0
160.0000 300.0 0.0 5.39230 0.0
200.0000 300.0 0.0 5.65760 0.0
240.0000 300.0 0.0 5.83030 0.0
280.0000 300.0 0.0 5.91000 0.0
360.0000 300.0 0.0 5.92100 0.0
896.0000 300.0 0.0 5.92100 0.0
```
</details>

<details><summary>inflow_profile.txt (z u v w theta)</summary>

```
0.5000 2.00372 0.0 0.0 300.0
1.0000 2.35875 0.0 0.0 300.0
2.0000 2.71377 0.0 0.0 300.0
3.0000 2.92145 0.0 0.0 300.0
4.0000 3.06880 0.0 0.0 300.0
5.0000 3.37210 0.0 0.0 300.0
7.0000 3.54450 0.0 0.0 300.0
10.0000 3.74630 0.0 0.0 300.0
15.0000 3.97280 0.0 0.0 300.0
20.0000 4.12880 0.0 0.0 300.0
30.0000 4.32850 0.0 0.0 300.0
40.0000 4.48750 0.0 0.0 300.0
45.0000 4.54620 0.0 0.0 300.0
50.0000 4.59190 0.0 0.0 300.0
60.0000 4.67090 0.0 0.0 300.0
80.0000 4.84300 0.0 0.0 300.0
100.0000 4.99640 0.0 0.0 300.0
120.0000 5.12120 0.0 0.0 300.0
160.0000 5.39230 0.0 0.0 300.0
200.0000 5.65760 0.0 0.0 300.0
240.0000 5.83030 0.0 0.0 300.0
280.0000 5.91000 0.0 0.0 300.0
360.0000 5.92100 0.0 0.0 300.0
896.0000 5.92100 0.0 0.0 300.0
```
</details>

<details><summary>make_terrain.py (writes terrain.txt: ridge of height H = 80 m, crest at x = 800 m, half-width 100 m)</summary>

```python
import numpy as np
H = 80.0                                  # 40.0 gives the 32-degree ridge, which stays attached
x = np.arange(-16.0, 2416.0 + 1.0, 2.0)
y = np.array([-16.0, 20.0])
h = np.where(np.abs(x - 800.0) < 100.0, H * np.cos(np.pi * np.abs(x - 800.0) / 200.0)**2, 0.0)
with open("terrain.txt", "w") as f:
    f.write(f"{x.size}\n{y.size}\n")
    f.writelines(f"{v:.6f}\n" for v in x)
    f.writelines(f"{v:.6f}\n" for v in y)
    f.writelines(f"{hv:.6f}\n" for hv in h for _ in y)
```
</details>

The original case is the same ridge with the k-equation RANS model, `zlo.type = "surface_layer"` (`erf.most.z0 = 0.01`) and `erf.wall_dist_type = terrain_height`. It fails the same way and aborts at t = 45.0 s with `RhoTheta is not positive` at cell (216, 0, 16).

## What happens

The table gives the lowest u in the first cell above the ground, from the plotfiles, for the inviscid deck above.

| t (s) | u (m/s) | x (m) |
|---|---|---|
| 28 | +0.04 | — |
| 30 | −0.38 | 866 |
| 34 | −1.91 | 866 |
| 38 | −6.03 | 866 |
| 42 | −22.6 | 862 |

- The reversed flow is one cell deep. The cells above it flow forward: at one face, u is −1.4, +2.1 and +2.9 m/s going up.
- It is about two faces wide along x.
- It runs up the slope, with |w|/|u| ≈ tan 51°.
- θ stays at 300 K, so buoyancy is not involved.
- The inflow is 6 m/s, but the reversed flow reaches −150 m/s before the run stops.

![u on the lee slope at 28, 34, 38 and 42 s](https://raw.githubusercontent.com/hgopalan/ERF/0176363c2d58a9aee1d3e7dc975b73a3d01fc0e6/tf51_u_lee.png)

![Growth of the first-cell reversed flow on three grids](https://raw.githubusercontent.com/hgopalan/ERF/0176363c2d58a9aee1d3e7dc975b73a3d01fc0e6/tf51_growth.png)

## What was checked

Each check below is a restart from a checkpoint at t = 28 s, with one change from the base run. The only exceptions are the grid series, which runs from t = 0, and the operator check.

| Change | Result |
|---|---|
| `erf.cfl` 0.3 → 0.15 | Same growth: not a time-step instability |
| `erf.vert_implicit = false` | Identical |
| `Upwind_5th` momentum advection | Faster growth |
| Free-slip ground, no turbulence model | Faster growth: the wall law and the k-equation damp it |
| `erf.diffusive_dt_limit = true` | Run passes 45 s, then k rises about 100-fold and the reversed flow returns faster |
| `erf.terrain_poisson_solver = gmres_mlmg` | Identical to `gmres_fft` to all printed digits |
| Divergence after each projection (`erf.mg_v = 1`) | Below 1e-8 throughout, so the solver converges |
| Atmosphere at rest on the same mesh, 60 s | u, w and p′ stay exactly zero |
| Grid series, inviscid, from t = 0 | Growth e-folding time: dz 8 m ≈ 6 s, dz 4 m ≈ 3.5 s, dx 2 m ≈ 2.2 s |

dz = 8 m and dx = 2 m give the same terrain drop per cell height (0.63), but they give the slowest and the fastest growth. So cell skew alone does not set it.

## What the budgets show

These come from temporary prints at the growing face. That code is kept locally and can be shared.

- **Momentum budget at the face.** While u goes from −1.4 to −4 m/s, the advection term supplies most of du/dt. Splitting it shows the source is the centered part of the horizontal flux of x-momentum. The upwind corrections and the vertical flux oppose it.
- **Continuity.** The advecting fields (ρu, Ω) are discretely divergence-free, to about 1e-10. For the u control volume, the `avg(rho_u) * avg(ax)` form of the x-face mass flux leaves a residual of only 0.16 % of the advection term.
- **Energy budget over the reversed-flow region** (first-cell row, faces 208 to 218). Over the whole growth, the work done by the horizontal pressure gradient is the main source of kinetic energy, and it grows with the energy. Advection adds energy at first, then removes it.
- **Symmetry of the terrain Poisson operator.** I rebuilt `dJ * L` from the stencils in `ERF_TerrainPoisson_3D_K.H` on a simple terrain-following mesh. ‖A − Aᵀ‖/‖A‖ is 0 on a flat mesh, 0.21 % at 17°, 0.43 % at 32° and 0.94 % at 51°. The asymmetry is spread through the column and peaks near the crest, not in the first cell where the reversed flow grows.

## Slopes in the existing tests

I computed the steepest slope that each test deck's mesh sees (terrain at node spacing). The CTest decks in `Tests/test_files` and the decks in `Exec/RegTests` and `Exec/CanonicalTests` were included. Real-data decks (WRF input, metgrid) were not checked.

| Decks | Steepest slope | Model | Length |
|---|---|---|---|
| CTests: `TerrainHill`, `ObsNudging_Hill`, `ABL_MOST_IMP_DIFF_WOA`, `ParticleWoA` | 33° | compressible | 10–20 steps |
| CTests, anelastic or pseudo-incompressible: `TerrainPoisson_Hill`, `PseudoIncompressible_StratifiedHill`, `AnelasticRayleighSlowImplicit` | 10–12° | anelastic | 6–60 steps |
| `Exec/RegTests/Terrain2d_Cylinder`, `Terrain3d_Hemisphere` (fitted decks, not in CTest) | 57–77° (vertical at the edge) | compressible | thousands of steps |
| `Exec/CanonicalTests/Real_Terrain/Askervein` | 27.5° | anelastic | long |
| `Exec/CanonicalTests/Real_Terrain/Altamont` | 40° on the file grid | compressible | long |

No test runs the anelastic solver on a terrain-fitted mesh steeper than about 28°, or long enough for flow to separate on a steep slope. So the case in this issue is not covered by any test. The steep cylinder and hemisphere decks use the compressible solver; whether they show the same growth was not checked.

## Not checked

- A different discretization of the terrain pressure gradient or of the cross-metric terms. The `gmres_mlmg` option gives the same discretization, so it is not an independent check.
- Compressible levels, other terrain smoothing options (`erf.terrain_smoothing = 0` or `2`), and 3D terrain.
- Slopes between 32° and 51°. The October runs placed the onset of separation on this ridge near 50°.

## Side note

With `zlo.type = "SlipWall"`, `erf.rans_type = "kEqn"`, `erf.dirichlet_k = false` and `erf.wall_dist_type = terrain_height`, the run stops in `poisson_wall_dist` with "No solid boundaries in the computational domain". It is not clear whether the Poisson wall distance should be built at all when `wall_dist_type = terrain_height`. This may belong in its own issue.
