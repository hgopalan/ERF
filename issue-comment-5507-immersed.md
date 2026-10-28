## Same ridge with immersed forcing

I ran the same 51° ridge with `erf.terrain_type = ImmersedForcing` on a flat mesh. Grid (4 m), anelastic MidPoint, FFT, Upwind_3rd and `erf.cfl = 0.3` are unchanged. The ground is raised 8 m so that two solid cells sit under it, as in the existing immersed forcing tests. The inflow and sounding files are shifted up by the same 8 m.

Deck changes from the RANS case in the issue:

```
erf.terrain_type      = ImmersedForcing
zlo.type              = "NoSlipWall"   # inside the solid
erf.if_use_most       = true
erf.if_z0             = 0.01
erf.if_implicit_drag  = true
erf.if_wall_form      = fraction_stress
erf.if_wall_tke       = true
eb2.cover_multiple_cuts = 1
# second run only:
erf.if_implicit_projection = true
```

![Immersed forcing on the 51 degree ridge](https://raw.githubusercontent.com/hgopalan/ERF/8289a5cb270ee1e86cbafa076955add1a45851e7/tf51_immersed.png)

| Run | Reaches | Lowest u within 40 m of the ground | θ (uniform 300 K at the start) |
|---|---|---|---|
| Terrain-fitted, k-equation RANS | stops at 45 s | grows without bound | 300 K until the abort |
| Immersed, RANS, form 7 | 150 s | levels off at −3.3 m/s | 263–350 K over all cells; 267–316 K in cells whose centre is above the ground |
| Immersed, RANS, form 7, `erf.if_implicit_projection = true` | 150 s | levels off at −3.3 m/s | 300 K everywhere |
| Immersed, inviscid | 60 s | −5.6 m/s | 283–331 K |
| Immersed, inviscid, `erf.if_implicit_projection = true` | 60 s | −5.8 m/s | 300 K everywhere |

**The ridge runs with immersed forcing.** A separation bubble forms behind the crest, moves downstream and stops growing. This is the same ridge, inflow and solver that blow up on the terrain-fitted mesh.

**θ with the default projection.** With `erf.if_implicit_projection = false` (the default), θ in this neutral case drifts in the cut cells on the windward slope and near the crest, and it reaches the fluid above them (up to 18 K, 4–8 m above the ground, in the inviscid run). Far from the ridge θ stays at 300 K. With the drag inside the projection (`erf.if_implicit_projection`, from #4926 and #5341), θ stays at 300 K to all printed digits, and the velocity is almost unchanged (−5.8 against −5.6 m/s inviscid, −3.3 in both RANS runs). The step counts are close (1245 against 1225 steps to 150 s).

My reading is that the drag applied after the projection leaves the advecting velocity not divergence-free in the cut cells, so a uniform scalar does not stay uniform. I have not traced this in the code. It is a separate point from the terrain-fitted blow-up, and it may deserve its own issue.

## How STEER handles steep slopes

STEER (`erf-model/steer`, formerly GUST) is a steady solver, so it cannot show a growth in time. It has not run this ridge. Its own tests:

- **Terrain-following mesh:** steady on a 51° round butte (`Terrain_Shapes_3D`), on a 67° cliff (`Rampart_2D`), and on Bolund.
- **2-D ridge across the whole domain** (`ridge_2d`, at 32°, 51° and 67°): it does not settle, and the cause is not known. It fails at 32° too, which this ERF case does not, so it may be a different problem.
- **Cross term at cut cells:** on STEER's sloping hybrid mesh, the slope term −z_x ∂p/∂z of the x-face pressure gradient once took vertical differences across the solid boundary. That gave a force about 30 times too large and turned the flow round in the cut cells (`docs/immersed_terrain.rst`, "Pressure in the solid").

The energy budget above shows that the horizontal pressure gradient in the first row feeds the jet. So the cross-metric pressure term in the first cell above the ground is where I would look next on the terrain-fitted mesh. I have not checked this.
