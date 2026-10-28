# Review of `Manuscript_v1_LS.docx`: suggested changes

Reviewed 2026-12-27 against erf-model/FLARE `development` (c90ec68a0), erf-model/ERF `development` (ca691974e) and the arXiv version of the ERF paper (2412.04395v2). The manuscript itself has not been edited.

Equation numbers count the display equations in order, 1 to 37. Sections 5.1 (Verification Tests), 5.2 (Case Studies) and 6 (Conclusions) are empty in this version, so no results were reviewed.

## Summary

| # | Change | Where | Priority |
|---|---|---|---|
| 1 | Name the fire model FLARE. "ERF-Fire" is used 50 times, mostly for things FLARE does | Throughout | Must fix |
| 2 | Cut ERF and AMReX background that is already published. About 2,400 words can become about 800 | 3.1, 3.3, 3.4, 4 | Must fix |
| 3 | Make the described method match the settings used in the comparison runs | 2.1 to 2.4 | Must fix |
| 4 | Correct statements that do not match the FLARE code | 2.1, 2.3, 2.4 | Must fix |
| 5 | Narrow the novelty claims to what differs from WRF-Fire | 1, 2.2, 2.3 | Must fix |
| 6 | State the difference from ERF-LSFIRE | 1 | Should fix |
| 7 | Hold back claims that have no results yet | Abstract, 1 | Should fix |
| 8 | Equation, table, author and reference corrections | Various | Should fix |

---

## 1. Naming: the fire model is FLARE

### What the code says

| Part | Name | Repository | What it does |
|---|---|---|---|
| Atmosphere | ERF | erf-model/ERF | Wind, temperature, moisture, turbulence, terrain |
| Coupling | ERF's fire-atmosphere coupling layer (`Source/FireCoupling`) | erf-model/ERF | Builds the fire grid, averages the fluxes, holds them one step, injects them |
| Fire model | **FLARE**, a fire engine | erf-model/FLARE | Rate of spread, front propagation, fuel consumption, heat and moisture release |

- ERF contains no fire model. Its documentation says a fire engine "plugs into this coupling" and lives in its own repository.
- The coupling layer is shared. LSFIRE is another engine that uses it, so "ERF-Fire" does not identify this model.
- "ERF-Fire" does not appear in the ERF source or documentation. The FLARE README uses it only as the name of a former development branch, retired in October 2026.
- The draft's Code Availability statement gives the FLARE repository as the address of "ERF-Fire". A reader who follows the link finds a code with a different name.

FLARE is also more than "a fire spread parameterization within ERF-Fire" (contribution 2). It is a separate code that builds its own executable, with ERF as a submodule.

### Recommended terms

| Use | For |
|---|---|
| **FLARE** | The fire model and everything it computes |
| **ERF** | The atmospheric model |
| **ERF's fire-atmosphere coupling layer** | Fire grid, flux averaging, one-step lag, injection |
| **FLARE coupled to ERF**, short form **ERF-FLARE** | The coupled system, and the label in tables and plots |

**This needs co-author agreement.** Two comments in the draft (on the paragraph "ERF-Fire is a GPU-accelerated..." and on the contributions list) propose keeping ERF-Fire as the platform name and FLARE as its parameterization. If the authors keep "ERF-Fire", it should mean only ERF plus its coupling layer, which serves any fire engine. Everything in Section 2 would still have to say FLARE.

### Every occurrence, by section

| Section | Count | Replace with |
|---|---|---|
| Abstract | 4 | First use: "FLARE, a wildland fire model coupled to ERF". Then "FLARE" for the fire method and "ERF-FLARE" for coupled results |
| 1 Introduction | 9 | See the replacement text below. Figure 1 caption: "Overview of the coupled ERF-FLARE framework" |
| 2.1 Rate of Spread | 7 | FLARE (all) |
| 2.2 Spatial Discretization | 1 | FLARE |
| 2.3 Temporal Integration | 3 | FLARE (all) |
| 2.4 Fuel Consumption | 4 | FLARE (all) |
| 3.1 Atmospheric Flow | 4 | "FLARE takes its wind from ERF", or cut with the paragraph (Section 2 below). Figure 3 caption: "between ERF and FLARE" |
| 3.2 Coupling | 6 | See the split below |
| 3.4 Temporal Integration | 2 | "FLARE advances the fire front"; "the coupled model employs" |
| 4.1 Domain Decomposition | 2 | "ERF and FLARE use AMReX"; "The coupling layer assigns each fire box" |
| 4.2 Parallel Execution | 1 | Cut with the paragraph |
| Table 1 | 6 | ERF-FLARE |
| Code Availability | 1 | FLARE |

Section 3.2 needs care, because two codes share the work:

| Sentence begins | Subject should be |
|---|---|
| "ERF-Fire couples the three-dimensional atmospheric grid with..." | ERF's coupling layer |
| "For atmosphere-to-fire coupling, ERF-Fire evaluates the horizontal wind..." | FLARE (it selects the height and correction, using ERF's wind sampler) |
| "ERF-Fire maps ... to the fire grid and projects the wind vector..." | FLARE |
| "Using the resulting rate of spread, ERF-Fire advances the fireline..." | FLARE |
| "To aggregate these fluxes ..., ERF-Fire computes the area-weighted mean..." | ERF's coupling layer |
| "ERF-Fire prescribes exponentially decreasing flux profiles..." | ERF's coupling layer |

The five figures contain no "ERF-Fire" label. In Figure 1, box (b) "Fire Propagation Model" could read "Fire Propagation Model (FLARE)", and box (c) "Atmospheric Model (ERF)".

### Replacement text

**Abstract, first sentence:**

> We present FLARE (Fire-Line Advancement and Reaction Engine), an open-source wildland fire model coupled to the Energy Research and Forecasting (ERF) atmospheric model for landscape-scale fire-atmosphere simulation on CPUs and GPUs.

**Abstract, "To address these limitations...":**

> FLARE tracks the fire front with a level-set method on a surface grid finer than the atmospheric mesh. ERF's coupling layer supplies the near-surface wind and returns the fire's sensible and latent heat to the atmosphere. Each fire subdomain is stored on the same process as the atmosphere above it, so this exchange requires little communication.

**Introduction, paragraph "ERF-Fire is a GPU-accelerated...":**

> FLARE is a wildland fire model that runs as a fire engine of ERF (Lattanzi et al., 2025). ERF computes the atmosphere and provides a coupling layer that any fire engine can use. FLARE computes the rate of spread, the motion of the fire front, the fuel consumed and the heat and moisture released. Both codes are built on AMReX (Zhang et al., 2021) and run on CPUs and GPUs. Here, ERF-FLARE denotes FLARE coupled to ERF.

**Contributions:**

> 1. FLARE, an open-source fire model with selectable rate-of-spread formulations and a level-set front solver that uses HJ-WENO5-Z derivatives.
> 2. The two-way coupling of FLARE to ERF, including the co-located fire and atmospheric grids and the treatment of heat and moisture release.
> 3. Verification of FLARE against analytical solutions, comparison of ERF-FLARE with WRF-Fire, and application to a prescribed burn and two wildfires.

**Code Availability:**

> FLARE is available at https://github.com/erf-model/FLARE and ERF at https://github.com/erf-model/ERF. The results in this paper used FLARE commit [hash], which pins ERF commit [hash]. The input files are in [folder]. An archived copy is available at [DOI].

---

## 2. Shorten ERF and AMReX material that is already published

The aim is to write only about what is new. The ERF paper covers almost all of Sections 3.1, 3.3 and 3.4. It does not mention fire, so the coupling is new and should stay.

This is repetition of content. A comparison with the ERF documentation found no copied sentences. The wording was not compared with the journal text of the ERF paper, whose page could not be opened. The AMReX paper was checked at abstract level only.

| Manuscript | Words | Already in the ERF paper (arXiv v2) | Suggested action |
|---|---|---|---|
| 3.1 Compressible and anelastic equations, Eq. 24, acoustic waves | 390 | Sections 2.1, 2.2 | Cut to one paragraph. Delete Eq. 24 |
| 3.1 PBL, LES and nesting | (in above) | Sections 2.3, 3.5 | One sentence, then the grids and closures used in this study |
| 3.3 Arakawa C-grid, discrete continuity, Eq. 32 | 280 | Section 3.4 | Delete the section. Move one sentence on the vertical placement of the fire source to 3.2 |
| 3.4 RK3, acoustic substeps, acoustic CFL, Eqs. 34 and 35 | 380 | Sections 3.1, 3.3, Appendix C | Delete the equations. Keep the one-step lag, in 3.2 |
| 4.1 Boxes, ranks | 440 | Sections 3.5, 5.1 | Keep only the co-location of fire and atmospheric boxes |
| 4.2 MPI+X, OpenMP, CUDA/HIP/SYCL, ghost cells, global reduction, Eq. 37 | 570 | Sections 3.5, 5.1 | Cut to two or three sentences |
| 4.3 Parallel coupling | 370 | Not covered | Keep, but it repeats 3.2 and 4.1. Cut to about 150 words |

Total: about 2,400 words now, about 800 suggested.

**Keep in full:** Eqs. 25 to 29 and the text around them in Section 3.2. Eqs. 30 and 31 can become one sentence saying that the sources enter the potential temperature and water vapor equations.

**Figures:** Figure 3(a) and Figure 4(b, c) illustrate standard ERF numerics and can go. Keep Figure 3(b, c), Figure 4(a) and Figure 5(a, c). Figure 5(b) shows standard ghost-cell exchange and is optional.

### Replacement for Section 3.1

> ERF solves the compressible or anelastic equations of atmospheric flow on a staggered grid, with terrain-following coordinates, LES and PBL closures and mesh refinement. The equations and numerical methods are described by Lattanzi et al. (2025). This study uses the [compressible/anelastic] form with [closure], [grid spacing] and [boundary conditions]. Only the parts that involve the fire are described below.

### Replacement for Sections 3.3 and 3.4 (add to the end of 3.2)

> The fire source is evaluated at the cell centers of each atmospheric column. The heat and moisture fluxes averaged over step *m* are held and applied at every Runge-Kutta stage of step *m*+1, so the atmosphere responds to the fire with a lag of one step.

### Replacement for Sections 4.1 and 4.2

> ERF and FLARE use AMReX for domain decomposition, communication and GPU execution (Zhang et al., 2021; Lattanzi et al., 2025). The coupling requires that atmospheric boxes are not split in the vertical. Each fire box is the footprint of one atmospheric box refined by the ratio *r*, and is stored on the same MPI rank. Wind sampling, flux averaging and heat injection therefore act on data held by one process. Communication between ranks is limited to ghost cells, including three layers of the level set for the HJ-WENO5-Z stencil.

### Suggested new figure: the ERF-FLARE coupler

The paper has no figure that shows which code does what. Figures 3 to 5 show parts of the exchange, but not the split between ERF, its coupling layer and FLARE. The schematic below could be redrawn as a new figure in Section 3.2, or replace Figures 3(b, c) and 4(a).

**(a) Components and exchange**

```text
+------------------------------------------------------------------+
| ERF: ATMOSPHERE (3D grid)                                        |
|                                                                  |
|  Wind, temperature, moisture, turbulence, terrain                |
+------------------------------------------------------------------+
     |  Wind, cell heights,        ^  Heat and water-vapor
     |  air temperature, humidity  |  sources, applied at every
     |  at the start of step m     |  Runge-Kutta stage of
     v                             |  step m+1
+------------------------------------------------------------------+
| ERF'S COUPLING LAYER (shared by all fire engines)                |
|                                                                  |
|  Builds the fire grid: each column is refined into r x r cells   |
|  Keeps each fire box on the same MPI rank as its column          |
|  Averages the fire fluxes over each atmospheric column           |
|  Holds the averaged fluxes for one step (the lag)                |
|  Spreads the heat and vapor over height, exp(-z/alpha_g)         |
+------------------------------------------------------------------+
     |  The same fields, passed    ^  Sensible and latent heat
     v  to the fire engine         |  flux, mean over step m
+------------------------------------------------------------------+
| FLARE: FIRE ENGINE (2D fire grid)                                |
|                                                                  |
|  1. Sample the wind at the fire reference height                 |
|  2. Compute the rate of spread from wind, slope and fuel         |
|  3. Advance the level set in k substeps                          |
|  4. Burn the fuel and compute the heat and vapor released        |
+------------------------------------------------------------------+
```

**(b) Timing of the lagged coupling**

```text
Step               m-1                  m                  m+1
         |-------------------|-------------------|-------------------|
ERF       uses fluxes (m-2)   uses fluxes (m-1)   uses fluxes (m)
                                                  ^
                                                  |  one-step lag
                              +-------------------+
                              |
FLARE     gives fluxes (m-1)  gives fluxes (m)    gives fluxes (m+1)
          from wind at the    from wind at the    from wind at the
          start of m-1        start of m          start of m+1
```

Suggested caption:

> Coupling of FLARE to ERF. (a) ERF's coupling layer passes the atmospheric state to FLARE, averages the returned heat fluxes over each atmospheric column and applies them as sources. (b) In the lagged coupling, the fluxes from step *m* act on the atmosphere during step *m*+1.

The schematic shows two-way lagged coupling, the ERF default and the form described in Section 3.2. In one-way coupling the upward arrows are absent.

### Repetition inside the manuscript

| Repeated point | Appears in | Keep in |
|---|---|---|
| Each atmospheric column covers *r* x *r* fire cells | 3.2, 4.1, 4.3 | 3.2 |
| Fire and atmospheric boxes share a rank | 4.1 (twice), 4.3 (twice) | 4.1 |
| Fluxes from one step are used in the next | 3.2, 3.4 (twice), 4.3 | 3.2 |
| The fire advances through substeps within an atmospheric step | 2.3, 3.2, 3.4, 4.3 | 2.3 |
| Computational cost and the need for faster-than-real-time runs | Two consecutive Introduction paragraphs | Merge into one |

The WENO formulas (Eqs. 6 to 10) are also standard (Jiang and Peng, 2000; Borges et al., 2008). One draft comment asks for the weight calculation. An appendix would satisfy both points.

---

## 3. Match the described method to the runs

The FLARE repository holds the UNR and WRF-Fire comparison decks (`Exec/CanonicalTests/Fire/Verification/UNR_WRF_Fire`). I read six of the eight: cases 1 and 2 in both forms, and case 3 in compressible form. Their settings differ from what the manuscript describes. If the paper uses these decks, the text needs the changes below. RH should confirm which decks are used.

| Topic | Manuscript | Decks | Suggested change |
|---|---|---|---|
| Reaction velocity | Albini (1976) revision (2.1) | `reaction_velocity_formula = "rothermel"`, the 1972 form that WRF-Fire uses | State which form each run uses |
| Artificial viscosity | "Spatially varying" is listed as a contribution | The same value near and away from the front (2.5 m in cases 1 and 2, 0.5 m in case 3), so uniform | Do not present it as a feature of these runs |
| Sensible heat | Eq. 21: heat yield times fuel consumed | `heat_flux_partition = "cfbm"`: also multiplied by 1 - M/(1+M) | Add the factor for these runs |
| Fuel load | Not mentioned | `wrf_bmst_compat = true`: load reduced by its moisture share | State it |
| Burnout time | "Characteristic burnout time" (2.4) | `burnout_model = "sfire"`, 7 s for this fuel | Give the source and the value |
| Atmospheric equations | Only compressible is presented. A comment says anelastic is not used | Both forms have decks | Say which results use which form |
| Wind corrections | Not mentioned | Wind adjustment factor and wind limit are both off | State it, with the wind height (6.5 m) and roughness (0.1 m) |

**Ridge test (200 m ridge, coupled).** The README of these decks reports that WRF's default vertical damping acts through the whole 2 km domain and blocks the flow at the ridge. With the same damping, ERF reproduces the WRF-Fire pattern. Without it, the fire crosses the ridge. The paper should state the damping used in both models, because it controls the result.

**Status of the runs.** The same README lists several case 3 decks as not yet run to the end, and the case 1 head rate as not yet rerun with the current settings. Results in the paper should come from the final decks.

Add one table of FLARE settings for all cases. Many of these are chosen to match WRF-Fire and are not FLARE defaults, so readers need them to reproduce the runs.

---

## 4. Statements that do not match FLARE

1. **Crown fire and spotting (2.1).** The text says "The current implementation is limited to surface fire propagation". FLARE has optional crown fire and ember spotting. Suggested: "This study considers surface fire only. FLARE's optional crown-fire and spotting models are not used."
2. **Level set as the basis of FLARE (contribution 2).** FLARE has two propagation methods. The default is a cell-based Huygens scheme in the spirit of FARSITE, and the level set is selected by input. Suggested: "This study uses FLARE's level-set method."
3. **Directional spread (2.1, Eq. 2).** The "advective" form in Eq. 2 is an option, not the default. It follows the WRF-Fire form. Say so, and cite Mandel et al. (2011).
4. **Where WENO is used (2.2).** By default FLARE uses WENO within four fire cells of the front and first-order differences elsewhere. The decks use WENO everywhere in cases 1 and 2 (`"weno5z"`) and only near the front in case 3 (`"weno5z_front"`). State which applies.
5. **Reinitialization (2.3).** The text reads as if it runs after every step and restores a unit gradient.
   - The default is once every 5 substeps. The decks use every substep.
   - The default pseudo-time step is 0.01 of the cell size with one iteration. This is a small correction and does not fully restore the distance property.
   - The default scheme is a port of the WRF-Fire routine and ends with a clamp that keeps burned cells burned. Neither is mentioned.
6. **Burnout time (2.4).** The text says the formulation is consistent with WRF-SFIRE and WRF-Fire. That holds only with `burnout_model = "sfire"`. The FLARE default uses the time the front takes to cross one fire cell.
7. **Latent heat basis (2.4, Eq. 23).** The formula treats the consumed fuel as wet mass, as WRF-SFIRE does. The FLARE fuel loads are oven-dry, for which the factor would be M + 0.56. The form used gives less vapor: 0.593 against 0.640 at 8 % moisture. The paper should say that the form is kept for consistency with WRF-SFIRE.
8. **Adaptive mesh.** Figure 1 shows "Adaptive grid", and the to-do list says "Try adaptive meshing". A refined level that follows the fire was added to ERF in erf-model/ERF#5742 this month. FLARE currently pins an older ERF commit (ae94073c8) that does not include it. Describe it as future work unless FLARE is updated and tested.

---

## 5. Novelty claims

Contribution 2 lists three items as improvements. FLARE's own documentation credits WRF-Fire and the Community Fire Behavior Model for much of this.

| Claimed item | Status |
|---|---|
| HJ-WENO5-Z spatial discretization | A difference from the WRF-Fire scheme as the manuscript describes it (Hamilton-Jacobi form, Z weights). Keep |
| Spatially varying artificial viscosity | WRF-Fire has the same near-front and far-field option. Do not claim as new |
| Configurable reinitialization | The default is a port of WRF-Fire's scheme. The Jiang and Peng option is a FLARE addition |

Items that can be claimed, if results support them:

- one fire model that runs on CPUs and on NVIDIA, AMD and Intel GPUs;
- several rate-of-spread models under one interface;
- the coupling to compressible and anelastic dynamics, with co-located fire and atmospheric boxes;
- the effect of HJ-WENO5-Z relative to first-order differences and to WRF-Fire, shown with a convergence or front-speed test.

---

## 6. Difference from ERF-LSFIRE

A draft comment asks for this. The two models are related and should be described neutrally. Suggested text for the Introduction:

> ERF-LSFIRE (Liu et al., 2026) couples a level-set fire model based on ELMFIRE to ERF. FLARE and LSFIRE are separate fire engines that connect to ERF through the same coupling layer. In the configuration used here, FLARE evaluates the rate of spread along the local front normal from the resolved wind and slope, solves the level-set equation with HJ-WENO5-Z derivatives, and distributes the fire's heat over a prescribed depth of the atmosphere. This study focuses on verification against analytical solutions and comparison with WRF-Fire.

Ann Almgren is an author of both papers and is well placed to check this paragraph.

---

## 7. Claims that need results

- **Abstract:** "The results demonstrate the ability..." and "computationally efficient and scalable" have no results behind them yet.
- **GPU and scaling:** The keywords, abstract and contributions all stress GPU performance, but Table 1 has no performance case. Add a CPU and GPU timing and scaling test, or reduce the emphasis.
- **"Faster than real time":** Keep only if a timing is reported, with the grid, hardware and simulated time.
- **"Accurate":** Report error measures, such as head rate against the Rothermel value and burned area or perimeter overlap for the Konza burn.
- **WRF-Fire comparison:** Agreement between two models with matched settings is a consistency check. Only the observations test predictive skill.

---

## 8. Corrections

**Equations**

- Eq. 18: the gradient has no magnitude bars. It should read sgn(φ*)(1 - |∇ψ|).
- The symbol φ is used for the level set and for the wind and slope factors (Eqs. 1 to 4). Use φ_w and φ_s for the factors and ψ or Φ for the level set.
- *k* is a slope index in Eq. 6 and the number of fire substeps in Eq. 19. Eq. 19 should also state the fire CFL limit, which is described only in words.
- Section 2.4: "ERF-Fire computes the mean sensible heat flux using the fuel heat yield ... gives the mean surface sensible heat flux" contains two sentences run together.
- Sections 2.2 and 3.3 have the same title. This resolves itself if 3.3 is removed.

**Table 1**

- The tests are numbered 0, 1, 2, but the fire rows refer to "Case 3", which is not in the table. The repository decks number them 1, 2, 3. Use the same numbers in both.
- The abstract calls the case studies wind-driven and plume-driven. The table calls them the high-wind and low-wind ends of Case 3. Use one description.
- The abstract dates and names only the Konza burn. Name the Bear and Caldor fires, with years.

**Authors and statements**

- Author Contributions omits HG. LS, RH, BK, HE and AA are listed.
- Affiliation 3: Baltimore is in MD, not MA.
- The title is missing.
- Data Availability is empty, and the "Things to do" list must be removed before submission.

**References**

- SSP-RK3 is cited to Muñoz-Esparza et al. (2018). Add the original source for the scheme.
- Reinitialization is cited only to Mallet et al. (2009). Add Sussman, Smereka and Osher (1994).
- WRF-Fire and WRF-SFIRE are treated as one model in the Introduction and as two in Section 2.4. Separate them.
- Cite the WRF version and namelist used for the comparison.

---

## Questions for the authors

1. Do all co-authors agree to use FLARE for the fire model and ERF-FLARE for the coupled system?
2. Are the repository decks the ones used for the paper? (RH)
3. Which results use the compressible form and which use the anelastic form? (RH)
4. Will GPU timings be included? If not, the framing needs to change.
