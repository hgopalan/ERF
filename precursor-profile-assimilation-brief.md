# Brief for Claude: periodic precursor LES driven to measured profiles in ERF (Allaerts et al. 2020 approach)

Give this whole file to Claude Code at the start of a session in an ERF checkout.

---

## 1. The goal (the user's request)

> I want to setup and run some cases in which I give vertical profiles of the wind (u, v; or wind
> speed and direction), and theta. Ideally also TI (maybe in the form of bars on the wind speed
> profile). I want to run a periodic precursor simulation to spin up the turbulence up to that
> profile. The approach should follow the work by Allaerts et al
> (https://research.tudelft.nl/files/86861006/Allaerts2020_Article_DevelopmentOfATimeHeightProfil.pdf),
> as well as its implementation in SOWFA (https://github.com/NatLabRockies/SOWFA-6).
> Explain and give detailed notes on this capability as implemented and what is possible and what
> is not: outline limitations, what was tested and what was not, what is a guess and what was
> verified by actual simulations. Your notes should include all the details for another user to
> setup and run these simulations.

Your deliverables:
1. A comparison of the Allaerts et al. (2020) / SOWFA-6 method with what ERF does today.
2. Working ERF input decks for a periodic precursor driven toward given u, v (or speed and
   direction) and θ profiles, plus a script that converts the user's profiles into ERF's input files.
3. Simulations that show how close the spun-up planar-mean profiles get to the targets, and what
   TI they reach.
4. A user guide (`README.md`) that another person can follow without help. Section 8 gives its
   layout.
5. Code changes only if the comparison shows a gap the user wants closed. **Ask the user before
   writing any solver code** (see Phase 3).

## 2. Ground rules on evidence (compulsory)

Label every claim in the notes with one of these tags:

| Tag | Meaning |
|---|---|
| **[RUN]** | Seen in a simulation you ran. Give the deck, the commit hash and the number. |
| **[CODE]** | Read in the ERF source. Give `file:line` and the commit. |
| **[PAPER]** | Stated in Allaerts et al. (2020). Give the section or equation number. |
| **[SOWFA]** | Read in the SOWFA-6 source. Give the file path and commit. |
| **[GUESS]** | Your expectation, not checked. Say what would check it. |

- Read the paper and the SOWFA-6 source yourself before describing them. Do not describe either one
  from memory. If you cannot reach a source, say so and stop that part. Do not fill the gap.
- Section 4 below lists what has already been checked in ERF (marked [CODE]). Re-check it on your
  commit, because the code may have moved.
- Never round a failed or partial run up to "works". Report numbers as they are.
- Write in short, neutral sentences, with no superlatives. Credit authors by name.

## 3. Before you start

- Check for open ERF PRs and issues on profile assimilation, sounding nudging or mesoscale
  forcing, so the work is not duplicated:
  `gh pr list --repo erf-model/ERF --state all --search "nudging"`, then the same with
  `assimilation`, `forcing` and `precursor`.
- Work in a git worktree on a new branch from `upstream/development`, never in the main checkout.
  Give the build directory a unique name, not `build` (macOS file systems are case-insensitive).
- Build with CMake: Release, MPI on. Build a Debug copy for testing.
- If you run on the user's 32 GB Mac: run one simulation at a time, use at most 4 MPI ranks, and
  pause when the load average is above 12.

## 4. What ERF already has (checked on `upstream/development`, 2026-11-25)

### 4.1 Nudging toward input soundings: closest to "direct" profile assimilation

Switch: `erf.nudging_from_input_sounding = true`, with `erf.init_type = Input_Sounding`.

- **Horizontally uniform** [CODE]. The tendency is computed from the **planar average**, not from
  the local value. For u (and the same for v):
  `S_u = (ρ̄/τ) · (U_target(z,t) − ⟨ρu⟩/⟨ρ⟩)`.
  It is added to every cell of that plane. So it moves the mean without damping the resolved
  turbulence directly. See `Source/SourceTerms/ERF_MakeMomSources.cpp` ("5. Add nudging towards
  value specified in input sounding", about lines 689–740); the planar averages come from
  `PlaneAverage` at about lines 200–260.
- **θ and qv** [CODE] are nudged in `Source/TimeIntegration/ERF_AdvanceDycore.cpp` (about lines
  412–500). The planar-mean error is added straight to `ρθ` once per step
  (`cell_data += nudge·ρ̄·dt/τ`). It is not a source in the RK stages. u and v, by contrast, go
  through the slow-step momentum sources.
- **Targets that vary in time** [CODE]. `erf.input_sounding_file = f0 f1 …` together with
  `erf.input_sounding_time = t0 t1 …`: one time per file, strictly increasing. Targets are
  interpolated linearly in time. After the last time, the last sounding is held. Only the first file
  sets the initial state and the base state. Every file must have the same surface pressure.
  (`Source/DataStructs/ERF_InputSoundingData.H`, constructor and `resize_arrays`; docs in
  `Docs/sphinx_doc/Inputs.rst` under "Nudging from Input Soundings".)
- **Height windows** [CODE]: `erf.nudging_u_z1/z2` (default ±1e36), `erf.nudging_t_z1/z2` (default
  0 to 10000 m), `erf.nudging_q_z1/z2`. On/off switches: `erf.nudging_u`, `erf.nudging_t`,
  `erf.nudging_q` (all true by default). The window is a hard on/off in height, with no taper.
- **Time scale** [CODE]: `erf.tau_nudging`, **default 5 s**. That is very strong for an LES
  precursor, so always set it explicitly.
- **Refined levels** [CODE]: each level samples the sounding at its own cell centres (#4156).
  Recommend a single level for the precursor anyway. Check, and report, what the plane average
  covers on a refined patch that does not span the whole domain.
- **Diagnostics** [CODE]: `erf.data_log` with 5 file names writes planar-mean profiles, fluxes and
  variances, subgrid stresses, and the applied nudging tendencies (`u_nudge`, `v_nudge`, `θ_nudge`)
  against time and height (`Docs/sphinx_doc/Inputs.rst`, "Large scale forcing and nudging
  profiles"). Use these for the source-term time-height plots.
- **Existing tests** [CODE]: `InputSounding_FineLevelNudging`, `…WindNudging` and `…LSF` in
  `Tests/CTestList.cmake` (about line 5925). They only check that nudging adds **exactly zero when
  the state already equals the target**, for one step. No test checks that a turbulent LES is driven
  to a different target, or how fast. That still has to be shown [RUN].

### 4.2 Large-scale forcing file

`erf.large_scale_forcing = true` with `erf.large_scale_forcing_file`. It gives prescribed θ and qv
tendencies, subsidence, and u, v relaxation toward `uls`/`vls` with `erf.forcing_timescale`. When it
is on together with sounding nudging, the u, v relaxation uses the LSF profiles and ignores
`nudging_u` and `nudging_u_z1/z2` (the warning in `Source/DataStructs/ERF_DataStruct.H`, about
line 1860). This route can **apply a prescribed source-term profile that varies in time**, which is
how a mesoscale tendency (or one saved from a precursor) could be replayed. Read
`Source/DataStructs/ERF_LargeScaleForcingData.H` for the file format before relying on it.

### 4.3 Nudging toward station observations: local, with a σ band (erf-model/ERF#4100)

`erf.nudging_from_observations = true`, `erf.obs_nudging.*`. It relaxes the **local** u, v, w and θ
near each station toward measured profiles. The weight falls off as a Gaussian in distance. Only
the part outside mean ± α·σ is relaxed (`sigma_factor`), and the station files can hold
`su sv sw stheta`. It is the ERF counterpart of the met-mast and lidar forcing in rthedin/amr-wind#3.
Notes for this task:
- Because it acts on local values, it damps resolved fluctuations wherever they leave the band. It
  is a different method from the Allaerts planar-mean source. Do not present it as the Allaerts
  method.
- The σ band **limits** the fluctuations relative to the measured spread. It does **not** create
  turbulence or impose a TI. [CODE] (formulation in the #4100 body and in
  `Docs/sphinx_doc/theory/Forcings.rst`, "Nudging towards observations at stations").
- An unconfirmed SIGILL was seen in `ObsNudging::add_momentum_sources` in local Release runs with
  `amrex.fpe_trap_invalid=1`. If you use this path, reproduce it first.

### 4.4 Other drivers you will combine with the nudging

- Geostrophic forcing: `erf.use_coriolis`, `erf.abl_geo_wind` (constant), `erf.abl_geo_wind_table`
  (profile), `erf.add_custom_geostrophic_profile`, latitude through the Coriolis inputs;
  `erf.abl_pressure_grad`.
- Surface: the MOST surface layer (`erf.most.*`: z0, surface heat flux or surface temperature).
  **This is the main control on TI near the ground.**
- Perturbations to trip turbulence at the start: see `prob.*` in the ABL problem and
  `erf.perturbation_type`. Check which keys apply to a periodic run.
- Top damping: `erf.rayleigh_*`, sponges.

### 4.5 What ERF does **not** have (grep on development found nothing)

- No "indirect" profile assimilation: no source estimated at observation heights and then fitted
  in height (for example by regression) to give a smooth source over the whole column.
- No saving of the precursor's source term to replay in a successor run, other than writing it
  through `data_log` and converting it to a large-scale forcing file by hand.
- No smooth vertical taper of the nudging window.
- No way to target TI or turbulent kinetic energy directly.
- No reader for speed/direction input. Profiles must be converted to u, v.

## 5. What to find out from the paper and SOWFA-6 (Phase 1)

Read the paper (the PDF at the user's URL) and the SOWFA-6 source. In SOWFA-6, find the
mesoscale or driving-force code and the precursor tutorials: search the repository for
"assimilation", "drivingForce", "sourceType", "regression", "gain". From both, answer:

1. What are "direct" and "indirect" profile assimilation exactly? Give the equations, the symbols,
   and what is computed from planar averages.
   My recollection (check it; do not quote it): direct relaxes the planar mean toward the target
   where data exist. Indirect computes the source at the data heights and fits it in height so the
   column stays smooth. **[GUESS until confirmed]**
2. How the source is smoothed in height and time: polynomial order, weights, filtering, and the
   gain or time scale with its value(s).
3. How θ is handled, and whether the surface flux or temperature is also driven.
4. How the source from the precursor is stored and reused in a successor run (wind farm or
   inflow), and what the paper says about unphysical profiles or flux imbalance.
5. What the paper says, if anything, about turbulence intensity: whether it is a target or an
   outcome, and which inputs (roughness, heat flux) set it.
6. The test cases and numbers in the paper. These are candidates for an ERF comparison: profiles,
   time-height plots, errors. Note which data are public and under what licence.
7. The SOWFA-6 input keys for this method, with their defaults.

Write this up as a table: **method item | Allaerts/SOWFA | ERF today | gap**. Tag every cell.

## 6. Plan

**Phase 2: baseline with existing ERF features (no code changes).**
- Write `make_profiles.py`. It reads the user's profiles (columns z, u, v or z, speed, direction,
  θ, and optional TI or σ_U). It writes the ERF `input_sounding` file(s): check the format in the
  docs (initialization section) and an existing deck, then state it in the README. Use the
  meteorological convention, u = −S·sin(dir) and v = −S·cos(dir), with dir the direction the wind
  comes from, clockwise from north. Note that the grid x axis is taken as east.
- Periodic in x and y, a MOST surface layer, Coriolis on, a geostrophic wind as a first guess
  (for example, the target wind at the top of the boundary layer), initial perturbations, and
  sounding nudging with an explicit `tau_nudging`.
- Runs:

  | Run | Purpose |
  |---|---|
  | No nudging | The "free" ABL. Shows how far the target is from what the forcing alone gives. |
  | Nudging, τ = 600 s, 3600 s, 10800 s (adjust after reading the paper) | Sensitivity of profile error and TI to the gain. |
  | Nudging u,v only, θ only, both | Separates the effects. |
  | One target that varies in time (two soundings) | Checks that the mean follows a time-height target. |

- Measure, from `data_log` over the last averaging window: the error in planar-mean speed,
  direction and θ against height (RMS and maximum); TI = √(⅔·k_resolved)/U or σ_u/U, saying
  which one you use; the applied nudging tendencies; and the surface fluxes.
- Run a **closed-form check** first: a laminar, uniform flow with no Coriolis should relax as
  `φ(t) = φ_T + (φ_0 − φ_T)·e^{−t/τ}`. Pin it to 1e-4. Then prove the check can fail: break one
  line (for example, drop ρ̄ or flip the sign) and show the check catches it.

**Phase 3: decide on new code. Stop and ask the user.**
Show the gap table and the Phase 2 numbers. If the user wants the indirect (smoothed-in-height)
method or source save/replay, propose a design that follows the repository rules:
- its own class (for example `Source/ProfileAssimilation/`) that owns its diagnostics and checkpoint
  data;
- it reuses the sounding inputs where it can, rather than adding a parallel set;
- every new input has a range check that aborts with a message naming the input;
- the existing nudging behaviour is unchanged by default (bit-identical existing tests);
- a closed-form unit test, a regression test, and a deliberate-bug check for each test;
- a GPU-safe kernel (no `this` captures), and a clean single-precision build.

**Phase 4: TI.**
- TI cannot be imposed. Show **[RUN]** how z0 and the surface heat flux or temperature move the TI
  profile at a fixed mean profile. Give the user a procedure for choosing them against a target
  TI, with error bars, as the paper or SOWFA suggests, if they do.
- Plot the TI "bars" as the spread of the speed profile, for the user's chosen definition.

**Phase 5: notes and case folder (section 8).**

## 7. Pitfalls already known

- `erf.tau_nudging` defaults to 5 s. Too strong for an LES precursor.
- Nudging u and v at all heights also fights the surface layer near the ground. Consider
  `nudging_u_z1` above the surface layer. Report the effect **[RUN]**.
- The θ nudging adds straight to the state once per step. The u, v nudging goes through the
  momentum sources. Do not assume the two have the same time accuracy.
- With Coriolis on and a target that differs from the geostrophic balance, the nudging carries
  the remaining force. Report its size in the time-height plots.
- Only the first sounding sets the base state and the surface temperature. Later soundings do not
  move the surface layer.
- The planar average is over the whole level. A refined patch is a different case. Keep the
  precursor on one level.
- Experience from the WINSENT tests (one case, internal): hand-tuning the geostrophic wind per
  stability class left the stratified profiles 0.5–1.5 m/s off at some heights. Turning the inflow
  to a measured direction was not reproducible as a method. This is a reason to prefer a nudged
  precursor, not evidence for it.

## 8. Layout of the deliverable (one folder for the case)

```
<case folder>/
  README.md          Purpose, Files, Data and acknowledgements, How to run, Expected results,
                     CTest, Limitations, Tested / not tested, Verified / guess
  inputs_precursor   the ERF deck (every key commented)
  make_profiles.py   user profiles -> input_sounding file(s)
  compare.py         data_log -> profile error, TI, time-height of the nudging tendencies
  plots/             only small figures
```

The README must contain:
- A table of every input used: key, value, why, and the default.
- Step-by-step commands: build, prepare, run, compare.
- A "Limitations" list, a "Tested and how" table (test, what it checks, result, tag), and a
  "Not tested" list. Include GPU, AMR, terrain, moist cases, and long runs that vary in time if you
  did not run them.
- A **verified / guess** table that covers every statement in the guide.
- "Data and acknowledgements": cite Allaerts et al. (2020) with its DOI (taken from the PDF), and
  SOWFA-6 (NatLabRockies, with its licence). Name any measured profiles the user supplies, and
  state what may be redistributed.
