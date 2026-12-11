# Failure modes and diagnostics

## Contents

- [Crash catalogue](#crash-catalogue)
- [Silent wrong-result traps](#silent-wrong-result-traps)
- [Scaling and memory](#scaling-and-memory)
- [The headless validation harness](#the-headless-validation-harness)
- [What counts as evidence that a simulation is right](#what-counts-as-evidence-that-a-simulation-is-right)

Almost every kernel function has a `_grumble()` input checker that stops with a
specific message, and the no-defaults policy means a missing physical input is
an error, not a guess. Crashes are therefore usually self-explanatory once the
message is matched to its cause. The dangerous failures are the silent ones -
a simulation that runs to completion and produces a plausible but wrong
spectrum. This file covers both, ordered by how often a newcomer hits them,
then scaling and memory, then the recommended validation procedure.

## Crash catalogue

### Calling things in the wrong order

```
basis set information is missing, run basis() before calling this function.
```

The most common beginner error. `state`, `operator`, `superop`, and
`hamiltonian` all return objects expressed in the current basis and refuse to
run before `basis()` has been called. The fix is always the same ordering:
`create` → `basis` → everything else. The related `assumption information is
missing, run assume() before calling this function.` means `assume()` was
skipped; contexts call it internally, so it only appears when bypassing the
context layer.

MATLAB's `create` refuses to run from the interactive prompt because stale
workspace variables (an old `inter` with leftover fields) are a classic source
of irreproducible behaviour. That check has no Spintropy counterpart and no
message to match: a Python script has no workspace persistence, so every
`python` run starts from an empty namespace.

MATLAB's `create` also refuses to run until `fix_path('add')` has been called
from the Spinach root. That check has no Spintropy counterpart either:
installation is an editable pip install (`python -m pip install -e .` in a
clone), after which `import spintropy` works from any directory and
`create()` derives its own root directory from `__file__`. `fix_path` is ported
and still adds the package subdirectories to `sys.path`, but nothing requires
it.

### List dimensions

```
both dimensions of inter['coupling']['scalar'] array must match the number of spins.
```

A Python list does not grow to fit an assigned index, so
`inter['coupling']['scalar'][0][1] = 7.0` raises `IndexError` against a list
that is too short - and `KeyError` if the field was never created at all -
rather than making an array that fits. Preallocate the full N×N structure
with `inter['coupling']['scalar'] = [[None] * n for _ in range(n)]`, which is
what the examples do; the corner-element trick MATLAB needs has no counterpart
here. The same N×N requirement applies to `inter['coupling']['matrix']` and
`inter['coupling']['eigs']`; the 1×N requirement applies to
`inter['zeeman']['scalar']`, `inter['zeeman']['matrix']`,
`inter['coordinates']`, and the per-spin relaxation rate arrays, each with its
own exactly-worded message.

### Missing required fields

`create` and the contexts demand every physical input explicitly:

| Message | Fix |
|---|---|
| `sys['isotopes'] subfield must be present.` | Supply the isotope list; it defines N for everything else. |
| `magnet induction must be specified in sys['magnet'] variable.` | Set `sys['magnet']` in tesla (the MATLAB source's `varaible` typo is corrected in the port). |
| `working spins must be specified in parameters['spins'] field.` | Set `parameters['spins'] = ['1H']` (or the relevant channel list). |
| `sweep width should be specified in parameters['sweep'] variable.` | Set `parameters['sweep']` in Hz. |
| `number of points should be specified in parameters['npoints'] variable.` | Set `parameters['npoints']`. |
| `initial state must be specified in parameters['rho0'] variable.` | Build with `state()` after `basis()`. |
| `detection state must be specified in parameters['coil'] variable.` | Build with `state()` after `basis()`. |
| `spherical averaging grid must be specified in parameters['grid'] variable.` | Powder context only; e.g. `parameters['grid'] = 'rep_2ang_6400pts_sph'`. |
| `list of decoupled spins (or an empty list) should be supplied in parameters['decouple'] variable.` | Set `parameters['decouple'] = []` when calling `acquire` directly; contexts default it with a logged warning. |
| `transition moment tolerance must be specified in parameters['tm_tol'] variable.` | `fieldsweep` also needs `rspt_order` and `int_tol`; copy values from the nearest example. |

When a required-field error surfaces from deep in the call stack, the fastest
fix is to diff your `parameters` dictionary against the nearest working
example rather than reading the whole stack.

### Basis specification

```
basis specification in bas['formalism'] is required.
unrecognized formalism - see the basis preparation section of the manual.
unrecognized approximation - see the basis preparation section of the manual.
```

Both `bas['formalism']` and `bas['approximation']` are mandatory strings. The IK
approximations then have their own required fields and cross-rules:

| Message | Meaning |
|---|---|
| `connectivity tracing depth must be specified in bas['inter_level'] variable.` | IK-0, IK-1, IK-DNP, and IK-SBS need `bas['inter_level']` (IK-DNP and IK-SBS as a three-element list); IK-2 does not use it. |
| `connectivity type must be specified in bas['connectivity'] variable.` | IK-1/2 and IK-SBS need `'scalar_couplings'` or `'full_tensors'`. |
| `proximity tracing depth must be specified in bas['prox_level'] variable.` | IK-1/2 need `bas['prox_level']`. |
| `bas['inter_level'] is only applicable to IK-0,1,2,DNP,SBS basis sets.` | Do not set IK fields with `approximation='none'`; the same rule exists for `bas['prox_level']` (`bas['prox_level'] is only applicable to IK-1,2 basis sets.`) and `bas['connectivity']` (`bas['connectivity'] is only applicable to IK-1,2,SBS basis sets.`). |
| `bas['level'] has been renamed bas['inter_level'].` | Retired name. When the approximation requires `inter_level` (IK-0, IK-1, IK-DNP), a dictionary that still says `'level'` fails earlier, on the "must be specified" message above. |
| `bas['space_level'] has been renamed bas['prox_level'].` | Retired name. When the approximation requires `prox_level` (IK-1, IK-2), a dictionary that still says `'space_level'` fails earlier, on a "must be specified" message above. |
| `bas['longitudinals'] has been renamed bas['longitudinal'], with one list per chemical substance.` | Retired name, and the value changes shape: `'longitudinals': ['15N']` becomes `'longitudinal': [['15N']]`. |
| `bas['approximation'] should be set to 'none' in zeeman-hilb formalism.` | Hilbert space is always complete. |
| `IK-DNP approximation requires both electrons and nuclei.` | IK-DNP is for electron-nuclear systems only. |
| `IK-1 and IK-2 basis sets are for spin-only systems, use IK-SBS when bosonic modes are present.` | Any `C`, `V`, or `T` particle in `sys['isotopes']` rules out IK-1 and IK-2; use IK-SBS or `none`. |
| `bas['inter_level'][0] cannot exceed the number of bosonic modes in the system.` | IK-SBS needs bosonic modes (`C`, `V`, `T` particles) as well as spins; the three levels are bounded by the numbers of modes, particles, and spins respectively (`[1]` and `[2]` have their own messages). |
| `multiplicities above 16 are not supported by sphten-liouv formalism.` | Very high spins need a different formalism. |

The basis is built per chemical substance, and the three state filters take one
element per substance - `len(spin_system['chem']['parts'])` elements, which is
one unless `inter['chem']['parts']` says otherwise:

| Message | Meaning |
|---|---|
| `bas['projections'] must be a list with one element per chemical substance.` | A bare scalar (`bas['projections'] = +1`) or a list of the wrong length. One substance: `bas['projections'] = [+1]`. |
| `elements of bas['projections'] must be empty or row vectors of integers.` | Each element is an integer, a list or 1-D array of integers, or `[]` for no filter. |
| `elements of bas['zero_quantum'] must be lists.` | The pre-substance spelling `['1H']`; write `[['1H']]`. The same message exists for `bas['longitudinal']`. |
| `bas['longitudinal'][0] refers to spins outside substance 1.` | A numeric (0-based) spin in the element for a substance is not in that substance's part. The subscript is 0-based and the substance count 1-based; `bas['zero_quantum']` has the same message. |
| `no 13C spins in substance 2.` | An isotope string names no spin of that substance. |
| `row 2 of bas['manual'] crosses chemical substance boundaries.` | A manual subgraph row may not span two substances. |
| `a symmetry group in bas['sym_spins'] crosses chemical substance boundaries.` | Each `bas['sym_spins']` group must lie inside one substance. A non-integer spin label gets `incorrect spin labels in bas['sym_spins'].` |

A flat legacy list whose length happens to equal the number of substances -
`bas['projections'] = [1, 0]` on a two-substance system - is **not** refused:
it is read as one value per substance. Rewrite such lists by hand.

### Formalism and approximation mismatches

Several features exist only in Liouville space, most only in `sphten-liouv`;
picking `zeeman-hilb` or `zeeman-wavef` for convenience and then asking for
relaxation is a frequent dead end:

```
Redfield relaxation theory is only available in Liouville space.
extended T1,T2 relaxation theory is only available for sphten-liouv formalism.
analytical decoupling is only available for sphten-liouv formalism.
chemical reaction modelling is only available for sphten-liouv formalism.
bas['projections'] option is only available for sphten-liouv formalism.
bas['longitudinal'] option is only available for sphten-liouv formalism.
bas['zero_quantum'] option is only available for sphten-liouv formalism.
```

(Lindblad, Nottingham, Weizmann, SRFK, SRSK relaxation and IME thermalisation
carry the same Liouville-space restriction with parallel wording; the `kite`
and `secular` values of `inter['rlx_keep']` are also `sphten-liouv` only.) The
fix is to move to `sphten-liouv`, which is the correct default anyway.

### Relaxation setup

Requesting a relaxation theory pulls in its own required fields:

| Message | Fix |
|---|---|
| `correlation time(s) must be specified with Redfield theory.` | Set `inter['tau_c']` in seconds. |
| `relaxation superoperator term retention policy must be specified in inter['rlx_keep'] field.` | `'diagonal'`, `'kite'`, `'secular'`, or `'labframe'`. |
| `relaxation destination must be specified in inter['equilibrium'] variable.` | `'zero'`, `'IME'`, or `'dibari'`. |
| `inter['temperature'] is required when relaxation has a target.` | Set the temperature in kelvin. |
| `R1 and R2 rates must be specified with extended T1,T2 relaxation theory.` | Set `inter['r1_rates']`, `inter['r2_rates']` in Hz. |

Physics-guard errors in the same area mean the model is invalid, not that a
field is missing: `T1,2>>tau_c validity condition violation in Redfield
theory` (outside the Redfield validity regime); `numerical accuracy issues,
temperature too low - switch to Hilbert space.` (Liouville-space thermal state
underflows at very low temperature). MATLAB's hard bound on Lindblad input
rates, `Lindblad relaxation theory forbids R2 < 0.5*R1 on thermodynamic
grounds.`, has no Spintropy counterpart: the port checks
`inter['lind_r1_rates']` and `inter['lind_r2_rates']` for positivity and length
only, and raises no message containing `thermodynamic grounds`.

### State and spin specification

```
the requested state is not present in the basis.
```

The state you asked `state()` for was excluded by the basis restriction -
typically a spin-correlation order outside `bas['inter_level']`, or a projection
excluded by `bas['projections']`. Raise the restriction or fix the state
specification. Related messages: `spins and operators lists should have the
same number of elements.`, `parameters['spins'] refers to a spin that is not
present in the system.`.

Spin indices always refer to positions in `sys['isotopes']`. After importing a
system (from `g2spinach` or similar), print `sys['isotopes']` and confirm which
index is which before writing index-based parameters - a spin list pointing
at the wrong index runs cleanly and computes the wrong experiment.

### Chemical kinetics

In exchange simulations each chemical species is a separate spin system:
`couplings detected between spins in different chemical species.` means the
coupling arrays connect spins across species, and `concentrations
(inter['chem']['concs']) must be provided.` means the required concentrations
are missing.

## Silent wrong-result traps

These produce a finished, plausible-looking spectrum. Check for them by
construction, not by inspection of the output alone.

**Unit mistakes.** Chemical shifts are ppm, all couplings are Hz, Euler angles
are radians, times are seconds (full table in the main skill file). Classic
slips: a shift entered in Hz into `inter['zeeman']['scalar']`; a hyperfine
coupling in gauss passed through `gauss2mhz` without converting its MHz output
to Hz, or a millitesla value not converted with `mt2hz`; degrees instead of
radians in Euler angles, which distorts powder patterns smoothly - no crash,
wrong lineshape.

**Doubled couplings.** `create` adds `inter['coupling']['scalar'][i][j]` and
`inter['coupling']['scalar'][j][i]` independently into the coupling matrix.
Specifying the same coupling in both triangles doubles it. Enter each coupling
once; import scripts that fill both directions must halve the values.

**Wrong assumptions string.** The `assumptions` argument decides which
Hamiltonian terms survive the rotating-frame treatment. `'nmr'` applied to an
electron-nuclear problem silently discards the electron physics; `'labframe'`
omitted where needed silently keeps the rotating-frame approximation. The log
prints the full assumption set applied (e.g. "generic high-field NMR
assumption set" followed by the retained terms) - read it and check it matches
the physics intended.

**Sign of the Liouvillian.** The convention is `L = H + 1j * R + 1j * K`
propagated as `exp(-1j * L * t)`. Flipping either sign turns dissipation into
exponential growth. Symptom: a FID whose magnitude grows with time, or
relaxation that heats instead of cools. Contexts get this right; hand-assembled
Liouvillians in custom sequences are where it goes wrong.

**Aliasing.** Signals outside the window `parameters['offset'] ± sweep/2` fold
back into the spectrum at wrong positions - peaks at plausible but incorrect
shifts, often mirrored about a window edge. The log prints the applied offset
per channel and each Zeeman term in Hz; every printed frequency must lie
inside ±sweep/2 after the offset is applied.

**Warnings that are really defaults.** Spintropy logs `WARNING` lines whenever
it assumes something: `WARNING - spin temperature not specified, assuming 298
Kelvin`, `WARNING - no relaxation theory specified`, `WARNING - no coordinates
given, point dipolar interactions assumed to be zero.` Each is a physical
assumption - a solid-state simulation without coordinates has no dipolar
couplings at all and happily produces a liquid-like spectrum. Grep the log
for `WARNING` and justify every line.

**Axis conventions in plotting.** `plot_1d` defaults `parameters['axis_units']`
to `'ppm'` and `parameters['invert_axis']` to the NMR tradition (axis reversed)
when unset, and logs that it did. A mirrored spectrum, or peaks at the
negatives of the expected shifts, is usually an axis convention mismatch, not
a physics error - fix the plot parameters before touching the simulation.

**Unconverged results.** An insufficient `bas['inter_level']`, a too-coarse powder
grid, or a too-long timestep does not crash; it produces a smooth, wrong
spectrum (missing multiplet components, distorted powder lineshapes, phase
errors). Convergence is established by refinement, never by appearance - see
the validation procedure below.

Disabling `'clean-up'` or setting `tols['prop_chop'] = 0` leaves Taylor terms
unrounded; `propagator()` then checks numerical nonzeros so that explicitly
stored sparse zeros do not prevent termination. This does not enable an
approximation tolerance for the unrounded series.

With `'prop_cache'`, `propagator()` separates cache entries by cleanup,
storage-threshold, and GPU policy as well as generator, timestep, and chop
tolerance; an entry built under a different policy is never retrieved, however
those settings change between calls.

## Scaling and memory

The Liouville-space dimension grows as 4^N for N spin-1/2 particles (2^N in
Hilbert space). A complete `sphten-liouv` basis is practical to roughly ten
spins; beyond that, the basis restriction is the tool, not a bigger machine:

- `IK-1`/`IK-2` handles large organic molecules routinely. For `IK-1`, converge
  by incrementing `bas['inter_level']` and, when relevant, `bas['prox_level']`; for
  `IK-2`, `bas['inter_level']` does not control basis construction, so increment
  `bas['prox_level']` instead until the spectrum stops changing.
- `bas['longitudinal']` and `bas['projections']` are physical approximations,
  not free reductions: the former deletes transverse states on selected spins,
  while the latter deletes total-coherence blocks that are not retained. Use
  them only when the initial state, pulse sequence, Hamiltonian, relaxation,
  and observable cannot enter the discarded blocks, and validate against an
  unfiltered basis when practical.
- `bas['sym_group']`/`bas['sym_spins']` exploit permutation symmetry - large
  savings for methyl groups and symmetric aromatics where the context supports
  them. `imaging` rejects symmetry groups; do not carry this setting blindly
  from a liquid-state example into spatially resolved simulations.

At run time path tracing can reduce the active dimension further. Zero-track
elimination is opt-in: add `'zte'` to `sys['enable']` to activate it, and omit
it to leave that reduction off. Enable it only for examples whose actual
propagation path reaches Liouville-space trajectory reduction. Hilbert-space
symmetry reduction, direct `step` or `krylov` propagation, polyadic
generators, and `trajlevel`-disabled calculations do not use ZTE. A
shaped-pulse call alone is insufficient: its selected method must reach
`evolution`, or a subsequent acquisition must do so. Path tracing and symmetry
can be disabled with `sys['disable'] = ['pt', 'symmetry']` for debugging,
potentially at a large cost.

Matrices switch to sparse algebra automatically, and above a state-space
dimension of 10000 (a tunable tolerance) Spintropy uses Krylov propagation
rather than forming the propagator. When writing custom sequences for large
systems, use `krylov` or `step` - both apply the action of the matrix
exponential without materialising `expm(-1j * L * dt)`, which is what exhausts
memory first. GPU arithmetic is enabled with `sys['enable'] = ['gpu']`.
Powder-grid cost is linear in the number of orientations and parallelises
over the worker pool that `parfor` creates on first use.

The pool is as wide as the CPUs the process may run on, or as the worker
count in `sys['parallel']` if that is smaller, with `'gpu'` or without it,
so in a GPU run the workers share the GPU. That is allowed, and
it can be slower than one process. In a loop that uses the GPU every worker
takes a device, even one that gets no item, and holds a CUDA context and a CuPy
memory pool of its own on the shared device: 267 MiB for the context alone and
317 MiB once cuBLAS, cuSPARSE and cuSOLVER are loaded, measured on an NVIDIA
A40 with CuPy 13.6. Without the CUDA Multi-Process Service the
device time-slices between the processes. Only products of two sparse
matrices have a fallback to the CPU for want of device memory; any other
allocation that does not fit raises. In a loop given neither a spin system
with `'gpu'` nor a device array, no worker makes a device current, which is
the step that opens a context, unless its body builds a GPU spin system of
its own. One example, measured on one NVIDIA A40 with CuPy 13.6:
`esr_sol_pulsed/hard_3_pulse_deer_cu`, a powder average over 1600
orientations, took 113.0 s of wall time at a pool width of one (the loop in
the main process), 77.7 s with two workers and 66.1 s with four sharing the
GPU, and 5.6 s on four CPU cores without `'gpu'`; every run's answer graded
TIGHT against MATLAB's, at a relative difference of 8.689e-15 on the GPU and
8.626e-15 on the CPUs. It is one example, not a rule.

To use fewer workers, ask for them with
`sys['parallel'] = ['processes', 4]`, or narrow the process's CPU set
(`taskset -c 0-3 python script.py`, or the CPU count of the batch job). The
worker count takes effect only in a `create()` called while no pool is
running: once a parallel loop has started the pool, every later `create()`
re-uses it, whatever it asks for. While no pool is running, each
`create()` sets the width again, so a later `create()` without
`sys['parallel']` sets it back to the CPUs. The worker count sizes the pool
only: the threads the main process runs for itself, in `step` and in
products of polyadic operators, are still sized by its CPUs.

## The headless validation harness

Run every unattended simulation through this pattern:

1. Write a self-contained script that imports what it needs explicitly, runs
   the simulation, prints machine-checkable invariants, and ends with a unique
   success marker that appears nowhere else:

   ```python
   import numpy as np

   # ... simulation ...
   print('FID length: %d' % fid.size)
   print('FID max abs: %.6e' % np.max(np.abs(fid)))
   print('FID finite: %d' % np.all(np.isfinite(fid)))
   print('SPINACH_SMOKE_OK')
   ```

2. Run it non-interactively and capture everything:

   ```bash
   python /path/to/probe.py > probe.log 2>&1
   ```

3. Judge success on two conditions together: the unique marker is present in
   the log, and the log contains no error text. Exit status alone is not
   evidence - an uncaught exception does exit non-zero, but a script that
   catches its own errors, or one that degrades to a `WARNING` line rather
   than raising, exits zero after a partial run.

4. Read the log as physics, not as noise. Spintropy narrates the entire
   construction: every Zeeman and coupling tensor with its trace and
   anisotropy norms, the assumption set actually applied, every Hamiltonian
   term with its coefficient in Hz, the basis dimension before and after
   reduction, and every `WARNING` default. Most silent wrong-result traps
   above are visible in this narration before the spectrum is ever plotted.

If the script must plot, headless rendering needs a non-interactive matplotlib
backend - `MPLBACKEND=Agg` in the environment, or `matplotlib.use('Agg')`
before the first `pyplot` import; a crash inside figure creation is an
environment problem, not a Spintropy one. MATLAB's `-nojvm` speed-up for
non-plotting runs has no Spintropy counterpart, there being no JVM to skip.

## What counts as evidence that a simulation is right

The four checks from the main skill file, as concrete procedures:

**1. Positions match theory.** Compute expected peak positions by hand before
looking at the spectrum: shift in ppm times the Larmor frequency in MHz gives
the offset in Hz; multiplet splittings must equal the input J values exactly;
for EPR, the centre field follows from the g-value and microwave frequency.
Then read positions off the axis vector and compare numerically, not
visually. The log's per-spin Zeeman terms in Hz are the same numbers from the
other end and must agree.

**2. Invariants are intact.** `np.all(np.isfinite(fid))` must be true. A
detected FID is not generally monotonic: coherent transfer, J modulation,
echoes, and an observable initially orthogonal to the state can make its
magnitude grow even with dissipative relaxation. Require bounded or monotonic
decay only when the specific dynamics guarantee it; thermal states must have
positive populations, and in Hilbert-space formalisms the density matrix trace
is conserved. Print these checks in the script so they are run every time, not
once.

**3. The result is converged.** Rerun with the active basis restriction
parameter incremented (`bas['inter_level']` for `IK-1`, `bas['prox_level']` for
`IK-2`), the powder grid one rank finer, and the time step halved, one factor
at a time, and compare spectra numerically -
`np.linalg.norm(s1 - s2) / np.linalg.norm(s1)` below a stated tolerance, not
"looks the same". A converged result stops moving under refinement; an
unconverged one can look entirely reasonable.

**4. A limiting case reproduces a known answer.** A single spin must give one
line at its offset; all J set to zero must collapse multiplets to singlets;
weak coupling must give first-order patterns with Pascal's-triangle
intensities. Best practice: run the nearest `examples/` file unchanged first
and confirm its documented output, then introduce changes one at a time -
when something breaks, the cause is in the last change.

A simulation is trustworthy when all four hold and every `WARNING` line in the
log is accounted for. Anything less is a run, not a result.
