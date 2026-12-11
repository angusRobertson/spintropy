# Starting points by physical problem

## Contents

- [Index of `examples/`](#index-of-examples)
- [Optimal-control case studies](#optimal-control-case-studies)
- [Liquid-state NMR, one dimension](#liquid-state-nmr-one-dimension)
- [Liquid-state NMR, homonuclear 2D](#liquid-state-nmr-homonuclear-2d)
- [Liquid-state NMR, heteronuclear 2D](#liquid-state-nmr-heteronuclear-2d)
- [Proteins and nucleic acids](#proteins-and-nucleic-acids)
- [Solid-state NMR, static powder and MAS](#solid-state-nmr-static-powder-and-mas)
- [Quadrupolar nuclei and NQR](#quadrupolar-nuclei-and-nqr)
- [EPR, field-swept and CW](#epr-field-swept-and-cw)
- [EPR, pulsed: ESEEM, HYSCORE, ENDOR](#epr-pulsed-eseem-hyscore-endor)
- [DEER](#deer)
- [DNP](#dnp)
- [PHIP and SABRE](#phip-and-sabre)
- [Radical pairs, magnetic field effects, CIDNP](#radical-pairs-magnetic-field-effects-cidnp)
- [Relaxation studies](#relaxation-studies)
- [Chemical kinetics and exchange](#chemical-kinetics-and-exchange)
- [MRI, imaging, flow and diffusion](#mri-imaging-flow-and-diffusion)
- [Optimal control](#optimal-control)
- [Fitting to experimental data](#fitting-to-experimental-data)
- [Singlet states](#singlet-states)
- [Zero-field and low-field NMR](#zero-field-and-low-field-nmr)
- [Paramagnetic NMR and partial alignment](#paramagnetic-nmr-and-partial-alignment)
- [Giant spin, lanthanides and molecular magnets](#giant-spin-lanthanides-and-molecular-magnets)
- [Tensor visualisation, quantum technology, fundamentals](#tensor-visualisation-quantum-technology-fundamentals)
- [Exporting NMR and EPR data](#exporting-nmr-and-epr-data)

Paths are relative to the `src/spintropy/` package root. Every simulation
follows the seven-part shape given in `SKILL.md`; what changes between problem
classes is the context, the assumptions string, the basis, the pulse sequence,
and the processing chain. Skeletons use placeholders of the form `<...>` with
the input unit stated. Fill them from literature, experiment, or a quantum
chemistry calculation, never from plausibility.

## Index of `examples/`

| Directory | Physics |
|---|---|
| `benchmarks` | GPU, parallel and polyadic performance probes |
| `dnp_liq` | Overhauser DNP in liquids, CW microwaves |
| `dnp_mas` | MAS-DNP solid and cross effect |
| `dnp_sol` | Static solid DNP: field/frequency scans, CP, pulsed schemes |
| `esr_liq_pulsed` | Tumbling EPR: FFT pulse-acquire, ENDOR, radical relaxation |
| `esr_sol_pulsed` | Pulse EPR in solids: ESEEM, HYSCORE, DEER, RIDME, SIFTER, ENDOR |
| `esr_sol_swept` | CW and field-swept EPR powder spectra |
| `extremes` | Very large or highly symmetric systems; stress tests |
| `fitting` | Least-squares fitting of experimental spectra |
| `fundamentals` | State-space restriction, symmetry, strong coupling, PFG, spin locking |
| `giant_spin` | Lanthanide and high-spin Hamiltonians, Stevens operators, magnetisation |
| `imaging` | MRI: echoes, phase encoding, EPI, PRESS, spiral, diffusion weighting |
| `karplus_curves` | Karplus coefficients from DFT dihedral scans |
| `kinetics` | Chemical exchange, flux, hyperpolarisation relay, MAS exchange |
| `liquid_crystals` | RDCs from a user-supplied order matrix |
| `microfluidics` | Flow, diffusion, reaction and NMR on a finite-element mesh |
| `nmr_diffusion` | Diffusion, flow and slosh solvers |
| `nmr_liquids` | Pulse-acquire, COSY, HSQC/HMQC/HMBC, NOESY/ROESY, TOCSY, DEPT/INEPT |
| `nmr_metabol` | Metabolite proton spectra from the GISSMO database |
| `nmr_nucleic` | RNA HSQC and NOESY from PDB plus a shift table |
| `nmr_overtone` | Nitrogen-14 overtone NMR (MAS, DOR, CPMAS, DANTE) |
| `nmr_paramag` | Pseudocontact shift, Curie relaxation, DFT spin density |
| `nmr_proteins` | Triple resonance and protein HSQC/NOESY from PDB plus BMRB |
| `nmr_solids` | Static powder patterns, MAS in three formalisms, CP, MQMAS, DOR, REDOR |
| `nmr_spen` | Spatially encoded and ultrafast NMR: UF-COSY, UF-DOSY, PSYCHE |
| `nmr_stochastic` | Primas-style stochastic-excitation NMR; GPU-heavy |
| `nmr_zerofield` | ZULF NMR: zero, Earth, small field, field drop |
| `nqr` | Pure NQR and NQR nutation, powder |
| `optimal_control` | GRAPE, LBFGS and Newton pulse optimisation, state transfer |
| `parahydrogen` | PHIP: PASADENA, ALTADENA, SABRE, ortho-deuterium |
| `quantum_tech` | Spin-cavity QED: Jaynes-Cummings, Purcell, transmons, STIRAP |
| `relaxation_theory` | Redfield superoperators, mechanisms, cross-correlations, TROSY, SLE |
| `shaped_pulses` | Gaussian, chirp, Q5, SLR, VG, fixed-point pulse propagation |
| `singlet_states` | Long-lived singlets: M2S/S2M, decoherence, singlet imaging |
| `spin_chemistry` | Radical-pair singlet yields, yield anisotropy, CIDNP |
| `standard_systems` | Data only: shared Gaussian, ORCA, CASTEP, SpinXML inputs |
| `visualisation` | 3D rendering of shielding, EFG and hyperfine tensors |

## Optimal-control case studies

For deposited BEBOP/BIBOP and universal-rotation waveforms with offset–RF
maps, use `optimal_control/case_studies/Kobzar_JMR_2004/bebop_bibop_profiles.py`
and `optimal_control/case_studies/Kobzar_JMR_2012/ur180_profiles.py`. For a
physical inverse-radius RF distribution, use
`optimal_control/case_studies/Skinner_JMR_2011/toroid_oc_optim.py` with its
numerically simulated rectangular-pulse benchmark in the same folder.

## Liquid-state NMR, one dimension

`nmr_liquids/pa_strychnine.py` is the reference for a real molecule: spin
system from the built-in `strychnine()` database, `IK-2` basis with
scalar-coupling connectivity, line widths from a Redfield superoperator rather
than apodisation alone. `fundamentals/strong_coupling.py` is the same
experiment on two hand-entered spins. To move to a new molecule, replace the
`sys, inter` block and re-place `parameters['offset']` and
`parameters['sweep']`; everything after `create` usually survives.
`nmr_metabol/molecule_a.py` imports instead with
`gissmo2spinach('<file>.xml', 1)`.

## Liquid-state NMR, homonuclear 2D

`nmr_liquids/noesy_strychnine.py`, `cosy90_strychnine.py`, `tocsy_sucrose.py`,
`roesy_strychnine.py`. NOESY starts from thermal equilibrium and so carries
`parameters['needs'] = ['rho_eq']` with `inter['equilibrium'] = 'IME'` and a
temperature; COSY does not. NOESY also needs `bas['prox_level'] = 3` rather
than `1`, because cross peaks come from through-space correlations that
scalar-coupling connectivity does not reach. States quadrature reconstruction:

```python
fid = liquid(spin_system, noesy, parameters, 'nmr')
fid['cos'] = apodisation(spin_system, fid['cos'], [['sqcos'], ['sqcos']])
fid['sin'] = apodisation(spin_system, fid['sin'], [['sqcos'], ['sqcos']])
f1_cos = np.real(fftshift(fft(fid['cos'], parameters['zerofill'][1], axis=0), axes=0))
f1_sin = np.real(fftshift(fft(fid['sin'], parameters['zerofill'][1], axis=0), axes=0))
spectrum = fftshift(fft(f1_cos - 1j * f1_sin, parameters['zerofill'][0], axis=1), axes=1)
plot_2d(spin_system, -np.real(spectrum), parameters, 20, [0.01, 0.1, 0.01, 0.1], 2, 256, 6, 'both')
```

The leading minus is the NOESY sign convention; HSQC-type spectra omit it.

## Liquid-state NMR, heteronuclear 2D

`nmr_liquids/hsqc_strychnine.py` differs in two ways: echo/antiecho rather than
States quadrature, and a split into natural-abundance isotopomers.

```python
# the loop body has to be an importable module-level function, because
# parfor() pickles it out to the workers; and the statements that RUN have
# to sit under a __main__ guard, which parfor() refuses to proceed without
def isotopomer(subsystem, bas, parameters, spin_system, sequence, window):
    # basis inside the loop; it writes into the dictionaries it is given, so it gets copies
    subsystem = basis({**subsystem, 'comp': dict(subsystem['comp']), 'inter': dict(subsystem['inter'])}, bas)
    fid = liquid(subsystem, sequence, parameters, 'nmr')
    fid_pos = apodisation(spin_system, fid['pos'], window)
    fid_neg = apodisation(spin_system, fid['neg'], window)
    f1_pos = fftshift(fft(fid_pos, parameters['zerofill'][1], axis=0), axes=0)
    f1_neg = fftshift(fft(fid_neg, parameters['zerofill'][1], axis=0), axes=0)
    return fftshift(fft(f1_pos + np.conj(f1_neg), parameters['zerofill'][0], axis=1), axes=1)


if __name__ == '__main__':
    spin_system = create(sys, inter)
    subsystems = dilute(spin_system, '13C')
    spectrum = parfor(
        isotopomer,
        subsystems,  # each isotopomer is an item: a worker is sent the ones it runs, not the list
        (bas, parameters, spin_system, hsqc, [['sqcos'], ['sqcos']]),
        reduction=operator.add,  # the standard library module, not spintropy.operator
        initial=np.zeros((parameters['zerofill'][1], parameters['zerofill'][0]), dtype=complex),
    )
```

`basis` must be inside the loop because isotopomers differ in spin count.
`parameters['spins']` is ordered `[<F1 channel>, <F2 channel>]` and
`parameters['J']` is the working one-bond coupling in hertz that sets the INEPT
delays. Siblings: `hmqc_strychnine.py`, `hmbc_sucrose.py`,
`hetcor_strychnine.py`, `inept_strychnine.py`.

## Proteins and nucleic acids

`nmr_proteins/hsqc_ubiquitin_a.py` imports with
`sys, inter, _ = protein('<file>.pdb', '<file>.bmrb', options)`, where
`options['pdb_mol']` is the model index, `options['noshift'] = 'delete'` drops
spins with no assigned shift, and `options['select']` (`'backbone-hsqc'` and
similar) is what makes a protein tractable by discarding spins the experiment
cannot see. The basis is `IK-1` with
`bas['connectivity'] = 'scalar_couplings'`; `sys['tols']['inter_cutoff']` (Hz)
and `sys['tols']['prox_cutoff']` (Angstrom) prune weak couplings.
Triple-resonance sequences come in pairs, a minimal four-spin version and a
full-protein version: `hnco_simple.py` and `hnco_ubiquitin.py`,
`hnca_simple.py` and `hnca_gb1.py`, plus `hncoca_simple.py` and
`hcanh_simple.py`. Start from the `_simple` file, confirm peak positions, then
swap in `protein()`. Three-dimensional experiments return one array rather than
four quadrature components: the ported triple-resonance sequences are
magnitude-mode, so the transform is a single `fftn` over all three dimensions
and `plot_3d` is handed `abs(spectrum)`. `noesyhsqc` is the exception and still
returns `fid['pos_pos']`, `pos_neg`, `neg_pos`, `neg_neg`. RNA is the same
pattern with `nuclacid()`, see `nmr_nucleic/rna_hsqc_theo.py`.

## Solid-state NMR, static powder and MAS

`nmr_solids/static_powder_csa.py` is the shortest complete powder simulation:
anisotropic shielding as eigenvalues plus Euler angles, the `powder` context,
a named grid.

```python
inter['zeeman'] = {}                              # no auto-vivification here
inter['zeeman']['eigs'] = [[<xx>, <yy>, <zz>]]    # ppm
inter['zeeman']['euler'] = [[<a>, <b>, <g>]]      # radians
sys['disable'] = ['trajlevel']
bas['projections'] = [+1]                         # one element per chemical substance
parameters['grid'] = 'rep_2ang_6400pts_sph'
parameters['verbose'] = 0
fid = powder(spin_system, acquire, parameters, 'nmr')
```

`bas['projections'] = [+1]` is safe because a single-quantum spectrum needs one
total projection block; `trajlevel` analysis is meaningless per orientation.
Grid choice is a convergence parameter: refine until the pattern stops moving.

The directory is a deliberate matrix, each system appearing as a
`static_powder_*` file and `_fplanck`, `_floquet`, `_gridfree` MAS variants for
CSA, dipolar, quadrupolar, alanine, glycine, sucrose and tryptophan; compare
`mas_powder_csa_fplanck.py` against `mas_powder_csa_gridfree.py` for two
formalisms on identical physics. `singlerot` (Fokker-Planck) is the default and
adds `parameters['rate']` (Hz, sign sets the rotation sense),
`parameters['axis'] = [1, 1, 1]` for the magic angle, `parameters['max_rank']`
and a Lebedev grid; rank and grid are both convergence parameters and must be
raised together. `gridfree` takes the same three but no grid, `doublerot`
handles DOR. Cross polarisation is `cp_powder_static_nh.py` and
`cp_contact_mas_nh_fplanck.py`; recoupling is `redor_curve.py` and
`pdsd_simple.py`.

For a direct single-crystal MAS route check, run
`fundamentals/mas_fplanck_slices.py`. It compares midpoint-sliced
`rotor_stack` evolution against `singlerot` in Fokker-Planck Liouville
space while independently refining slice count and rotor rank. The cases
are phase-sensitive `13C` L+ to Lz transfer under RF and the central
transition of strongly quadrupolar `27Al` with third-order rotating-frame
correction. For a positive rotor rate the FP phase delta moves toward
decreasing phase; start sliced sampling at the negative half-step and
visit rotor-stack phases in reverse order. The test asserts agreement of
normalised complex signals and checks that the third-order term is nonzero.
This is not a test of powder averaging, the complete satellite manifold, or
optimal-control gradients.

For a powder-average route check, run
`fundamentals/mas_fplanck_powder.py`. It uses the same weighted
Lebedev crystallite grid for both routes, averaging rotor start phase
explicitly in the sliced route and through the uniform FP phase state in
`singlerot`. Evolve exactly one full period when visiting an entire
rotor stack; refine FP rank, midpoint slices, and rotor-phase quadrature
separately. The finite-grid CSA test does not cover quadrupolar powder
satellites or optimal-control gradients.

## Quadrupolar nuclei and NQR

Quadrupolar coupling is a self-coupling on the diagonal of the coupling matrix
list, built by `eeqq2nqi` (`nmr_solids/static_powder_nqi_a.py`):

```python
# a list does not grow on indexed assignment: build the nest, then fill it
inter['coupling'] = {'matrix': [[None] * <nspins> for _ in range(<nspins>)]}
inter['coupling']['matrix'][n][n] = eeqq2nqi(<e2qQ/h, Hz>, <eta>, <spin quantum number>,
                                             [<a>, <b>, <g>])   # Euler angles, radians
```

Half-integer central-transition work is `mqmas_nqi.py`, under MAS use
`mas_powder_nqi_fplanck.py` and siblings, and `rframe_nqi_dante.py` covers
second-order rotating frames and DANTE excitation. Pure NQR sets
`sys['magnet'] = 0` and relies entirely on the quadrupolar tensor
(`nqr/pure_nqr_nitrogen.py`); nitrogen-14 overtone detection is
`nmr_overtone/mas_glycine_1.py`.

## EPR, field-swept and CW

`esr_sol_swept/fieldsweep_nitroxide.py` is the canonical CW powder calculation.
It uses no context: `fieldsweep` is its own driver, works in `zeeman-hilb`, and
`sys['magnet']` must be `1` because the real field is in
`parameters['window']`.

```python
sys['magnet'] = 1                                    # must be 1 for a field sweep
inter['zeeman'] = {'matrix': [None, None]}           # build the nest, then fill it
inter['coupling'] = {'matrix': [[None, None], [None, None]]}
inter['zeeman']['matrix'][0] = <3x3 g-tensor, dimensionless>
inter['coupling']['matrix'][0][1] = <3x3 hyperfine tensor, Hz>
parameters['mw_freq'] = <microwave frequency, Hz>
parameters['fwhm'] = <line width, tesla>
parameters['window'] = [<lower>, <upper>]            # tesla
parameters['rspt_order'] = np.inf                    # exact, not perturbative
parameters['rho0'] = -state(spin_system, 'Lz', 'E')  # high-temperature approximation
spec = fieldsweep(spin_system, parameters)           # b_axis is written into parameters
```

Hyperfine couplings quoted in gauss must pass through `gauss2mhz` and then be
multiplied by `1e6` to convert MHz to Hz; millitesla values can pass through
`mt2hz` directly. Liquid-phase FFT EPR is
`esr_liq_pulsed/pulse_acquire_methyl.py`, using `liquid` with `'esr'`
assumptions and a common line width. Slow tumbling needs the stochastic
Liouville equation: `relaxation_theory/sle_esr_nitroxide_1.py`.

## EPR, pulsed: ESEEM, HYSCORE, ENDOR

`esr_sol_pulsed/eseem_nitroxide_powder.py` runs `powder` with `eseem` and
`'esr'` assumptions, starting from `Lz` on the electron, detecting `L+`, with
`parameters['pulse_op']` an `Ly` operator and `parameters['screen']` the
destination-state screen that prunes the propagation. Apodisation is applied to
`np.mean(fid) - fid`: subtracting the mean removes the unmodulated component so
the envelope modulation is visible, and this step is specific to ESEEM.
Two-dimensional correlation is `hyscore_nitroxide_powder.py` and echoes are
`hpa_nitroxide_powder.py`. ENDOR files
(`endor_davies_nox_powder.py`, `endor_mims_nox_powder.py`) are brute-force
simulations with explicit soft pulses and orientation selection, and are
expensive; start from `endor_davies_nox_crystal.py` and get line positions
right before paying for a grid.

Echo-detected EPR under magic angle spinning is `esr_sol_pulsed/mas_diamond_p1.py`
(P1 centre in diamond, two-pulse echo with a swept carrier, static and 10 to
37 kHz MAS, after Khamrui et al. 2026). The pattern is `singlerot` in
`zeeman-hilb`, which hands the pulse sequence `experiments/echo_sweep.py` a
Hamiltonian rotor stack, one matrix per rotor phase, and nothing else: the
sequence steps through the stack itself from `parameters['rate']` (nearest
element at the middle of each fixed time step, phase decreasing with time for
a positive rate as in the Liouville branch, so `rate=0` is the static case,
and only the elements visited are exponentiated), averages over
`parameters['nphases']` rotor phases at the start of the sequence, which stand
in for the crystallite azimuth and let a 400-point two-angle grid suffice,
selects the electron coherence pathway with `coherence` instead of a phase
cycle, and sweeps the carrier inside the sequence by adding
`2*pi*offset*Lz` to the stack elements, rebuilding only the pulse propagators
per carrier point because the secular stack commutes with the `Lz` of the
pulsed spin (`parameters['spins']`, the electron here); its grumbler refuses a
stack that does not. The sequence takes `pulse_dur`, `pulse_frq`, `tau`,
`echo_win`, `timestep`, `nphases`, `sweep`, and `npoints` and returns the echo
signal integrated over the window (sum times the time step) and averaged over
the start phases, as a 1-D array of `npoints` elements. The rotor rank is set
by the fastest rate and the time step, not by the slowest rate: the stack is a
table of the Hamiltonian against rotor phase and its resolution should match
the time step at the fastest rate, `max_rank` of about
`1/(2*abs(rate)*timestep)`, 2700 at 37 kHz with 5 ns steps (a finer stack
costs propagators for no gain beyond the time step, a coarser one loses phase
resolution; at slower rates consecutive steps reuse a stack element); the
carrier step must be finer than the narrowest line (0.5 MHz for the 2 MHz wide
central line).

For Liouville MAS EPR, use `echo_sweep` with `singlerot` in `sphten-liouv`
or `zeeman-liouv`. The context supplies the rotor-augmented generator and
relaxation operators; pulses and the interpulse delay propagate directly,
without a Hamiltonian rotor stack or `parameters['nphases']`.
`parameters['timestep']` samples only the finite echo detection window.
Retain `parameters['max_rank']` for Fokker-Planck rotor resolution. With
`state()` inputs, spin-tensor amplitudes have their own normalisation: compare
spectral shapes or use `zeeman-liouv` for amplitudes matched to `zeeman-hilb`.

## DEER

`esr_sol_pulsed/hard_3_pulse_deer_no.py` is the minimal two-label calculation.
The distance enters through `inter['coordinates']`, not through a coupling:
Spintropy computes the dipolar tensor from geometry, including the orientation
dependence of the g-tensors. The assumptions string is `'deer'`.

```python
sys['isotopes'] = ['E', 'E']
inter['zeeman'] = {'eigs': [None, None], 'euler': [None, None]}   # build, then fill
inter['zeeman']['eigs'][0] = [<gxx>, <gyy>, <gzz>]
inter['zeeman']['euler'][0] = [<a>, <b>, <g>]
inter['zeeman']['eigs'][1] = [<gxx>, <gyy>, <gzz>]
inter['zeeman']['euler'][1] = [<a>, <b>, <g>]
inter['coordinates'] = [[0.00, 0.00, 0.00], [<x>, <y>, <z>]]   # Angstrom
parameters['rho0'] = state(spin_system, 'Lz', 'E')
parameters['coil_prob'] = state(spin_system, ['L-'], [0])
parameters['ex_prob'] = operator(spin_system, ['Lx'], [0])
parameters['ex_pump'] = operator(spin_system, ['Lx'], [1])
parameters['stepsize'] = <time step, s>
parameters['nsteps'] = <steps>
parameters['output'] = 'brief'
parameters['grid'] = 'rep_2ang_3200pts_sph'
deer = powder(spin_system, deer_3p_hard_deer, parameters, 'deer')
```

The observable is `np.imag(deer['deer_trace'])`, and the basis is `zeeman-hilb`
with no approximation. Variants: `hard_3_pulse_deer_gd_1.py` for other label
chemistries, `hard_3_pulse_deer_exchange.py` when exchange coupling matters,
`soft_4_pulse_deer_2e.py` for shaped pulses and orientation selection,
`ridme_cu_nitroxide.py` and `sifter_nitroxide_powder.py` for the
relaxation-induced and single-frequency alternatives.

## DNP

`dnp_sol/solid_effect_freq_scan_1.py` scans the microwave frequency at one
crystal orientation using the `crystal` context with `dnp_freq_scan`, an
`IK-0` basis, `parameters['method'] = 'lvn-backs'` and
`parameters['needs'] = ['aniso_eq']`. Irradiation is `parameters['mw_pwr']`
(rad/s), `parameters['mw_frq']` (rad/s), `parameters['mw_oper']` (an `Lx`
electron operator) and `parameters['ez_oper']` (`Lz`). Relaxation is the
Weizmann model: `inter['weiz_r1e']`, `weiz_r2e`, `weiz_r1n`, `weiz_r2n` in
hertz plus the `weiz_r1d`/`weiz_r2d` dipolar matrices, with
`inter['temperature']` in kelvin. Field scans are
`solid_effect_field_scan_1.py` and `cross_effect_field_scan_1.py`; pulsed
schemes live in the `top_dnp`, `xix_dnp` and `novel_dnp` subdirectories.

MAS-DNP has a dedicated non-context driver, `masdnp`, returning the
steady-state enhancement directly (`dnp_mas/solid_effect_mas_powder.py`), with
`*_enlev.py`, `*_dynam.py` and `*_steady.py` companions decomposing the same
physics; these use `inter['equilibrium'] = 'dibari'`, the correct treatment for
a strongly polarised electron. Liquid-phase Overhauser DNP is
`dnp_liq/odnp_liquid_1.py`, running `liquid` with `dnp_time_dep` and `'esr'`
assumptions; transfer comes from Redfield dipolar cross-relaxation, so geometry
and `inter['tau_c']` are the physics, and detection is a row of `Lz` states so
each build-up is tracked separately.

## PHIP and SABRE

`parahydrogen/pasadena_propanal.py` is high-field PHIP: the hyperpolarised
initial state is two-spin longitudinal order on the former parahydrogen
protons, `state(spin_system, ['Lz', 'Lz'], [<spin a>, <spin b>])`, and the
sequence is `hp_acquire` with a small `parameters['pulse_angle']` in radians.
`altadena_propanal.py` is the low-field variant. `sabre_pyridine.py` is the
most instructive file here because it does field cycling explicitly: create at
the polarisation field, start from
`singlet(spin_system, <hydride a>, <hydride b>)`, evolve, disconnect the
hydrides with `decouple`, split the Hamiltonian with
`assume(spin_system, 'nmr', 'zeeman')` and
`assume(spin_system, 'nmr', 'couplings')`, then ramp by stepping
`Hc + field * Hz` with `step`. Any field-cycling problem can be built from that
pattern.

## Radical pairs, magnetic field effects, CIDNP

`spin_chemistry/singlet_yield_1.py` computes a MARY curve with
`M = liquid(spin_system, rydmr_exp, parameters, 'labframe')`. `sys['magnet']`
is `1` for normalisation and the real sweep is `parameters['fields']` in tesla,
alongside `parameters['rates']` in hertz, `parameters['electrons']` and
`parameters['needs'] = ['zeeman_op']`. The basis carries
`bas['projections'] = [0]` and permutation symmetry on equivalent protons via
`bas['sym_spins']`/`bas['sym_group']`, and ZTE must remain off (do not add
`'zte'` to `sys['enable']`) because the singlet start state is not the
thermal one. For Haberkorn
or Jones-Hore kinetics use `rydmr` with `inter['chem']['rp_theory']`,
`rp_electrons` and `rp_rates` (Hz) supplied together; the two routes must not
be mixed. Yield anisotropy uses `powder` with `parameters['sum_up'] = 0`,
returning per-orientation yields plus the grid structure
(`singlet_yield_anisotropy_1.py`). CIDNP is a different mechanism, handled
phenomenologically with `magpump` in `cidnp_pumping_2.py`; the explicit
geminate treatment, with reactant and product Liouville spaces stacked by hand,
is `cidnp_geminate.py`.

## Relaxation studies

`relaxation_theory/t1t2_strychnine.py` is the shortest useful file in the
library: build the system with a Redfield superoperator and call
`relaxan(spin_system)` for a printed rate table. No context, no pulse sequence.
To extract one rate by hand:

```python
R = relaxation(spin_system)
Lz = state(spin_system, 'Lz', '<isotope>')
Lp = state(spin_system, 'L+', '<isotope>')
R1 = -np.real((Lz.conj().T @ R @ Lz)[0, 0] / (Lz.conj().T @ Lz)[0, 0])
R2 = -np.real((Lp.conj().T @ R @ Lp)[0, 0] / (Lp.conj().T @ Lp)[0, 0])
```

Mechanisms one at a time: `dd_relaxation_1.py`, `dd_csa_xcorr_1.py`,
`quad_relaxation_1.py`, `scalar_relaxation_1.py`. TROSY selection is
`trosy_nh.py`; measurement experiments are `inv_rec_1.py` and
`cpmg_echo_train.py`; beyond Redfield theory, `sle_solid_limit.py`. Correlation
functions from molecular dynamics are in `relaxation_theory/from_md`.

## Chemical kinetics and exchange

`kinetics/exchange_symmetric.py` is the two-site template. Sites are chemical
subsystems, the rate matrix has columns summing to zero, and the initial state
is spread across subsystems with the `'chem'` qualifier.

```python
inter['chem'] = {}
inter['chem']['parts'] = [<spin indices of site 1>, <spin indices of site 2>]
inter['chem']['rates'] = np.array([[-<k12>, <k21>], [<k12>, -<k21>]])   # Hz
inter['chem']['concs'] = [<c1>, <c2>]
parameters['rho0'] = state(spin_system, 'L+', '<isotope>', 'chem')
```

Without `'chem'` the starting magnetisation would sit in one site only. Varying
the rates to walk the spectrum through coalescence is the cheapest validation
of an exchange model. `exchange_asymmetric.py` handles unequal populations,
`flux_symmetric.py` irreversible flux, `glucose_exsy_a.py` two-dimensional
EXSY, `relayed_hyperpol.py` polarisation relayed through a reaction, and
`equilibrate(rates, concs)` the equilibrium composition of a rate matrix.

## MRI, imaging, flow and diffusion

`imaging/phase_encoding_2d.py` is the reference; the `imaging` context takes no
assumptions argument. The spatial problem is a box, a voxel count and a
derivative operator; the sample is a set of phantoms Kronecker-multiplied with
spin states and relaxation operators.

```python
parameters['ro_grad_amp'] = <read gradient, T/m>
parameters['ro_grad_dur'] = <s>
parameters['pe_grad_amp'] = <phase gradient, T/m>
parameters['pe_grad_dur'] = <s>
parameters['t_echo'] = <echo time, s>
parameters['image_size'] = [<px>, <px>]
parameters['dims'] = [<x>, <y>]        # metres
parameters['npts'] = [<nx>, <ny>]      # voxels
parameters['deriv'] = ['period', 3]
R1, R2 = rlx_t1_t2(spin_system)
parameters['rlx_ph'] = [<R1 phantom>, <R2 phantom>]
parameters['rlx_op'] = [R1, R2]
parameters['rho0_ph'] = [<phantom>]
parameters['rho0_st'] = [state(spin_system, 'Lz', '1H')]
parameters['coil_ph'] = [<phantom>]
parameters['coil_st'] = [state(spin_system, 'L+', '1H')]
mri = imaging(spin_system, phase_enc_2d, parameters)
```

`sys['disable'] = ['pt', 'krylov']` is standard here. Variants:
`gradient_echo_1d.py`, `echo_planar_2d.py`, `press_2d_example.py`,
`diffusion_weighted_2d.py`. `nmr_diffusion/diffusion_test_1.py` solves the
diffusion equation with a ghost spin and `sys['magnet'] = 0`, with no spin
dynamics at all; use it to verify a spatial discretisation before adding
magnetisation. `microfluidics/plain_flow.py` runs the `meshflow` context on an
imported finite-element mesh; `reacting_flow_nmr.py` couples flow, diffusion,
reaction and NMR. Ultrafast experiments are `nmr_spen/ufcosy_2spin.py` and
`ufdosy_1spin.py`.

## Optimal control

`optimal_control/state_transfer_pro.py` is the full pattern: build the system,
normalise initial and target states, collect control and offset operators,
assemble the drift, hand a separate `control` structure to `optimcon`, optimise
with `fmaxnewton`.

For cooperative phase control, the `control['freeze']` mask matches the two
stacked pulse phase profiles: each pulse freezes only its own rows, in both
primary and impurity gradients; the objective is unchanged. An empty mask
freezes nothing. `grape_coop` retains the requested primary
fidelity and uses real-overlap auxiliary derivatives for its squared-impurity
penalty, including with nonunit targets. Zero real auxiliary overlaps and zero
impurity gradients are valid engine outputs. `fmaxnewton` checks only the
initial assembled gradient on unfrozen coordinates for all four methods, but
`grape_coop` provides no Hessian and supports only `lbfgs` and `rbfgs`
optimisation; do not reject individual auxiliary contributions. The initial
gradient norm must be at least `1e-6`, regardless of the objective value.
Objective-only calls with `control['max_iter'] = 0` do not apply the
initial-gradient check.

```python
from scipy.sparse.linalg import norm as spnorm  # state() returns a sparse column

rho_init = state(spin_system, ['Lz'], [<spin>])
rho_init = rho_init / spnorm(rho_init)
rho_targ = state(spin_system, ['Lz'], [<spin>])
rho_targ = rho_targ / spnorm(rho_targ)
H, _ = hamiltonian(assume(spin_system, 'nmr'))
H = frqoffset(spin_system, H, parameters)
control['drifts'] = [[H]]
control['operators'] = [<Lx and Ly operators per channel>]
control['off_ops'] = [<Lz operators per channel>]
control['offsets'] = [<offset ranges per channel, Hz>]
control['rho_init'] = [rho_init]
control['rho_targ'] = [rho_targ]
control['pwr_levels'] = 2 * np.pi * np.linspace(<lower>, <upper>, <n>)   # rad/s
control['pulse_dt'] = <slice duration, s> * np.ones(<n slices>)
control['penalties'] = ['NS']
control['p_weights'] = <weight>
control['method'] = 'lbfgs'
control['max_iter'] = <iterations>
spin_system = optimcon(spin_system, control)
pulse, _ = fmaxnewton(spin_system, grape_xy, guess)
```

The state normalisation is not cosmetic: the fidelity functional assumes unit
norm. `optimcon` cuts the ensemble cases into `max(poolsize(), 1)` contiguous
blocks, one per worker (`poolsize()` is the width of the session pool: the
worker count `sys['parallel']` gave `create()`, capped by the CPUs this
process may run on, or those CPUs without one), and records that width in
`control['pool_id']`; `ensemble` then
evaluates each block in `ens_block` as one `parfor()` item, so a worker receives
only the drift generators of its own block. `ensemble` refuses a call from
inside a worker, and refuses to run when `poolsize()` no longer equals the width
`optimcon` recorded: keep the CPU affinity and the worker count unchanged from
`optimcon` through `fmaxnewton` and any later `ensemble` evaluation (before the
first parallel loop, a `create()` can change the worker count), and re-run
`optimcon` if either changes. `control['freeze']` masks input-waveform coordinates after the full
distortion, phase, and power derivative pullback; frozen fidelity-gradient
entries and supported Hessian rows and columns are zero (distortion Hessians
remain unavailable). For `grape_curv`, the mask has exactly the shape of the
input curvilinear waveform, with coordinates in rows and time samples in
columns; it is applied after the user-supplied Jacobian pullback, not to
intermediate Cartesian controls. This also masks the pulled-back penalty
gradients. Sweeping `pwr_levels` and `offsets` makes B1 inhomogeneity and
transmitter misplacement part of the optimisation target rather than something
discovered afterwards. Verify by propagating with `shaped_pulse_xy` and taking
`np.real(rho_targ.conj().T @ rho)`. The `features_*.py` files demonstrate one
concept each (amplitude constraints, dissipative drift, time-step optimisation,
freezing, keyholes, multiple targets, phase cycling, wave bases); solid-state
control is `static_powder_control.py` and `mas_powder_control.py`. Nonempty
keyhole schedules with `newton` or `goodwin` are explicitly not implemented in
`sphten-liouv`, `zeeman-liouv`, or `zeeman-wavef`, at setup and direct
`grape_liouv` entry. First-order `lbfgs`/`rbfgs` keyhole methods, empty
schedules, and existing Hilbert-space keyhole Hessians remain available; no
algorithm is substituted. Hessian requests (`n_outputs=GrapeOutputs.HESSIAN`)
with nonempty state-vector keyholes are refused even when the configured
optimisation method is `lbfgs` or `rbfgs`. Analytically designed rather than
optimised pulses are propagated in
`shaped_pulses/shaped_pulse_gaussian.py` and its chirp, Q5 and SLR siblings.
Offset-independent adiabaticity inversion pulses (Tannus and Garwood, 1996)
come from `oia_pulse(npts, dur, bwidth, am_fun)`: an envelope callable that
maps a 1-D array of `npts` times on `[-1, 1]` to a finite floating-point 1-D
array that is non-negative and strictly positive at interior samples (zeros
allowed only at the two ends) in, Eq. 6 frequency sweep out, same output
format and adiabaticity calibration as `chirp_pulse`; the Table 1 envelopes are
one-line lambdas in its docstring, and `shaped_pulses/shaped_pulse_oia.py`
reproduces Figure 1 of the paper.
In `zeeman-hilb`, the third output of `shaped_pulse_xy` (requested with
`return_prop=True`) is the one-sided ordered propagator for every method:
reuse it as `P @ rho @ P.conj().T`, not `P @ rho`; requesting it leaves the
chosen two-sided state-propagation method unchanged.

## Fitting to experimental data

`fitting/fumarate_global.py` is the template. A driver loads and normalises the
data, sets a guess and the `fmin` termination options, and calls
`scipy.optimize.fmin` with a closure; a local error function unpacks the
parameter vector, rebuilds the spin system from scratch, simulates, resamples
onto the experimental axis, and returns a scalar residual.

```python
from scipy.interpolate import PchipInterpolator


def errfun(params):
    sys = {'output': 'hush', 'disable': ['hygiene']}  # mandatory inside the loop
    # ... absorb params, build sys/inter/bas, create, basis, simulate, apodise, FT ...
    axis_theo = sweep2ticks(parameters['offset'], parameters['sweep'], parameters['zerofill'])
    order = np.argsort(axis_theo)
    spec_theo = PchipInterpolator(axis_theo[order], spec_theo[order])(axis_expt)
    err = np.linalg.norm(spec_expt - spec_theo) ** 2
    return err
```

Four things make this work. `sys['output'] = 'hush'` and
`sys['disable'] = ['hygiene']` stop Spintropy flooding the console and repeating
consistency checks on every function evaluation. Linewidth and amplitude are
always fitted parameters, not fixed. The `PchipInterpolator` resampling onto
the experimental axis is what makes a pointwise residual meaningful; the sort
in front of it is there because the interpolator requires an increasing
abscissa and `sweep2ticks` returns a descending one. Relative weighting between
datasets comes from the pre-fit normalisation constants and nothing else; there
is no regularisation anywhere in the shipped examples. Variants worth copying:
disjoint spectral windows concatenated into one residual and
integral-normalised to their proton counts
(`fitting/fluoroalkanes/syn_difluorobutane.py`); parameters as offsets from
literature values, rates fitted in log space
(`fitting/nmr_kinetics/glucose_exsy_b.py`, whose MATLAB `'UseParallel'` option
and `if ~isworkernode` guard around the live plot have no Spintropy
counterpart, because `scipy.optimize.fmin` evaluates the residual serially and
there are no worker nodes to guard against; `'MaxIter',10` and
`'MaxFunEvals',Inf` are carried across unchanged as `maxiter=10` and
`maxfun=np.inf`).

Two fits need no optimiser. `fitting/nmr_rdc/saupe_example.py` reads
coordinates with `read_pdb_pro`, matches them to measured couplings, and gets
the Saupe order matrix from `S = rdc_fit(isotopes, xyz, rdc_hz)` by
pseudoinverse least squares, with `xyz2rdc` back-calculating for the
correlation plot. `karplus_curves/leu_chi_fit.py` calls
`A, B, C, sA, sB, sC = karplus_fit('<log directory>', [np.array([<i>, <j>, <k>, <l>])])`
over a DFT dihedral scan, where the four indices define the dihedral and the
coupling is read between atoms one and four; the returned curve is
`A * np.cos(np.deg2rad(phi)) ** 2 + B * np.cos(np.deg2rad(phi)) + C`.

## Singlet states

`singlet_states/m2s_example.py` converts magnetisation to singlet order with no
context: the Hamiltonian is built with
`H, _ = hamiltonian(assume(spin_system, 'nmr'))`, `Lx` and `Ly` operators are
passed to the kernel function
`m2s(spin_system, H, Cx, Cy, rho0, <J coupling, Hz>, <Zeeman frequency
difference, Hz>)`, and the population is read off by projecting onto
`singlet(spin_system, <spin a>, <spin b>)`. `s2m_example.py` is the reverse.
Both functions accept either sign of the coupling and of the frequency
difference: the echo-train repetition count uses their magnitudes and the phase
of the 90-degree pulse next to the lone tau delay follows the sign of J.
Lifetimes limited by intramolecular mechanisms are in the `decoherence_*.py`
files; `singlet_imaging_1.py` combines singlet order with the imaging context.

## Zero-field and low-field NMR

`nmr_zerofield/zero_field_methanol.py` sets `sys['magnet'] = 0`, uses
`'labframe'` assumptions, and calls `zerofield` through the `liquid` context.
Chemical shifts are irrelevant at zero field, so the spectrum is determined
entirely by J-couplings and magnetogyric ratios; permutation symmetry on
equivalent groups is the main cost saving.
`parameters['detection'] = 'uniaxial'` and `parameters['flip_angle']` describe
the readout, and subtracting `np.mean(fid)` before apodisation removes the DC
component. Related: `zero_field_benzene.py`, `small_field_acetonitrile.py`,
`field_drop_acetonitrile.py`.

## Paramagnetic NMR and partial alignment

`nmr_paramag/simple_pcs_1.py` introduces a point susceptibility centre through
`inter['suscept']['chi']` (a 3x3 tensor) and `inter['suscept']['xyz']` (its
position in Angstrom), giving both a pseudocontact shift and Curie relaxation.
`inter['rlx_keep'] = 'labframe'` matters here: the Curie mechanism is not
secular in the usual sense and is lost under a tighter truncation.
`point_vs_distr.py` compares the point-dipole approximation against a
distributed susceptibility, `dft_density.py` uses DFT spin densities, and
lanthanide-binding case studies are in `nmr_paramag/calbindin`.

Partial alignment is a separate mechanism. `liquid_crystals/rdc_twospin.py`
supplies `inter['order_matrix']` (a dimensionless 3x3 Saupe matrix) alongside
`inter['coordinates']`, and requests the RDC machinery with
`parameters['needs'] = ['rdc']` before calling `clip_hsqc`. The couplings
follow from geometry and order matrix; do not also add them by hand.

## Giant spin, lanthanides and molecular magnets

Hilbert-space problems with large multiplicities. `E<N>` declares an electron
of multiplicity `N`, so `E4` is S=3/2, `E8` is S=7/2, `E13` is J=6 and `E16` is
J=15/2. The field-scan drivers are called directly, without a context, and
`sys['magnet']` must be `1` whenever a driver or a sequence sweeps the field.
The exception is `giant_spin/case_studies`, where the pulsed-field magnetometry
scripts run `pulsed_field` through `crystal` and `powder` with the `labframe`
assumption set, `parameters['needs'] = ['zeeman_op']`, and
`parameters['sum_up'] = False` under `powder`. Those scripts take spin
operators from the spin system (`operator(spin_system, 'Lz', 'E17')`, never
`stevens` matrices, whose basis ordering is an assumption) and draw the
equilibrium magnetisation at a field other than `sys['magnet']` from the
kernel: build `H = H0 + B*Z` with `H0` the labframe Hamiltonian minus the
unit-field Zeeman operator and `Z, _ = hamiltonian(assume(spin_system,
'labframe', 'zeeman'))`, then `rho = equilibrium(spin_system, H)` and
`np.real(hdot(coil, rho))`, rather than re-deriving Boltzmann populations from
`eig`. The case studies reproduce the figures of arXiv:2609.16352 with that
paper's axis limits, colours, and state counts: the Mn trimer scripts run in
the paper's 16-state and 26-state effective bases from `mn3_trimer_basis.py`
(common eigenstates of the isotropic exchange and the total S_z, lowest per
S_z or all within 25 cm^-1), which `mn3_trimer_magn.py` feeds to
`pulsed_field` directly with the projected Hamiltonian,
`parameters['hzeeman']`, and observable after
`assume(spin_system, 'labframe')`, a legitimate way to run a field-sweep
sequence in a reduced basis without a context. Zero-field splitting via D and
E (`quartet_levels.py`):

```python
sys['magnet'] = 1.0                          # must be 1 for a field scan
inter['zeeman'] = {'matrix': [<3x3 g-tensor>]}
inter['coupling'] = {'matrix': [[zfs2mat(<D, Hz>, <E, Hz>, <a>, <b>, <g>)]]}
parameters['fields'] = [<lower>, <upper>]    # tesla
parameters['orientation'] = [<a>, <b>, <g>]  # radians
parameters['nstates'] = <levels to track>
fieldscan_enlev(spin_system, parameters)
```

Higher-rank crystal fields go in through `inter['giant']['coeff']`, a per-spin
list of rank-indexed vectors of length `2k+1` in hertz, with
`inter['giant']['euler']` giving a rotation per rank. Stevens parameters from a
ligand-field calculation are converted with `icm2hz` then `stev2sph` and
rotated with `wigner` (`dy_lft_single_1.py`). Drivers: `fieldscan_enlev` for
Zeeman diagrams, `fieldscan_magn` for finite-speed sweep magnetisation and
hysteresis, `eqmag` for equilibrium molar magnetisation (`create` and `basis`
must be re-run inside the loop when field or temperature changes), `fieldsweep`
for powder EPR (`lanthanide_powder.py`), `geffect` for the effective g-tensor
of a Kramers doublet. Relaxation work needs `sphten-liouv`:
`lanthanide_redfield.py` for electron T1 and T2 against the axial ZFS
parameter, `nuclear_relaxation_1.py` for nuclear relaxation near a
fast-relaxing ion by adiabatic elimination with `adelim`. Multi-centre clusters
use `sys['enable'] = ['sodd']` for spin-orbit corrections to the dipolar
couplings; exchange couplings enter `inter['coupling']['scalar']` in hertz in
the NMR convention.

## Tensor visualisation, quantum technology, fundamentals

Interaction tensors are rendered straight from the parser output, without
`g2spinach`: `props = gparse('<file>.log')` (or `oparse`, `c2spinach`), then
`cst_display(props, ['<element>'], <scaling factor>, None, options)` with
`options['style']` set to `'ellipsoids'` or `'harmonics'`. `efg_display` and
`hfc_display` take the same arguments, and the `None` fourth argument requests
automatic bonding at a 1.6 Angstrom cutoff. The scaling factor is a display
convenience with no physical meaning, and differs by orders of magnitude
between tensor types because their eigenvalues do. Examples: `cst_strychnine.py`, `efg_silicate.py`, `hfc_pyrene.py`.

`quantum_tech/jaynes_cummings_a.py` couples a spin to a cavity mode with a
finite photon-number ladder; the directory also covers Tavis-Cummings, Purcell
decay, vacuum Rabi splitting, transmons, STIRAP and NV centres
(`quantum_tech/diamond_defects`). `fundamentals` is where to look when a method
rather than an experiment is in question: `strong_coupling.py` and
`roof_effect.py` for second-order spectra, `state_spaces_1.py` for
correlation-order dynamics and the bypass route that assembles `L = H + 1j * R`
by hand instead of using a context, and the symmetry and state-space
restriction files for basis-truncation behaviour.
`extremes/high_symmetry_1.py` needs tens of cores and over a hundred
gigabytes; `nmr_stochastic/snmr_strychnine.py` requires a GPU.

## Exporting NMR and EPR data

For native Spintropy outputs, prefer
`jcamp_nmr(spin_system, parameters, signal, domains, info)` for 1D/2D/3D NMR
arrays and named quadrature structures, or
`jcamp_epr(spin_system, parameters, signal, kind, info)` for electron
acquisitions, processed spectra, returned field sweeps, and ENDOR RF scans. NMR
domains are in physical F1/F2/F3 order; 2D arrays are [F2,F1], while 3D arrays
are [F1,F2,F3]. No phase cycling or quadrature recombination is performed.
Frequency axes use `ft_axis` in Hz; NMR observation frequencies come from
nuclei and the field. For non-uniform EMR times or custom maps, use
`jcamp_signal` with explicit axis columns in array dimension order. The
wrappers' docstrings give the required ownership and method metadata, units,
and native row scan shapes.

Use `text = jcamp_export(data)` in `interfaces/jcamp/` for JCAMP-DX export.
The structure its docstring documents supplies ownership, typed blocks,
metadata, and either explicit traces, general NTUPLES pages, or peaks. Complex
traces retain separate real/imaginary channels; multidimensional and
hypercomplex data require explicit page coordinates and component names.
Multiple datasets become a LINK file. Set `data['filename']` to also write the
returned text. No FFT, referencing, normalisation, unit conversion, or integer
quantisation is performed. NMR observation frequency is in MHz; EMR microwave
frequency is in Hz. The caller supplies the experiment-specific metadata,
including pulse sequences and quadrature conventions. Tabulated abscissa units
must match the declared NMR/EMR type; NMR delay text must contain the finite
real numeric pair `(RD, ID)`. Multiplicity applies only to NMR peaks. Axis
units and core EMR methods are validated; NMR 5.01 permits `MAGNITUDE` and
`POWER` alongside `ARBITRARY UNITS`, without applying a transform. Add a PAGE
variable when replicate identity must be explicit to coordinate-keyed readers.

Supply `.SIMULATION SOURCE` and `.SIMULATION PARAMETERS` as non-empty ASCII
text (a string, or a list of lines), not numeric arrays.

Complex NMR quadratures use `ARBITRARY UNITS`; magnitude/power data must
be real and already transformed. NMR assignments may omit heights and method
comments; widths require a method description.
