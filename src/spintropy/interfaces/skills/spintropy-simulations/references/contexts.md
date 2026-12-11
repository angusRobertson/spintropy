# Contexts, pulse sequences, and processing

## Contents

- [The context call](#the-context-call)
- [Writing a pulse sequence](#writing-a-pulse-sequence)
- [The `state` and `operator` grammar](#the-state-and-operator-grammar)
- [The experiments library](#the-experiments-library)
- [Acquisition and processing conventions](#acquisition-and-processing-conventions)

The context sits between the spin system and the pulse sequence: it builds
the Hamiltonian, the relaxation and kinetics superoperators, performs
whatever orientational or spatial averaging the physical situation demands,
and calls the pulse sequence once per orientation or once in total. The pulse
sequence is a plain Python function that receives the generators and returns
whatever it computes; the context returns that unchanged, or averaged.

## The context call

`assumptions` is the string passed to `assume` when the Hamiltonian is built;
`imaging` and `meshflow` take no such argument. The grid-averaging contexts
return the grid they used in `parameters['sph_grid']` rather than as a second
output: `powder`, `singlerot`, `doublerot` and `floquet` all write it into the
caller's dictionary.

```python
answer = liquid(spin_system, pulse_sequence, parameters, assumptions)
answer = crystal(spin_system, pulse_sequence, parameters, assumptions)
answer = gridfree(spin_system, pulse_sequence, parameters, assumptions)
answer = powder(spin_system, pulse_sequence, parameters, assumptions)
answer = singlerot(spin_system, pulse_sequence, parameters, assumptions)
answer = doublerot(spin_system, pulse_sequence, parameters, assumptions)
answer = floquet(spin_system, pulse_sequence, parameters, assumptions)
answer = imaging(spin_system, pulse_sequence, parameters)
answer = meshflow(spin_system, pulse_sequence, parameters)
```

Fields common to the spectroscopic contexts - `liquid`, `crystal`, `powder`,
and the spinning ones:

| Field | Meaning |
|---|---|
| `parameters['spins']` | list of channel isotopes in channel order, e.g. `['1H', '13C']` |
| `parameters['offset']` | transmitter offset in Hz on each spin listed in `parameters['spins']`, in the same order |
| `parameters['rframes']` | rotating-frame specification, e.g. `[['13C', 2], ['14N', 3]]` for second-order in carbon-13 and third-order in nitrogen-14; the assumptions on those spins must then be laboratory frame |
| `parameters['needs']` | list of strings requesting extra quantities from the context (below) |
| `parameters['rho0']`, `parameters['coil']` | initial and detection states, usually built with `state` |

`parameters['needs']` is how a sequence asks the context for something only
the context can compute. The accepted strings differ by context:

| String | Effect | Available in |
|---|---|---|
| `'zeeman_op'` | lab-frame Zeeman part of the Hamiltonian, placed in `parameters['hzeeman']` | `liquid`, `crystal`, `powder` |
| `'rdc'` | processes residual anisotropic couplings from the user order matrix | `liquid` |
| `'rho_eq'` | thermal equilibrium with respect to the isotropic Hamiltonian, placed in `parameters['rho0']` | `liquid` |
| `'iso_eq'` | thermal equilibrium of the isotropic Hamiltonian into `parameters['rho0']` | `powder`, `singlerot`, `doublerot`, `floquet`, `gridfree` |
| `'aniso_eq'` | equilibrium recomputed from the full anisotropic Hamiltonian at the current orientation | `crystal`, `powder` |

### Context-specific parameters

| Field | Meaning | Contexts |
|---|---|---|
| `['orientation']` | row vector of three Euler angles in radians, relative to the input orientation | `crystal` |
| `['grid']` | spherical grid file name from `kernel/grids` (`leb_2ang_rank_*`, `rep_2ang_*`, `icos_2ang_*pts`, `single_crystal`) | `powder`, `singlerot`, `doublerot`, `floquet` |
| `['rate']` | spinning rate in Hz; positive for JEOL, negative for Varian and Bruker, whose rotation direction differs | `singlerot`, `floquet`, `gridfree` |
| `['axis']` | spinning axis as a normalised three-element vector, the direction about which the rotor turns | `singlerot`, `floquet`, `gridfree` |
| `['max_rank']` | maximum rotor harmonic (or Wigner D-function) rank retained; increase to convergence, a good first guess is the number of expected sidebands | `singlerot`, `floquet`, `gridfree` |
| `['rate_outer']`, `['rate_inner']`, `['axis_outer']`, `['axis_inner']`, `['rank_outer']`, `['rank_inner']` | the same three quantities for each of the two rotors | `doublerot` |
| `['tau_c']` | rotational diffusion correlation times in seconds; a scalar for isotropic diffusion, a 3x3 matrix for anisotropic | `gridfree` |
| `['serial']` | `True` disables automatic parallelisation | `powder`, `doublerot` |
| `['sum_up']` | `True` (default) returns the powder average, `False` returns a list of per-orientation answers | `powder`, `singlerot`, `doublerot`, `floquet` |

In `powder`, `parameters['rho0']` may be a callable of the three ZYZ
active Euler angles. In `singlerot`, two-angle grids belong in Liouville
space and three-angle grids in Hilbert space; `singlerot` supports
arbitrary-order rotating-frame corrections and `floquet` does not.
`doublerot` supports the same opt-in FFT differentiation in both Liouville
formalisms. It uses independent outer and inner phase axes, keeps their
specified ranks, and passes polyadic Hamiltonian/rotor, relaxation, and
kinetics generators to the callback. Use implicit exponential actions; the
Hilbert Hamiltonian-stack route is unchanged.

For traditional MAS stacks, `rotor_stack` applies its explicit assumptions
to both Hamiltonian construction and numerical `parameters['rframes']`,
regardless of prior assumptions on the input object. Numerical frames reject
all spins under `nmr`/`cavity`, electrons under `esr`/`deer`/`deer-zz`/
`spin-phonon`, and spin-half nuclei under `qnmr`. Nuclear frames remain
allowed under the electron-only sets, as do higher-spin nuclei under `qnmr`.
Numerical frames are not implemented for `se_dnp_h+`, `se_dnp_h-`, or
`se_dnp_h0`: these carrier-free solid-effect components are not complete
laboratory Hamiltonians. Their empty-frame rotor stacks remain available.
`gridfree` performs the spherical integration inside the SLE formalism, so
supplying `parameters['grid']` is an error; it is Liouville-space only, and
its correlation times go in `parameters['tau_c']`, not `inter['tau_c']`,
which is used only by the Redfield module.

`imaging` builds the spatial Fokker-Planck generator from `parameters['u']`,
`['v']`, `['w']` (X, Y, Z velocity components at each sample point, m/s),
`parameters['diff']` (diffusion coefficient or 3x3 tensor in m^2/s, for the
case where it is the same in every voxel) or the per-voxel components
`parameters['dxx']` … `parameters['dzz']`, `parameters['dims']` (3D box
dimensions in metres), `parameters['npts']` (points per dimension), and
`parameters['deriv']`, either `['fourier']` or `['period', n]` for n-point
central finite differences with periodic boundary conditions. Three phantoms
are mandatory, each a pair of a spatial intensity list and an operator or
state list:

```python
parameters['rlx_ph'] = [Ph1, ..., PhN]
parameters['rlx_op'] = [R1, ..., RN]
parameters['rho0_ph'] = [Ph1, ..., PhN]
parameters['rho0_st'] = [rho1, ..., rhoN]
parameters['coil_ph'] = [Ph1, ..., PhN]
parameters['coil_st'] = [rho1, ..., rhoN]
```

The relaxation pair is `_ph`/`_op`; the state pairs are `_ph`/`_st`, and the
consistency checks enforce those names. The `rho0_op`/`coil_op` slip in the
file header has no counterpart here - `imaging.py`'s module docstring writes
`rho0_st` and `coil_st`, and so does the live `imaging.m`; only the frozen
`Spinach-main` copy still carries it. Each `Ph` has the dimension of the
voxel grid, and each `rho` comes from `state`. The direct product order is
Z(x)Y(x)X(x)Spin, corresponding to column-wise vectorisation of a 3D array
with dimensions ordered `[X Y Z]`. `meshflow`, the microfluidics and
magnetohydrodynamics context on an imported mesh, needs five phantom pairs on
the same pattern: `H_ph`/`H_op`, `R_ph`/`R_op`, `K_ph`/`K_op`,
`rho0_ph`/`rho0_st`, `coil_ph`/`coil_st`.

For imaging flow/diffusion with `parameters['deriv'] = ['fourier']` and
polyadics enabled, `hydrodynamics` retains FFT derivative cores rather than
dense matrices. These outputs and the inherited `v2fplanck` flow/diffusion
generators are action-only: neither `inflate` nor `full` can materialise them.
Disable polyadics when a sparse numeric operator is required. Tensor ordering,
physical lengths, and products of first derivatives in `v2fplanck` are
unchanged, including even-grid Nyquist treatment. The periodic
finite-difference option is unchanged.

### What the context hands to the sequence

The three or five positional arguments after `parameters` are not always what
their names suggest, and a sequence written for one context will not always
run under another.

| Context | Call made |
|---|---|
| `liquid`, `crystal`, `gridfree` | `pulse_sequence(spin_system, parameters, H, R, K)` |
| `powder` | `pulse_sequence(spin_system, localpar, H, R, K)`, once per orientation |
| `singlerot` | Liouville space: the third argument is the Fokker-Planck generator; Hilbert space: a stack of Hamiltonians, one per rotor phase |
| `doublerot` | Liouville space: third argument is `L + 1j * M`, including both rotor turning terms; `zeeman-hilb`/`zeeman-wavef`: a list of Hamiltonians over the two rotor phases |
| `floquet` | third argument is the Floquet generator |
| `imaging`, `meshflow` | `pulse_sequence(spin_system, parameters, H, R, K, G, F)` |

`G` is the list of gradient operators and `F` the diffusion-and-flow
generator. All contexts that build a spatial subspace also set
`parameters['spc_dim']` and `parameters['spn_dim']`, the spatial and spin
subspace dimensions, before calling the sequence; `crystal` sets `spc_dim`
to 1.

For a standalone periodic Fourier Laplacian, call
`fourlap_poly(spin_system, npoints, extents)` to honour the polyadic enable
switch. The original two-argument `fourlap` remains explicit. The implicit
second derivative retains the even-grid Nyquist mode; it is not a substitute
for squaring a first derivative whose Nyquist action is zero.

## Writing a pulse sequence

```python
def my_sequence(spin_system, parameters, H, R, K): ...
```

Assemble the Liouvillian yourself, in this form and no other:

```python
L = H + 1j * R + 1j * K
```

Build pulse and detection operators with `operator` and `state`, propagate
with `evolution`, `step`, or `krylov`, and return the result. Assume nothing:
check with `in` and either supply a documented default or fail. Imaging
sequences additionally receive `G` and `F` and assemble the background
generator as `B = H + F + 1j * R + 1j * K`.

| Function | Signature |
|---|---|
| `evolution` | `answer = evolution(spin_system, L, coil, rho, timestep, nsteps, output, destination)` |
| `step` | `rho = step(spin_system, L, rho, time_step)` |
| `krylov` | `answer = krylov(spin_system, L, coil, rho, timestep, nsteps, output)` |
| `propagator` | `P = propagator(spin_system, L, timestep)` |

`evolution` supports all of the following `output` strings. `krylov` supports
all of them except `'total'`, which requires the infinite-time integration
implemented by `evolution`.

| String | Returns |
|---|---|
| `'final'` | final state vector, or a horizontal stack thereof |
| `'trajectory'` | the stack of state vectors over the requested steps |
| `'total'` | integral of the observable trace from start to infinity; requires relaxation and is supported by `evolution` only |
| `'refocus'` | evolves the first vector zero steps, the second one step, the third two, matching indirect evolution after a refocusing pulse |
| `'observable'` | time dynamics of one observable against `coil` |
| `'multichannel'` | several observables as rows, `coil` carrying one column each; a channels-by-time-by-states array for a stack of initial states |

The optional `destination` argument to `evolution` is a state for
destination-state screening. `krylov` is for the case where `exp(L)` will not
fit in memory but `L` will.

`step` computes the action of the matrix exponential without forming it. Pass
one matrix for the centre-point piecewise-constant rule, `[left, right]` for
piecewise-linear, `[left, midpoint, right]` for piecewise-quadratic. Ideal
hard pulses are `step` calls with a pulse operator and the flip angle in
place of the time step:

```python
Ly = operator(spin_system, 'Ly', parameters['spins'][0])
rho = step(spin_system, Ly, rho, np.pi / 2)
```

Coherence selection is analytical rather than by phase cycling:

- `rho = coherence(spin_system, rho, spec)` keeps chosen coherence orders;
  `[['13C', [1, -1]], ['1H', -1]]` keeps states with ((1 OR -1 on 13C) AND
  (-1 on 1H)). `'electrons'`, `'nuclei'`, and `'all'` work in place of an
  isotope name.
- `rho = correlation(spin_system, rho, orders, spins)` keeps chosen spin
  correlation orders; `orders` is a list.
- `rho = homospoil(spin_system, rho, zqc_flag)` emulates a strong homospoil
  gradient, keeping only states of zero frequency with respect to the
  carriers. `zqc_flag` is `'keep'`, which lets zero-quantum coherences
  survive as they do experimentally, or `'destroy'`.
- `L, rho = decouple(spin_system, L, rho, spins)` wipes interactions and
  populations involving the named spins until `L` is rebuilt.
- `rho = spinlock(spin_system, Lx, Ly, rho, direction)` applies an analytical
  spin lock.

The first three require `sphten-liouv`; all three support Fokker-Planck
direct products.

`dnp_freq_scan` honours the polyadic enable switch for `fp-gmres`, using FFT
phase differentiation and a spin-sized Fourier-block preconditioner.
Nonconverged implicit solves fail explicitly. `fp-backs` retains direct matrix
solves, and LvN methods are unchanged. This is a CPU steady-state route, not
GPU GMRES.

## The `state` and `operator` grammar

```python
rho = state(spin_system, states, spins, method)
A = operator(spin_system, operators, spins, operator_type, fmt)
```

Both take the same descriptor grammar, in four forms.

| Form | Example | Result |
|---|---|---|
| string, string | `state(spin_system, 'Lz', '13C')` | sum of the single-spin objects over all spins of that isotope |
| string, list | `operator(spin_system, 'Lz', [0, 1, 3])` | sum over the numbered spins |
| list, list | `state(spin_system, ['Lz', 'L+'], [0, 1])` | the product state LzS+ - density matrix in Hilbert space, state vector in Liouville space |
| projection numbers | `state(spin_system, [-1 / 2, 1 / 2, 0])` | wavefunction formalism only, in a `['1H', '1H', '14N']` system; no third argument |

Valid labels are `'E'` (identity), `'Lz'`, `'Lx'`, `'Ly'`, `'L+'`, `'L-'`,
`'Tl,m'` (irreducible spherical tensor with integer `l` and `m`, e.g.
`'T2,0'`), and the Zeeman-basis central-transition operators `'CTx'`,
`'CTy'`, `'CTz'`, `'CT+'`, `'CT-'`. Valid spin specifications are standard
isotope names plus `'electrons'`, `'nuclei'`, and `'all'`.

`method` in `state` applies in `sphten-liouv` and is ignored in the Zeeman
formalisms: `'exact'` is the default and correctly normalised, `'cheap'`
skips normalisation and is much faster for very large spin systems, and
`'chem'` weights the exact vector by the concentrations in
`inter['chem']['concs']`. `operator_type` applies in Liouville space and is
ignored in Hilbert space: `'comm'` (commutation, the default), `'left'`,
`'right'`, `'acomm'`. `fmt` is `'csc'` for a SciPy sparse matrix (default) or
`'xyz'` for a `[rows, cols, vals]` array; adding `'op_cache'` to
`sys['enable']` turns on operator caching.

A product of two commutation superoperators is not the commutation
superoperator of the product. In Liouville space you cannot build single-spin
superoperators and multiply them together; ask `operator` for the product
form directly.

Typical usage inside a sequence, and the pattern used throughout
`experiments/`:

```python
parameters['rho0'] = state(spin_system, 'Lz', parameters['spins'][1], 'cheap')
parameters['coil'] = state(spin_system, 'L+', parameters['spins'][1], 'cheap')
Lx_F1 = operator(spin_system, 'Lx', parameters['spins'][0])
Ly_F2 = operator(spin_system, 'Ly', parameters['spins'][1])
```

Thermal equilibrium comes from
`rho = equilibrium(spin_system, H, Q, euler_angles)`, isotropic if `Q` and the
angles are omitted, or from `parameters['needs'] = ['rho_eq']` and its
context-specific relatives.

## The experiments library

Ready-made sequences live in `experiments/`. The standard signature is
`fid = NAME(spin_system, parameters, H, R, K)`; imaging and spatially encoded
sequences add `, G, F`. A handful take only `(spin_system, parameters)`
because they build their own generators.

**1D and general** - `acquire` (forward evolution and acquisition),
`hp_acquire` (hard pulse), `sp_acquire` (Fokker-Planck soft pulse),
`holeburn`, `cpmg`, `inv_rec`, `sat_rec`, `traject`, `slowpass`
(frequency-domain slow passage), `respiration`, `cp_acquire_soft`,
`cp_contact_hard`, `cp_contact_soft`, `relaxan`, `eqmag`, `fieldsweep`,
`fieldscan_enlev`, `fieldscan_magn`, `rapidscan`.

`acquire` takes `sweep` (Hz), `npoints`, `rho0`, `coil`, `decouple` (e.g.
`['15N', '13C']`), and optionally `homodec_oper` with `homodec_pwr` (Hz) and
`dead_time` (seconds). `hp_acquire` adds `pulse_op` and `pulse_angle`
(radians), with optional `echo_time`, `echo_oper`, `echo_angle`.
`sp_acquire` adds `pulse_frq` (Hz, relative to the current rotating frame),
`pulse_phi` (rad), `pulse_pwr` (rad/s), `pulse_dur` (s), `pulse_rnk`
(Fokker-Planck cut-off rank - start at 2 and increase until the answer stops
moving), and `method` (`'expv'`, `'expm'`, `'evolution'`). When `sim2liouv`
admits a Hilbert-space sequence, it converts `homodec_oper` into a
commutation superoperator alongside the other operator-like fields.

**Liquid-state 2D** (`experiments/nmr_liquids/`) - `cosy`, `gcosy`,
`ct_cosy`, `dqf_cosy`, `ecosy`, `tocsy`, `noesy`, `roesy`, `hoesy`,
`noesyhsqc`, `hsqc`, `clip_hsqc`, `ct_hsqc`, `hmqc`, `hmbc`, `hetcor`,
`coloc`, `inept`, `dept`, `deptq`, `inadequate`, `inadequate_2d`, `mqs`,
`mqs_refocus`, `crazed`, `pansy_cosy`, `pansy_triple`.

`hsqc` takes `sweep` and `npoints` as `[F1, F2]` lists, `spins` as
`[F1, F2]` nuclei, `parameters['J']` (working scalar coupling, Hz),
`decouple_f2` (nuclei decoupled in F2) and `decouple_f1` (nuclei receiving
midpoint 180-degree refocusing pulses in F1); it defaults `rho0` to `'Lz'`
and `coil` to `'L+'` on `parameters['spins'][1]`. `noesy` takes
`parameters['tmix']` (mixing time, seconds) and `parameters['oldschool']` to
disable the homospoil gradient before mixing. `gcosy` takes
`parameters['angle']` (second pulse angle in radians, allowing COSY45 and
COSY60), `g_amp` (Gauss/cm, default 3), `g_dur` (seconds, default 2e-3),
`g_stab_del` (default 2e-4), `s_len` (active sample length in cm, default
1.5), and `parameters['pathway']`, one of `'P'` (default), `'N'`, or `'P+N'`.

Natural-abundance simulations should use isotope dilution -
`subsystems = dilute(spin_system, isotope, tuples)` returns a list of
spin systems, one per isotopomer, to be looped over. `kill_spin` (also used
by `dilute`) reindexes retained bosonic-mode parameters, pair couplings, and
nested spin-modulation blocks. It clears mode assumption strengths and
removes the mode container when no C, V, or T particles remain; rebuild the
basis and assumptions afterwards. After removing the final mode, ordinary
spin-only assumption sets and retention options apply.

**Bruker ports** (`experiments/bruker/`) - literal translations of the
echo/antiecho gradient-selected pulse programs: `hmqcetgp`, `hmqcetgpsi`,
`hsqcetgp`, `hsqcetgpsi`, `hsqcedetgp` (multiplicity-edited); the `si`
variants are sensitivity-improved.

**Protein** (`experiments/nmr_protein/`) - `hnca`, `hnco`, `hncoca`,
`hncaco`, `hcanh`, `hcch_cosy`, all with pre-set protein J-couplings.

**Solids** (`experiments/nmr_solids/`) - `cn2d_dq`, `cn2d_sq`, `dante`,
`fslghetcor`, `mqmas`, `pdsd`, `redor`, `wise`. Overtone and NQR variants are
in `experiments/overtone/` (`overtone_a`, `overtone_cp`, `overtone_dante`,
`overtone_pa`) and `experiments/nqr/nqr_pa.py`.

**EPR dipolar** (`experiments/esr_dipolar/`) - `deer_3p_hard_deer`,
`deer_3p_hard_echo`, `deer_3p_soft_deer`, `deer_3p_soft_hole`,
`deer_4p_soft_deer`, `deer_4p_soft_hole`, the diagnostic suites
`deer_3p_soft_diag(spin_system, parameters)` and `deer_4p_soft_diag`, the
analytical two-spin trace `deer = deer_analyt(D, J, t)`, plus `eseem`,
`oopeseem`, `ridme`, and `sifter`.

**EPR hyperfine** (`experiments/esr_hyperfine/`) - `endor_cw` (fast
isotropic CW-ENDOR), `endor_davies` (explicit soft pulses, orientation
selection), `endor_mims`, `endor_mims_ideal`, `endor_mims_echo`, `hyscore`.

**Hyperpolarisation** (`experiments/hyperpol/`) - `dnp_field_scan`,
`dnp_freq_scan`, `dnp_time_dep`, `beamdnp`, and the pairs `noveldnp`,
`topdnp`, `xixdnp` with their `_steady` steady-state versions.
`solid_effect(spin_system, parameters)` and `masdnp(spin_system, parameters)`
build their own generators and take no `H, R, K`.

**Imaging** (`experiments/imaging/`, signature `(…, H, R, K, G, F)`) -
`basic_1d_hard`, `slice_select_1d`, `spin_echo`, `grad_echo`,
`phase_enc_2d`, `phase_enc_3d`, `epi_2d`, `epi_3d`, `fse`, `spiral`,
`cpmg_dec`, `udd_dec`, `dpfgse_select`, `dpfgse_suppress`, `press_1d`,
`press_2d`, `press_voxel_1d`, `press_voxel_2d`, `press_voxel_3d`. The
parameter idiom, from `phase_enc_2d`: `t_echo` (seconds), `pe_grad_amp` and
`ro_grad_amp` (T/m), `pe_grad_dur` and `ro_grad_dur` (seconds), `image_size`,
and the optional `diff_g_amp`.

**Spatially encoded and diffusion** (`experiments/spen/`, also
`(…, H, R, K, G, F)`) - `psyche`, `psycosy`, `spencosy`, `spendosy`,
`spendosycosy`, `ufmq`, `dosy_oneshot`, `idosyzs`, `st_ideal`.

**Other** - `experiments/zulf/` (`zerofield`, `zulf_abrupt`),
`experiments/singlets/` (`m2s`, `s2m`, both
`(spin_system, L, Hx, Hy, rho, J, delta_v)`), `experiments/spin_chem/`
(`rydmr`, `rydmr_exp`), `experiments/microfluidics/simple_flow` (meshflow
context), `experiments/rdc/`, and `experiments/pseudocon/`.

## Acquisition and processing conventions

For nD experiments `parameters['sweep']`, `parameters['npoints']`, and
`parameters['zerofill']` become lists ordered `[F1, F2]`, and
`parameters['spins']` lists the channels in the same order. The FID array is
laid out with axis 0 as F2 (direct) and axis 1 as F1 (indirect), so
`zerofill[1]` is used for the F2 transform and `zerofill[0]` for F1.

Quadrature in the indirect dimension is arithmetic in the calling script,
not a library function. Sequences that produce States data return `fid['cos']`
and `fid['sin']`; sequences that produce echo/anti-echo data return
`fid['pos']` and `fid['neg']`.

```python
# States (hypercomplex)
fid['cos'] = apodisation(spin_system, fid['cos'], [['sqcos'], ['sqcos']])
fid['sin'] = apodisation(spin_system, fid['sin'], [['sqcos'], ['sqcos']])
f1_cos = np.real(fftshift(fft(fid['cos'], parameters['zerofill'][1], axis=0), axes=0))
f1_sin = np.real(fftshift(fft(fid['sin'], parameters['zerofill'][1], axis=0), axes=0))
f1_states = f1_cos - 1j * f1_sin
spectrum = fftshift(fft(f1_states, parameters['zerofill'][0], axis=1), axes=1)

# Echo/anti-echo
f1_pos = fftshift(fft(fid['pos'], parameters['zerofill'][1], axis=0), axes=0)
f1_neg = fftshift(fft(fid['neg'], parameters['zerofill'][1], axis=0), axes=0)
fid = f1_pos + np.conj(f1_neg)
spectrum = fftshift(fft(fid, parameters['zerofill'][0], axis=1), axes=1)
```

Magnitude-mode 2D data are transformed in one call, with the argument order
`fft2(fid, s=(parameters['zerofill'][1], parameters['zerofill'][0]))`.

### Apodisation

```python
fid = apodisation(spin_system, fid, winfuns, fp_half)
```

`winfuns` is a list of lists, one entry per FID dimension,
indexed by absolute dimension number; an empty list `[]` means "do nothing in
this dimension" and also excludes it from first-point halving. `fp_half`
defaults to `True`; set it to `False` when applying several windows to
the same dimension in sequence, so the first point is halved only once.

| Window | Definition |
|---|---|
| `'none'` | ones; the first point is still halved |
| `'crisp'` | cos(x)^8 half-bell over [0,pi/2] |
| `'cos'` | cos(x) over [0,pi/2] |
| `'sqcos'` | cos(x)^2 over [0,pi/2] |
| `'sin'` | sin(x) over [0,pi] |
| `'sqsin'` | sin(x)^2 over [0,pi] |
| `'exp',k` | exp(-k*x), x in [0,1]; k e-folds of decay by the last FID point |
| `'gauss',k` | exp(-k*x^2), x in [0,1] |
| `'kaiser',k` | `scipy.signal.windows.kaiser(npts, k)`, sidelobe attenuation |
| `'bad-z1',k` | misset Z1 shim (sinc); k=10 is a reasonable 1H 600 MHz guess |
| `'bad-z2',k` | misset Z2 shim (Fresnel); k=40 is a reasonable guess |

The five parameterised windows must be given as `['name', k]` with `k` a
finite real scalar; the other six error if handed a parameter.

### Fourier transform

There is no FT wrapper - NumPy's `fft`, `fft2`, and `fftshift` are called
directly. The 1D idiom is

```python
fid = apodisation(spin_system, fid, [['exp', 6]])
spectrum = fftshift(fft(fid, parameters['zerofill']))
```

Explicit axes, when needed: `ax = ft_axis(offset, sweep, npoints)`,
`f_shift, f, df = fft_freq_axis(npts, dt, zf)`,
`t_shift, t, dt = ifft_time_axis(npts, df, zf)`,
`axis_hz = sweep2ticks(offs, sweep, npoints)`.

### Plotting

```python
plot_1d(spin_system, spectrum, parameters, **kwargs)
axis_f1, axis_f2, spectrum = plot_2d(spin_system, spectrum, parameters, ncont, delta, k, ncol, m, signs)
```

`plot_1d` passes `**kwargs` through to Matplotlib's `plot`, splits complex
spectra into real and imaginary traces with a legend, and requires
`spectrum.shape[0]` to equal `parameters['zerofill']` (filled from
`parameters['npoints']` if `zerofill` is absent). It reads
`parameters['sweep']`, `parameters['offset']`, `parameters['spins']` (exactly
one element), `parameters['axis_units']`, `parameters['derivative']`, and
`parameters['invert_axis']`.

Axis units are converted in `axis_1d`, which accepts `'ppm'`, `'Gauss'`,
`'mT'`, `'Hz'`, `'kHz'`, `'MHz'`, `'MHz-labframe'`, `'GHz'`,
`'GHz-labframe'`, `'gtensor'`, and `'points'`. Magnetic-field units use the
free-electron g-tensor, and `'ppm'` errors if the magnet field is zero.
`plot_2d` accepts a shorter list - `'ppm'`, `'Gauss'`, `'Hz'`, `'kHz'`,
`'MHz'`, `'points'` - and `plot_3d` only `'ppm'`, `'Gauss'`, `'Hz'`.

All nine `plot_2d` arguments are mandatory. `delta` is a four-vector
`[posmin, posmax, negmin, negmax]` in [0,1], ascending within each pair;
`ncont`, `k`, `ncol`, and `m` are positive integers; `signs` is
`'positive'`, `'negative'`, or `'both'`. A working call:

```python
plot_2d(spin_system, np.real(spectrum), parameters, 20, [0.02, 0.2, 0.02, 0.2], 2, 256, 6, 'both')
```

`plot_2d` transposes internally and reverses both axes, so the F2-in-axis-0
convention above comes out the right way round. In `slice_2d`, clicking a
point selects a row for the F1 trace and a column for the F2 trace. Related
plotters:
`plot_3d(spin_system, spectrum, parameters, nsurf, delta, k, signs)`,
`stack_2d(spin_system, spectrum, parameters, stack_dim, alpha_fun)`,
`slice_2d` and `int_2d` (as `plot_2d`, `int_2d` with a trailing filename),
`plot_uf`, and `mri_2d_plot(mri, parameters, method)` with `method` in
`{'image', 'phantom', 'k-space'}`. Cropping is
`spec, parameters = crop_2d(spin_system, spec, parameters, crop_ranges)` with
`crop_ranges = [[f1_min, f1_max], [f2_min, f2_max]]` in ppm only. Figures use
the house wrappers `kfigure`, `ktitle`, `kgrid`, `kxlabel`, `kylabel`,
`kzlabel`, `klegend`, `kletter`, `kcolourbar`, and `scale_figure`.
`kletter(letter_label, ax=None)` takes a one-character string and draws a bold
panel letter inside the plot box of `ax`, or of the current axes when `ax` is
omitted, with its left edge and its cap line 10 points from the left and the top
edge of the box; the offsets are computed when it is called, so call it after
the figure has its final size and all of its axes in place (under a
`layout='constrained'` or `'tight'` engine, draw the figure once first, because
that is when such a layout moves the axes); `fig2tiles` re-applies the
letters, which carry the gid `'kletter'`, on the retiled axes of a merged
figure.

### Matrix-free single-rotor propagation

For a Liouville `singlerot` calculation, `'polyadic'` in `sys['enable']`
applies the rotor derivative through FFTs at the same `2 * max_rank + 1` phase
points. This changes storage and multiplication, not the rotor truncation or
powder-phase averaging. The callback receives a polyadic generator: use `step`
or `evolution` exponential actions, not explicit matrix exponentiation,
indexing, or materialisation. `echo_sweep` supports this route, and analytical
`sphten-liouv` decoupling uses buffered diagonal projections for implicit
generators. The default explicit derivative and the Hilbert Hamiltonian-stack
route are unchanged.

The derivative is composed through ordinary multiplication of three polyadics:
inverse FFT times multiplier times FFT. The multiplier is a sparse diagonal
numeric core built once on the CPU. Only the transforms are callables; their
adjoints include the FFT normalisation of NumPy's `fft` and `ifft`, which is
MATLAB's. At core creation, pass
`{'action': fwd, 'adjoint': adj, 'dims': [nrows, ncols]}` in the core list of
`Polyadic`. The object owns those dimensions and adjoints internally; the
callables accept only numeric blocks, with no command protocol. Each is handed
a read-only array and returns a new one, and a polyadic that crosses a
`parfor` pool is pickled, so the callables are module-level functions or
`functools.partial` over them, never lambdas or closures. `full` and `inflate`
reject implicit cores. Compatible one-element right-hand states, dense or
sparse, use ordinary numeric multiplication rather than deferred operator
scaling. Numeric scalar affixes retain their dimensions and inflate to
explicit matrices; `isreal` classifies their stored identity coefficients,
while opaque callable cores remain conservatively non-real. Converge rotor
rank independently of this storage choice. MATLAB uploads the assembled
polyadic generator to the GPU on the executing orientation worker and reuses
its GPU factors; here `gpu_array` of a polyadic is a no-op that warns, and an
implicit generator acts on the host.

`shaped_pulse_af` also uses the shared `fourdif(spin_system, N, m)` phase
derivative when polyadics are enabled and its method is `'expv'` or
`'evolution'`. The `'expm'` method retains an explicit phase derivative, but
requires materialisable background and RF operators. A Fourier-flow background
constructed with polyadics enabled is action-only and is rejected by
`'expm'`; disable polyadics before constructing that background when an
explicit effective pulse propagator is required. Changing the switch at the
pulse call does not materialise an existing implicit background.

`fourdif(spin_system, N, m)` returns the same canonical `[0, 2*pi)` grid in
both modes. Its second output is explicit unless `spin_system['sys']['enable']`
contains `'polyadic'`; then it is an implicit FFT derivative. For period
`extent`, multiply it by `(2*pi/extent)**m`. Matrix-only callers must use a
local system copy without the polyadic option.
