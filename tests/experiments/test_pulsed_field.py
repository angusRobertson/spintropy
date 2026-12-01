"""Tests for experiments/pulsed_field.py.

The oracles are independent of the function under test:

- with the bath switched off (I0=0) the answer must be the coherent staircase
  propagation exp(-1i*H_n*dt), built here from scipy's expm at the stair
  midpoints, and nothing else;
- at a constant field the bath must carry the system to exp(-hbar*H/kT)/Z of
  the stair Hamiltonian, built here from scipy's expm;
- the split step must converge to the exact propagator of the full generator
  -1i*H_comm+R at second order in the stair width, as the header says;
- the initial state is the thermal state of the field-free Hamiltonian, which
  also proves that the 1 Tesla Zeeman term supplied by the context was removed.

The output contract is the one the case-studies callers are written against:
answer['t'] and answer['field'] of shape (nrec,), answer['obs'] of shape
(nrec, ncoils) even for one coil, nrec = floor(nsteps/nout).

The main test system is a spin-1 with a random REAL-symmetric field-free
Hamiltonian, a Zeeman operator along Z, and the adjacent-projection coupling
operator every Spinach caller uses. With every operator real, the eigenvectors
are real, and a whole class of mistakes -- a reversed phase sign, a plain
transpose where the .m has a conjugate transpose -- only turns rho into
conj(rho), which no real observable can see. The coherent-staircase and
split-step tests therefore also run on a COMPLEX Hermitian system: a
complex field-free Hamiltonian (sine-type crystal-field terms, as Spinach's
Ho case study has), a Zeeman operator with transverse components (an
anisotropic g-tensor at a general orientation), a complex coupling operator,
and an S_y coil.

The system is fed to the function directly, as mn3_trimer_magn.m does, with a
spin system from create() and assume('labframe'); the context tests at the end
go through crystal() and powder().
"""

from __future__ import annotations

import io

import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse as sps
from scipy.interpolate import PchipInterpolator

from spintropy import assume, basis, create, crystal, operator, powder, pulsed_field, rlx_phonon

# Phonon bath temperature, Kelvin
TEMPERATURE = 2.0

# Electron Zeeman operator per Tesla along Z, rad/s/T, for g close to 2
GAMMA = 2 * np.pi * 28e9

# Super-Ohmic bath; this I0 gives relaxation rates of order 1e9 s^-1 here
ALPHA = 2
I0_STRONG = 4e-15

# Stair width, seconds
DT = 1e-11

# Spin-1 operators in the Zeeman basis, projections +1, 0, -1
SZ = np.diag([1.0, 0.0, -1.0])
SP = np.sqrt(2) * np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]])
SX = (SP + SP.T) / 2
SY = (SP - SP.T) / 2j
UNIT = np.eye(3)

# Unit coupling between adjacent projections, as Spinach's case studies write it
PHONON_X = (np.abs(np.subtract.outer(np.diag(SZ), np.diag(SZ))) == 1).astype(float)


def field_free_hamiltonian(seed=1, scale=2 * np.pi * 50e9):
    """A random real-symmetric 3x3 Hamiltonian, rad/s, standing in for a crystal field."""

    a = np.random.default_rng(seed).standard_normal((3, 3))
    return scale * (a + a.T) / 2


H0 = field_free_hamiltonian()
HZ = GAMMA * SZ


def complex_hermitian(seed, scale):
    """A random complex Hermitian 3x3 matrix, so that no operator in the test is real."""

    rng = np.random.default_rng(seed)
    a = rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))
    return scale * (a + a.conj().T) / 2


# The complex system: crystal field with sine-type terms, g-tensor with transverse components
H0_COMPLEX = complex_hermitian(11, 2 * np.pi * 50e9)
HZ_COMPLEX = GAMMA * (SZ + 0.2 * SX + 0.3 * SY)


@pytest.fixture(scope='module')
def spin_system():
    """A zeeman-hilb spin-1 at sys.magnet=1 under the labframe assumption, bath at TEMPERATURE."""

    spin_system = create({'magnet': 1.0, 'isotopes': ['E3'], 'output': 'hush'}, {'temperature': TEMPERATURE})
    spin_system = basis(spin_system, {'formalism': 'zeeman-hilb', 'approximation': 'none'})
    return assume(spin_system, 'labframe')


def beta(spin_system, temperature=TEMPERATURE):
    """hbar/(k*T), from the package's own constants."""

    return spin_system['tols']['hbar'] / (spin_system['tols']['kbol'] * temperature)


def gibbs(spin_system, H, temperature=TEMPERATURE):
    """exp(-hbar*H/kT)/Z from scipy's expm, independent of any eigensystem."""

    rho = sla.expm(-beta(spin_system, temperature) * H)
    return rho / np.trace(rho)


def base_parameters(**overrides):
    """A valid parameter set; keyword arguments replace or add fields."""

    parameters = {
        'field_prof': lambda t: 1e10 * t,
        'hzeeman': HZ,
        'timestep': DT,
        'nsteps': 20,
        'nout': 5,
        'coil': SZ,
        'phonon_x': PHONON_X,
        'phonon_i0': I0_STRONG,
        'phonon_alpha': ALPHA,
    }
    parameters.update(overrides)
    return parameters


def run(spin_system, H=None, **overrides):
    """Call pulsed_field the way mn3_trimer_magn.m does: H at 1 Tesla, no R, no K."""

    return pulsed_field(spin_system, base_parameters(**overrides), H0 + HZ if H is None else H, None, None)


# ---------------------------------------------------------------------------
# The output contract
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('nsteps, nout, nrec', [(20, 5, 4), (25, 4, 6), (3, 5, 0), (7, 7, 1), (6.0, 2.0, 3)])
def test_the_output_shapes_follow_floor_of_nsteps_over_nout(spin_system, nsteps, nout, nrec):
    """answer.t and answer.field are (nrec,), answer.obs is (nrec, 1) for a single coil -- always two-dimensional."""

    answer = run(spin_system, nsteps=nsteps, nout=nout)

    assert set(answer) == {'t', 'field', 'obs'}
    assert answer['t'].shape == (nrec,)
    assert answer['field'].shape == (nrec,)
    assert answer['obs'].shape == (nrec, 1)


def test_a_list_of_coils_gives_one_column_each_in_order(spin_system):
    """MATLAB's cell array of coils is a Python list; column k is coil k, and equals its own single-coil run."""

    both = run(spin_system, coil=[SZ, UNIT])
    first = run(spin_system, coil=SZ)
    second = run(spin_system, coil=UNIT)

    assert both['obs'].shape == (4, 2)
    np.testing.assert_array_equal(both['obs'][:, 0], first['obs'][:, 0])
    np.testing.assert_array_equal(both['obs'][:, 1], second['obs'][:, 0])


def test_the_recording_times_are_the_ends_of_every_nout_th_stair(spin_system):
    """answer.t(nrec) = n*dt for n = nout, 2*nout, ..., n one-based; stairs after the last multiple go unrecorded."""

    answer = run(spin_system, nsteps=25, nout=4)

    np.testing.assert_array_equal(answer['t'], np.array([4, 8, 12, 16, 20, 24]) * DT)


def test_the_field_is_sampled_at_midpoints_for_the_hamiltonian_and_at_ends_for_the_record(spin_system):
    """Every stair evaluates the profile at (n-0.5)*dt; a recorded stair then evaluates it again at n*dt.

    The order of the calls is the .m's, and answer.field holds the second kind.
    """

    calls = []

    def profile(t):
        calls.append(t)
        return 3e10 * t

    answer = run(spin_system, field_prof=profile, nsteps=6, nout=3)

    expected = []
    for n in range(1, 7):
        expected.append((n - 0.5) * DT)
        if n % 3 == 0:
            expected.append(n * DT)
    assert calls == expected
    np.testing.assert_array_equal(answer['field'], [3e10 * (3 * DT), 3e10 * (6 * DT)])


def test_the_relaxation_and_kinetics_arguments_are_ignored(spin_system):
    """R and K from the context are unused; the dissipator is rebuilt on every stair."""

    parameters = base_parameters()
    reference = pulsed_field(spin_system, parameters, H0 + HZ, None, None)
    other = pulsed_field(spin_system, parameters, H0 + HZ, object(), 'not a superoperator')

    np.testing.assert_array_equal(other['obs'], reference['obs'])


# ---------------------------------------------------------------------------
# The physics
# ---------------------------------------------------------------------------


def test_the_initial_state_is_the_thermal_state_of_the_field_free_hamiltonian(spin_system):
    """With no field and no bath the state never moves, so the first record is the starting state.

    Two coils read it against exp(-hbar*H0/kT)/Z: the field-free energy, and
    S_z. The thermal S_z at 1 Tesla is far from the zero-field one, so the
    second coil also proves that the 1 Tesla Zeeman term the context put into H
    was taken out before the thermal state was formed.
    """

    answer = run(spin_system, field_prof=lambda t: 0.0, phonon_i0=0.0, nsteps=1, nout=1, coil=[H0, SZ])
    rho_eq = gibbs(spin_system, H0)
    sz_at_one_tesla = np.trace(SZ @ gibbs(spin_system, H0 + HZ)).real

    assert answer['obs'][0, 0] == pytest.approx(np.trace(H0 @ rho_eq).real, rel=1e-12, abs=0.0)
    assert answer['obs'][0, 1] == pytest.approx(np.trace(SZ @ rho_eq).real, rel=0, abs=1e-12)
    assert abs(sz_at_one_tesla - np.trace(SZ @ rho_eq).real) > 0.05


def staircase(spin_system, profile, nsteps, nout, coils, field_free=H0, zeeman=HZ):
    """Coherent propagation by expm on each stair, at the midpoint field: the I0=0 oracle."""

    rho = gibbs(spin_system, field_free)
    records = []
    for n in range(1, nsteps + 1):
        stair = field_free + profile((n - 0.5) * DT) * zeeman
        propagator = sla.expm(-1j * stair * DT)
        rho = propagator @ rho @ propagator.conj().T
        if n % nout == 0:
            records.append([np.trace(coil.conj().T @ rho).real for coil in coils])
    return np.array(records)


def test_with_the_bath_switched_off_the_evolution_is_purely_coherent(spin_system):
    """I0=0 zeroes the dissipator exactly, and the split step collapses to exp(-1i*H*dt) on every stair.

    A sweep through several Tesla with a random real-symmetric crystal field
    and an X-like coil makes the dynamics non-trivial, so agreement with the
    expm staircase to 1e-10 checks the midpoint rule and the eigenbasis
    round trip. It does NOT check the sign of the phases or the conjugate
    transposes, because with real operators those mistakes only conjugate
    rho; the complex-system test below does.
    """

    profile = PchipInterpolator([0.0, 100 * DT, 200 * DT], [0.0, 2.0, 5.0])
    coils = [SZ, SX, UNIT]

    answer = run(spin_system, field_prof=profile, phonon_i0=0.0, nsteps=200, nout=10, coil=coils)
    expected = staircase(spin_system, profile, 200, 10, coils)

    np.testing.assert_allclose(answer['obs'], expected, rtol=0, atol=1e-10)
    assert np.ptp(answer['obs'][:, 1]) > 1e-2, 'the coherent dynamics is too tame to prove anything'


def test_with_the_bath_switched_off_a_complex_system_evolves_coherently(spin_system):
    """The I0=0 staircase again, with every operator complex, so the direction of time is visible.

    The field-free Hamiltonian and the Zeeman operator are complex Hermitian,
    and an S_y coil reads the imaginary parts of the coherences. A reversed
    phase sign, or a plain transpose into or out of the eigenbasis or in the
    initial state, or a conjugated Zeeman operator, each turns the dynamics
    into its time reverse or its mirror image, and misses the expm staircase by
    tenths. The live function agrees to 1e-10.
    """

    profile = PchipInterpolator([0.0, 100 * DT, 200 * DT], [0.0, 2.0, 5.0])
    coils = [SZ, SX, SY, UNIT]

    answer = run(
        spin_system,
        H=H0_COMPLEX + HZ_COMPLEX,
        hzeeman=HZ_COMPLEX,
        field_prof=profile,
        phonon_i0=0.0,
        nsteps=200,
        nout=10,
        coil=coils,
    )
    expected = staircase(spin_system, profile, 200, 10, coils, field_free=H0_COMPLEX, zeeman=HZ_COMPLEX)

    np.testing.assert_allclose(answer['obs'], expected, rtol=0, atol=1e-10)
    assert np.ptp(answer['obs'][:, 2]) > 1e-2, 'the S_y record is too tame to prove anything'


def test_at_a_constant_field_the_bath_brings_the_thermal_state_of_that_field(spin_system):
    """Detailed balance in action: after many relaxation times the state is exp(-hbar*H(B)/kT)/Z.

    The start is the zero-field thermal state, whose S_z (about -0.04 here) is
    far from that of the thermal state at 3 T (about -0.88); the first record,
    ten stairs in, is still far from it, and the last must sit on it. Both
    thermal states are computed here without the function, and the trace must
    stay one throughout.
    """

    field = 3.0
    H_field = H0 + field * HZ
    levels = np.linalg.eigvalsh(H_field)
    assert np.min(np.abs(np.diff(levels))) * beta(spin_system) > 1e-2, 'a transition is in the small-exponent regime'

    answer = run(spin_system, field_prof=lambda t: field, nsteps=1500, nout=10, coil=[SZ, UNIT])
    start = np.trace(SZ @ gibbs(spin_system, H0)).real
    target = np.trace(SZ @ gibbs(spin_system, H_field)).real

    assert abs(start - target) > 0.5
    assert abs(answer['obs'][0, 0] - target) > 0.1
    assert answer['obs'][-1, 0] == pytest.approx(target, rel=0, abs=1e-9)
    np.testing.assert_allclose(answer['obs'][:, 1], 1.0, rtol=0, atol=1e-12)


def test_the_split_step_is_second_order_in_the_stair_width(spin_system):
    """The header's integrator: exact phases, dissipator to second order, phases -- a Strang split.

    Against the exact propagator of the full generator -1i*H_comm+R at a
    constant field, halving the stair width must quarter the error. A
    first-order dissipative step would only halve it. The regime is chosen
    where both the dissipator and the Hamiltonian times the stair width are
    small, so the error is the split's and not the rounding's.
    """

    cold = 0.01
    local = dict(spin_system)
    local['rlx'] = dict(spin_system['rlx'])
    local['rlx']['temperature'] = cold

    H_small = field_free_hamiltonian(scale=2 * np.pi * 2e8)
    Z_small = 2 * np.pi * 1e9 * SZ
    field = 0.3
    coupling = (SX + SZ) / 2
    i0 = 1e-9
    total = 2e-9

    H_field = H_small + field * Z_small
    R = rlx_phonon(local, H_field, coupling, i0, ALPHA, cold, 'liouv').toarray()
    generator = -1j * (np.kron(UNIT, H_field) - np.kron(H_field.T, UNIT)) + R
    rho_0 = gibbs(local, H_small, cold)
    rho_t = (sla.expm(generator * total) @ rho_0.flatten(order='F')).reshape(3, 3, order='F')
    exact = np.trace(SZ @ rho_t).real

    errors = []
    for nsteps in (100, 200, 400):
        parameters = base_parameters(
            field_prof=lambda t: field,
            hzeeman=Z_small,
            timestep=total / nsteps,
            nsteps=nsteps,
            nout=nsteps,
            phonon_x=coupling,
            phonon_i0=i0,
        )
        answer = pulsed_field(local, parameters, H_small + Z_small, None, None)
        errors.append(abs(answer['obs'][-1, 0] - exact))

    assert errors[0] > 1e-4, 'the coarse run is already exact, so the order cannot be measured'
    assert 3.6 < errors[0] / errors[1] < 4.6
    assert 3.6 < errors[1] / errors[2] < 4.6


def test_the_split_step_is_second_order_for_a_complex_system(spin_system):
    """The same Strang-split order check, with complex operators, on the transient and not only the end.

    Every operator is complex Hermitian: the field-free Hamiltonian, the
    Zeeman operator and the coupling operator, and the coils include S_y. The
    error is the largest over four recording times, which sit 0.15 to 0.28 away
    from the final thermal state. That matters because detailed balance makes
    the thermal state a fixed point for ANY Hermitian coupling, so a wrong
    coupling operator in the eigenbasis (V.T for V'), or a wrong conjugate in
    the dissipator (RE.T for RE'), would still land on the right END point.
    Such mutants miss the transient by tenths and do not converge; the live
    function converges at second order.

    The bath is weaker than in the real case, because a complex coupling of
    order one gives a dissipator about a hundred times stronger, and the
    explicit second-order step is unstable once the dissipator times the stair
    width is well above one.
    """

    cold = 0.01
    local = dict(spin_system)
    local['rlx'] = dict(spin_system['rlx'])
    local['rlx']['temperature'] = cold

    H_small = complex_hermitian(21, 2 * np.pi * 2e8)
    Z_small = 2 * np.pi * 1e9 * (SZ + 0.2 * SX + 0.3 * SY)
    coupling = complex_hermitian(22, 1.0)
    coils = [SZ, SX, SY]
    field = 0.3
    i0 = 1e-11
    total = 2e-9

    H_field = H_small + field * Z_small
    R = rlx_phonon(local, H_field, coupling, i0, ALPHA, cold, 'liouv').toarray()
    generator = -1j * (np.kron(UNIT, H_field) - np.kron(H_field.T, UNIT)) + R
    rho_0 = gibbs(local, H_small, cold).flatten(order='F')
    exact = np.array(
        [
            [np.trace(coil @ (sla.expm(generator * t) @ rho_0).reshape(3, 3, order='F')).real for coil in coils]
            for t in (total / 4, total / 2, 3 * total / 4, total)
        ]
    )
    final = np.array([np.trace(coil @ gibbs(local, H_field, cold)).real for coil in coils])
    assert np.min(np.max(np.abs(exact - final), axis=1)) > 0.1, 'the records have relaxed; the transient is not tested'

    errors = []
    for nsteps in (100, 200, 400):
        parameters = base_parameters(
            field_prof=lambda t: field,
            hzeeman=Z_small,
            timestep=total / nsteps,
            nsteps=nsteps,
            nout=nsteps // 4,
            coil=coils,
            phonon_x=coupling,
            phonon_i0=i0,
        )
        answer = pulsed_field(local, parameters, H_small + Z_small, None, None)
        errors.append(np.max(np.abs(answer['obs'] - exact)))

    assert errors[0] > 1e-4, 'the coarse run is already exact, so the order cannot be measured'
    assert 3.6 < errors[0] / errors[1] < 4.6
    assert 3.6 < errors[1] / errors[2] < 4.6
    assert errors[2] < 2e-4


def test_the_progress_line_is_the_one_matlab_prints(spin_system):
    """report() at every record: 'stair n of N, field B T, observable O', numbers through num2str.

    A unit coil makes the observable the trace, which num2str prints as 1.
    """

    local = dict(spin_system)
    local['sys'] = dict(spin_system['sys'])
    sink = io.StringIO()
    local['sys']['output'] = sink

    pulsed_field(
        local, base_parameters(field_prof=lambda t: 1e10 * t, nsteps=4.0, nout=2, coil=UNIT), H0 + HZ, None, None
    )
    lines = sink.getvalue().splitlines()

    assert len(lines) == 2
    assert lines[0].endswith(']  stair 2 of 4, field 0.2 T, observable 1')
    assert lines[1].endswith(']  stair 4 of 4, field 0.4 T, observable 1')


def test_the_progress_line_prints_the_field_as_num2str_does(spin_system):
    """A field of pi: num2str prints 3.1416, as MATLAB does, where '%g' would print 3.14159.

    At 0.2 and 0.4 T, the values above, num2str, '%g' and str() all agree, so
    that test cannot tell them apart; this one can.
    """

    local = dict(spin_system)
    local['sys'] = dict(spin_system['sys'])
    sink = io.StringIO()
    local['sys']['output'] = sink

    pulsed_field(local, base_parameters(field_prof=lambda t: np.pi, nsteps=2, nout=2, coil=UNIT), H0 + HZ, None, None)
    lines = sink.getvalue().splitlines()

    assert len(lines) == 1
    assert lines[0].endswith(']  stair 2 of 2, field 3.1416 T, observable 1')


@pytest.mark.parametrize('storage', ['hzeeman', 'phonon_x', 'coil', 'H'])
def test_sparse_operators_give_the_dense_answer(spin_system, storage):
    """The contexts hand over sparse H and hzeeman; sparse and dense inputs must give the same dynamics."""

    reference = run(spin_system)
    if storage == 'H':
        answer = run(spin_system, H=sps.csc_matrix(H0 + HZ))
    else:
        answer = run(spin_system, **{storage: sps.csc_matrix(base_parameters()[storage])})

    np.testing.assert_allclose(answer['obs'], reference['obs'], rtol=0, atol=1e-12)


# ---------------------------------------------------------------------------
# The field profile's return value
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    'profile',
    [
        lambda t: 1e10 * t,
        lambda t: 1,
        lambda t: np.float64(0.5),
        lambda t: np.float32(0.5),
        lambda t: np.array(0.5),
        PchipInterpolator([0.0, 1e-9], [0.0, 3.0]),
    ],
)
def test_real_finite_scalars_of_every_spelling_are_accepted(spin_system, profile):
    """Python numbers, NumPy scalars and 0-d arrays -- the last is what PchipInterpolator returns for a scalar time."""

    answer = run(spin_system, field_prof=profile)

    assert answer['field'].shape == (4,)
    assert np.all(np.isfinite(answer['field']))


BAD_FIELD_VALUES = [
    True,
    np.bool_(False),
    1j,
    1 + 0j,
    np.nan,
    np.inf,
    np.array([0.5]),
    np.array([[0.5]]),
    '0.5',
    None,
    [0.5],
]


@pytest.mark.parametrize('value', BAD_FIELD_VALUES)
def test_other_field_values_are_refused_at_the_stair_midpoint(spin_system, value):
    """isnumeric, isreal, isscalar, isfinite, in MATLAB's sense -- with ndim==0 standing in for isscalar.

    One stair and no record, so only the midpoint check can raise. DIVERGENCE:
    a one-element array is refused, where MATLAB takes its 1x1.
    """

    with pytest.raises(ValueError, match='^parameters\\.field_prof must return a real finite scalar\\.$'):
        run(spin_system, field_prof=lambda t: value, nsteps=1, nout=2)


@pytest.mark.parametrize('value', BAD_FIELD_VALUES)
def test_other_field_values_are_refused_at_the_record_time(spin_system, value):
    """The .m checks the profile a second time at the end of a recorded stair, with the same message.

    The profile is well behaved at every midpoint and misbehaves only at the
    record time, so only the second check can raise.
    """

    def profile(t):
        return value if t == 5 * DT else 1.0

    with pytest.raises(ValueError, match='^parameters\\.field_prof must return a real finite scalar\\.$'):
        run(spin_system, field_prof=profile, nsteps=5, nout=5)


# ---------------------------------------------------------------------------
# grumble
# ---------------------------------------------------------------------------


def altered(spin_system, section, key, value):
    """A copy of the spin system with one field of one section replaced, or removed when value is DELETE."""

    local = dict(spin_system)
    local[section] = dict(spin_system[section])
    if value is DELETE:
        del local[section][key]
    else:
        local[section][key] = value
    return local


DELETE = object()


@pytest.mark.parametrize(
    'section, key, value, message',
    [
        ('bas', 'formalism', 'zeeman-liouv', '^this function is only available in zeeman-hilb formalism\\.$'),
        ('bas', 'formalism', 'sphten-liouv', '^this function is only available in zeeman-hilb formalism\\.$'),
        ('inter', 'magnet', 14.1, '^sys\\.magnet must be 1 Tesla, the field is set by parameters\\.field_prof\\.$'),
        ('inter', 'assumptions', 'nmr', '^this function requires the labframe assumption set in the context call\\.$'),
        ('rlx', 'temperature', DELETE, '^the phonon bath temperature must be specified in inter\\.temperature\\.$'),
        ('rlx', 'temperature', None, '^the phonon bath temperature must be specified in inter\\.temperature\\.$'),
        ('rlx', 'temperature', [], '^the phonon bath temperature must be specified in inter\\.temperature\\.$'),
    ],
)
def test_bad_spin_systems_are_refused(spin_system, section, key, value, message):
    """pulsed_field.m's spin system checks, first, second, third and last, verbatim."""

    with pytest.raises(ValueError, match=message):
        run(altered(spin_system, section, key, value))


def test_a_non_square_hamiltonian_is_refused(spin_system):
    """pulsed_field.m's fourth check."""

    with pytest.raises(ValueError, match='^H must be a square matrix\\.$'):
        run(spin_system, H=np.ones((3, 2)))


# One element one ulp away from Hermitian: MATLAB's ishermitian is exact, and so must pulsed_field's be
SKEWED_COIL = SX.copy()
SKEWED_COIL[0, 1] = np.nextafter(SKEWED_COIL[0, 1], 2.0)
SKEWED_PHONON_X = PHONON_X.copy()
SKEWED_PHONON_X[0, 1] = np.nextafter(1.0, 2.0)

FIELD_PROF_MESSAGE = '^parameters\\.field_prof must be a function handle returning the field in Tesla\\.$'
HZEEMAN_MESSAGE = (
    "^parameters\\.hzeeman must be a matrix of the same dimension as H, add 'zeeman_op' to parameters\\.needs\\.$"
)
TIMESTEP_MESSAGE = '^parameters\\.timestep must be a positive real scalar\\.$'
NSTEPS_MESSAGE = '^parameters\\.nsteps must be a positive integer\\.$'
NOUT_MESSAGE = '^parameters\\.nout must be a positive integer\\.$'
COIL_MESSAGE = '^parameters\\.coil must be an observable operator or a cell array of them\\.$'
COIL_EMPTY_MESSAGE = '^parameters\\.coil must contain at least one observable operator\\.$'
EVERY_COIL_MESSAGE = '^every coil must be a Hermitian matrix of the same dimension as H with finite elements\\.$'
RFRAMES_MESSAGE = '^additional rotating frames are not supported by this function\\.$'
OFFSET_MESSAGE = '^frequency offsets are not supported by this function\\.$'
SUM_UP_MESSAGE = '^the powder context must be called with parameters\\.sum_up=false\\.$'
PHONON_X_MESSAGE = '^parameters\\.phonon_x must be a Hermitian matrix of the same dimension as H\\.$'
PHONON_I0_MESSAGE = '^parameters\\.phonon_i0 must be a non-negative real scalar\\.$'
PHONON_ALPHA_MESSAGE = '^parameters\\.phonon_alpha must be a real scalar not smaller than 1\\.$'


@pytest.mark.parametrize(
    'key, value, message',
    [
        ('field_prof', DELETE, FIELD_PROF_MESSAGE),
        ('field_prof', 1.0, FIELD_PROF_MESSAGE),
        ('hzeeman', DELETE, HZEEMAN_MESSAGE),
        ('hzeeman', np.eye(2), HZEEMAN_MESSAGE),
        ('hzeeman', 'Lz', HZEEMAN_MESSAGE),
        ('timestep', DELETE, TIMESTEP_MESSAGE),
        ('timestep', 0.0, TIMESTEP_MESSAGE),
        ('timestep', -1e-9, TIMESTEP_MESSAGE),
        ('timestep', 1e-9 + 0j, TIMESTEP_MESSAGE),
        ('timestep', np.inf, TIMESTEP_MESSAGE),
        ('timestep', np.array([1e-9]), TIMESTEP_MESSAGE),
        ('nsteps', DELETE, NSTEPS_MESSAGE),
        ('nsteps', 0, NSTEPS_MESSAGE),
        ('nsteps', 2.5, NSTEPS_MESSAGE),
        ('nsteps', True, NSTEPS_MESSAGE),
        ('nsteps', np.array([10]), NSTEPS_MESSAGE),
        ('nout', DELETE, NOUT_MESSAGE),
        ('nout', 0, NOUT_MESSAGE),
        ('nout', 1.5, NOUT_MESSAGE),
        ('coil', DELETE, COIL_MESSAGE),
        ('coil', 'Sz', COIL_MESSAGE),
        ('coil', (SZ,), COIL_MESSAGE),
        ('coil', [], COIL_EMPTY_MESSAGE),
        ('coil', np.eye(2), EVERY_COIL_MESSAGE),
        ('coil', SP, EVERY_COIL_MESSAGE),
        ('coil', [SZ, SP], EVERY_COIL_MESSAGE),
        ('coil', np.full((3, 3), np.nan), EVERY_COIL_MESSAGE),
        ('coil', np.full((3, 3), np.inf), EVERY_COIL_MESSAGE),
        ('coil', SKEWED_COIL, EVERY_COIL_MESSAGE),
        ('coil', [SZ, 'Sx'], EVERY_COIL_MESSAGE),
        ('rframes', [['E3', 2]], RFRAMES_MESSAGE),
        ('offset', np.array([1.0]), OFFSET_MESSAGE),
        ('sum_up', True, SUM_UP_MESSAGE),
        ('phonon_x', DELETE, PHONON_X_MESSAGE),
        ('phonon_x', SP, PHONON_X_MESSAGE),
        ('phonon_x', np.eye(2), PHONON_X_MESSAGE),
        ('phonon_x', SKEWED_PHONON_X, PHONON_X_MESSAGE),
        ('phonon_i0', DELETE, PHONON_I0_MESSAGE),
        ('phonon_i0', -1e-20, PHONON_I0_MESSAGE),
        ('phonon_i0', np.array([1e-20, 1e-20]), PHONON_I0_MESSAGE),
        ('phonon_alpha', DELETE, PHONON_ALPHA_MESSAGE),
        ('phonon_alpha', 0.5, PHONON_ALPHA_MESSAGE),
        ('phonon_alpha', '2', PHONON_ALPHA_MESSAGE),
    ],
)
def test_bad_parameters_are_refused(spin_system, key, value, message):
    """pulsed_field.m's parameter checks, one field at a time, with the messages verbatim."""

    parameters = base_parameters()
    if value is DELETE:
        del parameters[key]
    else:
        parameters[key] = value

    with pytest.raises(ValueError, match=message):
        pulsed_field(spin_system, parameters, H0 + HZ, None, None)


def test_the_checks_fire_in_the_order_of_the_dot_m(spin_system):
    """Break every clause at once, then repair them one by one: each message must come in pulsed_field.m's order.

    Every other grumble test breaks one field, which a reordered grumble passes.
    Here the spin system and every parameter start broken, and each repair
    must expose exactly the next check of the .m -- the three coil checks
    included, which one field walks through in turn.
    """

    local = dict(spin_system)
    for section in ('bas', 'inter', 'rlx'):
        local[section] = dict(spin_system[section])
    local['bas']['formalism'] = 'zeeman-liouv'
    local['inter']['magnet'] = 2.0
    local['inter']['assumptions'] = 'nmr'
    local['rlx']['temperature'] = None
    parameters = base_parameters(
        field_prof=1.0,
        hzeeman=np.eye(2),
        timestep=0.0,
        nsteps=2.5,
        nout=0,
        coil='Sz',
        rframes=[['E3', 2]],
        offset=[1.0],
        sum_up=True,
        phonon_x=SP,
        phonon_i0=-1.0,
        phonon_alpha=0.5,
    )
    state = {'H': np.ones((3, 2))}

    steps = [
        (
            '^this function is only available in zeeman-hilb formalism\\.$',
            lambda: local['bas'].update(formalism='zeeman-hilb'),
        ),
        (
            '^sys\\.magnet must be 1 Tesla, the field is set by parameters\\.field_prof\\.$',
            lambda: local['inter'].update(magnet=1.0),
        ),
        (
            '^this function requires the labframe assumption set in the context call\\.$',
            lambda: local['inter'].update(assumptions='labframe'),
        ),
        ('^H must be a square matrix\\.$', lambda: state.update(H=H0 + HZ)),
        (FIELD_PROF_MESSAGE, lambda: parameters.update(field_prof=lambda t: 1e10 * t)),
        (HZEEMAN_MESSAGE, lambda: parameters.update(hzeeman=HZ)),
        (TIMESTEP_MESSAGE, lambda: parameters.update(timestep=DT)),
        (NSTEPS_MESSAGE, lambda: parameters.update(nsteps=20)),
        (NOUT_MESSAGE, lambda: parameters.update(nout=5)),
        (COIL_MESSAGE, lambda: parameters.update(coil=[])),
        (COIL_EMPTY_MESSAGE, lambda: parameters.update(coil=[SP])),
        (EVERY_COIL_MESSAGE, lambda: parameters.update(coil=SZ)),
        (RFRAMES_MESSAGE, lambda: parameters.update(rframes=[])),
        (OFFSET_MESSAGE, lambda: parameters.update(offset=[0.0])),
        (SUM_UP_MESSAGE, lambda: parameters.update(sum_up=False)),
        (PHONON_X_MESSAGE, lambda: parameters.update(phonon_x=PHONON_X)),
        (PHONON_I0_MESSAGE, lambda: parameters.update(phonon_i0=I0_STRONG)),
        (PHONON_ALPHA_MESSAGE, lambda: parameters.update(phonon_alpha=ALPHA)),
        (
            '^the phonon bath temperature must be specified in inter\\.temperature\\.$',
            lambda: local['rlx'].update(temperature=TEMPERATURE),
        ),
    ]

    for message, repair in steps:
        with pytest.raises(ValueError, match=message):
            pulsed_field(local, parameters, state['H'], None, None)
        repair()

    assert pulsed_field(local, parameters, state['H'], None, None)['obs'].shape == (4, 1)


@pytest.mark.parametrize('key, value', [('rframes', []), ('offset', np.zeros(1)), ('sum_up', False)])
def test_the_context_defaults_do_not_trip_the_checks(spin_system, key, value):
    """The contexts fill in rframes=[], offset=zeros and, in powder, sum_up; the defaults must pass."""

    assert run(spin_system, **{key: value})['obs'].shape == (4, 1)


def test_a_complex_prefactor_passes_here_and_is_refused_by_rlx_phonon(spin_system):
    """DIVERGENCE kept faithful: MATLAB's `<` compares real parts, so 1e-20+1i gets past this grumble.

    pulsed_field.m has no isreal test on phonon_i0; the value reaches
    rlx_phonon.m, whose grumble refuses it. pulsed_field reproduces the route,
    and so the message.
    """

    with pytest.raises(ValueError, match='^I0 must be a non-negative real scalar\\.$'):
        run(spin_system, phonon_i0=1e-20 + 1j)


# ---------------------------------------------------------------------------
# Through the contexts
# ---------------------------------------------------------------------------


def context_system():
    """A spin-1 with an axial and rhombic zero-field splitting, built the way the case studies build theirs."""

    spin_system = create(
        {'magnet': 1.0, 'isotopes': ['E3'], 'output': 'hush'},
        {
            'zeeman': {'scalar': [2.0]},
            'coupling': {'matrix': [[np.diag([-2e10, 1e10, 1e10])]]},
            'temperature': TEMPERATURE,
        },
    )
    return basis(spin_system, {'formalism': 'zeeman-hilb', 'approximation': 'none'})


def context_parameters(spin_system):
    """Parameters for a context call: spins, orientation, and 'zeeman_op' so that hzeeman is supplied."""

    Sz = operator(spin_system, 'Lz', 'E3').toarray()
    return {
        'spins': ['E3'],
        'orientation': [0.0, 0.0, 0.0],
        'needs': ['zeeman_op'],
        'field_prof': PchipInterpolator([0.0, 20 * DT], [0.0, 2.0]),
        'timestep': DT,
        'nsteps': 20,
        'nout': 5,
        'coil': [-2.0 * Sz, np.eye(3)],
        'phonon_x': PHONON_X,
        'phonon_i0': I0_STRONG,
        'phonon_alpha': ALPHA,
    }


def test_the_crystal_context_runs_it_end_to_end():
    """crystal(..., 'labframe') supplies H at 1 T, a sparse hzeeman and its own defaults; none trips the grumble."""

    spin_system = context_system()
    parameters = context_parameters(spin_system)

    answer = crystal(spin_system, pulsed_field, parameters, 'labframe')

    assert answer['t'].shape == (4,)
    assert answer['field'].shape == (4,)
    assert answer['obs'].shape == (4, 2)
    np.testing.assert_allclose(answer['obs'][:, 1], 1.0, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(answer['field'], parameters['field_prof'](answer['t']))


def test_the_crystal_context_needs_the_labframe_assumption():
    """Any other assumption set leaves H and the Zeeman operator in different frames, and is refused."""

    spin_system = context_system()

    with pytest.raises(ValueError, match='^this function requires the labframe assumption set in the context call\\.$'):
        crystal(spin_system, pulsed_field, context_parameters(spin_system), 'esr')


def test_the_powder_context_runs_it_with_sum_up_false():
    """powder(..., 'labframe') with sum_up=False returns one answer per orientation, each honouring the contract."""

    spin_system = context_system()
    parameters = context_parameters(spin_system)
    parameters.update({'grid': 'icos_2ang_12pts', 'sum_up': False})

    answers = powder(spin_system, pulsed_field, parameters, 'labframe')

    assert len(answers) == 12
    for answer in answers:
        assert answer['obs'].shape == (4, 2)
        np.testing.assert_allclose(answer['obs'][:, 1], 1.0, rtol=0, atol=1e-12)


def test_the_powder_context_default_sum_up_is_refused():
    """powder() defaults sum_up to true, and the answer is a dictionary, so the call is refused."""

    spin_system = context_system()
    parameters = context_parameters(spin_system)
    parameters['grid'] = 'icos_2ang_12pts'

    with pytest.raises(ValueError, match='^the powder context must be called with parameters\\.sum_up=false\\.$'):
        powder(spin_system, pulsed_field, parameters, 'labframe')
