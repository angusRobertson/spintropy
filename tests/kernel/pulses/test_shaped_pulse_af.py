"""Output-request tests for kernel/pulses/shaped_pulse_af.py.

Sibling of tests/kernel/pulses/test_shaped_pulse_xy.py: work the MATLAB
original guards on nargout must not be done unconditionally in Python.

shaped_pulse_af.m guards both optional outputs on nargout:

    if nargout>1  ... traj=cell(1,numel(rf_dur_list)+1); ...
    if nargout>2, P_tot=speye(size(F0)); end

with a per-slice trajectory store in each of its three branches and a
per-slice propagator accumulation in its 'expm' branch. All 47 call sites in
this package are written `x, _, _ = shaped_pulse_af(...)`, and all ~45 MATLAB
call sites are bare single-output assignments, so MATLAB builds neither object
anywhere in Spinach.

The trajectory is the expensive one here, and it is worse than the xy case:
shaped_pulse_af.m densifies the whole Fokker-Planck state, `full(rho)`, on
EVERY pulse slice and retains the folded result, so the cost is (nslices+1) x
spn_dim x stk_dim complex128. In a 3-D imaging context spn_dim runs to tens of
millions, which is tens of GB for a value the caller discards on the next line.

Two behaviours are pinned here beyond the xy set: the 'expv' and 'evolution'
branches must REFUSE to produce a propagator, as the `.m`'s two
`error('use ''expm'' method ...')` guards do, rather than hand back None.

Coverage: SCOPE31-PARTIAL — this pins the specific behaviour described
above. It is not full coverage of src/spintropy/kernel/pulses/shaped_pulse_af.py.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import scipy.sparse as sps

import spintropy.kernel.pulses.shaped_pulse_af as spaf
from _device_standin import DeviceArray, install_cupy_backend, install_device_backend
from spintropy import shaped_pulse_af

DIM = 6
NSLICES = 4
MAX_RANK = 2
SPC_DIM = 2 * MAX_RANK + 1


@pytest.fixture
def spin_system():
    """Real Spinach defaults, so the tolerances are the ones users get."""
    from spintropy import bootstrap

    spin_system = bootstrap('hush')
    spin_system['sys'].update(output='hush', enable=[], disable=[])
    spin_system['bas'] = {'formalism': 'sphten-liouv'}
    return spin_system


@pytest.fixture
def pulse():
    """A small shaped pulse: drift, two controls, RF lists, state."""
    rng = np.random.default_rng(4321)
    herm = rng.normal(size=(DIM, DIM))
    L0 = sps.csr_matrix(1e3 * (herm + herm.T) / 2)
    Lx = sps.csr_matrix(np.diag(np.ones(DIM - 1), 1) + np.diag(np.ones(DIM - 1), -1))
    Ly = sps.csr_matrix(1j * (np.diag(np.ones(DIM - 1), -1) - np.diag(np.ones(DIM - 1), 1)))
    rho = np.zeros((DIM, 1), dtype=complex)
    rho[0, 0] = 1.0
    rf_frq = np.zeros(NSLICES)
    rf_amp = 1e3 * np.ones(NSLICES)
    rf_dur = 1e-5 * np.ones(NSLICES)
    return L0, Lx, Ly, rho, rf_frq, rf_amp, rf_dur


def _call(spin_system, pulse, method, **kwargs):
    L0, Lx, Ly, rho, rf_frq, rf_amp, rf_dur = pulse
    return shaped_pulse_af(spin_system, L0, Lx, Ly, rho.copy(), rf_frq, rf_amp, rf_dur, 0.0, MAX_RANK, method, **kwargs)


@pytest.mark.parametrize('method', ['expv', 'expm', 'evolution'])
def test_neither_extra_output_is_built_by_default(spin_system, pulse, method):
    """The MATLAB nargout==1 call, which is what all 47 call sites use."""
    rho, traj, P = _call(spin_system, pulse, method)

    assert traj is None, 'trajectory must not be built unless requested'
    assert P is None, 'propagator must not be built unless requested'
    assert rho is not None


def test_no_trajectory_list_is_allocated_by_default(spin_system, pulse, monkeypatch):
    """No per-slice fold may happen by default.

    Pinned at _fold_back rather than inferred from traj being None, because
    _fold_back is where the densification lives, the `.m`'s `full(rho)`.
    MATLAB does exactly ONE fold on the nargout==1 path, the final fold after
    the propagation branches — so exactly one call here.
    """
    calls = []
    real_fold = spaf._fold_back

    def counting_fold(*args, **kwargs):
        calls.append(1)
        return real_fold(*args, **kwargs)

    monkeypatch.setattr(spaf, '_fold_back', counting_fold)
    _call(spin_system, pulse, 'expv')

    assert len(calls) == 1, (
        f'shaped_pulse_af folded the state {len(calls)} times without being '
        f'asked for a trajectory; MATLAB folds once (shaped_pulse_af.m:242)'
    )


def test_propagator_identity_is_not_allocated(spin_system, pulse, monkeypatch):
    """No square matrix over the Fokker-Planck space by default.

    shaped_pulse_af.m allocates speye(size(F0)) — (spc_dim*spn_dim)
    square — only under nargout>2. That is the allocation class that comes to
    34 GiB in the shaped_pulse_xy case, so it is pinned directly.
    """
    real_eye = spaf.sps.eye

    def explode(n, *args, **kwargs):
        if n == SPC_DIM * DIM:
            raise AssertionError(
                'shaped_pulse_af allocated the Fokker-Planck identity propagator without being asked for one'
            )
        return real_eye(n, *args, **kwargs)

    monkeypatch.setattr(spaf.sps, 'eye', explode)
    _call(spin_system, pulse, 'expm')


@pytest.mark.parametrize('method', ['expv', 'expm', 'evolution'])
def test_trajectory_is_still_produced_when_asked(spin_system, pulse, method):
    """Asking for it must still work — the capability is not removed."""
    rho, traj, P = _call(spin_system, pulse, method, return_traj=True)

    assert isinstance(traj, list)
    assert len(traj) == NSLICES + 1, 'traj holds the initial condition too'
    assert all(t is not None for t in traj)
    assert P is None, 'propagator was not requested'
    assert np.allclose(np.asarray(traj[-1]).ravel(), np.asarray(rho).ravel())


def test_propagator_is_still_produced_when_asked(spin_system, pulse):
    """'expm' is the only branch that can produce one."""
    rho, traj, P = _call(spin_system, pulse, 'expm', return_prop=True)

    assert traj is None, 'trajectory was not requested'
    assert P.shape == (DIM, DIM), 'P is projected back into Liouville space (shaped_pulse_af.m:197)'
    assert np.all(np.isfinite(np.asarray(P)))


@pytest.mark.parametrize('method', ['expv', 'evolution'])
def test_propagator_refused_outside_expm(spin_system, pulse, method):
    """The `.m`'s 'expv' and 'evolution' branches both error rather than return nothing.

    A silent None would be precisely the "errors should never pass silently"
    failure the project forbids.
    """
    with pytest.raises(ValueError, match="use 'expm' method"):
        _call(spin_system, pulse, method, return_prop=True)


@pytest.mark.parametrize('method', ['expv', 'expm', 'evolution'])
def test_state_is_identical_whether_or_not_extras_are_requested(spin_system, pulse, method):
    """The flags must change cost only, never the physics.

    rho is computed independently of traj and P in all three branches, so
    skipping them has to leave the returned state bit-for-bit unchanged.
    """
    lean, _, _ = _call(spin_system, pulse, method)
    full, _, _ = _call(spin_system, pulse, method, return_traj=True)

    dense = lambda x: np.asarray(x.todense() if sps.issparse(x) else x)
    assert np.array_equal(dense(lean), dense(full))


def test_state_identical_with_the_propagator_requested(spin_system, pulse):
    """Same guarantee on the one branch that can also build P."""
    lean, _, _ = _call(spin_system, pulse, 'expm')
    full, _, P = _call(spin_system, pulse, 'expm', return_traj=True, return_prop=True)

    dense = lambda x: np.asarray(x.todense() if sps.issparse(x) else x)
    assert np.array_equal(dense(lean), dense(full))
    assert P is not None


def test_every_call_site_in_the_package_discards_both_outputs():
    """The evidence the defaults rest on, kept honest as the tree changes.

    Defaulting return_traj/return_prop to False is only faithful to MATLAB
    while every caller genuinely wants the nargout==1 behaviour. If a future
    call site starts consuming traj or P, this test fails and forces the
    default to be re-argued rather than silently starving that caller.
    """
    import re

    from _paths import PACKAGE as root

    call = re.compile(r'shaped_pulse_af\s*\(')
    discard = re.compile(r',\s*_\s*,\s*_\s*=\s*shaped_pulse_af\s*\(')

    consumers = []
    for path in root.rglob('*.py'):
        if path.name == 'shaped_pulse_af.py':
            continue
        # Skip the upstream oracles in src/spintropy/tests/: test_dynamic_shaped_pulses_deep
        # asks for three outputs on purpose, and the invariant concerns library call sites
        if 'tests' in path.parts:
            continue
        for lineno, line in enumerate(path.read_text().splitlines(), 1):
            if not call.search(line):
                continue
            # Prose in docstrings and comments mentions the name without calling it
            stripped = line.strip()
            if stripped.startswith('#') or '=' not in line.split('(')[0]:
                continue
            if not discard.search(line):
                consumers.append(f'{path.relative_to(root)}:{lineno}: {stripped}')

    assert not consumers, (
        'these call sites do not discard traj and P, so the False defaults '
        'are no longer the faithful nargout==1 contract:\n  ' + '\n  '.join(consumers)
    )


# ---------------------------------------------------------------------------
# A sparse state stack. The .m's kron(proj,rho) keeps a horizontal stack of k
# state vectors as k columns, and the sparse path must not flatten it into one.
# ---------------------------------------------------------------------------

# What shaped_pulse_af.m returns under R2025b for the second column of the stack in the last test below
MATLAB_LPLUS_COLUMN = np.array(
    [
        0.000000000000000e00 + 0.000000000000000e00j,
        5.825616086197325e-01 + 3.983759598397351e-01j,
        4.262942435786747e-03 + 1.028619828935856e-03j,
        1.353619946433903e-05 - 1.718017287609041e-06j,
        -7.029365695617411e-01 - 7.685017283825843e-03j,
        -1.652191893644347e-03 - 1.155478156931267e-03j,
        -3.409648936204381e-03 + 4.335572517471389e-02j,
        2.393980720684502e-05 + 2.766803493754453e-04j,
        3.591946394013923e-03 + 6.248984729983353e-02j,
        2.207337319987756e-02 - 3.747533788147999e-02j,
        2.016118840255739e-03 + 2.219247107075931e-08j,
        1.246485026849601e-05 - 1.567318498339046e-06j,
        2.761933841734759e-03 - 3.489053882016708e-04j,
        -1.718690490183888e-03 - 8.259454014604713e-04j,
        9.615367265749671e-06 - 2.983764488272797e-06j,
        1.034437387051594e-07 - 2.929253993994064e-09j,
    ]
)


def _stack_of_three():
    """Three different state vectors, as one horizontal stack."""
    stack = np.zeros((DIM, 3), dtype=complex)
    stack[0, 0] = 1.0
    stack[1, 1] = 1.0
    stack[2, 2] = 1.0
    stack[3, 2] = 0.5j
    return stack


def _call_with(spin_system, pulse, method, rho):
    L0, Lx, Ly, _, rf_frq, rf_amp, rf_dur = pulse
    return shaped_pulse_af(spin_system, L0, Lx, Ly, rho, rf_frq, rf_amp, rf_dur, 0.0, MAX_RANK, method)[0]


@pytest.mark.parametrize('method', ['expv', 'expm', 'evolution'])
def test_a_sparse_stack_gives_what_the_dense_stack_gives(spin_system, pulse, method):
    """A sparse stack of three states runs, and gives the dense stack's answer."""

    stack = _stack_of_three()

    sparse_answer = _call_with(spin_system, pulse, method, sps.csc_matrix(stack))
    dense_answer = _call_with(spin_system, pulse, method, stack)

    assert sparse_answer.shape == (DIM, 3)
    assert np.max(np.abs(sparse_answer - dense_answer)) < 1e-12


@pytest.mark.parametrize('method', ['expv', 'expm', 'evolution'])
def test_each_column_of_a_sparse_stack_is_that_column_alone(spin_system, pulse, method):
    """A stack is its columns: no column leaks into another, which a row-major flatten would make it do."""

    stack = _stack_of_three()

    answer = _call_with(spin_system, pulse, method, sps.csc_matrix(stack))

    for column in range(3):
        alone = _call_with(spin_system, pulse, method, sps.csc_matrix(stack[:, [column]]))
        assert np.max(np.abs(answer[:, column] - alone)) < 1e-12


@pytest.mark.parametrize('method', ['expv', 'expm', 'evolution'])
def test_a_sparse_column_still_gives_what_the_dense_column_gives(spin_system, pulse, method):
    """One sparse column gives what the dense column gives."""

    column = _stack_of_three()[:, [0]]

    sparse_answer = _call_with(spin_system, pulse, method, sps.csc_matrix(column))
    dense_answer = _call_with(spin_system, pulse, method, column)

    assert sparse_answer.shape == (DIM,)
    assert np.max(np.abs(sparse_answer - dense_answer)) < 1e-12


def test_a_sparse_stack_gives_the_numbers_of_the_dot_m():
    """Two coupled electrons, three states, the 'expm' method."""
    from spintropy import assume, basis, create, hamiltonian, operator, state

    spin_system = create(
        {'magnet': 0.33, 'isotopes': ['E', 'E'], 'output': 'hush'},
        {'zeeman': {'scalar': [2.0023, 2.05]}, 'coupling': {'scalar': [[None, 1e6], [None, None]]}},
    )
    spin_system = basis(spin_system, {'formalism': 'sphten-liouv', 'approximation': 'none'})
    H, _ = hamiltonian(assume(spin_system, 'esr'))
    stack = sps.hstack([sps.csc_matrix(state(spin_system, name, 'E')) for name in ('Lz', 'L+', 'L-')], format='csc')
    raising = operator(spin_system, 'L+', 'E')
    Lx = (raising + raising.conj().T) / 2
    Ly = (raising - raising.conj().T) / 2j

    answer, _, _ = shaped_pulse_af(spin_system, H, Lx, Ly, stack, 1e6, 2 * np.pi * 1e6, 20e-9, 0.0, 2, 'expm')

    assert answer.shape == (16, 3)
    assert np.max(np.abs(answer[:, 1] - MATLAB_LPLUS_COLUMN)) < 1e-12


# ---------------------------------- the RF lists are checked as passed --


def _call_with_lists(spin_system, pulse, rf_frq=None, rf_amp=None, rf_dur=None):
    L0, Lx, Ly, rho, rf_frq_default, rf_amp_default, rf_dur_default = pulse
    return shaped_pulse_af(
        spin_system,
        L0,
        Lx,
        Ly,
        rho.copy(),
        rf_frq_default if rf_frq is None else rf_frq,
        rf_amp_default if rf_amp is None else rf_amp,
        rf_dur_default if rf_dur is None else rf_dur,
        0.0,
        MAX_RANK,
        'expv',
    )[0]


def test_a_complex_amplitude_list_is_refused_instead_of_truncated(spin_system, pulse):
    """A complex list is refused, not cast to float with only its real part kept."""

    rf_amp = pulse[5] + 1e3j * np.ones(NSLICES)
    with pytest.raises(ValueError, match='rf_amp_list must be a vector of finite real numbers.'):
        _call_with_lists(spin_system, pulse, rf_amp=rf_amp)


def test_a_complex_frequency_list_is_refused_instead_of_truncated(spin_system, pulse):
    rf_frq = pulse[4] + 1j * np.ones(NSLICES)
    with pytest.raises(ValueError, match='rf_frq_list must be a vector of finite real numbers.'):
        _call_with_lists(spin_system, pulse, rf_frq=rf_frq)


def test_a_complex_duration_list_is_refused_instead_of_truncated(spin_system, pulse):
    rf_dur = pulse[6] + 1e-6j * np.ones(NSLICES)
    with pytest.raises(ValueError, match='rf_dur_list must be a vector of finite positive real numbers.'):
        _call_with_lists(spin_system, pulse, rf_dur=rf_dur)


def test_a_single_complex_amplitude_is_refused(spin_system, pulse):
    L0, Lx, Ly, rho, _, _, _ = pulse
    with pytest.raises(ValueError, match='rf_amp_list must be a vector of finite real numbers.'):
        shaped_pulse_af(spin_system, L0, Lx, Ly, rho.copy(), 0.0, 1e4 + 1e3j, 1e-5, 0.0, MAX_RANK, 'expv')


def test_a_boolean_amplitude_list_is_refused_as_it_is_not_numeric_to_matlab(spin_system, pulse):
    with pytest.raises(ValueError, match='rf_amp_list must be a vector of finite real numbers.'):
        _call_with_lists(spin_system, pulse, rf_amp=np.ones(NSLICES, dtype=bool))


def test_lists_with_zero_imaginary_parts_give_the_answer_of_the_real_lists(spin_system, pulse):
    """MATLAB narrows a complex value with no imaginary part, so this input gives the real lists' answer."""

    real_answer = _call_with_lists(spin_system, pulse)
    complex_answer = _call_with_lists(
        spin_system,
        pulse,
        rf_frq=pulse[4].astype(complex),
        rf_amp=pulse[5].astype(complex),
        rf_dur=pulse[6].astype(complex),
    )
    assert np.array_equal(complex_answer, real_answer)


def test_python_lists_of_numbers_give_the_answer_of_the_arrays(spin_system, pulse):
    real_answer = _call_with_lists(spin_system, pulse)
    list_answer = _call_with_lists(
        spin_system, pulse, rf_frq=pulse[4].tolist(), rf_amp=pulse[5].tolist(), rf_dur=pulse[6].tolist()
    )
    assert np.array_equal(list_answer, real_answer)


def test_the_frequencies_are_checked_before_the_amplitudes(spin_system, pulse):
    """Both are wrong, and the .m's check reaches the frequencies first."""

    with pytest.raises(ValueError, match='rf_frq_list must be a vector of finite real numbers.'):
        _call_with_lists(spin_system, pulse, rf_frq=pulse[4] + 1j, rf_amp=pulse[5] + 1j)


def test_any_imaginary_part_of_the_durations_is_refused_however_small(spin_system, pulse):
    """MATLAB's isreal has no tolerance."""

    rf_dur = pulse[6].astype(complex)
    rf_dur[-1] += 1e-300j
    with pytest.raises(ValueError, match='rf_dur_list must be a vector of finite positive real numbers.'):
        _call_with_lists(spin_system, pulse, rf_dur=rf_dur)


@pytest.mark.parametrize('list_position', [4, 5, 6])
def test_a_zero_imaginary_part_reaches_no_cast_that_would_discard_one(spin_system, pulse, list_position):
    """The body takes the real part before its cast, so numpy has nothing to warn about."""

    lists = {4: 'rf_frq', 5: 'rf_amp', 6: 'rf_dur'}
    real_answer = _call_with_lists(spin_system, pulse)
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message='.*[Cc]asting complex.*')
        complex_answer = _call_with_lists(
            spin_system, pulse, **{lists[list_position]: pulse[list_position].astype(complex)}
        )
    assert np.array_equal(complex_answer, real_answer)


class _ReachedTheFirstStep(Exception):
    """Raised by a stand-in step, carrying the state the pulse projected and handed it."""

    def __init__(self, rho):
        super().__init__('the first step was reached')
        self.rho = rho


def test_a_device_state_is_projected_on_the_device(spin_system, pulse, monkeypatch):
    """`shaped_pulse_af.m` takes kron(proj,rho) of a gpuArray state on the device. shaped_pulse_af's projection should
    do the same, and hand the first step a device state equal to the host projection."""
    install_device_backend(monkeypatch)

    def first_step(spin_system, generator, rho, time_step):
        raise _ReachedTheFirstStep(rho)

    monkeypatch.setattr(spaf, 'step', first_step)
    L0, Lx, Ly, rho, rf_frq, rf_amp, rf_dur = pulse
    with pytest.raises(_ReachedTheFirstStep) as reached:
        shaped_pulse_af(spin_system, L0, Lx, Ly, DeviceArray(rho), rf_frq, rf_amp, rf_dur, 0.0, MAX_RANK, 'expv')
    projector = np.zeros((SPC_DIM, 1))
    projector[0, 0] = 1.0
    assert isinstance(reached.value.rho, DeviceArray)
    np.testing.assert_array_equal(reached.value.rho.array, np.kron(projector, rho))


@pytest.mark.parametrize('method', ['expv', 'expm'])
def test_on_cupy_a_device_state_gives_the_host_answer(spin_system, pulse, monkeypatch, method):
    """On a GPU with 'gpu' enabled, a CuPy state is projected and propagated on the device, and the answer, gathered as
    `shaped_pulse_af.m` gathers it, equals the host answer, computed first under the CPU backend. Skipped where CuPy or
    a device is absent."""
    L0, Lx, Ly, rho, rf_frq, rf_amp, rf_dur = pulse
    host, _, _ = shaped_pulse_af(spin_system, L0, Lx, Ly, rho, rf_frq, rf_amp, rf_dur, 0.0, MAX_RANK, method)
    cupy = install_cupy_backend(monkeypatch)
    gpu_system = {**spin_system, 'sys': {**spin_system['sys'], 'enable': ['gpu']}}
    device, _, _ = shaped_pulse_af(
        gpu_system, L0, Lx, Ly, cupy.asarray(rho), rf_frq, rf_amp, rf_dur, 0.0, MAX_RANK, method
    )
    assert type(device) is np.ndarray
    np.testing.assert_allclose(device, host, rtol=0, atol=1e-12 * np.abs(host).max())


# ------------------------------------------ 'polyadic' in sys.enable --
# The operators are built as polyadics and inflated to complex sparse matrices
# unless 'polyadic' is in sys.enable, whatever form L0, Lx and Ly arrive in.

LX_SPIN = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
LY_SPIN = np.array([[0.0, -1.0j, 0.0], [1.0j, 0.0, -1.0j], [0.0, 1.0j, 0.0]])


def _with_enable(spin_system, enable):
    """The fixture's system with sys.enable replaced."""
    return {**spin_system, 'sys': {**spin_system['sys'], 'enable': enable}}


def _record_generators(monkeypatch):
    """Record the generator handed to each step, and take the step as before."""
    generators = []
    real_step = spaf.step

    def recording_step(spin_system, generator, rho, time_step):
        generators.append(generator)
        return real_step(spin_system, generator, rho, time_step)

    monkeypatch.setattr(spaf, 'step', recording_step)
    return generators


def _two_voxel_controls():
    """Lx and Ly over two voxels of a three-state spin space, as polyadics and as the matrices they stand for."""
    from spintropy import Opium, Polyadic

    polyadic_controls = (
        Polyadic([[Opium(2, 1), sps.csc_matrix(LX_SPIN)]]),
        Polyadic([[Opium(2, 1), sps.csc_matrix(LY_SPIN)]]),
    )
    plain_controls = (sps.kron(sps.eye(2), LX_SPIN, format='csc'), sps.kron(sps.eye(2), LY_SPIN, format='csc'))
    return polyadic_controls, plain_controls


def _call_with_controls(spin_system, pulse, method, controls):
    L0, _, _, rho, rf_frq, rf_amp, rf_dur = pulse
    Lx, Ly = controls
    return shaped_pulse_af(spin_system, L0, Lx, Ly, rho.copy(), rf_frq, rf_amp, rf_dur, 0.0, MAX_RANK, method)[0]


def test_with_polyadic_enabled_the_generator_stays_polyadic(spin_system, pulse, monkeypatch):
    """Plain operators in, and every step still receives a polyadic generator."""
    from spintropy import Polyadic

    generators = _record_generators(monkeypatch)
    _call(_with_enable(spin_system, ['polyadic']), pulse, 'expv')

    assert len(generators) == NSLICES
    assert all(isinstance(generator, Polyadic) for generator in generators)


def _record_derivative_requests(monkeypatch):
    """Record the option list each call hands to fourdif, and differentiate as before."""
    requests = []
    real_fourdif = spaf.fourdif

    def recording_fourdif(deriv_system, *args, **kwargs):
        requests.append(list(deriv_system['sys']['enable']))
        return real_fourdif(deriv_system, *args, **kwargs)

    monkeypatch.setattr(spaf, 'fourdif', recording_fourdif)
    return requests


def _record_propagator_generators(monkeypatch):
    """Record the generator handed to each propagator() call, and exponentiate as before."""
    generators = []
    real_propagator = spaf.propagator

    def recording_propagator(spin_system, generator, time_step):
        generators.append(generator)
        return real_propagator(spin_system, generator, time_step)

    monkeypatch.setattr(spaf, 'propagator', recording_propagator)
    return generators


@pytest.mark.parametrize(
    'enable, method, requested',
    [
        (['polyadic'], 'expv', ['polyadic']),
        (['polyadic'], 'evolution', ['polyadic']),
        (['polyadic'], 'expm', []),
        (['greedy', 'polyadic'], 'expm', ['greedy']),
        ([], 'expv', []),
        ([], 'evolution', []),
        ([], 'expm', []),
        (['greedy'], 'expv', ['greedy']),
    ],
)
def test_the_phase_derivative_is_implicit_only_with_polyadic_and_an_action_method(
    spin_system, pulse, monkeypatch, enable, method, requested
):
    """'polyadic' asks fourdif for an implicit derivative under 'expv' and 'evolution', and never under 'expm'."""
    requests = _record_derivative_requests(monkeypatch)
    system = _with_enable(spin_system, list(enable))
    _call(system, pulse, method)

    assert requests == [requested]
    assert system['sys']['enable'] == enable


def test_with_polyadic_enabled_the_expm_method_keeps_its_explicit_generators(spin_system, pulse, monkeypatch):
    """The 'expm' branch exponentiates the same complex sparse generators whether or not 'polyadic' is enabled."""
    generators = _record_propagator_generators(monkeypatch)
    plain_answer, _, plain_propagator = _call(spin_system, pulse, 'expm', return_prop=True)
    plain_generators = list(generators)
    generators.clear()
    answer, _, propagator = _call(_with_enable(spin_system, ['polyadic']), pulse, 'expm', return_prop=True)

    assert len(generators) == len(plain_generators) == NSLICES
    for generator, plain_generator in zip(generators, plain_generators):
        assert sps.issparse(generator)
        assert generator.dtype == np.complex128
        np.testing.assert_array_equal(generator.toarray(), plain_generator.toarray())
    np.testing.assert_array_equal(answer, plain_answer)
    np.testing.assert_array_equal(propagator, plain_propagator)


def _action_only_background():
    """A drift over two voxels whose spatial factor is an FFT derivative: it acts, and cannot be opened."""
    from spintropy import Polyadic, fourdif

    _, voxel_derivative = fourdif({'sys': {'enable': ['polyadic']}}, 2, 2)
    _, voxel_matrix = fourdif({'sys': {'enable': []}}, 2, 2)
    spin_part = np.diag([1.0, -0.5, 2.0])
    return Polyadic([[voxel_derivative, sps.csc_matrix(spin_part)]]), sps.kron(voxel_matrix, spin_part, format='csc')


@pytest.mark.parametrize('enable', [[], ['polyadic']])
def test_the_expm_method_refuses_an_action_only_background(spin_system, pulse, enable):
    """An explicit propagator needs matrices: a drift that only acts is refused where it would be opened."""
    polyadic_controls, _ = _two_voxel_controls()
    action_only_drift, _ = _action_only_background()

    with pytest.raises(ValueError, match='function handle cores cannot be materialised'):
        _call_with_controls(
            _with_enable(spin_system, enable), (action_only_drift,) + pulse[1:], 'expm', polyadic_controls
        )


@pytest.mark.parametrize('method', ['expv', 'evolution'])
def test_without_polyadic_enabled_an_action_only_background_is_refused_by_every_method(spin_system, pulse, method):
    """With 'polyadic' off every operator is inflated, and an action-only drift cannot be."""
    polyadic_controls, _ = _two_voxel_controls()
    action_only_drift, _ = _action_only_background()

    with pytest.raises(ValueError, match='function handle cores cannot be materialised'):
        _call_with_controls(spin_system, (action_only_drift,) + pulse[1:], method, polyadic_controls)


@pytest.mark.parametrize('method', ['expv', 'evolution'])
def test_with_polyadic_enabled_an_action_only_background_gives_the_explicit_answer(spin_system, pulse, method):
    """The action-only drift, kept implicit, reaches the state its explicit matrix reaches."""
    polyadic_controls, plain_controls = _two_voxel_controls()
    action_only_drift, explicit_drift = _action_only_background()

    plain_answer = _call_with_controls(spin_system, (explicit_drift,) + pulse[1:], method, plain_controls)
    implicit_answer = _call_with_controls(
        _with_enable(spin_system, ['polyadic']), (action_only_drift,) + pulse[1:], method, polyadic_controls
    )

    np.testing.assert_allclose(implicit_answer, plain_answer, rtol=0, atol=1e-12 * np.abs(plain_answer).max())


@pytest.mark.parametrize('method', ['expv', 'evolution'])
def test_with_polyadic_enabled_the_answer_is_the_inflated_answer(spin_system, pulse, method):
    """A polyadic and its inflation are one matrix, so the two routes reach one state."""

    inflated_answer, _, _ = _call(spin_system, pulse, method)
    polyadic_answer, _, _ = _call(_with_enable(spin_system, ['polyadic']), pulse, method)

    np.testing.assert_allclose(polyadic_answer, inflated_answer, rtol=0, atol=1e-12 * np.abs(inflated_answer).max())


def test_without_polyadic_enabled_polyadic_operators_are_inflated(spin_system, pulse, monkeypatch):
    """Polyadic controls in, and every step receives the complex sparse generator the plain controls give."""
    polyadic_controls, plain_controls = _two_voxel_controls()

    generators = _record_generators(monkeypatch)
    polyadic_answer = _call_with_controls(spin_system, pulse, 'expv', polyadic_controls)
    polyadic_generators = list(generators)
    generators.clear()
    plain_answer = _call_with_controls(spin_system, pulse, 'expv', plain_controls)

    assert len(polyadic_generators) == NSLICES
    for polyadic_generator, plain_generator in zip(polyadic_generators, generators):
        assert sps.issparse(polyadic_generator)
        assert polyadic_generator.dtype == np.complex128
        np.testing.assert_array_equal(polyadic_generator.toarray(), plain_generator.toarray())
    np.testing.assert_array_equal(polyadic_answer, plain_answer)


@pytest.mark.parametrize('method', ['expv', 'evolution'])
def test_with_polyadic_enabled_polyadic_operators_give_the_inflated_answer(spin_system, pulse, method):
    """Polyadic controls inside polyadic operators, as an imaging sequence passes them, reach the plain answer."""
    polyadic_controls, plain_controls = _two_voxel_controls()

    plain_answer = _call_with_controls(spin_system, pulse, method, plain_controls)
    nested_answer = _call_with_controls(_with_enable(spin_system, ['polyadic']), pulse, method, polyadic_controls)

    np.testing.assert_allclose(nested_answer, plain_answer, rtol=0, atol=1e-12 * np.abs(plain_answer).max())


# ---------------------------------------- generators against hand-built Kronecker sums --
# Each step's generator is F0+a*F1+2i*pi*f*M, with F0=kron(I,L0),
# F1=kron(diag(cos(phi)),Lx)+kron(diag(sin(phi)),Ly) and M=kron(d_dphi,I),
# assembled here with dense Kronecker products and compared entry for entry.

RF_PHI = 0.3
RF_FRQ_SWEEP = np.array([-2e3, -5e2, 7e2, 2e3])
RF_AMP_SWEEP = np.array([1e3, 2.5e3, 4e2, 1.7e3])


def _hand_built_generators(L0, Lx, Ly):
    """The generator of every slice, from dense Kronecker products of the operands."""
    from spintropy import fourdif

    phases, d_dphi = fourdif({'sys': {'enable': []}}, SPC_DIM, 1)
    phases = np.asarray(phases).ravel() + RF_PHI
    spn_dim = L0.shape[0]
    drift = np.kron(np.eye(SPC_DIM), _dense(L0))
    control = np.kron(np.diag(np.cos(phases)), _dense(Lx)) + np.kron(np.diag(np.sin(phases)), _dense(Ly))
    turning = np.kron(np.asarray(d_dphi.toarray() if sps.issparse(d_dphi) else d_dphi), np.eye(spn_dim))
    return [drift + amp * control + 2j * np.pi * frq * turning for frq, amp in zip(RF_FRQ_SWEEP, RF_AMP_SWEEP)]


def _dense(matrix):
    """A dense array of a sparse matrix, a polyadic or an array; an action-only polyadic is opened by its action."""
    from spintropy import Polyadic

    if isinstance(matrix, Polyadic):
        return matrix @ np.eye(matrix.shape[1])
    return matrix.toarray() if sps.issparse(matrix) else np.asarray(matrix)


def _sweep_call(spin_system, L0, Lx, Ly, rho):
    return shaped_pulse_af(
        spin_system, L0, Lx, Ly, rho, RF_FRQ_SWEEP, RF_AMP_SWEEP, 1e-5 * np.ones(NSLICES), RF_PHI, MAX_RANK, 'expv'
    )[0]


@pytest.mark.parametrize('controls_form', ['plain', 'polyadic'])
def test_with_polyadic_enabled_each_generator_is_a_polyadic_of_the_hand_built_sum(
    spin_system, pulse, monkeypatch, controls_form
):
    """'polyadic' enabled: every step gets a Polyadic whose matrix is the Kronecker sum, phase and sweep included."""
    from spintropy import Polyadic

    polyadic_controls, plain_controls = _two_voxel_controls()
    Lx, Ly = polyadic_controls if controls_form == 'polyadic' else plain_controls
    L0 = sps.kron(sps.eye(2), pulse[0][:3, :3], format='csc')
    rho = np.zeros((6, 1), dtype=complex)
    rho[0, 0] = 1.0

    generators = _record_generators(monkeypatch)
    _sweep_call(_with_enable(spin_system, ['polyadic']), L0, Lx, Ly, rho)

    expected = _hand_built_generators(L0, Lx, Ly)
    assert len(generators) == NSLICES
    for generator, hand_built in zip(generators, expected):
        assert isinstance(generator, Polyadic)
        np.testing.assert_allclose(_dense(generator), hand_built, rtol=0, atol=1e-12 * np.abs(hand_built).max())

        # The phase derivative inside it is applied by FFT, so the generator has no matrix to open
        with pytest.raises(ValueError, match='function handle cores cannot be materialised'):
            generator.full()


def test_without_polyadic_enabled_a_polyadic_drift_gives_the_hand_built_complex_sparse_sum(
    spin_system, pulse, monkeypatch
):
    """'polyadic' not enabled: a polyadic L0 still yields complex sparse generators equal to the Kronecker sum."""
    from spintropy import Opium, Polyadic

    _, plain_controls = _two_voxel_controls()
    Lx, Ly = plain_controls
    L0 = Polyadic([[Opium(2, 1), sps.csc_matrix(pulse[0][:3, :3])]])
    rho = np.zeros((6, 1), dtype=complex)
    rho[0, 0] = 1.0

    generators = _record_generators(monkeypatch)
    _sweep_call(spin_system, L0, Lx, Ly, rho)

    expected = _hand_built_generators(L0, Lx, Ly)
    assert len(generators) == NSLICES
    for generator, hand_built in zip(generators, expected):
        assert sps.issparse(generator)
        assert generator.dtype == np.complex128
        np.testing.assert_allclose(generator.toarray(), hand_built, rtol=0, atol=1e-12 * np.abs(hand_built).max())
