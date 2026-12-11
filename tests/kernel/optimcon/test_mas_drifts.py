"""Contract tests for kernel/optimcon/mas_drifts.py.

This is the kernel function the four `Smelko_ChemRxiv_2026` examples build
their drift ensembles with. It lives in `kernel/optimcon/`, not in the case
study, and is no longer named `mqmas_drifts`.
`test_the_flat_name_is_the_kernel_function`,
`test_the_example_module_path_is_gone` and the pickle test's literal names pin
where it lives.

What is worth asserting here is what the case study depends on and what a
transcription of the `.m` can get wrong without failing:

- the ENSEMBLE ORDERING. The `.m` concatenates with `drifts=[orient_drifts{:}]`,
  which is orientation-major: every rotor phase of orientation 1, then of
  orientation 2. `optimcon()` averages over the list unweighted and
  `mqmas_efficiency` takes a plain `mean`, so a transposed concatenation gives
  the same powder average on a uniform grid and is wrong for anything that later
  wants to group by orientation. It is pinned against a SEPARATE one-phase build
  rather than against the implementation's own arithmetic.
  `KEEP: 9619f509e84e3fa8c1d8e3`.

- the ROTOR PHASE SHIFT. The `.m` shifts the tick window by
  `(j-1)*n_ticks/n_phases`, cyclically. An off-by-one here is a fraction of a
  rotor period on every member of the ensemble and nothing downstream would
  raise.

- that the anisotropic part is ACTUALLY PRESENT. `hamiltonian()` returns
  `Q is None` unless asked, and a body that forgot `compute_aniso=True` gets a
  purely isotropic drift: every tick identical, every orientation identical, and
  a simulation that runs to completion and returns a plausible number. This is
  a "prove it is REACHED" case, so it is asserted directly.
  `DIV: da6fa469e31bc5250b64f9`.

- that the parfor body SURVIVES THE TRANSPORT. `_orient_drifts` has to be
  picklable by qualified name or the parallel path dies in a worker, a long way
  from here.

- the uniform-weight guard, which is upstream's and is the reason this function
  can be used with `optimcon`'s unweighted ensemble average at all.

The physics itself is not re-derived here. It is constrained end to end by
`mqmas_efficiency`, which reproduces all six of upstream's published numbers.

Every build in this module is forced onto the serial path: the grids are tiny,
and a pool per test would cost more than the arithmetic.
"""

from __future__ import annotations

import importlib.util
import pickle

import numpy as np
import pytest

from spintropy import assume, basis, create, eeqq2nqi, mas_drifts, spin
from spintropy.kernel.optimcon import mas_drifts as module

# A 12-point icosahedral two-angle grid with uniform weights, and a 14-point
# Lebedev one whose weights are not uniform -- the guard needs both
UNIFORM_GRID = 'icos_2ang_12pts'
NONUNIFORM_GRID = 'leb_2ang_rank_5'
MAGIC_ANGLE_AXIS = [np.sqrt(2 / 3), 0.0, np.sqrt(1 / 3)]


@pytest.fixture(scope='module')
def serial_path():
    """Keep parfor() on the serial path for every build in this module."""

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv('SPINTROPY_SERIAL', '1')
        yield


@pytest.fixture(scope='module')
def spin_system():
    """The case study's 27Al system: one spin 5/2, quadrupolar, labframe."""

    _, gamma_1H, _ = spin('1H')
    sys = {'magnet': 2 * np.pi * 400e6 / gamma_1H, 'isotopes': ['27Al']}
    inter = {
        'coupling': {'matrix': [[eeqq2nqi(3.0e6, 1.0, 5 / 2, [0, 0, 0])]]},
        'zeeman': {'eigs': [[-5, -5, 10]], 'euler': [[0, 0, 0]]},
    }
    system = create(sys, inter)
    system = basis(system, {'formalism': 'zeeman-hilb', 'approximation': 'none'})
    return assume(system, 'labframe')


def parameters(n_ticks=4, n_phases=2, n_slices=4, grid=UNIFORM_GRID):
    """A parameters dictionary at the case study's spelling."""

    return {
        'spins': ['27Al'],
        'axis': list(MAGIC_ANGLE_AXIS),
        'grid': grid,
        'n_ticks': n_ticks,
        'n_phases': n_phases,
        'n_slices': n_slices,
    }


@pytest.fixture(scope='module')
def drifts(spin_system, serial_path):
    """A 12-orientation, 2-phase, 4-slice ensemble."""

    return mas_drifts(spin_system, parameters())


def test_the_ensemble_has_one_member_per_orientation_and_phase(drifts):
    """12 grid points at 2 initial rotor phases is 24 members."""

    assert len(drifts) == 24


def test_every_member_carries_one_hamiltonian_per_pulse_slice(drifts):
    """n_slices ticks per member, whatever n_ticks is."""

    assert all(len(member) == 4 for member in drifts)


def test_every_hamiltonian_is_a_dense_hermitian_matrix_of_the_spin_dimension(drifts):
    """The `.m` wraps the rotating frame result in full(), and symmetrises first."""

    for member in drifts:
        for H in member:
            assert isinstance(H, np.ndarray)
            assert H.shape == (6, 6)
            assert np.allclose(H, H.conj().T)


def test_the_anisotropic_part_is_present_so_the_ticks_are_not_all_equal(drifts):
    """A body that dropped compute_aniso=True would pass every other test here.

    Without Q the drift is the isotropic Zeeman term alone, which has no rotor
    phase dependence and no orientation dependence -- so this is the assertion
    that the anisotropy was reached at all, rather than that it was correct.
    """

    member = drifts[0]
    assert not np.allclose(member[0], member[1])
    assert not np.allclose(drifts[0][0], drifts[2][0])


def test_the_ensemble_is_ordered_orientation_major(spin_system, serial_path):
    """The `.m`'s [orient_drifts{:}] puts every phase of orientation 1 first.

    Pinned against an independent one-phase build, so the claim does not rest
    on the same arithmetic it is checking.
    """

    two_phase = mas_drifts(spin_system, parameters(n_phases=2))
    one_phase = mas_drifts(spin_system, parameters(n_phases=1))

    assert len(one_phase) == 12
    for orientation in range(12):
        assert np.allclose(two_phase[2 * orientation][0], one_phase[orientation][0])


def test_the_second_rotor_phase_is_the_stack_shifted_by_a_whole_tick_window(spin_system, serial_path):
    """The `.m` shifts the tick window by (j-1)*n_ticks/n_phases and wraps.

    With n_ticks=4 and n_phases=2 the shift is 2, so phase 1 slice 0 is the
    same Hamiltonian as phase 0 slice 2.
    """

    ensemble = mas_drifts(spin_system, parameters(n_ticks=4, n_phases=2, n_slices=4))
    phase_0, phase_1 = ensemble[0], ensemble[1]

    assert np.allclose(phase_1[0], phase_0[2])
    assert np.allclose(phase_1[1], phase_0[3])


def test_the_tick_window_wraps_round_the_rotor_period(spin_system, serial_path):
    """The `.m`'s mod() on the tick index makes a pulse longer than a rotor period reuse ticks."""

    ensemble = mas_drifts(spin_system, parameters(n_ticks=4, n_phases=1, n_slices=6))

    assert len(ensemble[0]) == 6
    assert np.allclose(ensemble[0][4], ensemble[0][0])
    assert np.allclose(ensemble[0][5], ensemble[0][1])


def test_a_grid_with_non_uniform_weights_is_refused(spin_system, serial_path):
    """The `.m`'s uniform-weight guard, and the reason optimcon's unweighted ensemble average is legitimate."""

    with pytest.raises(ValueError, match=r'^the powder grid must have uniform weights\.$'):
        mas_drifts(spin_system, parameters(grid=NONUNIFORM_GRID))


def test_the_caller_s_spin_system_is_not_hushed_by_the_call(spin_system, serial_path):
    """The `.m`'s `spin_system.sys.output='hush'` relies on MATLAB copy-on-write; a dict is a reference.

    Hushing the caller's object would silence optimcon() and fmaxnewton() in
    every example that calls this one, and nothing would report it.
    """

    before = spin_system['sys'].get('output')
    mas_drifts(spin_system, parameters())

    assert spin_system['sys'].get('output') == before
    assert before != 'hush'


def test_the_parfor_body_survives_the_transport_a_worker_needs():
    """parfor() refuses a body it cannot pickle, and fails inside a worker.

    pickle stores a function as (__module__, __qualname__) and resolves it
    through sys.modules, so the body pickles from a kernel module as it
    stands. The literal names pin the kernel home: a relative check alone
    would pass just as well against a stale copy left at the example path.
    """

    revived = pickle.loads(pickle.dumps(module._orient_drifts))

    assert revived is module._orient_drifts
    assert revived.__module__ == module.__name__
    assert module.__name__ == 'spintropy.kernel.optimcon.mas_drifts'
    assert revived.__qualname__ == '_orient_drifts'


def test_the_flat_name_is_the_kernel_function():
    """`from spintropy import mas_drifts` resolves to kernel/optimcon/mas_drifts.py."""

    assert mas_drifts.__module__ == 'spintropy.kernel.optimcon.mas_drifts'
    assert mas_drifts is module.mas_drifts


def test_the_example_module_path_is_gone():
    """The function lives in the kernel; no alias stays behind at the example path or the old name."""

    old_path = 'spintropy.examples.optimal_control.case_studies.Smelko_ChemRxiv_2026.mqmas_drifts'

    assert importlib.util.find_spec(old_path) is None
    assert not hasattr(module, 'mqmas_drifts')


@pytest.mark.parametrize(
    'field, message',
    [
        ('spins', r'^the nucleus must be specified in parameters\.spins field\.$'),
        ('axis', r'^spinning axis must be specified in parameters\.axis field\.$'),
        ('grid', r'^powder grid must be specified in parameters\.grid field\.$'),
        ('n_ticks', r'^ticks per rotor period must be specified in parameters\.n_ticks field\.$'),
        ('n_phases', r'^number of initial rotor phases must be specified in parameters\.n_phases field\.$'),
        ('n_slices', r'^number of pulse slices must be specified in parameters\.n_slices field\.$'),
    ],
)
def test_a_missing_parameter_is_named_in_the_error(spin_system, field, message):
    """Each of the six presence checks, with the .m's own error string."""

    incomplete = parameters()
    del incomplete[field]

    with pytest.raises(ValueError, match=message):
        mas_drifts(spin_system, incomplete)


@pytest.mark.parametrize(
    'field, value, message',
    [
        ('spins', '27Al', r'cell array with one isotope string'),
        ('spins', ['27Al', '1H'], r'cell array with one isotope string'),
        ('spins', ['13C'], r'is not present in the system'),
        ('axis', [1.0, 0.0], r'normalised row vector with three finite real elements'),
        ('axis', [1.0, 1.0, 1.0], r'normalised row vector with three finite real elements'),
        ('axis', [np.nan, 0.0, 0.0], r'normalised row vector with three finite real elements'),
        ('grid', 7, r'^parameters\.grid must be a character string\.$'),
        ('n_ticks', 0, r'^parameters\.n_ticks must be a positive integer\.$'),
        ('n_ticks', 2.5, r'^parameters\.n_ticks must be a positive integer\.$'),
        ('n_phases', 3, r'positive integer divisor of parameters\.n_ticks'),
        ('n_slices', 0, r'^parameters\.n_slices must be a positive integer\.$'),
    ],
)
def test_a_malformed_parameter_is_refused(spin_system, field, value, message):
    """The .m's own validation, branch by branch and string by string."""

    malformed = parameters()
    malformed[field] = value

    with pytest.raises(ValueError, match=message):
        mas_drifts(spin_system, malformed)


def test_a_boolean_is_not_a_positive_integer(spin_system):
    """Python's bool subclasses int; MATLAB's isnumeric(true) is false."""

    malformed = parameters()
    malformed['n_ticks'] = True

    with pytest.raises(ValueError, match=r'^parameters\.n_ticks must be a positive integer\.$'):
        mas_drifts(spin_system, malformed)


class _GridLoaded(Exception):
    """Raised by the recording stand-in for matload, once the grid has been read."""


def test_the_grid_is_loaded_through_matload_as_float64_columns(monkeypatch, spin_system, serial_path):
    """The grid columns are doubles, as MATLAB's load returns them, and keep the stored values."""
    import scipy.io

    from spintropy import matload

    loaded = []

    def recording_matload(path):
        loaded.append((path, matload(path)))
        raise _GridLoaded

    monkeypatch.setattr(module, 'matload', recording_matload)
    with pytest.raises(_GridLoaded):
        mas_drifts(spin_system, parameters())
    path, grid = loaded[0]
    stored = scipy.io.loadmat(path)
    for name in ('alphas', 'betas', 'gammas', 'weights'):
        assert grid[name].dtype == np.float64
        assert np.array_equal(grid[name], stored[name].astype(np.float64))
