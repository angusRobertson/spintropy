"""Serial-vs-parallel equivalence for the fieldscan_enlev field loop.

Target: src/spintropy/experiments/fieldscan_enlev.py

Spinach's field loop is a bare `parfor n=1:numel(B0)`. fieldscan_enlev runs it
through the house `parfor()` motif with one module-level body,
`_fieldscan_enlev_algorithm`, and that body is what these tests exercise
directly -- the surrounding `fieldscan_enlev()` needs a `zeeman-hilb` spin
system and two full lab-frame Hamiltonian builds, which no unit test can
afford.

The claims pinned here:

- **The two paths give bit-identical answers on the dense branch.** With
  `nstates >= dim` the body calls `np.linalg.eigvalsh`, which is
  deterministic, so `np.array_equal` is the honest bar and it is what is
  asserted. The same body object runs both ways, so anything else would mean
  the motif has leaked state.
- **The two paths give bit-identical answers on the Arnoldi branch too, once
  the solver is deterministic.** A stand-in for `spla` -- the one module
  attribute the body calls -- makes `eigsh` a pure function of the matrix, and
  the two paths then agree exactly. This is the plumbing test: item order,
  broadcast delivery, fork inheritance.
- **With the real ARPACK the two paths agree only to convergence tolerance,
  as two serial calls do.** scipy 1.17's `eigsh` draws its ARPACK starting
  vector from `np.random.default_rng(None)` at every call, which re-seeds from
  OS entropy, so two *serial* calls on the same matrix already differ in the
  last bits. Measured spread on a 60x60 Hermitian matrix: 1.8e-13 absolute on
  eigenvalues of magnitude 24-29. The test therefore asserts a tolerance band
  against a dense reference rather than equality, and says so out loud.
- **The parallel path really forks, and really runs this module's code.** A
  stand-in `spla.eigsh` reports the process id, so a silent serial fallback
  cannot pass as a green tick.
- **An ARPACK failure cannot come back from a worker.** `ArpackNoConvergence`
  does not survive pickling, so on the Arnoldi branch a non-convergence that
  reports as `ArpackNoConvergence` serially reaches the client from the pool as
  `BrokenProcessPool`. Pinned by its mechanism, which is exact and needs no pool.
- **The body writes through to nothing.** `B0`, `Hz`, `Hc` and `parameters`
  ride the broadcast tuple. The serial path hands the body the live objects, so
  a write-through would be invisible on the parallel path and destructive on
  the serial one -- the exact class of bug the motif abolishes.
- **The energy array is assembled column-per-field, not row-per-field.**
  Spinach writes `E(:,n)=eigs(...)`; getting the orientation wrong
  would transpose the plot silently. Pinned against an analytic answer with
  diagonal Hamiltonians, which is independent of the body's own expression.
- **The body asks for the smallest *algebraic* eigenvalues.**
  Spinach calls `eigs(H,parameters.nstates,'sr')`, and `'sr'` maps to scipy's
  `which='SA'`. The stand-in records the call so the mapping cannot drift.

There is no reduction variable at this site -- `E(:,n)` is a sliced output, not
an accumulator -- so the reduction and `initial` assertions do not apply.

Coverage: the `parfor` loop, and the `fields` and `orientation` clauses of
`_grumble`, which take any numeric real row as the `.m`'s `isnumeric`, `isreal`
and `isrow` do. `fieldscan_enlev()` itself, the `hz2icm` conversion and the
physics are unverified here; the
corpus examples `giant_spin/{quartet_levels,dy_lft_single_2,triple_dy_levels}.py`
are what exercise those.
"""

from __future__ import annotations

import os
import pickle
import re
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sps
import scipy.sparse.linalg as spla

from conftest import needs_a_pool, worker_cannot_see_a_patch
from spintropy import basis, create, mlinspace, parfor, poolsize
from spintropy.experiments import fieldscan_enlev as fieldscan_enlev_module
from spintropy.experiments.fieldscan_enlev import _fieldscan_enlev_algorithm

# The parallel path needs a real pool: under `taskset -c 0`, or with SPINTROPY_SERIAL exported, a serial fallback
# would pass the parallel-path tests without exercising anything. `needs_a_pool` from tests/conftest.py is the one
# statement of that condition in the tree

# Smallest operand set that still exercises the loop: five field points over a
# six-dimensional Hilbert space. DIM and NPOINTS differ so that a transposed
# assembly is a shape error rather than a silent wrong answer.
DIM = 6
NPOINTS = 5

# Fewer states than dimensions takes the Arnoldi branch, as many takes the
# dense branch
NSTATES_ARNOLDI = 3
NSTATES_DENSE = DIM


def _operands(nstates: int, flavour: str = 'sparse') -> tuple:
    """Build (B0, Hz, Hc, parameters) in one of two storage flavours.

    'sparse' is what `hamiltonian()` supplies, and makes the body's
    `H.toarray()` branch run; 'dense' takes the other side of that branch.
    """
    rng = np.random.default_rng(20260728)

    # Hermitian, as a lab-frame Hamiltonian is
    def hermitian():
        A = rng.standard_normal((DIM, DIM)) + 1j * rng.standard_normal((DIM, DIM))
        return A + A.conj().T

    Hz = hermitian()
    Hc = hermitian()

    # Storage flavours differ only in container type, never in value
    if flavour == 'sparse':
        Hz = sps.csc_matrix(Hz)
        Hc = sps.csc_matrix(Hc)
    elif flavour != 'dense':
        raise ValueError(f'unknown operand flavour: {flavour!r}')

    B0 = mlinspace(0.0, 1.0, NPOINTS)
    parameters = {'nstates': nstates}
    return B0, Hz, Hc, parameters


def _dense(obj) -> np.ndarray:
    """Snapshot either operand flavour as a dense array, for before/after diffing."""
    return obj.toarray() if hasattr(obj, 'toarray') else np.asarray(obj)


class _StandInSpla:
    """Stand-in for the module-level `spla` name, with a deterministic eigsh.

    The k smallest diagonal entries are a physics-light function of the
    matrix: cheap, exactly reproducible, and still a genuine function of the
    field point, so two field points cannot collide by construction.
    """

    calls: list = []

    @staticmethod
    def eigsh(matrix, k, which, return_eigenvectors):
        _StandInSpla.calls.append((matrix.shape, k, which, return_eigenvectors, bool(sps.issparse(matrix))))
        return np.sort(np.real(matrix.diagonal()))[:k]


class _PidReportingSpla:
    """Stand-in that reports which process ran the body.

    Module-level, and installed on the module before the fork, so the workers
    inherit the patched module dictionary along with the address space.
    """

    @staticmethod
    def eigsh(matrix, k, which, return_eigenvectors):
        return np.full(k, float(os.getpid()))


class TestTheTwoPathsAgree:
    """The same body object, run either way, gives the same answer."""

    @needs_a_pool
    @pytest.mark.parametrize('flavour', ['sparse', 'dense'])
    def test_dense_branch_is_bit_identical(self, flavour):
        """nstates == dim: np.linalg.eigvalsh is deterministic, so equality is exact."""
        B0, Hz, Hc, parameters = _operands(NSTATES_DENSE, flavour)
        serial = parfor(_fieldscan_enlev_algorithm, range(NPOINTS), (B0, Hz, Hc, parameters), serial=True)
        concurrent = parfor(_fieldscan_enlev_algorithm, range(NPOINTS), (B0, Hz, Hc, parameters), serial=False)
        assert len(serial) == len(concurrent) == NPOINTS
        for n in range(NPOINTS):
            assert serial[n].shape == (NSTATES_DENSE,)
            assert serial[n].dtype == np.dtype(float)
            assert np.array_equal(serial[n], concurrent[n])

    @worker_cannot_see_a_patch
    @needs_a_pool
    @pytest.mark.parametrize('flavour', ['sparse', 'dense'])
    def test_arnoldi_branch_is_bit_identical_with_a_deterministic_solver(self, flavour, monkeypatch):
        """nstates < dim, with the ARPACK nondeterminism taken out of the picture."""
        B0, Hz, Hc, parameters = _operands(NSTATES_ARNOLDI, flavour)
        monkeypatch.setattr(fieldscan_enlev_module, 'spla', _StandInSpla)
        serial = parfor(_fieldscan_enlev_algorithm, range(NPOINTS), (B0, Hz, Hc, parameters), serial=True)
        concurrent = parfor(_fieldscan_enlev_algorithm, range(NPOINTS), (B0, Hz, Hc, parameters), serial=False)
        assert len(serial) == len(concurrent) == NPOINTS
        for n in range(NPOINTS):
            assert serial[n].shape == (NSTATES_ARNOLDI,)
            assert np.array_equal(serial[n], concurrent[n])

    @worker_cannot_see_a_patch
    @needs_a_pool
    def test_the_results_come_back_in_field_order(self, monkeypatch):
        """parfor() returns one entry per item, in item order, not completion order."""
        B0, Hz, Hc, parameters = _operands(NSTATES_ARNOLDI)
        monkeypatch.setattr(fieldscan_enlev_module, 'spla', _StandInSpla)
        concurrent = parfor(_fieldscan_enlev_algorithm, range(NPOINTS), (B0, Hz, Hc, parameters), serial=False)
        for n in range(NPOINTS):
            assert np.array_equal(concurrent[n], _fieldscan_enlev_algorithm(n, B0, Hz, Hc, parameters))

    @pytest.mark.parametrize('nstates', [NSTATES_ARNOLDI, NSTATES_DENSE])
    def test_every_field_point_gives_a_different_answer(self, nstates, monkeypatch):
        """Guard the equivalence tests above: identical columns would pass them trivially."""
        B0, Hz, Hc, parameters = _operands(nstates)
        monkeypatch.setattr(fieldscan_enlev_module, 'spla', _StandInSpla)
        results = parfor(_fieldscan_enlev_algorithm, range(NPOINTS), (B0, Hz, Hc, parameters), serial=True)
        for n in range(1, NPOINTS):
            assert not np.array_equal(results[0], results[n])

    def test_an_empty_field_grid_is_not_an_error(self):
        """The degenerate range; _grumble forbids it upstream, parfor() must not add a crash."""
        B0, Hz, Hc, parameters = _operands(NSTATES_DENSE)
        assert parfor(_fieldscan_enlev_algorithm, range(0), (B0, Hz, Hc, parameters), serial=False) == []


class TestTheArnoldiSolverIsCalledAsTheMatlabDoes:
    """Spinach calls eigs(H,parameters.nstates,'sr')."""

    def test_the_call_convention_is_smallest_algebraic(self, monkeypatch):
        B0, Hz, Hc, parameters = _operands(NSTATES_ARNOLDI)
        monkeypatch.setattr(fieldscan_enlev_module, 'spla', _StandInSpla)
        _StandInSpla.calls.clear()
        parfor(_fieldscan_enlev_algorithm, range(NPOINTS), (B0, Hz, Hc, parameters), serial=True)
        assert len(_StandInSpla.calls) == NPOINTS
        for shape, k, which, return_eigenvectors, is_sparse in _StandInSpla.calls:
            assert shape == (DIM, DIM)
            assert k == NSTATES_ARNOLDI
            assert which == 'SA'
            assert return_eigenvectors is False
            assert is_sparse
        _StandInSpla.calls.clear()

    def test_the_dense_branch_does_not_call_it_at_all(self, monkeypatch):
        """nstates == dim goes to np.linalg.eigvalsh: scipy's eigsh requires k < n."""
        B0, Hz, Hc, parameters = _operands(NSTATES_DENSE)
        monkeypatch.setattr(fieldscan_enlev_module, 'spla', _StandInSpla)
        _StandInSpla.calls.clear()
        parfor(_fieldscan_enlev_algorithm, range(NPOINTS), (B0, Hz, Hc, parameters), serial=True)
        assert _StandInSpla.calls == []


class TestTheRealArpackAgreesOnlyToTolerance:
    """A pre-existing nondeterminism, recorded rather than hidden."""

    @needs_a_pool
    def test_both_paths_land_within_convergence_tolerance_of_the_dense_answer(self):
        """The real spla.eigsh, both ways, against np.linalg.eigvalsh.

        Not asserted with np.array_equal, and the reason is not the pool:
        scipy re-seeds the ARPACK starting vector from OS entropy at every
        call, so two serial calls already differ at this level.
        """
        B0, Hz, Hc, parameters = _operands(NSTATES_ARNOLDI)
        serial = parfor(_fieldscan_enlev_algorithm, range(NPOINTS), (B0, Hz, Hc, parameters), serial=True)
        concurrent = parfor(_fieldscan_enlev_algorithm, range(NPOINTS), (B0, Hz, Hc, parameters), serial=False)
        for n in range(NPOINTS):
            reference = np.sort(np.linalg.eigvalsh(_dense(B0[n] * Hz + Hc)))[:NSTATES_ARNOLDI]
            assert np.allclose(serial[n], reference, rtol=0.0, atol=1e-9)
            assert np.allclose(concurrent[n], reference, rtol=0.0, atol=1e-9)


class TestAnArpackFailureCannotComeBackFromAWorker:
    """The one behaviour that depends on the path taken.

    `spla.eigsh` signals failure with `ArpackNoConvergence`, whose constructor
    takes three arguments but hands only the message down to `RuntimeError`.
    `BaseException` pickles as `(cls, self.args)`, so the round trip
    calls a three-argument constructor with one argument. Exceptions come back
    from a `parfor()` worker by pickle, so on the Arnoldi branch a
    non-convergence that raises `ArpackNoConvergence` serially reaches the
    client as `BrokenProcessPool`, with the real message only in the chained
    `_RemoteTraceback`. Pinned here by its mechanism, which is exact,
    deterministic and costs no pool.

    A failure here means scipy has widened or fixed the constructor: delete
    this class.
    """

    def test_the_exception_does_not_survive_a_pickle_round_trip(self):
        error = spla.ArpackNoConvergence('no convergence', np.zeros(0), np.zeros((DIM, 0)))
        assert error.args == ('ARPACK error -1: no convergence',)
        with pytest.raises(TypeError, match='missing 2 required positional arguments'):
            pickle.loads(pickle.dumps(error))

    def test_the_base_class_does_survive_it(self):
        """Only the subclass is broken, so the failure is specific to a non-convergence."""
        assert isinstance(pickle.loads(pickle.dumps(spla.ArpackError(-1))), spla.ArpackError)


class TestTheParallelPathReallyForks:
    """A serial fallback must not be able to pass as a green tick."""

    @needs_a_pool
    @worker_cannot_see_a_patch
    def test_the_body_runs_in_other_processes(self, monkeypatch):
        B0, Hz, Hc, parameters = _operands(NSTATES_ARNOLDI)
        monkeypatch.setattr(fieldscan_enlev_module, 'spla', _PidReportingSpla)
        results = parfor(_fieldscan_enlev_algorithm, range(NPOINTS), (B0, Hz, Hc, parameters), serial=False)
        pids = {int(value) for column in results for value in column}
        assert os.getpid() not in pids
        assert len(pids) <= min(poolsize(), NPOINTS)

    def test_gate_false_runs_the_body_here(self, monkeypatch):
        B0, Hz, Hc, parameters = _operands(NSTATES_ARNOLDI)
        monkeypatch.setattr(fieldscan_enlev_module, 'spla', _PidReportingSpla)
        results = parfor(_fieldscan_enlev_algorithm, range(NPOINTS), (B0, Hz, Hc, parameters), serial=True)
        pids = {int(value) for column in results for value in column}
        assert pids == {os.getpid()}


class TestTheBodyDoesNotWriteThrough:
    """Broadcast operands and the item survive the call unchanged, on both paths."""

    # Only the serial=False half needs a pool; the serial=True half, which hands the body the caller's live objects
    # and so can catch a write-through, runs everywhere
    @pytest.mark.parametrize('serial', [True, pytest.param(False, marks=needs_a_pool)])
    @pytest.mark.parametrize('flavour', ['sparse', 'dense'])
    @pytest.mark.parametrize('nstates', [NSTATES_ARNOLDI, NSTATES_DENSE])
    def test_broadcast_operands_are_unchanged(self, nstates, flavour, serial):
        B0, Hz, Hc, parameters = _operands(nstates, flavour)

        # Snapshot everything the body can reach before the call
        b0_before = B0.copy()
        hz_before = _dense(Hz).copy()
        hc_before = _dense(Hc).copy()
        parameters_before = dict(parameters)

        parfor(_fieldscan_enlev_algorithm, range(NPOINTS), (B0, Hz, Hc, parameters), serial=serial)

        # Nothing the caller owns may have moved
        assert np.array_equal(B0, b0_before)
        assert np.array_equal(_dense(Hz), hz_before)
        assert np.array_equal(_dense(Hc), hc_before)
        assert parameters == parameters_before


class TestTheEnergyArrayIsAssembledCorrectly:
    """Spinach writes a column per field point, and fieldscan_enlev must agree."""

    def test_the_columns_match_the_analytic_answer(self):
        """Diagonal Hamiltonians: level i at field B is B*hz[i]+hc[i], exactly.

        Independent of the body's own expression, so it pins the assembly
        orientation rather than restating the body's arithmetic.
        """
        hz = np.array([3.0, -1.0, 0.5, 2.0, -4.0, 1.5])
        hc = np.array([0.25, 1.0, -2.0, 0.75, 3.0, -0.5])
        Hz = sps.csc_matrix(np.diag(hz).astype(complex))
        Hc = sps.csc_matrix(np.diag(hc).astype(complex))
        B0 = mlinspace(0.0, 1.0, NPOINTS)
        parameters = {'nstates': NSTATES_DENSE}

        # The call site of fieldscan_enlev.py, reproduced verbatim
        E_columns = parfor(_fieldscan_enlev_algorithm, range(len(B0)), (B0, Hz, Hc, parameters))
        E = np.zeros((NSTATES_DENSE, len(B0)))
        for n in range(len(B0)):
            E[:, n] = E_columns[n]

        expected = np.zeros((NSTATES_DENSE, NPOINTS))
        for n in range(NPOINTS):
            expected[:, n] = np.sort(B0[n] * hz + hc)
        assert E.shape == (NSTATES_DENSE, NPOINTS)
        assert np.allclose(E, expected, rtol=0.0, atol=1e-13)


# A spin system that carries only what the grumble and the field loop's setup read
FAKE_SPIN_SYSTEM = {'bas': {'formalism': 'zeeman-hilb'}, 'inter': {'magnet': 1.0}}

# The fields and orientation messages of fieldscan_enlev's grumble
FIELDS_MESSAGE = "parameters['fields'] must be a list with two elements in ascending order."
ORIENTATION_MESSAGE = "parameters['orientation'] must be a list with three elements."


def make_parameters(fields: Any = None, orientation: Any = None) -> dict[str, Any]:
    """Parameters that every clause of the .m's grumble accepts."""

    # The defaults are lists, which is what the grumble takes for a row
    fields = [0.0, 1.0] if fields is None else fields
    orientation = [0.0, 0.0, 0.0] if orientation is None else orientation
    return {'fields': fields, 'npoints': 3, 'orientation': orientation, 'nstates': 2}


@pytest.fixture
def recorded_setup(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Replace the Hamiltonian builds and the field loop, and keep the orientation the builds were handed."""

    orientations: list[Any] = []

    def fake_assume(spin_system: Any, *settings: Any) -> Any:
        return spin_system

    def fake_hamiltonian(spin_system: Any, compute_aniso: bool = False) -> tuple[np.ndarray, list[Any]]:
        return np.eye(2), []

    def fake_orientation(Q: Any, euler_angles: Any) -> np.ndarray:
        orientations.append(np.asarray(euler_angles))
        return np.zeros((2, 2))

    def fake_parfor(body: Any, items: Any, broadcast: Any) -> list[np.ndarray]:
        B0 = broadcast[0]
        return [np.array([B0[n], 2 * B0[n]]) for n in items]

    monkeypatch.setattr(fieldscan_enlev_module, 'assume', fake_assume)
    monkeypatch.setattr(fieldscan_enlev_module, 'hamiltonian', fake_hamiltonian)
    monkeypatch.setattr(fieldscan_enlev_module, 'orientation', fake_orientation)
    monkeypatch.setattr(fieldscan_enlev_module, 'parfor', fake_parfor)
    return orientations


@pytest.mark.parametrize(
    ('fields', 'orientation'),
    [
        pytest.param(np.array([0, 1]), np.array([0, 0, 0]), id='integer arrays'),
        pytest.param(np.array([0.0, 1.0], dtype=np.float32), np.array([0, 0, 0], dtype=np.int8), id='small classes'),
        pytest.param([np.int64(0), np.int64(1)], [np.int64(0)] * 3, id='lists of numpy integers'),
        pytest.param([0, 1.0], [0, 0, 0.0], id='mixed lists'),
    ],
)
def test_integer_and_single_numpy_fields_and_orientation_give_the_float_lists_bytes(
    recorded_setup: list[Any], fields: Any, orientation: Any
) -> None:
    """`fields=[0 1]` and `orientation=[0 0 0]` are numeric row vectors in MATLAB, whatever their class."""

    reference_energy, reference_fields = fieldscan_enlev_module.fieldscan_enlev(FAKE_SPIN_SYSTEM, make_parameters())
    energy, scanned_fields = fieldscan_enlev_module.fieldscan_enlev(
        FAKE_SPIN_SYSTEM, make_parameters(fields, orientation)
    )
    assert scanned_fields.tobytes() == reference_fields.tobytes()
    assert energy.tobytes() == reference_energy.tobytes()


@pytest.mark.parametrize(
    'fields',
    [
        pytest.param([True, False], id='bool list'),
        pytest.param(np.array([False, True]), id='bool array'),
        pytest.param(np.array([[0.0], [1.0]]), id='column'),
        pytest.param(np.array([0.0, 1.0, 2.0]), id='three elements'),
        pytest.param([1, 1], id='equal'),
        pytest.param(np.array([1, 0]), id='descending integers'),
        pytest.param([0.0, 1.0 + 0j], id='complex'),
        pytest.param(['0', '1'], id='strings'),
    ],
)
def test_fields_that_are_not_a_numeric_real_ascending_row_are_refused(fields: Any) -> None:
    """The `.m` refuses each of these on `isnumeric`, `isreal`, `isrow`, `numel` or the ordering."""

    with pytest.raises(ValueError, match='^' + re.escape(FIELDS_MESSAGE) + '$'):
        fieldscan_enlev_module._grumble(FAKE_SPIN_SYSTEM, make_parameters(fields=fields))


@pytest.mark.parametrize(
    'orientation',
    [
        pytest.param([True, False, False], id='bool list'),
        pytest.param(np.zeros((3, 1)), id='column'),
        pytest.param(np.zeros(2), id='two elements'),
        pytest.param([0.0, 0.0, 1j], id='complex'),
        pytest.param(['a', 'b', 'c'], id='strings'),
    ],
)
def test_an_orientation_that_is_not_a_numeric_real_row_of_three_is_refused(orientation: Any) -> None:
    """The `.m` refuses each of these on `isnumeric`, `isreal`, `isrow` or `numel`."""

    with pytest.raises(ValueError, match='^' + re.escape(ORIENTATION_MESSAGE) + '$'):
        fieldscan_enlev_module._grumble(FAKE_SPIN_SYSTEM, make_parameters(orientation=orientation))


def _electron_system(eigenvalues: list[float]) -> dict[str, Any]:
    """One real electron at one Tesla, for a run with nothing replaced."""

    sys_spec = {'magnet': 1.0, 'isotopes': ['E'], 'output': 'hush'}
    inter = {'zeeman': {'eigs': [eigenvalues], 'euler': [[0.0, 0.0, 0.0]]}}
    return basis(create(sys_spec, inter), {'formalism': 'zeeman-hilb', 'approximation': 'none'})


def test_a_real_scan_from_integer_arrays_gives_the_electrons_zeeman_splitting() -> None:
    """The failing call, with nothing replaced: g mu_B B / (h c) at g=2 is 0.93373 cm^-1 at one Tesla."""

    parameters = {'fields': np.array([0, 1]), 'npoints': 3, 'orientation': np.array([0, 0, 0]), 'nstates': 2}
    energy, fields = fieldscan_enlev_module.fieldscan_enlev(_electron_system([2.0, 2.0, 2.0]), parameters)
    assert fields.tolist() == [0.0, 0.5, 1.0]
    np.testing.assert_allclose(energy[1, :] - energy[0, :], [0.0, 0.46686, 0.93373], rtol=0.0, atol=1e-4)
    np.testing.assert_allclose(energy[1, :] + energy[0, :], np.zeros(3), rtol=0.0, atol=1e-12)


def test_a_real_scan_from_integer_arrays_gives_the_bytes_of_the_float_lists() -> None:
    """The real `orientation` and `mlinspace` read an integer array as they read the equal floats."""

    spin_system = _electron_system([2.0, 2.1, 2.2])
    from_lists = fieldscan_enlev_module.fieldscan_enlev(
        spin_system, {'fields': [1.0, 3.0], 'npoints': 3, 'orientation': [1.0, 2.0, 3.0], 'nstates': 2}
    )
    from_arrays = fieldscan_enlev_module.fieldscan_enlev(
        spin_system, {'fields': np.array([1, 3]), 'npoints': 3, 'orientation': np.array([1, 2, 3]), 'nstates': 2}
    )
    assert from_arrays[0].tobytes() == from_lists[0].tobytes()
    assert from_arrays[1].tobytes() == from_lists[1].tobytes()


def test_the_energy_levels_are_drawn_as_red_curves_against_the_field(recorded_setup: list[Any]) -> None:
    """fieldscan_enlev.m draws E against B0 with 'r-' and labels both axes."""

    # Draw on a non-interactive backend and start from no figures
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.close('all')

    # Run the experiment with the Hamiltonian builds replaced
    energies, fields = fieldscan_enlev_module.fieldscan_enlev(
        {'bas': {'formalism': 'zeeman-hilb'}, 'inter': {'magnet': 1.0}}, make_parameters()
    )

    # One figure with one curve per level, in red, against the field grid
    assert len(plt.get_fignums()) == 1
    energy_axes = plt.gcf().axes[0]
    assert len(energy_axes.lines) == energies.shape[0]
    for line, level in zip(energy_axes.lines, energies):
        assert line.get_color() == 'r'
        assert np.array_equal(line.get_xdata(), fields)
        assert np.array_equal(line.get_ydata(), level)

    # Labels as the .m sets them
    assert energy_axes.get_xlabel() == 'Magnetic field, Tesla'
    assert energy_axes.get_ylabel() == 'Energy, cm$^{-1}$'
    plt.close('all')


def test_the_energy_level_axes_carry_the_grid_the_m_draws(recorded_setup: list[Any]) -> None:
    """kgrid follows the plot in fieldscan_enlev.m, and the curves are solid."""
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.close('all')
    fieldscan_enlev_module.fieldscan_enlev(
        {'bas': {'formalism': 'zeeman-hilb'}, 'inter': {'magnet': 1.0}}, make_parameters()
    )
    energy_axes = plt.gcf().axes[0]
    assert energy_axes.xaxis.get_gridlines()[0].get_visible()
    assert energy_axes.yaxis.get_gridlines()[0].get_visible()
    assert all(line.get_linestyle() == '-' for line in energy_axes.lines)
    plt.close('all')
