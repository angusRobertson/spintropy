"""Serial-vs-parallel equivalence for the relaxan rate loop.

Target: src/spintropy/experiments/relaxan.py

Spinach's rate loop is a bare `parfor n=1:spin_system.comp.nspins`. relaxan runs
it through the house `parfor()` motif with one module-level body,
`_relaxan_algorithm`, and that body is what these tests exercise directly --
`relaxan()` itself needs a relaxation superoperator, which costs minutes on any
system large enough to be interesting.

The claims pinned here:

- **The two paths give bit-identical answers.** The same body object runs
  serially and on the pool, so anything else would mean the motif has leaked
  state. Asserted with `==` on floats, not `approx`: the two paths do the same
  arithmetic in the same order, so exact equality is the honest bar.
- **The 1x1 quadratic forms reduce to scalars on every matrix flavour.**
  The R1 and R2 expressions each divide two 1x1 products. The body indexes
  `[0, 0]`, and these tests run it with `R` both dense and sparse and require
  the two to agree exactly.
- **The body writes through to nothing.** `spin_system` and `R` ride the
  broadcast tuple. The serial path hands the body the live objects, so a
  write-through would be invisible on the parallel path and destructive on the
  serial one -- the exact class of bug the motif abolishes.
- **The parallel path really forks, and really runs this module's code.** A
  stand-in for `state` -- the one module attribute the body calls -- reports
  whether it is running in the client or in a worker, so a silent serial
  fallback cannot pass as a green tick.
- **The returned tuple is ordered (r1, r2, t1, t2).** The call site splits the
  result list by position, so a transposed tuple would silently swap rates for
  times. Pinned against the reciprocal identity, which the body's own
  expression does not restate.

There is no reduction variable at this site -- the R1 and R2 expressions write
sliced outputs, not accumulators -- so the reduction and `initial` assertions do
not apply.

Coverage: the `parfor` loop and its scalar reduction, and the printed table,
row for row against the table `relaxan.m` printed in MATLAB for a two-spin
`t1_t2` system. `relaxan()`'s `_grumble` is unverified here; the corpus example
`relaxation_theory/t1t2_strychnine.py` is what would exercise it.
"""

from __future__ import annotations

import io
import os

import numpy as np
import pytest
import scipy.sparse as sps
from conftest import needs_a_pool, worker_cannot_see_a_patch

from spintropy import parfor
from spintropy.experiments import relaxan as relaxan_module
from spintropy.experiments.relaxan import _relaxan_algorithm

# Smallest operand set that still exercises the loop: four spins in an
# eight-dimensional state space, two basis directions per state vector
NSPINS = 4
DIM = 2 * NSPINS

# Diagonal markers the fork-detection stand-in reads back through R
CLIENT_MARK = 3.0
WORKER_MARK = 7.0


def _operands(flavour: str) -> tuple:
    """Build (spin_system, R) with the relaxation superoperator in one flavour.

    'dense'  R as a numpy array, which is what relaxation() returns once
             clean_up() decides the matrix is not worth storing sparsely
    'sparse' R as a scipy CSC matrix, which is what it returns otherwise
    """
    rng = np.random.default_rng(20260728)

    # A negative definite Hermitian R keeps the rates positive, as a real
    # dissipator does, without importing any physics into the test
    seed_matrix = rng.standard_normal((DIM, DIM)) + 1j * rng.standard_normal((DIM, DIM))
    R = -(seed_matrix @ seed_matrix.conj().T) - np.eye(DIM)

    # Storage flavours differ only in container type, never in value
    if flavour == 'sparse':
        R = sps.csc_matrix(R)
    elif flavour != 'dense':
        raise ValueError(f'unknown operand flavour: {flavour!r}')

    spin_system = {'dim': DIM, 'nspins': NSPINS, 'client_pid': os.getpid()}
    return spin_system, R


def _fake_state(spin_system, states, spins, method):
    """Physics-light stand-in for state(): one deterministic sparse column per spin.

    Module-level, and installed on the module before the fork, so the workers
    inherit the patched module dictionary along with the address space.
    """
    n = spins[0]
    weight = (n + 1) * ((1.0 + 2.0j) if states[0] == 'L+' else (0.5 - 1.5j))
    return sps.csc_matrix(([1.0 + 0.0j, weight], ([n, NSPINS + n], [0, 0])), shape=(spin_system['dim'], 1))


def _fork_detecting_state(spin_system, states, spins, method):
    """Stand-in for state() that reports which process ran the body.

    Returns the first basis direction in the client and the second in a
    worker; with the marker superoperator below, the rate the body computes is
    then CLIENT_MARK or WORKER_MARK exactly.
    """
    row = 0 if os.getpid() == spin_system['client_pid'] else 1
    return sps.csc_matrix(([1.0 + 0.0j], ([row], [0])), shape=(spin_system['dim'], 1))


def _marker_operands() -> tuple:
    """Build (spin_system, R) whose rates read back as CLIENT_MARK / WORKER_MARK."""
    diagonal = np.zeros(DIM)
    diagonal[0] = -CLIENT_MARK
    diagonal[1] = -WORKER_MARK
    spin_system = {'dim': DIM, 'nspins': NSPINS, 'client_pid': os.getpid()}
    return spin_system, np.diag(diagonal).astype(complex)


def _dense(obj) -> np.ndarray:
    """Snapshot any operand flavour as a dense array, for before/after diffing."""
    return obj.toarray() if hasattr(obj, 'toarray') else np.asarray(obj)


class TestTheTwoPathsAgree:
    """The same body object, run either way, gives the same answer."""

    @worker_cannot_see_a_patch
    @needs_a_pool
    @pytest.mark.parametrize('flavour', ['dense', 'sparse'])
    def test_serial_and_parallel_results_are_identical(self, flavour, monkeypatch):
        monkeypatch.setattr(relaxan_module, 'state', _fake_state)
        spin_system, R = _operands(flavour)
        serial = parfor(_relaxan_algorithm, range(NSPINS), (spin_system, R), serial=True)
        concurrent = parfor(_relaxan_algorithm, range(NSPINS), (spin_system, R), serial=False)
        assert len(serial) == len(concurrent) == NSPINS
        for n in range(NSPINS):
            assert len(serial[n]) == 4
            assert serial[n] == concurrent[n]

    def test_every_spin_gives_a_different_answer(self, monkeypatch):
        """Guard the equivalence test above: identical entries would pass it trivially."""
        monkeypatch.setattr(relaxan_module, 'state', _fake_state)
        spin_system, R = _operands('dense')
        results = parfor(_relaxan_algorithm, range(NSPINS), (spin_system, R), serial=True)
        for n in range(1, NSPINS):
            assert results[0] != results[n]

    def test_no_spins_is_not_an_error(self, monkeypatch):
        """A zero-spin system: the .m's degenerate range."""
        monkeypatch.setattr(relaxan_module, 'state', _fake_state)
        spin_system, R = _operands('dense')
        assert parfor(_relaxan_algorithm, range(0), (spin_system, R), serial=False) == []


class TestTheQuadraticFormsReduceToScalars:
    """The R1 and R2 expressions divide two 1x1 products; the body must get a scalar out."""

    def test_dense_and_sparse_superoperators_agree_exactly(self, monkeypatch):
        """Both flavours of R reduce to the same scalars, bit for bit."""
        monkeypatch.setattr(relaxan_module, 'state', _fake_state)
        spin_system, R_dense = _operands('dense')
        _, R_sparse = _operands('sparse')
        dense = parfor(_relaxan_algorithm, range(NSPINS), (spin_system, R_dense), serial=True)
        sparse = parfor(_relaxan_algorithm, range(NSPINS), (spin_system, R_sparse), serial=True)
        assert dense == sparse

    @pytest.mark.parametrize('flavour', ['dense', 'sparse'])
    def test_every_returned_quantity_is_a_finite_real_scalar(self, flavour, monkeypatch):
        monkeypatch.setattr(relaxan_module, 'state', _fake_state)
        spin_system, R = _operands(flavour)
        for rate in parfor(_relaxan_algorithm, range(NSPINS), (spin_system, R), serial=True):
            for value in rate:
                assert np.isscalar(value) or np.ndim(value) == 0
                assert np.isrealobj(np.asarray(value))
                assert np.isfinite(value)

    def test_the_rates_match_a_dense_reference(self, monkeypatch):
        """An independent, fully dense evaluation of the R1 and R2 expressions.

        Compared to round-off rather than exactly: the body keeps the state
        vectors sparse, and a sparse matvec accumulates in a different order
        than a dense one, which moves the last couple of bits. That is
        floating-point associativity, not a divergence -- the serial and
        parallel paths still agree bit for bit with each other, which is what
        `TestTheTwoPathsAgree` asserts.
        """
        monkeypatch.setattr(relaxan_module, 'state', _fake_state)
        spin_system, R = _operands('dense')
        results = parfor(_relaxan_algorithm, range(NSPINS), (spin_system, R), serial=True)
        for n in range(NSPINS):
            Lz = _fake_state(spin_system, ['Lz'], [n], 'cheap').toarray()
            Lp = _fake_state(spin_system, ['L+'], [n], 'cheap').toarray()
            r1 = -np.real((Lz.conj().T @ R @ Lz) / (Lz.conj().T @ Lz)).item()
            r2 = -np.real((Lp.conj().T @ R @ Lp) / (Lp.conj().T @ Lp)).item()
            assert results[n][0] == pytest.approx(r1, rel=1e-13, abs=0.0)
            assert results[n][1] == pytest.approx(r2, rel=1e-13, abs=0.0)

    def test_a_negative_definite_superoperator_gives_positive_rates(self, monkeypatch):
        """Sanity on the sign convention of the R1 and R2 expressions: R1, R2 > 0 for a dissipator."""
        monkeypatch.setattr(relaxan_module, 'state', _fake_state)
        spin_system, R = _operands('dense')
        for rate in parfor(_relaxan_algorithm, range(NSPINS), (spin_system, R), serial=True):
            assert rate[0] > 0.0
            assert rate[1] > 0.0


class TestTheReturnedTupleIsOrdered:
    """The call site splits by position, so the order is load-bearing."""

    def test_the_times_are_the_reciprocals_of_the_rates(self, monkeypatch):
        monkeypatch.setattr(relaxan_module, 'state', _fake_state)
        spin_system, R = _operands('dense')
        for rate in parfor(_relaxan_algorithm, range(NSPINS), (spin_system, R), serial=True):
            r1, r2, t1, t2 = rate
            assert t1 == 1.0 / r1
            assert t2 == 1.0 / r2

    @worker_cannot_see_a_patch
    def test_the_call_site_split_reproduces_the_body(self, monkeypatch):
        """The four lines of relaxan.py that unpack the parfor() result."""
        monkeypatch.setattr(relaxan_module, 'state', _fake_state)
        spin_system, R = _operands('dense')

        # The call site of relaxan.py, reproduced verbatim
        rates = parfor(_relaxan_algorithm, range(NSPINS), (spin_system, R))
        r1 = np.array([rate[0] for rate in rates], dtype=float)
        r2 = np.array([rate[1] for rate in rates], dtype=float)
        t1 = np.array([rate[2] for rate in rates], dtype=float)
        t2 = np.array([rate[3] for rate in rates], dtype=float)

        assert r1.shape == r2.shape == t1.shape == t2.shape == (NSPINS,)
        assert r1.dtype == np.dtype(float)
        for n in range(NSPINS):
            assert (r1[n], r2[n], t1[n], t2[n]) == _relaxan_algorithm(n, spin_system, R)


class TestTheParallelPathReallyForks:
    """A serial fallback must not be able to pass as a green tick."""

    @worker_cannot_see_a_patch
    @needs_a_pool
    def test_the_body_runs_in_other_processes(self, monkeypatch):
        monkeypatch.setattr(relaxan_module, 'state', _fork_detecting_state)
        spin_system, R = _marker_operands()
        results = parfor(_relaxan_algorithm, range(NSPINS), (spin_system, R), serial=False)
        assert {rate[0] for rate in results} == {WORKER_MARK}

    def test_gate_false_runs_the_body_here(self, monkeypatch):
        monkeypatch.setattr(relaxan_module, 'state', _fork_detecting_state)
        spin_system, R = _marker_operands()
        results = parfor(_relaxan_algorithm, range(NSPINS), (spin_system, R), serial=True)
        assert {rate[0] for rate in results} == {CLIENT_MARK}


class TestTheBodyDoesNotWriteThrough:
    """Broadcast operands and the item survive the call unchanged, on both paths."""

    # Only the serial path can corrupt a caller's object, since each worker gets a pickled copy; serial=False is a
    # real second path only where a pool is reachable, and without the guard it would silently repeat serial=True
    @pytest.mark.parametrize('serial', [True, pytest.param(False, marks=[needs_a_pool, worker_cannot_see_a_patch])])
    @pytest.mark.parametrize('flavour', ['dense', 'sparse'])
    def test_broadcast_operands_are_unchanged(self, flavour, serial, monkeypatch):
        monkeypatch.setattr(relaxan_module, 'state', _fake_state)
        spin_system, R = _operands(flavour)

        # Snapshot everything the body can reach before the call
        spin_system_before = dict(spin_system)
        R_before = _dense(R).copy()

        parfor(_relaxan_algorithm, range(NSPINS), (spin_system, R), serial=serial)

        # Nothing the caller owns may have moved
        assert spin_system == spin_system_before
        assert np.array_equal(_dense(R), R_before)


class TestAgainstTheRealStateFunction:
    """One end-to-end run on a real three-proton system, with no stand-ins.

    relaxan() returns physical rates, and the serial and parallel paths agree
    on them.
    """

    @pytest.fixture(scope='class')
    def three_proton_system(self):
        from spintropy import assume, basis, create

        sys_spec = {
            'magnet': 14.1,
            'isotopes': ['1H', '1H', '1H'],
            'output': 'hush',
            'tols': {'prox_cutoff': 4.0},
        }
        inter_spec = {
            'zeeman': {'scalar': [1.0, 5.0, 3.0]},
            'coupling': {'scalar': [[0, 7.0, 3.0], [0, 0, 5.0], [0, 0, 0]]},
            'coordinates': [[0.0, 0.0, 0.0], [0.0, 0.0, 1.8], [0.0, 1.7, 0.0]],
            'relaxation': ['redfield'],
            'equilibrium': 'zero',
            'rlx_keep': 'kite',
            'tau_c': [5e-9],
        }
        bas_spec = {
            'formalism': 'sphten-liouv',
            'approximation': 'IK-2',
            'connectivity': 'scalar_couplings',
            'prox_level': 3,
        }
        return assume(basis(create(sys_spec, inter_spec), bas_spec), 'nmr')

    def test_relaxan_returns_physical_rates(self, three_proton_system):
        r1, r2, t1, t2, R = relaxan_module.relaxan(three_proton_system)
        assert r1.shape == r2.shape == t1.shape == t2.shape == (3,)
        assert np.all(np.isfinite(r1)) and np.all(np.isfinite(r2))
        assert np.all(r1 > 0.0) and np.all(r2 > 0.0)

        # Transverse relaxation is the faster process for a slowly tumbling system
        assert np.all(r2 > r1)
        assert np.array_equal(t1, 1.0 / r1)
        assert np.array_equal(t2, 1.0 / r2)

    @needs_a_pool
    def test_the_two_paths_agree_on_the_real_system(self, three_proton_system, monkeypatch):
        from spintropy import relaxation

        R = relaxation(three_proton_system)
        serial = parfor(_relaxan_algorithm, range(3), (three_proton_system, R), serial=True)
        concurrent = parfor(_relaxan_algorithm, range(3), (three_proton_system, R), serial=False)
        assert serial == concurrent


# report() writes '[' + a 50-character call stack + ' ]  ' before every payload
REPORT_PREFIX = 55

# The table relaxan.m printed in MATLAB R2025b for the system below, trailing blanks included
MATLAB_TABLE = [
    '===============================================================',
    ' Number  Isotope  R1(Hz)      R2(Hz)      T1(s)       T2(s)    ',
    '===============================================================',
    ' 1       1H       1.000e+00   3.000e+00   1.000e+00   3.333e-01   ',
    ' 2       13C      2.000e+00   4.000e+00   5.000e-01   2.500e-01   ',
    '===============================================================',
]


class TestThePrintedTable:
    """relaxan.m's printing loop, against the lines MATLAB printed for the same system."""

    def test_the_rows_carry_matlabs_spin_numbers_and_no_label(self, monkeypatch):
        """`pad(num2str(n),8)` prints MATLAB's 1-based spin number, and an unlabelled spin prints nothing.

        create() stores an absent label as None, where create.m stores [], and
        MATLAB's concatenation of [] adds nothing to the row. The rates are
        exact, so the whole row is compared.
        """
        from spintropy import basis, create

        monkeypatch.setenv('SPINTROPY_SERIAL', '1')
        sys_spec = {'magnet': 14.1, 'isotopes': ['1H', '13C'], 'output': 'hush'}
        inter_spec = {
            'zeeman': {'scalar': [1.0, 2.0]},
            'relaxation': ['t1_t2'],
            'r1_rates': [1.0, 2.0],
            'r2_rates': [3.0, 4.0],
            'equilibrium': 'zero',
            'rlx_keep': 'labframe',
        }
        spin_system = basis(create(sys_spec, inter_spec), {'formalism': 'sphten-liouv', 'approximation': 'none'})
        sink = io.StringIO()
        spin_system['sys']['output'] = sink

        relaxan_module.relaxan(spin_system)

        # The table starts one line above its column header
        payloads = [line[REPORT_PREFIX:] for line in sink.getvalue().splitlines()]
        start = payloads.index(MATLAB_TABLE[1]) - 1
        assert payloads[start : start + len(MATLAB_TABLE)] == MATLAB_TABLE

    def test_a_labelled_table_of_three_isotopes_numbers_each_row_by_its_own_spin(self, monkeypatch):
        """Three labelled spins of three isotopes: each row's number, isotope and label name the same spin.

        The rows are the ones relaxan.m printed in MATLAB R2025b for the same
        system, labels included. The identity under them holds whatever the
        rates: relaxan.m prints num2str(n) beside isotopes{n} and labels{n}, so,
        read from 1, the number names the spin whose isotope and label the row
        carries. A bare 0-based index numbers the rows 0 to 2, and the 1H row 0.
        """
        from spintropy import basis, create

        monkeypatch.setenv('SPINTROPY_SERIAL', '1')
        isotopes = ['1H', '13C', '15N']
        labels = ['Ha', 'Cb', 'Nc']
        sys_spec = {'magnet': 14.1, 'isotopes': isotopes, 'labels': labels, 'output': 'hush'}
        inter_spec = {
            'zeeman': {'scalar': [1.0, 2.0, 3.0]},
            'relaxation': ['t1_t2'],
            'r1_rates': [1.0, 2.0, 4.0],
            'r2_rates': [3.0, 5.0, 8.0],
            'equilibrium': 'zero',
            'rlx_keep': 'labframe',
        }
        spin_system = basis(create(sys_spec, inter_spec), {'formalism': 'sphten-liouv', 'approximation': 'none'})
        sink = io.StringIO()
        spin_system['sys']['output'] = sink

        relaxan_module.relaxan(spin_system)

        # The three rows follow the second rule under the column header
        payloads = [line[REPORT_PREFIX:] for line in sink.getvalue().splitlines()]
        start = payloads.index(MATLAB_TABLE[1]) + 2
        rows = payloads[start : start + 3]

        # As relaxan.m printed them for this system
        assert rows == [
            ' 1       1H       1.000e+00   3.000e+00   1.000e+00   3.333e-01   Ha',
            ' 2       13C      2.000e+00   5.000e+00   5.000e-01   2.000e-01   Cb',
            ' 3       15N      4.000e+00   8.000e+00   2.500e-01   1.250e-01   Nc',
        ]

        # Each row's number, read from 1, names the spin of its isotope and its label
        for position, row in enumerate(rows):
            fields = row.split()
            number = int(fields[0])
            assert number == position + 1
            assert (isotopes[number - 1], labels[number - 1]) == (fields[1], fields[-1])
