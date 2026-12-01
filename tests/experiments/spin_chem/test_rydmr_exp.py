"""Tests for rydmr_exp: parfor equivalence and grumble parity.

Target: src/spintropy/experiments/spin_chem/rydmr_exp.py

Two independent concerns live here.

**Serial-versus-parallel equivalence.** `rydmr_exp.m` carries two
`parfor` loops over the merged rate-field index, one per formalism branch
(Liouville space and Hilbert space). Both are the house `parfor()` motif over
a module-level body, so the same function object runs serially and on the
pool. These tests call each body through `parfor()` twice -- once
`serial=True`, once `serial=False` -- over identical items and broadcast
tuples, and require the two answers to be bit-identical.

The operands are real: a genuine three-spin radical pair built by `create()`
and `basis()`, with the genuine `evolution(...,'total')` and `expmint()` calls
the bodies make. At a Hilbert dimension of eight (Liouville sixty-four) the
whole sweep costs a fraction of a second, so no physics-light stand-in is
needed. That is the stronger check, because it also exercises the *nested*
`parfor` inside `evolution(...,'total')`, which runs on the pool when the
outer loop is serial and serially when the outer loop owns the pool.

Every one of those claims is only worth anything if the parallel path was
actually taken, so each carries `needs_a_pool` from `tests/conftest.py`.
Where `parfor()` cannot reach that path -- `SPINTROPY_SERIAL=1`, a one-core
`taskset` mask, no safe `fork` -- it silently runs the serial path instead,
and an unguarded test would compare the serial path against itself and pass
green. Skipping is the honest outcome there.

**Electron-index validation parity.** rydmr_exp.m's grumble enforces four
conditions on ``parameters.electrons``, besides its realness and two-element
checks:

    any(parameters.electrons<1)                     positivity
    any(mod(parameters.electrons,1)~=0)             integrality
    any(parameters.electrons>...comp.nspins)        upper bound
    cellfun(@(x)x(1),...isotopes(...))~='E'         must be electrons

The electron numbers are 0-based here, so the upper-bound and isotope checks
shift by one. Without these checks, a script that copied MATLAB's 1-based
``[1 2]`` verbatim would build the singlet on spins 1 and 2 -- one electron
and one nucleus -- and return wrong yields with no warning. As in MATLAB, the
grumble runs on every call.

**Relaxation in the Hilbert space branch.**
The `zeeman-hilb` body must use `R`, or a damped radical pair gives the
undamped yield. The `.m` splits the singlet into its unit-state part
`S_unit=(trace(S)/size(S,1))*Id`, which is exempt from damping and whose yield
is integrated analytically, and a traceless part, which `expmint` propagates
under `H+1i*k*Id-2i*R`. Its grumble refuses an `R` that is not a multiple of
the unit matrix in Hilbert space. The identity test below takes `R` from the
kernel's own `relaxation()` with damping in both formalisms and requires the two
branches to agree, which is the equivalence the split relies on. A zero-`R` test
requires the split body to equal the unsplit formula, which is exact there; it
is the only test that pins the analytic term's `(1-exp(-k*t_end))`. A coo `R` is
judged like any other matrix, although scipy's coo_matrix cannot be indexed.

Coverage: PARTIAL -- this pins the two parfor sites, the electron-index
checks and the Hilbert-space relaxation described above. It is not full
coverage of src/spintropy/experiments/spin_chem/rydmr_exp.py.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest
import scipy.sparse as sps
from conftest import needs_a_pool

from spintropy import assume, basis, create, expmint, hamiltonian, hdot, parfor, relaxation, singlet, unit_state
from spintropy.experiments.spin_chem.rydmr_exp import (
    _grumble,
    _rydmr_exp_hilb_algorithm,
    _rydmr_exp_liouv_algorithm,
    rydmr_exp,
)

# Sweep dimensions: N_RATES rates by M_FIELDS fields, i.e. their product parfor items
N_RATES = 3
M_FIELDS = 5


def _worker_pid_algorithm(n):
    """Body that reports which process ran it; proves the pool really forks."""
    return os.getpid()


def _radical_pair(formalism, damp_rate=None):
    """Build a real three-spin radical pair and its lab frame operators.

    The system is the smallest one that exercises both formalism branches:
    two electrons carrying the singlet and one hyperfine-coupled proton, at
    the unit magnet field that rydmr_exp._grumble requires. With a damp_rate,
    R is the kernel's own non-selective damping in the requested formalism.
    """

    sys_spec = {
        'magnet': 1,
        'isotopes': ['E', 'E', '1H'],
        'output': 'hush',
    }
    inter = {
        'zeeman': {'scalar': [2.002, 2.002, 0]},
        'coupling': {'scalar': [[0, 1e6, 5e5], [1e6, 0, 0], [5e5, 0, 0]]},
    }
    if damp_rate is not None:
        inter.update({'relaxation': ['damp'], 'damp_rate': damp_rate, 'equilibrium': 'zero', 'rlx_keep': 'labframe'})

    spin_system = create(sys_spec, inter)
    spin_system = basis(spin_system, {'formalism': formalism, 'approximation': 'none'})

    # The lab frame Hamiltonian and its Zeeman part, exactly as liquid() supplies them
    H, _ = hamiltonian(assume(spin_system, 'labframe'))
    Z, _ = hamiltonian(assume(spin_system, 'labframe', 'zeeman'))

    # No chemical kinetics: exponential recombination is built in
    dim = H.shape[0]
    R = sps.csc_matrix((dim, dim)) if damp_rate is None else sps.csc_matrix(relaxation(spin_system))
    K = sps.csc_matrix((dim, dim))

    return spin_system, H, Z, R, K


def _parameters(Z):
    """The parameters dictionary the liquid() context would hand to rydmr_exp."""
    return {
        'fields': np.linspace(0.0, 1e-3, M_FIELDS),
        'rates': np.array([1.0e6, 2.0e6, 4.0e6]),
        'electrons': [0, 1],
        'spins': ['E'],
        'needs': ['zeeman_op'],
        'hzeeman': Z,
    }


def _liouv_case():
    """Assemble the item list and broadcast tuple of the Liouville space loop."""

    spin_system, H, Z, R, K = _radical_pair('sphten-liouv')
    parameters = _parameters(Z)

    # Isolate the Zeeman operator and localise the sweeps
    H = H - Z
    rates = np.asarray(parameters['rates']).ravel()
    fields = np.asarray(parameters['fields']).ravel()
    N = len(rates)

    # Compose the Liouvillian and normalise the singlet
    L = H + 1j * R + 1j * K
    S = singlet(spin_system, 0, 1)
    S = S / np.linalg.norm(S.toarray().ravel(), 2)

    return list(range(N * M_FIELDS)), (rates, fields, N, spin_system, L, Z, S)


def _hilb_case():
    """Assemble the item list and broadcast tuple of the Hilbert space loop."""

    spin_system, H, Z, R, K = _radical_pair('zeeman-hilb')
    parameters = _parameters(Z)

    # Isolate the Zeeman operator and localise the sweeps
    H = H - Z
    rates = np.asarray(parameters['rates']).ravel()
    fields = np.asarray(parameters['fields']).ravel()
    N = len(rates)

    # Normalise the singlet, get the unit operator and the singlet's unit part
    S = singlet(spin_system, 0, 1)
    S = S / np.linalg.norm(S.toarray(), 'fro')
    Id = unit_state(spin_system)
    S_unit = (S.trace() / S.shape[0]) * Id

    return list(range(N * M_FIELDS)), (rates, fields, N, spin_system, H, R, Z, S, S_unit, Id)


def _freeze(obj):
    """Recursively snapshot an operand so a write-through can be detected."""
    if sps.issparse(obj):
        return ('sparse', obj.shape, obj.toarray().copy())
    if isinstance(obj, np.ndarray):
        if obj.dtype == object:
            return ('other', repr(obj))
        return ('array', obj.copy())
    if isinstance(obj, dict):
        return ('dict', {key: _freeze(value) for key, value in obj.items()})
    if isinstance(obj, (list, tuple)):
        return ('seq', type(obj).__name__, [_freeze(item) for item in obj])
    return ('other', repr(obj))


def _same(before, after):
    """Compare two snapshots produced by _freeze."""
    if before[0] != after[0]:
        return False
    if before[0] == 'sparse':
        return before[1] == after[1] and np.array_equal(before[2], after[2])
    if before[0] == 'array':
        return np.array_equal(before[1], after[1])
    if before[0] == 'dict':
        return set(before[1]) == set(after[1]) and all(_same(before[1][k], after[1][k]) for k in before[1])
    if before[0] == 'seq':
        return (
            before[1] == after[1]
            and len(before[2]) == len(after[2])
            and all(_same(x, y) for x, y in zip(before[2], after[2]))
        )
    return before[1] == after[1]


def _assert_unchanged(broadcast, frozen):
    """Assert that no body wrote through into a caller-owned operand."""
    assert len(broadcast) == len(frozen)
    for position, (entry, before) in enumerate(zip(broadcast, frozen)):
        assert _same(before, _freeze(entry)), f'broadcast entry {position} was mutated'


class TestParforEquivalence:
    """The two paths through parfor() must produce identical numbers."""

    @needs_a_pool
    def test_pool_really_forks(self):
        """Guard: every equivalence test below is vacuous on a silent serial fallback.

        Asserts only that the body ran somewhere other than here. How many distinct
        workers picked up sixteen trivial items is the executor's scheduling decision:
        one fast worker can drain the queue before another starts.
        """
        pids = parfor(_worker_pid_algorithm, range(16), (), serial=False)
        assert os.getpid() not in set(pids)

    @needs_a_pool
    def test_liouv_body_serial_equals_parallel(self):
        """The Liouville space loop: the two paths must agree element by element."""

        items, broadcast = _liouv_case()
        serial = parfor(_rydmr_exp_liouv_algorithm, items, broadcast, serial=True)
        parallel = parfor(_rydmr_exp_liouv_algorithm, items, broadcast, serial=False)

        assert len(serial) == len(parallel) == N_RATES * M_FIELDS
        for value_serial, value_parallel in zip(serial, parallel):
            assert np.isfinite(value_serial)
            assert value_serial == value_parallel

    @needs_a_pool
    def test_hilb_body_serial_equals_parallel(self):
        """The Hilbert space loop: the two paths must agree element by element."""

        items, broadcast = _hilb_case()
        serial = parfor(_rydmr_exp_hilb_algorithm, items, broadcast, serial=True)
        parallel = parfor(_rydmr_exp_hilb_algorithm, items, broadcast, serial=False)

        assert len(serial) == len(parallel) == N_RATES * M_FIELDS
        for value_serial, value_parallel in zip(serial, parallel):
            assert np.isfinite(value_serial)
            assert value_serial == value_parallel

    @needs_a_pool
    def test_liouv_body_matches_hand_rolled_loop(self):
        """The parfor result must equal a plain comprehension over the same body."""

        items, broadcast = _liouv_case()
        expected = [_rydmr_exp_liouv_algorithm(nm, *broadcast) for nm in items]
        assert parfor(_rydmr_exp_liouv_algorithm, items, broadcast, serial=False) == expected

    @needs_a_pool
    def test_hilb_body_matches_hand_rolled_loop(self):
        """The parfor result must equal a plain comprehension over the same body."""

        items, broadcast = _hilb_case()
        expected = [_rydmr_exp_hilb_algorithm(nm, *broadcast) for nm in items]
        assert parfor(_rydmr_exp_hilb_algorithm, items, broadcast, serial=False) == expected

    @pytest.mark.parametrize('serial', [True, pytest.param(False, marks=needs_a_pool)])
    def test_liouv_body_does_not_write_through(self, serial):
        """No broadcast entry, spin_system included, may be mutated on either path.

        Only the serial=False case is guarded. Without a pool it degrades into a
        second run of the serial=True case and claims a path it never took; the
        serial=True case is the one that can actually catch a write-through, so
        it must keep running where no pool is reachable.
        """

        items, broadcast = _liouv_case()
        frozen = [_freeze(entry) for entry in broadcast]
        parfor(_rydmr_exp_liouv_algorithm, items, broadcast, serial=serial)
        _assert_unchanged(broadcast, frozen)

    @pytest.mark.parametrize('serial', [True, pytest.param(False, marks=needs_a_pool)])
    def test_hilb_body_does_not_write_through(self, serial):
        """No broadcast entry, spin_system included, may be mutated on either path.

        Only the serial=False case is guarded, for the reason given on the
        Liouville-space twin above.
        """

        items, broadcast = _hilb_case()
        frozen = [_freeze(entry) for entry in broadcast]
        parfor(_rydmr_exp_hilb_algorithm, items, broadcast, serial=serial)
        _assert_unchanged(broadcast, frozen)

    def test_an_empty_sweep_produces_no_items(self):
        """numel(rates)*numel(fields)==0 leaves nothing to do: parfor returns [].

        Deliberately unguarded: parfor() takes n_workers = min(poolsize(),
        len(items)) and needs n_workers > 1, so an empty item list is serial on
        every machine and the assertion is path-independent.
        """

        _, broadcast = _liouv_case()
        assert parfor(_rydmr_exp_liouv_algorithm, [], broadcast, serial=False) == []

    @pytest.mark.parametrize(
        'formalism, case, body',
        [
            ('sphten-liouv', _liouv_case, _rydmr_exp_liouv_algorithm),
            ('zeeman-hilb', _hilb_case, _rydmr_exp_hilb_algorithm),
        ],
    )
    def test_end_to_end_column_major_assembly(self, formalism, case, body):
        """answer[n, m] must be real(body(m*N + n)): ind2sub and order='F' must pair up."""

        spin_system, H, Z, R, K = _radical_pair(formalism)
        parameters = _parameters(Z)
        answer = rydmr_exp(spin_system, parameters, H, R, K)

        assert answer.shape == (N_RATES, M_FIELDS)
        assert np.all(np.isfinite(answer))

        _, broadcast = case()
        for m in range(M_FIELDS):
            for n in range(N_RATES):
                assert answer[n, m] == np.real(body(m * N_RATES + n, *broadcast))

    def test_the_two_formalisms_agree_on_the_physics(self):
        """A sanity check on the operands: both branches compute the same yields."""

        spin_system_l, H_l, Z_l, R_l, K_l = _radical_pair('sphten-liouv')
        liouv = rydmr_exp(spin_system_l, _parameters(Z_l), H_l, R_l, K_l)

        spin_system_h, H_h, Z_h, R_h, K_h = _radical_pair('zeeman-hilb')
        hilb = rydmr_exp(spin_system_h, _parameters(Z_h), H_h, R_h, K_h)

        assert np.allclose(liouv, hilb, rtol=1e-3, atol=1e-4)


class TestHilbertSpaceRelaxation:
    """The zeeman-hilb branch applies R, and exempts the unit state as Liouville space does."""

    DAMP_RATE = 1.0e6

    def _yields(self, formalism, damp_rate):
        spin_system, H, Z, R, K = _radical_pair(formalism, damp_rate)
        return rydmr_exp(spin_system, _parameters(Z), H, R, K)

    def test_hilbert_damping_matches_liouville_damping(self):
        """relaxation() builds -(k/2)*1 in Hilbert space and -k*(1-UU') in Liouville space.

        The tolerance is the one the undamped comparison above uses, and it is
        set by the Hilbert branch's t_end = 10/k truncation, exp(-10).
        """

        liouv = self._yields('sphten-liouv', self.DAMP_RATE)
        hilb = self._yields('zeeman-hilb', self.DAMP_RATE)
        assert np.allclose(liouv, hilb, rtol=1e-3, atol=1e-4)

    def test_hilbert_damping_is_applied(self):
        """Damping is applied in Hilbert space: the damped yield differs from the undamped one."""

        damped = self._yields('zeeman-hilb', self.DAMP_RATE)
        undamped = self._yields('zeeman-hilb', None)
        assert np.max(np.abs(damped - undamped)) > 1e-2

    def test_at_zero_r_the_split_equals_the_unsplit_formula(self):
        """At R = 0 the split is exact: expmint is linear in B, and exp(-k*t) factors out of the unit part.

        So item by item the body must equal the unsplit formula
        hdot(S,expmint(spin_system,H_curr,S*k,H_curr+1i*k*Id,t_end)). This is
        the only test that pins the analytic term's (1-exp(-k*t_end)): with 1 in
        its place the unit part is integrated to infinity, which moves the damped
        Hilbert yield toward the Liouville one, so the identity test above cannot
        see it. Measured: the two formulas differ by at most 8.5e-11 relative,
        the mutant by at least 1.2e-5, and rtol=1e-8 sits between them.
        """

        items, broadcast = _hilb_case()
        rates, fields, N, spin_system, H, R, Z, S, S_unit, Id = broadcast
        assert R.count_nonzero() == 0

        unsplit = []
        for nm in items:
            # The unsplit body, without R
            n = nm % N
            m = nm // N
            H_curr = H + fields[m] * Z
            H_curr = (H_curr + H_curr.conj().T) / 2
            t_end = 10.0 / rates[n]
            unsplit.append(hdot(S, expmint(spin_system, H_curr, S * rates[n], H_curr + 1j * rates[n] * Id, t_end)))

        split = [_rydmr_exp_hilb_algorithm(nm, *broadcast) for nm in items]
        np.testing.assert_allclose(split, unsplit, rtol=1e-8, atol=0)


class TestSweepArraysAreReadColumnMajor:
    """fields(m) reads a matrix column by column, and the grumble refuses a matrix of rates.

    Measured in MATLAB R2025b, by rydmr_exp.m in
    zeeman-hilb on the radical pair of _radical_pair(), with zero R and K:

        rates [1e6 2e6], fields [0 2e-4; 1e-4 3e-4]     a 2-by-4 answer, the values below
        rates [1e6 2e6], fields [0 1e-4 2e-4 3e-4]      the same values, to every digit
        rates [1e6 3e6; 2e6 4e6], fields [0 1e-4]       refused by the grumble's ||
        rates [1e6; 2e6], fields [0 1e-4]               accepted, a 2-by-2 answer
    """

    # answer(:) for rates [1e6 2e6] and the fields in ascending order
    # fmt: off
    MATLAB_ANSWER = [0.87600735472747471, 0.87904331267204094, 0.88468169368616412, 0.88856613210915714,
                     0.95979347367203305, 0.96035615901968652, 0.96657922920099071, 0.96709895066990859]
    # fmt: on

    def _sweep(self, rates, fields):
        spin_system, H, Z, R, K = _radical_pair('zeeman-hilb')
        parameters = _parameters(Z)
        parameters['rates'] = rates
        parameters['fields'] = fields
        return rydmr_exp(spin_system, parameters, H, R, K)

    def test_a_matrix_of_fields_is_read_column_by_column(self):
        """The columns of the answer follow fields(1), fields(2), ... of the matrix, column-major."""
        answer = self._sweep(np.array([1e6, 2e6]), np.array([[0.0, 2e-4], [1e-4, 3e-4]]))
        assert answer.shape == (2, 4)
        np.testing.assert_allclose(answer.ravel(order='F'), self.MATLAB_ANSWER, rtol=1e-9, atol=0)

    def test_a_matrix_of_rates_is_refused(self):
        """any(rates<=0) is not a scalar for a matrix, so the .m's || raises before any loop."""
        with pytest.raises(ValueError, match=r"parameters\['rates'\] must be a vector"):
            self._sweep(np.array([[1e6, 3e6], [2e6, 4e6]]), np.array([0.0, 1e-4]))

    @pytest.mark.parametrize('formalism', ['zeeman-hilb', 'sphten-liouv'])
    def test_a_matrix_of_fields_equals_its_own_columns_laid_end_to_end(self, formalism):
        """A matrix sweep and the vector A(:) of the same matrix are one sweep, in either formalism's loop."""
        fields_matrix = np.array([[0.0, 8e-4], [2e-4, 1e-3], [5e-4, 3e-4]])
        spin_system, H, Z, R, K = _radical_pair(formalism)
        parameters = _parameters(Z)
        parameters['rates'] = np.array([1e6, 3e6])

        parameters['fields'] = fields_matrix
        from_matrix = rydmr_exp(spin_system, parameters, H, R, K)
        parameters['fields'] = np.array([0.0, 2e-4, 5e-4, 8e-4, 1e-3, 3e-4])
        from_vector = rydmr_exp(spin_system, parameters, H, R, K)
        np.testing.assert_allclose(from_matrix, from_vector, rtol=1e-10, atol=0)

    @pytest.mark.parametrize('rates', [[[1e6], [2e6]], [[1e6, 2e6]], [1e6, 2e6]], ids=['column', 'row', 'flat'])
    def test_a_vector_of_rates_is_accepted_in_any_orientation(self, rates):
        """any() of a row or of a column is a scalar, so the .m takes both."""
        answer = self._sweep(np.array(rates), np.array([0.0, 1e-4]))
        np.testing.assert_allclose(answer.ravel(order='F'), self.MATLAB_ANSWER[:4], rtol=1e-9, atol=0)


def _stub_system(isotopes=('E', 'E', '1H'), formalism='sphten-liouv', magnet=1):
    """Minimal spin_system carrying only what _grumble reads."""
    return {
        'bas': {'formalism': formalism},
        'inter': {'magnet': magnet},
        'comp': {'nspins': len(isotopes), 'isotopes': list(isotopes)},
    }


def _stub_parameters(**overrides):
    parameters = {
        'needs': ['zeeman_op'],
        'fields': np.linspace(0.0, 1e-3, 8),
        'rates': np.array([1e6]),
        'electrons': [0, 1],
    }
    parameters.update(overrides)
    return parameters


def _mats(dim=4):
    m = np.zeros((dim, dim))
    return m, m.copy(), m.copy()


def _check(spin_system, parameters):
    H, R, K = _mats()
    _grumble(spin_system, parameters, H, R, K)


def test_valid_electrons_are_accepted():
    """The seven shipped singlet_yield examples all use [0, 1]."""
    _check(_stub_system(), _stub_parameters())


class TestDroppedMatlabChecks:
    """Each of the four conditions MATLAB enforces must fire."""

    def test_negative_index_rejected(self):
        with pytest.raises(ValueError, match='two positive integers'):
            _check(_stub_system(), _stub_parameters(electrons=[-1, 1]))

    def test_non_integer_index_rejected(self):
        with pytest.raises(ValueError, match='two positive integers'):
            _check(_stub_system(), _stub_parameters(electrons=[0.5, 1]))

    def test_index_beyond_the_spin_count_rejected(self):
        with pytest.raises(ValueError, match='greater than the number of spins in the system.'):
            _check(_stub_system(), _stub_parameters(electrons=[0, 3]))

    def test_nucleus_masquerading_as_an_electron_rejected(self):
        """The 1-based-index transplant: [1, 2] on a 3-spin system picks up
        the proton at index 2 and must be refused, not silently simulated."""
        with pytest.raises(ValueError, match='is not an electron.'):
            _check(_stub_system(), _stub_parameters(electrons=[1, 2]))


class TestPreExistingChecksStillHold:
    """The missing-field and element-count checks hold."""

    def test_missing_field(self):
        parameters = _stub_parameters()
        del parameters['electrons']
        with pytest.raises(ValueError, match='electrons must be identified'):
            _check(_stub_system(), parameters)

    def test_wrong_element_count(self):
        with pytest.raises(ValueError, match='two positive integers'):
            _check(_stub_system(), _stub_parameters(electrons=[0]))


def test_non_numeric_gives_a_value_error_not_a_type_error():
    """MATLAB's || short-circuits on ~isnumeric before reaching mod().

    Without the leading numeric-dtype term, np.mod on a string array raises
    TypeError instead of the MATLAB ValueError.
    """
    with pytest.raises(ValueError, match='two positive integers'):
        _check(_stub_system(), _stub_parameters(electrons=['a', 'b']))


# --------------------------------------------------------------------------
# In Hilbert space R must be a multiple of the unit matrix
# --------------------------------------------------------------------------

R_MESSAGE = r'^in Hilbert space, R must be a multiple of the unit matrix\.$'


def _grumble_with(formalism, R, dim=4, magnet=1):
    """Call _grumble with zero H and K of size dim and the given R."""
    H = np.zeros((dim, dim))
    _grumble(_stub_system(formalism=formalism, magnet=magnet), _stub_parameters(), H, R, H.copy())


class TestHilbertSpaceRelaxationMatrixGrumble:
    """nnz(R-R(1,1)*speye(size(R)))>0 is an exact test, gated on zeeman-hilb."""

    @pytest.mark.parametrize(
        'R',
        [-0.5 * np.eye(4), sps.csc_matrix(-0.5 * np.eye(4)), sps.csc_matrix((4, 4)), np.zeros((4, 4))],
        ids=['dense-scalar', 'sparse-scalar', 'sparse-zero', 'dense-zero'],
    )
    def test_a_multiple_of_the_unit_matrix_is_accepted(self, R):
        _grumble_with('zeeman-hilb', R)

    @pytest.mark.parametrize('R, refused', [(-0.5 * np.eye(4), False), (np.diag([1.0, 2.0, 1.0, 1.0]), True)])
    def test_a_coo_r_is_judged_like_any_other_matrix(self, R, refused):
        """R(1,1) reads any MATLAB matrix; scipy's coo_matrix is not subscriptable."""

        if refused:
            with pytest.raises(ValueError, match=R_MESSAGE):
                _grumble_with('zeeman-hilb', sps.coo_matrix(R))
        else:
            _grumble_with('zeeman-hilb', sps.coo_matrix(R))

    @pytest.mark.parametrize('formalism', ['sphten-liouv', 'zeeman-liouv'])
    def test_a_non_scalar_r_is_accepted_in_liouville_space(self, formalism):
        """The clause is gated on zeeman-hilb alone.

        Both Liouville formalisms take the same arm of the body, and a Liouville
        space R such as the damping -k*(1-UU') is never a multiple of the unit
        matrix. A gate that also caught zeeman-liouv would refuse every relaxed
        zeeman-liouv call.
        """
        _grumble_with(formalism, np.diag([1.0, 2.0, 1.0, 1.0]))

    def test_empty_operators_in_liouville_space_never_read_r_1_1(self):
        """&& short-circuits, so R(1,1) of an empty R is only read in zeeman-hilb."""
        empty = np.zeros((0, 0))
        _grumble(_stub_system(), _stub_parameters(), empty, empty, empty)

    @pytest.mark.parametrize(
        'R',
        [
            np.diag([1.0, 2.0, 1.0, 1.0]),
            np.eye(4) + np.eye(4, k=1) * 1e-3,
            np.diag([1.0, 1.0 + 2.0**-52, 1.0, 1.0]),
            sps.csc_matrix(np.diag([1.0, 2.0, 1.0, 1.0])),
        ],
        ids=['diagonal', 'off-diagonal', 'one-ulp', 'sparse-diagonal'],
    )
    def test_anything_else_is_refused_in_hilbert_space(self, R):
        """nnz is exact: one ulp on the diagonal is a different matrix."""
        with pytest.raises(ValueError, match=R_MESSAGE):
            _grumble_with('zeeman-hilb', R)

    def test_the_clause_comes_before_the_magnet_check(self):
        """The Hilbert-space R clause precedes the unit-magnet check."""
        with pytest.raises(ValueError, match=R_MESSAGE):
            _grumble_with('zeeman-hilb', np.diag([1.0, 2.0, 1.0, 1.0]), magnet=2)

    @pytest.mark.parametrize('position', [0, 1, 2], ids=['H', 'R', 'K'])
    def test_what_is_not_a_matrix_meets_the_first_message_of_the_m(self, position):
        """MATLAB R2025b answers rydmr_exp(struct(),struct(),'not a matrix',1,1) with this message."""
        operators = [np.eye(4), np.eye(4), np.eye(4)]
        operators[position] = 'not a matrix'
        with pytest.raises(ValueError, match=r'^H, R and K arguments must be matrices\.$'):
            _grumble(_stub_system(formalism='sphten-liouv'), _stub_parameters(), *operators)

    def test_the_header_carries_the_two_statements_of_the_m(self):
        """H is the zero-field Hamiltonian, and rp_rates is not to be combined with this function."""
        header = ' '.join(sys.modules[rydmr_exp.__module__].__doc__.split())
        assert 'Hamiltonian commutation superoperator in zero external field' in header
        assert "do not combine with inter['chem']['rp_rates'] parameter" in header

    def test_the_clause_comes_after_the_dimension_check(self):
        """The dimension check precedes the Hilbert-space R clause.

        A non-scalar mismatched R gets the dimension message.
        """
        H = np.zeros((4, 4))
        with pytest.raises(ValueError, match=r'^H, R and K matrices must have the same dimension\.$'):
            _grumble(_stub_system(formalism='zeeman-hilb'), _stub_parameters(), H, np.diag([1.0, 2.0, 3.0]), H.copy())
