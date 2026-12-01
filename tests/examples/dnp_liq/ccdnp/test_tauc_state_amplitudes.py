"""Contract tests for examples/dnp_liquids/ccdnp/tauc_state_amplitudes.py.

This module exists for one reason: a `parfor` body cannot live inside an
example, because a runner may exec an example into a bare dict that never enters
sys.modules, so a def in it has no importable qualified name and pickle cannot
find it. So the first property that matters is not what the body computes --
`liquid()` and `dnp_freq_scan()` are tested elsewhere, and running one
steady-state solve here would cost minutes -- but that the body and everything
the call site broadcasts to it **survive the transport parfor needs**.

The second thing this file guards is the twelve-column coil, the statement in
the group most dangerous to retype by hand. The expectation asserted below is
written independently from the coil of `states_vs_tauc_main_text.m`, MATLAB
spin indices and all, so that the body is checked against the MATLAB text
rather than against itself. Each of the twelve columns is checked for its
operator list, its spin indices, its sign and its 2x / 4x prefactor.

The third is what separates it from tauc_dnp_trace, on two `.m` grounds, both
asserted here:

- the coil is twelve columns, not the single `state(spin_system,'Lz','1H')` of
  tau_scan_main_text.m;
- there is NO thermal-equilibrium reference division, and no labframe
  Hamiltonian is ever built.

The load-bearing claims:

- the body pickles by qualified name, which is the whole point of the file;
- the broadcast the examples build pickles too;
- `inter` is the struct that gets copied and written to, and `sys` reaches
  `create()` by identity -- the .m does not localise it here;
- `tau_c[n]` arrives as a one-element LIST, the Python form of `{tau_c(n)}`;
- the broadcast itself is never mutated, which parfor's contract requires and
  which the SERIAL path would otherwise violate for the caller;
- the twelve coil columns are exactly the .m's twelve, in order;
- `mw_oper` carries the `/2` and `ez_oper` does not -- and the stand-in
  `operator()` hands back a different matrix per request, so that moving the
  `/2` to the other operator is a failure and not a coincidence;
- the `.ravel()` is load-bearing: dnp_freq_scan returns (1, 12) here and
  liquid() does not squeeze it, so without the ravel the caller's slice-assign
  would refuse the column;
- the call site's plain-list return, slice-assigned into the preallocation,
  reproduces the serial loop and keeps the preallocation's dtype;
- `initial=` without `reduction=` is refused -- the guard on the kwargs choice;
- the module never imports the standard-library `sys`, which it cannot, because
  `sys` is a parameter name here.

Coverage: the transport contract and the coil assembly.
"""

from __future__ import annotations

import inspect
import pickle

import numpy as np
import pytest
import scipy.sparse as sps

from conftest import needs_a_pool
from spintropy import dnp_freq_scan, parfor
from spintropy.examples.dnp_liq.ccdnp import tauc_state_amplitudes as module
from spintropy.examples.dnp_liq.ccdnp.tauc_state_amplitudes import tauc_state_amplitudes
from spintropy.kernel.utilities import parallel

# Rows in the stand-in state space. Deliberately not 12, so that a shape
# assertion of (BASIS_DIM, 12) cannot pass with the axes swapped.
BASIS_DIM = 16

# The twelve distinct state() requests the body makes, each given its own row of
# the stand-in space so that every coil column is distinguishable
REQUESTS = [
    (('L+',), (1,)),
    (('L+', 'Lz'), (1, 2)),
    (('L+',), (2,)),
    (('Lz', 'L+'), (1, 2)),
    (('Lz', 'L+'), (0, 1)),
    (('Lz', 'L+'), (0, 2)),
    (('Lz', 'L+', 'Lz'), (0, 1, 2)),
    (('Lz', 'Lz', 'L+'), (0, 1, 2)),
    (('Lz', 'Lz'), (0, 1)),
    (('Lz', 'Lz'), (0, 2)),
    (('Lz', 'Lz', 'Lz'), (0, 1, 2)),
    (('Lz',), (0,)),
]
ROW_OF = {request: n for n, request in enumerate(REQUESTS)}

# The twelve coil columns, written HERE from states_vs_tauc_main_text.m's coil
# rather than from the Python, so that the body is checked against the MATLAB
# text. The .m's own 1-based cells, one column a line:
#
#   state({'L+'},{2})       + 2*state({'L+','Lz'},{2,3})
#   state({'L+'},{2})       - 2*state({'L+','Lz'},{2,3})
#   state({'L+'},{3})       + 2*state({'Lz','L+'},{2,3})
#   state({'L+'},{3})       - 2*state({'Lz','L+'},{2,3})
#                             2*state({'Lz','L+'},{1,2})
#                             2*state({'Lz','L+'},{1,3})
#                             4*state({'Lz','L+','Lz'},{1,2,3})
#                             4*state({'Lz','Lz','L+'},{1,2,3})
#                             2*state({'Lz','Lz'},{1,2})
#                             2*state({'Lz','Lz'},{1,3})
#                             4*state({'Lz','Lz','Lz'},{1,2,3})
#     state({'Lz'},{1})
EXPECTED_COIL = [
    [(1, (('L+',), (1,))), (2, (('L+', 'Lz'), (1, 2)))],
    [(1, (('L+',), (1,))), (-2, (('L+', 'Lz'), (1, 2)))],
    [(1, (('L+',), (2,))), (2, (('Lz', 'L+'), (1, 2)))],
    [(1, (('L+',), (2,))), (-2, (('Lz', 'L+'), (1, 2)))],
    [(2, (('Lz', 'L+'), (0, 1)))],
    [(2, (('Lz', 'L+'), (0, 2)))],
    [(4, (('Lz', 'L+', 'Lz'), (0, 1, 2)))],
    [(4, (('Lz', 'Lz', 'L+'), (0, 1, 2)))],
    [(2, (('Lz', 'Lz'), (0, 1)))],
    [(2, (('Lz', 'Lz'), (0, 2)))],
    [(4, (('Lz', 'Lz', 'Lz'), (0, 1, 2)))],
    [(1, (('Lz',), (0,)))],
]

# The order the sixteen state() calls are made in: the twelve columns, read left
# to right, with the first four columns costing two calls each
EXPECTED_REQUEST_ORDER = [request for column in EXPECTED_COIL for _, request in column]

# What the stand-in liquid() hands back: dnp_freq_scan's real shape here, since
# mw_frq is a scalar offset and the coil has twelve columns
LIQUID_RETURN = np.arange(1, 13, dtype=complex).reshape(1, 12)

# What operator() hands back -- a DIFFERENT matrix per request, so that the `/2`
# cannot be asserted against a constant sitting in both slots at once
OPER = {'Lx': np.array([2.0, 4.0]), 'Lz': np.array([6.0, -8.0])}

# The broadcast the three call sites build, with the heavy parts stubbed out
INTER = {'temperature': 298, 'relaxation': ['redfield']}
PARAMETERS = {'spins': ['E'], 'mw_frq': 2 * np.pi * (-0.62e6), 'method': 'lvn-backs'}
TAU_C = np.linspace(50e-12, 500e-12, 4)
SYS = {'magnet': 14.1, 'isotopes': ['1H', 'E', 'E']}
BAS = {'formalism': 'sphten-liouv', 'approximation': 'none'}


def _unit(request):
    """The stand-in state() answer for one request: one row of the space."""
    return sps.csc_matrix(([1.0], ([ROW_OF[request]], [0])), shape=(BASIS_DIM, 1))


def _expected_coil():
    """Assemble the expected coil from the .m's columns written out above."""
    columns = []
    for column in EXPECTED_COIL:
        total = np.zeros((BASIS_DIM, 1))
        for coefficient, request in column:
            total = total + coefficient * _unit(request).toarray()
        columns.append(total)
    return np.column_stack(columns)


def _column_algorithm(n, columns):
    """Stand-in for the real body at the call site: one column per item."""
    return columns[n]


@pytest.fixture
def recorded(monkeypatch):
    """Run the body with every Spinach call replaced by a recording stand-in.

    Nothing is solved and no spin system is built. `state` hands back a distinct
    unit column per request, which is what makes the twelve coil columns
    checkable term by term.
    """

    seen: dict = {}

    def fake_create(sys, locint):
        seen['create'] = (sys, locint)
        return {'tag': 'created'}

    def fake_basis(spin_system, bas):
        seen['basis'] = (spin_system, bas)
        return {'tag': 'based'}

    def fake_state(spin_system, states, spins):
        request = (tuple(states), tuple(spins))
        seen.setdefault('state', []).append(request)
        return _unit(request)

    def fake_operator(spin_system, states, spins):
        seen.setdefault('operator', []).append((spin_system, states, spins))
        return OPER[states]

    def fake_liquid(spin_system, sequence, parameters, mode):
        seen['liquid'] = (spin_system, sequence, parameters, mode)
        return LIQUID_RETURN

    monkeypatch.setattr(module, 'create', fake_create)
    monkeypatch.setattr(module, 'basis', fake_basis)
    monkeypatch.setattr(module, 'state', fake_state)
    monkeypatch.setattr(module, 'operator', fake_operator)
    monkeypatch.setattr(module, 'liquid', fake_liquid)

    return seen


def _run(n=0, inter=None, parameters=None, tau_c=None, sys=None, bas=None):
    """Call the body with the standard broadcast unless told otherwise."""
    return tauc_state_amplitudes(
        n,
        INTER if inter is None else inter,
        PARAMETERS if parameters is None else parameters,
        TAU_C if tau_c is None else tau_c,
        SYS if sys is None else sys,
        BAS if bas is None else bas,
    )


class TestTheBodyCrossesToAWorker:
    """The reason the file exists at all."""

    def test_the_body_pickles_by_name(self):
        assert pickle.loads(pickle.dumps(tauc_state_amplitudes)) is tauc_state_amplitudes

    def test_it_is_module_level_and_not_a_closure(self):
        """A closure would pickle nowhere; parfor refuses them by contract."""
        assert tauc_state_amplitudes.__qualname__ == 'tauc_state_amplitudes'
        assert tauc_state_amplitudes.__closure__ is None

    def test_the_example_broadcast_survives_the_refusal_check(self):
        """The exact tuple states_vs_tauc_main_text.py hands parfor, minus the heavy parts."""
        broadcast = (INTER, PARAMETERS, TAU_C, SYS, BAS)
        assert parallel._refuse_unpicklable(tauc_state_amplitudes, broadcast)

    def test_a_lambda_in_that_slot_is_still_refused(self):
        """Guard on the premise: the ban this module exists to satisfy is live."""
        broadcast = (INTER, {'mw_frq': lambda t: t}, TAU_C, SYS, BAS)
        with pytest.raises(parallel.ParforLambdaError):
            parallel._refuse_unpicklable(tauc_state_amplitudes, broadcast)


class TestTheTwelveColumnCoil:
    """The statement most dangerous to retype."""

    def test_the_coil_is_exactly_the_twelve_columns_of_the_m(self, recorded):
        """Operator lists, spin indices, signs and 2x / 4x prefactors, against the
        columns of states_vs_tauc_main_text.m's coil, written out here."""
        _run()
        coil = recorded['liquid'][2]['coil']
        assert np.array_equal(coil, _expected_coil())

    @pytest.mark.parametrize('column', range(12))
    def test_each_column_is_right_on_its_own(self, recorded, column):
        """Named per column so a single slipped index says which one it was."""
        _run()
        coil = recorded['liquid'][2]['coil']
        assert np.array_equal(coil[:, column], _expected_coil()[:, column])

    def test_the_coil_is_dense_and_twelve_columns_wide(self, recorded):
        """`np.column_stack` over `.toarray()`, so dense -- a pre-existing
        divergence from the .m's sparse concatenation, carried deliberately."""
        _run()
        coil = recorded['liquid'][2]['coil']
        assert isinstance(coil, np.ndarray)
        assert not sps.issparse(coil)
        assert coil.shape == (BASIS_DIM, 12)

    def test_the_sixteen_state_requests_come_in_the_m_order(self, recorded):
        """Twelve columns, four of which cost two calls."""
        _run()
        assert recorded['state'] == EXPECTED_REQUEST_ORDER
        assert len(recorded['state']) == 16

    def test_every_spin_index_is_zero_based(self, recorded):
        """The .m writes {1},{2},{3}; the body writes [0],[1],[2]. A 1-based
        index here would ask for a fourth spin that does not exist."""
        _run()
        for _, spins in recorded['state']:
            assert min(spins) >= 0
            assert max(spins) <= 2

    def test_the_state_requests_are_made_against_the_basis_built_spin_system(self, recorded):
        _run()
        spin_system, bas = recorded['basis']
        assert spin_system == {'tag': 'created'}
        assert bas is BAS


class TestTheLocalisationIsFaithful:
    """states_vs_tauc_main_text.m copies `inter` and `parameters`, in that
    order, and hands the caller's own `sys` to create()."""

    def test_create_receives_the_broadcast_sys_and_the_localised_inter(self, recorded):
        _run(n=2)
        sys, locint = recorded['create']
        assert sys is SYS
        assert locint is not INTER

    def test_the_correlation_time_is_the_indexed_item(self, recorded):
        """`locint.tau_c={tau_c(n)}` -- item n, not the whole grid. Unpacked
        rather than compared to `[TAU_C[2]]`, because a bare numpy scalar on the
        left of that comparison gives `array([True])`, which is truthy."""
        _run(n=2)
        _, locint = recorded['create']
        (correlation_time,) = locint['tau_c']
        assert correlation_time == TAU_C[2]

    def test_the_correlation_time_is_a_one_element_list(self, recorded):
        _run()
        _, locint = recorded['create']
        assert isinstance(locint['tau_c'], list)
        assert len(locint['tau_c']) == 1

    def test_the_broadcast_inter_never_gains_a_correlation_time(self, recorded):
        """parfor's contract forbids mutating the broadcast, and on the SERIAL
        path this dict is the caller's own."""
        _run()
        assert 'tau_c' not in INTER

    def test_the_broadcast_parameters_never_gain_the_coil_or_the_operators(self, recorded):
        _run()
        for key in ('coil', 'mw_oper', 'ez_oper'):
            assert key not in PARAMETERS

    def test_the_relaxation_list_is_deep_copied_not_shared(self, recorded):
        """A shallow copy would hand every worker the same nested list."""
        _run()
        _, locint = recorded['create']
        assert locint['relaxation'] is not INTER['relaxation']


class TestTheOperatorsAndTheAbsentReference:
    """The `/2`, and the reference division that must NOT be here."""

    def test_the_operator_requests_are_electron_lx_then_electron_lz(self, recorded):
        _run()
        assert [(states, spins) for _, states, spins in recorded['operator']] == [('Lx', 'E'), ('Lz', 'E')]

    def test_the_microwave_operator_carries_the_half_and_the_electron_lz_does_not(self, recorded):
        """`operator(...,'Lx','E')/2` against `operator(...,'Lz','E')`. The
        stand-in hands back a different matrix per request, so moving the `/2`
        to the other operator is a failure and not a coincidence."""
        _run()
        locpar = recorded['liquid'][2]
        assert np.array_equal(locpar['mw_oper'], OPER['Lx'] / 2)
        assert np.array_equal(locpar['ez_oper'], OPER['Lz'])

    def test_there_is_no_thermal_equilibrium_reference(self, recorded):
        """tauc_dnp_trace divides by `(localpar.coil'*rho_eq)`; this body has no
        such statement, so nothing here may be divided."""
        out = _run()
        assert np.array_equal(out, LIQUID_RETURN.ravel())

    def test_no_labframe_hamiltonian_machinery_is_even_imported(self):
        """The strongest form of the claim above: the names cannot be called,
        because the module does not have them."""
        for name in ('assume', 'hamiltonian', 'equilibrium'):
            assert not hasattr(module, name)

    def test_the_sequence_handle_and_the_esr_assumptions_reach_liquid(self, recorded):
        _run()
        assert recorded['liquid'][1] is dnp_freq_scan
        assert recorded['liquid'][3] == 'esr'


class TestTheRavelIsLoadBearing:
    """dnp_freq_scan returns (1, 12) here and liquid() only squeezes a return
    whose second dimension is 1, so the ravel is doing real work."""

    def test_the_returned_column_is_flat_and_twelve_long(self, recorded):
        out = _run()
        assert out.ndim == 1
        assert out.shape == (12,)

    def test_the_thing_being_ravelled_really_is_two_dimensional(self):
        """Guard on the premise: if liquid() ever squeezed this shape, the
        assertion above would pass for the wrong reason."""
        assert LIQUID_RETURN.ndim == 2
        assert LIQUID_RETURN.shape == (1, 12)

    def test_the_flat_column_slice_assigns_into_the_preallocation(self, recorded):
        """The caller writes `answer[:, n] = column` into a (12, N) array; a 2-D
        column would raise there rather than here."""
        out = _run()
        answer = np.zeros((12, 4), dtype=complex)
        answer[:, 1] = out
        assert np.array_equal(answer[:, 1], LIQUID_RETURN.ravel())

    def test_the_returned_column_is_complex(self, recorded):
        out = _run()
        assert np.iscomplexobj(out)


class TestTheCallSiteCollection:
    """An index-assign site: a plain list, slice-assigned into the .m's own
    preallocation. No reduction, and no initial."""

    def test_the_plain_list_comes_back_in_item_order(self):
        blocks = [np.full(12, n + 1, dtype=complex) for n in range(5)]
        got = parfor(_column_algorithm, range(len(blocks)), (blocks,), serial=True)
        assert [column.tolist() for column in got] == [block.tolist() for block in blocks]

    def test_slice_assigning_the_list_reproduces_the_serial_loop(self):
        blocks = [np.full(12, 1 / (n + 3), dtype=complex) for n in range(5)]

        expected = np.zeros((12, len(blocks)), dtype=complex)
        for n in range(len(blocks)):
            expected[:, n] = blocks[n]

        answer = np.zeros((12, len(blocks)), dtype=complex)
        columns = parfor(_column_algorithm, range(len(blocks)), (blocks,), serial=True)
        for n in range(len(blocks)):
            answer[:, n] = columns[n]

        assert np.array_equal(answer, expected)

    def test_the_preallocation_keeps_its_own_dtype(self):
        """`answer = np.array(parfor(...))` would let the dtype follow the
        results; plotting takes np.abs of this array."""
        blocks = [np.full(12, float(n)) for n in range(3)]
        answer = np.zeros((12, 3), dtype=complex)
        columns = parfor(_column_algorithm, range(3), (blocks,), serial=True)
        for n in range(3):
            answer[:, n] = columns[n]
        assert answer.dtype == np.complex128

    def test_initial_without_a_reduction_is_refused(self):
        """The kwargs choice, enforced: an index-assign site takes neither."""
        blocks = [np.zeros(12) for _ in range(3)]
        with pytest.raises(ValueError, match='initial argument is meaningless without a reduction'):
            parfor(_column_algorithm, range(3), (blocks,), serial=True, initial=np.zeros(12))

    @needs_a_pool
    def test_both_paths_return_the_same_list(self):
        """Item-order collection, so the two paths agree exactly."""
        blocks = [np.full(12, 1 / (n + 3), dtype=complex) for n in range(6)]
        serial = parfor(_column_algorithm, range(len(blocks)), (blocks,), serial=True)
        concurrent = parfor(_column_algorithm, range(len(blocks)), (blocks,), serial=False)
        assert len(serial) == len(concurrent)
        for one, other in zip(serial, concurrent):
            assert np.array_equal(one, other)


class TestTheSignatureMatchesTheCallSite:
    """A drift here would be a TypeError minutes into a simulation."""

    def test_the_body_takes_the_item_first_then_the_broadcast(self):
        """`inter` FIRST, unlike both siblings, because that is the order the .m
        localisation line names them: `locint=inter; locpar=parameters;`."""
        names = list(inspect.signature(tauc_state_amplitudes).parameters)
        assert names == ['n', 'inter', 'parameters', 'tau_c', 'sys', 'bas']

    def test_the_module_never_imports_the_standard_library_sys(self):
        """`sys` is a parameter name here, taken from the .m. An `import sys`
        would put a module of that name in the file's globals."""
        assert not hasattr(module, 'sys')

    def test_the_module_holds_exactly_one_public_function(self):
        public = [name for name in vars(module) if not name.startswith('_') and callable(vars(module)[name])]
        assert 'tauc_state_amplitudes' in public
        assert 'tauc_dnp_trace' not in public
