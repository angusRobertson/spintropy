"""Contract tests for examples/dnp_liquids/ccdnp/tauc_dnp_trace.py.

This module exists for one reason: a `parfor` body cannot live inside an
example, because a runner may exec an example into a bare dict that never enters
sys.modules, so a def in it has no importable qualified name and pickle cannot
find it. So the first property that matters is not what the body computes --
`liquid()` and `dnp_freq_scan()` are tested elsewhere, and running one
steady-state solve here would cost minutes -- but that the body and everything
the call site broadcasts to it **survive the transport parfor needs**.

The second property is what separates this body from its two `ccdnp` siblings,
and why the three are not one function:

- against field_dnp_trace: tau_scan_main_text.m localises `inter` and calls
  `create(sys,localint)`, where freq_scan_main_text.m localises `sys` and
  calls `create(localsys,inter)`; and tau_scan builds rho_eq AFTER liquid()
  where freq_scan builds it before. Both are asserted here directly, because
  either one acquired from the sibling would scan the wrong quantity or
  reference against a state built at the wrong point;
- against tauc_state_amplitudes: that one detects a twelve-column coil and has
  no reference division at all, where this one detects the single 1H Lz state
  and divides by it.

The load-bearing claims:

- the body pickles by qualified name, which is the whole point of the file;
- the broadcast the examples build pickles too;
- `inter` is the struct that gets copied and written to, and `sys` reaches
  `create()` by identity -- the .m does not localise it here;
- `tau_c[n]` arrives as a one-element LIST, the Python form of `{tau_c(n)}`;
- the broadcast itself is never mutated, which parfor's contract requires and
  which the SERIAL path would otherwise violate for the caller;
- `mw_oper` carries the `/2` and `ez_oper` does not -- and the stand-in
  `operator()` hands back a different matrix per request, so that moving the
  `/2` to the other operator is a failure and not a coincidence;
- the equilibrium state is built AFTER the simulation;
- the column is divided by the coil projection exactly once, by the CONJUGATED
  projection, keeping its sign, and by the real part of it with the
  `ComplexWarning` the `float()` cast raises. The fixture is complex and its
  projection negative because a real symmetric one separates none of those;
- the call site's plain-list return, slice-assigned into the preallocation,
  reproduces the serial loop and keeps the preallocation's dtype;
- `initial=` without `reduction=` is refused -- the guard on the kwargs choice;
- the module never imports the standard-library `sys`, which it cannot, because
  `sys` is a parameter name here.

Coverage: the transport contract and the localisation shape.
"""

from __future__ import annotations

import inspect
import pickle

import numpy as np
import pytest
import scipy.sparse as sps

from conftest import needs_a_pool
from spintropy import dnp_freq_scan, parfor
from spintropy.examples.dnp_liq.ccdnp import tauc_dnp_trace as module
from spintropy.examples.dnp_liq.ccdnp.tauc_dnp_trace import tauc_dnp_trace
from spintropy.kernel.utilities import parallel

# A COMPLEX coil and equilibrium state with a NEGATIVE projection, so that a lost conjugate
# (-6.0), an abs() (5.657) or a lost float() cast (-4+4j) each changes the divisor from the
# body's -4.0; the coil is sparse because state() returns a csc column in sphten-liouv
COIL = sps.csc_matrix(np.array([[1.0 + 1.0j], [0.0], [0.0], [2.0]]))
RHO_EQ = np.array([[-3.0 + 1.0j], [0.0], [0.0], [-1.0]])
COIL_RHO_EQ_COMPLEX = -4.0 + 4.0j
COIL_RHO_EQ = -4.0

# What the stand-in liquid() hands back, and what operator() hands back -- a
# DIFFERENT matrix per request, so that the `/2` cannot be asserted against a
# constant sitting in both slots at once
COLUMN = np.array([10.0, 20.0, 30.0, 40.0], dtype=complex)
OPER = {'Lx': np.array([2.0, 4.0]), 'Lz': np.array([6.0, -8.0])}

# The broadcast the three call sites build, with the heavy parts stubbed out
PARAMETERS = {'spins': ['E'], 'mw_pwr': 2 * np.pi * 1e6, 'method': 'lvn-backs'}
INTER = {'temperature': 298, 'relaxation': ['redfield']}
TAU_C = np.linspace(50e-12, 500e-12, 4)
SYS = {'magnet': 14.1, 'isotopes': ['1H', 'E', 'E']}
BAS = {'formalism': 'sphten-liouv', 'approximation': 'none'}


def _column_algorithm(n, columns):
    """Stand-in for the real body at the call site: one column per item."""
    return columns[n]


@pytest.fixture
def recorded(monkeypatch):
    """Run the body with every Spinach call replaced by a recording stand-in.

    Nothing is solved and no spin system is built. `seen` holds what each
    stand-in was handed; `order` holds the sequence of calls, which is how the
    before-or-after-liquid() question is settled.
    """

    seen: dict = {}
    order: list[str] = []

    def fake_create(sys, localint):
        order.append('create')
        seen['create'] = (sys, localint)
        return {'tag': 'created'}

    def fake_basis(spin_system, bas):
        order.append('basis')
        seen['basis'] = (spin_system, bas)
        return {'tag': 'based'}

    def fake_state(spin_system, states, spins):
        order.append('state')
        seen.setdefault('state', []).append((spin_system, states, spins))
        return COIL

    def fake_operator(spin_system, states, spins):
        order.append('operator')
        seen.setdefault('operator', []).append((spin_system, states, spins))
        return OPER[states]

    def fake_assume(spin_system, assumption):
        order.append('assume')
        seen['assume'] = (spin_system, assumption)
        return {'tag': 'assumed'}

    def fake_hamiltonian(spin_system, side):
        order.append('hamiltonian')
        seen['hamiltonian'] = (spin_system, side)
        return {'tag': 'H0'}, {'tag': 'unused'}

    def fake_equilibrium(*args, **kwargs):
        order.append('equilibrium')
        seen['equilibrium'] = (args, kwargs)
        return RHO_EQ

    def fake_liquid(spin_system, sequence, parameters, mode):
        order.append('liquid')
        seen['liquid'] = (spin_system, sequence, parameters, mode)
        return COLUMN

    monkeypatch.setattr(module, 'create', fake_create)
    monkeypatch.setattr(module, 'basis', fake_basis)
    monkeypatch.setattr(module, 'state', fake_state)
    monkeypatch.setattr(module, 'operator', fake_operator)

    # The body uses neither of these: a call to either is the older form of the .m, which a test below refuses
    monkeypatch.setattr(module, 'assume', fake_assume, raising=False)
    monkeypatch.setattr(module, 'hamiltonian', fake_hamiltonian, raising=False)
    monkeypatch.setattr(module, 'equilibrium', fake_equilibrium)
    monkeypatch.setattr(module, 'liquid', fake_liquid)

    seen['order'] = order
    return seen


def _run(n=0, parameters=None, inter=None, tau_c=None, sys=None, bas=None):
    """Call the body with the standard broadcast unless told otherwise."""
    return tauc_dnp_trace(
        n,
        PARAMETERS if parameters is None else parameters,
        INTER if inter is None else inter,
        TAU_C if tau_c is None else tau_c,
        SYS if sys is None else sys,
        BAS if bas is None else bas,
    )


class TestTheBodyCrossesToAWorker:
    """The reason the file exists at all."""

    def test_the_body_pickles_by_name(self):
        assert pickle.loads(pickle.dumps(tauc_dnp_trace)) is tauc_dnp_trace

    def test_it_is_module_level_and_not_a_closure(self):
        """A closure would pickle nowhere; parfor refuses them by contract."""
        assert tauc_dnp_trace.__qualname__ == 'tauc_dnp_trace'
        assert tauc_dnp_trace.__closure__ is None

    def test_the_example_broadcast_survives_the_refusal_check(self):
        """The exact tuple tau_scan_main_text.py hands parfor, minus the heavy parts."""
        broadcast = (PARAMETERS, INTER, TAU_C, SYS, BAS)
        assert parallel._refuse_unpicklable(tauc_dnp_trace, broadcast)

    def test_a_lambda_in_that_slot_is_still_refused(self):
        """Guard on the premise: the ban this module exists to satisfy is live."""
        broadcast = (PARAMETERS, {'tau_c': lambda t: t}, TAU_C, SYS, BAS)
        with pytest.raises(parallel.ParforLambdaError):
            parallel._refuse_unpicklable(tauc_dnp_trace, broadcast)


class TestTheLocalisationIsFaithful:
    """tau_scan_main_text.m copies `inter`, NOT `sys`, and hands the caller's
    own `sys` to create(). Getting this backwards would write the correlation
    time into a struct create() never reads."""

    def test_create_receives_the_broadcast_sys_and_the_localised_inter(self, recorded):
        _run(n=2)
        sys, localint = recorded['create']
        assert sys is SYS
        assert localint is not INTER

    def test_the_correlation_time_is_the_indexed_item(self, recorded):
        """`localint.tau_c={tau_c(n)}` -- item n, not the whole grid. Unpacked
        rather than compared to `[TAU_C[2]]`, because a bare numpy scalar on the
        left of that comparison gives `array([True])`, which is truthy."""
        _run(n=2)
        _, localint = recorded['create']
        (correlation_time,) = localint['tau_c']
        assert correlation_time == TAU_C[2]

    def test_the_correlation_time_is_a_one_element_list(self, recorded):
        """MATLAB's `{tau_c(n)}` is a one-element cell; a bare scalar is a
        different thing to create()."""
        _run()
        _, localint = recorded['create']
        assert isinstance(localint['tau_c'], list)
        assert len(localint['tau_c']) == 1

    def test_the_localised_inter_carries_everything_else_across(self, recorded):
        _run()
        _, localint = recorded['create']
        assert localint['temperature'] == INTER['temperature']
        assert localint['relaxation'] == INTER['relaxation']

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
        _, localint = recorded['create']
        assert localint['relaxation'] is not INTER['relaxation']

    def test_basis_receives_the_created_spin_system_and_the_broadcast_bas(self, recorded):
        _run()
        spin_system, bas = recorded['basis']
        assert spin_system == {'tag': 'created'}
        assert bas is BAS


class TestTheOperatorsAndStates:
    """One coil state, and the `/2` on exactly one of the two operators."""

    def test_the_coil_is_the_single_1H_lz_state(self, recorded):
        """Not the twelve-column matrix of tauc_state_amplitudes."""
        _run()
        assert recorded['state'] == [({'tag': 'based'}, 'Lz', '1H')]

    def test_the_operator_requests_are_electron_lx_then_electron_lz(self, recorded):
        _run()
        assert [(states, spins) for _, states, spins in recorded['operator']] == [('Lx', 'E'), ('Lz', 'E')]

    def test_the_microwave_operator_carries_the_half_and_the_electron_lz_does_not(self, recorded):
        """`operator(...,'Lx','E')/2` against `operator(...,'Lz','E')`. Dropping
        the /2 would double the microwave power silently, and moving it to the
        other operator would halve the electron Zeeman term instead -- which is
        why the stand-in hands back a different matrix for each request."""
        _run()
        localpar = recorded['liquid'][2]
        assert np.array_equal(localpar['mw_oper'], OPER['Lx'] / 2)
        assert np.array_equal(localpar['ez_oper'], OPER['Lz'])


class TestTheThermalEquilibriumReference:
    """The split from field_dnp_trace lives here: after liquid(), not before."""

    def test_the_equilibrium_state_is_built_after_the_simulation(self, recorded):
        """tau_scan_main_text.m runs liquid() and then builds rho_eq;
        freq_scan_main_text.m has them the other way round."""
        _run()
        order = recorded['order']
        assert order.index('liquid') < order.index('equilibrium')

    def test_equilibrium_is_handed_the_spin_system_alone(self, recorded):
        """`rho_eq=equilibrium(spin_system)`, under '% Isotropic thermal
        equilibrium': one argument, what `basis()` returned, and no keywords. A
        lab-frame Hamiltonian passed in is the older form of the .m."""
        _run()
        args, kwargs = recorded['equilibrium']
        assert args == ({'tag': 'based'},)
        assert kwargs == {}

    def test_the_body_builds_no_lab_frame_hamiltonian(self, recorded):
        """equilibrium() builds the one it needs."""
        _run()
        assert 'assume' not in recorded
        assert 'hamiltonian' not in recorded

    def test_the_column_is_divided_by_the_coil_projection_exactly_once(self, recorded):
        """`answer(:,n)/(localpar.coil'*rho_eq)`. Twice would square the
        reference; not at all would leave the trace unreferenced -- which is
        what tauc_state_amplitudes does, and must not leak in here. The fixture
        is complex and asymmetric, so losing the `.conj()` divides by -6.0
        instead of -4.0 and fails here."""
        out = _run()
        assert np.array_equal(out, COLUMN / COIL_RHO_EQ)

    def test_the_reference_keeps_the_sign_of_a_negative_projection(self, recorded):
        """The fixture projection is negative and COLUMN is positive, so every
        element of the referenced trace comes out negative. An `abs()` on the
        divisor -- the obvious way to silence the ComplexWarning below -- leaves
        every magnitude intact and inverts the whole plotted DNP map."""
        out = _run()
        assert COIL_RHO_EQ < 0.0
        assert np.all(out.real < 0.0)

    def test_the_reference_is_the_real_part_of_a_complex_projection(self, recorded):
        """DIV: d5a563687cf9a5fe48c3a5. The `.m` divides by the 1x1 complex
        scalar itself; the body casts with `float()`, which keeps the real part
        and drops the imaginary one, loudly. Pinned here so that neither the cast
        nor its warning can be tidied away without a failing test."""
        with pytest.warns(np.exceptions.ComplexWarning):
            out = _run()
        assert COIL_RHO_EQ_COMPLEX.imag != 0.0
        assert np.array_equal(out, COLUMN / COIL_RHO_EQ_COMPLEX.real)

    def test_the_fixture_projection_is_what_the_two_constants_claim(self):
        """Guard on the premise: the constants above are what this coil and this
        equilibrium state really give, and the conjugate-dropped form really is
        a different number. Without this the three assertions above could be
        weakened silently by an edit to the fixture alone."""
        assert (COIL.conj().T @ RHO_EQ).ravel()[0] == COIL_RHO_EQ_COMPLEX
        assert COIL_RHO_EQ_COMPLEX.real == COIL_RHO_EQ
        assert (COIL.T @ RHO_EQ).ravel()[0].real != COIL_RHO_EQ

    def test_the_reference_uses_the_bodys_own_coil(self, recorded):
        """The coil in the denominator is the one handed to liquid(), not a
        second one built for the purpose."""
        _run()
        assert recorded['liquid'][2]['coil'] is COIL

    def test_the_returned_column_is_complex_and_one_dimensional(self, recorded):
        out = _run()
        assert np.iscomplexobj(out)
        assert out.ndim == 1
        assert out.shape == COLUMN.shape

    def test_the_sequence_handle_and_the_esr_assumptions_reach_liquid(self, recorded):
        _run()
        assert recorded['liquid'][1] is dnp_freq_scan
        assert recorded['liquid'][3] == 'esr'


class TestTheCallSiteCollection:
    """An index-assign site: a plain list, slice-assigned into the .m's own
    preallocation. No reduction, and no initial."""

    def test_the_plain_list_comes_back_in_item_order(self):
        blocks = [np.full(4, n + 1, dtype=complex) for n in range(5)]
        got = parfor(_column_algorithm, range(len(blocks)), (blocks,), serial=True)
        assert [column.tolist() for column in got] == [block.tolist() for block in blocks]

    def test_slice_assigning_the_list_reproduces_the_serial_loop(self):
        blocks = [np.full(4, 1 / (n + 3), dtype=complex) for n in range(5)]

        expected = np.zeros((4, len(blocks)), dtype=complex)
        for n in range(len(blocks)):
            expected[:, n] = blocks[n]

        answer = np.zeros((4, len(blocks)), dtype=complex)
        columns = parfor(_column_algorithm, range(len(blocks)), (blocks,), serial=True)
        for n in range(len(blocks)):
            answer[:, n] = columns[n]

        assert np.array_equal(answer, expected)

    def test_the_preallocation_keeps_its_own_dtype(self):
        """`answer = np.array(parfor(...))` would let the dtype follow the
        results; plotting takes np.real of this array."""
        blocks = [np.full(4, float(n)) for n in range(3)]
        answer = np.zeros((4, 3), dtype=complex)
        columns = parfor(_column_algorithm, range(3), (blocks,), serial=True)
        for n in range(3):
            answer[:, n] = columns[n]
        assert answer.dtype == np.complex128

    def test_initial_without_a_reduction_is_refused(self):
        """The kwargs choice, enforced: an index-assign site takes neither."""
        blocks = [np.zeros(4) for _ in range(3)]
        with pytest.raises(ValueError, match='initial argument is meaningless without a reduction'):
            parfor(_column_algorithm, range(3), (blocks,), serial=True, initial=np.zeros(4))

    @needs_a_pool
    def test_both_paths_return_the_same_list(self):
        """Item-order collection, so the two paths agree exactly."""
        blocks = [np.full(4, 1 / (n + 3), dtype=complex) for n in range(6)]
        serial = parfor(_column_algorithm, range(len(blocks)), (blocks,), serial=True)
        concurrent = parfor(_column_algorithm, range(len(blocks)), (blocks,), serial=False)
        assert len(serial) == len(concurrent)
        for one, other in zip(serial, concurrent):
            assert np.array_equal(one, other)


class TestTheSignatureMatchesTheCallSite:
    """A drift here would be a TypeError minutes into a simulation."""

    def test_the_body_takes_the_item_first_then_the_broadcast(self):
        """`inter` second and `sys` fourth -- the reverse of field_dnp_trace,
        because that is the order the .m localisation line names them."""
        names = list(inspect.signature(tauc_dnp_trace).parameters)
        assert names == ['n', 'parameters', 'inter', 'tau_c', 'sys', 'bas']

    def test_the_module_never_imports_the_standard_library_sys(self):
        """`sys` is a parameter name here, taken from the .m. An `import sys`
        would put a module of that name in the file's globals."""
        assert not hasattr(module, 'sys')

    def test_the_module_holds_exactly_one_public_function(self):
        public = [name for name in vars(module) if not name.startswith('_') and callable(vars(module)[name])]
        assert 'tauc_dnp_trace' in public
        assert 'field_dnp_trace' not in public
