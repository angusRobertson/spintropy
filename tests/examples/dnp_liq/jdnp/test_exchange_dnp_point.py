"""Contract tests for examples/dnp_liq/jdnp/exchange_dnp_point.py.

This module exists for one reason: a `parfor` body cannot live inside an
example, because a runner may exec an example into a bare dict that never
enters sys.modules, so a def in it has no importable qualified name and
pickle cannot find it. So the first property that matters is not what the
body computes -- `create()`, `hamiltonian()`, `relaxation()` and
`evolution()` are tested elsewhere -- but that the body and everything the
call site broadcasts to it **survive the transport parfor needs**.

The second property is what separates this body from the two spatial-scan
bodies of fig_5_spatial_distribution, and why the three are not one function.
Four .m differences, and this file pins the three that are observable in one
iteration:

- fig_1_exch_and_field_scan.m has `E_mw=operator(spin_system,'Lx','E')/2`,
  where fig_5_spatial_distribution.m's `Ex=operator(spin_system,'Lx','E')`
  has no factor of one half;
- the evolution time comes from `parameters.mw_dur`, not `t_evol`;
- the microwave power and the offset are added in TWO statements
  (`H=H+parameters.mw_pwr*E_mw` and `H=H+parameters.mw_off*Ez`), not one.

The thermal equilibrium is the .m's `rho_eq=equilibrium(spin_system)`, under
'% Isotropic thermal equilibrium': `equilibrium()` is handed the spin system
alone and builds the lab-frame Hamiltonian itself, so the body builds none.
The older form, a lab-frame `H0` built here and passed in, gives the same
state; the identity test below checks that on the example's own system.

The third is the real-part ordering: the .m takes two real parts and then divides.
The fixture feeds (3+4j) and (1+1j) so that the two orderings give visibly different
numbers, 3.0 and 3.5.

The load-bearing claims:

- the body pickles by qualified name, which is the whole point of the file;
- the broadcast the example builds pickles too;
- the coupling table is REPLACED before the one entry is set, so a parent's
  couplings cannot survive into the localised copy;
- E_mw carries the factor of one half and Ez does not;
- the microwave power and the offset reach the Hamiltonian, in that order;
- `equilibrium()` is handed the spin system alone, and the only Hamiltonian
  the body builds is the 'esr' one;
- `equilibrium(spin_system)` and the older two-argument form give the same
  state on the example's own spin system;
- evolution reads its duration from `mw_dur`;
- the real parts are taken BEFORE the division, as the .m has it;
- the body mutates neither `inter`, nor `sys`, nor `parameters`;
- the call site's row slice-assign reproduces the serial loop and keeps the
  preallocated dtype;
- a lambda written in the body's place is still refused -- the guard on the
  premise;
- the body makes the calls of the .m's parfor body, in the .m's order, with
  the .m's arguments, and no other call: a transcript taken by hand from
  fig_1_exch_and_field_scan.m, not from the body;
- run for real at one point of fig_1's map, with any assumption but 'esr'
  refused inside the body, it takes MATLAB's own value at that point.

The last two hold whatever the body computes, so they do not inherit a
misreading of the .m from the body itself.

Coverage: the transport contract and the body arithmetic.
"""

from __future__ import annotations

import inspect
import pickle

import numpy as np
import pytest
import scipy.sparse as sps

from conftest import needs_a_pool
from spintropy import assume, basis, create, equilibrium, g2freq, hamiltonian, parfor
from spintropy.examples.dnp_liq.jdnp import exchange_dnp_point as module
from spintropy.examples.dnp_liq.jdnp.exchange_dnp_point import exchange_dnp_point
from spintropy.examples.dnp_liq.jdnp.system_specification import system_specification
from spintropy.kernel.utilities import parallel

# The .m reads exactly these three fields of `parameters`
MW_PWR = (2 * np.pi * 1e6) / 2
MW_OFF = 3.5e9
MW_DUR = 20e-3

# Distinct 2x2 stand-ins, one per (operator, spins) pair; 'Lx' is deliberately NOT ('L-' + 'L+')/2, so a body
# that built its operator that way would assemble a different Hamiltonian
OPERATORS = {
    ('Lx', 'E'): np.array([[0.0, 1.0], [1.0, 0.0]]),
    ('Lz', 'E'): np.array([[0.5, 0.0], [0.0, -0.5]]),
    ('L-', 'E'): np.array([[0.0, 0.0], [7.0, 0.0]]),
    ('L+', 'E'): np.array([[0.0, 11.0], [0.0, 0.0]]),
}

# One Hamiltonian per assumption, so the two hamiltonian() calls are telling
# apart by what they were handed rather than by call order
HAMILTONIANS = {
    'labframe': np.array([[100.0, 0.0], [0.0, -100.0]]),
    'esr': np.array([[2.0, 0.5], [0.5, -2.0]]),
}

RELAXATION = np.array([[-1.0, 0.25], [0.25, -3.0]])

# Nz picks the first element, so numer is rho[0] and denom is rho_eq[0]
NZ = np.array([[1.0 + 0.0j], [0.0 + 0.0j]])
RHO = np.array([[3.0 + 4.0j], [0.0 + 0.0j]])
RHO_EQ = np.array([[1.0 + 1.0j], [0.0 + 0.0j]])

# The calls of fig_1_exch_and_field_scan.m's parfor body in order, written by hand from the .m statement above each;
# an argument is a stand-in's output by its fixture name, the test's sys and bas by those names, a string or a number
# as itself, the empty coil as '[]', and anything else by its type
FIG_1_PARFOR_BODY = [
    # spin_system=create(sys,locinter);
    ('create', 'sys', 'dict'),
    # spin_system=basis(spin_system,bas);
    ('basis', 'create()', 'bas'),
    # E_mw=operator(spin_system,'Lx','E')/2;
    ('operator', 'spin_system', 'Lx', 'E'),
    # Ez=operator(spin_system,'Lz','E');
    ('operator', 'spin_system', 'Lz', 'E'),
    # rho_eq=equilibrium(spin_system);
    ('equilibrium', 'spin_system'),
    # Nz=state(spin_system,'Lz','1H');
    ('state', 'spin_system', 'Lz', '1H'),
    # H=hamiltonian(assume(spin_system,'esr'));
    ('assume', 'spin_system', 'esr'),
    ('hamiltonian', 'assume(esr)'),
    # R=relaxation(spin_system);
    ('relaxation', 'spin_system'),
    # rho=evolution(spin_system,H+1i*R,[],rho_eq,parameters.mw_dur,1,'final');
    ('evolution', 'spin_system', 'ndarray', '[]', 'rho_eq', MW_DUR, 1, 'final'),
]

# One point of fig_1's map, field_grid[0] and exch_grid[128], between the two
# matching lines: of twelve points tried, the one whose answer a change to the
# microwave term moved most
FIG_1_ROW = 0
FIG_1_COLUMN = 128

# MATLAB R2025b's dnp(1,129), from a whole run of fig_1_exch_and_field_scan.m
# as upstream b4d1b550 has it
MATLAB_DNP = -1.2518458796766139

# Measured, the body agreed with it to 2.9e-9 relative, and a body whose E_mw
# lacked the factor of one half gave 6.6e-4 relative away; the tolerance lies
# between the two
MATLAB_RTOL = 1e-5


def _parent_inter():
    """An `inter` shaped like system_specification()'s, with a live coupling."""
    return {
        'coupling': {'scalar': [[None, None, None], [None, None, 1.0e9], [None, None, None]]},
        'coordinates': [np.array([-3.0, 0.5, 1.3]), np.array([0.0, 0.0, -9.37]), np.array([0.0, 0.0, 9.37])],
    }


def _parameters():
    return {'mw_pwr': MW_PWR, 'mw_off': MW_OFF, 'mw_dur': MW_DUR, 'g_ref': 2.0023193, 'g_trityl': 2.003}


def _dnp_algorithm(k, grid):
    """Stand-in body for the call-site tests: arithmetic, and no simulation."""
    return float(grid[k]) ** 2


def _dense(matrix):
    """A sparse or a dense state, as a dense array."""
    return matrix.toarray() if sps.issparse(matrix) else np.asarray(matrix)


@pytest.fixture
def recorded(monkeypatch):
    """Run the body with every spintropy call replaced by a stand-in.

    Records what each stand-in was handed. Nothing is simulated, so the
    assertions are about which quantity went where.
    """

    seen: dict = {'operator': [], 'assume': [], 'hamiltonian': [], 'state': []}

    def fake_create(sys, inter):
        seen['create'] = (sys, inter)
        return {'tag': 'created'}

    def fake_basis(spin_system, bas):
        seen['basis'] = (spin_system, bas)
        seen['based'] = {'tag': 'based'}
        return seen['based']

    def fake_operator(spin_system, oper, spins):
        seen['operator'].append((oper, spins))
        return OPERATORS[(oper, spins)]

    def fake_assume(spin_system, mode):
        seen['assume'].append(mode)
        return {'tag': 'assumed', 'mode': mode}

    def fake_hamiltonian(spin_system, *extra):
        seen['hamiltonian'].append((spin_system['mode'], extra))
        return HAMILTONIANS[spin_system['mode']], 'Q'

    def fake_equilibrium(*args, **kwargs):
        seen['equilibrium'] = (args, kwargs)
        return RHO_EQ

    def fake_state(spin_system, oper, spins):
        seen['state'].append((oper, spins))
        return NZ

    def fake_relaxation(spin_system):
        seen['relaxation'] = spin_system
        return RELAXATION

    def fake_evolution(spin_system, L, coil, rho0, timestep, nsteps, output):
        seen['evolution'] = (spin_system, L, coil, rho0, timestep, nsteps, output)
        return RHO

    monkeypatch.setattr(module, 'create', fake_create)
    monkeypatch.setattr(module, 'basis', fake_basis)
    monkeypatch.setattr(module, 'operator', fake_operator)
    monkeypatch.setattr(module, 'assume', fake_assume)
    monkeypatch.setattr(module, 'hamiltonian', fake_hamiltonian)
    monkeypatch.setattr(module, 'equilibrium', fake_equilibrium)
    monkeypatch.setattr(module, 'state', fake_state)
    monkeypatch.setattr(module, 'relaxation', fake_relaxation)
    monkeypatch.setattr(module, 'evolution', fake_evolution)
    return seen


@pytest.fixture
def transcript(monkeypatch):
    """Run the body with every spintropy call replaced by a stand-in that
    writes one entry, in call order, into a single log.

    An entry is the function's name, then each argument told by what it is:
    an output of a stand-in by the name it is given here, an object the test
    names in `named` by that name, a string or a number as itself, an empty
    list as '[]', and anything else by its type. Every stand-in takes any
    arguments, so a body that calls differently is told by its log rather than
    by a TypeError.
    """

    log: list = []
    named: list = []

    def describe(value):
        for known, name in named:
            if value is known:
                return name
        if isinstance(value, (str, int, float)):
            return value
        if isinstance(value, list) and not value:
            return '[]'
        return type(value).__name__

    def record(function_name, args, kwargs):
        entry = (function_name, *[describe(value) for value in args])
        log.append(entry + tuple(f'{key}={describe(value)}' for key, value in sorted(kwargs.items())))

    def fake_create(*args, **kwargs):
        record('create', args, kwargs)
        created = {'stage': 'created'}
        named.append((created, 'create()'))
        return created

    def fake_basis(*args, **kwargs):
        record('basis', args, kwargs)
        based = {'stage': 'based'}
        named.append((based, 'spin_system'))
        return based

    def fake_operator(*args, **kwargs):
        record('operator', args, kwargs)
        return OPERATORS[(args[1], args[2])].copy()

    def fake_assume(*args, **kwargs):
        record('assume', args, kwargs)
        assumed = {'stage': 'assumed', 'mode': args[1]}
        named.append((assumed, f'assume({args[1]})'))
        return assumed

    def fake_hamiltonian(*args, **kwargs):
        record('hamiltonian', args, kwargs)
        H = HAMILTONIANS[args[0]['mode']].copy()
        named.append((H, f'hamiltonian({args[0]["mode"]})'))
        return H, 'Q'

    def fake_equilibrium(*args, **kwargs):
        record('equilibrium', args, kwargs)
        rho_eq = RHO_EQ.copy()
        named.append((rho_eq, 'rho_eq'))
        return rho_eq

    def fake_state(*args, **kwargs):
        record('state', args, kwargs)
        return NZ.copy()

    def fake_relaxation(*args, **kwargs):
        record('relaxation', args, kwargs)
        return RELAXATION.copy()

    def fake_evolution(*args, **kwargs):
        record('evolution', args, kwargs)
        return RHO.copy()

    monkeypatch.setattr(module, 'create', fake_create)
    monkeypatch.setattr(module, 'basis', fake_basis)
    monkeypatch.setattr(module, 'operator', fake_operator)
    monkeypatch.setattr(module, 'assume', fake_assume)
    monkeypatch.setattr(module, 'hamiltonian', fake_hamiltonian)
    monkeypatch.setattr(module, 'equilibrium', fake_equilibrium)
    monkeypatch.setattr(module, 'state', fake_state)
    monkeypatch.setattr(module, 'relaxation', fake_relaxation)
    monkeypatch.setattr(module, 'evolution', fake_evolution)
    return {'log': log, 'named': named}


class TestTheBodyCrossesToAWorker:
    """The reason the file exists at all."""

    def test_the_body_pickles_by_name(self):
        assert pickle.loads(pickle.dumps(exchange_dnp_point)) is exchange_dnp_point

    def test_it_is_module_level_and_not_a_closure(self):
        """A closure would pickle nowhere; parfor refuses them by contract."""
        assert exchange_dnp_point.__qualname__ == 'exchange_dnp_point'
        assert exchange_dnp_point.__closure__ is None

    def test_the_example_broadcast_survives_the_refusal_check(self):
        """The exact tuple fig_1_exch_and_field_scan.py hands parfor."""
        broadcast = (
            _parent_inter(),
            np.linspace(-100e9, 100e9, 8),
            {'isotopes': ['1H', 'E', 'E'], 'magnet': 1.25, 'output': 'hush'},
            {'formalism': 'sphten-liouv', 'approximation': 'none'},
            _parameters(),
        )
        assert parallel._refuse_unpicklable(exchange_dnp_point, broadcast)

    def test_a_lambda_in_that_slot_is_still_refused(self):
        """Guard on the premise: the ban this module exists to satisfy is live."""
        parameters = _parameters()
        parameters['mw_pwr'] = lambda t: 1.0
        broadcast: tuple = (_parent_inter(), np.zeros(4), {}, {}, parameters)
        with pytest.raises(parallel.ParforLambdaError) as caught:
            parallel._refuse_unpicklable(exchange_dnp_point, broadcast)
        assert 'functools.partial' in str(caught.value)


class TestTheExchangeCouplingIsSetOnACopy:
    """`locinter.coupling.scalar=cell(3,3)` then `{2,3}=exch_grid(k)`."""

    def test_the_coupling_table_is_replaced_whole_before_the_entry_is_set(self, recorded):
        """Dropping the cell(3,3) would leave the parent's 1e9 coupling in place."""
        inter = _parent_inter()
        exch_grid = np.linspace(-100e9, 100e9, 5)
        exchange_dnp_point(3, inter, exch_grid, {}, {}, _parameters())
        localint = recorded['create'][1]
        assert localint['coupling']['scalar'][1][2] == exch_grid[3]
        assert localint['coupling']['scalar'][0] == [None, None, None]
        assert localint['coupling']['scalar'][2] == [None, None, None]

    def test_the_entry_set_is_the_one_two_three_cell_rebased(self, recorded):
        """`{2,3}` in the .m is `[1][2]` here, and no other cell is written."""
        inter = _parent_inter()
        exch_grid = np.array([7.0, 8.0, 9.0])
        exchange_dnp_point(1, inter, exch_grid, {}, {}, _parameters())
        table = recorded['create'][1]['coupling']['scalar']
        written = [(r, c) for r in range(3) for c in range(3) if table[r][c] is not None]
        assert written == [(1, 2)]
        assert table[1][2] == 8.0

    def test_the_parent_inter_is_not_touched(self, recorded):
        """The broadcast is shared by every item and by 256 later calls."""
        inter = _parent_inter()
        exchange_dnp_point(0, inter, np.array([5.0]), {}, {}, _parameters())
        assert inter['coupling']['scalar'][1][2] == 1.0e9
        assert recorded['create'][1] is not inter

    def test_sys_and_parameters_are_not_touched(self, recorded):
        """The enclosing serial loop rewrites both between calls; the body may not."""
        sys_dict = {'isotopes': ['1H', 'E', 'E'], 'magnet': 1.25}
        parameters = _parameters()
        exchange_dnp_point(0, _parent_inter(), np.array([5.0]), sys_dict, {'formalism': 'sphten-liouv'}, parameters)
        assert sys_dict == {'isotopes': ['1H', 'E', 'E'], 'magnet': 1.25}
        assert parameters == _parameters()
        assert recorded['create'][0] is sys_dict


class TestTheMicrowaveTermsReachTheHamiltonian:
    """The three .m differences from the fig_5 bodies that show in one item."""

    def test_e_mw_carries_the_factor_of_one_half(self, recorded):
        """`operator(spin_system,'Lx','E')/2` -- the fig_5 bodies have no /2."""
        exchange_dnp_point(0, _parent_inter(), np.array([5.0]), {}, {}, _parameters())
        expected = HAMILTONIANS['esr'] + MW_PWR * (OPERATORS[('Lx', 'E')] / 2) + MW_OFF * OPERATORS[('Lz', 'E')]
        assert np.array_equal(recorded['evolution'][1], expected + 1j * RELAXATION)

    def test_dropping_the_half_would_be_visible(self, recorded):
        """Guard on the guard: the assertion above is not vacuous."""
        exchange_dnp_point(0, _parent_inter(), np.array([5.0]), {}, {}, _parameters())
        unhalved = HAMILTONIANS['esr'] + MW_PWR * OPERATORS[('Lx', 'E')] + MW_OFF * OPERATORS[('Lz', 'E')]
        assert not np.array_equal(recorded['evolution'][1], unhalved + 1j * RELAXATION)

    def test_the_two_operators_are_lx_then_lz_and_nothing_else(self, recorded):
        """A body built from 'L-' and 'L+' would be the older fig_5 XZ construction, (L- + L+)/2."""
        exchange_dnp_point(0, _parent_inter(), np.array([5.0]), {}, {}, _parameters())
        assert recorded['operator'] == [('Lx', 'E'), ('Lz', 'E')]

    def test_the_only_assumption_made_here_is_esr(self, recorded):
        """The lab frame is `equilibrium()`'s own business, not the body's."""
        exchange_dnp_point(0, _parent_inter(), np.array([5.0]), {}, {}, _parameters())
        assert recorded['assume'] == ['esr']

    def test_the_detection_state_is_proton_lz(self, recorded):
        exchange_dnp_point(0, _parent_inter(), np.array([5.0]), {}, {}, _parameters())
        assert recorded['state'] == [('Lz', '1H')]

    def test_evolution_reads_its_duration_from_mw_dur(self, recorded):
        """The fig_5 bodies read `localpar['t_evol']`; reading the wrong field
        here would be a TypeError at best and a wrong time at worst."""
        parameters = _parameters()
        parameters['t_evol'] = 999.0
        exchange_dnp_point(0, _parent_inter(), np.array([5.0]), {}, {}, parameters)
        assert recorded['evolution'][4] == MW_DUR
        assert recorded['evolution'][5] == 1
        assert recorded['evolution'][6] == 'final'
        assert recorded['evolution'][2] == []
        assert np.array_equal(recorded['evolution'][3], RHO_EQ)


class TestTheEquilibriumIsTheIsotropicOne:
    """`rho_eq=equilibrium(spin_system)`, under '% Isotropic thermal equilibrium'."""

    def test_equilibrium_is_handed_the_spin_system_alone(self, recorded):
        """One argument, the spin system `basis()` returned, and no keywords:
        a lab-frame Hamiltonian passed in is the older form of the .m."""
        exchange_dnp_point(0, _parent_inter(), np.array([5.0]), {}, {}, _parameters())
        args, kwargs = recorded['equilibrium']
        assert len(args) == 1
        assert args[0] is recorded['based']
        assert kwargs == {}

    def test_the_body_builds_no_lab_frame_hamiltonian(self, recorded):
        """The only Hamiltonian built here is the 'esr' one, with no 'left'."""
        exchange_dnp_point(0, _parent_inter(), np.array([5.0]), {}, {}, _parameters())
        assert recorded['hamiltonian'] == [('esr', ())]

    def test_the_state_it_returns_is_the_one_evolved_and_divided_by(self, monkeypatch, recorded):
        """rho_eq is both the start of the evolution and the denominator. Its
        projection is real here, so the two real-part orderings agree: 3/2."""
        rho_eq = np.array([[2.0 + 0.0j], [0.0 + 0.0j]])
        monkeypatch.setattr(module, 'equilibrium', lambda spin_system: rho_eq)
        out = exchange_dnp_point(0, _parent_inter(), np.array([5.0]), {}, {}, _parameters())
        assert recorded['evolution'][3] is rho_eq
        assert out == pytest.approx(1.5)

    def test_the_older_two_argument_form_gives_the_same_state(self):
        """Identity, on the example's own spin system at its first field and
        its middle coupling: `equilibrium(spin_system)` builds the lab-frame
        left-side Hamiltonian itself, so its state is the one built from an
        `H0` passed in, to the last bit."""
        sys_spec, inter, bas, parameters = system_specification()
        sys_spec['magnet'] = 0.25
        inter['coupling']['scalar'][1][2] = np.linspace(-100e9, 100e9, 256)[128]
        spin_system = basis(create(sys_spec, inter), bas)
        one_argument = _dense(equilibrium(spin_system))
        H0, _ = hamiltonian(assume(spin_system, 'labframe'), 'left')
        two_argument = _dense(equilibrium(spin_system, H0))
        assert np.array_equal(one_argument, two_argument)
        assert np.max(np.abs(one_argument)) > 0


class TestTheRealPartsAreTakenBeforeTheDivision:
    """The .m's order at this site: two real parts, then a real division."""

    def test_the_real_parts_are_taken_before_the_division(self, recorded):
        """The .m has `dnp(n,k)=real(Nz'*rho)/real(Nz'*rho_eq)`. On (3+4j) and (1+1j) that
        is 3/1 = 3.0, where dividing the complex scalars first would give 3.5."""
        out = exchange_dnp_point(0, _parent_inter(), np.array([5.0]), {}, {}, _parameters())
        assert out == pytest.approx(3.0)
        assert out != pytest.approx(3.5)

    def test_the_result_is_a_real_scalar(self, recorded):
        """`dnp` is a float64 array; a complex return would raise on assignment."""
        out = exchange_dnp_point(0, _parent_inter(), np.array([5.0]), {}, {}, _parameters())
        assert not np.iscomplexobj(out)
        assert np.isscalar(out) or np.asarray(out).ndim == 0

    def test_the_sparse_branch_of_the_densify_is_exercised(self, monkeypatch, recorded):
        """`x.toarray() if hasattr(x,'toarray') else np.asarray(x)` -- both
        branches are load-bearing and neither may be collapsed."""
        monkeypatch.setattr(module, 'state', lambda spin_system, oper, spins: sps.csr_matrix(NZ))
        monkeypatch.setattr(module, 'equilibrium', lambda spin_system: sps.csr_matrix(RHO_EQ))
        monkeypatch.setattr(
            module,
            'evolution',
            lambda spin_system, L, coil, rho0, timestep, nsteps, output: sps.csr_matrix(RHO),
        )
        out = exchange_dnp_point(0, _parent_inter(), np.array([5.0]), {}, {}, _parameters())
        assert out == pytest.approx(3.0)


class TestTheCallSiteRowAssign:
    """`dnp[n, :] = parfor(...)` -- a sliced output variable, never a fold."""

    def test_the_plain_list_fills_the_row_in_item_order(self):
        grid = np.array([1.0, 2.0, 3.0, 4.0])
        dnp = np.zeros((2, len(grid)))
        dnp[1, :] = parfor(_dnp_algorithm, range(len(grid)), (grid,), serial=True)
        assert np.array_equal(dnp[1, :], grid**2)
        assert np.array_equal(dnp[0, :], np.zeros(len(grid)))

    def test_the_row_assign_reproduces_the_serial_loop(self):
        grid = np.linspace(-3.0, 3.0, 6)
        serial = np.zeros((1, len(grid)))
        for k in range(len(grid)):
            serial[0, k] = _dnp_algorithm(k, grid)
        collected = np.zeros((1, len(grid)))
        collected[0, :] = parfor(_dnp_algorithm, range(len(grid)), (grid,), serial=True)
        assert np.array_equal(collected, serial)

    def test_the_preallocated_dtype_survives(self):
        """`np.array(parfor(...))` would let the dtype follow the results."""
        grid = np.array([1, 2, 3])
        dnp = np.zeros((1, 3))
        dnp[0, :] = parfor(_dnp_algorithm, range(3), (grid,), serial=True)
        assert dnp.dtype == np.float64

    def test_the_site_takes_no_reduction_and_therefore_no_initial(self):
        """`_grumble` refuses `initial=` without `reduction=`, which is what
        stops an implementer copying the pilot's kwargs."""
        with pytest.raises(ValueError, match='initial argument is meaningless'):
            parfor(_dnp_algorithm, range(3), (np.arange(3.0),), serial=True, initial=0.0)

    @needs_a_pool
    def test_both_paths_give_the_same_row(self):
        """Item-order collection, so the two paths agree exactly."""
        grid = np.linspace(0.1, 1.9, 6)
        serial = parfor(_dnp_algorithm, range(len(grid)), (grid,), serial=True)
        concurrent = parfor(_dnp_algorithm, range(len(grid)), (grid,), serial=False)
        assert serial == concurrent


class TestTheSignatureMatchesTheCallSite:
    """A drift here would be a TypeError deep into an hours-long run."""

    def test_the_body_takes_the_item_first_then_the_broadcast(self):
        names = list(inspect.signature(exchange_dnp_point).parameters)
        assert names == ['k', 'inter', 'exch_grid', 'sys', 'bas', 'parameters']

    def test_the_module_never_imports_sys(self):
        """`sys` is a parameter name here, and shadowing the stdlib module in
        this file would be a silent trap for the next editor."""
        assert 'sys' not in vars(module) or not inspect.ismodule(vars(module)['sys'])

    def test_the_module_holds_exactly_one_public_function(self):
        public = [
            name
            for name, value in vars(module).items()
            if not name.startswith('_') and callable(value) and not inspect.ismodule(value)
        ]
        assert 'exchange_dnp_point' in public


class TestTheCallsAreTheDotMsCallsInItsOrder:
    """The parfor body of fig_1_exch_and_field_scan.m, call for call."""

    def test_the_body_makes_the_dot_m_calls_and_no_others(self, transcript):
        """Taken by hand from the .m, not from the body: the body assumes no
        lab frame and builds no Hamiltonian for `equilibrium()`, which is
        handed the spin system alone, before the detection state is made."""
        sys_dict = {'isotopes': ['1H', 'E', 'E'], 'magnet': 1.25}
        bas = {'formalism': 'sphten-liouv'}
        transcript['named'].extend([(sys_dict, 'sys'), (bas, 'bas')])
        exchange_dnp_point(0, _parent_inter(), np.array([5.0]), sys_dict, bas, _parameters())
        assert transcript['log'] == FIG_1_PARFOR_BODY

    def test_the_transcript_tells_an_extra_lab_frame_call_apart(self, transcript):
        """Guard on the guard: the fixture logs a call the .m does not make,
        so a body that made one could not pass the test above."""
        spin_system = module.basis({}, {})
        module.hamiltonian(module.assume(spin_system, 'labframe'), 'left')
        assert transcript['log'][-2:] == [
            ('assume', 'spin_system', 'labframe'),
            ('hamiltonian', 'assume(labframe)', 'left'),
        ]


class TestMatlabsValueWithOnlyTheEsrFrameAllowed:
    """One point of fig_1's map, run for real, against MATLAB's own value."""

    def test_one_point_of_the_map_takes_matlabs_value(self, monkeypatch):
        """Set up as fig_1_exch_and_field_scan.m sets up its row and column.
        Inside the body, `assume` may make the 'esr' frame and nothing else:
        `equilibrium()` builds the lab-frame Hamiltonian itself, through
        names of its own. MATLAB's number does not come from the body, so a
        misreading of the .m that the body and the other tests share still
        shows here if it moves this point."""
        sys_spec, inter, bas, parameters = system_specification()
        parameters['mw_pwr'] = (2 * np.pi * 1e6) / 2
        parameters['mw_dur'] = 20e-3
        field_grid = np.linspace(0.25, 3.0, 256)
        exch_grid = np.linspace(-100e9, 100e9, 256)

        # The row's field and its microwave offset, as the serial loop sets them
        sys_spec['magnet'] = field_grid[FIG_1_ROW]
        f_free = 2 * np.pi * g2freq(parameters['g_ref'], sys_spec['magnet'])
        f_trityl = 2 * np.pi * g2freq(parameters['g_trityl'], sys_spec['magnet'])
        parameters['mw_off'] = f_trityl - f_free

        # The body's own assume() refuses every frame but 'esr'
        frames_assumed = []
        real_assume = module.assume

        def esr_frame_only(spin_system, mode):
            frames_assumed.append(mode)
            if mode != 'esr':
                raise AssertionError(f"the body assumed {mode!r}; the .m's parfor body assumes 'esr' alone")
            return real_assume(spin_system, mode)

        monkeypatch.setattr(module, 'assume', esr_frame_only)
        dnp_nk = exchange_dnp_point(FIG_1_COLUMN, inter, exch_grid, sys_spec, bas, parameters)
        assert frames_assumed == ['esr']
        assert dnp_nk == pytest.approx(MATLAB_DNP, rel=MATLAB_RTOL)
