"""Contract tests for examples/dnp_liq/jdnp/xz_plane_dnp_point.py.

This module exists for one reason: a `parfor` body cannot live inside an
example, because a runner may exec an example into a bare dict that never
enters sys.modules, so a def in it has no importable qualified name and
pickle cannot find it. So the first property that matters is not what the
body computes -- `create()`, `hamiltonian()`, `relaxation()` and
`evolution()` are tested elsewhere -- but that the body and everything the
call site broadcasts to it **survive the transport parfor needs**.

The second property is why this body and its sibling are not one function. The
XY loop precedes this one in the SAME .m file, with the same shape id and the
same broadcast set, and the two parfor bodies differ only in the coordinate,
`[X(n) 0.0 Z(k)]` here and `[X(n) Y(k) 0.0]` there, and in the array each
fills. Both build `Ex=operator(spin_system,'Lx','E')`. An older version of
the .m built this loop's Ex as
`(operator(...,'L-','E')+operator(...,'L+','E'))/2`, and the stand-in for
('Lx','E') is deliberately NOT equal to half the sum of the stand-ins for
('L-','E') and ('L+','E'), so a body built that way assembles a visibly
different Hamiltonian rather than the same one by accident. On the example's
own spin system the two constructions agree, which the identity test below
checks.

The thermal equilibrium is the .m's `rho_eq=equilibrium(spin_system)`, under
'% Isotropic thermal equilibrium': `equilibrium()` is handed the spin system
alone and builds the lab-frame Hamiltonian itself, so the body builds none.

The third property is the reduction. `float()` on a complex numpy scalar
discards the imaginary part -- NumPy 2.4.2 emits a ComplexWarning and returns
the real part -- so the real part is taken BEFORE the division and this site
matches the .m's `real(Nz'*rho)/real(Nz'*rho_eq)`. It must not be "tidied"
into the `.item()` form `exchange_dnp_point` uses, which divides in complex
arithmetic and gives a different answer. Both numbers are pinned below.

The load-bearing claims:

- the body pickles by qualified name, which is the whole point of the file;
- the broadcast the example builds pickles too, `n` included;
- the coordinate is [X[n], 0.0, Z[k]] -- X by the OUTER index, Z by the item,
  and the constant zero in the SECOND slot;
- Ex is built from 'Lx' alone, with no factor and no 'L+'/'L-';
- 'Lx' and the older half-sum of 'L-' and 'L+' are the same operator on the
  example's own spin system, to rounding;
- `equilibrium()` is handed the spin system alone, and the only Hamiltonian
  the body builds is the 'esr' one;
- `equilibrium(spin_system)` and the older two-argument form give the same
  state on the example's own spin system;
- the microwave power and offset come from the PARENT parameters and the
  evolution time from the local copy;
- the real part is taken before the division;
- the body mutates neither `inter` nor `parameters`;
- the call site's row slice-assign reproduces the serial loop and keeps the
  preallocated dtype and its nan fill;
- a lambda written in the body's place is still refused;
- the body makes the calls of the .m's second parfor body, in the .m's order,
  with the .m's arguments, and no other call: a transcript taken by hand from
  fig_5_spatial_distribution.m, not from the body;
- run for real at one point of the Y=0 plane, with any operator but 'Lx' and
  'Lz' on the electrons and any assumption but 'esr' refused inside the body,
  it takes MATLAB's own value at that point.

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
from spintropy import assume, basis, create, equilibrium, g2freq, hamiltonian, operator, parfor, spin
from spintropy.examples.dnp_liq.jdnp import xz_plane_dnp_point as module
from spintropy.examples.dnp_liq.jdnp.system_specification import system_specification
from spintropy.examples.dnp_liq.jdnp.xz_plane_dnp_point import xz_plane_dnp_point
from spintropy.kernel.utilities import parallel

# The .m reads mw_pwr and mw_off from the parent struct, t_evol from the copy
MW_PWR = 2 * np.pi * 250e3
MW_OFF = 2 * np.pi * 3.5e9
T_EVOL = 20e-3

# 'Lx' is deliberately NOT ('L-' + 'L+')/2, so the older half-sum is visible
OPERATORS = {
    ('Lx', 'E'): np.array([[0.0, 1.0], [1.0, 0.0]]),
    ('Lz', 'E'): np.array([[0.5, 0.0], [0.0, -0.5]]),
    ('L-', 'E'): np.array([[0.0, 0.0], [7.0, 0.0]]),
    ('L+', 'E'): np.array([[0.0, 11.0], [0.0, 0.0]]),
}

HAMILTONIANS = {
    'labframe': np.array([[100.0, 0.0], [0.0, -100.0]]),
    'esr': np.array([[2.0, 0.5], [0.5, -2.0]]),
}

RELAXATION = np.array([[-1.0, 0.25], [0.25, -3.0]])

# Nz picks the first element, so numer is rho[0] and denom is rho_eq[0]
NZ = np.array([[1.0], [0.0]])
RHO = np.array([[3.0], [0.0]])
RHO_EQ = np.array([[1.0], [0.0]])

# The complex pair that tells the two real-part orderings apart:
# real-first gives 3/1 = 3.0, divide-first gives (3+4j)/(1+1j) -> 3.5
RHO_COMPLEX = np.array([[3.0 + 4.0j], [0.0]])
RHO_EQ_COMPLEX = np.array([[1.0 + 1.0j], [0.0]])

X_GRID = np.linspace(-30.0, 30.0, 5)
Z_GRID = np.linspace(-30.0, 30.0, 5)

# The calls of fig_5_spatial_distribution.m's second parfor body in order, written by hand from the .m statement above
# each; an argument is a stand-in's output by its fixture name, the test's sys and bas by those names, a string or a
# number as itself, the empty coil as '[]', and anything else by its type
FIG_5_XZ_PARFOR_BODY = [
    # spin_system=create(sys,localint);
    ('create', 'sys', 'dict'),
    # spin_system=basis(spin_system,bas);
    ('basis', 'create()', 'bas'),
    # Ex=operator(spin_system,'Lx','E');
    ('operator', 'spin_system', 'Lx', 'E'),
    # Ez=operator(spin_system,'Lz','E');
    ('operator', 'spin_system', 'Lz', 'E'),
    # Nz=state(spin_system,'Lz','1H');
    ('state', 'spin_system', 'Lz', '1H'),
    # rho_eq=equilibrium(spin_system);
    ('equilibrium', 'spin_system'),
    # H=hamiltonian(assume(spin_system,'esr'));
    ('assume', 'spin_system', 'esr'),
    ('hamiltonian', 'assume(esr)'),
    # R=relaxation(spin_system);
    ('relaxation', 'spin_system'),
    # rho=evolution(spin_system,H+1i*R,[],rho_eq,localpar.t_evol,1,'final');
    ('evolution', 'spin_system', 'ndarray', '[]', 'rho_eq', T_EVOL, 1, 'final'),
]

# One point of the Y=0 plane: the proton at [X[10], 0.0, Z[20]]
FIG_5_ROW = 10
FIG_5_COLUMN = 20

# MATLAB R2025b's xz_dnp(11,21), from a whole run of fig_5_spatial_distribution.m
# as upstream b4d1b550 has it
MATLAB_XZ_DNP = -167.8940088598907

# Measured, the body agreed with it to 2.4e-7 relative, and a body whose Ex
# carried a factor of one half gave 2.1e-3 relative away; the tolerance lies
# between the two
MATLAB_RTOL = 1e-5


def _parent_inter():
    """An `inter` shaped like system_specification()'s, coupling already set."""
    return {
        'coupling': {'scalar': [[None, None, None], [None, None, 6.0e8], [None, None, None]]},
        'coordinates': [np.array([-3.0, 0.5, 1.3]), np.array([0.0, 0.0, -9.37]), np.array([0.0, 0.0, 9.37])],
    }


def _parameters():
    return {'mw_pwr': MW_PWR, 'mw_off': MW_OFF, 't_evol': T_EVOL, 'g_ref': 2.0023193, 'g_trityl': 2.003}


def _plane_algorithm(k, X, n, Z):
    """Stand-in body for the call-site tests: arithmetic, and no simulation."""
    return float(X[n]) + float(Z[k]) / 100.0


def _dense(matrix):
    """A sparse or a dense array, as a dense one."""
    return matrix.toarray() if sps.issparse(matrix) else np.asarray(matrix)


@pytest.fixture(scope='module')
def example_spin_system():
    """fig_5_spatial_distribution's spin system, with the proton at one
    off-axis point of the Y=0 plane, set up as the example sets it up."""
    sys_spec, inter, bas, parameters = system_specification()
    sys_spec['magnet'] = 14.08
    electron_zeeman_tensor = g2freq(inter['zeeman']['matrix'][1], sys_spec['magnet'])
    electron_zeeman_iso = np.mean(np.diag(electron_zeeman_tensor))
    _, gamma_1H, _ = spin('1H')
    inter['coupling']['scalar'][1][2] = electron_zeeman_iso + sys_spec['magnet'] * gamma_1H / (2 * np.pi)
    grid = np.linspace(-30, 30, 30)
    inter['coordinates'][0] = np.array([grid[3], 0.0, grid[21]])
    return basis(create(sys_spec, inter), bas)


@pytest.fixture
def recorded(monkeypatch):
    """Run the body with every spintropy call replaced by a stand-in."""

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


def _fig_5_broadcast():
    """fig_5_spatial_distribution's sys, inter, bas, parameters and coordinate
    grid, set up as the example sets them up before its two loops."""
    sys_spec, inter, bas, parameters = system_specification()
    sys_spec['magnet'] = 14.08
    parameters['mw_pwr'] = 2 * np.pi * 250e3
    parameters['t_evol'] = 20e-3

    # The microwave offset frequency
    f_free = g2freq(parameters['g_ref'], sys_spec['magnet'])
    f_trityl = g2freq(parameters['g_trityl'], sys_spec['magnet'])
    parameters['mw_off'] = 2 * np.pi * (f_trityl - f_free)

    # The exchange coupling
    electron_zeeman_tensor = g2freq(inter['zeeman']['matrix'][1], sys_spec['magnet'])
    electron_zeeman_iso = np.mean(np.diag(electron_zeeman_tensor))
    _, gamma_1H, _ = spin('1H')
    inter['coupling']['scalar'][1][2] = electron_zeeman_iso + sys_spec['magnet'] * gamma_1H / (2 * np.pi)
    return sys_spec, inter, bas, parameters, np.linspace(-30, 30, 30)


class TestTheBodyCrossesToAWorker:
    """The reason the file exists at all."""

    def test_the_body_pickles_by_name(self):
        assert pickle.loads(pickle.dumps(xz_plane_dnp_point)) is xz_plane_dnp_point

    def test_it_is_module_level_and_not_a_closure(self):
        assert xz_plane_dnp_point.__qualname__ == 'xz_plane_dnp_point'
        assert xz_plane_dnp_point.__closure__ is None

    def test_the_example_broadcast_survives_the_refusal_check(self):
        """The exact tuple fig_5_spatial_distribution.py hands parfor, `n` included."""
        broadcast = (
            _parameters(),
            _parent_inter(),
            X_GRID,
            3,
            Z_GRID,
            {'isotopes': ['1H', 'E', 'E'], 'magnet': 14.08, 'output': 'hush'},
            {'formalism': 'sphten-liouv', 'approximation': 'none'},
        )
        assert parallel._refuse_unpicklable(xz_plane_dnp_point, broadcast)

    def test_a_lambda_in_that_slot_is_still_refused(self):
        """Guard on the premise: the ban this module exists to satisfy is live."""
        parameters = _parameters()
        parameters['mw_pwr'] = lambda t: 1.0
        broadcast: tuple = (parameters, _parent_inter(), X_GRID, 0, Z_GRID, {}, {})
        with pytest.raises(parallel.ParforLambdaError) as caught:
            parallel._refuse_unpicklable(xz_plane_dnp_point, broadcast)
        assert 'functools.partial' in str(caught.value)


class TestTheScannedPlaneIsYEqualsZero:
    """`localint.coordinates{1,1}=[X(n) 0.0 Z(k)]` -- the XZ half of the split."""

    def test_the_coordinate_is_x_of_n_then_zero_then_z_of_k(self, recorded):
        xz_plane_dnp_point(1, _parameters(), _parent_inter(), X_GRID, 3, Z_GRID, {}, {})
        written = recorded['create'][1]['coordinates'][0]
        assert np.array_equal(written, np.array([X_GRID[3], 0.0, Z_GRID[1]]))

    def test_the_constant_zero_is_in_the_second_slot(self, recorded):
        """Moving it to the third slot turns this body into the XY one."""
        xz_plane_dnp_point(1, _parameters(), _parent_inter(), X_GRID, 3, Z_GRID, {}, {})
        written = recorded['create'][1]['coordinates'][0]
        assert written[1] == 0.0
        assert written[2] != 0.0

    def test_the_outer_index_selects_from_x_and_the_item_from_z(self, recorded):
        """A swap would still plot, so it is asserted rather than assumed."""
        X = np.array([1.0, 2.0, 3.0])
        Z = np.array([10.0, 20.0, 30.0])
        xz_plane_dnp_point(2, _parameters(), _parent_inter(), X, 0, Z, {}, {})
        assert np.array_equal(recorded['create'][1]['coordinates'][0], np.array([1.0, 0.0, 30.0]))

    def test_only_the_first_coordinate_is_replaced(self, recorded):
        inter = _parent_inter()
        xz_plane_dnp_point(0, _parameters(), inter, X_GRID, 0, Z_GRID, {}, {})
        localint = recorded['create'][1]
        assert np.array_equal(localint['coordinates'][1], inter['coordinates'][1])
        assert np.array_equal(localint['coordinates'][2], inter['coordinates'][2])

    def test_the_parent_inter_is_not_touched(self, recorded):
        """The broadcast is shared by every item and by 30 later calls."""
        inter = _parent_inter()
        xz_plane_dnp_point(0, _parameters(), inter, X_GRID, 0, Z_GRID, {}, {})
        assert np.array_equal(inter['coordinates'][0], np.array([-3.0, 0.5, 1.3]))
        assert recorded['create'][1] is not inter

    def test_the_exchange_coupling_survives_the_copy(self, recorded):
        """The example sets it once, before the loops, in the parent `inter`."""
        xz_plane_dnp_point(0, _parameters(), _parent_inter(), X_GRID, 0, Z_GRID, {}, {})
        assert recorded['create'][1]['coupling']['scalar'][1][2] == 6.0e8


class TestTheElectronOperatorIsLxAlone:
    """`Ex=operator(spin_system,'Lx','E')`, as in the XY loop."""

    def test_the_operators_asked_for_are_lx_then_lz_and_nothing_else(self, recorded):
        """'L-' and 'L+' never appear: the half-sum is the older .m's."""
        xz_plane_dnp_point(0, _parameters(), _parent_inter(), X_GRID, 0, Z_GRID, {}, {})
        assert recorded['operator'] == [('Lx', 'E'), ('Lz', 'E')]

    def test_the_hamiltonian_is_assembled_from_lx(self, recorded):
        xz_plane_dnp_point(0, _parameters(), _parent_inter(), X_GRID, 0, Z_GRID, {}, {})
        expected = HAMILTONIANS['esr'] + MW_PWR * OPERATORS[('Lx', 'E')] + MW_OFF * OPERATORS[('Lz', 'E')]
        assert np.array_equal(recorded['evolution'][1], expected + 1j * RELAXATION)

    def test_the_older_half_sum_would_be_visible(self, recorded):
        """Guard on the guard: ('L-'+'L+')/2 is not equal to 'Lx' here."""
        xz_plane_dnp_point(0, _parameters(), _parent_inter(), X_GRID, 0, Z_GRID, {}, {})
        half_sum = (OPERATORS[('L-', 'E')] + OPERATORS[('L+', 'E')]) / 2
        as_half_sum = HAMILTONIANS['esr'] + MW_PWR * half_sum + MW_OFF * OPERATORS[('Lz', 'E')]
        assert not np.array_equal(recorded['evolution'][1], as_half_sum + 1j * RELAXATION)

    def test_there_is_no_factor_of_one_half_on_the_microwave_operator(self, recorded):
        """`exchange_dnp_point` has one; fig_5's `Ex=operator(spin_system,'Lx','E')` has not."""
        xz_plane_dnp_point(0, _parameters(), _parent_inter(), X_GRID, 0, Z_GRID, {}, {})
        halved = HAMILTONIANS['esr'] + MW_PWR * (OPERATORS[('Lx', 'E')] / 2) + MW_OFF * OPERATORS[('Lz', 'E')]
        assert not np.array_equal(recorded['evolution'][1], halved + 1j * RELAXATION)

    def test_the_detection_state_is_proton_lz(self, recorded):
        xz_plane_dnp_point(0, _parameters(), _parent_inter(), X_GRID, 0, Z_GRID, {}, {})
        assert recorded['state'] == [('Lz', '1H')]

    def test_lx_is_the_older_half_sum_on_the_example_spin_system(self, example_spin_system):
        """Identity: 'Lx' is (L+ + L-)/2, so the older .m's construction and
        the current one give the same superoperator, to rounding, with the
        same sparsity pattern."""
        lx = _dense(operator(example_spin_system, 'Lx', 'E'))
        half_sum = _dense((operator(example_spin_system, 'L-', 'E') + operator(example_spin_system, 'L+', 'E')) / 2)
        assert np.array_equal(lx != 0, half_sum != 0)
        assert np.count_nonzero(lx) > 0
        np.testing.assert_allclose(lx, half_sum, rtol=0, atol=4 * np.finfo(float).eps * np.max(np.abs(lx)))


class TestTheEquilibriumIsTheIsotropicOne:
    """`rho_eq=equilibrium(spin_system)`, under '% Isotropic thermal equilibrium'."""

    def test_equilibrium_is_handed_the_spin_system_alone(self, recorded):
        """One argument, the spin system `basis()` returned, and no keywords:
        a lab-frame Hamiltonian passed in is the older form of the .m."""
        xz_plane_dnp_point(0, _parameters(), _parent_inter(), X_GRID, 0, Z_GRID, {}, {})
        args, kwargs = recorded['equilibrium']
        assert len(args) == 1
        assert args[0] is recorded['based']
        assert kwargs == {}

    def test_the_body_builds_no_lab_frame_hamiltonian(self, recorded):
        """The only assumption made and the only Hamiltonian built here are
        the 'esr' ones; the lab frame is `equilibrium()`'s own business."""
        xz_plane_dnp_point(0, _parameters(), _parent_inter(), X_GRID, 0, Z_GRID, {}, {})
        assert recorded['assume'] == ['esr']
        assert recorded['hamiltonian'] == [('esr', ())]

    def test_the_older_two_argument_form_gives_the_same_state(self, example_spin_system):
        """Identity: `equilibrium(spin_system)` builds the lab-frame left-side
        Hamiltonian itself, so its state is the one built from an `H0` passed
        in, to the last bit."""
        one_argument = _dense(equilibrium(example_spin_system))
        H0, _ = hamiltonian(assume(example_spin_system, 'labframe'), 'left')
        two_argument = _dense(equilibrium(example_spin_system, H0))
        assert np.array_equal(one_argument, two_argument)
        assert np.max(np.abs(one_argument)) > 0


class TestTheParentAndLocalReadsAreBothKept:
    """`parameters.mw_pwr` and `parameters.mw_off` against `localpar.t_evol`."""

    def test_the_evolution_time_arrives_through_the_local_copy(self, recorded):
        """A mutable t_evol makes the route observable: the object handed to
        evolution() is EQUAL to the parent's and is not the same object, which
        it could only be if it came through `copy.deepcopy(parameters)`."""
        parameters = _parameters()
        parameters['t_evol'] = [20e-3]
        xz_plane_dnp_point(0, parameters, _parent_inter(), X_GRID, 0, Z_GRID, {}, {})
        assert recorded['evolution'][4] == parameters['t_evol']
        assert recorded['evolution'][4] is not parameters['t_evol']

    def test_the_remaining_evolution_arguments_are_the_dot_m_ones(self, recorded):
        xz_plane_dnp_point(0, _parameters(), _parent_inter(), X_GRID, 0, Z_GRID, {}, {})
        assert recorded['evolution'][2] == []
        assert np.array_equal(recorded['evolution'][3], RHO_EQ)
        assert recorded['evolution'][4] == T_EVOL
        assert recorded['evolution'][5] == 1
        assert recorded['evolution'][6] == 'final'

    def test_parameters_is_not_mutated(self, recorded):
        parameters = _parameters()
        xz_plane_dnp_point(0, parameters, _parent_inter(), X_GRID, 0, Z_GRID, {}, {})
        assert parameters == _parameters()

    def test_sys_and_bas_are_passed_through_unchanged(self, recorded):
        """Neither is localised in the .m, so neither is copied here."""
        sys_dict = {'isotopes': ['1H', 'E', 'E'], 'magnet': 14.08}
        bas = {'formalism': 'sphten-liouv'}
        xz_plane_dnp_point(0, _parameters(), _parent_inter(), X_GRID, 0, Z_GRID, sys_dict, bas)
        assert recorded['create'][0] is sys_dict
        assert recorded['basis'][1] is bas
        assert sys_dict == {'isotopes': ['1H', 'E', 'E'], 'magnet': 14.08}


class TestTheRealPartIsTakenBeforeTheDivision:
    """`float()` truncates, which is what makes this match the .m."""

    def test_a_real_pair_divides_to_the_expected_amplitude(self, recorded):
        out = xz_plane_dnp_point(0, _parameters(), _parent_inter(), X_GRID, 0, Z_GRID, {}, {})
        assert out == pytest.approx(3.0)
        assert not np.iscomplexobj(out)

    def test_a_complex_pair_takes_the_real_parts_first(self, monkeypatch, recorded):
        """fig_5_spatial_distribution.m has `xz_dnp(n,k)=real(Nz'*rho)/real(Nz'*rho_eq)`.
        `float()` on a complex numpy scalar discards the imaginary part with a
        ComplexWarning, so the Python does the same thing: 3/1 = 3.0, where
        exchange_dnp_point's `.item()` form would give (3+4j)/(1+1j) -> 3.5."""
        monkeypatch.setattr(module, 'equilibrium', lambda spin_system: RHO_EQ_COMPLEX)
        monkeypatch.setattr(
            module,
            'evolution',
            lambda spin_system, L, coil, rho0, timestep, nsteps, output: RHO_COMPLEX,
        )
        with pytest.warns(np.exceptions.ComplexWarning):
            out = xz_plane_dnp_point(0, _parameters(), _parent_inter(), X_GRID, 0, Z_GRID, {}, {})
        assert out == pytest.approx(3.0)
        assert out != pytest.approx(3.5)


class TestTheCallSiteRowAssign:
    """`xz_dnp[n, :] = parfor(...)` -- a sliced output variable, never a fold."""

    def test_the_plain_list_fills_the_row_in_item_order(self):
        X = np.array([1.0, 2.0])
        Z = np.array([10.0, 20.0, 30.0])
        xz_dnp = np.full((len(X), len(Z)), np.nan)
        xz_dnp[1, :] = parfor(_plane_algorithm, range(len(Z)), (X, 1, Z), serial=True)
        assert np.array_equal(xz_dnp[1, :], np.array([2.1, 2.2, 2.3]))

    def test_the_untouched_rows_keep_the_nan_fill(self):
        """fig_5_spatial_distribution.m's `xz_dnp=nan(numel(X),numel(Z))` is what
        makes the not-yet-computed rows plot as blank."""
        X = np.array([1.0, 2.0])
        Z = np.array([10.0, 20.0])
        xz_dnp = np.full((len(X), len(Z)), np.nan)
        xz_dnp[0, :] = parfor(_plane_algorithm, range(len(Z)), (X, 0, Z), serial=True)
        assert np.all(np.isnan(xz_dnp[1, :]))

    def test_the_row_assign_reproduces_the_serial_loop(self):
        X = np.linspace(-30.0, 30.0, 3)
        Z = np.linspace(-30.0, 30.0, 4)
        serial = np.full((len(X), len(Z)), np.nan)
        for n in range(len(X)):
            for k in range(len(Z)):
                serial[n, k] = _plane_algorithm(k, X, n, Z)
        collected = np.full((len(X), len(Z)), np.nan)
        for n in range(len(X)):
            collected[n, :] = parfor(_plane_algorithm, range(len(Z)), (X, n, Z), serial=True)
        assert np.array_equal(collected, serial)

    def test_the_preallocated_dtype_survives(self):
        X = np.array([1.0])
        Z = np.array([1, 2, 3])
        xz_dnp = np.full((1, 3), np.nan)
        xz_dnp[0, :] = parfor(_plane_algorithm, range(3), (X, 0, Z), serial=True)
        assert xz_dnp.dtype == np.float64

    def test_the_site_takes_no_reduction_and_therefore_no_initial(self):
        """`_grumble` refuses `initial=` without `reduction=`, which is what
        stops an implementer copying the pilot's kwargs."""
        with pytest.raises(ValueError, match='initial argument is meaningless'):
            parfor(_plane_algorithm, range(2), (np.zeros(1), 0, np.zeros(2)), serial=True, initial=0.0)

    @needs_a_pool
    def test_both_paths_give_the_same_row(self):
        """Item-order collection, so the two paths agree exactly."""
        X = np.linspace(-30.0, 30.0, 3)
        Z = np.linspace(-30.0, 30.0, 6)
        serial = parfor(_plane_algorithm, range(len(Z)), (X, 2, Z), serial=True)
        concurrent = parfor(_plane_algorithm, range(len(Z)), (X, 2, Z), serial=False)
        assert serial == concurrent


class TestTheSignatureMatchesTheCallSite:
    """A drift here would be a TypeError minutes into a run."""

    def test_the_body_takes_the_item_first_then_the_broadcast(self):
        names = list(inspect.signature(xz_plane_dnp_point).parameters)
        assert names == ['k', 'parameters', 'inter', 'X', 'n', 'Z', 'sys', 'bas']

    def test_the_outer_index_sits_between_the_two_grids(self):
        """The .m mentions X, then n, then Z, in `[X(n) 0.0 Z(k)]`."""
        names = list(inspect.signature(xz_plane_dnp_point).parameters)
        assert names.index('X') < names.index('n') < names.index('Z')

    def test_the_module_never_imports_sys(self):
        """`sys` is a parameter name here, and shadowing the stdlib module in
        this file would be a silent trap for the next editor."""
        assert 'sys' not in vars(module) or not inspect.ismodule(vars(module)['sys'])

    def test_the_module_holds_exactly_one_public_function(self):
        """One module per distinct .m loop body: the XY body is its own file."""
        public = [
            name
            for name, value in vars(module).items()
            if not name.startswith('_') and callable(value) and not inspect.ismodule(value)
        ]
        assert 'xz_plane_dnp_point' in public
        assert 'xy_plane_dnp_point' not in vars(module)


class TestTheCallsAreTheDotMsCallsInItsOrder:
    """The second parfor body of fig_5_spatial_distribution.m, call for call."""

    def test_the_body_makes_the_dot_m_calls_and_no_others(self, transcript):
        """Taken by hand from the .m, not from the body: Ex is asked for as
        'Lx' and never as 'L-' and 'L+', and the body assumes no lab frame and
        builds no Hamiltonian for `equilibrium()`, which is handed the spin
        system alone, after the detection state is made."""
        sys_dict = {'isotopes': ['1H', 'E', 'E'], 'magnet': 14.08}
        bas = {'formalism': 'sphten-liouv'}
        transcript['named'].extend([(sys_dict, 'sys'), (bas, 'bas')])
        xz_plane_dnp_point(0, _parameters(), _parent_inter(), X_GRID, 0, Z_GRID, sys_dict, bas)
        assert transcript['log'] == FIG_5_XZ_PARFOR_BODY

    def test_the_transcript_tells_the_older_calls_apart(self, transcript):
        """Guard on the guard: the fixture logs the calls the older .m made, so
        a body that made them could not pass the test above."""
        spin_system = module.basis({}, {})
        module.operator(spin_system, 'L-', 'E')
        module.hamiltonian(module.assume(spin_system, 'labframe'), 'left')
        assert transcript['log'][-3:] == [
            ('operator', 'spin_system', 'L-', 'E'),
            ('assume', 'spin_system', 'labframe'),
            ('hamiltonian', 'assume(labframe)', 'left'),
        ]


class TestMatlabsValueWithOnlyTheDotMsCallsAllowed:
    """One point of the Y=0 plane, run for real, against MATLAB's own value."""

    def test_one_point_of_the_plane_takes_matlabs_value(self, monkeypatch):
        """Set up as fig_5_spatial_distribution.m sets up its second loop.
        Inside the body, `operator` may build 'Lx' and 'Lz' on the electrons
        and nothing else, so an Ex built the older way, from 'L-' and 'L+', is
        refused, and `assume` the 'esr' frame and nothing else: `equilibrium()`
        builds the lab-frame Hamiltonian itself, through names of its own.
        MATLAB's number does not come from the body, so a misreading of the .m
        that the body and the other tests share still shows here if it moves
        this point."""
        sys_spec, inter, bas, parameters, grid = _fig_5_broadcast()

        # The body's own operator() refuses all but the .m's two
        operators_asked = []
        real_operator = module.operator

        def lx_and_lz_only(spin_system, name, spins):
            operators_asked.append((name, spins))
            if (name, spins) not in [('Lx', 'E'), ('Lz', 'E')]:
                raise AssertionError(
                    f"the body asked for {name!r} on {spins!r}; the .m's asks for 'Lx' and 'Lz' on 'E'"
                )
            return real_operator(spin_system, name, spins)

        # The body's own assume() refuses every frame but 'esr'
        frames_assumed = []
        real_assume = module.assume

        def esr_frame_only(spin_system, mode):
            frames_assumed.append(mode)
            if mode != 'esr':
                raise AssertionError(f"the body assumed {mode!r}; the .m's parfor body assumes 'esr' alone")
            return real_assume(spin_system, mode)

        monkeypatch.setattr(module, 'operator', lx_and_lz_only)
        monkeypatch.setattr(module, 'assume', esr_frame_only)
        xz_dnp_nk = xz_plane_dnp_point(FIG_5_COLUMN, parameters, inter, grid, FIG_5_ROW, grid, sys_spec, bas)
        assert operators_asked == [('Lx', 'E'), ('Lz', 'E')]
        assert frames_assumed == ['esr']
        assert xz_dnp_nk == pytest.approx(MATLAB_XZ_DNP, rel=MATLAB_RTOL)
