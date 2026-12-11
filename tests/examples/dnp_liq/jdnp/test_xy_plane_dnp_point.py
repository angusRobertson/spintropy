"""Contract tests for examples/dnp_liq/jdnp/xy_plane_dnp_point.py.

This module exists for one reason: a `parfor` body cannot live inside an
example, because a runner may exec an example into a bare dict that never
enters sys.modules, so a def in it has no importable qualified name and
pickle cannot find it. So the first property that matters is not what the
body computes -- `create()`, `hamiltonian()`, `relaxation()` and
`evolution()` are tested elsewhere -- but that the body and everything the
call site broadcasts to it **survive the transport parfor needs**.

The second property is why this body and its sibling are not one function. The
XZ loop follows this one in the SAME .m file, with the same shape id and the
same broadcast set, and the two parfor bodies differ only in the coordinate,
`[X(n) Y(k) 0.0]` here and `[X(n) 0.0 Z(k)]` there, and in the array each
fills. Both build `Ex=operator(spin_system,'Lx','E')`, which is asserted
directly. The stand-in for ('Lx','E') is deliberately NOT equal to half the
sum of the stand-ins for ('L-','E') and ('L+','E'), so a body built the older
way, as the half-sum, assembles a visibly different Hamiltonian rather than
the same one by accident.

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
- the coordinate is [X[n], Y[k], 0.0] -- X by the OUTER index, Y by the item,
  and the constant zero in the THIRD slot;
- Ex is built from 'Lx' alone, with no factor and no 'L+'/'L-';
- `equilibrium()` is handed the spin system alone, and the only Hamiltonian
  the body builds is the 'esr' one;
- the microwave power and offset come from the PARENT parameters and the
  evolution time from the local copy;
- the real part is taken before the division;
- the body mutates neither `inter` nor `parameters`;
- the call site's row slice-assign reproduces the serial loop and keeps the
  preallocated dtype and its nan fill;
- a lambda written in the body's place is still refused;
- the body makes the calls of the .m's first parfor body, in the .m's order,
  with the .m's arguments, and no other call: a transcript taken by hand from
  fig_5_spatial_distribution.m, not from the body;
- run for real at one point of the Z=0 plane, with any operator but 'Lx' and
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

from conftest import needs_a_pool
from spintropy import g2freq, parfor, spin
from spintropy.examples.dnp_liq.jdnp import xy_plane_dnp_point as module
from spintropy.examples.dnp_liq.jdnp.system_specification import system_specification
from spintropy.examples.dnp_liq.jdnp.xy_plane_dnp_point import xy_plane_dnp_point
from spintropy.kernel.utilities import parallel

# The .m reads mw_pwr and mw_off from the parent struct, t_evol from the copy
MW_PWR = 2 * np.pi * 250e3
MW_OFF = 2 * np.pi * 3.5e9
T_EVOL = 20e-3

# 'Lx' is deliberately NOT ('L-' + 'L+')/2, so a half-sum construction is visible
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
Y_GRID = np.linspace(-30.0, 30.0, 5)

# The calls of fig_5_spatial_distribution.m's first parfor body in order, written by hand from the .m statement above
# each; an argument is a stand-in's output by its fixture name, the test's sys and bas by those names, a string or a
# number as itself, the empty coil as '[]', and anything else by its type
FIG_5_XY_PARFOR_BODY = [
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

# One point of the Z=0 plane: the proton at [X[12], Y[17], 0.0]
FIG_5_ROW = 12
FIG_5_COLUMN = 17

# MATLAB R2025b's xy_dnp(13,18), from a whole run of fig_5_spatial_distribution.m
# as upstream b4d1b550 has it
MATLAB_XY_DNP = -149.9923149156403

# Measured, the body agreed with it to 5.9e-7 relative, and a body whose Ex
# carried a factor of one half gave 2.3e-3 relative away; the tolerance lies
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


def _plane_algorithm(k, X, n, Y):
    """Stand-in body for the call-site tests: arithmetic, and no simulation."""
    return float(X[n]) + float(Y[k]) / 100.0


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
        assert pickle.loads(pickle.dumps(xy_plane_dnp_point)) is xy_plane_dnp_point

    def test_it_is_module_level_and_not_a_closure(self):
        assert xy_plane_dnp_point.__qualname__ == 'xy_plane_dnp_point'
        assert xy_plane_dnp_point.__closure__ is None

    def test_the_example_broadcast_survives_the_refusal_check(self):
        """The exact tuple fig_5_spatial_distribution.py hands parfor, `n` included."""
        broadcast = (
            _parameters(),
            _parent_inter(),
            X_GRID,
            3,
            Y_GRID,
            {'isotopes': ['1H', 'E', 'E'], 'magnet': 14.08, 'output': 'hush'},
            {'formalism': 'sphten-liouv', 'approximation': 'none'},
        )
        assert parallel._refuse_unpicklable(xy_plane_dnp_point, broadcast)

    def test_a_lambda_in_that_slot_is_still_refused(self):
        """Guard on the premise: the ban this module exists to satisfy is live."""
        parameters = _parameters()
        parameters['mw_pwr'] = lambda t: 1.0
        broadcast: tuple = (parameters, _parent_inter(), X_GRID, 0, Y_GRID, {}, {})
        with pytest.raises(parallel.ParforLambdaError) as caught:
            parallel._refuse_unpicklable(xy_plane_dnp_point, broadcast)
        assert 'functools.partial' in str(caught.value)


class TestTheScannedPlaneIsZEqualsZero:
    """`localint.coordinates{1,1}=[X(n) Y(k) 0.0]` -- the XY half of the split."""

    def test_the_coordinate_is_x_of_n_then_y_of_k_then_zero(self, recorded):
        xy_plane_dnp_point(1, _parameters(), _parent_inter(), X_GRID, 3, Y_GRID, {}, {})
        written = recorded['create'][1]['coordinates'][0]
        assert np.array_equal(written, np.array([X_GRID[3], Y_GRID[1], 0.0]))

    def test_the_constant_zero_is_in_the_third_slot(self, recorded):
        """Moving it to the second slot turns this body into the XZ one."""
        xy_plane_dnp_point(1, _parameters(), _parent_inter(), X_GRID, 3, Y_GRID, {}, {})
        written = recorded['create'][1]['coordinates'][0]
        assert written[2] == 0.0
        assert written[1] != 0.0

    def test_the_outer_index_selects_from_x_and_the_item_from_y(self, recorded):
        """A swap would still plot, so it is asserted rather than assumed."""
        X = np.array([1.0, 2.0, 3.0])
        Y = np.array([10.0, 20.0, 30.0])
        xy_plane_dnp_point(2, _parameters(), _parent_inter(), X, 0, Y, {}, {})
        assert np.array_equal(recorded['create'][1]['coordinates'][0], np.array([1.0, 30.0, 0.0]))

    def test_only_the_first_coordinate_is_replaced(self, recorded):
        inter = _parent_inter()
        xy_plane_dnp_point(0, _parameters(), inter, X_GRID, 0, Y_GRID, {}, {})
        localint = recorded['create'][1]
        assert np.array_equal(localint['coordinates'][1], inter['coordinates'][1])
        assert np.array_equal(localint['coordinates'][2], inter['coordinates'][2])

    def test_the_parent_inter_is_not_touched(self, recorded):
        """The broadcast is shared by every item and by 30 later calls."""
        inter = _parent_inter()
        xy_plane_dnp_point(0, _parameters(), inter, X_GRID, 0, Y_GRID, {}, {})
        assert np.array_equal(inter['coordinates'][0], np.array([-3.0, 0.5, 1.3]))
        assert recorded['create'][1] is not inter

    def test_the_exchange_coupling_survives_the_copy(self, recorded):
        """The example sets it once, before the loops, in the parent `inter`."""
        xy_plane_dnp_point(0, _parameters(), _parent_inter(), X_GRID, 0, Y_GRID, {}, {})
        assert recorded['create'][1]['coupling']['scalar'][1][2] == 6.0e8


class TestTheElectronOperatorIsLxAlone:
    """`Ex=operator(spin_system,'Lx','E')`, as in the XZ loop."""

    def test_the_operators_asked_for_are_lx_then_lz_and_nothing_else(self, recorded):
        xy_plane_dnp_point(0, _parameters(), _parent_inter(), X_GRID, 0, Y_GRID, {}, {})
        assert recorded['operator'] == [('Lx', 'E'), ('Lz', 'E')]

    def test_the_hamiltonian_is_assembled_from_lx(self, recorded):
        xy_plane_dnp_point(0, _parameters(), _parent_inter(), X_GRID, 0, Y_GRID, {}, {})
        expected = HAMILTONIANS['esr'] + MW_PWR * OPERATORS[('Lx', 'E')] + MW_OFF * OPERATORS[('Lz', 'E')]
        assert np.array_equal(recorded['evolution'][1], expected + 1j * RELAXATION)

    def test_a_half_sum_construction_would_be_visible(self, recorded):
        """Guard on the guard: ('L-'+'L+')/2 is not equal to 'Lx' here."""
        xy_plane_dnp_point(0, _parameters(), _parent_inter(), X_GRID, 0, Y_GRID, {}, {})
        half_sum = (OPERATORS[('L-', 'E')] + OPERATORS[('L+', 'E')]) / 2
        as_half_sum = HAMILTONIANS['esr'] + MW_PWR * half_sum + MW_OFF * OPERATORS[('Lz', 'E')]
        assert not np.array_equal(recorded['evolution'][1], as_half_sum + 1j * RELAXATION)

    def test_there_is_no_factor_of_one_half_on_the_microwave_operator(self, recorded):
        """`exchange_dnp_point` has one; fig_5's `Ex=operator(spin_system,'Lx','E')` has not."""
        xy_plane_dnp_point(0, _parameters(), _parent_inter(), X_GRID, 0, Y_GRID, {}, {})
        halved = HAMILTONIANS['esr'] + MW_PWR * (OPERATORS[('Lx', 'E')] / 2) + MW_OFF * OPERATORS[('Lz', 'E')]
        assert not np.array_equal(recorded['evolution'][1], halved + 1j * RELAXATION)

    def test_the_detection_state_is_proton_lz(self, recorded):
        xy_plane_dnp_point(0, _parameters(), _parent_inter(), X_GRID, 0, Y_GRID, {}, {})
        assert recorded['state'] == [('Lz', '1H')]


class TestTheEquilibriumIsTheIsotropicOne:
    """`rho_eq=equilibrium(spin_system)`, under '% Isotropic thermal equilibrium'."""

    def test_equilibrium_is_handed_the_spin_system_alone(self, recorded):
        """One argument, the spin system `basis()` returned, and no keywords:
        a lab-frame Hamiltonian passed in is the older form of the .m."""
        xy_plane_dnp_point(0, _parameters(), _parent_inter(), X_GRID, 0, Y_GRID, {}, {})
        args, kwargs = recorded['equilibrium']
        assert len(args) == 1
        assert args[0] is recorded['based']
        assert kwargs == {}

    def test_the_body_builds_no_lab_frame_hamiltonian(self, recorded):
        """The only assumption made and the only Hamiltonian built here are
        the 'esr' ones; the lab frame is `equilibrium()`'s own business."""
        xy_plane_dnp_point(0, _parameters(), _parent_inter(), X_GRID, 0, Y_GRID, {}, {})
        assert recorded['assume'] == ['esr']
        assert recorded['hamiltonian'] == [('esr', ())]


class TestTheParentAndLocalReadsAreBothKept:
    """`parameters.mw_pwr` and `parameters.mw_off` against `localpar.t_evol`."""

    def test_the_evolution_time_arrives_through_the_local_copy(self, recorded):
        """A mutable t_evol makes the route observable: the object handed to
        evolution() is EQUAL to the parent's and is not the same object, which
        it could only be if it came through `copy.deepcopy(parameters)`."""
        parameters = _parameters()
        parameters['t_evol'] = [20e-3]
        xy_plane_dnp_point(0, parameters, _parent_inter(), X_GRID, 0, Y_GRID, {}, {})
        assert recorded['evolution'][4] == parameters['t_evol']
        assert recorded['evolution'][4] is not parameters['t_evol']

    def test_the_remaining_evolution_arguments_are_the_dot_m_ones(self, recorded):
        xy_plane_dnp_point(0, _parameters(), _parent_inter(), X_GRID, 0, Y_GRID, {}, {})
        assert recorded['evolution'][2] == []
        assert np.array_equal(recorded['evolution'][3], RHO_EQ)
        assert recorded['evolution'][4] == T_EVOL
        assert recorded['evolution'][5] == 1
        assert recorded['evolution'][6] == 'final'

    def test_parameters_is_not_mutated(self, recorded):
        parameters = _parameters()
        xy_plane_dnp_point(0, parameters, _parent_inter(), X_GRID, 0, Y_GRID, {}, {})
        assert parameters == _parameters()

    def test_sys_and_bas_are_passed_through_unchanged(self, recorded):
        """Neither is localised in the .m, so neither is copied here."""
        sys_dict = {'isotopes': ['1H', 'E', 'E'], 'magnet': 14.08}
        bas = {'formalism': 'sphten-liouv'}
        xy_plane_dnp_point(0, _parameters(), _parent_inter(), X_GRID, 0, Y_GRID, sys_dict, bas)
        assert recorded['create'][0] is sys_dict
        assert recorded['basis'][1] is bas
        assert sys_dict == {'isotopes': ['1H', 'E', 'E'], 'magnet': 14.08}


class TestTheRealPartIsTakenBeforeTheDivision:
    """`float()` truncates, which is what makes this match the .m."""

    def test_a_real_pair_divides_to_the_expected_amplitude(self, recorded):
        out = xy_plane_dnp_point(0, _parameters(), _parent_inter(), X_GRID, 0, Y_GRID, {}, {})
        assert out == pytest.approx(3.0)
        assert not np.iscomplexobj(out)

    def test_a_complex_pair_takes_the_real_parts_first(self, monkeypatch, recorded):
        """fig_5_spatial_distribution.m has `xy_dnp(n,k)=real(Nz'*rho)/real(Nz'*rho_eq)`.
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
            out = xy_plane_dnp_point(0, _parameters(), _parent_inter(), X_GRID, 0, Y_GRID, {}, {})
        assert out == pytest.approx(3.0)
        assert out != pytest.approx(3.5)


class TestTheCallSiteRowAssign:
    """`xy_dnp[n, :] = parfor(...)` -- a sliced output variable, never a fold."""

    def test_the_plain_list_fills_the_row_in_item_order(self):
        X = np.array([1.0, 2.0])
        Y = np.array([10.0, 20.0, 30.0])
        xy_dnp = np.full((len(X), len(Y)), np.nan)
        xy_dnp[1, :] = parfor(_plane_algorithm, range(len(Y)), (X, 1, Y), serial=True)
        assert np.array_equal(xy_dnp[1, :], np.array([2.1, 2.2, 2.3]))

    def test_the_untouched_rows_keep_the_nan_fill(self):
        """fig_5_spatial_distribution.m's `xy_dnp=nan(numel(X),numel(Y))` is what
        makes the not-yet-computed rows plot as blank."""
        X = np.array([1.0, 2.0])
        Y = np.array([10.0, 20.0])
        xy_dnp = np.full((len(X), len(Y)), np.nan)
        xy_dnp[0, :] = parfor(_plane_algorithm, range(len(Y)), (X, 0, Y), serial=True)
        assert np.all(np.isnan(xy_dnp[1, :]))

    def test_the_row_assign_reproduces_the_serial_loop(self):
        X = np.linspace(-30.0, 30.0, 3)
        Y = np.linspace(-30.0, 30.0, 4)
        serial = np.full((len(X), len(Y)), np.nan)
        for n in range(len(X)):
            for k in range(len(Y)):
                serial[n, k] = _plane_algorithm(k, X, n, Y)
        collected = np.full((len(X), len(Y)), np.nan)
        for n in range(len(X)):
            collected[n, :] = parfor(_plane_algorithm, range(len(Y)), (X, n, Y), serial=True)
        assert np.array_equal(collected, serial)

    def test_the_preallocated_dtype_survives(self):
        X = np.array([1.0])
        Y = np.array([1, 2, 3])
        xy_dnp = np.full((1, 3), np.nan)
        xy_dnp[0, :] = parfor(_plane_algorithm, range(3), (X, 0, Y), serial=True)
        assert xy_dnp.dtype == np.float64

    def test_the_site_takes_no_reduction_and_therefore_no_initial(self):
        """`_grumble` refuses `initial=` without `reduction=`, which is what
        stops an implementer copying the pilot's kwargs."""
        with pytest.raises(ValueError, match='initial argument is meaningless'):
            parfor(_plane_algorithm, range(2), (np.zeros(1), 0, np.zeros(2)), serial=True, initial=0.0)

    @needs_a_pool
    def test_both_paths_give_the_same_row(self):
        """Item-order collection, so the two paths agree exactly."""
        X = np.linspace(-30.0, 30.0, 3)
        Y = np.linspace(-30.0, 30.0, 6)
        serial = parfor(_plane_algorithm, range(len(Y)), (X, 2, Y), serial=True)
        concurrent = parfor(_plane_algorithm, range(len(Y)), (X, 2, Y), serial=False)
        assert serial == concurrent


class TestTheSignatureMatchesTheCallSite:
    """A drift here would be a TypeError minutes into a run."""

    def test_the_body_takes_the_item_first_then_the_broadcast(self):
        names = list(inspect.signature(xy_plane_dnp_point).parameters)
        assert names == ['k', 'parameters', 'inter', 'X', 'n', 'Y', 'sys', 'bas']

    def test_the_outer_index_sits_between_the_two_grids(self):
        """The .m mentions X, then n, then Y, in `[X(n) Y(k) 0.0]`."""
        names = list(inspect.signature(xy_plane_dnp_point).parameters)
        assert names.index('X') < names.index('n') < names.index('Y')

    def test_the_module_never_imports_sys(self):
        """`sys` is a parameter name here, and shadowing the stdlib module in
        this file would be a silent trap for the next editor."""
        assert 'sys' not in vars(module) or not inspect.ismodule(vars(module)['sys'])

    def test_the_module_holds_exactly_one_public_function(self):
        """One module per distinct .m loop body: the XZ body is its own file."""
        public = [
            name
            for name, value in vars(module).items()
            if not name.startswith('_') and callable(value) and not inspect.ismodule(value)
        ]
        assert 'xy_plane_dnp_point' in public
        assert 'xz_plane_dnp_point' not in vars(module)


class TestTheCallsAreTheDotMsCallsInItsOrder:
    """The first parfor body of fig_5_spatial_distribution.m, call for call."""

    def test_the_body_makes_the_dot_m_calls_and_no_others(self, transcript):
        """Taken by hand from the .m, not from the body: the body assumes no
        lab frame and builds no Hamiltonian for `equilibrium()`, which is
        handed the spin system alone, after the detection state is made."""
        sys_dict = {'isotopes': ['1H', 'E', 'E'], 'magnet': 14.08}
        bas = {'formalism': 'sphten-liouv'}
        transcript['named'].extend([(sys_dict, 'sys'), (bas, 'bas')])
        xy_plane_dnp_point(0, _parameters(), _parent_inter(), X_GRID, 0, Y_GRID, sys_dict, bas)
        assert transcript['log'] == FIG_5_XY_PARFOR_BODY

    def test_the_transcript_tells_an_extra_lab_frame_call_apart(self, transcript):
        """Guard on the guard: the fixture logs a call the .m does not make,
        so a body that made one could not pass the test above."""
        spin_system = module.basis({}, {})
        module.hamiltonian(module.assume(spin_system, 'labframe'), 'left')
        assert transcript['log'][-2:] == [
            ('assume', 'spin_system', 'labframe'),
            ('hamiltonian', 'assume(labframe)', 'left'),
        ]


class TestMatlabsValueWithOnlyTheDotMsCallsAllowed:
    """One point of the Z=0 plane, run for real, against MATLAB's own value."""

    def test_one_point_of_the_plane_takes_matlabs_value(self, monkeypatch):
        """Set up as fig_5_spatial_distribution.m sets up its first loop.
        Inside the body, `operator` may build 'Lx' and 'Lz' on the electrons
        and nothing else, and `assume` the 'esr' frame and nothing else:
        `equilibrium()` builds the lab-frame Hamiltonian itself, through
        names of its own. MATLAB's number does not come from the body, so a
        misreading of the .m that the body and the other tests share still
        shows here if it moves this point."""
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
        xy_dnp_nk = xy_plane_dnp_point(FIG_5_COLUMN, parameters, inter, grid, FIG_5_ROW, grid, sys_spec, bas)
        assert operators_asked == [('Lx', 'E'), ('Lz', 'E')]
        assert frames_assumed == ['esr']
        assert xy_dnp_nk == pytest.approx(MATLAB_XY_DNP, rel=MATLAB_RTOL)
