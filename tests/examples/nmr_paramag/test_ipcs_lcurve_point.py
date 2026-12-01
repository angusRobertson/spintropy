"""Contract tests for examples/nmr_paramag/ipcs_lcurve_point.py.

This module exists for one reason: a `parfor` body cannot live inside an
example, because a runner may exec an example into a bare dict that never
enters sys.modules, so a def in it has no importable qualified name and
pickle cannot find it. So the first property that matters is not what the
body computes -- `ipcs()` is tested elsewhere, and one solve is an L-BFGS-B
minimisation on a 64**3 or 128**3 grid -- but that the body and everything
the call site broadcasts to it **survive the transport parfor needs**.

The second property is the division this body owns, and it is the one that
would be expensive to get wrong. All five .m files divide reg by lam INSIDE
the loop and nowhere else: each calls `lcurve(lam,err,reg,'log')`. lcurve.m
documents reg as "the regularisation functional itself, not the penalty term
of the error functional: when the optimiser reports lam*||L*x||^2, divide it
by lam once before calling this function". Dividing twice moves an L-curve
ORDINATE by a factor of lam over four decades of lam -- reg is the y
coordinate, since lcurve.m plots plot(err,reg) under
kxlabel('least squares error') and kylabel('regularisation error') -- so the
single division is asserted directly off the call-site source at all five
sites and cannot drift back.

The load-bearing claims:

- the body pickles by qualified name, which is the whole point of the file;
- the broadcast the examples build pickles too;
- the tuple is (err_n, reg_n) in that order, the sixth ipcs() output is divided
  by lam[n] and the fourth is not, and the fifth is discarded;
- the division is bit-for-bit what the serial two-step store-then-divide gave;
- the grid edge each call site pins is 64 four times and 128 once, and it
  reaches ipcs() whole;
- the write-back loop each of the five Python sites adds takes the
  tuple apart in field order and indexes into the .m preallocation, which is
  the second place the (err, reg) order can be lost and the only place the
  preallocation can be thrown away;
- no site divides a second time at the lcurve call -- the body's division is
  the only one, at all five;
- no call site passes reduction= or initial=, which _grumble would refuse;
- both paths return the same pairs in the same order;
- a lambda written in the body's place is still refused -- the guard on the
  premise.

Coverage: the transport contract, the tuple order, the division, the
call-site constants and the call-site write-back.
"""

from __future__ import annotations

import ast
import pickle
from pathlib import Path

import numpy as np
import pytest

from conftest import needs_a_pool
from spintropy import parfor
from spintropy.examples.nmr_paramag import ipcs_lcurve_point as module
from spintropy.examples.nmr_paramag.ipcs_lcurve_point import ipcs_lcurve_point
from spintropy.kernel.utilities import parallel

EXAMPLES = Path(__file__).resolve().parents[3] / 'src' / 'spintropy' / 'examples' / 'nmr_paramag'

# The four carb_anh sites and the one calbindin site, with the two literals the
# .m fixes at each: the ipcs grid edge and the hard parfor item count.
# s166c_lcurve.m has `parfor n=1:30` over `ipcs(parameters,64,lam(n))`, and
# tm_1igv_lcurve.m `parfor n=1:15` over `ipcs(parameters,128,lam(n))`.
CARB_ANH = (
    'carb_anh/s166c_lcurve.py',
    'carb_anh/s217c_lcurve.py',
    'carb_anh/s220c_lcurve.py',
    'carb_anh/s50c_lcurve.py',
)
CALBINDIN = 'calbindin/tm_1igv_lcurve.py'
SITES = {site: (64, 30) for site in CARB_ANH} | {CALBINDIN: (128, 15)}

# Discarded outputs of the fake ipcs(), chosen so that returning the wrong one
# cannot coincide with returning the right one at any lam in either scan.
FAKE_REG_A = 999.0


def _fake_reg_b(lam_value):
    """An awkward float64, so an inexact division cannot hide behind a round one."""
    return np.float64(0.1) * np.sqrt(lam_value)


def _fake_err(lam_value):
    """A value distinguishable from reg_b at every lam, so a swap is visible."""
    return np.float64(1.7) * lam_value + 5.0


def _parameters():
    """The shape of the dict the carb_anh sites build, with small arrays."""
    return {
        'plot': [],
        'equation': 'kuprov',
        'box_cent': np.array([-14.0, -3.6, -11.0]),
        'box_size': np.array([50.0, 50.0, 50.0]),
        'margins': 50 * np.ones(6),
        'confine': np.array([2.0, 12.0]),
        'sharpen': 0.0,
        'xyz_all': np.zeros((4, 3)),
        'expt_pcs': np.zeros(3),
        'xyz': np.zeros((3, 3)),
        'chi': np.eye(3),
        'gpu': 1,
    }


def _point_algorithm(n, parameters, grid_size, lam):
    """Stand-in for the real body: the same tuple shape, without a solve."""
    return float(lam[n]), float(grid_size) / lam[n]


def _complex_point_algorithm(n, parameters, grid_size, lam):
    """A stand-in whose err_n has gone complex -- what the preallocation catches."""
    return complex(lam[n], 1.0), float(grid_size) / lam[n]


def _source_tree(site):
    return ast.parse((EXAMPLES / site).read_text(encoding='utf-8'), str(EXAMPLES / site))


def _sole_call(tree, name):
    """The one call to `name` in this file, or a failure naming the count."""
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == name
    ]
    assert len(calls) == 1, f'expected exactly one {name}() call, found {len(calls)}'
    return calls[0]


def _sole_write_back(tree):
    """The one `for ... in enumerate(results)` loop in this file."""
    loops = [
        node for node in ast.walk(tree) if isinstance(node, ast.For) and ast.unparse(node.iter) == 'enumerate(results)'
    ]
    assert len(loops) == 1, f'expected exactly one enumerate(results) loop, found {len(loops)}'
    return loops[0]


def _bindings_of(tree, name):
    """Every statement binding the bare `name`, ignoring `name[n] = ...` which is not a rebind.

    Annotated assignments count, so adding a type annotation to a preallocation
    is not mistaken for deleting it.
    """
    bindings = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and [ast.unparse(target) for target in node.targets] == [name]:
            bindings.append(node)
        elif isinstance(node, ast.AnnAssign) and node.value is not None and ast.unparse(node.target) == name:
            bindings.append(node)
    return bindings


@pytest.fixture
def recorded(monkeypatch):
    """Run the body with `ipcs` replaced, recording what it was handed."""

    seen = {}

    def fake_ipcs(parameters, npoints, lam_value):
        seen['ipcs'] = (parameters, npoints, lam_value)
        return ('cube', 'ranges', 'pred_pcs', _fake_err(lam_value), FAKE_REG_A, _fake_reg_b(lam_value))

    monkeypatch.setattr(module, 'ipcs', fake_ipcs)
    return seen


class TestTheBodyCrossesToAWorker:
    """The reason the file exists at all."""

    def test_the_body_pickles_by_name(self):
        assert pickle.loads(pickle.dumps(ipcs_lcurve_point)) is ipcs_lcurve_point

    def test_it_is_module_level_and_not_a_closure(self):
        """A closure would pickle nowhere; parfor refuses them by contract."""
        assert ipcs_lcurve_point.__qualname__ == 'ipcs_lcurve_point'
        assert ipcs_lcurve_point.__closure__ is None

    @pytest.mark.parametrize('grid_size', [64, 128])
    def test_the_example_broadcast_survives_the_refusal_check(self, grid_size):
        """The exact tuple the call sites hand parfor, with small arrays."""
        broadcast = (_parameters(), grid_size, 10.0 ** np.linspace(-2.0, 2.0, 30))
        assert parallel._refuse_unpicklable(ipcs_lcurve_point, broadcast)

    def test_a_lambda_in_that_slot_is_still_refused(self):
        """Guard on the premise: the ban this module exists to satisfy is live."""
        broadcast = ({'equation': lambda parameters: None}, 64, np.ones(3))
        with pytest.raises(parallel.ParforLambdaError) as caught:
            parallel._refuse_unpicklable(ipcs_lcurve_point, broadcast)
        assert 'must be picklable' in str(caught.value)


class TestTheTupleAndTheDivision:
    """`[~,~,~,err(n),~,reg(n)]=ipcs(...); reg(n)=reg(n)/lam(n);` and nothing else."""

    def test_the_pair_is_err_then_reg(self, recorded):
        lam = np.array([2.0, 4.0, 8.0])
        err_n, reg_n = ipcs_lcurve_point(1, _parameters(), 64, lam)
        assert err_n == _fake_err(4.0)
        assert reg_n == _fake_reg_b(4.0) / 4.0

    def test_the_fourth_output_is_not_divided(self, recorded):
        """Only reg(n) is divided. Dividing err too would tilt the whole L-curve."""
        lam = np.array([2.0, 4.0, 8.0])
        err_n, _ = ipcs_lcurve_point(2, _parameters(), 64, lam)
        assert err_n == _fake_err(8.0)
        assert err_n != _fake_err(8.0) / 8.0

    def test_the_fifth_output_is_discarded(self, recorded):
        """reg_a is the contrast penalty; the .m throws it away with a tilde."""
        lam = np.array([2.0, 4.0, 8.0])
        err_n, reg_n = ipcs_lcurve_point(0, _parameters(), 64, lam)
        assert err_n != FAKE_REG_A
        assert reg_n != FAKE_REG_A
        assert reg_n != FAKE_REG_A / 2.0

    def test_the_division_matches_the_serial_two_step_exactly(self, recorded):
        """Arithmetic neutrality, asserted rather than assumed.

        Today's call site stores reg_b into a float64 array and then divides
        that element in place; the body divides first and the call site stores
        the quotient. Both are IEEE doubles, so the two orders must agree bit
        for bit -- `array_equal`, not `allclose`.
        """
        lam = 10.0 ** np.linspace(-2.0, 2.0, 30)

        two_step = np.zeros(30)
        for n in range(30):
            two_step[n] = _fake_reg_b(lam[n])
            two_step[n] = two_step[n] / lam[n]

        migrated = np.zeros(30)
        for n in range(30):
            _, reg_n = ipcs_lcurve_point(n, _parameters(), 64, lam)
            migrated[n] = reg_n

        assert np.array_equal(two_step, migrated)

    def test_the_grid_edge_reaches_ipcs_whole(self, recorded):
        """`ipcs(parameters,64,lam(n))`: the second argument is the grid edge."""
        ipcs_lcurve_point(0, _parameters(), 128, np.array([2.0, 4.0]))
        assert recorded['ipcs'][1] == 128

    def test_lam_is_indexed_in_the_body_not_passed_whole(self, recorded):
        """The .m broadcasts lam and writes lam(n) inside the loop."""
        lam = np.array([2.0, 4.0, 8.0])
        ipcs_lcurve_point(2, _parameters(), 64, lam)
        assert recorded['ipcs'][2] == 8.0
        assert np.ndim(recorded['ipcs'][2]) == 0

    def test_the_solve_and_the_division_use_the_same_lam_element(self, recorded):
        """An off-by-one between the two would be invisible in the L-curve shape."""
        lam = np.array([2.0, 4.0, 8.0])
        _, reg_n = ipcs_lcurve_point(1, _parameters(), 64, lam)
        assert recorded['ipcs'][2] == 4.0
        assert reg_n == _fake_reg_b(4.0) / 4.0

    def test_parameters_reaches_ipcs_untouched(self, recorded):
        """ipcs() only reads the dict, so the body must not copy or alter it."""
        parameters = _parameters()
        before = dict(parameters)
        ipcs_lcurve_point(0, parameters, 64, np.array([2.0, 4.0]))
        assert recorded['ipcs'][0] is parameters
        assert list(parameters) == list(before)
        assert all(parameters[key] is before[key] for key in before)


class TestTheCallSites:
    """The five sites, read off their own source. No example is run."""

    @pytest.mark.parametrize('site', SITES)
    def test_the_loop_is_a_parfor_over_this_body(self, site):
        call = _sole_call(_source_tree(site), 'parfor')
        assert ast.unparse(call.args[0]) == 'ipcs_lcurve_point'

    @pytest.mark.parametrize('site', SITES)
    def test_the_broadcast_pins_this_sites_grid_edge(self, site):
        """64 at the four carb_anh sites, 128 at the calbindin one."""
        grid_size, _ = SITES[site]
        broadcast = _sole_call(_source_tree(site), 'parfor').args[2]
        assert isinstance(broadcast, ast.Tuple)
        assert [ast.unparse(element) for element in broadcast.elts] == ['parameters', str(grid_size), 'lam']

    @pytest.mark.parametrize('site', SITES)
    def test_the_item_range_mirrors_the_m_literal(self, site):
        """`parfor n=1:30` and `parfor n=1:15` are hard literals in the .m."""
        _, n_items = SITES[site]
        call = _sole_call(_source_tree(site), 'parfor')
        assert ast.unparse(call.args[1]) == f'range({n_items})'

    @pytest.mark.parametrize('site', SITES)
    def test_no_site_passes_reduction_or_initial(self, site):
        """An index-assign takes neither; _grumble refuses initial without reduction."""
        call = _sole_call(_source_tree(site), 'parfor')
        assert [keyword.arg for keyword in call.keywords] == []

    @pytest.mark.parametrize('site', SITES)
    def test_the_site_no_longer_calls_ipcs_itself(self, site):
        """The solve moved into the body; a leftover call would run it twice."""
        tree = _source_tree(site)
        direct = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'ipcs'
        ]
        assert direct == []

    @pytest.mark.parametrize('site', SITES)
    def test_the_write_back_unpacks_in_field_order_and_indexes_in(self, site):
        """`[~,~,~,err(n),~,reg(n)]=ipcs(...)`: err is the FOURTH output, reg the SIXTH.

        The body returns them in that order and the tuple is taken apart again
        here, so this loop is the second place the order can be lost -- and
        losing it is silent. `err[n] = reg_n; reg[n] = err_n` still runs, still
        prints an S and still captures it, but `lcurve(lam, err, reg, mode)`
        then gets (lam, reg_b/lam, err_ls/lam) where it should get
        (lam, err_ls, reg_b/lam**2): each slot holds the other's quantity and a
        power of lam belonging to neither.
        """
        loop = _sole_write_back(_source_tree(site))
        assert ast.unparse(loop.target) == '(n, (err_n, reg_n))'
        assert [ast.unparse(statement) for statement in loop.body] == ['err[n] = err_n', 'reg[n] = reg_n']
        assert loop.orelse == []

    @pytest.mark.parametrize('site', SITES)
    def test_the_write_back_iterates_what_parfor_returned(self, site):
        """`enumerate(results)` is the right loop only if `results` is parfor's list, untouched.

        parfor collects in item order, which is what makes `enumerate` correct.
        Anything reordering or filtering the list between the call and the loop
        -- a `sorted()`, a rebind -- breaks that without breaking anything a
        reader would notice, so `results` is bound once and the parfor call is
        inside that binding.
        """
        tree = _source_tree(site)
        bindings = _bindings_of(tree, 'results')
        assert len(bindings) == 1, f'results is bound {len(bindings)} times at {site}, expected once'
        assert _sole_call(tree, 'parfor') in ast.walk(bindings[0].value)

    @pytest.mark.parametrize('site', SITES)
    def test_each_result_array_is_preallocated_once_and_never_rebound(self, site):
        """`err=zeros(1,30); reg=zeros(1,30);` in s166c_lcurve.m, `1,15` in tm_1igv_lcurve.m.

        `err = np.array([pair[0] for pair in results])` computes the same
        numbers today and lets the dtype follow the results tomorrow, which is
        exactly what the .m preallocation does not do. So each bare name is
        bound once, to the preallocation, and every later write goes through an
        index.
        """
        _, n_items = SITES[site]
        tree = _source_tree(site)
        for name in ('err', 'reg'):
            bindings = _bindings_of(tree, name)
            assert len(bindings) == 1, f'{name} is bound {len(bindings)} times at {site}, expected once'
            assert ast.unparse(bindings[0].value) == f'np.zeros({n_items})'

    @pytest.mark.parametrize('site', SITES)
    def test_the_preallocation_precedes_the_write_back(self, site):
        """Indexing into an array bound after the loop would be a NameError, not a wrong number."""
        tree = _source_tree(site)
        loop = _sole_write_back(tree)
        for name in ('err', 'reg'):
            assert _bindings_of(tree, name)[0].lineno < loop.lineno

    @pytest.mark.parametrize('site', SITES)
    def test_no_call_site_divides_reg_by_lam_a_second_time(self, site):
        """`lcurve(lam,err,reg,'log')` in s166c_lcurve.m and in all four of its twins.

        lcurve.m says why in its parameter block: `reg` is the
        regularisation functional itself, not the penalty term, and
        `lam*||L*x||^2` is to be divided by lam ONCE before the call. The
        body does that division. A second one here is one too many.

        If this assertion ever has to be relaxed, read the .m first.
        """
        call = _sole_call(_source_tree(site), 'lcurve')
        assert [ast.unparse(argument) for argument in call.args] == ['lam', 'err', 'reg', "'log'"]
        assert not isinstance(call.args[2], ast.BinOp)


class TestTheCallSiteUnpack:
    """Two sliced .m outputs become one tuple, unpacked in item order.

    These run the unpack pattern; they do not read the five shipped files. What
    each site actually spells is asserted off its own source in
    TestTheCallSites -- test_the_write_back_unpacks_in_field_order_and_indexes_in
    and its two companions.
    """

    def test_each_pair_is_written_to_its_own_index(self):
        """The pattern in the abstract: distinguishable arrays, so a swap shows."""
        lam = 10.0 ** np.linspace(-2.0, 2.0, 30)
        err = np.zeros(30)
        reg = np.zeros(30)

        results = parfor(_point_algorithm, range(30), ({}, 64, lam), serial=True)
        for n, (err_n, reg_n) in enumerate(results):
            err[n] = err_n
            reg[n] = reg_n

        assert np.array_equal(err, lam)
        assert np.array_equal(reg, 64.0 / lam)

    def test_the_results_arrive_in_item_order(self):
        """`enumerate` is only correct because parfor collects in item order."""
        lam = 10.0 ** np.linspace(-1.5, 1.0, 15)
        results = parfor(_point_algorithm, range(15), ({}, 128, lam), serial=True)
        assert results == [_point_algorithm(n, {}, 128, lam) for n in range(15)]

    def test_a_complex_result_is_refused_by_the_indexed_write_back(self):
        """Why the call sites index in rather than rebinding, driven through parfor.

        `err = np.array(parfor(...))` would let the dtype follow the results.
        Indexing into the .m preallocation keeps float64, so an unexpected
        complex return raises at the write-back instead of being silently
        retained. Both halves are shown against the same real parfor output --
        the pairs a body actually returned, not a hand-written literal.
        """
        lam = 10.0 ** np.linspace(-2.0, 2.0, 30)
        err = np.zeros(30)
        reg = np.zeros(30)

        results = parfor(_complex_point_algorithm, range(30), ({}, 64, lam), serial=True)

        with pytest.raises(TypeError):
            for n, (err_n, reg_n) in enumerate(results):
                err[n] = err_n
                reg[n] = reg_n

        assert err.dtype == np.float64
        assert np.array([pair[0] for pair in results]).dtype == np.complex128

    @needs_a_pool
    def test_both_paths_return_the_same_pairs(self):
        """Item-order collection, so the two paths agree exactly, not approximately."""
        lam = 10.0 ** np.linspace(-2.0, 2.0, 30)
        serial = parfor(_point_algorithm, range(30), ({}, 64, lam), serial=True)
        concurrent = parfor(_point_algorithm, range(30), ({}, 64, lam), serial=False)
        assert serial == concurrent


class TestTheSignatureMatchesTheCallSite:
    """A drift here would be a TypeError minutes into a solve."""

    def test_the_body_takes_the_item_first_then_the_broadcast(self):
        import inspect

        names = list(inspect.signature(ipcs_lcurve_point).parameters)
        assert names == ['n', 'parameters', 'grid_size', 'lam']

    def test_the_module_holds_exactly_one_public_function(self):
        """One function per distinct .m loop-body text, and two absences.

        `parfor` must not be here: a body that built a pool of its own would be
        a nested parfor written by hand. `lcurve` must not be here either --
        the L-curve analysis belongs at the call sites, which is where all
        five .m files put it.
        """
        public = [name for name in vars(module) if not name.startswith('_') and callable(vars(module)[name])]
        assert 'ipcs_lcurve_point' in public
        assert len(public) == 2
        assert 'parfor' not in vars(module)
        assert 'lcurve' not in vars(module)
