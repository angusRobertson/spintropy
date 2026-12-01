"""Contract tests for examples/fundamentals/dcm_to_wigner.py.

This module exists for one reason: a `parfor` body cannot live inside an
example, because a runner may exec an example into a bare dict that never
enters sys.modules, so a def in it has no importable qualified name and pickle
cannot find it. So the first property that matters is that the body and
everything the four call sites broadcast to it **survive the transport
parfor needs**.

The second property is the one that matters most here. A
direction-cosine-matrix to Wigner-D conversion is exactly the kind of body
where a transposed or conjugated convention hides inside an agreement band,
and the merge here is the largest in the fundamentals group -- four call
sites, one body. The .m loop text is byte-identical in
correlation_function_{1,2,3,4}.m, so the body is asserted against a
re-transliteration of that text rather than against the Python,
and the assertion is proved sharp enough to see any of the eight near-misses
a DCM-to-Wigner body admits: the output transposed, conjugated or both, the
INPUT transposed, and each of the five non-identity permutations of the
(alp, bet, gam) triple.

The third property is the index-assign. `W` is the .m's
`zeros([2*L+1, 2*L+1, npoints],'like',1i)`: the step index is the THIRD axis
and the dtype is fixed by the preallocation. `np.array(parfor(...))` would
put the step index FIRST and let the results choose the dtype, and the
downstream `W[k, m, :]` would then read a block of one step instead of one
matrix element across the whole trajectory.

That third property lives in the four **call sites**, not in this body, and
nothing that exercises the body can see a call site that was tidied. The four
examples are 1e5-point Monte-Carlo runs that no test tier runs, so
`TestTheFourCallSitesKeepTheIndexAssign` reads their source and asserts the
shape the four `KEEP:` tags exist to preserve. It is a structural guard and is
labelled as one: it proves the statements are still there, not that they
produce a particular number. The numbers are the business of the tests above
it.

The load-bearing claims:

- the body pickles by qualified name, which is the whole point of the file;
- the broadcast the examples build pickles too;
- the body is `wigner(L, *dcm2euler(DCMT[:, :, n]))` and nothing else -- no
  transpose of the input, no transpose or conjugation of the output, no
  reordering of the (alp, bet, gam) triple, at either rank;
- the rank is a broadcast VALUE, so L=2 (correlation_function_1 to _3) and
  L=4 (correlation_function_4) both work from one body;
- the item index selects the step, so a shuffled collection is visible;
- the body does not write through the view it takes into the broadcast;
- the collected list is in item order and the refill reproduces the serial
  loop exactly, on both paths;
- all four call sites bind `W` exactly once, from the complex preallocation
  with `npoints` on the third axis, refill it with `W[:, :, n] = wigners[n]`,
  and read it back as `W[k, m, :]` -- the consumer that makes the axis order
  load-bearing;
- all four broadcast `(DCMT, L)`, which is this body's own parameter list
  after the item, and none of them takes `reduction=` or `initial=`;
- `progress=` is passed by correlation_function_1 and by no other site;
- a lambda written in the body's place is still refused.

Coverage: the transport contract, the loop text and the index-assign.
"""

from __future__ import annotations

import ast
import inspect
import itertools
import pickle
from pathlib import Path

import numpy as np
import pytest

from conftest import needs_a_pool
from spintropy import dcm2euler, euler2dcm, parfor, wigner
from spintropy.examples.fundamentals import dcm_to_wigner as module
from spintropy.examples.fundamentals.dcm_to_wigner import dcm_to_wigner
from spintropy.kernel.utilities import parallel

# Four orientations, pairwise distinct, with beta well away from 0 and pi
# where recovering Euler angles from a DCM is ill-posed (dcm2euler's own
# note). The examples build their trajectory by a Monte-Carlo random walk;
# what the body needs is a valid 3x3xN stack of rotations, and these are
# reproducible where a random walk is not.
ANGLES = [
    (0.3, 0.7, 1.1),
    (1.7, 1.2, 0.4),
    (2.9, 2.0, 5.1),
    (4.4, 1.5, 3.3),
]

# The two ranks the four call sites use: L=2 in correlation_function_1 to _3, L=4 in correlation_function_4
RANKS = [2, 4]

# The four examples that call this body. correlation_function_5 is not a site:
# correlation_function_5.m contains neither `parfor` nor `dcm2euler`.
CALL_SITES = (
    'correlation_function_1',
    'correlation_function_2',
    'correlation_function_3',
    'correlation_function_4',
)

_FUNDAMENTALS = Path(module.__file__).parent


def _trajectory():
    """A 3x3xN DCM trajectory of the shape the four examples build."""
    DCMT = np.zeros((3, 3, len(ANGLES)))
    for n, (alp, bet, gam) in enumerate(ANGLES):
        DCMT[:, :, n] = euler2dcm(alp, bet, gam)
    return DCMT


def _reference(DCMT, n, L):
    """The .m loop body, re-transliterated here rather than imported.

    The body of correlation_function_1.m's `parfor` loop, written out again so that a slip in the
    module's argument order or rank cannot be reproduced by the yardstick.
    """
    dcm = DCMT[:, :, n]
    alp, bet, gam = dcm2euler(dcm)
    return wigner(L, alp, bet, gam)


def _serial_trajectory(DCMT, L):
    """`W` as the .m's loop fills it, run serially."""
    W = np.zeros((2 * L + 1, 2 * L + 1, DCMT.shape[2]), dtype=complex)
    for n in range(DCMT.shape[2]):
        W[:, :, n] = _reference(DCMT, n, L)
    return W


def _call_site_ast(name):
    """The parsed source of one of the four call sites.

    Parsed, not imported and certainly not run: these examples are 1e5-point
    Monte-Carlo simulations. What the call-site tests check is therefore the
    SHAPE of the statements the `KEEP:` tags mark, which is exactly what a
    tidy would destroy and what no test of the body can see.
    """
    return ast.parse((_FUNDAMENTALS / f'{name}.py').read_text(encoding='utf-8'))


def _bindings_of(tree, name):
    """Every value node assigned to a bare `name` in the module."""
    return [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets)
    ]


def _calls_to(tree, name):
    """Every call of a bare function `name` in the module."""
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == name
    ]


def _writes_to(tree, name):
    """Every `name[...] = ...` subscript target in the module."""
    return [
        target
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name) and target.value.id == name
    ]


def _reads_of(tree, name):
    """Every `name[...]` subscript that is read rather than assigned into."""
    assigned = {id(target) for target in _writes_to(tree, name)}
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Name)
        and node.value.id == name
        and id(node) not in assigned
    ]


def _axes(subscript):
    """The axis tokens of a subscript: `'slice'`, a bare name, or `'?'`."""
    index = subscript.slice
    parts = index.elts if isinstance(index, ast.Tuple) else [index]
    tokens = []
    for part in parts:
        if isinstance(part, ast.Slice):
            tokens.append('slice')
        elif isinstance(part, ast.Name):
            tokens.append(part.id)
        else:
            tokens.append('?')
    return tuple(tokens)


class TestTheBodyCrossesToAWorker:
    """The reason the file exists at all."""

    def test_the_body_pickles_by_name(self):
        assert pickle.loads(pickle.dumps(dcm_to_wigner)) is dcm_to_wigner

    def test_it_is_module_level_and_not_a_closure(self):
        """A closure would pickle nowhere; parfor refuses them by contract."""
        assert dcm_to_wigner.__qualname__ == 'dcm_to_wigner'
        assert dcm_to_wigner.__closure__ is None

    def test_the_example_broadcast_survives_the_refusal_check(self):
        """The exact tuple the four examples hand parfor: (DCMT, L)."""
        assert parallel._refuse_unpicklable(dcm_to_wigner, (_trajectory(), 2))

    def test_a_lambda_in_that_slot_is_still_refused(self):
        """Guard on the premise: the ban this module exists to satisfy is live."""
        with pytest.raises(parallel.ParforLambdaError) as caught:
            parallel._refuse_unpicklable(dcm_to_wigner, (_trajectory(), lambda L: L))
        assert 'functools.partial' in str(caught.value)


class TestTheBodyIsTheMatlabLoopText:
    """Where a transposed or conjugated Wigner convention would hide."""

    @pytest.mark.parametrize('L', RANKS)
    @pytest.mark.parametrize('n', range(len(ANGLES)))
    def test_it_equals_the_re_transliterated_m_body(self, n, L):
        DCMT = _trajectory()
        assert np.array_equal(dcm_to_wigner(n, DCMT, L), _reference(DCMT, n, L))

    @pytest.mark.parametrize('L', RANKS)
    @pytest.mark.parametrize('n', range(len(ANGLES)))
    def test_that_equality_would_see_a_transpose_a_conjugation_or_a_permutation(self, n, L):
        """Guard on the test above, at every fixture orientation and both
        ranks. `array_equal` against the reference only discriminates if the
        reference is unequal to each near-miss, so each is checked here.

        The input transpose is not hypothetical: `dcm2euler` is called on a
        transposed matrix two files away, as `dcm2euler(R')` and
        `dcm2euler(rkd')` in examples/giant_spin/nuclear_relaxation_1.m,
        while all four `.m` files here write `dcm2euler(squeeze(DCMT(:,:,n)))`
        with no transpose.
        """
        DCMT = _trajectory()
        w = dcm_to_wigner(n, DCMT, L)

        # the output, transposed or conjugated or both
        assert not np.array_equal(w, w.T)
        assert not np.array_equal(w, np.conj(w))
        assert not np.array_equal(w, np.conj(w).T)

        # the input, transposed
        assert not np.array_equal(w, wigner(L, *dcm2euler(DCMT[:, :, n].T)))

        # the (alp, bet, gam) triple, permuted all five other ways
        triple = dcm2euler(DCMT[:, :, n])
        for order in itertools.permutations(range(3)):
            if order == (0, 1, 2):
                continue
            assert not np.array_equal(w, wigner(L, *(triple[j] for j in order)))

    def test_the_indexed_step_is_the_one_converted(self):
        """`squeeze(DCMT(:,:,n))` -- step n, not the whole trajectory and not
        step 0. A body that ignored the item would return the same matrix at
        every step and the correlation function would be flat."""
        DCMT = _trajectory()
        converted = [dcm_to_wigner(n, DCMT, 2) for n in range(len(ANGLES))]
        for n, w in enumerate(converted):
            assert np.array_equal(w, _reference(DCMT, n, 2))
        for n in range(1, len(converted)):
            assert not np.array_equal(converted[n], converted[0])

    def test_it_does_not_write_through_the_view_into_the_broadcast(self):
        """`DCMT[:, :, n]` is a VIEW, not a copy. parfor's contract forbids a
        body from mutating the broadcast, and on the SERIAL path the view is
        into the example's own live trajectory."""
        DCMT = _trajectory()
        before = DCMT.copy()
        for n in range(len(ANGLES)):
            dcm_to_wigner(n, DCMT, 2)
        assert np.array_equal(DCMT, before)


class TestTheRankIsABroadcastValue:
    """One body, two ranks: the only thing that separates _4 from _1 to _3."""

    @pytest.mark.parametrize('L', RANKS)
    def test_the_output_is_square_of_side_two_L_plus_one(self, L):
        DCMT = _trajectory()
        w = dcm_to_wigner(0, DCMT, L)
        assert w.shape == (2 * L + 1, 2 * L + 1)

    @pytest.mark.parametrize('L', RANKS)
    def test_the_output_is_complex(self, L):
        """`zeros(...,'like',1i)` in all four .m files: a real body output
        would make every plotted correlation function real by construction."""
        DCMT = _trajectory()
        assert np.iscomplexobj(dcm_to_wigner(0, DCMT, L))

    def test_the_rank_is_not_hard_coded(self):
        """correlation_function_4.m sets L=4 where the other three set
        L=2, and the loop text is byte-identical, so the rank must be read
        from the broadcast."""
        DCMT = _trajectory()
        assert dcm_to_wigner(0, DCMT, 2).shape != dcm_to_wigner(0, DCMT, 4).shape


class TestTheCallSiteIsAnIndexAssign:
    """`W(:,:,n)=...` becomes a plain list plus a refill, not a reduction."""

    def test_the_collected_list_is_in_item_order(self):
        DCMT = _trajectory()
        collected = parfor(dcm_to_wigner, range(DCMT.shape[2]), (DCMT, 2), serial=True)
        assert len(collected) == DCMT.shape[2]
        for n, w in enumerate(collected):
            assert np.array_equal(w, _reference(DCMT, n, 2))

    @pytest.mark.parametrize('L', RANKS)
    def test_the_refill_reproduces_the_serial_loop(self, L):
        DCMT = _trajectory()
        W = np.zeros((2 * L + 1, 2 * L + 1, DCMT.shape[2]), dtype=complex)
        wigners = parfor(dcm_to_wigner, range(DCMT.shape[2]), (DCMT, L), serial=True)
        for n in range(DCMT.shape[2]):
            W[:, :, n] = wigners[n]
        assert np.array_equal(W, _serial_trajectory(DCMT, L))

    def test_what_the_tidy_would_do_to_the_numbers(self):
        """`zeros([2*L+1, 2*L+1, npoints],'like',1i)`: the step index is the
        THIRD axis. This shows what `W = np.array(parfor(...))` would cost --
        the whole array transposed, so the downstream `W[k, m, :]` reads a
        different complex number. That the four call sites still write the
        `.m`'s form is checked in TestTheFourCallSitesKeepTheIndexAssign;
        this test is about the consequence, not about the source."""
        DCMT = _trajectory()
        npoints = DCMT.shape[2]
        W = _serial_trajectory(DCMT, 2)
        assert W.shape == (5, 5, npoints)
        assert np.array_equal(W[3, 4, :], np.array([_reference(DCMT, n, 2)[3, 4] for n in range(npoints)]))

        tidied = np.array(parfor(dcm_to_wigner, range(npoints), (DCMT, 2), serial=True))
        assert tidied.shape == (npoints, 5, 5)
        assert np.array_equal(tidied, W.transpose(2, 0, 1))
        assert tidied[3, 4, 0] == W[4, 0, 3]
        assert tidied[3, 4, 0] != W[3, 4, 0]

    def test_this_site_takes_neither_reduction_nor_initial(self):
        """Guard on the premise. There is no accumulator in the .m loop, so
        `initial=` alone is what a mistaken rewrite would reach for, and
        parallel.py's `_grumble` refuses it."""
        DCMT = _trajectory()
        with pytest.raises(ValueError, match='meaningless without a reduction'):
            parfor(dcm_to_wigner, range(DCMT.shape[2]), (DCMT, 2), serial=True, initial=0)

    @needs_a_pool
    def test_both_paths_fill_the_same_trajectory(self):
        """Item-order collection, so the two paths agree exactly, not
        approximately. This is the whole arithmetic-neutrality claim."""
        DCMT = _trajectory()
        npoints = DCMT.shape[2]
        serial = parfor(dcm_to_wigner, range(npoints), (DCMT, 2), serial=True)
        concurrent = parfor(dcm_to_wigner, range(npoints), (DCMT, 2), serial=False)
        assert len(concurrent) == npoints
        for one, other in zip(serial, concurrent):
            assert np.array_equal(one, other)

    @needs_a_pool
    def test_the_parallel_path_does_not_shuffle_the_steps(self):
        """A permuted collection is the failure mode an index-assign site has
        and a reduction site does not: every element would still be a valid
        Wigner matrix, and W would be a correctly shaped trajectory of the
        wrong orientations."""
        DCMT = _trajectory()
        npoints = DCMT.shape[2]
        collected = parfor(dcm_to_wigner, range(npoints), (DCMT, 2), serial=False)
        for n, w in enumerate(collected):
            assert np.array_equal(w, _reference(DCMT, n, 2))


class TestTheFourCallSitesKeepTheIndexAssign:
    """The `KEEP:`-tagged shape, checked in the four files that carry it.

    Every test above exercises the body, or a refill this file writes for
    itself. None of them can see a call site tidied into
    `W = np.array(parfor(...))`, which is the failure the four `KEEP:` tags
    exist to prevent and the one that transposes the whole trajectory. The
    four examples are 1e5-point Monte-Carlo runs and no test tier runs them,
    so this is a guard on the SHAPE of their source. It proves the statements
    are still there; the test above proves what changing them would cost.
    """

    @pytest.mark.parametrize('name', CALL_SITES)
    def test_W_is_bound_once_and_by_the_complex_preallocation(self, name):
        """`'like',1i` is what fixes the dtype, not what the body returns."""
        bound = _bindings_of(_call_site_ast(name), 'W')
        assert len(bound) == 1
        prealloc = bound[0]
        assert isinstance(prealloc, ast.Call)
        assert ast.unparse(prealloc.func) == 'np.zeros'
        assert {kw.arg: ast.unparse(kw.value) for kw in prealloc.keywords} == {'dtype': 'complex'}

    @pytest.mark.parametrize('name', CALL_SITES)
    def test_the_preallocated_third_axis_is_the_trajectory(self, name):
        """`zeros([2*L+1, 2*L+1, npoints],'like',1i)`, in that order."""
        shape = _bindings_of(_call_site_ast(name), 'W')[0].args[0]
        assert isinstance(shape, ast.Tuple)
        assert [ast.unparse(element) for element in shape.elts] == ['2 * L + 1', '2 * L + 1', 'npoints']

    @pytest.mark.parametrize('name', CALL_SITES)
    def test_the_refill_writes_one_step_onto_the_third_axis(self, name):
        """`W(:,:,n)=...`: one write, and the item index is the last axis."""
        tree = _call_site_ast(name)
        assert [_axes(target) for target in _writes_to(tree, 'W')] == [('slice', 'slice', 'n')]

    @pytest.mark.parametrize('name', CALL_SITES)
    def test_the_refill_covers_the_whole_trajectory(self, name):
        """One loop, over every step, doing nothing but the refill. A refill
        over a stale `nlags` would silently fill part of the array, and every
        assertion about the body would still pass."""
        tree = _call_site_ast(name)
        refills = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.For)
            and any(
                isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name) and target.value.id == 'W'
                for statement in node.body
                if isinstance(statement, ast.Assign)
                for target in statement.targets
            )
        ]
        assert len(refills) == 1
        assert ast.unparse(refills[0].target) == 'n'
        assert ast.unparse(refills[0].iter) == 'range(npoints)'
        assert [ast.unparse(statement) for statement in refills[0].body] == ['W[:, :, n] = wigners[n]']

    @pytest.mark.parametrize('name', CALL_SITES)
    def test_the_downstream_reads_take_the_lag_axis_last(self, name):
        """`sig_a=W(k,m,:)` and `sig_b=W(p,q,:)` are what make the axis order
        load-bearing: one Wigner element across the whole trajectory."""
        tree = _call_site_ast(name)
        assert [_axes(read) for read in _reads_of(tree, 'W')] == [('k', 'm', 'slice'), ('p', 'q', 'slice')]

    @pytest.mark.parametrize('name', CALL_SITES)
    def test_the_broadcast_is_this_body_s_parameters_after_the_item(self, name):
        """The call site names `(DCMT, L)` because the body's signature is
        `(n, DCMT, L)`. Asserting one against the other is what makes a
        silent swap of the two broadcast slots impossible to keep."""
        calls = _calls_to(_call_site_ast(name), 'parfor')
        assert len(calls) == 1
        call = calls[0]
        assert len(call.args) == 3
        assert ast.unparse(call.args[0]) == dcm_to_wigner.__name__
        assert ast.unparse(call.args[1]) == 'range(npoints)'
        assert isinstance(call.args[2], ast.Tuple)
        broadcast = [ast.unparse(element) for element in call.args[2].elts]
        assert broadcast == list(inspect.signature(dcm_to_wigner).parameters)[1:]

    @pytest.mark.parametrize('name', CALL_SITES)
    def test_no_call_site_asks_for_a_reduction_and_only_the_first_reports(self, name):
        """There is no accumulator in the `.m` loop, so neither `reduction=`
        nor `initial=` may appear. `progress=` is the one Python-only
        addition, in correlation_function_1 and nowhere else."""
        keywords = {kw.arg for kw in _calls_to(_call_site_ast(name), 'parfor')[0].keywords}
        assert not (keywords & {'reduction', 'initial'})
        assert keywords == ({'progress'} if name == 'correlation_function_1' else set())

    @pytest.mark.parametrize('name', CALL_SITES)
    def test_each_call_site_imports_the_body_from_this_module(self, name):
        """The placement claim, asserted rather than argued: all four users
        sit beside the body in examples/fundamentals, so moving the body
        breaks this test rather than four Monte-Carlo runs."""
        tree = _call_site_ast(name)
        imported = [
            [alias.name for alias in node.names]
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module == module.__name__
        ]
        assert imported == [['dcm_to_wigner']]


class TestTheSignatureMatchesTheCallSite:
    """A drift here would be a TypeError minutes into a Monte-Carlo run."""

    def test_the_body_takes_the_item_first_then_the_broadcast(self):
        names = list(inspect.signature(dcm_to_wigner).parameters)
        assert names == ['n', 'DCMT', 'L']

    def test_the_module_holds_exactly_one_public_function(self):
        """One function per distinct .m loop-body text, so a second body
        cannot accrete here and be wired to the wrong call site."""
        defined = [
            name
            for name, value in vars(module).items()
            if callable(value) and getattr(value, '__module__', None) == module.__name__
        ]
        assert defined == ['dcm_to_wigner']
        assert vars(module)['dcm_to_wigner'] is dcm_to_wigner
