"""Contract tests for examples/fundamentals/quadratures/aht_left_edge_propagator.py.

This module exists for one reason: a `parfor` body cannot live inside an
example, because a runner may exec an example into a bare dict that never
enters sys.modules, so a def in it has no importable qualified name and pickle
cannot find it. So the first property that matters is not what the body
computes -- `propagator()` is tested elsewhere, and a real case would be
testing `singlerot()` too -- but that the body survives the transport
`parfor` needs.

The second property is the fold order. The left edge loop of aht_benchmark.m
accumulates `PL=propagator(spin_system,HL,slice_dur)*PL`, a reduction whose
operator is matrix multiplication and therefore NOT commutative. The example
hands that product to `parfor`'s fold, which is legitimate only because the fold
is item-ordered: parallel.py streams `pool.imap` (not `imap_unordered`) and
`_collect` left-folds `total = reduction(total, value)` over that stream, the
same `_collect` the serial path uses. With `reduction=lambda acc, p: p @ acc`
and `initial` the .m's own identity, the fold performs `A_N @ ... @ A_1 @ I` --
the serial loop, operation for operation, with the new factor on the LEFT.
`operator.matmul` would give the reversed product. That orientation is asserted
by folding THIS BODY through the real `parfor` against the `.m` loop re-derived
here, on factors the body itself produces and which do NOT commute, so a flipped
`acc @ item` fails loudly instead of shifting a curve inside an agreement band.

The third property is the call site: all four aht bodies have the IDENTICAL
signature `(n_idx, H0, omega, slice_dur, Hp, Hm, spin_system)`, so a mis-wired
call site raises no TypeError and the names must do the work. The call site is
therefore parsed and checked.

The load-bearing claims:

- the body pickles by qualified name, which is the whole point of the file;
- the broadcast the example builds pickles too, and arrives WHOLE: the payload
  is unpickled and every element checked, because those bytes are what the
  workers receive;
- the sample point is the LEFT EDGE, `(n-1.0)`, not the midpoint's `(n-0.5)`;
- the two rotating components carry OPPOSITE phase signs;
- the fold is item-ordered and puts the new propagator on the left, so folding
  this body reproduces the serial accumulation exactly;
- the first `parfor` in aht_benchmark.py names this body, folds into `PL`, and
  folds with the item on the left;
- `error[k, 0]`, the LP curve, is measured from `PL` and from nothing else;
- a lambda written in the body's place is still refused -- the guard on the
  premise.

No timing is taken here and no speed claim is made.

Coverage: the transport contract, the sample point and the fold order.
"""

from __future__ import annotations

import ast
import importlib.util
import operator
import pickle
from pathlib import Path

import numpy as np
import pytest

from conftest import needs_a_pool
from spintropy import parfor
from spintropy.examples.fundamentals.quadratures import aht_left_edge_propagator as module
from spintropy.examples.fundamentals.quadratures.aht_left_edge_propagator import aht_left_edge_propagator
from spintropy.examples.fundamentals.quadratures.aht_midpoint_propagator import aht_midpoint_propagator
from spintropy.kernel.utilities import parallel

# The example's own scales, small enough that the phase is checkable by eye
OMEGA = 3.0
SLICE_DUR = 0.25

# Hp and Hm are DIFFERENT here, although aht_benchmark.m sets both to
# pulseop/2: equal operands would hide a flipped sign in the exponent.
H0 = np.array([[1.0, 2.0], [3.0, 5.0]], dtype=complex)
HP = np.array([[0.0, 7.0], [0.0, 0.0]], dtype=complex)
HM = np.array([[0.0, 0.0], [11.0, 0.0]], dtype=complex)

CALL_SITE = Path(importlib.util.find_spec('spintropy.examples.fundamentals.quadratures.aht_benchmark').origin)


def _factor_algorithm(n, factors):
    """Stand-in for the real body: hands back one prepared factor."""
    return factors[n]


def _non_commuting(count):
    """`count` 2x2 factors whose product depends on the order they are taken."""
    return [
        np.array([[1.0, n + 1.0], [0.0, 1.0]]) if n % 2 == 0 else np.array([[1.0, 0.0], [n + 1.0, 1.0]])
        for n in range(count)
    ]


def _hamiltonian_as_factor(spin_system, L, timestep):
    """Stand-in for `propagator()`: hands back the slice Hamiltonian itself.

    What the fold tests examine is the ORDER and the IDENTITY of the operations,
    not `expm()`. Skipping the exponential keeps every factor exact, so the two
    sides compare with `array_equal` rather than a tolerance -- and this
    fixture's real slice Hamiltonians do not commute, which is asserted as a
    premise before it is relied on.
    """
    return np.asarray(L)


def _serial_left_edge_product(nslices, initial):
    """The left edge loop of aht_benchmark.m, with `propagator` the identity on its argument.

    Transliterated from the MATLAB text, not copied from the Python body, so a
    wrong sample point or a wrong operand order fails here.
    """
    total = initial
    for n in range(1, nslices + 1):
        HL = H0 + np.exp(+1j * OMEGA * SLICE_DUR * (n - 1.0)) * HP + np.exp(-1j * OMEGA * SLICE_DUR * (n - 1.0)) * HM
        total = HL @ total
    return total


def _parfor_calls(path):
    """Every `parfor(...)` call in a source file, in source order.

    `ast.walk` is breadth-first, so the sort is what makes "the first parfor in
    the file" mean what it says.
    """
    tree = ast.parse(path.read_text(), str(path))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'parfor'
    ]
    return sorted(calls, key=lambda node: (node.lineno, node.col_offset))


def _kwarg(call, name):
    """One keyword argument node of a call, by name."""
    return next(word.value for word in call.keywords if word.arg == name)


def _error_column_accumulators(path, column):
    """Which of PL/PM/P2/P4 the `error[k, <column>]` assignment reads.

    aht_benchmark.m measures error(k,1) from PL, (k,2) from PM, (k,3) from P2
    and (k,4) from P4. The `parfor` checks pin call -> body -> accumulator;
    this is the last link, accumulator -> column, and a rebinding slip in it
    would move a whole curve in silence.
    """
    tree = ast.parse(path.read_text(), str(path))
    wanted = f'error[k, {column}]'
    values = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        for target in node.targets
        if ast.unparse(target) == wanted
    ]
    assert len(values) == 1
    names = {node.id for node in ast.walk(values[0]) if isinstance(node, ast.Name)}
    return names & {'PL', 'PM', 'P2', 'P4'}


@pytest.fixture
def recorded(monkeypatch):
    """Run the body with `propagator` replaced, recording what it was handed."""

    seen = {}

    def fake_propagator(spin_system, L, timestep):
        seen['propagator'] = (spin_system, L, timestep)
        return np.eye(2, dtype=complex)

    monkeypatch.setattr(module, 'propagator', fake_propagator)
    return seen


class TestTheBodyCrossesToAWorker:
    """The reason the file exists at all."""

    def test_the_body_pickles_by_name(self):
        assert pickle.loads(pickle.dumps(aht_left_edge_propagator)) is aht_left_edge_propagator

    def test_it_is_module_level_and_not_a_closure(self):
        """A closure would pickle nowhere; parfor refuses them by contract."""
        assert aht_left_edge_propagator.__qualname__ == 'aht_left_edge_propagator'
        assert aht_left_edge_propagator.__closure__ is None

    def test_the_example_broadcast_survives_the_refusal_check(self):
        """The exact tuple aht_benchmark.py hands parfor, minus the heavy parts.

        The bytes handed back ARE the transport payload -- parfor installs them
        into the workers verbatim -- so they are unpickled here and every
        element checked. Asserting only that the return value is truthy would
        prove nothing beyond `it did not raise`, and would still pass for a
        payload that had dropped the body or half the broadcast.
        """
        spin_system = {'tols': {'prop_chop': 2.2e-16}}
        broadcast = (H0, OMEGA, SLICE_DUR, HP, HM, spin_system)
        body, delivered = pickle.loads(parallel._refuse_unpicklable(aht_left_edge_propagator, broadcast))
        assert body is aht_left_edge_propagator
        assert len(delivered) == len(broadcast)
        assert np.array_equal(delivered[0], H0)
        assert (delivered[1], delivered[2]) == (OMEGA, SLICE_DUR)
        assert np.array_equal(delivered[3], HP)
        assert np.array_equal(delivered[4], HM)
        assert delivered[5] == spin_system

    def test_a_lambda_in_that_slot_is_still_refused(self):
        """Guard on the premise: the ban this module exists to satisfy is live."""
        broadcast = (H0, OMEGA, SLICE_DUR, HP, HM, {'tols': {'chop': lambda x: x}})
        with pytest.raises(parallel.ParforLambdaError) as caught:
            parallel._refuse_unpicklable(aht_left_edge_propagator, broadcast)
        assert 'must be picklable' in str(caught.value)


class TestTheSamplePointIsTheLeftEdge:
    """The split from aht_midpoint_propagator lives here."""

    def test_the_slice_hamiltonian_is_sampled_at_n_minus_one(self, recorded):
        """Written again from the `HL=...` line of aht_benchmark.m's left edge loop, not copied from the .py."""
        aht_left_edge_propagator(5, H0, OMEGA, SLICE_DUR, HP, HM, {})
        expected = (
            H0 + np.exp(+1j * OMEGA * SLICE_DUR * (5 - 1.0)) * HP + np.exp(-1j * OMEGA * SLICE_DUR * (5 - 1.0)) * HM
        )
        assert np.array_equal(recorded['propagator'][1], expected)

    def test_the_first_slice_has_exactly_zero_phase(self, recorded):
        """`(1-1.0)` is 0, so exp() is exactly 1 and HL is H0+Hp+Hm. The
        midpoint offset cannot produce that, which is the discriminator."""
        aht_left_edge_propagator(1, H0, OMEGA, SLICE_DUR, HP, HM, {})
        assert np.array_equal(recorded['propagator'][1], H0 + HP + HM)

    def test_it_disagrees_with_the_midpoint_sibling(self, monkeypatch):
        """Merging the two bodies behind an offset argument would let
        error[:,1] become a silent duplicate of error[:,0]."""
        seen = []

        def fake_propagator(spin_system, L, timestep):
            seen.append(L)
            return np.eye(2, dtype=complex)

        monkeypatch.setattr(module, 'propagator', fake_propagator)
        import spintropy.examples.fundamentals.quadratures.aht_midpoint_propagator as midpoint

        monkeypatch.setattr(midpoint, 'propagator', fake_propagator)

        aht_left_edge_propagator(3, H0, OMEGA, SLICE_DUR, HP, HM, {})
        aht_midpoint_propagator(3, H0, OMEGA, SLICE_DUR, HP, HM, {})
        assert not np.array_equal(seen[0], seen[1])

    def test_the_two_rotating_components_carry_opposite_phases(self, recorded):
        """`exp(+1i...)*Hp` and `exp(-1i...)*Hm`. HP and HM differ here, so
        using the same sign twice is an observably different Hamiltonian."""
        aht_left_edge_propagator(4, H0, OMEGA, SLICE_DUR, HP, HM, {})
        HL = recorded['propagator'][1]
        plus = np.exp(+1j * OMEGA * SLICE_DUR * (4 - 1.0))
        minus = np.exp(-1j * OMEGA * SLICE_DUR * (4 - 1.0))
        assert np.array_equal(HL, H0 + plus * HP + minus * HM)
        assert not np.array_equal(HL, H0 + plus * HP + plus * HM)


class TestTheBodyReturnsTheSlicePropagatorAlone:
    """The product belongs to the call site's fold, not to the body."""

    def test_the_return_value_is_the_slice_propagator_untouched(self, monkeypatch):
        """Not a product with an accumulator, and not a copy: the body hands
        back exactly what propagator() returned."""
        marker = np.array([[2.0, 0.0], [0.0, 3.0]], dtype=complex)
        monkeypatch.setattr(module, 'propagator', lambda spin_system, L, timestep: marker)
        assert aht_left_edge_propagator(1, H0, OMEGA, SLICE_DUR, HP, HM, {}) is marker

    def test_propagator_receives_the_spin_system_and_the_slice_duration(self, recorded):
        spin_system = {'tols': {'prop_chop': 2.2e-16}}
        aht_left_edge_propagator(2, H0, OMEGA, SLICE_DUR, HP, HM, spin_system)
        assert recorded['propagator'][0] is spin_system
        assert recorded['propagator'][2] == SLICE_DUR


class TestTheCallSiteFold:
    """`reduction=lambda acc, p: p @ acc, initial=PL` is the .m's `PL=eye(size(H0))` and `PL=propagator(...)*PL`."""

    def test_the_fold_reproduces_the_serial_accumulation(self, monkeypatch):
        """THIS body, through the real parfor, against the `.m`'s left edge loop re-derived here.

        A stand-in body would test parfor's fold; what has to be proved is this
        body's wiring INTO that fold -- the item range, the broadcast order and
        the operand order all at once.
        """
        monkeypatch.setattr(module, 'propagator', _hamiltonian_as_factor)
        initial = np.eye(2, dtype=complex)
        folded = parfor(
            aht_left_edge_propagator,
            range(1, 6),
            (H0, OMEGA, SLICE_DUR, HP, HM, {}),
            serial=True,
            reduction=lambda acc, p: p @ acc,
            initial=initial,
        )
        assert np.array_equal(folded, _serial_left_edge_product(5, initial))

    def test_the_reversed_product_is_a_different_matrix(self, monkeypatch):
        """The premise: THIS body's own slice factors do not commute, so the
        orientation of the fold is observable. Without it the test above would
        pass on either orientation."""
        monkeypatch.setattr(module, 'propagator', _hamiltonian_as_factor)
        factors = [aht_left_edge_propagator(n, H0, OMEGA, SLICE_DUR, HP, HM, {}) for n in range(1, 6)]
        forward = np.eye(2, dtype=complex)
        backward = np.eye(2, dtype=complex)
        for factor in factors:
            forward = factor @ forward
            backward = backward @ factor
        assert not np.array_equal(forward, backward)

    def test_operator_matmul_would_give_the_reversed_product(self, monkeypatch):
        """Named explicitly because it is the one-character mistake available."""
        monkeypatch.setattr(module, 'propagator', _hamiltonian_as_factor)
        initial = np.eye(2, dtype=complex)
        broadcast: tuple = (H0, OMEGA, SLICE_DUR, HP, HM, {})
        right = parfor(
            aht_left_edge_propagator,
            range(1, 6),
            broadcast,
            serial=True,
            reduction=lambda acc, p: p @ acc,
            initial=initial,
        )
        wrong = parfor(
            aht_left_edge_propagator,
            range(1, 6),
            broadcast,
            serial=True,
            reduction=operator.matmul,
            initial=initial,
        )
        assert np.array_equal(right, _serial_left_edge_product(5, initial))
        assert not np.array_equal(right, wrong)

    def test_the_preallocation_is_not_mutated_by_the_fold(self, monkeypatch):
        """`initial` is the example's own identity; damaging it would corrupt
        every later outer iteration silently."""
        monkeypatch.setattr(module, 'propagator', _hamiltonian_as_factor)
        initial = np.eye(2, dtype=complex)
        parfor(
            aht_left_edge_propagator,
            range(1, 5),
            (H0, OMEGA, SLICE_DUR, HP, HM, {}),
            serial=True,
            reduction=lambda acc, p: p @ acc,
            initial=initial,
        )
        assert np.array_equal(initial, np.eye(2, dtype=complex))

    @needs_a_pool
    def test_both_paths_fold_to_the_same_matrix(self):
        """Item-order folding, so the two paths agree exactly, not approximately.

        A STAND-IN body here, not the real one: `monkeypatch` cannot reach a
        worker process, and the real `propagator()` would need the real
        `spin_system` this test deliberately does not build. What this proves is
        that parfor's fold is item-ordered on the parallel path as well; the
        real body's wiring into that fold is proved serially above.
        """
        factors = _non_commuting(7)
        initial = np.eye(2)
        serial = parfor(
            _factor_algorithm,
            range(len(factors)),
            (factors,),
            serial=True,
            reduction=lambda acc, p: p @ acc,
            initial=initial,
        )
        concurrent = parfor(
            _factor_algorithm,
            range(len(factors)),
            (factors,),
            serial=False,
            reduction=lambda acc, p: p @ acc,
            initial=initial,
        )
        assert np.array_equal(serial, concurrent)


class TestTheCallSiteIsWiredToThisBody:
    """Four bodies, one signature: a mis-wiring raises nothing at all."""

    def test_the_example_has_exactly_four_parfor_calls(self):
        assert len(_parfor_calls(CALL_SITE)) == 4

    def test_the_first_one_names_this_body(self):
        """The first `parfor` of aht_benchmark.m is the left edge quadrature, and
        error(k,1) is measured from it."""
        assert _parfor_calls(CALL_SITE)[0].args[0].id == 'aht_left_edge_propagator'

    def test_it_folds_into_the_m_preallocation(self):
        assert _kwarg(_parfor_calls(CALL_SITE)[0], 'initial').id == 'PL'

    def test_the_first_error_column_is_measured_from_this_accumulator(self):
        """`error(k,1)=norm(P_ref-PL,1)/norm(P_ref,1)` in aht_benchmark.m.
        The checks above pin call -> body -> accumulator; this pins accumulator
        -> column, the one remaining link with nothing else watching it."""
        assert _error_column_accumulators(CALL_SITE, 0) == {'PL'}

    def test_the_fold_puts_the_new_propagator_on_the_left(self):
        """`p @ acc`, never `acc @ p`: aht_benchmark.m accumulates
        `PL=propagator(...)*PL` and propagators do not commute."""
        lam = _kwarg(_parfor_calls(CALL_SITE)[0], 'reduction')
        assert isinstance(lam, ast.Lambda)
        accumulator, item = [arg.arg for arg in lam.args.args]
        assert isinstance(lam.body, ast.BinOp)
        assert isinstance(lam.body.op, ast.MatMult)
        assert lam.body.left.id == item
        assert lam.body.right.id == accumulator

    def test_the_items_are_the_m_one_based_slice_range(self):
        """`parfor n=1:nslices(k)`, and n enters the arithmetic as (n-1.0)."""
        assert ast.unparse(_parfor_calls(CALL_SITE)[0].args[1]) == 'range(1, nslices + 1)'

    def test_the_broadcast_is_in_signature_order(self):
        call = _parfor_calls(CALL_SITE)[0]
        assert [ast.unparse(element) for element in call.args[2].elts] == [
            'H0',
            'omega',
            'slice_dur',
            'Hp',
            'Hm',
            'spin_system',
        ]

    def test_no_serial_condition_is_passed(self):
        """aht_benchmark.m's left edge loop is the plain `parfor n=1:N` form: no worker count,
        no site condition. The machine conditions belong to parfor."""
        assert 'serial' not in [word.arg for word in _parfor_calls(CALL_SITE)[0].keywords]


class TestTheSignatureMatchesTheCallSite:
    """A drift here would be a TypeError minutes into a simulation."""

    def test_the_body_takes_the_item_first_then_the_broadcast(self):
        import inspect

        names = list(inspect.signature(aht_left_edge_propagator).parameters)
        assert names == ['n_idx', 'H0', 'omega', 'slice_dur', 'Hp', 'Hm', 'spin_system']

    def test_the_module_does_not_reach_for_isergen(self):
        """The left edge quadrature has no Iserles generator; acquiring one
        would make this body the second-order sibling."""
        assert 'isergen' not in vars(module)
