"""Contract tests for examples/relaxation_theory/from_md/frame_hamiltonian.py.

This module exists for one reason: a `parfor` body cannot live inside an
example, because a runner may exec an example into a bare dict that never
enters sys.modules, so a def in it has no importable qualified name and pickle
cannot find it. So the first property that matters is that the body and
everything the call site broadcasts to it **survive the transport parfor
needs**.

The body is one line, ngce_test.m's `H1{n}=orientation(Q,eulers(n,:))`, so
the arithmetic is asserted for real rather than through a stand-in: the tests
build a rank-1-only `Q` of nine 2x2 sparse blocks by hand, which makes
`orientation()` cost nothing and lets the body's output be compared against an
independently formed `orientation(Q, eulers[n, :])`.

Two claims carry the weight here.

- **The row, not the column.** `eulers` is `(nsteps, 3)`, and the test array is
  5x3, so a column slice comes back with three times too many angles. The whole
  array is broadcast and `n` indexes rows.
- **The collected order is the item order.** `H1` is a TIME SERIES, consumed by
  `[R_gce,dR_gce]=ngce(spin_system,H0,H1,dt,tau_c,1e-3)` in ngce_test.m, so a
  permutation produces a plausible-looking wrong correlation function rather
  than an error. The five per-item results are asserted pairwise distinct
  first, so the order assertions afterwards are not vacuous.

Coverage: the transport contract, the row index and the collected order.
"""

from __future__ import annotations

import itertools
import pickle

import numpy as np
import pytest
import scipy.sparse as sps

from conftest import needs_a_pool
from spintropy import orientation, parfor
from spintropy.examples.relaxation_theory.from_md import frame_hamiltonian as module
from spintropy.examples.relaxation_theory.from_md.frame_hamiltonian import frame_hamiltonian
from spintropy.kernel.utilities import parallel

# Five steps of a stand-in random walk. Non-square on purpose: rwalk() returns
# (nsteps, 3), so a column slice has five entries where a row has three.
EULERS = np.array(
    [
        [0.10, 0.20, 0.30],
        [0.40, 0.50, 0.60],
        [0.70, 0.80, 0.90],
        [1.00, 1.10, 1.20],
        [1.30, 1.40, 1.50],
    ]
)


def _tiny_rotational_basis():
    """A rank-1-only `Q` in the shape hamiltonian() returns: `Q[r-1][k][m]`.

    Nine 2x2 sparse blocks with distinct asymmetric entries, so `orientation()`
    runs for real over a 3x3 Wigner matrix and costs nothing.
    """
    return [
        [
            [sps.csr_matrix(np.array([[1.0 + k, 2.0 + m], [3.0 + m, 4.0 + k + m]], dtype=complex)) for m in range(3)]
            for k in range(3)
        ]
    ]


class TestTheBodyCrossesToAWorker:
    """The reason the file exists at all."""

    def test_the_body_pickles_by_name(self):
        assert pickle.loads(pickle.dumps(frame_hamiltonian)) is frame_hamiltonian

    def test_it_is_module_level_and_not_a_closure(self):
        """A closure would pickle nowhere; parfor refuses them by contract."""
        assert frame_hamiltonian.__qualname__ == 'frame_hamiltonian'
        assert frame_hamiltonian.__closure__ is None

    def test_the_example_broadcast_survives_the_refusal_check(self):
        """The exact two-element tuple ngce_test.py hands parfor."""
        assert parallel._refuse_unpicklable(frame_hamiltonian, (_tiny_rotational_basis(), EULERS))

    def test_a_lambda_in_the_broadcast_is_still_refused(self):
        """Guard on the premise: the ban this module exists to satisfy is live."""
        with pytest.raises(parallel.ParforLambdaError) as caught:
            parallel._refuse_unpicklable(frame_hamiltonian, (lambda Q, angles: None, EULERS))
        assert 'functools.partial' in str(caught.value)

    def test_the_result_pickles_back_to_the_client(self):
        """Results return by pickling too: 100000 sparse matrices cross this way."""
        out = frame_hamiltonian(0, _tiny_rotational_basis(), EULERS)
        assert sps.issparse(out)
        assert np.array_equal(pickle.loads(pickle.dumps(out)).toarray(), out.toarray())


class TestTheRowAndNotTheColumn:
    """`eulers(n,:)`, as the body in ngce_test.m reads it."""

    def test_orientation_receives_the_nth_row_of_three_angles(self, monkeypatch):
        seen = {}

        def fake_orientation(Q, euler_angles):
            seen['call'] = (Q, np.asarray(euler_angles).copy())
            return 'the bare orientation result'

        monkeypatch.setattr(module, 'orientation', fake_orientation)
        Q = _tiny_rotational_basis()
        out = frame_hamiltonian(3, Q, EULERS)

        assert out == 'the bare orientation result'
        assert seen['call'][0] is Q
        assert seen['call'][1].shape == (3,)
        assert np.array_equal(seen['call'][1], EULERS[3, :])

    def test_a_column_slice_would_have_the_wrong_length(self):
        """Guard on the assertion above: the test array is deliberately 5x3."""
        assert EULERS.shape == (5, 3)
        assert EULERS[:, 1].shape != EULERS[1, :].shape

    @pytest.mark.parametrize('n', [0, 1, 2, 3, 4])
    def test_the_body_is_exactly_orientation_of_that_row(self, n):
        Q = _tiny_rotational_basis()
        expected = orientation(Q, EULERS[n, :])
        assert np.array_equal(frame_hamiltonian(n, Q, EULERS).toarray(), expected.toarray())

    def test_the_five_steps_give_five_different_hamiltonians(self):
        """Without this the order assertions below would be vacuous."""
        Q = _tiny_rotational_basis()
        mats = [frame_hamiltonian(n, Q, EULERS).toarray() for n in range(EULERS.shape[0])]
        for left, right in itertools.combinations(range(len(mats)), 2):
            assert not np.array_equal(mats[left], mats[right])


class TestTheCallSiteIsAnIndexAssign:
    """`H1{n}=...` into the cell that ngce_test.m preallocates."""

    def test_the_slice_assign_fills_the_preallocation_in_item_order(self):
        Q = _tiny_rotational_basis()
        H1 = [None] * EULERS.shape[0]
        held = H1
        H1[:] = parfor(frame_hamiltonian, range(EULERS.shape[0]), (Q, EULERS), serial=True)

        assert H1 is held
        assert len(H1) == EULERS.shape[0]
        for n in range(EULERS.shape[0]):
            assert np.array_equal(H1[n].toarray(), orientation(Q, EULERS[n, :]).toarray())

    def test_the_site_takes_no_reduction_and_no_initial(self):
        """An accumulate contract here would be a hard error, not a silent one:
        `initial=` without `reduction=` is refused by parallel.py's _grumble."""
        Q = _tiny_rotational_basis()
        with pytest.raises(ValueError, match='meaningless without a reduction'):
            parfor(frame_hamiltonian, range(EULERS.shape[0]), (Q, EULERS), serial=True, initial=[])

    def test_the_call_site_pins_the_measured_chunksize(self):
        """This site is the only one in the corpus that sets a chunksize, and it
        sets 64, a measured value (`KEEP: e112548836f07c8869ffa3`). At the
        default of 1 this site is SLOWER than the serial loop, so the value
        is load-bearing for throughput and a silent revert to the default
        must fail here.

        Read out of the call site's own source rather than asserted about
        `parfor`'s signature: the signature default cannot see the call site at
        all, and a test of it would pass equally at every chunksize.
        """
        import ast
        from pathlib import Path

        site = Path('src/spintropy/examples/relaxation_theory/from_md/ngce_test.py')
        tree = ast.parse(site.read_text(encoding='utf-8'))
        calls = [
            node for node in ast.walk(tree) if isinstance(node, ast.Call) and getattr(node.func, 'id', None) == 'parfor'
        ]
        assert len(calls) == 1, 'ngce_test.py should hold exactly one parfor call'
        chunksizes = [kw.value for kw in calls[0].keywords if kw.arg == 'chunksize']
        assert len(chunksizes) == 1, 'the chunksize must be passed explicitly, not left to the default'
        assert ast.literal_eval(chunksizes[0]) == 64

    def test_chunksize_changes_no_number_at_this_body(self):
        """The value above is a throughput choice and may be re-tuned freely.
        Pinned so that claim stays true: parfor batches internally and flattens
        after the guarded drain, so the collected series is identical."""
        Q = _tiny_rotational_basis()
        items = range(EULERS.shape[0])
        one = parfor(frame_hamiltonian, items, (Q, EULERS), serial=True, chunksize=1)
        many = parfor(frame_hamiltonian, items, (Q, EULERS), serial=True, chunksize=64)
        assert len(one) == len(many) == EULERS.shape[0]
        for left, right in zip(one, many):
            assert (left != right).nnz == 0

    @needs_a_pool
    def test_both_paths_return_the_same_series_in_the_same_order(self):
        """The load-bearing claim: a permuted H1 is a wrong correlation function,
        not a crash. parfor collects through imap in item order on both paths."""
        Q = _tiny_rotational_basis()
        items = range(EULERS.shape[0])
        serial = parfor(frame_hamiltonian, items, (Q, EULERS), serial=True)
        concurrent = parfor(frame_hamiltonian, items, (Q, EULERS), serial=False)

        assert len(concurrent) == len(serial) == EULERS.shape[0]
        for left, right in zip(serial, concurrent):
            assert np.array_equal(left.toarray(), right.toarray())


class TestTheSignatureMatchesTheCallSite:
    """A drift here would be a TypeError minutes into a simulation."""

    def test_the_body_takes_the_item_first_then_the_broadcast(self):
        import inspect

        assert list(inspect.signature(frame_hamiltonian).parameters) == ['n', 'Q', 'eulers']

    def test_the_module_holds_exactly_one_public_function(self):
        """One function per distinct .m loop-body text."""
        public = [name for name in vars(module) if not name.startswith('_') and callable(vars(module)[name])]
        assert sorted(public) == ['frame_hamiltonian', 'orientation']
