"""Contract tests for examples/giant_spin/orientation_adelim_rate.py.

This module exists for one reason: a `parfor` body cannot live inside an
example, because a runner may exec an example into a bare dict that never
enters sys.modules, so a def in it has no importable qualified name and pickle
cannot find it. So the first property that matters is not what the body
computes -- `adelim()` and `orientation()` are tested elsewhere, and running
one orientation of this 1024-state system here would cost minutes -- but that
the body and everything the call site broadcasts to it **survive the transport
parfor needs**.

The second property is the arithmetic the .m spells out and that a plausible
wrong transliteration would get wrong SILENTLY, which is why each of these is
asserted separately rather than through one end-to-end value:

- `L=I+orientation(Q,[alphas(n) betas(n) gammas(n)])+1i*R_ni`
  (nuclear_relaxation_1.m) -- the `1i` on R_ni and nothing else;
- the three angles come from the SAME index n, in alpha-beta-gamma order; a
  transposition there rotates every orientation of the grid and still returns a
  4x4;
- `[~,R_curr]=adelim(spin_system,L,fast_idx,slow_idx)` -- FAST before SLOW, and
  the SECOND output kept;
- `R=R+weights(n)*R_curr` -- the weight applied INSIDE the body, at the same
  index as the angles, and the sparse product left sparse;
- the call site's fold is `reduction=operator.add` from an `initial=` mirroring
  `R=zeros(4,4,'like',1i)`, folds in item order, and does not damage the
  preallocation.

`orientation` and `adelim` are replaced by stand-ins throughout, so no
simulation runs. The reduction claims use a module-level stand-in body, because
a worker re-imports from disk and cannot see a parent-side patch
(tests/conftest.py).

Coverage: the transport contract and the loop-body algebra.
"""

from __future__ import annotations

import operator
import pickle

import numpy as np
import pytest
import scipy.sparse as sps

from conftest import needs_a_pool
from spintropy import parfor
from spintropy.examples.giant_spin import orientation_adelim_rate as module
from spintropy.examples.giant_spin.orientation_adelim_rate import orientation_adelim_rate
from spintropy.kernel.utilities import parallel

# A four-point stand-in for the 50-point leb_2ang_rank_11 grid. The three angle
# arrays are deliberately far apart so that a swap between them is visible, and
# the weights are distinct so that a wrong index is too.
ALPHAS = np.array([0.11, 0.22, 0.33, 0.44])
BETAS = np.array([1.11, 1.22, 1.33, 1.44])
GAMMAS = np.array([2.11, 2.22, 2.33, 2.44])
WEIGHTS = np.array([0.5, 0.25, 0.125, 0.0625])

# 0-based, as nuclear_relaxation_1.py holds them, and disjoint so that a
# fast/slow swap cannot pass
SLOW_IDX = list(range(0, 2))
FAST_IDX = list(range(2, 6))

# Asymmetric on purpose: a transposed operand would change the answer
I_ISO = np.array([[100.0, 0.0], [0.0, 200.0]], dtype=complex)
R_NI = np.array([[0.0, 5.0], [7.0, 0.0]], dtype=complex)

# What the call site's Q slot carries, reduced to something that only has to
# pickle: the body passes it to orientation() and never looks inside it.
Q_STANDIN = [[['rank 1 component']]]


def _weighted_block(n, blocks, weights):
    """Stand-in for the real body: the same output shape, without a simulation."""
    return weights[n] * blocks[n]


@pytest.fixture
def recorded(monkeypatch):
    """Run the body with `orientation` and `adelim` replaced.

    Records what each stand-in was handed, and hands back matrices small
    enough that the algebra is checkable by eye.
    """

    seen = {}
    aniso = np.array([[10.0, 1.0], [2.0, 20.0]], dtype=complex)
    r_curr = np.array([[1.0 + 1j, 2.0], [3.0, 4.0 - 2j]])

    def fake_orientation(Q, euler_angles):
        seen['orientation'] = (Q, list(euler_angles))
        return aniso

    def fake_adelim(spin_system, L, fast_idx, slow_idx):
        seen['adelim'] = (spin_system, L, fast_idx, slow_idx)
        return 'the discarded first output', r_curr

    monkeypatch.setattr(module, 'orientation', fake_orientation)
    monkeypatch.setattr(module, 'adelim', fake_adelim)

    seen['aniso'] = aniso
    seen['r_curr'] = r_curr
    return seen


def _run(n=1, spin_system=None):
    """Call the body with the standing broadcast."""
    if spin_system is None:
        spin_system = {'bas': {'formalism': 'sphten-liouv'}}
    return orientation_adelim_rate(
        n, I_ISO, Q_STANDIN, ALPHAS, BETAS, GAMMAS, R_NI, spin_system, FAST_IDX, SLOW_IDX, WEIGHTS
    )


class TestTheBodyCrossesToAWorker:
    """The reason the file exists at all."""

    def test_the_body_pickles_by_name(self):
        assert pickle.loads(pickle.dumps(orientation_adelim_rate)) is orientation_adelim_rate

    def test_it_is_module_level_and_not_a_closure(self):
        """A closure would pickle nowhere; parfor refuses them by contract."""
        assert orientation_adelim_rate.__qualname__ == 'orientation_adelim_rate'
        assert orientation_adelim_rate.__closure__ is None

    def test_the_example_broadcast_survives_the_refusal_check(self):
        """The exact ten-element tuple nuclear_relaxation_1.py hands parfor."""
        broadcast: tuple = (I_ISO, Q_STANDIN, ALPHAS, BETAS, GAMMAS, R_NI, {'bas': {}}, FAST_IDX, SLOW_IDX, WEIGHTS)
        assert parallel._refuse_unpicklable(orientation_adelim_rate, broadcast)

    def test_a_sparse_broadcast_element_survives_it_too(self):
        """I, Q and R_ni are sparse in the real call; sparse matrices pickle."""
        sparse_I = sps.csr_matrix(I_ISO)
        broadcast: tuple = (
            sparse_I,
            [[[sparse_I]]],
            ALPHAS,
            BETAS,
            GAMMAS,
            sps.csr_matrix(R_NI),
            {'bas': {}},
            FAST_IDX,
            SLOW_IDX,
            WEIGHTS,
        )
        assert parallel._refuse_unpicklable(orientation_adelim_rate, broadcast)

    def test_a_lambda_in_the_broadcast_is_still_refused(self):
        """Guard on the premise: the ban this module exists to satisfy is live."""
        broadcast: tuple = (
            I_ISO,
            lambda Q, angles: None,
            ALPHAS,
            BETAS,
            GAMMAS,
            R_NI,
            {'bas': {}},
            FAST_IDX,
            SLOW_IDX,
            WEIGHTS,
        )
        with pytest.raises(parallel.ParforLambdaError) as caught:
            parallel._refuse_unpicklable(orientation_adelim_rate, broadcast)
        assert 'functools.partial' in str(caught.value)


class TestTheLiouvillian:
    """`L=I+orientation(Q,...)+1i*R_ni`, as nuclear_relaxation_1.m has it."""

    def test_the_three_terms_are_added_with_the_1i_on_R_ni_alone(self, recorded):
        _run(n=1)
        expected = I_ISO + recorded['aniso'] + 1j * R_NI
        assert np.array_equal(recorded['adelim'][1], expected)

    def test_dropping_the_1i_would_be_caught(self, recorded):
        """Guard on the assertion above: R_ni is not real-symmetric here, so the
        un-multiplied sum is a different matrix."""
        _run(n=1)
        assert not np.array_equal(recorded['adelim'][1], I_ISO + recorded['aniso'] + R_NI)

    def test_I_is_the_isotropic_hamiltonian_and_not_a_unit_matrix(self, recorded):
        """The .m's `I` is hamiltonian()'s first output; a body that read it as
        an identity would still return a 4x4."""
        _run(n=1)
        assert np.array_equal(recorded['adelim'][1] - recorded['aniso'] - 1j * R_NI, I_ISO)


class TestTheOrientationIsTakenAtOneGridPoint:
    """A transposition here rotates the whole grid and still returns a 4x4."""

    @pytest.mark.parametrize('n', [0, 1, 2, 3])
    def test_the_angles_come_from_the_same_index_in_alpha_beta_gamma_order(self, recorded, n):
        _run(n=n)
        assert recorded['orientation'][1] == [ALPHAS[n], BETAS[n], GAMMAS[n]]

    def test_the_angle_arrays_are_not_interchanged(self, recorded):
        """The three arrays are disjoint in value, so a swap cannot pass."""
        _run(n=2)
        alpha, beta, gamma = recorded['orientation'][1]
        assert alpha < 1.0 and 1.0 < beta < 2.0 and gamma > 2.0

    def test_the_rotational_basis_crosses_untouched(self, recorded):
        _run(n=1)
        assert recorded['orientation'][0] is Q_STANDIN

    def test_exactly_three_angles_are_passed(self, recorded):
        _run(n=1)
        assert len(recorded['orientation'][1]) == 3


class TestTheAdiabaticElimination:
    """`[~,R_curr]=adelim(spin_system,L,fast_idx,slow_idx)`, as the .m has it."""

    def test_fast_comes_before_slow(self, recorded):
        """Swapping them eliminates the wrong subspace. The two index lists are
        disjoint, so the order is asserted directly."""
        _run(n=1)
        assert recorded['adelim'][2] is FAST_IDX
        assert recorded['adelim'][3] is SLOW_IDX

    def test_the_spin_system_reaches_adelim_unchanged(self, recorded):
        spin_system = {'bas': {'formalism': 'sphten-liouv'}}
        _run(n=1, spin_system=spin_system)
        assert recorded['adelim'][0] is spin_system

    def test_the_second_output_is_the_one_kept(self, recorded):
        """`[~,R_curr]` discards the projected Liouvillian. Keeping the first
        output instead would multiply a string by a float here, and in the real
        example would silently substitute L00 for the relaxation term."""
        out = _run(n=1)
        assert np.array_equal(out, WEIGHTS[1] * recorded['r_curr'])


class TestTheWeightIsAppliedInsideTheBody:
    """`R=R+weights(n)*R_curr` in the .m, so the fold is a plain add."""

    @pytest.mark.parametrize('n', [0, 1, 2, 3])
    def test_the_weight_index_matches_the_angle_index(self, recorded, n):
        out = _run(n=n)
        assert np.array_equal(out, WEIGHTS[n] * recorded['r_curr'])

    def test_a_fixed_weight_index_would_be_caught(self, recorded):
        """The weights are distinct, so weights[0] for every item cannot pass."""
        out = _run(n=3)
        assert not np.array_equal(out, WEIGHTS[0] * recorded['r_curr'])

    def test_the_body_returns_the_weighted_term_and_not_a_running_sum(self, recorded):
        """It holds no state: the accumulation is the client's fold."""
        assert np.array_equal(_run(n=2), _run(n=2))

    def test_the_broadcast_is_not_mutated(self, recorded):
        """parfor's contract: the parallel path sees a copy, the serial path the
        live objects, so a body that wrote to a broadcast would differ by path."""
        weights_before = WEIGHTS.copy()
        _run(n=1)
        assert np.array_equal(WEIGHTS, weights_before)

    def test_a_sparse_R_curr_stays_sparse(self, monkeypatch):
        """adelim forms `1i*L01 @ spsolve(L11,L10)` from sparse projections, and
        the serial accumulation adds that sparse term onto a dense
        preallocation. Densifying inside the body would change what the .m's
        printed rates receive."""
        r_curr = sps.csr_matrix(np.array([[1.0 + 1j, 0.0], [0.0, 4.0]]))
        monkeypatch.setattr(module, 'orientation', lambda Q, angles: np.zeros((2, 2), dtype=complex))
        monkeypatch.setattr(module, 'adelim', lambda spin_system, L, fast, slow: (None, r_curr))
        out = _run(n=1)
        assert sps.issparse(out)


class TestTheCallSiteReduction:
    """`reduction=operator.add, initial=R_rlx` mirrors the .m's `R=zeros(4,4,'like',1i)` preallocation."""

    def test_the_fold_reproduces_the_serial_accumulation(self):
        blocks = [np.full((4, 4), n + 1, dtype=complex) for n in range(5)]
        weights = np.array([0.5, 0.25, 0.125, 0.0625, 0.03125])
        initial = np.zeros((4, 4), dtype=complex)

        total = initial
        for n in range(len(blocks)):
            total = total + weights[n] * blocks[n]

        folded = parfor(
            _weighted_block, range(len(blocks)), (blocks, weights), serial=True, reduction=operator.add, initial=initial
        )
        assert np.array_equal(folded, total)

    def test_a_sparse_summand_folds_exactly_as_the_serial_loop(self):
        """Including the type: dense-plus-sparse is what the serial line already
        produced, and `initial=` must not change it."""
        blocks = [sps.csr_matrix(np.full((4, 4), n + 1, dtype=complex)) for n in range(4)]
        weights = np.array([0.5, 0.25, 0.125, 0.0625])
        initial = np.zeros((4, 4), dtype=complex)

        total = initial
        for n in range(len(blocks)):
            total = total + weights[n] * blocks[n]

        folded = parfor(
            _weighted_block, range(len(blocks)), (blocks, weights), serial=True, reduction=operator.add, initial=initial
        )
        assert type(folded) is type(total)
        assert np.array_equal(np.asarray(folded), np.asarray(total))

    def test_the_preallocation_is_not_mutated_by_the_fold(self):
        """`initial` is the example's own R_rlx; damaging it would silently
        double-count on a second call."""
        blocks = [np.ones((4, 4), dtype=complex) for _ in range(4)]
        weights = np.ones(4)
        initial = np.zeros((4, 4), dtype=complex)
        parfor(
            _weighted_block, range(len(blocks)), (blocks, weights), serial=True, reduction=operator.add, initial=initial
        )
        assert np.array_equal(initial, np.zeros((4, 4), dtype=complex))

    def test_the_accumulator_stays_complex(self):
        """`zeros(4,4,'like',1i)` is complex, and the .m prints imag(-Np'*R*Np),
        so a real accumulator would report the dynamic frequency shift as zero."""
        blocks = [np.full((4, 4), 1j * (n + 1)) for n in range(3)]
        weights = np.ones(3)
        initial = np.zeros((4, 4), dtype=complex)
        folded = parfor(
            _weighted_block, range(len(blocks)), (blocks, weights), serial=True, reduction=operator.add, initial=initial
        )
        assert np.iscomplexobj(folded)
        assert np.array_equal(np.imag(folded), np.full((4, 4), 6.0))

    def test_an_index_assign_contract_is_refused_here(self):
        """`initial=` without `reduction=` is a hard error, which is what makes
        the accumulate-versus-index-assign choice loud rather than silent."""
        with pytest.raises(ValueError, match='meaningless without a reduction'):
            parfor(
                _weighted_block,
                range(2),
                ([np.ones((4, 4))] * 2, np.ones(2)),
                serial=True,
                initial=np.zeros((4, 4), dtype=complex),
            )

    @needs_a_pool
    def test_both_paths_fold_to_the_same_matrix(self):
        """Item-order folding, so the two paths agree exactly, not approximately."""
        blocks = [np.full((4, 4), 1 / (n + 3), dtype=complex) for n in range(6)]
        weights = np.array([1 / (n + 7) for n in range(6)])
        initial = np.zeros((4, 4), dtype=complex)
        serial = parfor(
            _weighted_block, range(len(blocks)), (blocks, weights), serial=True, reduction=operator.add, initial=initial
        )
        concurrent = parfor(
            _weighted_block,
            range(len(blocks)),
            (blocks, weights),
            serial=False,
            reduction=operator.add,
            initial=initial,
        )
        assert np.array_equal(serial, concurrent)


class TestTheSignatureMatchesTheCallSite:
    """A drift here would be a TypeError minutes into a simulation."""

    def test_the_body_takes_the_item_first_then_the_broadcast(self):
        import inspect

        names = list(inspect.signature(orientation_adelim_rate).parameters)
        assert names == [
            'n',
            'I',
            'Q',
            'alphas',
            'betas',
            'gammas',
            'R_ni',
            'spin_system',
            'fast_idx',
            'slow_idx',
            'weights',
        ]

    def test_the_module_holds_exactly_one_public_function(self):
        """One function per distinct .m loop-body text."""
        public = [name for name in vars(module) if not name.startswith('_') and callable(vars(module)[name])]
        assert 'orientation_adelim_rate' in public
        assert sorted(public) == ['adelim', 'orientation', 'orientation_adelim_rate']
