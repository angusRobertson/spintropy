"""Contract tests for examples/giant_spin/case_studies/ho_twelfth_rank/ho_pzdo4_params.py.

`ho_pzdo4_params` is not an example: it is the crystal field table of the
Ho(pzdo)4 case studies, shared by `ho_pzdo4_profiles` and `ho_pzdo4_powder`,
which both turn it into spherical tensor coefficients with the loop

    stev=zeros(2*k+1,1); sel=(ks==k); stev(qs(sel)+k+1)=bkq(sel);

A transcription slip here moves a crystal field coefficient onto the wrong
Stevens operator in both examples at once, and nothing downstream would notice:
`create()` validates only the length of each rank's vector.

What is asserted, and why each check fails if `ho_pzdo4_params` is wrong:

- **Shapes and dtypes.** Three flat arrays of 90. `ks` and `qs` are integer,
  because the callers index with `qs[sel] + k`; a float `qs` raises
  `IndexError` there.

- **The (k, q) ladder.** Ranks 2, 4, ..., 12, each with every projection from
  -k to +k in increasing order, which is the order `stev2sph` expects. A
  dropped or duplicated entry anywhere shifts every later coefficient.

- **Thirteen coefficients, as literals,** looked up by their (k, q) label
  rather than by position, so the pairing of `bkq` with `ks`/`qs` is under
  test. The literals were read out of the `.m` at `bf98b0f8`: one per rank at
  q=0, both ends of the table, and a few off-axis terms.

- **The callers' index rebasing.** `stev(qs(sel)+k+1)` is 1-based;
  `ho_pzdo4_profiles.py` and `ho_pzdo4_powder.py` write `stev[qs[sel] + k]`.
  The rank-2 vector must come out as
  `[B(2,-2), B(2,-1), B(2,0), B(2,1), B(2,2)]`, and the odd ranks that the
  callers also loop over must come out all zero.

Nothing here needs `stev2sph`, the spin system or the phonon bath.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy.examples.giant_spin.case_studies.ho_twelfth_rank.ho_pzdo4_params import ho_pzdo4_params

# (k, q, coefficient in cm^-1), each read from the .m by its (k, q) label
MATLAB_SPOT_VALUES = [
    (2, -2, 3.4994750592e-02),
    (2, 0, 2.7144135449e-02),
    (2, 2, 8.5970155653e-02),
    (4, 0, 2.5841103918e-03),
    (4, 4, 5.0515480805e-03),
    (6, -6, -3.6232763990e-05),
    (6, 0, -2.7399050125e-05),
    (8, 0, 9.0399850984e-11),
    (8, 4, 3.3785241673e-09),
    (10, 0, -2.7807784120e-12),
    (12, -12, 2.2136397908e-13),
    (12, 0, 1.3681893596e-14),
    (12, 12, -2.0566624637e-13),
]


@pytest.fixture(scope='module')
def table():
    return ho_pzdo4_params()


class TestShapes:
    def test_three_outputs(self, table):
        assert len(table) == 3

    def test_each_output_is_a_flat_array_of_ninety(self, table):
        for array in table:
            assert isinstance(array, np.ndarray)
            assert array.shape == (90,)

    def test_ranks_and_projections_are_integers_so_they_can_index(self, table):
        ks, qs, _ = table
        assert np.issubdtype(ks.dtype, np.integer)
        assert np.issubdtype(qs.dtype, np.integer)

    def test_coefficients_are_real_floats(self, table):
        _, _, bkq = table
        assert bkq.dtype == np.float64
        assert np.all(np.isfinite(bkq))


class TestTheRankProjectionLadder:
    def test_ranks_are_the_even_ranks_two_to_twelve(self, table):
        ks, _, _ = table
        assert sorted(set(ks.tolist())) == [2, 4, 6, 8, 10, 12]

    def test_each_rank_appears_two_k_plus_one_times_in_one_block(self, table):
        ks, _, _ = table
        expected = np.concatenate([np.full(2 * k + 1, k) for k in (2, 4, 6, 8, 10, 12)])
        np.testing.assert_array_equal(ks, expected)

    def test_projections_run_minus_k_to_k_in_increasing_order(self, table):
        ks, qs, _ = table
        for k in (2, 4, 6, 8, 10, 12):
            np.testing.assert_array_equal(qs[ks == k], np.arange(-k, k + 1))

    def test_no_label_is_repeated(self, table):
        ks, qs, _ = table
        assert len(set(zip(ks.tolist(), qs.tolist()))) == 90


class TestCoefficientsMatchTheMatlabTable:
    @pytest.mark.parametrize(('k', 'q', 'value'), MATLAB_SPOT_VALUES)
    def test_coefficient_by_label(self, table, k, q, value):
        ks, qs, bkq = table
        sel = (ks == k) & (qs == q)
        assert np.count_nonzero(sel) == 1
        assert bkq[sel][0] == pytest.approx(value, rel=1e-15, abs=0.0)

    def test_first_and_last_entries_by_position(self, table):
        _, _, bkq = table
        assert bkq[0] == pytest.approx(3.4994750592e-02, rel=1e-15, abs=0.0)
        assert bkq[-1] == pytest.approx(-2.0566624637e-13, rel=1e-15, abs=0.0)


class TestTheCallersIndexRebasing:
    """The loop both Ho(pzdo)4 examples run, transcribed from `ho_pzdo4_profiles.py` and `ho_pzdo4_powder.py`."""

    @staticmethod
    def stevens_vector(table, k):
        ks, qs, bkq = table
        stev = np.zeros(2 * k + 1)
        sel = ks == k
        stev[qs[sel] + k] = bkq[sel]
        return stev

    def test_rank_two_lands_in_increasing_projection_order(self, table):
        expected = np.array(
            [3.4994750592e-02, -2.7086096290e-06, 2.7144135449e-02, -3.8607263323e-06, 8.5970155653e-02]
        )
        np.testing.assert_allclose(self.stevens_vector(table, 2), expected, rtol=1e-15, atol=0.0)

    def test_every_even_rank_vector_holds_its_whole_block(self, table):
        ks, _, bkq = table
        for k in (2, 4, 6, 8, 10, 12):
            np.testing.assert_array_equal(self.stevens_vector(table, k), bkq[ks == k])

    def test_odd_ranks_are_all_zero(self, table):
        for k in (1, 3, 5, 7, 9, 11):
            stev = self.stevens_vector(table, k)
            assert stev.shape == (2 * k + 1,)
            assert not np.any(stev)
