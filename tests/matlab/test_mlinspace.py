"""Parity tests for matlab/mlinspace.py.

MATLAB's ``linspace(d1,d2,1)`` returns the interval END; NumPy's
``np.linspace(d1,d2,1)`` returns the interval START. Four experiments
build a sweep axis with a point count their validators allow to be 1, so the
divergence is reachable and — for a symmetric sweep — sign-flipping.

Ground truth is a run of MATLAB R2026a:

    linspace(10,20,1)      == 20
    linspace(-1000,1000,1) == 1000

Coverage: SCOPE31-PARTIAL — this pins the specific divergence described
above. It is not full coverage of src/spintropy/matlab/mlinspace.py.
"""

from __future__ import annotations

import importlib
import struct

import numpy as np
import pytest

from spintropy import mlinspace


class TestItIsNotNumpyLinspace:
    """Away from n == 1 the body is not np.linspace.

    Its general branch multiplies before it divides, and its centre-out branch mirrors a symmetric sweep exactly.
    """

    def test_the_docstrings_do_not_promise_np_linspace(self):
        """Neither docstring says it delegates to np.linspace or is a no-op for n > 1."""

        module = importlib.import_module('spintropy.matlab.mlinspace')
        for text in (module.__doc__, mlinspace.__doc__):
            assert 'delegates to np.linspace' not in text
            assert 'strict no-op' not in text
            assert 'Identical to' not in text
            assert 'toolbox' not in text

    def test_the_general_branch_multiplies_before_it_divides(self):
        """d1 + k*(d2-d1)/(n-1), element for element, against numpy's step-first rounding."""

        start, stop, count = 3.05, 3.4, 4096
        by_hand = start + np.arange(count, dtype=float) * (stop - start) / (count - 1)
        by_hand[0] = start
        by_hand[-1] = stop
        got = mlinspace(start, stop, count)
        assert np.array_equal(got, by_hand)
        assert np.count_nonzero(got != np.linspace(start, stop, count)) > 0

    def test_a_symmetric_sweep_is_exactly_antisymmetric(self):
        """The centre-out branch mirrors exactly, which is what separates it from np.linspace."""

        got = mlinspace(-100.0, 100.0, 100)
        numpy_sweep = np.linspace(-100.0, 100.0, 100)
        assert np.array_equal(got, -got[::-1])
        assert np.count_nonzero(got != numpy_sweep) > 0

    def test_the_difference_is_not_always_one_unit_in_the_last_place(self):
        """Near the centre of a symmetric sweep the elements are small: one ulp of the end is many of theirs."""

        got = mlinspace(-100.0, 100.0, 100)
        numpy_sweep = np.linspace(-100.0, 100.0, 100)
        ulps_of_each_element = np.abs(got - numpy_sweep) / np.spacing(np.abs(got))
        assert ulps_of_each_element.max() > 1.0
        assert np.abs(got - numpy_sweep).max() <= np.spacing(100.0)


class TestMatlabEndpointConvention:
    """n == 1 must give the END of the interval, as MATLAB does."""

    def test_single_point_is_the_interval_end(self):
        np.testing.assert_array_equal(mlinspace(10.0, 20.0, 1), [20.0])

    def test_symmetric_sweep_does_not_flip_sign(self):
        """The failure mode at n == 1: a sign-flipped frequency."""
        got = mlinspace(-1000.0, 1000.0, 1)
        np.testing.assert_array_equal(got, [1000.0])
        # numpy's answer is the negated one, which is the divergence mlinspace removes
        np.testing.assert_array_equal(np.linspace(-1000.0, 1000.0, 1), [-1000.0])

    def test_shape_and_dtype_survive(self):
        """Callers index the result as a 1-D array of length npoints."""
        got = mlinspace(10.0, 20.0, 1)
        assert got.shape == (1,)
        assert np.issubdtype(got.dtype, np.floating)


def _matlab_linspace(d1: float, d2: float, n: int) -> np.ndarray:
    """The reference `mlinspace` is checked against, written apart from it so the test does not test itself.

    The operand order is the whole point: it computes i*(d2-d1)/n1, where
    numpy computes i*((d2-d1)/n1), and the two round differently.
    """
    n = int(np.floor(float(n)))
    if n == 1:
        return np.array([float(d2)])
    n1 = n - 1
    if d1 == -d2 and n > 2:
        y = np.arange(-n1, n1 + 1, 2, dtype=float) * (d2 / n1)
        if n1 % 2 == 0:
            y[n1 // 2] = 0.0
    else:
        y = d1 + np.arange(n1 + 1, dtype=float) * (d2 - d1) / n1
    if y.size > 0:
        if d1 == d2:
            y[:] = d1
        else:
            y[0] = d1
            y[-1] = d2
    return y


class TestMatchesMatlabNotNumpy:
    """The contract is MATLAB's linspace, which numpy does not reproduce.

    Measured against MATLAB R2025b: numpy disagrees with
    MATLAB on 4 of 1024 points over [0.316, 0.326], 106 of 4096 over
    [3.05, 3.4], and up to 34 of 512 elsewhere -- always by one ulp, and
    always because numpy divides before multiplying.
    """

    @pytest.mark.parametrize('n', [0, 2, 3, 17, 100, 512, 1024, 4096])
    def test_matches_matlab(self, n):
        np.testing.assert_array_equal(mlinspace(10.0, 20.0, n), _matlab_linspace(10.0, 20.0, n))

    def test_matches_matlab_on_a_reversed_interval(self):
        np.testing.assert_array_equal(mlinspace(5.0, -5.0, 11), _matlab_linspace(5.0, -5.0, 11))

    @pytest.mark.parametrize(
        'lo, hi, n',
        [(0.316, 0.326, 1024), (0.27, 0.35, 512), (0.25, 0.40, 512), (3.05, 3.4, 4096), (9.32, 9.56, 4096)],
    )
    def test_the_five_fieldsweep_windows(self, lo, hi, n):
        """The windows the six field-sweep examples actually use."""
        np.testing.assert_array_equal(mlinspace(lo, hi, n), _matlab_linspace(lo, hi, n))

    def test_it_genuinely_differs_from_numpy_somewhere(self):
        """If this ever passes trivially, the operand-order fix has been lost."""
        assert not np.array_equal(mlinspace(3.05, 3.4, 4096), np.linspace(3.05, 3.4, 4096))

    def test_a_symmetric_sweep_takes_the_centred_branch(self):
        """A sweep with d1 == -d2 is built outwards from zero, with the midpoint pinned to zero."""
        got = mlinspace(-1000.0, 1000.0, 7)
        np.testing.assert_array_equal(got, _matlab_linspace(-1000.0, 1000.0, 7))
        assert got[3] == 0.0

    def test_a_degenerate_interval_is_filled_not_computed(self):
        np.testing.assert_array_equal(mlinspace(5.0, 5.0, 10), np.full(10, 5.0))

    def test_an_empty_result_does_not_index_itself(self):
        """A count of zero gives an empty array, and the endpoint assignment does not index into it."""
        assert mlinspace(10.0, 20.0, 0).shape == (0,)


class TestOverflowingIntermediate:
    """Where the product with the index would overflow, mlinspace divides by n-1 before multiplying.

    The expected vectors were printed by MATLAB R2025b with 17 significant figures (linspace of
    0 to 1e308 in 4 points, 0 to 1.5e308 in 5 points, 0.3 to 1.7e308 in 7 points).
    """

    def test_span_finite_and_product_overflowing_gives_no_infinity(self):
        got = mlinspace(0.0, 1e308, 4)
        assert np.all(np.isfinite(got))
        np.testing.assert_allclose(
            got, [0.0, 3.3333333333333332e307, 6.6666666666666664e307, 1e308], rtol=2e-16, atol=0
        )

    def test_a_second_overflowing_interval(self):
        got = mlinspace(0.0, 1.5e308, 5)
        np.testing.assert_allclose(got, [0.0, 3.75e307, 7.5000000000000001e307, 1.125e308, 1.5e308], rtol=2e-16, atol=0)

    def test_a_nonzero_start(self):
        got = mlinspace(0.3, 1.7e308, 7)
        expected = [
            0.3,
            2.8333333333333334e307,
            5.6666666666666668e307,
            8.4999999999999997e307,
            1.1333333333333334e308,
            1.4166666666666667e308,
            1.6999999999999999e308,
        ]
        np.testing.assert_allclose(got, expected, rtol=2e-16, atol=0)

    def test_an_overflowing_span_still_scales_each_end(self):
        got = mlinspace(-1.5e308, 1e308, 5)
        np.testing.assert_allclose(
            got, [-1.5e308, -8.7500000000000001e307, -2.5e307, 3.75e307, 1e308], rtol=2e-16, atol=0
        )


class TestSingleSitesTakeMatlabsEndpoint:
    """Every site that passes a user-reachable count of 1 to a linspace uses mlinspace, not np.linspace."""

    MODULES = [
        'spintropy.etc.molecules.fatty_acid',
        'spintropy.experiments.imaging.qxspen_kernel',
        'spintropy.experiments.pseudocon.probmax',
        'spintropy.interfaces.pdb_bmrb.nuclacid',
        'spintropy.interfaces.pdb_bmrb.protein',
        'spintropy.kernel.grids.grid_igloo',
        'spintropy.kernel.plotting.axis_1d',
        'spintropy.kernel.plotting.contspacing',
        'spintropy.kernel.plotting.sweep2ticks',
        'spintropy.kernel.plotting.zoom_3d',
        'spintropy.kernel.pulses.read_wave',
        'spintropy.kernel.pulses.sech_pulse',
        'spintropy.kernel.pulses.vg_pulse',
        'spintropy.kernel.utilities.expdrop',
        'spintropy.kernel.utilities.g2fplanck',
    ]

    @pytest.mark.parametrize('module_name', MODULES)
    def test_the_module_calls_mlinspace(self, module_name):
        import importlib
        import inspect

        source = inspect.getsource(importlib.import_module(module_name))
        assert 'mlinspace(' in source, f'{module_name} lost its mlinspace call'


class TestReachableCallSitesUseIt:
    """The sweep axes whose validators admit a single point.

    Each mirrors a MATLAB validator that permits npoints == 1, so the
    divergence is reachable and the axis must use MATLAB semantics. Sites
    where n == 1 is unreachable in BOTH languages (e.g. fieldscan_magn, whose
    >= 2 guard mirrors MATLAB's) deliberately keep np.linspace.

    A site table is a reachability record, not a correctness check: asserting
    that a module still CALLS `mlinspace` cannot tell a live convention from a
    fossilised one.
    """

    SITES = [
        ('spintropy.experiments.slowpass', 'npoints'),
        ('spintropy.experiments.fieldsweep', 'npoints'),
        ('spintropy.experiments.fieldscan_enlev', 'npoints'),
        ('spintropy.experiments.rapidscan', 'nsteps'),
    ]

    @pytest.mark.parametrize('module_name, axis_field', SITES)
    def test_site_uses_mlinspace(self, module_name, axis_field):
        import importlib
        import inspect

        source = inspect.getsource(importlib.import_module(module_name))
        assert 'mlinspace(' in source, (
            f'{module_name} builds its {axis_field} axis with np.linspace; '
            'MATLAB returns the interval END when the count is 1'
        )


def _doubles(*hex_words: str) -> np.ndarray:
    """Doubles from the 16 hex digits MATLAB's %bx conversion prints."""
    return np.array([struct.unpack('>d', bytes.fromhex(word))[0] for word in hex_words])


class TestOverflowingIntermediateToTheBit:
    """linspace's own output in R2025b, printed with %bx, so that one ulp of operand order shows."""

    @pytest.mark.parametrize(
        'start, stop, count, matlab_bits',
        [
            (0.0, 1e308, 4, ['0000000000000000', '7fc7bbef5d3a60d5', '7fd7bbef5d3a60d5', '7fe1ccf385ebc8a0']),
            (1e308, 0.0, 4, ['7fe1ccf385ebc8a0', '7fd7bbef5d3a60d6', '7fc7bbef5d3a60d6', '0000000000000000']),
            (
                0.3,
                1.7e308,
                7,
                [
                    '3fd3333333333333',
                    '7fc42c8b75a4d24f',
                    '7fd42c8b75a4d24f',
                    '7fde42d130773b76',
                    '7fe42c8b75a4d24f',
                    '7fe937ae530e06e3',
                    '7fee42d130773b76',
                ],
            ),
            (
                -2.6e307,
                1.1100000000000001e308,
                6,
                [
                    'ffc2833ab43ce521',
                    '7f7fe60e8164fd20',
                    '7fc4819b9c5334f3',
                    '7fd40203624da0fe',
                    '7fddc338f671a784',
                    '7fe3c237454ad704',
                ],
            ),
            (
                9.8e307,
                -6.7e307,
                6,
                [
                    '7fe171cfeec33a5f',
                    '7fd72409614c1e69',
                    '7fc6c8e5ca239028',
                    'ff76c8e5ca239080',
                    'ffc8357426c5c92c',
                    'ffd7da508f9d3aeb',
                ],
            ),
            (
                8.5e307,
                -7.5e307,
                7,
                [
                    '7fde42d130773b76',
                    '7fd4c471719314ba',
                    '7fc68c23655ddbfe',
                    '7f9c7b1f3cac7440',
                    'ffbedab72c657de0',
                    'ffd1350d89fd8634',
                    'ffdab36d48e1acf0',
                ],
            ),
        ],
    )
    def test_divide_first_branch(self, start, stop, count, matlab_bits):
        np.testing.assert_array_equal(mlinspace(start, stop, count), _doubles(*matlab_bits))
