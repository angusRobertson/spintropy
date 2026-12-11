"""Tests for kernel/plotting/crop_2d.py: the direction-aware bound search and the out-of-axis refusal.

The four bound searches are direction-aware -- a descending ppm axis, which is
what a negative-gamma isotope such as 15N gives, takes find(...,1,'last')
crossings -- and cropping bounds that lie outside either axis are refused.

The MATLAB numbers below were printed by crop_2d.m itself, under MATLAB R2025b
and Spinach at `27dcefef`, on the same inputs: spectra whose elements are their
own 1-based column-major linear indices, so the first retained element and the
crop size give the four 1-based bounds. The Python bounds must be exactly one less.

Coverage: SCOPE31-PARTIAL -- the bound search, the refusal and its boundary
(a lower bound equal to the axis minimum is accepted), the retained empty-find
guard in both dimensions, an F2 upper bound on an interior axis point, and the
returned parameters. _grumble is not covered.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import crop_2d, ft_axis, spin

MESSAGE = 'crop_ranges must lie inside the spectrum axes.'

# Probe cases: spins, shape, offset, sweep, crop ranges, MATLAB (L1, R1, L2, R2),
# MATLAB zerofill, sweep and offset of the returned parameters
# fmt: off
MATLAB_CASES = {
    'f1_descending': (['15N', '1H'], (256, 256), [0.0, 0.0], [20000.0, 20000.0],
                      [[-100.0, 50.0], [-10.0, 6.0]], (90, 206, 53, 176),
                      [117, 124], [9140.625, 9687.5], [1484.375, -1093.75]),
    'f2_descending': (['1H', '15N'], (256, 200), [500.0, -300.0], [20000.0, 16000.0],
                      [[-10.0, 6.0], [-100.0, 50.0]], (46, 169, 66, 180),
                      [124, 115], [9687.5, 9200.0], [-1140.625, 1460.0]),
    'both_descending_odd': (['15N', '15N'], (255, 129), [100.0, 200.0], [20000.0, 15000.0],
                            [[-100.0, 50.0], [-120.0, 30.0]], (87, 204, 47, 126),
                            [118, 80], [9254.9019607843147, 9302.3255813953474],
                            [1511.7647058823536, 2758.13953488372]),
}
# fmt: on

# Probe cases for a lower bound exactly at its axis minimum and an upper bound 1 ppm
# below its axis maximum, on 256x256 with offsets [0, 0] and sweeps [20000, 20000]:
# tested dimension, spins, the other dimension's crop range, MATLAB (L1, R1, L2, R2),
# MATLAB lo and hi (printed with %.17g), MATLAB zerofill
# fmt: off
LOWER_AT_MINIMUM = {
    'f1_ascending_1H':   (0, ['1H', '15N'], [-100.0, 50.0], (2, 249, 90, 206),
                          -16.657159695668064, 15.527025635545655, [248, 117]),
    'f1_descending_15N': (0, ['15N', '1H'], [-10.0, 6.0], (1, 255, 53, 176),
                          -163.0671958980536, 163.35118956654222, [255, 124]),
    'f2_ascending_1H':   (1, ['15N', '1H'], [-100.0, 50.0], (90, 206, 2, 249),
                          -16.657159695668064, 15.527025635545655, [117, 248]),
    'f2_descending_15N': (1, ['1H', '15N'], [-10.0, 6.0], (53, 176, 1, 255),
                          -163.0671958980536, 163.35118956654222, [124, 255]),
}
# fmt: on

# Probe cases for an F2 upper bound exactly on an F2 axis point, on 256x256 with
# offsets [0, 0] and sweeps [20000, 20000], the lower bound 1 ppm above the F2 axis
# minimum: F2 isotope, spins, the F1 crop range, MATLAB lo and hi (printed with %.17g),
# and for the interior point MATLAB (L1, R1, L2, R2) and zerofill. The interior hi is
# MATLAB's axis_f2_ppm(200), axis_f2_ppm[199] here.
# fmt: off
F2_UPPER_AT_MAXIMUM = {
    '1H':  (['15N', '1H'], [-100.0, 50.0], -15.657159695668064, 16.527025635545655),
    '15N': (['1H', '15N'], [-10.0, 6.0], -162.0671958980536, 164.35118956654222),
}
F2_UPPER_ON_AN_INTERIOR_POINT = {
    '1H':  (['15N', '1H'], [-100.0, 50.0], -15.657159695668064, 9.2395182686908779,
            (90, 206, 9, 201), [117, 193]),
    '15N': (['1H', '15N'], [-10.0, 6.0], -162.0671958980536, -91.163550462691376,
            (53, 176, 199, 255), [124, 57]),
}
# fmt: on


def _spin_system(spins):
    return {'comp': {'isotopes': sorted(set(spins))}, 'inter': {'magnet': 14.1}}


def _parameters(spins, offset, sweep):
    # A fresh dict every call: crop_2d rewrites the caller's parameters
    return {'spins': list(spins), 'offset': list(offset), 'sweep': list(sweep)}


def _indexed(shape):
    # Elements are their own 1-based column-major linear indices, as in the MATLAB probe
    return np.arange(1, shape[0] * shape[1] + 1, dtype=float).reshape(shape, order='F')


def _ppm_axis(offset, sweep, npoints, isotope):
    # The .m's own Hz-to-ppm expression, built from the public inputs
    _, gamma, _ = spin(isotope)
    return 1e6 * (2.0 * np.pi) * ft_axis(offset, sweep, npoints) / (gamma * 14.1)


@pytest.mark.parametrize('case', sorted(MATLAB_CASES))
def test_bounds_are_matlab_bounds_minus_one(case):
    """Every bound equals the MATLAB bound minus one, on ascending and descending axes alike."""
    spins, shape, offset, sweep, ranges, ml_bounds, _, _, _ = MATLAB_CASES[case]
    spec = _indexed(shape)

    out, _ = crop_2d(_spin_system(spins), spec, _parameters(spins, offset, sweep), ranges)

    ml_l1, ml_r1, ml_l2, ml_r2 = ml_bounds
    assert out.shape == (ml_r1 - ml_l1 + 1, ml_r2 - ml_l2 + 1)
    assert np.array_equal(out, spec[ml_l1 - 1 : ml_r1, ml_l2 - 1 : ml_r2])


@pytest.mark.parametrize('case', sorted(MATLAB_CASES))
def test_returned_parameters_match_matlab(case):
    """zerofill, sweep and offset are MATLAB's, and rebuild the retained Hz points."""
    spins, shape, offset, sweep, ranges, ml_bounds, ml_zerofill, ml_sweep, ml_offset = MATLAB_CASES[case]

    _, p = crop_2d(_spin_system(spins), _indexed(shape), _parameters(spins, offset, sweep), ranges)

    assert p['zerofill'] == ml_zerofill
    assert p['sweep'] == pytest.approx(ml_sweep, rel=1e-15, abs=0.0)
    assert p['offset'] == pytest.approx(ml_offset, rel=1e-13, abs=0.0)

    # The new offset/sweep/zerofill reproduce the retained axis points
    ml_l1, ml_r1, ml_l2, ml_r2 = ml_bounds
    kept_f1 = ft_axis(offset[0], sweep[0], shape[0])[ml_l1 - 1 : ml_r1]
    kept_f2 = ft_axis(offset[1], sweep[1], shape[1])[ml_l2 - 1 : ml_r2]
    assert np.allclose(ft_axis(p['offset'][0], p['sweep'][0], p['zerofill'][0]), kept_f1, rtol=0.0, atol=1e-9)
    assert np.allclose(ft_axis(p['offset'][1], p['sweep'][1], p['zerofill'][1]), kept_f2, rtol=0.0, atol=1e-9)


def test_descending_crop_is_the_reflected_ascending_crop():
    """A 15N axis keeps the points the ascending rule keeps on the same axis reversed."""
    npoints, lo, hi = 256, -100.0, 50.0
    ppm = _ppm_axis(0.0, 20000.0, npoints, '15N')
    assert ppm[0] > ppm[-1], 'the 15N ppm axis must be descending for this test to mean anything'

    # Ascending rule on the reversed axis, mapped back
    asc = ppm[::-1]
    l_a = int(np.flatnonzero(asc > lo)[0])
    r_a = int(np.flatnonzero(asc > hi)[0])
    first, last = npoints - 1 - r_a, npoints - 1 - l_a

    spec = _indexed((npoints, npoints))
    out, _ = crop_2d(
        _spin_system(['15N', '1H']), spec, _parameters(['15N', '1H'], [0, 0], [20000, 20000]), [[lo, hi], [-10.0, 6.0]]
    )

    assert out.shape[0] == last - first + 1
    assert np.array_equal(out[:, 0], spec[first : last + 1, 52])


def test_ascending_axes_keep_the_first_crossings():
    """1H on both axes: the bounds are the first points above lo and above hi."""
    lo, hi = -10.0, 6.0
    ppm = _ppm_axis(0.0, 20000.0, 256, '1H')
    assert ppm[0] < ppm[-1]
    first = int(np.flatnonzero(ppm > lo)[0])
    last = int(np.flatnonzero(ppm > hi)[0])

    spec = _indexed((256, 256))
    out, _ = crop_2d(
        _spin_system(['1H']), spec, _parameters(['1H', '1H'], [0, 0], [20000, 20000]), [[lo, hi], [lo, hi]]
    )

    assert np.array_equal(out, spec[first : last + 1, first : last + 1])


@pytest.mark.parametrize(
    ('spins', 'ranges'),
    [
        # f1 lower bound: below the 1H axis, inside the 15N one
        (['1H', '15N'], [[-20.0, 6.0], [-100.0, 50.0]]),
        # f2 lower bound: below the 15N axis
        (['1H', '15N'], [[-10.0, 6.0], [-200.0, 50.0]]),
        # f1 lower bound on a descending 15N axis, upper bound inside
        (['15N', '1H'], [[-200.0, 50.0], [-10.0, 6.0]]),
    ],
)
def test_bounds_outside_the_axes_are_refused(spins, ranges):
    """A lower bound below its axis is refused, as the `.m` does, rather than cropped from the edge."""
    with pytest.raises(ValueError, match=MESSAGE):
        crop_2d(_spin_system(spins), _indexed((256, 256)), _parameters(spins, [0, 0], [20000, 20000]), ranges)


@pytest.mark.parametrize('case', sorted(LOWER_AT_MINIMUM))
def test_lower_bound_at_the_axis_minimum_is_accepted(case):
    """lo == min(axis) lies inside the axis: MATLAB crops rather than refusing, and so must crop_2d."""
    dim, spins, other, ml_bounds, ml_lo, ml_hi, ml_zerofill = LOWER_AT_MINIMUM[case]
    ppm = _ppm_axis(0.0, 20000.0, 256, spins[dim])
    lo, hi = float(ppm.min()), float(ppm.max()) - 1

    # The test's axis ends are MATLAB's to the last bit, so lo sits exactly on the refusal's boundary
    assert (lo, hi) == (ml_lo, ml_hi)
    assert (ppm[0] > ppm[-1]) == (spins[dim] == '15N')

    ranges = [[lo, hi], other] if dim == 0 else [other, [lo, hi]]
    spec = _indexed((256, 256))
    out, p = crop_2d(_spin_system(spins), spec, _parameters(spins, [0, 0], [20000, 20000]), ranges)

    ml_l1, ml_r1, ml_l2, ml_r2 = ml_bounds
    assert np.array_equal(out, spec[ml_l1 - 1 : ml_r1, ml_l2 - 1 : ml_r2])
    assert p['zerofill'] == ml_zerofill


@pytest.mark.parametrize('isotope', ['1H', '15N'])
def test_upper_bound_at_the_axis_maximum_reaches_the_empty_find_guard(isotope):
    """hi == max(axis) passes the refusal and then finds nothing above hi: the retained guard fires."""
    ppm = _ppm_axis(0.0, 20000.0, 256, isotope)
    lo, hi = float(ppm.min()) + 1.0, float(ppm.max())

    # The refusal predicate is false here, so it is the retained guard that raises
    assert not (lo < ppm.min() or hi > ppm.max())
    assert np.flatnonzero(ppm > hi).size == 0

    other = [-10.0, 6.0] if isotope == '15N' else [-100.0, 50.0]
    spins = [isotope, '15N' if isotope == '1H' else '1H']
    with pytest.raises(ValueError, match=MESSAGE):
        crop_2d(
            _spin_system(spins), _indexed((256, 256)), _parameters(spins, [0, 0], [20000, 20000]), [[lo, hi], other]
        )


@pytest.mark.parametrize('isotope', sorted(F2_UPPER_AT_MAXIMUM))
def test_f2_upper_bound_at_the_axis_maximum_reaches_the_empty_find_guard(isotope):
    """The F2 counterpart: hi == max(axis_f2) passes the refusal, finds nothing above it, and the guard fires."""
    spins, other, ml_lo, ml_hi = F2_UPPER_AT_MAXIMUM[isotope]
    ppm = _ppm_axis(0.0, 20000.0, 256, isotope)
    lo, hi = float(ppm.min()) + 1.0, float(ppm.max())

    # MATLAB's lo and hi to the last bit; the refusal predicate is false, so it is the guard that raises
    assert (lo, hi) == (ml_lo, ml_hi)
    assert not (lo < ppm.min() or hi > ppm.max())
    assert np.flatnonzero(ppm > hi).size == 0

    with pytest.raises(ValueError, match=MESSAGE):
        crop_2d(
            _spin_system(spins), _indexed((256, 256)), _parameters(spins, [0, 0], [20000, 20000]), [other, [lo, hi]]
        )


@pytest.mark.parametrize('isotope', sorted(F2_UPPER_ON_AN_INTERIOR_POINT))
def test_f2_upper_bound_on_an_axis_point_crops_one_point_past_it(isotope):
    """hi on an interior F2 point: the strict > search keeps that point and the next one beyond it, both directions."""
    spins, other, ml_lo, ml_hi, ml_bounds, ml_zerofill = F2_UPPER_ON_AN_INTERIOR_POINT[isotope]
    ppm = _ppm_axis(0.0, 20000.0, 256, isotope)
    lo, hi = float(ppm.min()) + 1.0, float(ppm[199])

    assert (lo, hi) == (ml_lo, ml_hi)
    assert (ppm[0] > ppm[-1]) == (isotope == '15N')

    spec = _indexed((256, 256))
    out, p = crop_2d(_spin_system(spins), spec, _parameters(spins, [0, 0], [20000, 20000]), [other, [lo, hi]])

    ml_l1, ml_r1, ml_l2, ml_r2 = ml_bounds
    assert out.shape == (ml_r1 - ml_l1 + 1, ml_r2 - ml_l2 + 1)
    assert np.array_equal(out, spec[ml_l1 - 1 : ml_r1, ml_l2 - 1 : ml_r2])
    assert p['zerofill'] == ml_zerofill
