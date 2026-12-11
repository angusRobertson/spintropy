"""Contract of `rdc_fit`, whose `.m` solves for the Saupe vector with backslash.

With fewer independent couplings than the five unknowns, MATLAB's backslash returns a basic solution of QR with
column pivoting, with at most rank(D') nonzero components, where a minimum-norm solver returns another point of the
same solution set. A square singular system goes through LU and comes back NaN. Every expected matrix below is what
`rdc_fit.m` returned on R2025b.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import scipy.linalg as sla

from spintropy import rdc_fit


def _origin_bond(direction) -> list[np.ndarray]:
    """A pair of coordinates: one atom at the origin and the other along the given vector."""

    return [np.zeros(3), np.asarray(direction, dtype=float)]


def _generic_directions() -> np.ndarray:
    """Seven bond directions in general position, so that the 7x5 system has full column rank."""

    return np.array(
        [
            [1.0, 0.1, 0.2],
            [0.1, 1.0, -0.3],
            [-0.4, 0.2, 1.0],
            [0.7, 0.7, 0.1],
            [0.6, -0.8, 0.2],
            [0.1, 0.6, 0.8],
            [-0.5, 0.5, 0.7],
        ]
    )


def test_two_bonds_get_matlabs_basic_solution():
    """Full row rank, 2x5: MATLAB gives no warning, and two pivot columns carry the whole answer."""

    isotopes = [['13C', '1H'], ['15N', '1H']]
    xyz = [_origin_bond([0.63, 0.63, 0.63]), _origin_bond([0.8, 0.0, 0.6])]

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        S = rdc_fit(isotopes, xyz, np.array([10.0, -5.0]))

    # fmt: off
    expected = np.array([[0.0, 0.0, -0.00021390692808999546],
                         [0.0, 0.0, -0.00010866796167224884],
                         [-0.00021390692808999546, -0.00010866796167224884, 0.0]])
    # fmt: on
    np.testing.assert_allclose(S, expected, rtol=1e-12, atol=1e-18)


def test_parallel_bonds_get_matlabs_basic_solution_and_its_warning():
    """3x5 of rank 1: one pivot column, and the warning MATLAB gives for it."""

    isotopes = [['13C', '1H'], ['15N', '1H'], ['13C', '1H']]
    xyz = [_origin_bond([0.63, 0.63, 0.63]), _origin_bond([0.63, 0.63, 0.63]), _origin_bond([1.26, 1.26, 1.26])]

    with pytest.warns(UserWarning, match='Rank deficient, rank = 1'):
        S = rdc_fit(isotopes, xyz, np.array([10.0, -5.0, 3.0]))

    # fmt: off
    expected = np.array([[0.0, 0.0, -0.00016963424028147852],
                         [0.0, 0.0, -0.00016963424028147852],
                         [-0.00016963424028147852, -0.00016963424028147852, 0.0]])
    # fmt: on
    np.testing.assert_allclose(S, expected, rtol=1e-12, atol=1e-18)


@pytest.mark.parametrize(
    'directions',
    [
        np.array([[1.0, 0.0, 0.0]] * 5),
        np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 0.0], [1.0, 0.0, 1.0]]),
    ],
    ids=['parallel-bonds', 'axes-and-two-diagonals'],
)
def test_a_square_singular_system_comes_back_nan(directions):
    """Five bonds of rank below five: LU meets a zero pivot. MATLAB returned NaN for both geometries."""

    directions = directions / np.linalg.norm(directions, axis=1, keepdims=True)
    isotopes = [['13C', '1H']] * 5
    xyz = [_origin_bond(direction) for direction in directions]

    with pytest.warns(sla.LinAlgWarning):
        S = rdc_fit(isotopes, xyz, np.array([1.0, -2.0, 3.0, -4.0, 5.0]))

    assert S.shape == (3, 3)
    assert np.all(np.isnan(S))


def test_a_full_rank_fit_recovers_the_tensor_it_was_built_from():
    """Identity: couplings back-calculated from a traceless symmetric S give that S back."""

    from spintropy import xyz2rdc

    # fmt: off
    saupe = np.array([[ 3e-4,  1e-4, -2e-4],
                      [ 1e-4, -5e-4,  4e-4],
                      [-2e-4,  4e-4,  2e-4]])
    # fmt: on
    directions = _generic_directions()
    isotopes = [['15N', '1H']] * directions.shape[0]
    xyz = [_origin_bond(direction) for direction in directions]
    rdc = np.array([xyz2rdc('15N', '1H', pair[0], pair[1], [saupe, 'saupe']) for pair in xyz], dtype=np.float64).ravel()

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        S = rdc_fit(isotopes, xyz, rdc)

    np.testing.assert_allclose(S, saupe, rtol=0, atol=1e-12)


def test_four_bonds_get_matlabs_basic_solution_and_reproduce_their_couplings():
    """4x5 of full row rank, read on R2025b: no warning, and an exact fit, which any solver of the system must give."""

    from spintropy import xyz2rdc

    directions = np.array([[1.0, 0.1, 0.2], [0.1, 1.0, -0.3], [-0.4, 0.2, 1.0], [0.7, 0.7, 0.1]])
    xyz = [_origin_bond(direction) for direction in directions]
    rdc = np.array([1.0, -2.0, 3.0, -4.0])

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        S = rdc_fit([['15N', '1H']] * 4, xyz, rdc)

    # fmt: off
    expected = np.array([[0.00015987109548679153, -7.9756770524480226e-05, -0.00022628708306392042],
                         [-7.9756770524480226e-05, -0.00021360403042584516, -0.0001755044531122867],
                         [-0.00022628708306392042, -0.0001755044531122867, 5.3732934939053612e-05]])
    # fmt: on
    np.testing.assert_allclose(S, expected, rtol=1e-11, atol=0)
    back = np.array([xyz2rdc('15N', '1H', pair[0], pair[1], [S, 'saupe']) for pair in xyz], dtype=np.float64).ravel()
    np.testing.assert_allclose(back, rdc, rtol=1e-10)


def test_coplanar_bonds_get_matlabs_basic_solution_and_its_warning():
    """6x5 of rank 3, the tall rank-deficient side, read on R2025b with `Rank deficient, rank = 3`."""

    half_root_three = np.sqrt(3.0) / 2.0
    # fmt: off
    directions = np.array([[1.0,              0.0,             0.0],
                           [half_root_three,  0.5,             0.0],
                           [0.5,              half_root_three, 0.0],
                           [0.0,              1.0,             0.0],
                           [-0.5,             half_root_three, 0.0],
                           [-half_root_three, 0.5,             0.0]])
    expected = np.array([[-6.1605195289918721e-05, 2.3711850722742679e-05, 0.0],
                         [2.3711850722742679e-05, 2.0535065096639578e-05, 0.0],
                         [0.0, 0.0, 4.1070130193279143e-05]])
    # fmt: on
    xyz = [_origin_bond(direction) for direction in directions]

    with pytest.warns(UserWarning, match='Rank deficient, rank = 3'):
        S = rdc_fit([['15N', '1H']] * 6, xyz, np.array([1.0, -2.0, 3.0, -4.0, 5.0, -6.0]))

    np.testing.assert_allclose(S, expected, rtol=1e-11, atol=1e-18)


@pytest.mark.parametrize('delta', [2e-15, 5e-15])
def test_nearly_parallel_bonds_are_read_at_matlabs_complex_rank_tolerance(delta):
    """The matrix here is complex, and MATLAB's rank tolerance for a complex matrix is ten times the real formula.

    R2025b printed `Rank deficient, rank = 1, tol =  1.801525e-09.`, S of about 2e-5, for both separations. The real
    formula gives 1.8e-10, below the second pivot, so it reads rank 2 and S of about 1e10 with no warning.
    """

    xyz = [_origin_bond([1.0, 0.0, 0.0]), _origin_bond([1.0, delta, 0.0])]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        S = rdc_fit([['15N', '1H']] * 2, xyz, np.array([1.0, -2.0]))

    assert any('Rank deficient, rank = 1' in str(item.message) for item in caught)
    assert np.max(np.abs(S)) == pytest.approx(2.0535065096639568e-05, rel=1e-9)


@pytest.mark.parametrize(
    ('direction', 'tolerance', 'largest'),
    [
        ([0.0, 0.0, 1.0], r'2\.953347e-10', 1.2734924090939268e-05),
        ([1.0, 0.0, 0.0], r'1\.808548e-10', 1.2734924090939261e-05),
        ([1.0, 1.0, 1.0], r'3\.281497e-10', 4.9629455001089318e-05),
    ],
    ids=['along-z', 'along-x', 'along-a-diagonal'],
)
def test_parallel_bonds_print_matlabs_tolerance(direction, tolerance, largest):
    """R2025b's readings. An axial bond has no imaginary part, so it has the real tolerance; a diagonal one does not."""

    direction = np.array(direction)
    xyz = [[np.zeros(3), direction], [np.zeros(3), direction], [np.zeros(3), 2.0 * direction]]

    with pytest.warns(UserWarning, match=rf'Rank deficient, rank = 1, tol = {tolerance}\.'):
        S = rdc_fit([['15N', '1H']] * 3, xyz, np.array([1.0, -2.0, 3.0]))

    assert np.max(np.abs(S)) == pytest.approx(largest, rel=1e-13)


def _nearly_coplanar_bonds(delta: float) -> list[list[np.ndarray]]:
    """Six bonds of order delta out of a plane, so that the last two pivots of the 6x5 system scale with it."""

    half_root_three = np.sqrt(3.0) / 2.0
    # fmt: off
    plane = [(1.0, 0.0), (half_root_three, 0.5), (0.5, half_root_three),
             (0.0, 1.0), (-0.5, half_root_three), (-half_root_three, 0.5)]
    # fmt: on
    heights = [1.0, 2.0, 1.0, -2.0, 1.0, 2.0]
    return [_origin_bond([x, y, delta * height]) for (x, y), height in zip(plane, heights)]


def test_a_tall_system_between_the_two_tolerances_takes_the_rank_backslash_reads():
    """R2025b reads rank 3 at delta=2e-15, and returns the coplanar answer, with `tol = 3.744399e-09`.

    The last two pivots are near 1e-9, and the largest singular value's own tolerance is 3.7e-10. So a rank test on the
    singular values reads full column rank there and returns a least squares answer of order 1e9.
    """

    # fmt: off
    expected = np.array([[-6.1605195289918721e-05, 2.3711850722742679e-05, 0.0],
                         [2.3711850722742679e-05, 2.0535065096639578e-05, 0.0],
                         [0.0, 0.0, 4.1070130193279143e-05]])
    # fmt: on

    with pytest.warns(UserWarning, match=r'Rank deficient, rank = 3, tol = 3\.744399e-09\.'):
        S = rdc_fit([['15N', '1H']] * 6, _nearly_coplanar_bonds(2e-15), np.array([1.0, -2.0, 3.0, -4.0, 5.0, -6.0]))

    np.testing.assert_allclose(S, expected, rtol=1e-11, atol=1e-18)


def test_a_tall_system_above_both_tolerances_is_full_rank():
    """R2025b reads full rank at delta=2e-14, with no warning and an answer of order 4.5e9."""

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        S = rdc_fit([['15N', '1H']] * 6, _nearly_coplanar_bonds(2e-14), np.array([1.0, -2.0, 3.0, -4.0, 5.0, -6.0]))

    assert np.max(np.abs(S)) == pytest.approx(4479024281.4356575, rel=0.2)


@pytest.mark.parametrize(
    ('isotopes', 'xyz', 'rdc', 'message'),
    [
        ('13C', [], np.zeros(0), 'isotopes must be a list of'),
        ([['1H', '1H']], [_origin_bond([1.0, 0.0, 0.0])], np.zeros(1), 'must belong to different isotopes'),
        ([['13C', '1H']], 'xyz', np.zeros(1), 'xyz must be a list of'),
        ([['13C', '1H']], [[np.zeros(2), np.zeros(3)]], np.zeros(1), 'real three-element vectors'),
        ([['13C', '1H']], [_origin_bond([1.0, 0.0, 0.0])], np.array([1j]), 'rdc must be a vector with real elements'),
        ([['13C', '1H']], [_origin_bond([1.0, 0.0, 0.0])], np.zeros(2), 'same number of rows'),
    ],
    ids=['isotopes-not-list', 'same-isotope', 'xyz-not-list', 'xyz-short', 'rdc-complex', 'rows-differ'],
)
def test_what_the_grumble_refuses(isotopes, xyz, rdc, message):
    with pytest.raises(ValueError, match=message):
        rdc_fit(isotopes, xyz, rdc)
