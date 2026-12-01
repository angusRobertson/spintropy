"""Contract of `frac2cart`, whose `.m` builds its matrix from cosd and sind.

cosd(n*90) is exactly zero for odd n and sind(n*180) is exactly zero, which radians cannot give, so a right-angled
cell has lattice vectors along the axes to the bit. Every expected value below is what R2025b printed at 17 significant
figures, for `frac2cart` and for `cosd` and `sind` themselves.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from spintropy import frac2cart
from spintropy.kernel.conventions.transforms import frac2cart as module

# fmt: off
# angle, cosd(angle), sind(angle), as R2025b printed them
DEGREE_TABLE = [
    (0.0,               1.0,                  0.0),
    (15.0,              0.96592582628906831,  0.25881904510252074),
    (17.3,              0.95476079950279746,  0.29737487407778601),
    (89.9,              0.0017453283658982095, 0.99999847691328769),
    (109.47,           -0.33331324756823738,  0.94281614273171777),
    (1000090.0,         0.98480775301220802,  0.17364817766693033),
    (123456.789,        0.91905969089943473, -0.39411836364705899),
    (30.0,              0.8660254037844386,   0.5),
    (45.0,              0.70710678118654757,  0.70710678118654757),
    (60.0,              0.5,                  0.8660254037844386),
    (75.0,              0.25881904510252074,  0.96592582628906831),
    (90.0,              0.0,                  1.0),
    (120.0,            -0.5,                  0.8660254037844386),
    (135.0,            -0.70710678118654757,  0.70710678118654757),
    (150.0,            -0.8660254037844386,   0.5),
    (180.0,            -1.0,                  0.0),
    (270.0,             0.0,                 -1.0),
    (360.0,             1.0,                  0.0),
    (450.0,             0.0,                  1.0),
    (-90.0,             0.0,                 -1.0),
    (-30.0,             0.8660254037844386,  -0.5),
    (-45.0,             0.70710678118654757, -0.70710678118654757),
    (-630.0,            0.0,                  1.0),
]
# fmt: on


@pytest.mark.parametrize(('angle', 'cos_expected', 'sin_expected'), DEGREE_TABLE)
def test_the_degree_functions_match_matlab_to_the_bit(angle, cos_expected, sin_expected):
    cos_angle, sin_angle = module._cosd_sind(angle)

    assert cos_angle == cos_expected
    assert sin_angle == sin_expected


def test_a_non_finite_angle_gives_nan():
    """cos and sin of Inf are NaN in radians and in degrees, and no reduction can run."""

    assert all(np.isnan(module._cosd_sind(np.inf)))


def test_a_right_angled_cell_has_lattice_vectors_along_the_axes():
    """MATLAB: T=diag([2 3 4]) exactly, so nothing leaks off the axes."""

    XYZ, va, vb, vc = frac2cart(2, 3, 4, 90, 90, 90, np.array([[1.0, 1.0, 1.0]]))

    np.testing.assert_array_equal(va, [2.0, 0.0, 0.0])
    np.testing.assert_array_equal(vb, [0.0, 3.0, 0.0])
    np.testing.assert_array_equal(vc, [0.0, 0.0, 4.0])
    np.testing.assert_array_equal(XYZ, [[2.0, 3.0, 4.0]])


def test_a_monoclinic_cell_keeps_its_zero():
    """Only the angle of 90 degrees gives an exact zero, and it gives it to the bit."""

    _, va, vb, vc = frac2cart(5, 6, 7, 90, 100, 120, np.array([[0.1, 0.2, 0.3]]))

    # fmt: off
    np.testing.assert_array_equal(va, [5.0, 0.0, 0.0])
    np.testing.assert_array_equal(vb, [-3.0, 5.196152422706632, 0.0])
    np.testing.assert_allclose(vc, [-1.2155372436685123, -0.70179075484203135, 6.8578392329999271], rtol=4e-16, atol=0)
    # fmt: on


def test_a_triclinic_cell_matches_matlab():
    XYZ, va, vb, vc = frac2cart(5, 6, 7, 60, 70, 80, np.array([[0.1, 0.2, 0.3]]))

    # fmt: off
    np.testing.assert_allclose(va, [5.0, 0.0, 0.0], rtol=0, atol=0)
    np.testing.assert_allclose(vb, [1.041889066001582, 5.9088465180732479, 0.0], rtol=4e-16, atol=0)
    np.testing.assert_allclose(vc, [2.3941410032796808, 3.1318414871014664, 5.7844323624781921], rtol=4e-16, atol=0)
    np.testing.assert_allclose(XYZ, [[1.4266201141842205, 2.1213217497450896, 1.7353297087434576]], rtol=4e-16, atol=0)
    # fmt: on


def test_the_output_has_as_many_rows_as_the_input():
    XYZ, *_ = frac2cart(5, 6, 7, 90, 100, 120, np.array([[0.1, 0.2, 0.3], [1.0, 0.0, -2.0]]))

    # fmt: off
    np.testing.assert_allclose(XYZ, [[-0.46466117310055377, 0.82869325808871708, 2.0573517698999781],
                                     [7.4310744873370247, 1.4035815096840627, -13.715678465999854]],
                               rtol=1e-15, atol=0)
    # fmt: on


@pytest.mark.parametrize(
    ('gam', 'x_of_xyz', 'x_of_vb'),
    [(180, -1.0, -2.0), (0, 3.0, 2.0)],
    ids=['gam-180', 'gam-0'],
)
def test_a_cell_with_a_zero_sine_of_gamma_reads_as_matlab(gam, x_of_xyz, x_of_vb):
    """MATLAB divides by sind(gam)=0 and returns NaN for the 0/0 entries, with no error.

    frac2cart(1,2,3,90,90,180,[1 1 1]) on R2025b: XYZ=[-1 NaN NaN], vb=[-2 0 0], vc=[0 NaN NaN].
    With gam=0: XYZ=[3 NaN NaN], vb=[2 0 0], vc=[0 NaN NaN].
    """

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        XYZ, _, vb, vc = frac2cart(1, 2, 3, 90, 90, gam, np.array([[1.0, 1.0, 1.0]]))

    assert XYZ[0, 0] == x_of_xyz
    assert np.all(np.isnan(XYZ[0, 1:]))
    np.testing.assert_array_equal(vb, [x_of_vb, 0.0, 0.0])
    assert vc[0] == 0.0
    assert np.all(np.isnan(vc[1:]))


@pytest.mark.parametrize(
    ('angle', 'one_over_cos', 'one_over_sin'),
    [
        (0, 1.0, np.inf),
        (90, np.inf, 1.0),
        (180, -1.0, np.inf),
        (270, np.inf, -1.0),
        (360, 1.0, np.inf),
        (-90, np.inf, -1.0),
        (-180, -1.0, -np.inf),
        (-270, np.inf, 1.0),
        (-360, 1.0, -np.inf),
    ],
)
def test_the_sign_of_a_zero_matches_matlab(angle, one_over_cos, one_over_sin):
    """1/cosd and 1/sind as R2025b printed them: a zero cosine is positive, and a zero sine has the angle's sign."""

    cos_angle, sin_angle = module._cosd_sind(angle)

    with np.errstate(divide='ignore'):
        assert 1.0 / cos_angle == one_over_cos
        assert 1.0 / sin_angle == one_over_sin


@pytest.mark.parametrize(('gam', 'infinity'), [(180, np.inf), (-180, -np.inf)], ids=['gam-180', 'gam-minus-180'])
def test_a_zero_sine_of_gamma_divides_into_an_infinity_of_matlabs_sign(gam, infinity):
    """R2025b: frac2cart(1,2,3,60,70,180,[1 1 1]) has vc(1:2)=[1.0260604299770062;Inf], and -Inf with gam=-180."""

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        XYZ, _, _, vc = frac2cart(1, 2, 3, 60, 70, gam, np.array([[1.0, 1.0, 1.0]]))

    np.testing.assert_allclose(vc[0], 1.0260604299770062, rtol=1e-15, atol=0)
    assert vc[1] == infinity
    np.testing.assert_allclose(XYZ[0, 0], 0.026060429977006194, rtol=1e-14, atol=0)
    assert XYZ[0, 1] == infinity


@pytest.mark.parametrize(
    ('bet', 'gam'),
    [(90, 90), (100, 90), (73.5, 90)],
    ids=['orthorhombic', 'monoclinic', 'monoclinic-other'],
)
def test_right_angles_give_lattice_vectors_exactly_orthogonal(bet, gam):
    """Identity, whatever MATLAB's cosd does elsewhere: alpha and gamma of 90 degrees make vb normal to va and vc."""

    _, va, vb, vc = frac2cart(2.5, 3.5, 4.5, 90, bet, gam, np.array([[1.0, 1.0, 1.0]]))

    assert va @ vb == 0.0
    assert vb @ vc == 0.0


# fmt: off
# Angles of no special form, with cosd and sind as R2025b printed them
FURTHER_DEGREE_TABLE = [
    (7.5,                0.99144486137381038,   0.13052619222005157),
    (37.5,               0.79335334029123517,   0.60876142900872066),
    (52.5,               0.60876142900872066,   0.79335334029123517),
    (-135.5,            -0.71325044915418156,  -0.7009092642998509),
    (33000045.25,        0.26303121445797478,  -0.96478732382881305),
    (44.999999000000003, 0.70710679352788885,   0.70710676884520596),
    (89.5,               0.0087265354983739347, 0.99996192306417131),
    (271.30000000000001, 0.022687333572781555, -0.99974260932269832),
    (405.25,             0.70401472445596835,   0.71018537562328532),
]
# fmt: on


@pytest.mark.parametrize(('angle', 'cos_expected', 'sin_expected'), FURTHER_DEGREE_TABLE)
def test_the_degree_functions_at_angles_of_no_special_form(angle, cos_expected, sin_expected):
    """Within an ulp of what MATLAB returned, and not exact: 405.25 differs in the last bit."""

    cos_angle, sin_angle = module._cosd_sind(angle)

    assert abs(cos_angle - cos_expected) <= np.spacing(abs(cos_expected))
    assert abs(sin_angle - sin_expected) <= np.spacing(abs(sin_expected))


@pytest.mark.parametrize(
    ('arguments', 'message'),
    [
        ((0, 3, 4, 90, 90, 90, np.zeros((1, 3))), 'a, b, c must be positive real numbers.'),
        ((2, 3, 4, '90', 90, 90, np.zeros((1, 3))), 'alp, bet, gam must be real scalars.'),
        ((2, 3, 4, 90, 90, 90, np.zeros((1, 2))), 'ABC must be an Nx3 array of real numbers.'),
    ],
    ids=['a-not-positive', 'angle-not-a-number', 'abc-not-nx3'],
)
def test_what_the_grumble_refuses(arguments, message):
    with pytest.raises(ValueError, match=message):
        frac2cart(*arguments)


@pytest.mark.parametrize(
    ('slot', 'bad', 'message'),
    [
        (0, True, 'a, b, c must be positive real numbers.'),
        (1, True, 'a, b, c must be positive real numbers.'),
        (2, True, 'a, b, c must be positive real numbers.'),
        (3, True, 'alp, bet, gam must be real scalars.'),
        (4, True, 'alp, bet, gam must be real scalars.'),
        (5, True, 'alp, bet, gam must be real scalars.'),
        (6, np.zeros((1, 3), dtype=bool), 'ABC must be an Nx3 array of real numbers.'),
    ],
)
def test_a_logical_is_refused_with_the_message_of_the_m(slot, bad, message):
    arguments = [1.0, 1.0, 1.0, 90.0, 90.0, 90.0, np.zeros((1, 3))]
    arguments[slot] = bad
    with pytest.raises(ValueError, match=message):
        frac2cart(*arguments)


def test_an_integer_gives_what_the_same_double_gives():
    with_integers = frac2cart(1, 1, 1, 90, 90, 90, np.zeros((1, 3), dtype=int))
    with_doubles = frac2cart(1.0, 1.0, 1.0, 90.0, 90.0, 90.0, np.zeros((1, 3)))
    assert all(np.array_equal(left, right) for left, right in zip(with_integers, with_doubles))
