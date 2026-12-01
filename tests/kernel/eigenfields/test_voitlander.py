"""Tests for kernel/eigenfields/voitlander.py: transitions that root matching leaves unmatched.

`_trint` integrates one spherical triangle. A transition matched across all
three corners is integrated by the triangular Lorentzian convolution, as
`S * lorentzcon([f1 f2 f3], mean(weights), mean(widths), b_axis)`. A transition
that is present at a corner but matched at no other corner is integrated by
vertex quadrature over its third of the area: `(S/3) * lorentzcon([f f f],
weight, width, b_axis)`, its weight being `tm*tj*pd`, and only when that weight
is finite. A triangle is skipped only when none of its corners has a transition.

The `_trint` tests use the positive-octant triangle, whose area is pi/2, and
coincident fields wherever a convolution is taken, where `lorentzcon` is the
Lorentzian `ampl/(pi*g)/(1+((x-f)/g)^2)` with `g` the half width; so every
reference is closed-form.

The last tests run the whole of `voitlander` on an anisotropic electron and
compare with the spectra MATLAB's `voitlander.m` returns for the same triangles
in Spinach 2.13 with the upstream fix (#657) that keeps unmatched transitions:
a real triangle whose x corner resonates outside the field window, with and
without the adaptive recursion, and three triangles with hand-made corners.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import assume, basis, create, eigenfields, hamiltonian, orientation, sphtarea, state, voitlander
from spintropy.kernel.eigenfields.voitlander import _trint

# The positive octant of the unit sphere, and its area
R1 = np.array([1.0, 0.0, 0.0])
R2 = np.array([0.0, 1.0, 0.0])
R3 = np.array([0.0, 0.0, 1.0])
OCTANT_AREA = np.pi / 2

# The field axis every _trint test integrates on, Tesla
B_AXIS = np.linspace(0.32, 0.37, 51)

# The spectrum MATLAB's voitlander.m returns for the anisotropic triangle below
# fmt: off
MATLAB_SPECTRUM = np.array([1.316539325589835, 1.4842003755304425, 1.5572252031063727, 1.167850711753551,
                            -1.2811213317377461, -10.092715329930064, 3.2297750873238016, 36.305184321598652,
                            77.142097637075366, 99.906188133898141, 64.97644012387066, 58.379089555409699,
                            73.470672224244382, 37.143484191362411, 16.54520588300603, 9.1396167867753189,
                            5.8244692460062275, 4.0570867241741446])
# fmt: on


def _vertex(xyz, fields, moments, jacobians, pop_diffs, widths, identities):
    """One corner's eigenset, in the layout eigenfields returns."""
    return {
        'xyz': xyz,
        'tf': np.array(fields, dtype=float),
        'tm': np.array(moments, dtype=float),
        'tj': np.array(jacobians, dtype=float),
        'pd': np.array(pop_diffs, dtype=float),
        'tw': np.array(widths, dtype=float),
        'ti': np.array(identities, dtype=int).reshape(-1, 3),
    }


def _empty_vertex(xyz):
    """A corner with no transition in the window."""
    return _vertex(xyz, [], [], [], [], [], [])


def _lorentzian(centre, amplitude, fwhm):
    """lorentzcon's single-offset branch, written out."""
    half_width = fwhm / 2
    return (amplitude / (np.pi * half_width)) / (1 + ((B_AXIS - centre) / half_width) ** 2)


def test_the_octant_area_is_pi_over_two():
    """Guard the closed-form references below: they take the octant's area as pi/2."""
    assert sphtarea(R1, R2, R3) == pytest.approx(OCTANT_AREA, rel=1e-14)


def test_a_corner_without_transitions_keeps_the_other_two_thirds():
    """One empty corner: each of the other two corners contributes its third of the area."""
    triangle = [
        _empty_vertex(R1),
        _vertex(R2, [0.34], [0.25], [1.0], [1.0], [0.002], [[0, 1, 1]]),
        _vertex(R3, [0.34], [0.25], [1.0], [1.0], [0.002], [[0, 1, 1]]),
    ]
    spec = _trint({'b_axis': B_AXIS}, triangle)
    reference = 2 * (OCTANT_AREA / 3) * _lorentzian(0.34, 0.25, 0.002)
    np.testing.assert_allclose(spec, reference, rtol=1e-12, atol=0.0)


def test_an_identity_poor_corner_without_transitions_keeps_the_other_two_thirds():
    """One-column identities, as Liouville space gives: root matching gets an empty list and matches nothing."""
    triangle = [
        _empty_vertex(R1),
        _vertex(R2, [0.34], [0.25], [1.0], [1.0], [0.002], [[0, 1, 1]]),
        _vertex(R3, [0.34], [0.25], [1.0], [1.0], [0.002], [[0, 1, 1]]),
    ]
    for vertex in triangle:
        vertex['ti'] = np.arange(vertex['tf'].size).reshape(-1, 1)
    spec = _trint({'b_axis': B_AXIS}, triangle)
    reference = 2 * (OCTANT_AREA / 3) * _lorentzian(0.34, 0.25, 0.002)
    np.testing.assert_allclose(spec, reference, rtol=1e-12, atol=0.0)


def test_level_pairs_present_at_one_corner_each_keep_their_full_weight():
    """Four level pairs, none at all three corners: four vertex quadratures and no convolution."""
    triangle = [
        _vertex(R1, [0.33], [0.25], [1.0], [1.0], [0.002], [[0, 1, 1]]),
        _vertex(R2, [0.34, 0.355], [0.5, 0.3], [0.9, 1.2], [0.8, 0.6], [0.003, 0.0025], [[2, 3, 1], [6, 7, 1]]),
        _vertex(R3, [0.35], [0.1], [1.1], [-0.7], [0.004], [[4, 5, 1]]),
    ]
    spec = _trint({'b_axis': B_AXIS}, triangle)
    reference = (OCTANT_AREA / 3) * (
        _lorentzian(0.33, 0.25 * 1.0 * 1.0, 0.002)
        + _lorentzian(0.34, 0.5 * 0.9 * 0.8, 0.003)
        + _lorentzian(0.355, 0.3 * 1.2 * 0.6, 0.0025)
        + _lorentzian(0.35, 0.1 * 1.1 * -0.7, 0.004)
    )
    np.testing.assert_allclose(spec, reference, rtol=1e-12, atol=1e-10)


def test_a_second_root_at_one_corner_is_added_beside_the_matched_sheet():
    """The matched root is convolved over the whole area, the unmatched one quadratured over a third."""
    triangle = [
        _vertex(R1, [0.34], [0.25], [1.0], [1.0], [0.002], [[0, 1, 1]]),
        _vertex(R2, [0.34, 0.36], [0.25, 0.5], [1.0, 2.0], [1.0, 0.5], [0.002, 0.003], [[0, 1, 1], [0, 1, 2]]),
        _vertex(R3, [0.34], [0.25], [1.0], [1.0], [0.002], [[0, 1, 1]]),
    ]
    spec = _trint({'b_axis': B_AXIS}, triangle)
    reference = OCTANT_AREA * _lorentzian(0.34, 0.25, 0.002) + (OCTANT_AREA / 3) * _lorentzian(0.36, 0.5, 0.003)
    np.testing.assert_allclose(spec, reference, rtol=1e-12, atol=0.0)


def test_an_unmatched_root_with_a_non_finite_weight_is_dropped():
    """An infinite field-sweep Jacobian makes the weight non-finite, and that root adds nothing."""
    triangle = [
        _vertex(R1, [0.34], [0.25], [1.0], [1.0], [0.002], [[0, 1, 1]]),
        _vertex(R2, [0.34, 0.36], [0.25, 0.5], [1.0, np.inf], [1.0, 0.5], [0.002, 0.003], [[0, 1, 1], [0, 1, 2]]),
        _vertex(R3, [0.34], [0.25], [1.0], [1.0], [0.002], [[0, 1, 1]]),
    ]
    spec = _trint({'b_axis': B_AXIS}, triangle)
    reference = OCTANT_AREA * _lorentzian(0.34, 0.25, 0.002)
    np.testing.assert_allclose(spec, reference, rtol=1e-12, atol=0.0)


def test_a_triangle_without_any_transition_is_zero():
    """Only when all three corners are empty is the triangle skipped."""
    spec = _trint({'b_axis': B_AXIS}, [_empty_vertex(R1), _empty_vertex(R2), _empty_vertex(R3)])
    assert spec.shape == B_AXIS.shape
    assert np.iscomplexobj(spec)
    assert not np.any(spec)


def _anisotropic_electron(int_tol):
    """The anisotropic electron that every comparison with voitlander.m runs on, and its Hamiltonians."""
    sys_spec = {'magnet': 1, 'isotopes': ['E'], 'output': 'hush'}
    inter_spec = {'zeeman': {'matrix': [np.diag([2.00, 2.02, 2.04])]}}
    spin_system = basis(create(sys_spec, inter_spec), {'formalism': 'zeeman-hilb', 'approximation': 'none'})
    parameters = {
        'mw_freq': 9.5e9,
        'fwhm': 1e-3,
        'window': [0.3310, 0.3375],
        'tm_tol': 0,
        'rspt_order': np.inf,
        'int_tol': int_tol,
        'pp_tol': 1e-5,
        'rho0': -state(spin_system, 'Lz', 'E'),
        'b_axis': np.linspace(0.3300, 0.3385, 18),
    }
    Ic, Qc = hamiltonian(assume(spin_system, 'labframe', 'couplings'), compute_aniso=True)
    Iz, Qz = hamiltonian(assume(spin_system, 'labframe', 'zeeman'), compute_aniso=True)
    Ic = (Ic + Ic.conj().T) / 2
    Iz = (Iz + Iz.conj().T) / 2
    Hmw = (state(spin_system, 'L+', 'E') + state(spin_system, 'L-', 'E')) / 2
    return spin_system, parameters, Ic, Iz, Qc, Qz, Hmw


def _real_corners(spin_system, parameters, Ic, Iz, Qc, Qz, Hmw):
    """The octant's three corners, each with the eigenset eigenfields finds there."""
    triangle = []
    for xyz, euler_angles in ((R1, [0, np.pi / 2, 0]), (R2, [0, np.pi / 2, np.pi / 2]), (R3, [0, 0, 0])):
        Hz = Iz + orientation(Qz, euler_angles)
        Hc = Ic + orientation(Qc, euler_angles)
        vertex = eigenfields(spin_system, dict(parameters, orientation=euler_angles), Hz, Hc, Hmw)
        vertex['xyz'] = xyz
        triangle.append(vertex)
    return triangle


def _column_vertex(xyz, fields, moments, jacobians, pop_diffs, widths):
    """One corner with one-column identities, the layout Liouville space gives."""
    vertex = _vertex(xyz, fields, moments, jacobians, pop_diffs, widths, [])
    vertex['ti'] = np.arange(vertex['tf'].size).reshape(-1, 1)
    return vertex


# Several unmatched roots per corner: a shared root, a second root of that level
# pair, level pairs seen at one corner only, and an infinite and a NaN weight
SEVERAL_UNMATCHED = [
    _vertex(R1, [0.3320, 0.3350], [0.25, 0.5], [1, 1.1], [1, 0.9], [1e-3, 2e-3], [[100, 101, 1], [102, 103, 1]]),
    _vertex(
        R2,
        [0.3325, 0.3330, 0.3355, 0.3370, 0.3372],
        [0.25, 0.4, 0.3, 0.5, 0],
        [1, 0.8, 1.2, np.inf, np.inf],
        [1, 0.7, 0.6, 1, 1],
        [1e-3, 1.5e-3, 2.5e-3, 1e-3, 1e-3],
        [[100, 101, 1], [100, 101, 2], [104, 105, 1], [106, 107, 1], [108, 109, 1]],
    ),
    _vertex(R3, [0.3330, 0.3345], [0.25, 0.1], [1, 1.1], [1, -0.7], [1e-3, 3e-3], [[100, 101, 1], [110, 111, 1]]),
]

# One-column identities and an empty corner: root matching gets an empty list
POOR_EMPTY_CORNER = [
    _column_vertex(R1, [], [], [], [], []),
    _column_vertex(R2, [0.3325, 0.3355], [0.25, 0.3], [1, 1.2], [1, 0.6], [1e-3, 2.5e-3]),
    _column_vertex(R3, [0.3330], [0.25], [1], [1], [1e-3]),
]

# One-column identities and unequal root counts: root matching leaves roots unpaired
POOR_UNEQUAL_COUNTS = [
    _column_vertex(R1, [0.3320], [0.25], [1], [1], [1e-3]),
    _column_vertex(R2, [0.3325, 0.3355, 0.3370], [0.25, 0.3, 0.5], [1, 1.2, 0.9], [1, 0.6, -0.5], [1e-3, 2.5e-3, 1e-3]),
    _column_vertex(R3, [0.3330, 0.3345], [0.25, 0.1], [1, 1.1], [1, -0.7], [1e-3, 3e-3]),
]

# The spectra MATLAB's voitlander.m returns for the three triangles above
# fmt: off
MATLAB_SEVERAL_UNMATCHED = np.array([1.1357235348970416, 1.4422582428239441, 2.1046200841593126, 4.1112330386190195,
                                     0.3442691565876525, -19.640787127767567, 6.0919428618141751, 23.606983118309529,
                                     59.003390124205247, 83.928791441521255, 44.611525239659358, 52.537801046023198,
                                     90.487875223058879, 45.555892911186753, 18.863959542722178, 9.7924790442684753,
                                     5.961458149467366, 4.0158534489064825])
MATLAB_POOR_EMPTY_CORNER = np.array([1.2243159858188772, 1.3869977822491428, 1.4841021919262747, 1.2423271809943348,
                                     -0.47879110829052252, -6.4315540454440354, -8.6671053201538033, 27.382181686547359,
                                     75.178548330147635, 100.96474403291536, 66.494099220595913, 60.160763985361086,
                                     76.609638782180085, 38.461458327159825, 16.846064218740192, 9.1786691047368105,
                                     5.7923550454754897, 4.0066519003879417])
MATLAB_POOR_UNEQUAL_COUNTS = np.array([1.8740098111219765, 2.3679117895110355, 3.3019653221409975, 5.7278558777203612,
                                       2.6621823267298623, -16.113476400062524, 10.844697423135168, 27.655545121695098,
                                       58.30920045290005, 83.892799455367097, 57.868258075156973, 58.322026208033442,
                                       78.816876672573287, 42.22883432595102, 21.813776094210784, 12.034596238955411,
                                       7.3434160030684312, 5.0198040043426779])
MATLAB_RECURSED = np.array([2.0534457582612538, 2.6341570895297206, 3.539179815705269, 5.1041754504751706,
                            8.2894237601355361, 16.201775907493733, 29.955016900131806, 38.722488038245778,
                            44.385869165732956, 49.924582530491278, 56.304115573688733, 64.004887440451284,
                            69.563529564203435, 61.491404085949256, 48.235998460514949, 29.401734775238825,
                            13.975185779231765, 7.8240679639279245])
# fmt: on


def test_a_triangle_cut_by_the_window_edge_matches_matlab():
    """An anisotropic electron whose x corner resonates outside the window, against voitlander.m."""
    spin_system, parameters, Ic, Iz, Qc, Qz, Hmw = _anisotropic_electron(1e9)
    triangle = _real_corners(spin_system, parameters, Ic, Iz, Qc, Qz, Hmw)
    assert [vertex['tf'].size for vertex in triangle] == [0, 1, 1]
    spec = voitlander(spin_system, parameters, triangle, Ic, Iz, Qc, Qz, Hmw)
    assert np.all(np.imag(spec) == 0)
    assert np.max(np.abs(np.real(spec) - MATLAB_SPECTRUM)) <= 1e-10 * np.max(np.abs(MATLAB_SPECTRUM))


@pytest.mark.parametrize(
    ('triangle', 'reference'),
    [
        (SEVERAL_UNMATCHED, MATLAB_SEVERAL_UNMATCHED),
        (POOR_EMPTY_CORNER, MATLAB_POOR_EMPTY_CORNER),
        (POOR_UNEQUAL_COUNTS, MATLAB_POOR_UNEQUAL_COUNTS),
    ],
    ids=['several_unmatched', 'poor_empty_corner', 'poor_unequal_counts'],
)
def test_hand_made_corners_match_matlab(triangle, reference):
    """Corners written by hand, against voitlander.m; the midpoint eigensets come from the Hamiltonians on each side."""
    spin_system, parameters, Ic, Iz, Qc, Qz, Hmw = _anisotropic_electron(1e9)
    spec = voitlander(spin_system, parameters, triangle, Ic, Iz, Qc, Qz, Hmw)
    assert np.all(np.imag(spec) == 0)
    assert np.max(np.abs(np.real(spec) - reference)) <= 1e-10 * np.max(np.abs(reference))


def test_the_adaptive_recursion_matches_matlab():
    """The same electron with a tolerance that recurses, so that children with empty corners are integrated too."""
    spin_system, parameters, Ic, Iz, Qc, Qz, Hmw = _anisotropic_electron(2)
    triangle = _real_corners(spin_system, parameters, Ic, Iz, Qc, Qz, Hmw)
    spec = voitlander(spin_system, parameters, triangle, Ic, Iz, Qc, Qz, Hmw)
    assert np.all(np.abs(np.imag(spec)) == 0)
    assert np.max(np.abs(np.real(spec) - MATLAB_RECURSED)) <= 1e-8 * np.max(np.abs(MATLAB_RECURSED))
