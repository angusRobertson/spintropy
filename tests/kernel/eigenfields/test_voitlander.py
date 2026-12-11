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
in Spinach at `27dcefef` with the upstream fix (#657) that keeps unmatched transitions:
a real triangle whose x corner resonates outside the field window, with and
without the adaptive recursion, and three triangles with hand-made corners.
One more checks that a recursing call leaves the parameters it was given as
they were: voitlander.m sets each midpoint's orientation in a copy of its own,
`parameters12=parameters`.

The last section is what the recursion hands the pool. voitlander.m submits
each of the four subdivision triangles as a task of its own, with the spin
system, the parameters and the five operators. The tests check that each loop
item is one subdivision triangle, three eigensets, that the broadcast is the
seven arguments and holds no triangle, that its pickled size does not depend
on how many transitions the corners carry, and that the answer is the four
recursive calls added in order.
"""

from __future__ import annotations

import importlib
import operator as python_operator
import pickle

import numpy as np
import pytest

from spintropy import (
    assume,
    basis,
    create,
    eigenfields,
    hamiltonian,
    orientation,
    sphtarea,
    sphtrsubd,
    state,
    voitlander,
)
from spintropy.kernel.eigenfields.voitlander import _trint

# The module, whose parfor name the last section replaces with a recorder
VOITLANDER_MODULE = importlib.import_module('spintropy.kernel.eigenfields.voitlander')

# The positive octant of the unit sphere, and its area
R1 = np.array([1.0, 0.0, 0.0])
R2 = np.array([0.0, 1.0, 0.0])
R3 = np.array([0.0, 0.0, 1.0])
OCTANT_AREA = np.pi / 2

# The field axis every _trint test integrates on, Tesla
B_AXIS = np.linspace(0.32, 0.37, 51)

# The spectrum MATLAB's voitlander.m returns for the anisotropic triangle below
# fmt: off
MATLAB_SPECTRUM = np.array([1.3165391645921183, 1.4842002397782961, 1.5572252442647299, 1.1678515540081988,
                            -1.2811169316095683, -10.092706901050365, 3.2297450180728284, 36.30515418832001,
                            77.142051843868089, 99.906214506866817, 64.976461075186862, 58.379079347698308,
                            73.470681714743094, 37.143514871635809, 16.545216311797166, 9.1396210361452646,
                            5.824471366438484, 4.0570879375702704])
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
MATLAB_SEVERAL_UNMATCHED = np.array([1.1357232155752079, 1.4422577980644213, 2.1046194369759945, 4.1112320414297203,
                                     0.34426749615467617, -19.640790213062996, 6.0919361293823142, 23.606964732304021,
                                     59.003339126659831, 83.928824769868783, 44.611541134183817, 52.537770899792029,
                                     90.487878871249947, 45.555934055312207, 18.863973123127458, 9.7924843648370228,
                                     5.9614607169445888, 4.0158548796449844])
MATLAB_POOR_EMPTY_CORNER = np.array([1.2243156383710019, 1.3869972937402153, 1.4841014722558405, 1.242326052870002,
                                     -0.47879303652144029, -6.4315577872524345, -8.6671139179172432, 27.382160512389259,
                                     75.178502078381314, 100.96476671260579, 66.494116799446672, 60.160750697460372,
                                     76.609647597664889, 38.461490565066036, 16.846075108850251, 9.1786735060183453,
                                     5.7923572272352155, 4.006653142849137])
MATLAB_POOR_UNEQUAL_COUNTS = np.array([1.874009501047172, 2.367911359991091, 3.3019647019126701, 5.7278549325198638,
                                       2.6621807780933202, -16.113479208596868, 10.844691515774903, 27.65552981088619,
                                       58.309159873806685, 83.892819982126767, 57.868269859549706, 58.322007728158646,
                                       78.816882792339314, 42.228866179968506, 21.813787005307308, 12.034600687018907,
                                       7.3434182185182211, 5.0198052686782111])
MATLAB_RECURSED = np.array([2.0534453278541847, 2.6341564461518852, 3.5391787719929373, 5.1041735326639586,
                            8.289419486294026, 16.201764982453305, 29.955005976707092, 38.722482179012886,
                            44.385864259707716, 49.924577144393197, 56.304109127597144, 64.004879875209483,
                            69.563530134570328, 61.491415211771162, 48.236011941992786, 29.401753943685296,
                            13.975194468535943, 7.8240714874018673])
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


def test_a_recursing_call_leaves_the_parameters_it_was_given_as_they_were():
    """voitlander.m: parameters12=parameters, and the same for 23 and 31, so the caller's parameters are not written."""

    # A tolerance at which the octant recurses, and two of its four children after it
    spin_system, parameters, Ic, Iz, Qc, Qz, Hmw = _anisotropic_electron(20)
    triangle = _real_corners(spin_system, parameters, Ic, Iz, Qc, Qz, Hmw)
    given = dict(parameters)
    b_axis_given = parameters['b_axis'].copy()
    spec = voitlander(spin_system, parameters, triangle, Ic, Iz, Qc, Qz, Hmw)
    assert np.any(spec != 0)

    # The same keys in the same order, each holding the object it held, and no orientation among them
    assert list(parameters) == list(given)
    assert all(parameters[key] is given[key] for key in given)
    assert 'orientation' not in parameters
    assert np.array_equal(parameters['b_axis'], b_axis_given)


# --------------------------------------------------------------------------
# voitlander.m submits each subdivision triangle as its own task: a worker is sent one, never all four
# --------------------------------------------------------------------------

# The seven keys of an eigenset
EIGENSET_KEYS = ('xyz', 'tf', 'tm', 'tw', 'pd', 'ti', 'tj')


def _parfor_recorder(monkeypatch, stand_in=None):
    """Record the body, the items, the broadcast and the options of every parfor() call voitlander() makes.

    Each call is forwarded to the real loop, or answered with stand_in when one is given.
    """

    real_parfor = VOITLANDER_MODULE.parfor
    calls = []

    def recorder(body, items, broadcast=(), **options):
        items = list(items)
        calls.append({'body': body, 'items': items, 'broadcast': broadcast, 'options': options})
        if stand_in is not None:
            return stand_in
        return real_parfor(body, items, broadcast, **options)

    monkeypatch.setattr(VOITLANDER_MODULE, 'parfor', recorder)
    return calls


def _holds_an_eigenset(thing):
    """Whether a dictionary with a transition field list sits anywhere inside nested lists, tuples and dictionaries."""
    if isinstance(thing, dict):
        return 'tf' in thing or any(_holds_an_eigenset(member) for member in thing.values())
    if isinstance(thing, (list, tuple)):
        return any(_holds_an_eigenset(member) for member in thing)
    return False


def _eigenset_at(xyz, spin_system, parameters, Ic, Iz, Qc, Qz, Hmw):
    """The eigenset at a point of the unit sphere, by its colatitude and azimuth."""
    euler_angles = [0.0, np.arccos(xyz[2]), np.arctan2(xyz[1], xyz[0])]
    Hz = Iz + orientation(Qz, euler_angles)
    Hc = Ic + orientation(Qc, euler_angles)
    return eigenfields(spin_system, dict(parameters, orientation=euler_angles), Hz, Hc, Hmw)


def test_each_subdivision_triangle_is_an_item_and_the_broadcast_holds_none(monkeypatch):
    """The four items are triangles a, b, c and d, three eigensets each; the broadcast is the seven arguments."""

    # A tolerance at which the octant recurses, and two of its four children after it
    spin_system, parameters, Ic, Iz, Qc, Qz, Hmw = _anisotropic_electron(20)
    triangle = _real_corners(spin_system, parameters, Ic, Iz, Qc, Qz, Hmw)
    calls = _parfor_recorder(monkeypatch)
    voitlander(spin_system, parameters, triangle, Ic, Iz, Qc, Qz, Hmw)

    # Every call hands the pool four triangles and a broadcast with no triangle in it
    assert len(calls) >= 1
    for call in calls:
        assert call['body'] is VOITLANDER_MODULE._voitlander_algorithm
        assert call['options'] == {'reduction': python_operator.add}
        assert len(call['items']) == 4
        for item in call['items']:
            assert isinstance(item, list) and len(item) == 3
            assert all(isinstance(corner, dict) and set(corner) == set(EIGENSET_KEYS) for corner in item)
        assert len(call['broadcast']) == 7
        assert not _holds_an_eigenset(call['broadcast'][1:])

    # At the top level the broadcast is the caller's own seven arguments, in the integrator's order
    top = calls[0]
    for element, argument in zip(top['broadcast'], (spin_system, parameters, Ic, Iz, Qc, Qz, Hmw), strict=True):
        assert element is argument

    # Triangle d is the three edge midpoints, where sphtrsubd() puts them
    triangle_a, triangle_b, triangle_c, triangle_d = top['items']
    middle_12, middle_23, middle_31 = triangle_d
    for middle, point in zip(triangle_d, sphtrsubd(R1, R2, R3), strict=True):
        assert np.array_equal(middle['xyz'], np.ravel(point))

    # Triangles a, b and c each keep one corner of the parent and take the two midpoints beside it
    assert triangle_a[1] is middle_12 and triangle_a[2] is middle_31
    assert triangle_b[0] is middle_12 and triangle_b[2] is middle_23
    assert triangle_c[0] is middle_31 and triangle_c[1] is middle_23
    for kept, corner in zip((triangle_a[0], triangle_b[1], triangle_c[2]), triangle, strict=True):
        for key in EIGENSET_KEYS:
            assert np.array_equal(kept[key], corner[key])

    # A midpoint carries the transitions eigenfields() finds at that orientation
    for middle in triangle_d:
        reference = _eigenset_at(middle['xyz'], spin_system, parameters, Ic, Iz, Qc, Qz, Hmw)
        assert middle['tf'].size == reference['tf'].size
        for key in ('tf', 'tm', 'tw', 'pd', 'tj'):
            np.testing.assert_allclose(middle[key], reference[key], rtol=1e-9, atol=0.0)
        assert np.array_equal(middle['ti'], reference['ti'])

    # The midpoint of the x and y corners resonates outside the window, the other two inside it
    assert [middle['tf'].size for middle in triangle_d] == [0, 1, 1]


def _many_roots_vertex(xyz, nroots):
    """A hand-made corner with nroots transitions, each of a level pair of its own."""
    fields = np.linspace(0.3320, 0.3360, nroots)
    identities = [[2 * root, 2 * root + 1, 1] for root in range(nroots)]
    return _vertex(xyz, fields, [0.25] * nroots, [1.0] * nroots, [1.0] * nroots, [1e-3] * nroots, identities)


def test_what_every_worker_is_sent_does_not_grow_with_the_corners(monkeypatch):
    """Pickled apart from the spin system, the broadcast is as long for corners of 64 transitions as for corners of 2.

    The loop is answered by a zero spectrum here, so that the recursion stops at its first level: what is read is
    what the call hands the pool.
    """

    # The same electron and a tolerance that any difference between the two integrals exceeds
    broadcast_bytes = {}
    item_bytes = {}
    for nroots in (2, 64):
        spin_system, parameters, Ic, Iz, Qc, Qz, Hmw = _anisotropic_electron(1e-300)
        triangle = [_many_roots_vertex(xyz, nroots) for xyz in (R1, R2, R3)]
        zero_spectrum = np.zeros(np.shape(parameters['b_axis']), dtype=complex)
        with monkeypatch.context() as patcher:
            calls = _parfor_recorder(patcher, stand_in=zero_spectrum)
            voitlander(spin_system, parameters, triangle, Ic, Iz, Qc, Qz, Hmw)
        assert len(calls) == 1 and len(calls[0]['items']) == 4
        apart_from_the_spin_system = [element for element in calls[0]['broadcast'] if element is not spin_system]
        assert len(apart_from_the_spin_system) == len(calls[0]['broadcast']) - 1
        broadcast_bytes[nroots] = len(pickle.dumps(apart_from_the_spin_system))
        item_bytes[nroots] = [len(pickle.dumps(item)) for item in calls[0]['items']]

    # The broadcast does not see the corners; the items that hold a corner of the parent do
    assert broadcast_bytes[2] == broadcast_bytes[64]
    for small, large in zip(item_bytes[2][:3], item_bytes[64][:3], strict=True):
        assert large > small + 62 * 5 * 8


def test_the_recursion_is_the_four_subdivision_integrals_added_in_order(monkeypatch):
    """voitlander.m: spec=fetchOutputs(spec_a)+fetchOutputs(spec_b)+fetchOutputs(spec_c)+fetchOutputs(spec_d)."""

    # A tolerance at which the octant recurses once and none of its children does
    spin_system, parameters, Ic, Iz, Qc, Qz, Hmw = _anisotropic_electron(50)
    triangle = _real_corners(spin_system, parameters, Ic, Iz, Qc, Qz, Hmw)
    calls = _parfor_recorder(monkeypatch)
    spec = voitlander(spin_system, parameters, triangle, Ic, Iz, Qc, Qz, Hmw)
    assert len(calls) == 1
    items, broadcast = calls[0]['items'], calls[0]['broadcast']

    # The body on one item is the integrator on that triangle
    parts = [voitlander(spin_system, parameters, item, Ic, Iz, Qc, Qz, Hmw) for item in items]
    assert len(calls) == 1
    for item, part in zip(items, parts, strict=True):
        assert np.array_equal(VOITLANDER_MODULE._voitlander_algorithm(item, *broadcast), part)

    # A child that does not recurse returns its Simpson-Richardson value, from the single-triangle integrals
    first = items[0]
    middles = [
        dict(_eigenset_at(np.ravel(point), spin_system, parameters, Ic, Iz, Qc, Qz, Hmw), xyz=np.ravel(point))
        for point in sphtrsubd(first[0]['xyz'], first[1]['xyz'], first[2]['xyz'])
    ]
    subdivided = (
        _trint(parameters, [first[0], middles[0], middles[2]])
        + _trint(parameters, [middles[0], first[1], middles[1]])
        + _trint(parameters, [middles[2], middles[1], first[2]])
        + _trint(parameters, middles)
    )
    np.testing.assert_allclose(parts[0], (4 * subdivided - _trint(parameters, first)) / 3, rtol=1e-9, atol=1e-9)

    # The four are added left to right: the same operands in the same order give the same bits
    assert np.any(spec != 0)
    assert np.array_equal(spec, ((parts[0] + parts[1]) + parts[2]) + parts[3])
