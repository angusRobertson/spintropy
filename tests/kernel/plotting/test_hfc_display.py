"""Ellipsoid eigensystem tests for src/spintropy/kernel/plotting/hfc_display.py.

hfc_display.m diagonalises each tensor with

    [eigvecs,eigvals]=eig(hfc,'vector');

and refuses to draw an ellipsoid when norm(eigvecs'*eigvecs-eye(3),2)>1e-3. MATLAB's eig
documentation gives orthonormal eigenvectors for a symmetric matrix, and eigenvectors of
unit 2-norm otherwise, which are not orthogonal for a matrix that is not normal; that
non-orthogonality is what the guard detects. One ulp of asymmetry is enough to change the
order of the eigenvalues, as measured below. np.linalg.eigh reads only the lower triangle
and returns orthonormal eigenvectors by construction, so with it the guard could never
fire and a non-symmetric tensor would be drawn silently as the ellipsoid of its lower
triangle.

Ground truth measured in MATLAB R2025b, with eig(M,'vector'). No figure was drawn:

    [2 1 0; 0 1 0; 0 0 3]                 deviation 0.70710678118654746
    [1 1e-4 0; 0 0.5 0; 0 0 -1.5]         deviation 0.00019999999600000013,
                                          eigvals [1 0.5 -1.5], in that order
    [0.8 0.01 0; -0.01 0.8 0; 0 0 0.5]    deviation 2.2e-16, complex pair
    [2 1 0; 1 1 0; 0 0 3]                 eigvals [0.38196601125010515 2.6180339887498949 3]
    [2 1+eps 0; 1 1 0; 0 0 3]             ishermitian 0, eigvals [2.618... 0.381... 3]

hfc_display.m calls molplot(props.std_geom,conmatrix), which takes the 1.6 Angstrom cutoff
when isempty(conmatrix) and otherwise draws every nonzero of find(conmatrix). An empty list,
the spelling of MATLAB's [], takes the cutoff too, and every nonzero is drawn, below the
diagonal as above it. Measured in R2025b, on three atoms
1 Angstrom apart in a line and with no figure drawn: conmat gives the two neighbouring pairs,
tril(ones(3),-1) gives all three pairs, conmat of two atoms exactly 1.6 Angstrom apart gives no
bond, and the grumble refuses sizes [1 3], [2 2] and [3 2].

The .m finishes the picture with surfaces drawn with 'LineStyle','none', 'axis square; axis
tight; axis equal', a perspective projection, empty tick labels, and 'box on; kgrid'. The tests
at the end read each of these off the drawn axes.

Before it draws, the .m makes two lights, light('Position',[-2, 2,20]) and light('Position',[10,10,10]), and it
draws each surface with 'FaceColor','flat','FaceLighting','flat': grey with 'FaceAlpha',0.5 for an ellipsoid, red
where R>0 and blue where R<0 with 'FaceAlpha',0.25 for the harmonics, a face taking the colour of its first vertex.
The last tests record each surface's lights, opacity, faces and colours, and read a highlight off a sphere drawn
from the examples' camera, set after the call; the lighting itself is lit_patch's, whose test works its formula by
hand.

Coverage: SCOPE31-PARTIAL -- this pins the ellipsoid-style eigensolver and its guard, the
bonds drawn from each form of the connectivity matrix, how the picture is finished, and the
lights, colours and opacity of both styles. The shape of the harmonics surfaces is not
covered here.
"""

from __future__ import annotations

import importlib

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import scipy.sparse as sps  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Path3DCollection, Poly3DCollection  # noqa: E402

from spintropy import hfc_display  # noqa: E402

# The module itself, whose molplot and kgrid a test replaces with recorders
hfc_display_module = importlib.import_module('spintropy.kernel.plotting.hfc_display')


@pytest.fixture(autouse=True)
def close_figures():
    """Leave no figure open; matplotlib warns after twenty."""
    yield
    plt.close('all')


def _props(tensor: list) -> dict:
    """One hydrogen atom at the origin, carrying the tensor as its hyperfine coupling."""
    matrices = [np.array(tensor, dtype=float)]
    return {'std_geom': np.zeros((1, 3)), 'symbols': ['H'], 'hfc': {'full': {'matrix': matrices}}}


def _draw(tensor: list) -> plt.Figure:
    """Draw one ellipsoid with the arguments the measurement's tensors take."""
    return hfc_display(_props(tensor), ['H'], 1.0, None, {'style': 'ellipsoids', 'symbols': False})


def _red_and_blue_lines(ax) -> list:
    """The lines the .m draws red or blue, which are the eigenvectors, and not molplot's grey sticks."""
    return [line for line in ax.lines if to_rgb(line.get_color()) in {(1.0, 0.0, 0.0), (0.0, 0.0, 1.0)}]


def _half_lengths(figure: plt.Figure) -> list:
    """The half lengths of the three eigenvector lines, in drawing order."""
    lines = [np.array(line.get_data_3d()).T for line in figure.axes[0].lines[-3:]]
    return [np.linalg.norm(line[1] - line[0]) / 2 for line in lines]


def test_a_non_symmetric_tensor_is_refused():
    """The general solver's non-orthogonal eigenvectors trip the guard, as eig's do in the .m."""
    with pytest.raises(ValueError, match='significant antisymmetry found'):
        _draw([[2, 1, 0], [0, 1, 0], [0, 0, 3]])


def test_a_slightly_non_symmetric_tensor_is_drawn_in_the_general_solvers_order():
    """Below the guard's limit the eigenvalues stay in LAPACK's order and not in eigh's ascending one."""
    half_lengths = _half_lengths(_draw([[1, 1e-4, 0], [0, 0.5, 0], [0, 0, -1.5]]))
    np.testing.assert_allclose(half_lengths, [1, 0.5, 1.5], rtol=1e-12, atol=0)


def test_a_symmetric_tensor_keeps_the_ascending_order():
    """An exactly symmetric tensor takes the Hermitian solver; its eigenvalues ascend, as MATLAB's did."""
    half_lengths = _half_lengths(_draw([[2, 1, 0], [1, 1, 0], [0, 0, 3]]))
    np.testing.assert_allclose(half_lengths, [0.38196601125010515, 2.6180339887498949, 3], rtol=1e-12, atol=0)


def _assert_lines_follow(figure: plt.Figure, eigenvalues: list, eigenvectors: list) -> None:
    """Each line runs from -eigenvalue*eigenvector to +eigenvalue*eigenvector, in either direction."""
    lines = [np.array(line.get_data_3d()).T for line in figure.axes[0].lines[-3:]]
    for line, eigenvalue, eigenvector in zip(lines, eigenvalues, eigenvectors):
        half_span = (line[1] - line[0]) / 2
        expected = eigenvalue * np.array(eigenvector)
        sign = np.sign(half_span @ expected)
        np.testing.assert_allclose(half_span, sign * expected, rtol=0, atol=1e-13)


def test_one_ulp_short_of_symmetric_takes_the_general_solver():
    """One ulp of asymmetry leaves the ascending order, measured on eig itself."""
    tensor = [[2, 1 + np.finfo(float).eps, 0], [1, 1, 0], [0, 0, 3]]
    _assert_lines_follow(
        _draw(tensor),
        [2.6180339887498949, 0.38196601125010499, 3],
        [[0.85065080835203988, 0.52573111211913348, 0], [-0.5257311121191337, 0.85065080835203988, 0], [0, 0, 1]],
    )


def test_a_tensor_below_the_guard_is_drawn_along_its_own_eigenvectors():
    """The middle axis leans by eig's -2e-4, where a solver reading one triangle would draw it upright."""
    _assert_lines_follow(
        _draw([[1, 1e-4, 0], [0, 0.5, 0], [0, 0, -1.5]]),
        [1, 0.5, -1.5],
        [[1, 0, 0], [-0.00019999999600000013, 0.99999998000000057, 0], [0, 0, 1]],
    )


def test_a_complex_eigenpair_raises_the_message_of_surf():
    """A normal non-symmetric tensor passes the guard with complex vertices, which surf refuses."""
    with pytest.raises(ValueError, match='cannot be complex'):
        _draw([[0.8, 0.01, 0], [-0.01, 0.8, 0], [0, 0, 0.5]])


def _bonds(conmatrix, spacing: float = 1.0) -> set:
    """Draw three atoms in a line with no tensor, and return the pairs of atoms joined by a drawn line."""
    geometry = np.zeros((3, 3))
    geometry[:, 0] = spacing * np.arange(3)
    props = {'std_geom': geometry, 'symbols': ['H'] * 3, 'hfc': {'full': {'matrix': [np.eye(3)] * 3}}}
    figure = hfc_display(props, ['no atom of this name'], 1.0, conmatrix, {'symbols': False})
    pairs = set()
    for line in figure.axes[0].lines:
        x_values = np.asarray(line.get_data_3d()[0], dtype=np.float64) / spacing

        # A NaN separates one stick from the next, as in molplot.m
        for segment in np.split(x_values, np.flatnonzero(np.isnan(x_values))):
            ends = segment[np.isfinite(segment)]
            pair = tuple(sorted(int(round(end)) for end in ends))

            # A nonzero on the diagonal draws a stick of no length, from an atom to itself
            if len(pair) == 2 and pair[0] != pair[1]:
                pairs.add(pair)
    return pairs


CUTOFF_BONDS = {(0, 1), (1, 2)}
ALL_BONDS = {(0, 1), (0, 2), (1, 2)}


@pytest.mark.parametrize(
    'conmatrix',
    [None, [], np.array([]), np.zeros((0, 3)), sps.csr_matrix((0, 0))],
    ids=['none', 'empty-list', 'empty-array', 'empty-0x3', 'empty-sparse'],
)
def test_an_empty_matrix_takes_the_cutoff(conmatrix):
    """isempty is true for all of them, and conmat at 1.6 Angstrom joins only the neighbours."""
    assert _bonds(conmatrix) == CUTOFF_BONDS


@pytest.mark.parametrize(
    'conmatrix',
    [
        np.tril(np.ones((3, 3)), -1),
        np.triu(np.ones((3, 3)), 1),
        np.ones((3, 3)),
        np.ones((3, 3), dtype=bool),
        np.ones((3, 3)).tolist(),
        sps.csr_matrix(np.tril(np.ones((3, 3)), -1)),
    ],
    ids=['lower-triangle', 'upper-triangle', 'full', 'logical', 'list-of-lists', 'sparse-lower'],
)
def test_every_nonzero_is_a_bond_on_either_side_of_the_diagonal(conmatrix):
    """molplot.m draws find(conmatrix), so the form and the triangle of the matrix make no difference."""
    assert _bonds(conmatrix) == ALL_BONDS


def test_a_zero_matrix_draws_no_bond():
    """A matrix of zeros is not empty, so it takes no cutoff, and find returns nothing."""
    assert _bonds(np.zeros((3, 3))) == set()


def test_a_sparse_matrix_of_zeros_draws_no_bond():
    """isempty of a 3x3 sparse matrix with no nonzero is false too, though it stores no value."""
    assert _bonds(sps.csr_matrix((3, 3))) == set()


def test_atoms_exactly_at_the_cutoff_are_not_bonded():
    """conmat([0 0 0; 1.6 0 0],1.6) gives no bond in MATLAB, and the cutoff here is strict."""
    assert _bonds(None, spacing=1.6) == set()


@pytest.mark.parametrize(
    'conmatrix',
    [
        [1, 2, 3],
        np.array([1, 2, 3]),
        np.ones((2, 2)),
        np.ones((3, 2)),
        [[1, 1], [1, 1]],
        sps.csr_matrix(np.ones((2, 2))),
    ],
    ids=['list-row', 'array-row', 'small-square', 'not-square', 'small-list', 'small-sparse'],
)
def test_a_misshapen_matrix_is_refused_by_the_grumble(conmatrix):
    """The grumble of hfc_display.m refuses each of these sizes with this message."""
    with pytest.raises(ValueError, match='conmatrix must be a logical square matrix'):
        _bonds(conmatrix)


def test_the_callers_options_come_back_as_they_went_in():
    """hfc_display.m fills its defaults on its own copy of the structure."""
    options = {'style': 'ellipsoids'}
    hfc_display(_props(np.diag([1.0, 2.0, 3.0]).tolist()), ['H'], 2.0, None, options)
    assert options == {'style': 'ellipsoids'}


@pytest.mark.parametrize('scaling', [np.float32(2.0), np.float64(2.0), 2], ids=repr)
def test_a_floating_class_scales_as_the_python_float_does(scaling):
    """R2025b draws at single(2), and a Python int is the double 2."""
    tensor = np.diag([1.0, 2.0, 3.0]).tolist()
    options = {'style': 'ellipsoids', 'symbols': False}
    drawn = []
    for value in (2.0, scaling):
        figure = hfc_display(_props(tensor), ['H'], value, None, dict(options))
        drawn.append([line.get_data_3d() for line in _red_and_blue_lines(figure.axes[0])])
    assert len(drawn[0]) > 0
    np.testing.assert_allclose(drawn[0], drawn[1], rtol=1e-6)


@pytest.mark.parametrize('scaling', [True, np.bool_(True), np.int64(2)], ids=repr)
def test_a_logical_or_a_numpy_integer_scaling_is_refused(scaling):
    """R2025b raises at true (isnumeric is false) and, in the drawing, at int64(2)."""
    with pytest.raises(ValueError, match='scaling must be a positive real number'):
        hfc_display(_props(np.diag([1.0, 2.0, 3.0]).tolist()), ['H'], scaling, None, {'style': 'ellipsoids'})


def test_two_calls_fill_two_panels_of_one_figure():
    """The .m draws into the current axes, so a subplot before each call gives one figure of two panels."""
    alone = hfc_display(
        _props(np.diag([1.0, 2.0, 3.0]).tolist()), ['H'], 1.0, None, {'style': 'ellipsoids', 'symbols': False}
    )
    surfaces_alone = len(alone.axes[0].collections)
    figure = plt.figure()
    left = figure.add_subplot(1, 2, 1, projection='3d')
    right = figure.add_subplot(1, 2, 2, projection='3d')
    elsewhere = plt.figure()
    open_before = plt.get_fignums()
    assert (
        hfc_display(
            _props(np.diag([1.0, 2.0, 3.0]).tolist()), ['H'], 1.0, None, {'style': 'ellipsoids', 'symbols': False}, left
        )
        is figure
    )
    assert (
        hfc_display(
            _props(np.diag([1.0, 2.0, 3.0]).tolist()),
            ['H'],
            1.0,
            None,
            {'style': 'ellipsoids', 'symbols': False},
            right,
        )
        is figure
    )
    assert plt.get_fignums() == open_before
    assert figure.axes == [left, right]
    assert elsewhere.axes == []
    assert len(left.collections) == len(right.collections) == surfaces_alone > 0


def test_axes_that_are_not_three_dimensional_are_refused():
    """A flat axes cannot hold the surfaces, and the refusal comes before anything is drawn in it."""
    flat = plt.figure().add_subplot(1, 1, 1)
    with pytest.raises(ValueError, match='ax must be a matplotlib 3D axes or None'):
        hfc_display(
            _props(np.diag([1.0, 2.0, 3.0]).tolist()), ['H'], 1.0, None, {'style': 'ellipsoids', 'symbols': False}, flat
        )
    assert not flat.collections and not flat.lines


def _two_hydrogen_props() -> dict:
    """Two hydrogens 1 Angstrom apart along x, which the 1.6 Angstrom cutoff bonds, each with diag(1, 2, 3)."""
    geometry = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    matrices = [np.diag([1.0, 2.0, 3.0])] * 2
    return {'std_geom': geometry, 'symbols': ['H', 'H'], 'hfc': {'full': {'matrix': matrices}}}


# Half axes of the ellipsoid of diag(1, 2, 3) at scaling 0.1; its eigenvector lines end on them
HALF_AXES = 0.1 * np.array([1.0, 2.0, 3.0])


def _limits(ax) -> np.ndarray:
    """The x, y and z limits of a 3D axes, one row each."""
    return np.array([ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d()])


def test_axis_tight_puts_each_limit_on_the_outermost_point_drawn():
    """axis tight: the bond, the two ellipsoids and their eigenvector lines, with no margin."""
    ax = hfc_display(_two_hydrogen_props(), ['H'], 0.1, None, {'style': 'ellipsoids', 'symbols': False}).axes[0]
    expected = [[-HALF_AXES[0], 1.0 + HALF_AXES[0]], [-HALF_AXES[1], HALF_AXES[1]], [-HALF_AXES[2], HALF_AXES[2]]]
    np.testing.assert_allclose(_limits(ax), expected, rtol=0, atol=1e-12)


def test_axis_equal_gives_the_box_the_proportions_of_the_limits():
    """axis equal after axis tight: one Angstrom has the same length along x, y and z."""
    ax = hfc_display(_two_hydrogen_props(), ['H'], 0.1, None, {'style': 'ellipsoids', 'symbols': False}).axes[0]
    assert ax.get_aspect() == 'equal'
    units_per_angstrom = np.asarray(ax.get_box_aspect()) / np.ptp(_limits(ax), axis=1)
    np.testing.assert_allclose(units_per_angstrom, np.full(3, units_per_angstrom[0]), rtol=1e-12)


def test_a_lone_atom_is_fitted_to_its_tensor_alone():
    """With no bond to draw, the limits are the ellipsoid's, not stretched to an empty axes' placeholder box."""
    tensor = np.diag([1.0, 2.0, 3.0]).tolist()
    ax = hfc_display(_props(tensor), ['H'], 0.1, None, {'style': 'ellipsoids', 'symbols': False}).axes[0]
    np.testing.assert_allclose(_limits(ax), np.column_stack([-HALF_AXES, HALF_AXES]), rtol=0, atol=1e-12)


def test_data_already_in_the_axes_stays_inside_the_limits():
    """axis tight fits every child of the axes, so a line drawn there before the call is not cut off."""
    ax = plt.figure().add_subplot(projection='3d')
    ax.plot([2.0, 3.0], [0.0, 0.0], [0.0, 0.0], color='k')
    tensor = np.diag([1.0, 2.0, 3.0]).tolist()
    hfc_display(_props(tensor), ['H'], 0.1, None, {'style': 'ellipsoids', 'symbols': False}, ax)
    expected = [[-HALF_AXES[0], 3.0], [-HALF_AXES[1], HALF_AXES[1]], [-HALF_AXES[2], HALF_AXES[2]]]
    np.testing.assert_allclose(_limits(ax), expected, rtol=0, atol=1e-12)


def test_the_axes_are_left_in_perspective():
    """'Projection','perspective': a point's depth enters the w row of the projection, which orthographic has not."""
    ax = plt.figure().add_subplot(projection='3d')
    ax.set_proj_type('ortho')
    hfc_display(_props(np.diag([1.0, 2.0, 3.0]).tolist()), ['H'], 1.0, None, {'style': 'ellipsoids'}, ax)
    assert np.max(np.abs(ax.get_proj()[3, :3])) > 1e-9


def test_the_ticks_carry_no_label():
    """XTickLabel, YTickLabel and ZTickLabel are [] in the .m: the ticks stay, and their text is empty."""
    figure = _draw(np.diag([1.0, 2.0, 3.0]).tolist())
    figure.canvas.draw()
    ax = figure.axes[0]
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        labels = axis.get_ticklabels()
        assert len(labels) > 0
        assert all(label.get_text() == '' for label in labels)


@pytest.mark.parametrize('style', ['ellipsoids', 'harmonics'])
def test_no_face_of_a_surface_is_stroked(style):
    """'LineStyle','none' in both surf calls of the .m: every face edge has zero width."""
    figure = hfc_display(_props(np.diag([1.0, 2.0, 3.0]).tolist()), ['H'], 1.0, None, {'style': style})
    surfaces = [item for item in figure.axes[0].collections if isinstance(item, Poly3DCollection)]
    assert len(surfaces) == 1
    assert np.all(surfaces[0].get_linewidths() == 0)


def test_the_molecule_is_molplots_and_no_atom_carries_a_marker(monkeypatch):
    """molplot(props.std_geom,conmatrix) draws the sticks, into the same axes; the .m draws nothing at the atoms."""
    calls = []
    monkeypatch.setattr(hfc_display_module, 'molplot', lambda xyz, conmatrix, ax: calls.append((xyz, conmatrix, ax)))
    props = _two_hydrogen_props()
    conmatrix = np.array([[0, 1], [0, 0]])
    ax = hfc_display(props, ['H'], 0.1, conmatrix, {'style': 'ellipsoids', 'symbols': False}).axes[0]
    assert len(calls) == 1
    assert calls[0][0] is props['std_geom'] and calls[0][2] is ax
    np.testing.assert_array_equal(calls[0][1], conmatrix != 0)
    assert not any(isinstance(item, Path3DCollection) for item in ax.collections)
    assert len(ax.lines) == len(_red_and_blue_lines(ax)) == 6


def test_the_grid_is_kgrids_on_the_axes_drawn_into(monkeypatch):
    """box on; kgrid closes the .m."""
    calls = []
    monkeypatch.setattr(hfc_display_module, 'kgrid', lambda ax=None: calls.append(ax))
    figure = _draw(np.diag([1.0, 2.0, 3.0]).tolist())
    assert calls == [figure.axes[0]]


# The two lights the .m makes before it draws: light('Position',[-2, 2,20]) and light('Position',[10,10,10])
LIGHTS = [{'position': [-2, 2, 20]}, {'position': [10, 10, 10]}]


def _lit_calls(monkeypatch, tensor: list, style: str) -> list:
    """The arguments of each lit_patch call when one tensor is drawn in one style."""
    calls = []
    real_lit_patch = hfc_display_module.lit_patch

    def recording_lit_patch(ax, vertices, faces, face_colours, face_alpha, lights, *args):
        calls.append(
            {
                'vertices': np.asarray(vertices),
                'faces': np.asarray(faces),
                'colours': np.asarray(face_colours),
                'alpha': face_alpha,
                'lights': lights,
                'more': args,
            }
        )
        return real_lit_patch(ax, vertices, faces, face_colours, face_alpha, lights, *args)

    monkeypatch.setattr(hfc_display_module, 'lit_patch', recording_lit_patch)
    hfc_display(_props(tensor), ['H'], 1.0, None, {'style': style, 'symbols': False})
    return calls


@pytest.mark.parametrize(('style', 'alpha'), [('ellipsoids', 0.5), ('harmonics', 0.25)])
def test_each_surface_is_lit_by_the_two_lights_of_the_m(monkeypatch, style, alpha):
    """light at [-2 2 20] and [10 10 10], then one surface with 'FaceLighting','flat' and the .m's FaceAlpha."""
    calls = _lit_calls(monkeypatch, np.diag([1.0, 2.0, 3.0]).tolist(), style)
    assert len(calls) == 1
    assert calls[0]['lights'] == LIGHTS
    assert calls[0]['alpha'] == alpha
    assert calls[0]['more'] == ()


@pytest.mark.parametrize('style', ['ellipsoids', 'harmonics'])
def test_each_face_is_one_cell_of_the_sampled_grid(monkeypatch, style):
    """surf of the 31 x 31 grid draws 900 quadrilaterals, each over the four grid points of its cell."""
    call = _lit_calls(monkeypatch, np.diag([1.0, 2.0, 3.0]).tolist(), style)[0]
    assert call['faces'].shape == (900, 4)
    grid = call['vertices'].reshape(31, 31, 3)
    corners = call['vertices'][call['faces']].reshape(30, 30, 4, 3)
    for corner, cells in enumerate((grid[:-1, :-1], grid[1:, :-1], grid[1:, 1:], grid[:-1, 1:])):
        np.testing.assert_array_equal(corners[:, :, corner], cells)


def test_the_ellipsoid_is_grey_before_it_is_lit(monkeypatch):
    """Cp=ones([npts npts 3])/2: every face mid grey."""
    call = _lit_calls(monkeypatch, np.diag([1.0, 2.0, 3.0]).tolist(), 'ellipsoids')[0]
    np.testing.assert_array_equal(call['colours'], np.full((900, 3), 0.5))


def test_each_harmonics_face_takes_the_sign_of_the_radius_at_its_first_vertex(monkeypatch):
    """Cp(:,:,1)=(R>0)/2 and Cp(:,:,3)=(R<0)/2, and 'FaceColor','flat' colours a face as its first vertex."""
    call = _lit_calls(monkeypatch, np.diag([1.0, 1.0, -2.0]).tolist(), 'harmonics')[0]

    # The signed radius at each grid point: the drawn vertex along the unit sphere point it scales
    theta, phi = np.meshgrid(np.linspace(0, np.pi, 31), np.linspace(0, 2 * np.pi, 31), indexing='ij')
    sphere = np.stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)], axis=-1)
    radius = np.sum(call['vertices'].reshape(31, 31, 3) * sphere, axis=-1)[:-1, :-1].ravel()
    assert np.any(radius > 0) and np.any(radius < 0)
    expected = np.zeros((900, 3))
    expected[radius > 0, 0] = 0.5
    expected[radius < 0, 2] = 0.5
    np.testing.assert_array_equal(call['colours'], expected)


def test_a_radius_of_exactly_zero_leaves_its_face_black(monkeypatch):
    """Where R is 0 neither R>0 nor R<0 holds, so a tensor of zeros draws every face black."""
    call = _lit_calls(monkeypatch, np.zeros((3, 3)).tolist(), 'harmonics')[0]
    np.testing.assert_array_equal(call['colours'], np.zeros((900, 3)))


def _look_from(ax, eye: list) -> None:
    """Put the eye of a perspective camera at a point in data units, the box centre in view, as the examples do."""
    limits = np.array([ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d()])
    offset = ((np.asarray(eye, dtype=float) - limits[:, 0]) / np.ptp(limits, axis=1) - 0.5) * ax.get_box_aspect()
    ax.view_init(
        elev=np.degrees(np.arctan2(offset[2], np.hypot(offset[0], offset[1]))),
        azim=np.degrees(np.arctan2(offset[1], offset[0])),
    )
    ax.set_proj_type('persp', focal_length=np.linalg.norm(offset) / 10)


@pytest.mark.parametrize(('style', 'alpha'), [('ellipsoids', 0.5), ('harmonics', 0.25)])
def test_a_sphere_seen_from_the_examples_camera_shows_the_lights_highlight(style, alpha):
    """An isotropic tensor seen from [40 40 40], the camera set after the call: its brightest face is nearly white."""
    figure = hfc_display(_props(np.eye(3).tolist()), ['H'], 1.0, None, {'style': style, 'symbols': False})
    ax = figure.axes[0]
    _look_from(ax, [40.0, 40.0, 40.0])
    figure.canvas.draw()
    surfaces = [item for item in ax.collections if isinstance(item, Poly3DCollection)]
    assert len(surfaces) == 1
    colours = surfaces[0].get_facecolor()
    assert np.all(colours[:, 3] == alpha)
    assert np.max(np.min(colours[:, :3], axis=1)) > 0.75
    assert np.std(colours[:, :3].sum(axis=1)) > 0.1
