"""Ellipsoid eigensystem tests for src/spintropy/kernel/plotting/cst_display.py.

cst_display.m diagonalises each tensor with

    [eigvecs,eigvals]=eig(cst,'vector');

and refuses to draw an ellipsoid when norm(eigvecs'*eigvecs-eye(3),2)>1e-3.
MATLAB's eig documentation gives orthonormal eigenvectors for a symmetric
matrix, and eigenvectors of unit 2-norm otherwise, which are not orthogonal for
a matrix that is not normal; that non-orthogonality is what the .m's guard
detects. It detects non-normality, not antisymmetry: the normal but
non-symmetric [80 0.01 0; -0.01 80 0; 0 0 50] below gets orthonormal
eigenvectors and passes the guard with complex vertex coordinates. MATLAB's surf
refuses those. Without its own check cst_display would raise too, but with
matplotlib's unrelated 'Invalid RGBA argument' ValueError after a
ComplexWarning, so it raises surf's message instead, and the test matches on it.

np.linalg.eigh reads only the lower triangle and returns orthonormal
eigenvectors by construction, so with it the guard could never fire and a
non-symmetric tensor would be drawn silently as the ellipsoid of its lower
triangle.

Ground truth measured in MATLAB R2026a, by calling eig(M,'vector') and
cst_display.m itself with props.std_geom=[0 0 0], props.symbols={'C'},
atoms {'C'}, scaling 0.01, conmatrix [] and options.style='ellipsoids':

    [100 20 0; 0 50 0; 0 0 80]            deviation 0.37139067635410378
                                          error: significant antisymmetry found
    alsilicate.magres O1 'ms' record      deviation 0.033440067192432303
                                          error: significant antisymmetry found
    [100 0.02 0; 0 50 0; 0 0 80]          deviation 0.00039999996800000383
                                          eigvals [100 50 80], no error; each
                                          line's endpoints, first to second:
                                          (a) X -1 to 1
                                          (b) X 0.00019999998400000192 to
                                              -0.00019999998400000192,
                                              Y -0.4999999600000048 to
                                              0.4999999600000048
                                          (c) Z -0.80000000000000004 to
                                              0.80000000000000004
    [100 20 0; 20 50 0; 0 0 80]           eigvals [42.984378812835757 80
                                          107.01562118716424], ascending
    [80 0.01 0; -0.01 80 0; 0 0 50]       deviation 2.2e-16, complex pair
                                          error: X, Y, Z, and C cannot be
                                          complex.

The .m finishes the picture with molplot's sticks, surfaces drawn with
'LineStyle','none', 'axis square; axis tight; axis equal', a perspective
projection, empty tick labels, and 'box on; kgrid'. The tests below read each
of these off the drawn axes.

Before it draws, the .m makes two lights, light('Position',[-2, 2,20]) and light('Position',[10,10,10]), and it
draws each surface with 'FaceColor','flat','FaceLighting','flat': grey with 'FaceAlpha',0.5 for an ellipsoid, red
where R>0 and blue where R<0 with 'FaceAlpha',0.25 for the harmonics, a face taking the colour of its first vertex.
The last tests record each surface's lights, opacity, faces and colours, and read a highlight off a sphere drawn
from the examples' camera, set after the call; the lighting itself is lit_patch's, whose test works its formula by
hand.

Coverage: SCOPE31-PARTIAL -- this pins the ellipsoid-style eigensolver, its
antisymmetry guard, how the picture is finished, and the lights, colours and
opacity of both styles. The shape of the harmonics surfaces and the labelling
options are not covered here.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import importlib  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Path3DCollection, Poly3DCollection  # noqa: E402

from spintropy import cst_display  # noqa: E402

# The module itself, whose molplot and kgrid a test replaces with recorders
cst_display_module = importlib.import_module('spintropy.kernel.plotting.cst_display')

# The .m's scaling argument used for every MATLAB measurement above
SCALING = 0.01

# alsilicate.magres, 'ms O 1', the nine printed components in file order;
# c2spinach.m builds the tensor as reshape(values,[3 3])'
ALSILICATE_O1_MS = [
    2.1429555954983243e02,
    1.7576765215203579e01,
    -9.1108658722152214e00,
    1.9290246240473305e01,
    2.5614629825888244e02,
    -3.4624536149120999e01,
    -1.0037693104979097e01,
    -3.4108915205451176e01,
    2.4085457522793661e02,
]


@pytest.fixture(autouse=True)
def close_figures():
    """Leave no figure open; matplotlib warns after twenty."""
    yield
    plt.close('all')


def _one_atom_props(tensor: np.ndarray) -> dict:
    """A single carbon at the origin carrying the given shielding tensor."""
    return {'std_geom': np.zeros((1, 3)), 'symbols': ['C'], 'cst': [np.asarray(tensor, dtype=float)]}


def _ellipsoid_options() -> dict:
    """Ellipsoid style with the .m defaults for everything else."""
    return {'style': 'ellipsoids'}


def _eigenvector_lines(ax) -> list:
    """The lines the .m draws red or blue, which are the eigenvectors, and not molplot's grey sticks."""
    return [line for line in ax.lines if to_rgb(line.get_color()) in {(1.0, 0.0, 0.0), (0.0, 0.0, 1.0)}]


def _eigen_lines(fig) -> list[np.ndarray]:
    """The three eigenvector lines, in drawing order, as 3x2 endpoint arrays."""
    ax = fig.axes[0]
    lines = [np.vstack(line.get_data_3d()) for line in _eigenvector_lines(ax)]
    assert len(lines) == 3, f'expected exactly three eigenvector lines, found {len(lines)}'
    return lines


def test_significant_antisymmetry_is_refused():
    """A strongly antisymmetric input: MATLAB's guard fires, deviation 0.3714."""
    tensor = np.array([[100.0, 20.0, 0.0], [0.0, 50.0, 0.0], [0.0, 0.0, 80.0]])
    with pytest.raises(ValueError, match='significant antisymmetry found'):
        cst_display(_one_atom_props(tensor), ['C'], SCALING, None, _ellipsoid_options())


def test_alsilicate_o1_shielding_is_refused():
    """A real CASTEP tensor that c2spinach passes through unsymmetrised; MATLAB deviation 0.0334."""
    tensor = np.reshape(ALSILICATE_O1_MS, (3, 3), order='F').T
    assert not np.array_equal(tensor, tensor.T)
    with pytest.raises(ValueError, match='significant antisymmetry found'):
        cst_display(_one_atom_props(tensor), ['C'], SCALING, None, _ellipsoid_options())


def test_small_antisymmetry_draws_the_general_eigensystem():
    """Below the 1e-3 threshold MATLAB draws eig's non-orthogonal eigenvectors, in the order eig returned them."""
    tensor = np.array([[100.0, 0.02, 0.0], [0.0, 50.0, 0.0], [0.0, 0.0, 80.0]])
    fig = cst_display(_one_atom_props(tensor), ['C'], SCALING, None, _ellipsoid_options())
    line_a, line_b, line_c = _eigen_lines(fig)

    # MATLAB R2026a line data, endpoints std_geom-vector and std_geom+vector
    expected_a = np.array([[-1.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
    expected_b = np.array(
        [
            [0.00019999998400000192, -0.00019999998400000192],
            [-0.4999999600000048, 0.4999999600000048],
            [0.0, 0.0],
        ]
    )
    expected_c = np.array([[0.0, 0.0], [0.0, 0.0], [-0.80000000000000004, 0.80000000000000004]])
    np.testing.assert_allclose(line_a, expected_a, rtol=0, atol=1e-14)
    np.testing.assert_allclose(line_b, expected_b, rtol=0, atol=1e-14)
    np.testing.assert_allclose(line_c, expected_c, rtol=0, atol=1e-14)


def test_exactly_symmetric_tensor_draws_the_ascending_eigensystem():
    """An exactly symmetric tensor draws its eigenvalues in ascending order, as MATLAB R2026a's eig returned them."""
    tensor = np.array([[100.0, 20.0, 0.0], [20.0, 50.0, 0.0], [0.0, 0.0, 80.0]])
    fig = cst_display(_one_atom_props(tensor), ['C'], SCALING, None, _ellipsoid_options())
    lines = _eigen_lines(fig)

    # MATLAB R2026a eig(S,'vector'); an eigenvector's sign is solver-dependent
    matlab_vals = np.array([42.984378812835757, 80.0, 107.01562118716424])
    matlab_vecs = np.array(
        [
            [0.33100694143550047, 0.0, -0.94362831916041767],
            [-0.94362831916041767, 0.0, -0.33100694143550047],
            [0.0, 1.0, 0.0],
        ]
    )
    for i, line in enumerate(lines):
        half_axis = matlab_vecs[:, i] * matlab_vals[i] * SCALING
        drawn = line[:, 1]
        sign = 1.0 if np.dot(drawn, half_axis) >= 0 else -1.0
        np.testing.assert_allclose(drawn, sign * half_axis, rtol=0, atol=1e-12)
        np.testing.assert_allclose(line[:, 0], -drawn, rtol=0, atol=1e-15)


def test_complex_eigenpair_is_refused_at_the_surface():
    """A rotation-like antisymmetric block passes the guard (conjugate transpose) and MATLAB's surf refuses it."""
    tensor = np.array([[80.0, 0.01, 0.0], [-0.01, 80.0, 0.0], [0.0, 0.0, 50.0]])
    with pytest.raises(ValueError, match='cannot be complex'):
        cst_display(_one_atom_props(tensor), ['C'], SCALING, None, _ellipsoid_options())


def test_the_callers_options_come_back_as_they_went_in():
    """cst_display.m fills its defaults on its own copy of the structure."""
    options = _ellipsoid_options()
    cst_display(_one_atom_props(np.diag([1.0, 2.0, 3.0])), ['C'], SCALING, None, options)
    assert options == _ellipsoid_options()


def test_a_list_of_numbers_draws_what_an_array_of_numbers_draws():
    """The 0-based form of the .m's [1 2 5], which R2025b draws from."""
    drawn = []
    for atoms in ([0], np.array([0])):
        figure = cst_display(_one_atom_props(np.diag([1.0, 2.0, 3.0])), atoms, SCALING, None, _ellipsoid_options())
        drawn.append([line.get_data_3d() for line in _eigenvector_lines(figure.axes[0])])
    assert len(drawn[0]) > 0
    np.testing.assert_array_equal(drawn[0], drawn[1])


@pytest.mark.parametrize('atoms', [['C', 0], [None], [True]], ids=repr)
def test_a_list_of_anything_else_is_still_refused(atoms):
    with pytest.raises(ValueError, match='when a list, atoms must contain character strings'):
        cst_display(_one_atom_props(np.diag([1.0, 2.0, 3.0])), atoms, SCALING, None, _ellipsoid_options())


def test_a_list_of_numbers_past_the_last_atom_is_refused():
    with pytest.raises(ValueError, match='specified index exceeds the number of atoms'):
        cst_display(_one_atom_props(np.diag([1.0, 2.0, 3.0])), [1], SCALING, None, _ellipsoid_options())


def _three_atom_props() -> dict:
    """Three atoms in a row, each with its own shielding tensor."""
    tensors = [np.diag([1.0, 2.0, 3.0]), np.diag([2.0, 3.0, 4.0]), np.diag([3.0, 4.0, 5.0])]
    geometry = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
    return {'std_geom': geometry, 'symbols': ['C', 'H', 'N'], 'cst': tensors}


def test_a_list_picks_the_atoms_it_names():
    """R2025b draws two surfaces for [1 3] of three atoms: the 0-based list draws those two, at atoms 0 and 2."""
    figure = cst_display(_three_atom_props(), [0, 2], SCALING, None, _ellipsoid_options())
    from_array = cst_display(_three_atom_props(), np.array([0, 2]), SCALING, None, _ellipsoid_options())
    assert len(figure.axes[0].collections) == len(from_array.axes[0].collections)
    x_centres = sorted(np.mean(line.get_data_3d()[0]) for line in _eigenvector_lines(figure.axes[0]))
    assert x_centres[0] == pytest.approx(0.0, abs=1.0)
    assert x_centres[-1] == pytest.approx(10.0, abs=1.0)
    assert not any(4.0 < centre < 6.0 for centre in x_centres)


@pytest.mark.parametrize('atoms', [[True, False], [0.5]], ids=repr)
def test_a_list_the_m_would_not_call_positive_integers_is_refused(atoms):
    """isnumeric(true) is false in the .m's grumble, and mod(atoms,1) refuses a fraction."""
    with pytest.raises(ValueError):
        cst_display(_three_atom_props(), atoms, SCALING, None, _ellipsoid_options())


@pytest.mark.parametrize('scaling', [np.float32(2.0), np.float64(2.0), 2], ids=repr)
def test_a_floating_class_scales_as_the_python_float_does(scaling):
    """The .m's grumble admits any positive real number of a numeric class, single among them."""
    tensor = np.diag([1.0, 2.0, 3.0])
    drawn = []
    for value in (2.0, scaling):
        figure = cst_display(_one_atom_props(tensor), ['C'], value, None, {'style': 'ellipsoids', 'symbols': False})
        drawn.append([line.get_data_3d() for line in _eigenvector_lines(figure.axes[0])])
    assert len(drawn[0]) > 0
    np.testing.assert_allclose(drawn[0], drawn[1], rtol=1e-6)


@pytest.mark.parametrize('scaling', [True, np.bool_(True), np.int64(2)], ids=repr)
def test_a_logical_or_a_numpy_integer_scaling_is_refused(scaling):
    """isnumeric(true) is false in the .m's grumble, and a numpy integer stays refused."""
    with pytest.raises(ValueError, match='scaling must be a positive real number'):
        cst_display(_one_atom_props(np.diag([1.0, 2.0, 3.0])), ['C'], scaling, None, _ellipsoid_options())


def test_two_calls_fill_two_panels_of_one_figure():
    """The .m draws into the current axes, so a subplot before each call gives one figure of two panels."""
    alone = cst_display(_one_atom_props(np.diag([1.0, 2.0, 3.0])), ['C'], SCALING, None, _ellipsoid_options())
    surfaces_alone = len(alone.axes[0].collections)
    figure = plt.figure()
    left = figure.add_subplot(1, 2, 1, projection='3d')
    right = figure.add_subplot(1, 2, 2, projection='3d')
    elsewhere = plt.figure()
    open_before = plt.get_fignums()
    assert (
        cst_display(_one_atom_props(np.diag([1.0, 2.0, 3.0])), ['C'], SCALING, None, _ellipsoid_options(), left)
        is figure
    )
    assert (
        cst_display(_one_atom_props(np.diag([1.0, 2.0, 3.0])), ['C'], SCALING, None, _ellipsoid_options(), right)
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
        cst_display(_one_atom_props(np.diag([1.0, 2.0, 3.0])), ['C'], SCALING, None, _ellipsoid_options(), flat)
    assert not flat.collections and not flat.lines


def _two_carbon_props() -> dict:
    """Two carbons 1 Angstrom apart along x, which the 1.6 Angstrom cutoff bonds, each carrying diag(1, 2, 3)."""
    geometry = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    return {'std_geom': geometry, 'symbols': ['C', 'C'], 'cst': [np.diag([1.0, 2.0, 3.0])] * 2}


# Half axes of the ellipsoid of diag(1, 2, 3) at scaling 0.1; its eigenvector lines end on them
HALF_AXES = 0.1 * np.array([1.0, 2.0, 3.0])


def _limits(ax) -> np.ndarray:
    """The x, y and z limits of a 3D axes, one row each."""
    return np.array([ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d()])


def test_axis_tight_puts_each_limit_on_the_outermost_point_drawn():
    """axis tight: the bond, the two ellipsoids and their eigenvector lines, with no margin."""
    ax = cst_display(_two_carbon_props(), ['C'], 0.1, None, {'style': 'ellipsoids', 'symbols': False}).axes[0]
    expected = [[-HALF_AXES[0], 1.0 + HALF_AXES[0]], [-HALF_AXES[1], HALF_AXES[1]], [-HALF_AXES[2], HALF_AXES[2]]]
    np.testing.assert_allclose(_limits(ax), expected, rtol=0, atol=1e-12)


def test_axis_equal_gives_the_box_the_proportions_of_the_limits():
    """axis equal after axis tight: one Angstrom has the same length along x, y and z."""
    ax = cst_display(_two_carbon_props(), ['C'], 0.1, None, {'style': 'ellipsoids', 'symbols': False}).axes[0]
    assert ax.get_aspect() == 'equal'
    units_per_angstrom = np.asarray(ax.get_box_aspect()) / np.ptp(_limits(ax), axis=1)
    np.testing.assert_allclose(units_per_angstrom, np.full(3, units_per_angstrom[0]), rtol=1e-12)


def test_a_lone_atom_is_fitted_to_its_tensor_alone():
    """With no bond to draw, the limits are the ellipsoid's, not stretched to an empty axes' placeholder box."""
    tensor = np.diag([1.0, 2.0, 3.0])
    ax = cst_display(_one_atom_props(tensor), ['C'], 0.1, None, {'style': 'ellipsoids', 'symbols': False}).axes[0]
    np.testing.assert_allclose(_limits(ax), np.column_stack([-HALF_AXES, HALF_AXES]), rtol=0, atol=1e-12)


def test_data_already_in_the_axes_stays_inside_the_limits():
    """axis tight fits every child of the axes, so a line drawn there before the call is not cut off."""
    ax = plt.figure().add_subplot(projection='3d')
    ax.plot([2.0, 3.0], [0.0, 0.0], [0.0, 0.0], color='k')
    tensor = np.diag([1.0, 2.0, 3.0])
    cst_display(_one_atom_props(tensor), ['C'], 0.1, None, {'style': 'ellipsoids', 'symbols': False}, ax)
    expected = [[-HALF_AXES[0], 3.0], [-HALF_AXES[1], HALF_AXES[1]], [-HALF_AXES[2], HALF_AXES[2]]]
    np.testing.assert_allclose(_limits(ax), expected, rtol=0, atol=1e-12)


def test_the_axes_are_left_in_perspective():
    """'Projection','perspective': a point's depth enters the w row of the projection, which orthographic has not."""
    ax = plt.figure().add_subplot(projection='3d')
    ax.set_proj_type('ortho')
    cst_display(_one_atom_props(np.diag([1.0, 2.0, 3.0])), ['C'], SCALING, None, _ellipsoid_options(), ax)
    assert np.max(np.abs(ax.get_proj()[3, :3])) > 1e-9


def test_the_ticks_carry_no_label():
    """XTickLabel, YTickLabel and ZTickLabel are [] in the .m: the ticks stay, and their text is empty."""
    figure = cst_display(_one_atom_props(np.diag([1.0, 2.0, 3.0])), ['C'], SCALING, None, _ellipsoid_options())
    figure.canvas.draw()
    ax = figure.axes[0]
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        labels = axis.get_ticklabels()
        assert len(labels) > 0
        assert all(label.get_text() == '' for label in labels)


@pytest.mark.parametrize('style', ['ellipsoids', 'harmonics'])
def test_no_face_of_a_surface_is_stroked(style):
    """'LineStyle','none' in both surf calls of the .m: every face edge has zero width."""
    figure = cst_display(_one_atom_props(np.diag([1.0, 2.0, 3.0])), ['C'], SCALING, None, {'style': style})
    surfaces = [item for item in figure.axes[0].collections if isinstance(item, Poly3DCollection)]
    assert len(surfaces) == 1
    assert np.all(surfaces[0].get_linewidths() == 0)


def test_the_molecule_is_molplots_and_no_atom_carries_a_marker(monkeypatch):
    """molplot(props.std_geom,conmatrix) draws the sticks, into the same axes; the .m draws nothing at the atoms."""
    calls = []
    monkeypatch.setattr(cst_display_module, 'molplot', lambda xyz, conmatrix, ax: calls.append((xyz, conmatrix, ax)))
    props = _two_carbon_props()
    conmatrix = np.array([[0, 1], [1, 0]])
    ax = cst_display(props, ['C'], 0.1, conmatrix, {'style': 'ellipsoids', 'symbols': False}).axes[0]
    assert len(calls) == 1
    assert calls[0][0] is props['std_geom'] and calls[0][1] is conmatrix and calls[0][2] is ax
    assert not any(isinstance(item, Path3DCollection) for item in ax.collections)
    assert len(ax.lines) == len(_eigenvector_lines(ax)) == 6


def test_the_grid_is_kgrids_on_the_axes_drawn_into(monkeypatch):
    """box on; kgrid closes the .m."""
    calls = []
    monkeypatch.setattr(cst_display_module, 'kgrid', lambda ax=None: calls.append(ax))
    figure = cst_display(_one_atom_props(np.diag([1.0, 2.0, 3.0])), ['C'], SCALING, None, _ellipsoid_options())
    assert calls == [figure.axes[0]]


# The two lights the .m makes before it draws: light('Position',[-2, 2,20]) and light('Position',[10,10,10])
LIGHTS = [{'position': [-2, 2, 20]}, {'position': [10, 10, 10]}]


def _lit_calls(monkeypatch, tensor: list, style: str) -> list:
    """The arguments of each lit_patch call when one tensor is drawn in one style."""
    calls = []
    real_lit_patch = cst_display_module.lit_patch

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

    monkeypatch.setattr(cst_display_module, 'lit_patch', recording_lit_patch)
    cst_display(_one_atom_props(tensor), ['C'], 1.0, None, {'style': style, 'symbols': False})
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
    figure = cst_display(_one_atom_props(np.eye(3).tolist()), ['C'], 1.0, None, {'style': style, 'symbols': False})
    ax = figure.axes[0]
    _look_from(ax, [40.0, 40.0, 40.0])
    figure.canvas.draw()
    surfaces = [item for item in ax.collections if isinstance(item, Poly3DCollection)]
    assert len(surfaces) == 1
    colours = surfaces[0].get_facecolor()
    assert np.all(colours[:, 3] == alpha)
    assert np.max(np.min(colours[:, :3], axis=1)) > 0.75
    assert np.std(colours[:, :3].sum(axis=1)) > 0.1
