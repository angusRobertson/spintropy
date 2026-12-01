"""
Tests offscreen execution of Spinach plotting helpers. Syntax:

    test_plotting_helpers_offscreen()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test exercises plotting helpers under invisible figures, and checks
graphics object creation, axis sizes, returned data arrays, and figure
helper side effects without relying on image comparison.

Translated from test_plotting_helpers_offscreen.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import copy

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.contour import ContourSet
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from spintropy import (
    conc_plot,
    kcolourbar,
    kfigure,
    kgrid,
    klegend,
    ksgtitle,
    ktitle,
    kxlabel,
    kylabel,
    kzlabel,
    mesh_preplot,
    mri_2d_plot,
    plot_1d,
    plot_2d,
    plot_3d,
    scale_figure,
    stack_2d,
    volplot,
)
from spintropy.kernel.plotting.scale_figure import _MATLAB_FIGURE_INCHES
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_plotting_helpers_offscreen():
    """plotting helpers must create deterministic graphics objects under invisible offscreen figures."""

    # Force invisible figures during the test
    old_visibility = matplotlib.get_backend()
    # DIV: ac5086b90e286fd958ddbc
    matplotlib.use('Agg', force=True)

    # Restore figure state after success or failure
    try:
        # Build a minimal spin-system structure used only by plotting routines
        spin_system = local_plot_system()

        # Exercise house-style figure helpers
        local_test_house_style()

        # Exercise one-dimensional spectral plotting
        local_test_plot_1d(spin_system)

        # Exercise two-dimensional contour and stack plotting
        local_test_plot_2d(spin_system)

        # Exercise three-dimensional spectrum plotting
        local_test_plot_3d(spin_system)

        # Exercise MRI and volume plotting utilities
        local_test_misc_plots()

        # Exercise COMSOL mesh and concentration plotting
        local_test_comsol_plots()

    finally:
        local_cleanup(old_visibility)


def local_test_house_style() -> None:
    """Exercise house-style figure helpers."""

    # Create an invisible figure and check default handling
    fig = kfigure(visible=False)
    test_true(
        'kfigure invisible handle',
        isinstance(fig, Figure) and fig.get_visible() is False,
        'kfigure returns a valid invisible figure handle when requested',
    )

    # Scale the figure and check deterministic dimensions
    scale_figure(np.array([1.25, 0.75]))
    fig_pos = fig.get_size_inches()
    def_pos = np.asarray(_MATLAB_FIGURE_INCHES, dtype=float)
    test_close(
        'scale_figure width',
        fig_pos[0],
        1.25 * def_pos[0],
        1e-12,
        1e-12,
        'scale_figure scales width from the root default figure size',
    )
    test_close(
        'scale_figure height',
        fig_pos[1],
        0.75 * def_pos[1],
        1e-12,
        1e-12,
        'scale_figure scales height from the root default figure size',
    )

    # Exercise subplot and labelling helpers on a 3D line
    plt.subplot(1, 2, 1, projection='3d')
    plt.plot([0, 1], [0, 1], [0, 1], 'k-')
    kgrid()
    ktitle('helper title')
    kxlabel('X axis')
    kylabel('Y axis')
    kzlabel('Z axis')
    leg_obj = klegend(['trace'])

    # Exercise super-title and colour-bar helpers
    plt.subplot(1, 2, 2)
    plt.imshow(np.array([[8, 1, 6], [3, 5, 7], [4, 9, 2]]))
    kcolourbar('intensity')
    ksgtitle('helper grid')

    # Check that helper calls populated graphics metadata
    axes_obj = _findobj_axes(fig)
    colour_obj = _findobj_colourbar(fig)
    test_true('subplot axes count', len(axes_obj) >= 2, 'subplot creates ordinary axes objects')
    test_true('klegend object', isinstance(leg_obj, Legend), 'klegend returns a valid legend object')
    test_true('kcolourbar object', len(colour_obj) == 1, 'kcolourbar creates one colour-bar object')
    plt.close(fig)


def local_test_plot_1d(spin_system: dict) -> None:
    """Exercise one-dimensional spectral plotting."""

    # Define a deterministic one-dimensional spectrum
    parameters: dict = {}
    parameters['spins'] = ['1H']
    parameters['offset'] = 0
    parameters['sweep'] = 1000
    parameters['zerofill'] = 32
    parameters['axis_units'] = 'Hz'
    parameters['invert_axis'] = 0
    x_axis = np.linspace(-2, 2, parameters['zerofill'])
    spectrum = np.exp(-(x_axis**2))

    # Plot the spectrum under an invisible figure
    fig = kfigure(visible=False)
    plot_1d(spin_system, spectrum, parameters, color='k', linestyle='-')
    line_obj = _findobj_line(fig)
    axes_obj = _findobj_axes(fig)
    y_data = line_obj[0].get_ydata()

    # Check that the plotted curve matches the input data
    test_true('plot_1d line count', len(line_obj) == 1, 'real one-dimensional spectra produce one line object')
    test_close(
        'plot_1d y data',
        y_data,
        spectrum,
        1e-12,
        1e-12,
        'plot_1d forwards the real spectrum to Matlab line data',
    )
    test_true(
        'plot_1d axis direction',
        not axes_obj[0].xaxis_inverted(),
        'plot_1d respects parameters.invert_axis=0',
    )
    plt.close(fig)

    # Plot a complex spectrum to exercise recursive real and imaginary handling
    fig = kfigure(visible=False)
    plot_1d(spin_system, spectrum + 1j * (2 * spectrum), parameters, color='k', linestyle='-')
    line_obj = _findobj_line(fig)
    legend_obj = _findobj_legend(fig)
    test_true(
        'plot_1d complex line count',
        len(line_obj) == 2,
        'complex one-dimensional spectra produce real and imaginary line objects',
    )
    test_true(
        'plot_1d complex legend',
        len(legend_obj) == 1,
        'complex one-dimensional spectra create a real/imaginary legend',
    )
    plt.close(fig)


def local_test_plot_2d(spin_system: dict) -> None:
    """Exercise two-dimensional contour and stack plotting."""

    # Define a deterministic two-dimensional spectrum
    parameters: dict = {}
    parameters['spins'] = ['1H', '13C']
    parameters['offset'] = [0, 0]
    parameters['sweep'] = [1000, 800]
    parameters['zerofill'] = [12, 16]
    parameters['axis_units'] = 'Hz'
    spectrum = local_spectrum_2d(parameters['zerofill'][0], parameters['zerofill'][1])

    # Contour-plot the two-dimensional spectrum
    fig = kfigure(visible=False)
    axis_f1, axis_f2, plot_spectrum = plot_2d(
        spin_system, spectrum, parameters, 4, [0.10, 0.80, 0.10, 0.80], 1, 32, 2, 'both'
    )
    contour_obj = _findobj_contour(fig)
    colour_obj = _findobj_colourbar(fig)
    axes_obj = _findobj_axes(fig)

    # Check returned axes, transposed data, and graphics objects
    test_close(
        'plot_2d returned spectrum',
        plot_spectrum,
        np.transpose(spectrum),
        1e-12,
        1e-12,
        'plot_2d returns the transposed spectrum used for contour plotting',
    )
    test_true(
        'plot_2d axis sizes',
        axis_f1.size == spectrum.shape[1] and axis_f2.size == spectrum.shape[0],
        'plot_2d returns frequency axes matching the plotted matrix dimensions',
    )
    test_true('plot_2d contour object', len(contour_obj) == 1, 'plot_2d creates a contour object')
    test_true('plot_2d colour bar', len(colour_obj) == 1, 'plot_2d creates one colour bar unless disabled')
    test_true(
        'plot_2d reversed axes',
        axes_obj[0].xaxis_inverted() and axes_obj[0].yaxis_inverted(),
        'plot_2d uses NMR-style reversed axes',
    )
    plt.close(fig)

    # Stack-plot a square spectrum along the indirect dimension
    stack_params = dict(parameters)
    stack_params['zerofill'] = [12, 12]
    stack_spectrum = local_spectrum_2d(stack_params['zerofill'][0], stack_params['zerofill'][1])
    fig = kfigure(visible=False)
    stack_2d(spin_system, stack_spectrum, stack_params, 1, lambda spectral_slice: np.linalg.norm(spectral_slice, 2))
    patch_obj = _findobj_line(fig)
    patch_x = patch_obj[0].get_xdata()
    test_true(
        'stack_2d patch count',
        len(patch_obj) == stack_spectrum.shape[1],
        'stack_2d creates one patch line per selected spectral slice',
    )
    test_true(
        'stack_2d patch length',
        np.size(patch_x) == stack_spectrum.shape[0] + 1,
        'stack_2d closes each patch line with a trailing NaN point',
    )
    plt.close(fig)


def local_test_plot_3d(spin_system: dict) -> None:
    """Exercise three-dimensional spectrum plotting."""

    # Define a compact deterministic three-dimensional spectrum
    parameters: dict = {}
    parameters['spins'] = ['1H', '13C', '15N']
    parameters['offset'] = [0, 0, 0]
    parameters['sweep'] = [900, 700, 500]
    parameters['npoints'] = [5, 5, 5]
    parameters['zerofill'] = [5, 5, 5]
    parameters['axis_units'] = 'Hz'
    x_grid, y_grid, z_grid = np.meshgrid(
        np.linspace(-1, 1, 5), np.linspace(-1, 1, 5), np.linspace(-1, 1, 5), indexing='ij'
    )
    spectrum = np.exp(-(x_grid**2 + y_grid**2 + z_grid**2))
    spectrum = spectrum - np.mean(spectrum)

    # Plot isosurfaces and the three projections
    fig = kfigure(visible=False)
    plot_3d(spin_system, spectrum, parameters, 2, [0.20, 0.80, 0.20, 0.80], 1, 'both')
    patch_obj = _findobj_poly3d(fig)
    axes_obj = _findobj_axes(fig)

    # Check that volume and projection graphics were created
    test_true(
        'plot_3d patch objects',
        len(patch_obj) >= 2,
        'plot_3d creates patch objects for isosurfaces and projection contours',
    )
    test_true('plot_3d axes count', len(axes_obj) >= 4, 'plot_3d creates the volume view and three projection axes')
    plt.close(fig)


def local_test_misc_plots() -> None:
    """Exercise MRI and volume plotting utilities."""

    # Exercise MRI image and k-space plotting branches
    fig = kfigure(visible=False)
    parameters: dict = {}
    parameters['spins'] = ['1H']
    parameters['pe_grad_amp'] = 0.01
    parameters['pe_grad_dur'] = 1e-3
    parameters['ro_grad_amp'] = 0.02
    parameters['ro_grad_dur'] = 1e-3
    parameters['dims'] = [0.02, 0.03]
    mri_image = np.reshape(np.arange(1, 17), (4, 4), order='F')
    plt.subplot(1, 3, 1)
    mri_2d_plot(mri_image, parameters, 'image')
    plt.subplot(1, 3, 2)
    mri_2d_plot(mri_image, parameters, 'phantom')
    plt.subplot(1, 3, 3)
    mri_2d_plot(mri_image + 1j * mri_image, parameters, 'k-space')
    image_obj = _findobj_image(fig)
    count_ok = test_true(
        'mri_2d_plot image objects',
        len(image_obj) == 3,
        'mri_2d_plot creates one image object for each supported plotting branch',
    )

    # Inspect the k-space image data only when the object count guard held
    if count_ok:
        test_close(
            'mri_2d_plot k-space real data',
            image_obj[0].get_array(),
            np.real(mri_image + 1j * mri_image),
            1e-12,
            1e-12,
            'mri_2d_plot displays the real part of complex k-space data',
        )
    plt.close(fig)

    # Exercise volumetric plotting on a compact signed cube
    fig = kfigure(visible=False)
    data_cube = np.zeros((4, 4, 4))
    data_cube[1, 1, 1] = 1
    data_cube[2, 2, 2] = -0.5
    volplot(data_cube, [-1, 1, -1, 1, -1, 1], [1, 1])
    surf_obj = _findobj_poly3d(fig)
    test_true(
        'volplot surfaces',
        len(surf_obj) >= 1,
        'volplot creates semitransparent surfaces for non-zero volume slices',
    )
    plt.close(fig)


def local_test_comsol_plots() -> None:
    """Exercise COMSOL mesh and concentration plotting."""

    # Build a compact mesh with heterogeneous Voronoi cells
    vertices = np.array([[0, 0], [1, 0], [0, 1], [1, 0], [2, 0], [2, 1], [1, 1], [3, 0], [3, 1], [2, 1]], dtype=float)
    cells = [np.array([0, 1, 2]), np.array([3, 4, 5, 6]), np.array([7, 8, 9])]
    mesh: dict = {}
    mesh['x'] = vertices[:, 0]
    mesh['y'] = vertices[:, 1]
    mesh['idx'] = {}
    mesh['idx']['edges'] = np.array([[0, 1]])
    mesh['idx']['triangles'] = np.array([[0, 1, 2]])
    mesh['idx']['rectangles'] = np.array([[0, 1, 3, 2]])
    mesh['vor'] = {}
    mesh['vor']['vertices'] = vertices
    mesh['vor']['cells'] = cells
    mesh['vor']['ncells'] = len(cells)
    mesh['vor']['max_cell_size'] = 4

    # Check precomputed Voronoi plotting arrays and separators
    mesh = mesh_preplot(mesh)
    expected_x = np.array([0, 1, 0, 0, np.nan, 1, 2, 2, 1, 1, np.nan, 3, 3, 2, 3, np.nan])
    expected_y = np.array([0, 0, 1, 0, np.nan, 0, 0, 1, 1, 0, np.nan, 0, 1, 1, 0, np.nan])
    test_true(
        'mesh_preplot Voronoi x values',
        np.array_equal(mesh['plot']['vor_a'], expected_x, equal_nan=True),
        'mesh_preplot preserves each cell boundary and its NaN separator',
    )
    test_true(
        'mesh_preplot Voronoi y values',
        np.array_equal(mesh['plot']['vor_b'], expected_y, equal_nan=True),
        'mesh_preplot preserves y coordinates for heterogeneous cells',
    )

    # Preserve the empty-tessellation output shape
    empty_mesh = copy.deepcopy(mesh)
    empty_mesh['vor']['cells'] = []
    empty_mesh = mesh_preplot(empty_mesh)
    test_true(
        'mesh_preplot empty Voronoi arrays',
        empty_mesh['plot']['vor_a'].shape == (0,) and empty_mesh['plot']['vor_b'].shape == (0,),
        'empty tessellations retain the original empty matrix shape',
    )

    # Plot two active concentration bars and leave the third inactive
    spin_system: dict = {}
    spin_system['mesh'] = copy.deepcopy(mesh)
    spin_system['mesh']['zext'] = np.array([-1, 1])
    concentrations = np.array([1.0, -0.5, 0.0])
    fig = plt.figure(visible=False)
    conc_plot(spin_system, concentrations)
    patch_obj = _findobj_poly3d(fig)
    vertex_counts = [_patch_vertices(obj).shape[0] for obj in patch_obj]
    side_patch = [obj for obj, count in zip(patch_obj, vertex_counts) if count == 14]
    cap_patches = [obj for obj, count in zip(patch_obj, vertex_counts) if count == 7]
    cap_a_vertices = _patch_vertices(cap_patches[0])
    if np.any(cap_a_vertices[:, 2]):
        top_patch = cap_patches[0]
        bottom_patch = cap_patches[1]
    else:
        top_patch = cap_patches[1]
        bottom_patch = cap_patches[0]

    # Check cap geometry, connectivity, and per-cell colours
    expected_cap_vertices = np.vstack(
        [
            np.column_stack([vertices[cells[0], :], np.ones(3)]),
            np.column_stack([vertices[cells[1], :], -0.5 * np.ones(4)]),
        ]
    )
    # fmt: off
    expected_cap_faces = np.array([[1, 2, 3, 1, np.nan],
                                   [4, 5, 6, 7, 4]])
    # fmt: on
    test_true(
        'conc_plot patch partition',
        len(side_patch) == 1 and len(cap_patches) == 2,
        'conc_plot creates one side patch and two cap patches',
    )
    test_close(
        'conc_plot top vertices',
        _patch_vertices(top_patch),
        expected_cap_vertices,
        1e-12,
        1e-12,
        'top cap vertices preserve active cell order and concentrations',
    )
    test_true(
        'conc_plot cap faces',
        np.array_equal(_patch_faces(top_patch), expected_cap_faces, equal_nan=True),
        'cap connectivity closes each heterogeneous Voronoi cell',
    )
    test_close(
        'conc_plot bottom vertices',
        _patch_vertices(bottom_patch),
        np.column_stack([expected_cap_vertices[:, 0:2], np.zeros(7)]),
        1e-12,
        1e-12,
        'bottom caps reuse the active cell geometry at zero height',
    )
    test_close(
        'conc_plot cap colours',
        _patch_facevertexcdata(top_patch),
        0.5 * np.ones((2, 3)),
        1e-12,
        1e-12,
        'neutral colours are retained for each active cap',
    )

    # Check side geometry, connectivity, and per-face colours
    expected_side_vertices = np.vstack(
        [
            np.column_stack([vertices[cells[0], :], np.ones(3)]),
            np.column_stack([vertices[cells[0], :], np.zeros(3)]),
            np.column_stack([vertices[cells[1], :], -0.5 * np.ones(4)]),
            np.column_stack([vertices[cells[1], :], np.zeros(4)]),
        ]
    )
    # fmt: off
    expected_side_faces = np.array([[1, 2, 5, 4, 1], [2, 3, 6, 5, 2], [3, 1, 4, 6, 3],
                                    [7, 8, 12, 11, 7], [8, 9, 13, 12, 8],
                                    [9, 10, 14, 13, 9], [10, 7, 11, 14, 10]])
    # fmt: on
    test_close(
        'conc_plot side vertices',
        _patch_vertices(side_patch[0]),
        expected_side_vertices,
        1e-12,
        1e-12,
        'side vertices retain paired top and bottom cell boundaries',
    )
    test_close(
        'conc_plot side faces',
        _patch_faces(side_patch[0]),
        expected_side_faces,
        1e-12,
        1e-12,
        'side connectivity closes every wall without cross-cell indices',
    )
    test_close(
        'conc_plot side colours',
        _patch_facevertexcdata(side_patch[0]),
        0.5 * np.ones((7, 3)),
        1e-12,
        1e-12,
        'each side face retains its source cell colour',
    )

    # Check cap areas against the active Voronoi cell areas
    top_vertices = _patch_vertices(top_patch)
    top_faces = _patch_faces(top_patch)
    cap_areas = np.zeros(top_faces.shape[0])
    for n in range(top_faces.shape[0]):
        face_idx = top_faces[n, np.isfinite(top_faces[n, :])]
        face_idx = face_idx[:-1]
        face_xy = top_vertices[face_idx.astype(int) - 1, 0:2]
        cap_areas[n] = _polyarea(face_xy[:, 0], face_xy[:, 1])
    expected_areas = np.array(
        [
            _polyarea(vertices[cells[0], 0], vertices[cells[0], 1]),
            _polyarea(vertices[cells[1], 0], vertices[cells[1], 1]),
        ]
    )
    test_close(
        'conc_plot cap areas',
        cap_areas,
        expected_areas,
        1e-12,
        1e-12,
        'projected cap areas preserve active Voronoi cell areas',
    )

    # Check side-wall areas against perimeter times extrusion height
    side_vertices = _patch_vertices(side_patch[0])
    side_faces = _patch_faces(side_patch[0])
    side_areas = np.zeros(side_faces.shape[0])
    for n in range(side_faces.shape[0]):
        face_xyz = side_vertices[side_faces[n, 0:4].astype(int) - 1, :]
        side_areas[n] = np.linalg.norm(np.cross(face_xyz[1, :] - face_xyz[0, :], face_xyz[3, :] - face_xyz[0, :]))
    exp_wall_area = 0.0
    for n in range(2):
        cell_xy = vertices[cells[n], :]
        edge_xy = np.diff(np.vstack([cell_xy, cell_xy[0:1, :]]), n=1, axis=0)
        exp_wall_area = exp_wall_area + float(np.abs(concentrations[n]) * np.sum(np.sqrt(np.sum(edge_xy**2, axis=1))))
    test_close(
        'conc_plot wall area',
        np.sum(side_areas),
        exp_wall_area,
        1e-12,
        1e-12,
        'side walls have perimeter times extrusion height area',
    )
    plt.close(fig)


def local_plot_system() -> dict:
    """Provide the minimal fields used by plotting utilities."""

    # Provide the minimal fields used by plotting utilities
    spin_system: dict = {'comp': {}, 'inter': {}, 'sys': {}}
    spin_system['comp']['isotopes'] = ['1H', '13C', '15N']
    spin_system['inter']['magnet'] = 14.1
    spin_system['sys']['disable'] = []
    spin_system['sys']['output'] = 'hush'

    return spin_system


def local_spectrum_2d(nrows: int, ncols: int) -> np.ndarray:
    """Build smooth positive and negative peaks without random numbers."""

    # Build smooth positive and negative peaks without random numbers
    row_grid, col_grid = np.meshgrid(np.linspace(-1, 1, nrows), np.linspace(-1, 1, ncols), indexing='ij')
    pos_peak = np.exp(-8 * ((row_grid - 0.30) ** 2 + (col_grid + 0.20) ** 2))
    neg_peak = 0.75 * np.exp(-10 * ((row_grid + 0.25) ** 2 + (col_grid - 0.35) ** 2))

    return pos_peak - neg_peak


def local_cleanup(old_visibility: str) -> None:
    """Restore figure state after success or failure."""

    # Restore figure state after success or failure
    plt.close('all')
    matplotlib.use(old_visibility, force=True)


def _findobj_colourbar(fig: Figure) -> list:
    """The figure's colour bars, most recently created first."""

    # matplotlib hangs the colour bar off the mappable it was built from
    colour_objs: list = []
    for axes_obj in reversed(fig.axes):
        for mappable in list(axes_obj.images) + list(axes_obj.collections):
            colour_obj = getattr(mappable, 'colorbar', None)
            if colour_obj is not None and colour_obj not in colour_objs:
                colour_objs.append(colour_obj)

    return colour_objs


def _findobj_axes(fig: Figure) -> list:
    """The figure's axes other than colour bars, most recently created first."""

    # matplotlib keeps a colour bar as an axes, which the checks do not count as one
    colourbar_axes = [id(colour_obj.ax) for colour_obj in _findobj_colourbar(fig)]

    # The checks index the children of a figure most recently created first
    return [axes_obj for axes_obj in reversed(fig.axes) if id(axes_obj) not in colourbar_axes]


def _findobj_line(fig: Figure) -> list:
    """The figure's lines, most recently created first."""

    # Walk the axes and their lines in reverse creation order
    line_objs: list = []
    for axes_obj in _findobj_axes(fig):
        line_objs.extend(reversed(list(axes_obj.lines)))

    return line_objs


def _findobj_legend(fig: Figure) -> list:
    """The figure's legends, most recently created first."""

    # A matplotlib axes carries at most one legend, a figure any number
    legend_objs: list = list(reversed(fig.legends))
    for axes_obj in _findobj_axes(fig):
        legend_obj = axes_obj.get_legend()
        if legend_obj is not None:
            legend_objs.append(legend_obj)

    return legend_objs


def _findobj_image(fig: Figure) -> list:
    """The figure's images, most recently created first."""

    # Walk the axes and their images in reverse creation order
    image_objs: list = []
    for axes_obj in _findobj_axes(fig):
        image_objs.extend(reversed(list(axes_obj.images)))

    return image_objs


def _findobj_contour(fig: Figure) -> list:
    """The figure's contour sets, most recently created first."""

    # A matplotlib contour set is a single collection artist
    contour_objs: list = []
    for axes_obj in _findobj_axes(fig):
        contour_objs.extend(obj for obj in reversed(list(axes_obj.collections)) if isinstance(obj, ContourSet))

    return contour_objs


# DIV: 5ec0a930c05d98e78aab86
def _findobj_poly3d(fig: Figure) -> list:
    """The figure's patches and surfaces on three-dimensional axes, most recently created first."""

    # Patches and surfaces are both drawn as a Poly3DCollection
    poly_objs: list = []
    for axes_obj in _findobj_axes(fig):
        poly_objs.extend(obj for obj in reversed(list(axes_obj.collections)) if isinstance(obj, Poly3DCollection))

    return poly_objs


# DIV: e3f8e82c3ec7b2903e6ca3
def _patch_vertices(patch_obj: Poly3DCollection) -> np.ndarray:
    """The vertex list, as kept on the collection by the function that drew it."""

    # Read the vertex list the polygons were drawn from
    return np.asarray(patch_obj.vertices, dtype=float)


def _patch_faces(patch_obj: Poly3DCollection) -> np.ndarray:
    """The face index, as kept on the collection by the function that drew it."""

    # Read the one-based face index the polygons were drawn from
    return np.asarray(patch_obj.faces, dtype=float)


def _patch_facevertexcdata(patch_obj: Poly3DCollection) -> np.ndarray:
    """The face colours, as kept on the collection by the function that drew it."""

    # Read the face colours in the order the polygons were given
    return np.asarray(patch_obj.face_vertex_cdata, dtype=float)


def _polyarea(x_coords: np.ndarray, y_coords: np.ndarray) -> float:
    """The shoelace area of a simple polygon."""

    # Roll the coordinates by one vertex to form the shoelace pairs
    x_next = np.roll(x_coords, -1)
    y_next = np.roll(y_coords, -1)

    return 0.5 * float(np.abs(np.sum(x_coords * y_next - x_next * y_coords)))
