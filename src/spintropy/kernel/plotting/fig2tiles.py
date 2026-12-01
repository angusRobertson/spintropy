"""
Combines figure files into a single tiled figure. Each file must
contain a pickled matplotlib Figure object, and its name must end
in .fig. Syntax:

    fig_obj, tile_obj = fig2tiles(fig_files, fig_size)

Parameters:

    fig_files - two-dimensional nested list (rows of columns) of
                character strings containing *.fig file names; a
                flat list is treated as a single row

    fig_size  - width and height of the merged figure in scr-
                een pixels, a two-element sequence

Outputs:

    fig_obj  - handle of the new figure

    tile_obj - handle of the tiled layout object

Note: tile geometry is measured at the moment the layout is cre-
      ated, and so the figure must already have its final size at
      that point; that is why the size is a mandatory argument
      rather than something the caller sets afterwards.

Note: panel letters drawn by kletter in the source figures are
      re-applied to the retiled axes, so that their offsets from
      the plot box edges are those of kletter.

Translated from fig2tiles.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=fig2tiles.m

"""

from __future__ import annotations

import gc
import os
import pickle

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec, SubplotSpec
from matplotlib.text import Text
from matplotlib.transforms import ScaledTranslation, TransformNode

from spintropy import kfigure, kletter


def fig2tiles(fig_files: list[list[str]] | list[str], fig_size: list | tuple | np.ndarray) -> tuple[Figure, GridSpec]:
    """Combines pickled figure files into a single tiled figure."""

    # Check consistency
    _grumble(fig_files, fig_size)

    # A flat list is a single row
    # DIV: bfc751b95a217145ba8105
    fig_grid = _as_grid(fig_files)

    # Get the tile grid size
    tile_rows = len(fig_grid)
    tile_cols = len(fig_grid[0])
    n_tiles = tile_rows * tile_cols

    # Map nested list entries to tiled layout positions, walking the
    # cells in column-major order
    tile_nums = np.zeros(n_tiles, dtype=int)
    files_flat = []
    for n in range(n_tiles):
        row_num = n % tile_rows
        col_num = n // tile_rows
        tile_nums[n] = row_num * tile_cols + col_num
        files_flat.append(fig_grid[row_num][col_num])

    # Create the new figure off the screen at the size requested
    # DIV: 1004f9ee6053462c9aa09d
    fig_dpi = plt.rcParams['figure.dpi']
    size_pixels = np.asarray(fig_size).ravel()
    fig_width = int(size_pixels[0])
    fig_height = int(size_pixels[1])
    fig_obj = kfigure(figsize=(fig_width / fig_dpi, fig_height / fig_dpi), dpi=fig_dpi)

    # Create a loose tiled layout
    # DIV: 8c737d50b87124b61e5264
    tile_obj = fig_obj.add_gridspec(tile_rows, tile_cols)

    # Allocate all outer tiles
    tile_axes = []
    tile_pos = np.zeros((n_tiles, 4))
    for n in range(n_tiles):
        tile_axes.append(fig_obj.add_subplot(tile_obj[int(tile_nums[n])]))
        tile_axes[n].set_visible(False)

    # Record outer tile positions
    fig_obj.canvas.draw()
    for n in range(n_tiles):
        tile_pos[n, :] = tile_axes[n].get_subplotspec().get_position(fig_obj).bounds

    # Import saved figures
    for n in range(n_tiles):
        # Open source figure without displaying it
        with open(files_flat[n], 'rb') as fig_file:
            src_fig = pickle.load(fig_file)

        # A later change of the merged figure must reach every loaded transform
        _renew_parent_keys()

        try:
            # Collect source figure children
            src_axes_all = list(src_fig.axes)
            src_extras = (
                list(src_fig.legends)
                + list(src_fig.texts)
                + list(src_fig.images)
                + list(src_fig.lines)
                + list(src_fig.patches)
                + list(src_fig.artists)
            )

            # Reject empty figures
            if len(src_axes_all) + len(src_extras) == 0:
                raise ValueError('source figure contains no graphics objects.')

            # Separate colourbar axes from chart axes
            # DIV: 0a96732223c6df776bf378
            chart_axes = [axes for axes in src_axes_all if axes.get_label() != '<colorbar>']
            cbar_axes = [axes for axes in src_axes_all if axes.get_label() == '<colorbar>']

            # Collect source tiled layouts, which are the root gridspecs of the chart axes
            # DIV: 14b561f6492900ef29aee7
            src_tiles = []
            for axes in chart_axes:
                subplot_spec = axes.get_subplotspec()
                if subplot_spec is not None:
                    root_gs = subplot_spec.get_topmost_subplotspec().get_gridspec()
                    if root_gs not in src_tiles:
                        src_tiles.append(root_gs)

            # Collect top-level source axes, which are the chart axes placed by raw position
            src_axes = [axes for axes in chart_axes if axes.get_subplotspec() is None]

            # Copy tiled figures directly into the outer layout
            if len(src_tiles) == 1:
                tile_axes[n].remove()
                _regraft_layout(src_tiles[0], tile_obj[int(tile_nums[n])], chart_axes + cbar_axes, fig_obj)
                for axes in chart_axes + cbar_axes:
                    if axes.get_figure(root=False) is not fig_obj:
                        _move_axes_to_rect(axes, fig_obj, tile_pos[n, :])
                tile_found = True
            else:
                tile_found = False

            # Process figures without a single source tiled layout
            if not tile_found:
                # Copy non-axes chart objects directly: multiple source
                # layouts are stacked into the destination tile
                if len(src_axes) == 0:
                    tile_axes[n].remove()
                    tile_found = False
                    for root_gs in src_tiles:
                        _regraft_layout(root_gs, tile_obj[int(tile_nums[n])], chart_axes + cbar_axes, fig_obj)
                        tile_found = True
                    for axes in cbar_axes:
                        if axes.get_figure(root=False) is not fig_obj:
                            _move_axes_to_rect(axes, fig_obj, tile_pos[n, :])
                else:
                    # Measure source axes positions; matplotlib exposes no
                    # outer position without a renderer, so the plot box
                    # stands in for both position arrays
                    # DIV: f0f85c2468d31700dfd7f5
                    axis_pos = np.zeros((len(src_axes), 4))
                    plot_pos = np.zeros((len(src_axes), 4))
                    for k, axes in enumerate(src_axes):
                        axis_pos[k, :] = axes.get_position().bounds
                        plot_pos[k, :] = axes.get_position().bounds

                    # Detect overlaid source axes
                    pos_tol = np.sqrt(np.finfo(float).eps)
                    overlap_found = False
                    for k in range(len(src_axes)):
                        for m in range(k + 1, len(src_axes)):
                            hor_ovlp = min(plot_pos[k, 0] + plot_pos[k, 2], plot_pos[m, 0] + plot_pos[m, 2]) - max(
                                plot_pos[k, 0], plot_pos[m, 0]
                            )
                            ver_ovlp = min(plot_pos[k, 1] + plot_pos[k, 3], plot_pos[m, 1] + plot_pos[m, 3]) - max(
                                plot_pos[k, 1], plot_pos[m, 1]
                            )
                            if (hor_ovlp > pos_tol) and (ver_ovlp > pos_tol):
                                overlap_found = True

                    # Preserve overlaid axes at their relative positions inside the
                    # tile rectangle, in normalised figure coordinates that follow resizing
                    # DIV: aacbd7031efbcc6d035a9c
                    if overlap_found:
                        for axes in src_axes_all:
                            _move_axes_to_rect(axes, fig_obj, tile_pos[n, :])
                        tile_found = True
                    else:
                        # Locate source axes centres
                        axis_centre = np.column_stack(
                            (axis_pos[:, 0] + axis_pos[:, 2] / 2, axis_pos[:, 1] + axis_pos[:, 3] / 2)
                        )

                        # Seed row and column grids
                        col_grid = _uniquetol(axis_centre[:, 0])
                        row_grid = _uniquetol(axis_centre[:, 1])

                        # Refine columns from the densest source row
                        row_nums = np.zeros(len(src_axes), dtype=int)
                        for k in range(len(src_axes)):
                            row_nums[k] = int(np.argmin(np.abs(row_grid - axis_centre[k, 1])))
                        row_count = np.zeros(len(row_grid), dtype=int)
                        for k in range(len(row_grid)):
                            row_count[k] = int(np.sum(row_nums == k))
                        best_row = int(np.argmax(row_count))
                        max_cols = int(row_count[best_row])
                        if max_cols > 1:
                            col_grid = np.sort(axis_centre[row_nums == best_row, 0])

                        # Refine rows from the densest source column
                        col_nums = np.zeros(len(src_axes), dtype=int)
                        for k in range(len(src_axes)):
                            col_nums[k] = int(np.argmin(np.abs(col_grid - axis_centre[k, 0])))
                        col_count = np.zeros(len(col_grid), dtype=int)
                        for k in range(len(col_grid)):
                            col_count[k] = int(np.sum(col_nums == k))
                        best_col = int(np.argmax(col_count))
                        max_rows = int(col_count[best_col])
                        if max_rows > 1:
                            row_grid = np.sort(axis_centre[col_nums == best_col, 1])

                        # Create a nested layout for this source figure
                        tile_axes[n].remove()
                        nest_obj = tile_obj[int(tile_nums[n])].subgridspec(len(row_grid), len(col_grid))

                        # Put moved axes into matching nested tiles
                        for k, axes in enumerate(src_axes):
                            col_hits = np.nonzero(
                                (col_grid >= axis_pos[k, 0] - pos_tol)
                                & (col_grid <= axis_pos[k, 0] + axis_pos[k, 2] + pos_tol)
                            )[0]
                            row_hits = np.nonzero(
                                (row_grid >= axis_pos[k, 1] - pos_tol)
                                & (row_grid <= axis_pos[k, 1] + axis_pos[k, 3] + pos_tol)
                            )[0]
                            if col_hits.size == 0:
                                col_hits = np.array([np.argmin(np.abs(col_grid - axis_centre[k, 0]))])
                            if row_hits.size == 0:
                                row_hits = np.array([np.argmin(np.abs(row_grid - axis_centre[k, 1]))])
                            col_idx = int(col_hits.min())
                            row_idx = len(row_grid) - int(row_hits.max()) - 1
                            col_span = int(col_hits.max()) - col_idx + 1
                            row_span = int(row_hits.max()) - int(row_hits.min()) + 1
                            _move_axes(axes, fig_obj)
                            axes.set_subplotspec(nest_obj[row_idx : row_idx + row_span, col_idx : col_idx + col_span])

                        # Move the axes not yet placed, colourbars among them, along with the tile
                        # DIV: 5e4ff08c5232f90710ec56
                        for axes in chart_axes + cbar_axes:
                            if axes.get_figure(root=False) is not fig_obj:
                                _move_axes_to_rect(axes, fig_obj, tile_pos[n, :])

                        # Confirm that source axes were placed
                        tile_found = True

            # Bring figure-level annotation artists along
            _adopt_extras(src_extras, src_fig, fig_obj, tile_pos[n, :])

            # Moved artists take their fixed-point offsets from the destination's dpi
            _rebase_offsets(src_fig, fig_obj)

            # Reject unsupported source figures
            if not tile_found:
                raise ValueError('source figure contains no tile-capable graphics objects.')

            # Colour maps travel with the moved artists, so none needs restoring
            # DIV: 2723cfc55094b0fcb15356

        except Exception:
            # Delete the source and the incomplete destination figure
            plt.close(src_fig)
            plt.close(fig_obj)

            # Rethrow the error
            raise

        # Delete the invisible source figure
        plt.close(src_fig)

    # Update layout geometry
    fig_obj.canvas.draw()

    # Re-apply panel letters to the retiled axes
    # DIV: d53714dc9bae8711f3d500
    lbl_objs = fig_obj.findobj(match=lambda artist: isinstance(artist, Text) and artist.get_gid() == 'kletter')
    plt.figure(fig_obj)
    for label_obj in lbl_objs:
        letter_label = label_obj.get_text()
        label_axes = label_obj.axes
        if label_axes in fig_obj.axes:
            fig_obj.sca(label_axes)
        label_obj.remove()
        kletter(letter_label, ax=label_axes)

    # The figure is not fitted to the screen, and its visibility is left as it is
    # DIV: dc276cf64de4ffb88e5cba

    return fig_obj, tile_obj


def _as_grid(fig_files: list[list[str]] | list[str]) -> list[list[str]]:
    """Returns the nested-list form, treating a flat list as a single row."""

    # A flat list of strings is a single row
    if all(isinstance(element, str) for element in fig_files):
        return [[str(element) for element in fig_files]]
    return [[str(element) for element in row] for row in fig_files]


def _uniquetol(values: np.ndarray) -> np.ndarray:
    """Sorted unique values under MATLAB's default uniquetol clustering."""

    # Sort the values and set the default absolute tolerance
    values = np.sort(np.asarray(values, dtype=float).ravel())
    tol = 1e-6 * np.max(np.abs(values))

    # Greedy anchored clustering from the smallest value up
    anchors: list[float] = []
    for value in values:
        if (not anchors) or (value - anchors[-1] > tol):
            anchors.append(float(value))
    return np.array(anchors)


def _move_axes(axes: Axes, dest_fig: Figure) -> None:
    """Re-parents an axes and everything inside it into the destination figure."""

    # Detach from the source figure, which clears the axes' own figure and its reference to itself
    axes.remove()
    axes.axes = axes

    # Every artist inside, inset axes included, belongs to the destination from here on;
    # the axes comes first, because walking its axis can build the ticks it has not built yet
    # DIV: 98b0e1ffca8ca789e1f774
    axes._parent_figure = dest_fig
    for artist in axes.findobj():
        artist._parent_figure = dest_fig
        if isinstance(artist, Axes):
            _rebase_axes_box(artist, dest_fig)

    # Attach to the destination
    dest_fig.add_axes(axes)


def _rebase_axes_box(axes: Axes, dest_fig: Figure) -> None:
    """Points an axes' box at the destination figure, keeping every transform built on the box."""

    # The transforms of the axes and of its artists all hang off this one object
    axes_box = axes.bbox
    axes_box._transform = dest_fig.transSubfigure
    axes_box.set_children(dest_fig.transSubfigure)
    axes_box.invalidate()


def _renew_parent_keys() -> None:
    """Holds each live transform's parents under their present ids; a pickle leaves the ids they had when saved."""

    # A new transform on one of the old addresses would otherwise take that parent's place
    # DIV: 7c31e0a94bd2f6581ea3c7
    for node in gc.get_objects():
        if isinstance(node, TransformNode):
            parents = [parent_ref() for parent_ref in node._parents.values()]
            node._parents.clear()
            for parent in parents:
                if parent is not None:
                    parent.set_children(node)


def _rebase_offsets(src_fig: Figure, dest_fig: Figure) -> None:
    """Points the fixed-point offsets of the moved artists at the destination figure's dpi."""

    # Tick pads, title offsets and the like scale with the dpi of the figure that made them
    for parent_ref in list(src_fig.dpi_scale_trans._parents.values()):
        dependent = parent_ref()
        if isinstance(dependent, ScaledTranslation):
            dependent._scale_trans = dest_fig.dpi_scale_trans
            dependent.set_children(dest_fig.dpi_scale_trans)
            dependent.invalidate()


def _move_axes_to_rect(axes: Axes, dest_fig: Figure, rect: np.ndarray) -> None:
    """Moves an axes, mapping its normalised position into a rectangle."""

    # Record the source-figure position before detaching
    x_pos, y_pos, width, height = axes.get_position().bounds

    # Re-parent the axes and remap its position into the rectangle
    _move_axes(axes, dest_fig)
    axes.set_position((rect[0] + x_pos * rect[2], rect[1] + y_pos * rect[3], width * rect[2], height * rect[3]))


def _regraft_spec(subplot_spec: SubplotSpec, gs_map: dict) -> SubplotSpec:
    """Rebuilds a subplot spec chain onto the destination layout."""

    # Rebuild the parent chain of any nested gridspec not yet mapped
    src_gs = subplot_spec.get_gridspec()
    if src_gs not in gs_map:
        parent_spec = _regraft_spec(src_gs._subplot_spec, gs_map)
        gs_map[src_gs] = GridSpecFromSubplotSpec(
            src_gs.nrows,
            src_gs.ncols,
            parent_spec,
            width_ratios=src_gs.get_width_ratios(),
            height_ratios=src_gs.get_height_ratios(),
        )

    # Reproduce the row and column spans on the rebuilt gridspec
    rows = subplot_spec.rowspan
    cols = subplot_spec.colspan
    return gs_map[src_gs][rows.start : rows.stop, cols.start : cols.stop]


def _regraft_layout(root_gs: GridSpec, dest_spec: SubplotSpec, axes_list: list[Axes], dest_fig: Figure) -> None:
    """Nests a source layout into a destination tile and moves its axes."""

    # Rebuild the root gridspec inside the destination tile
    gs_map = {
        root_gs: GridSpecFromSubplotSpec(
            root_gs.nrows,
            root_gs.ncols,
            dest_spec,
            width_ratios=root_gs.get_width_ratios(),
            height_ratios=root_gs.get_height_ratios(),
        )
    }

    # Move every axes of this layout onto its rebuilt spec
    for axes in axes_list:
        subplot_spec = axes.get_subplotspec()
        if (subplot_spec is not None) and (subplot_spec.get_topmost_subplotspec().get_gridspec() is root_gs):
            new_spec = _regraft_spec(subplot_spec, gs_map)
            _move_axes(axes, dest_fig)
            axes.set_subplotspec(new_spec)


def _adopt_extras(artists: list, src_fig: Figure, dest_fig: Figure, rect: np.ndarray) -> None:
    """Moves figure-level artists, remapping figure-fraction text positions."""

    for artist in artists:
        # Figure-fraction text positions are remapped into the rectangle
        transform = artist.get_transform()
        remap = isinstance(artist, Text) and (transform is src_fig.transFigure or transform is src_fig.transSubfigure)
        if remap:
            x_pos, y_pos = artist.get_position()

        # Re-parent the artist into the destination figure
        artist.remove()
        dest_fig.add_artist(artist)
        if remap:
            artist.set_transform(dest_fig.transSubfigure)
            artist.set_position((rect[0] + x_pos * rect[2], rect[1] + y_pos * rect[3]))


def _grumble(fig_files: list[list[str]] | list[str], fig_size: list | tuple | np.ndarray) -> None:
    """Consistency enforcement."""

    # fig_size must be a row vector of two positive, finite whole numbers
    size_message = 'fig_size must be a row vector of two positive whole numbers.'
    if not isinstance(fig_size, (list, tuple, np.ndarray)):
        raise ValueError(size_message)
    try:
        size_array = np.asarray(fig_size)
    except ValueError:
        raise ValueError(size_message) from None
    if (
        (not np.issubdtype(size_array.dtype, np.number))
        or np.iscomplexobj(size_array)
        or (size_array.ndim > 1)
        or (size_array.size != 2)
        or bool(np.any(size_array < 1))
        or bool(np.any(~np.isfinite(size_array)))
        or bool(np.any(np.mod(size_array, 1) != 0))
    ):
        raise ValueError(size_message)

    # fig_files must be a non-empty list
    if (not isinstance(fig_files, list)) or (len(fig_files) == 0):
        raise ValueError('fig_files must be a non-empty two-dimensional cell array of file names.')

    # A flat list of strings is a single row
    if all(isinstance(element, str) for element in fig_files):
        grid: list = [fig_files]
    else:
        grid = list(fig_files)

    # The rows must be non-empty lists of equal length
    if (
        (not all(isinstance(row, list) for row in grid))
        or any(len(row) == 0 for row in grid)
        or (len({len(row) for row in grid}) != 1)
    ):
        raise ValueError('fig_files must be a non-empty two-dimensional cell array of file names.')

    # Check the elements in column-major order
    tile_rows = len(grid)
    tile_cols = len(grid[0])
    for n in range(tile_rows * tile_cols):
        element = grid[n % tile_rows][n // tile_rows]
        if (not isinstance(element, str)) or (len(element) == 0):
            raise ValueError('elements of fig_files must be character strings.')
        if (len(element) < 5) or (element[-4:].lower() != '.fig'):
            raise ValueError('elements of fig_files must be *.fig file names.')
        if not os.path.isfile(element):
            raise ValueError('all files listed in fig_files must exist.')
