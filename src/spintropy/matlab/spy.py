"""
Plots the sparsity pattern of a matrix as MATLAB's spy draws it. Syntax:

    spy(matrix)

Parameters:

    matrix  - a two-dimensional numpy array, numeric or logical, or a
              scipy sparse matrix or array; an element is drawn when it
              is not zero, NaN and Inf among them, and a complex one
              when either of its parts is not zero

Outputs:

    the pattern is drawn into the current axes, made with its figure
    when there is none, and nothing is returned

The element in row i and column j, both counted from one, is drawn as a
point marker at x = j and y = i. The x axis runs from 0 to the number of
columns plus one, and the y axis from 0 to the number of rows plus one,
row one at the top. The plot box is as wide and as tall as those two
ranges are long, until one is ten times the other, and it keeps that
ratio of ten for any matrix more elongated still. The x axis is labelled
nz = N, where N is the number of elements drawn. The marks are dots
whose size depends on the larger dimension of the matrix alone, from
14/3 pt across up to 50, smaller in steps of a third of a point, to 4/3
pt from 684 up.

This is what MATLAB R2025b's spy(S) was measured drawing, on square
and oblong, sparse and full, empty and all-zero matrices. The colour
and the fill of the marks are matplotlib's. Unlike MATLAB's spy, which
replaces what the axes hold unless hold is on, this function adds the
pattern to what the axes already hold.

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://www.mathworks.com/help/matlab/ref/spy.html

"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from scipy import sparse

# The size MATLAB R2025b gives the marks, by the smallest larger dimension of the matrix from which it holds
# fmt: off
_MARKER_SIZES = ((0, 14), (51, 13), (68, 12), (91, 11), (121, 10), (162, 9),
                 (216, 8), (288, 7), (384, 6), (513, 5), (684, 4))
# fmt: on

# The width of the plot box over its height, or its height over its width, at most
_LARGEST_BOX_RATIO = 10.0


def spy(matrix: np.ndarray | sparse.spmatrix | sparse.sparray) -> None:
    """Draws the sparsity pattern of a matrix into the current axes, as MATLAB's spy does.

    Parameters
    ----------
    matrix : numpy.ndarray or scipy sparse matrix or array
        A two-dimensional matrix, numeric or logical.
    """

    # Check consistency
    _grumble(matrix)

    # The rows and the columns of the elements that are not zero, in MATLAB's column-major order
    n_rows, n_cols = matrix.shape
    rows, cols, _ = sparse.find(matrix)
    order = np.lexsort((rows, cols))
    rows = rows[order]
    cols = cols[order]

    # The size of the marks, from the larger dimension alone
    larger_dimension = max(n_rows, n_cols)
    marker_size = [size for smallest, size in _MARKER_SIZES if larger_dimension >= smallest][-1]

    # The current axes, made with their figure when there are none
    # DIV: 9911350c0f20666a53ea1e
    axes = plt.gca()

    # One dot per element, at its column and its row counted from one, a third of the marker size across
    # DIV: 530d3747c9836f22fec24a
    axes.plot(cols + 1, rows + 1, linestyle='none', marker='.', markersize=2 * marker_size / 3, markeredgewidth=0)

    # The axes one past the last column and the last row, row one at the top
    axes.set_xlim(0, n_cols + 1)
    axes.set_ylim(0, n_rows + 1)
    axes.yaxis.set_inverted(True)

    # The plot box in the proportion of the two ranges, within ten to one either way
    box_ratio = (n_rows + 1) / (n_cols + 1)
    axes.set_box_aspect(min(max(box_ratio, 1 / _LARGEST_BOX_RATIO), _LARGEST_BOX_RATIO))

    # The count of the elements drawn, under the x axis
    # DIV: 5d3d0aee3aaaa43a847806
    axes.set_xlabel(f'nz = {rows.size}')


def _grumble(matrix) -> None:
    """Consistency enforcement for spy."""

    # A numpy array or a scipy sparse matrix
    if not (isinstance(matrix, np.ndarray) or sparse.issparse(matrix)):
        raise ValueError('matrix must be a numpy array or a scipy sparse matrix or array.')

    # Two dimensions
    if matrix.ndim != 2:
        raise ValueError('matrix must have two dimensions.')

    # Numbers or logicals
    if not (np.issubdtype(matrix.dtype, np.number) or np.issubdtype(matrix.dtype, np.bool_)):
        raise ValueError('matrix must be numeric or logical.')
