"""
Builds JCAMP blocks from sampled magnetic resonance arrays. Syntax:

    blocks = jcamp_grid(axes, signal, units, names, block)

Parameters:

    axes   - list of finite real floating-point column vectors (numpy
             arrays of shape (N,) or (N, 1)), in array dimension order;
             one to three dimensions

    signal - floating-point numpy array with signal.shape[n] equal to
             the length of axes[n]; a 1D signal is a column, of shape
             (N,) or (N, 1). Alternatively, a dict of such arrays,
             e.g. pos/neg, cos/sin, or pos_pos/...; all component
             arrays must have the declared shape

    units  - list of JCAMP axis unit strings, one per dimension

    names  - list of ASCII axis names, one per dimension

    block  - dict containing 'title', 'type', and 'metadata'

Outputs:

    blocks - list of writer-ready blocks; named signal components
             become separate linked blocks, identified by their names

Arrays are sliced along dimension 0. Other dimensions become page
coordinates, the second dimension running fastest. Real and imaginary
values retain their signs; no FFT, quadrature recombination,
conjugation, or normalisation is performed. This is the shared
array-to-page translation used by the wrappers.

With more than one axis the signal must carry every dimension it
declares: a one-dimensional array of several points is refused, because
it is neither the column (N, 1) nor the row (1, N). A dimension past
the end of the shape has length one. A signal that is a single column
of several points, shape (N, 1), gives pages whose ordinates are rows,
which the writer refuses; a row, shape (1, N), gives N pages of one
point each.

Translated from jcamp_grid.m

MATLAB implementation author(s):

    talos@spindynamics.org

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from typing import Any

import numpy as np


def jcamp_grid(axes: list, signal: np.ndarray | dict, units: list, names: list, block: dict) -> list:
    """Translate sampled arrays into blocks for the JCAMP writer.

    Parameters
    ----------
    axes : list
        One to three finite real floating-point columns, in array
        dimension order.
    signal : np.ndarray or dict
        A floating-point array whose shape matches the axes, or a dict
        of such arrays, one per named component.
    units : list
        One JCAMP unit string per axis.
    names : list
        One ASCII axis name per axis.
    block : dict
        The 'title', 'type' and 'metadata' shared by every block.

    Returns
    -------
    blocks : list
        One writer-ready block dict per signal component.
    """

    # Check consistency
    _grumble(axes, signal, units, names, block)

    # Separate named quadrature or receiver components without recombination
    if isinstance(signal, dict):
        channels = list(signal.keys())
        signals = list(signal.values())
    else:
        channels = ['']
        signals = [signal]
    blocks = []

    # Translate each array into a trace or coordinate-labelled pages
    for n in range(len(signals)):
        current = dict(block)
        values = signals[n]
        if channels[n] != '':
            current['title'] = block['title'] + '/' + channels[n]
            current['metadata'] = current['metadata'] + [['$SPINACH COMPONENT', channels[n]]]
        if len(axes) == 1:
            current['x'] = axes[0]
            current['y'] = values
            current['xunits'] = units[0]
            current['yunits'] = 'ARBITRARY UNITS'
            current['xname'] = names[0]
            current['yname'] = 'Signal'
        else:
            # Declare physical coordinates and ordinate components
            symbols = ['X' + str(k + 1) for k in range(len(axes))]
            variables = [
                {'name': names[k], 'symbol': symbols[k], 'type': 'INDEPENDENT', 'units': units[k]}
                for k in range(len(axes))
            ]
            # DIV: aa2babbeb6f83342179824
            if not np.iscomplexobj(values):
                components = [values]
                depend = ['Y']
                labels = ['Signal']
            else:
                components = [np.real(values), np.imag(values)]
                depend = ['R', 'I']
                labels = ['Real signal', 'Imaginary signal']
            for k in range(len(depend)):
                variables.append(
                    {'name': labels[k], 'symbol': depend[k], 'type': 'DEPENDENT', 'units': 'ARBITRARY UNITS'}
                )
            current['variables'] = variables

            # Traverse array columns in column-major storage order
            lengths = [int(np.size(axis)) for axis in axes]
            npages = int(np.prod(lengths[1:]))
            flat = [np.reshape(component, -1, order='F') for component in components]
            pages = []
            for k in range(npages):
                coordinates = []
                remainder = k
                for m in range(1, len(axes)):
                    index = remainder % lengths[m]
                    remainder = remainder // lengths[m]
                    coordinates.append([symbols[m], np.reshape(axes[m], -1)[index]])
                for m in range(len(depend)):
                    ordinate = flat[m][k * lengths[0] : (k + 1) * lengths[0]]
                    # KEEP: 08cb49980a42773d71b214
                    if _size(values)[0] > 1 and all(extent == 1 for extent in _size(values)[1:]):
                        ordinate = np.reshape(ordinate, (1, -1))
                    pages.append(
                        {
                            'x': axes[0],
                            'y': ordinate,
                            'xvar': symbols[0],
                            'yvar': depend[m],
                            'coordinates': coordinates,
                        }
                    )
            current['pages'] = pages
        blocks.append(current)

    return blocks


def _size(values: np.ndarray) -> list[int]:
    """Return the extents of an array with at least two dimensions and no trailing singleton past the second."""

    # A one-dimensional array is a column, and a zero-dimensional one a single point
    extents = [int(extent) for extent in np.shape(values)]
    while len(extents) < 2:
        extents.append(1)
    while len(extents) > 2 and extents[-1] == 1:
        extents.pop()

    return extents


def _is_text(value: Any) -> bool:
    """Recognise a non-empty string."""

    return isinstance(value, str) and value != ''


def _grumble(axes: list, signal: np.ndarray | dict, units: list, names: list, block: dict) -> None:
    """Consistency enforcement."""
    if not isinstance(axes, list) or len(axes) == 0 or len(axes) > 3:
        raise ValueError('axes must be a list containing one to three column vectors.')
    if not isinstance(units, list) or not isinstance(names, list) or len(units) != len(axes) or len(names) != len(axes):
        raise ValueError('units and names must be lists with one entry per axis.')
    for n in range(len(axes)):
        if (
            not isinstance(axes[n], np.ndarray)
            or axes[n].dtype.kind != 'f'
            or not (axes[n].ndim < 2 or (axes[n].ndim == 2 and axes[n].shape[1] == 1))
            or axes[n].size == 0
            or bool(np.any(~np.isfinite(axes[n])))
        ):
            raise ValueError('each axis must be a non-empty finite real floating-point column.')
        if not _is_text(units[n]) or not _is_text(names[n]):
            raise ValueError('axis units and names must be non-empty strings.')
    if not isinstance(block, dict) or not all(key in block for key in ('title', 'type', 'metadata')):
        raise ValueError('block must contain title, type, and metadata.')
    if isinstance(signal, dict):
        if len(signal) == 0:
            raise ValueError('signal must be a non-empty dict of components.')
        signals = list(signal.values())
    else:
        signals = [signal]
    for values in signals:
        if (
            not isinstance(values, np.ndarray)
            or values.dtype.kind not in 'fc'
            or values.size == 0
            or bool(np.any(np.isinf(values)))
            or len(_size(values)) > max(2, len(axes))
        ):
            raise ValueError('signal components must be floating-point arrays without infinity.')
        # DIV: 4acffd4e6869fb957cdf92
        if values.ndim == 1 and values.size > 1 and len(axes) > 1:
            raise ValueError(
                'a signal with more than one axis must have every dimension: '
                'a one-dimensional array is neither a column (N, 1) nor a row (1, N).'
            )
        extents = _size(values)
        for k in range(len(axes)):
            if (extents[k] if k < len(extents) else 1) != np.size(axes[k]):
                raise ValueError('signal component dimensions must match the supplied axes.')
        if len(axes) == 1 and not (len(extents) == 2 and extents[1] == 1):
            raise ValueError('a one-dimensional signal must be a column vector.')
