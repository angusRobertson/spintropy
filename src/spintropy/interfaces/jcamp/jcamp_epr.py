"""
Exports common Spinach EPR/EMR results using sequence parameters.
Syntax:

    text = jcamp_epr(spin_system, parameters, signal, kind, info)

Parameters:

    spin_system - Spinach system dict

    parameters  - original or returned sequence parameters; see kind

    signal      - native result array (floating-point numpy array) or
                  dict of named components; field/ENDOR scans are rows,
                  of shape (N,) or (1, N), time/frequency 1D data are
                  columns, of shape (N,) or (N, 1), and 2D data have
                  [F2,F1] array order

    kind        - 'field': fieldsweep() row result, with returned
                  parameters['b_axis'] row in tesla and 'mw_freq' in Hz
                  'endor': ENDOR row result, with 'n_frq' row in Hz
                  'time': 1D/2D pulse signal, dwell 1/sweep in seconds;
                  dimension count is the number of elements in
                  parameters['npoints'] or, for HYSCORE, in
                  parameters['nsteps']
                  'frequency': processed 1D/2D spectrum; dimension
                  count is the number of elements in
                  parameters['zerofill']; offsets and sweep widths are
                  in Hz, scalar or [F1,F2]

    info        - metadata dict documented by jcamp_signal;
                  method and detection are explicit, not inferred

Outputs:

    text - complete JCAMP string, also written when requested

Frequencies follow ft_axis and array lengths, not plot-unit conversions.
Acquisition times are relative to the first simulated sample. Scanned
fields and RF frequencies are used exactly as returned by Spinach;
their row storage is explicitly translated into JCAMP column traces.
ENDOR n_frq is the applied RF coordinate; no absolute-value folding is
performed. Use jcamp_signal for explicit DEER/ESEEM delays, arbitrary
echo trajectories, non-uniform sampling, or other array layouts.

The scan coordinates 'b_axis' and 'n_frq' are floating-point numpy
arrays of shape (N,) or (1, N). Results are EMR SIMULATION data. Method
names are JCAMP core identifiers, not sequence names: DEER, for
example, uses ELDOR, and its pulse sequence is described in the
metadata. For 'endor' set info['detection'] = 'PULSE' and
info['method'] = 'ENDOR'. Frequency dimensions require at least three
points. With two dimensions the signal must carry both: a
one-dimensional array of several points is refused, because it is
neither the column (N, 1) nor the row (1, N).

Example:

    info = {'title': 'Nitroxide field sweep',
            'origin': 'Your institution', 'owner': 'Your name',
            'filename': 'nitroxide.jdx', 'metadata': [],
            'detection': 'CW', 'method': 'SPECTRUM',
            'description': 'Nitroxide model and numerical settings'}
    spec = fieldsweep(spin_system, parameters)
    text = jcamp_epr(spin_system, parameters, spec, 'field', info)

Translated from jcamp_epr.m

MATLAB implementation author(s):

    talos@spindynamics.org

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from typing import Any

import numpy as np

from spintropy import ft_axis, isnumeric
from spintropy.interfaces.jcamp.jcamp_signal import jcamp_signal


def jcamp_epr(spin_system: dict, parameters: dict, signal: np.ndarray | dict, kind: str, info: dict) -> str:
    """Export a common EPR/EMR result as JCAMP-DX text.

    Parameters
    ----------
    spin_system : dict
        Spin system dict.
    parameters : dict
        Sequence parameters, as given to or returned by the experiment.
    signal : np.ndarray or dict
        The result array, or a dict of named components.
    kind : str
        'field', 'endor', 'time' or 'frequency'.
    info : dict
        The metadata dict that jcamp_signal documents.

    Returns
    -------
    text : str
        The complete JCAMP file, also written when a file name is given.
    """

    # Check consistency
    _grumble(parameters, signal, kind)

    # Use the coordinate arrays returned by swept experiments
    if kind in ('field', 'endor'):
        if kind == 'field':
            axes = [np.reshape(parameters['b_axis'], -1)]
            units = ['TESLA']
            names = ['Magnetic field']
            info = dict(info)
            info['metadata'] = [['.MICROWAVE FREQUENCY', parameters['mw_freq']]] + info['metadata']
        else:
            axes = [np.reshape(parameters['n_frq'], -1)]
            units = ['HERTZ']
            names = ['RF frequency']
        if isinstance(signal, dict):
            signal = {channel: np.reshape(values, -1) for channel, values in signal.items()}
        else:
            signal = np.reshape(signal, -1)
    else:
        # Determine the declared acquisition or processing dimensionality
        if kind == 'frequency':
            nd = int(np.size(parameters['zerofill']))
        elif 'npoints' in parameters:
            nd = int(np.size(parameters['npoints']))
        else:
            nd = int(np.size(parameters['nsteps']))
        if isinstance(signal, dict):
            sizes = _size(next(iter(signal.values())))
        else:
            sizes = _size(signal)
        sweep = _vector(parameters['sweep'])
        if len(sweep) == 1:
            sweep = sweep * nd
        order = list(range(nd))
        if nd == 2:
            order = [1, 0]
        axes = []
        units = []
        names = []
        for n in range(nd):
            dimension = order[n]
            if kind == 'time':
                axes.append(np.arange(sizes[n]) / sweep[dimension])
                units.append('SECOND')
            else:
                offset = _vector(parameters['offset'])
                if len(offset) == 1:
                    offset = offset * nd
                axes.append(np.asarray(ft_axis(offset[dimension], sweep[dimension], sizes[n]), dtype=float))
                units.append('HERTZ')
            names.append('F' + str(dimension + 1) + ' ' + kind)

    # Build the internal JCAMP structure and call the final writer
    text = jcamp_signal(spin_system, axes, signal, units, names, info)

    return text


def _size(values: np.ndarray) -> list[int]:
    """Return the extents of an array with at least two dimensions and no trailing singleton past the second."""

    # A one-dimensional array is a column, and a zero-dimensional one a single point
    extents = [int(extent) for extent in np.shape(values)]
    while len(extents) < 2:
        extents.append(1)
    while len(extents) > 2 and extents[-1] == 1:
        extents.pop()

    return extents


def _vector(value: Any) -> list | None:
    """Return the elements of a real numeric vector as a list, or None when the value is not one."""

    # DIV: 140e6819ea5720f5fd9ed6
    if isinstance(value, (bool, str)) or not isnumeric(value):
        return None
    array = np.asarray(value)
    if not np.issubdtype(array.dtype, np.number) or np.iscomplexobj(array):
        return None
    if array.ndim > 2 or (array.ndim == 2 and min(array.shape) != 1):
        return None

    return list(array.reshape(-1))


def _is_row(values: Any) -> bool:
    """Recognise a floating-point row: an array of shape (N,) or (1, N)."""

    # DIV: 29bd32c4902b38fd7638f8
    return (
        isinstance(values, np.ndarray)
        and values.dtype.kind in 'fc'
        and (values.ndim == 1 or (values.ndim == 2 and values.shape[0] == 1))
    )


def _grumble(parameters: dict, signal: np.ndarray | dict, kind: str) -> None:
    """Consistency enforcement."""
    if (
        not isinstance(parameters, dict)
        or not isinstance(kind, str)
        or kind not in ('field', 'endor', 'time', 'frequency')
    ):
        raise ValueError('parameters must be a dict and kind field, endor, time, or frequency.')
    if isinstance(signal, dict):
        if len(signal) == 0:
            raise ValueError('signal must be a non-empty dict of components.')
        signals = list(signal.values())
    else:
        signals = [signal]
    if kind in ('field', 'endor'):
        if kind == 'field':
            axis = parameters['b_axis']
        else:
            axis = parameters['n_frq']
        if not _is_row(axis) or np.iscomplexobj(axis) or axis.size == 0 or bool(np.any(~np.isfinite(axis))):
            raise ValueError('the scan coordinate must be a non-empty finite real floating-point row.')
        for values in signals:
            if not _is_row(values) or values.size != axis.size:
                raise ValueError('scan signals must be floating-point rows matching the scan coordinate.')
    else:
        if kind == 'frequency':
            nd = int(np.size(parameters['zerofill']))
        elif 'npoints' in parameters:
            nd = int(np.size(parameters['npoints']))
        else:
            nd = int(np.size(parameters['nsteps']))
        if nd not in (1, 2):
            raise ValueError('time/frequency EPR arrays must have one or two physical dimensions.')
        sweep = _vector(parameters['sweep'])
        if (
            sweep is None
            or len(sweep) not in (1, nd)
            or bool(np.any(~np.isfinite(sweep)))
            or any(value <= 0 for value in sweep)
        ):
            raise ValueError('sweep must have one positive finite real width per dimension, or be scalar.')
        if kind == 'frequency':
            offset = _vector(parameters['offset'])
            if offset is None or len(offset) not in (1, nd) or bool(np.any(~np.isfinite(offset))):
                raise ValueError('offset must have one finite real value per dimension, or be scalar.')
        for values in signals:
            if not isinstance(values, np.ndarray) or values.dtype.kind not in 'fc' or values.size == 0:
                raise ValueError('signal components must be non-empty floating-point arrays.')
            # DIV: d62d42e88f08efcc861a05
            if values.ndim == 1 and values.size > 1 and nd > 1:
                raise ValueError(
                    'a signal with two dimensions must have both: '
                    'a one-dimensional array is neither a column (N, 1) nor a row (1, N).'
                )
            extents = _size(values)
            if kind == 'frequency' and any(extents[k] <= 2 for k in range(nd)):
                raise ValueError('frequency dimensions require at least three points for ft_axis.')
