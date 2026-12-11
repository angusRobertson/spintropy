"""
Exports Spinach 1D, 2D, and 3D NMR results to JCAMP. Syntax:

    text = jcamp_nmr(spin_system, parameters, signal, domains, info)

Parameters:

    spin_system - Spinach dict from create(), containing the field

    parameters  - sequence dict with 'sweep' (Hz), 'offset' (Hz), and
                  'spins'. Scalar specifications apply to all
                  dimensions, as in homonuclear 2D examples; otherwise
                  one entry per physical dimension F1, F2, F3 is
                  required

    signal      - numeric FID/spectrum (floating-point numpy array), or
                  a dict of named components (pos/neg, cos/sin,
                  pos_pos/pos_neg/neg_pos/neg_neg). 1D: column, of
                  shape (N,) or (N, 1); 2D: [F2,F1]; 3D: [F1,F2,F3],
                  matching plot_1d, plot_2d, and plot_3d and their
                  example sets

    domains     - list in physical F1,F2,F3 order, each entry 'time'
                  or 'frequency'. Its length specifies dimensionality,
                  including singleton dimensions and mixed-domain arrays

    info        - dict with 'title', 'origin', 'owner', 'filename',
                  'sequence' (ASCII pulse-sequence description), and
                  'metadata' (a list of [label, value] pairs; [] if
                  empty). filename='' returns text without writing a
                  file. Any time dimension also requires 'delay':
                  [RD, ID] in microseconds, and 'acquisition':
                  'SIMULTANEOUS', 'SEQUENTIAL', or 'SINGLE'. These are
                  not guessed

Outputs:

    text - complete JCAMP string, also written when requested

Time coordinates start at acquisition time zero with dwell 1/sweep;
supplied delays describe acquisition timing, not an axis translation.
Frequency coordinates use ft_axis, matching Spinach spectral plots;
signal sizes determine lengths, including zero filling. Hz are retained
irrespective of parameters['axis_units']. Per-dimension nuclei, observation
frequencies (MHz), offsets (Hz), and domains are recorded in private
metadata. No FFT, processing, or quadrature recombination is performed.
Mixed-domain blocks use the type of their tabulated (first array) axis.
Use jcamp_grid and jcamp_export for non-standard NMR sampling/layouts.

Named components become separate LINK blocks with their names in the
titles and in $SPINACH COMPONENT records; complex values become signed
real and imaginary pages. All component arrays must have the same
shape. Frequency dimensions require at least three points. info
metadata can add sample, referencing, and processing records, but
cannot override generated records.

With more than one domain the signal must carry every dimension it
declares: a one-dimensional array of several points is refused, because
it is neither the column (N, 1) nor the row (1, N). A signal that is a
single column of several points, shape (N, 1), is also refused with
more than one domain; a single row, shape (1, N), is accepted.

Example:

    info = {'title': 'Proton pulse acquisition',
            'origin': 'Your institution', 'owner': 'Your name',
            'filename': 'proton.jdx', 'sequence': 'Pulse acquisition',
            'metadata': [], 'delay': [0, 0],
            'acquisition': 'SIMULTANEOUS'}
    text = jcamp_nmr(spin_system, parameters, fid, ['time'], info)
    text = jcamp_nmr(spin_system, parameters, spectrum, ['frequency'], info)

Translated from jcamp_nmr.m

MATLAB implementation author(s):

    talos@spindynamics.org

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from spintropy import ft_axis, isnumeric, spin
from spintropy.interfaces.jcamp.jcamp_export import jcamp_export
from spintropy.interfaces.jcamp.jcamp_grid import jcamp_grid


def jcamp_nmr(spin_system: dict, parameters: dict, signal: np.ndarray | dict, domains: list, info: dict) -> str:
    """Export a 1D, 2D or 3D NMR result as JCAMP-DX text.

    Parameters
    ----------
    spin_system : dict
        Spin system dict; its magnet field gives the observation
        frequencies.
    parameters : dict
        Sequence parameters: 'sweep' and 'offset' in Hz, and 'spins'.
    signal : np.ndarray or dict
        The FID or spectrum, or a dict of named components.
    domains : list
        'time' or 'frequency' for each physical dimension F1, F2, F3.
    info : dict
        Ownership, file name, pulse-sequence description, metadata and,
        for a time dimension, the delays and acquisition mode.

    Returns
    -------
    text : str
        The complete JCAMP file, also written when a file name is given.
    """

    # Check consistency
    _grumble(spin_system, parameters, signal, domains, info)

    # Map physical dimensions to the established array layout
    nd = len(domains)
    order = list(range(nd))
    if nd == 2:
        order = [1, 0]
    if isinstance(signal, dict):
        sizes = _size(next(iter(signal.values())))
    else:
        sizes = _size(signal)
    sizes = sizes + [1] * (nd - len(sizes))
    sweep = _vector(parameters['sweep'])
    offset = _vector(parameters['offset'])
    nuclei = list(parameters['spins'])
    if len(sweep) == 1:
        sweep = sweep * nd
    if len(offset) == 1:
        offset = offset * nd
    if len(nuclei) == 1:
        nuclei = nuclei * nd

    # Construct axes in array order without altering the simulation result
    axes = []
    units = []
    names = []
    for n in range(nd):
        dimension = order[n]
        if domains[dimension] == 'time':
            axes.append(np.arange(sizes[n]) / sweep[dimension])
            units.append('SECONDS')
        else:
            axes.append(np.asarray(ft_axis(offset[dimension], sweep[dimension], sizes[n]), dtype=float))
            units.append('HZ')
        names.append('F' + str(dimension + 1) + ' ' + nuclei[dimension] + ' ' + domains[dimension])

    # Derive nuclear observation frequencies from the actual static field
    observe = []
    for n in range(nd):
        _, gamma, _ = spin(nuclei[n])
        observe.append(abs(gamma * spin_system['inter']['magnet'] / (2 * np.pi)) * 1e-6)
    metadata = [
        ['.OBSERVE FREQUENCY', observe[nd - 1]],
        ['.OBSERVE NUCLEUS', '^' + nuclei[nd - 1]],
        ['.PULSE SEQUENCE', info['sequence']],
        ['$AXIS NUCLEI', ', '.join(nuclei)],
        ['$AXIS OBSERVE MHZ', observe],
        ['$AXIS OFFSETS HZ', offset],
        ['$AXIS DOMAINS', ', '.join(domains)],
    ]
    if domains[order[0]] == 'time':
        data_type = 'NMR FID'
    else:
        data_type = 'NMR SPECTRUM'
    if 'time' in domains:
        metadata = metadata + [['.DELAY', info['delay']], ['.ACQUISITION MODE', info['acquisition']]]

    # Build the writer input and delegate the final serialisation
    block = {'title': info['title'], 'type': data_type, 'metadata': metadata + info['metadata']}
    data = {
        'title': info['title'],
        'origin': info['origin'],
        'owner': info['owner'],
        'blocks': jcamp_grid(axes, signal, units, names, block),
    }
    if info['filename'] != '':
        data['filename'] = info['filename']
    text = jcamp_export(data)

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

    # DIV: b485b4d7d05832af2775f0
    if isinstance(value, (bool, str)) or not isnumeric(value):
        return None
    array = np.asarray(value)
    if not np.issubdtype(array.dtype, np.number) or np.iscomplexobj(array):
        return None
    if array.ndim > 2 or (array.ndim == 2 and min(array.shape) != 1):
        return None

    return list(array.reshape(-1))


def _grumble(spin_system: dict, parameters: dict, signal: np.ndarray | dict, domains: list, info: dict) -> None:
    """Consistency enforcement."""
    if not isinstance(spin_system, dict) or not isinstance(parameters, dict):
        raise ValueError('spin_system and parameters must be dicts.')
    if (
        not isinstance(domains, list)
        or len(domains) == 0
        or len(domains) > 3
        or not all(isinstance(domain, str) and domain in ('time', 'frequency') for domain in domains)
    ):
        raise ValueError('domains must contain one to three time/frequency strings.')
    if not isinstance(info, dict) or not all(
        key in info for key in ('title', 'origin', 'owner', 'filename', 'sequence', 'metadata')
    ):
        raise ValueError('info must contain title, origin, owner, filename, sequence, and metadata.')
    if (
        not isinstance(info['filename'], str)
        or not isinstance(info['metadata'], list)
        or not all(isinstance(row, list) and len(row) == 2 for row in info['metadata'])
    ):
        raise ValueError("info['filename'] must be a string and metadata a list of [label, value] pairs.")
    if not isinstance(info['sequence'], str) or info['sequence'].strip() == '':
        raise ValueError("info['sequence'] must be a non-empty pulse-sequence string.")
    if 'time' in domains and not all(key in info for key in ('delay', 'acquisition')):
        raise ValueError("time-domain export requires info['delay'] and info['acquisition'].")
    for field in ('sweep', 'offset'):
        values = _vector(parameters[field])
        if values is None or bool(np.any(~np.isfinite(values))) or len(values) not in (1, len(domains)):
            raise ValueError('sweep and offset must have one finite real entry per physical dimension, or be scalar.')
    if any(value <= 0 for value in _vector(parameters['sweep'])):
        raise ValueError('sweep widths must be positive.')
    if (
        not isinstance(parameters['spins'], list)
        or len(parameters['spins']) not in (1, len(domains))
        or not all(
            isinstance(name, str) and re.fullmatch(r'\d+[A-Z][a-z]?', name) is not None for name in parameters['spins']
        )
    ):
        raise ValueError('spins must contain nuclear isotope names, one per dimension or one shared nucleus.')
    if isinstance(signal, dict):
        if len(signal) == 0:
            raise ValueError('signal must be a non-empty dict of components.')
        signals = list(signal.values())
    else:
        signals = [signal]
    order = list(range(len(domains)))
    if len(domains) == 2:
        order = [1, 0]
    for values in signals:
        if not isinstance(values, np.ndarray) or values.dtype.kind not in 'fc' or values.size == 0:
            raise ValueError('signal components must be non-empty floating-point arrays.')
        # DIV: 73bfdcd6e2caba0ab2be93
        if values.ndim == 1 and values.size > 1 and len(domains) > 1:
            raise ValueError(
                'a signal with more than one domain must have every dimension: '
                'a one-dimensional array is neither a column (N, 1) nor a row (1, N).'
            )
        extents = _size(values)
        for k in range(len(domains)):
            if domains[order[k]] == 'frequency' and (extents[k] if k < len(extents) else 1) <= 2:
                raise ValueError('frequency dimensions require at least three points for ft_axis.')
