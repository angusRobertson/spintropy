"""
Exports magnetic resonance results with explicit physical axes. Syntax:

    text = jcamp_signal(spin_system, axes, signal, units, names, info)

Parameters:

    spin_system - Spinach system dict, supplying its model field

    axes, signal, units, names - see jcamp_grid; axes are in array
                  dimension order, not acquisition-parameter order.
                  Supports irregular times, frequency/field scans,
                  mixed-domain arrays, and named quadrature or receiver
                  components

    info        - dict with 'title', 'origin', 'owner', 'filename',
                  'detection' ('CW' or 'PULSE'), 'method' (JCAMP EMR
                  core method), 'description' (ASCII physical simulation
                  parameters), and 'metadata' (a list of [label, value]
                  pairs; [] if empty). filename='' returns text without
                  writing a file

Outputs:

    text - complete JCAMP string, also written when requested

All results are EMR SIMULATION data. Examples of core methods are FID,
SPECTRUM, ENDOR, ESEEM, HYSCORE, ELDOR, KINETIC, and IMAGING. Describe
sequence-specific names, e.g. DEER, in info['description'] or metadata.
Units use JCAMP EMR keywords: SECOND, HERTZ, TESLA, etc., not plot
display units such as microseconds or MHz. A custom scan must use
physical coordinates, not indices. No interpolation, sorting, FFT,
phase cycling, or normalisation occurs. Use jcamp_nmr for standard NMR
outputs; this function covers explicitly sampled EMR data, such as
DEER/ESEEM delay traces, echo trajectories, and irregular time grids:

    info['detection'] = 'PULSE'
    info['method'] = 'ELDOR'
    info['description'] = 'Four-pulse DEER; actual model and pulse settings'
    text = jcamp_signal(spin_system, [delays_seconds], deer_signal,
                        ['SECOND'], ['DEER delay'], info)

Translated from jcamp_signal.m

MATLAB implementation author(s):

    talos@spindynamics.org

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np

from spintropy.interfaces.jcamp.jcamp_export import jcamp_export
from spintropy.interfaces.jcamp.jcamp_grid import jcamp_grid


def jcamp_signal(spin_system: dict, axes: list, signal: np.ndarray | dict, units: list, names: list, info: dict) -> str:
    """Export explicitly sampled EMR simulation results as JCAMP-DX text.

    Parameters
    ----------
    spin_system : dict
        Spin system dict; its magnet field is recorded.
    axes : list
        One to three finite real floating-point columns, in array
        dimension order.
    signal : np.ndarray or dict
        A floating-point array whose shape matches the axes, or a dict
        of such arrays, one per named component.
    units : list
        One JCAMP EMR unit string per axis.
    names : list
        One ASCII axis name per axis.
    info : dict
        Ownership, file name, detection mode, method, description and
        additional metadata.

    Returns
    -------
    text : str
        The complete JCAMP file, also written when a file name is given.
    """

    # Check consistency
    _grumble(spin_system, info)

    # Describe the simulated method and model field without guessing settings
    metadata = [
        ['.DETECTION MODE', info['detection']],
        ['.METHOD', info['method']],
        ['.SIMULATION SOURCE', 'Spinach'],
        ['.SIMULATION PARAMETERS', info['description']],
        ['$MODEL FIELD TESLA', spin_system['inter']['magnet']],
    ]
    block = {'title': info['title'], 'type': 'EMR SIMULATION', 'metadata': metadata + info['metadata']}

    # Translate result arrays into the writer representation
    blocks = jcamp_grid(axes, signal, units, names, block)
    data = {'title': info['title'], 'origin': info['origin'], 'owner': info['owner'], 'blocks': blocks}
    if info['filename'] != '':
        data['filename'] = info['filename']
    text = jcamp_export(data)

    return text


def _grumble(spin_system: dict, info: dict) -> None:
    """Consistency enforcement."""
    if not isinstance(spin_system, dict):
        raise ValueError('spin_system must be a spin system dict.')
    fields = ('title', 'origin', 'owner', 'filename', 'detection', 'method', 'description', 'metadata')
    if not isinstance(info, dict) or not all(key in info for key in fields):
        raise ValueError('info must contain ownership, filename, detection, method, description, and metadata.')
    if (
        not isinstance(info['filename'], str)
        or not isinstance(info['metadata'], list)
        or not all(isinstance(row, list) and len(row) == 2 for row in info['metadata'])
    ):
        raise ValueError("info['filename'] must be a string and metadata a list of [label, value] pairs.")
