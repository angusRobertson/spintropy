"""
Crops 2D spectra to user-specified ranges (in ppm), respecting the
digital resolution. Syntax:

    spec, parameters = crop_2d(spin_system, spec, parameters, crop_ranges)

Parameters:

    spec        - 2D array containing the spectrum

    crop_ranges - cropping bounds, supplied in the following
                  format: [[f1_min, f1_max], [f2_min, f2_max]]

The following keys are required in the parameters dict:

    parameters['sweep']   - one or two sweep widths, Hz

    parameters['spins']   - list with one or two character
                            strings specifying the working spins.

    parameters['offset']  - one or two transmitter offsets, Hz

Outputs:

    spec        - 2D array containing the cropped spectrum

    parameters  - the updated parameters dict; the new offset,
                  sweep, and zerofill reproduce the retained
                  axis points on the ft_axis grid

Translated from crop_2d.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=crop_2d.m

"""

from __future__ import annotations

import numpy as np

from spintropy import ft_axis, spin


def crop_2d(
    spin_system: dict,
    spec: np.ndarray,
    parameters: dict,
    crop_ranges: list[list[float]],
) -> tuple[np.ndarray, dict]:
    """Crops 2D spectra to user-specified ranges in ppm.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system data structure.
    spec : ndarray
        2D array containing the spectrum.
    parameters : dict
        Parameters dict with 'sweep', 'spins', 'offset' keys.
    crop_ranges : list
        Cropping bounds: [[f1_min, f1_max], [f2_min, f2_max]].

    Returns
    -------
    spec : ndarray
        Cropped 2D spectrum.
    parameters : dict
        Updated parameters dict.
    """

    # Check consistency
    _grumble(spin_system, spec, parameters, crop_ranges)

    # Accommodate homonuclear 2D sequences
    if len(parameters['spins']) == 1:
        parameters['spins'] = [parameters['spins'][0], parameters['spins'][0]]
    offset = np.atleast_1d(np.asarray(parameters['offset'], dtype=float))
    if offset.size == 1:
        parameters['offset'] = [float(offset[0]), float(offset[0])]
    else:
        parameters['offset'] = [float(offset[0]), float(offset[1])]
    sweep = np.atleast_1d(np.asarray(parameters['sweep'], dtype=float))
    if sweep.size == 1:
        parameters['sweep'] = [float(sweep[0]), float(sweep[0])]
    else:
        parameters['sweep'] = [float(sweep[0]), float(sweep[1])]

    # Build axes and apply offsets
    axis_f1_hz = ft_axis(parameters['offset'][0], parameters['sweep'][0], spec.shape[0])
    axis_f2_hz = ft_axis(parameters['offset'][1], parameters['sweep'][1], spec.shape[1])

    # Convert the units to ppm
    _, gamma_f1, _ = spin(parameters['spins'][0])
    _, gamma_f2, _ = spin(parameters['spins'][1])
    axis_f1_ppm = 1e6 * (2.0 * np.pi) * axis_f1_hz / (gamma_f1 * spin_system['inter']['magnet'])
    axis_f2_ppm = 1e6 * (2.0 * np.pi) * axis_f2_hz / (gamma_f2 * spin_system['inter']['magnet'])

    # Refuse cropping bounds that fall outside the axes
    if (
        (crop_ranges[0][0] < np.min(axis_f1_ppm))
        or (crop_ranges[0][1] > np.max(axis_f1_ppm))
        or (crop_ranges[1][0] < np.min(axis_f2_ppm))
        or (crop_ranges[1][1] > np.max(axis_f2_ppm))
    ):
        raise ValueError('crop_ranges must lie inside the spectrum axes.')

    # Find array bounds, descending ppm axes of negative-gamma isotopes use the same crossings from the end
    if axis_f1_ppm[0] < axis_f1_ppm[-1]:
        l_bound_f1 = np.flatnonzero(axis_f1_ppm > crop_ranges[0][0])[:1]
        r_bound_f1 = np.flatnonzero(axis_f1_ppm > crop_ranges[0][1])[:1]
    else:
        l_bound_f1 = np.flatnonzero(axis_f1_ppm > crop_ranges[0][1])[-1:]
        r_bound_f1 = np.flatnonzero(axis_f1_ppm > crop_ranges[0][0])[-1:]
    if axis_f2_ppm[0] < axis_f2_ppm[-1]:
        l_bound_f2 = np.flatnonzero(axis_f2_ppm > crop_ranges[1][0])[:1]
        r_bound_f2 = np.flatnonzero(axis_f2_ppm > crop_ranges[1][1])[:1]
    else:
        l_bound_f2 = np.flatnonzero(axis_f2_ppm > crop_ranges[1][1])[-1:]
        r_bound_f2 = np.flatnonzero(axis_f2_ppm > crop_ranges[1][0])[-1:]
    if l_bound_f1.size == 0 or r_bound_f1.size == 0 or l_bound_f2.size == 0 or r_bound_f2.size == 0:
        raise ValueError('crop_ranges must lie inside the spectrum axes.')

    # Array bounds as integer indices
    l_bound_f1, r_bound_f1, l_bound_f2, r_bound_f2 = (
        int(b[0]) for b in (l_bound_f1, r_bound_f1, l_bound_f2, r_bound_f2)
    )

    # Digital resolutions of the input grid
    dres_f1 = parameters['sweep'][0] / spec.shape[0]
    dres_f2 = parameters['sweep'][1] / spec.shape[1]

    # Update the point counts
    parameters['zerofill'] = [r_bound_f1 - l_bound_f1 + 1, r_bound_f2 - l_bound_f2 + 1]

    # Find the new sweeps
    parameters['sweep'] = [parameters['zerofill'][0] * dres_f1, parameters['zerofill'][1] * dres_f2]

    # Find the new offsets
    parameters['offset'] = [
        axis_f1_hz[l_bound_f1] + parameters['sweep'][0] / 2.0 - (parameters['zerofill'][0] % 2) * dres_f1 / 2.0,
        axis_f2_hz[l_bound_f2] + parameters['sweep'][1] / 2.0 - (parameters['zerofill'][1] % 2) * dres_f2 / 2.0,
    ]

    # Cut the spectrum, the upper bounds included
    spec = spec[l_bound_f1 : r_bound_f1 + 1, l_bound_f2 : r_bound_f2 + 1]

    return spec, parameters


def _grumble(
    spin_system: dict,
    spec: np.ndarray,
    parameters: dict,
    crop_ranges: list[list[float]],
) -> None:
    """Consistency enforcement for crop_2d inputs."""
    if not isinstance(spec, np.ndarray) or spec.ndim != 2:
        raise ValueError('spec must be a matrix.')
    if 'offset' not in parameters:
        raise ValueError("offsets should be specified in parameters['offset'] variable.")
    offset = np.atleast_1d(parameters['offset'])
    if offset.size not in (1, 2):
        raise ValueError("parameters['offset'] array should have one or two elements.")
    if 'sweep' not in parameters:
        raise ValueError("sweep widths should be specified in parameters['sweep'] variable.")
    sweep = np.atleast_1d(parameters['sweep'])
    if sweep.size not in (1, 2):
        raise ValueError("parameters['sweep'] array should have one or two elements.")
    if 'spins' not in parameters:
        raise ValueError("working spins should be specified in parameters['spins'] variable.")
    if not isinstance(parameters['spins'], list):
        raise ValueError("parameters['spins'] should be a list of character strings.")
    if len(parameters['spins']) not in (1, 2):
        raise ValueError("parameters['spins'] list should have one or two elements.")
    for sp in parameters['spins']:
        if sp not in spin_system['comp']['isotopes']:
            raise ValueError("one of the isotopes in parameters['spins'] is not present in the system.")
    if not isinstance(crop_ranges, list) or len(crop_ranges) != 2:
        raise ValueError('crop_ranges must be a list with two sublists.')
    for n in range(2):
        rng = np.asarray(crop_ranges[n])
        if not np.isrealobj(rng) or rng.size != 2 or not np.all(np.isfinite(rng)):
            raise ValueError('crop_ranges elements must be finite real two-element vectors.')
    if crop_ranges[0][0] >= crop_ranges[0][1] or crop_ranges[1][0] >= crop_ranges[1][1]:
        raise ValueError('the sublists in crop_ranges must have their elements in ascending order.')
