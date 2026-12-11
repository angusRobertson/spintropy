"""
2D MRI image plotting. Syntax:

    mri_2d_plot(mri, parameters, method)

Parameters:

    method            - 'image' uses gradient information to
                         determine field of view; 'phantom' uses
                         phantom dimensions; 'k-space' assumes
                         that a k-space representation has been
                         supplied and uses gradient information
                         and the real part is plotted

    mri               - 2D MRI image or a phantom, or the k-space
                        representation of a 2D MRI image

    parameters['spins']         - nuclei on which the sequence ran.

    parameters['pe_grad_amp']   - amplitude of the phase encoding
                                  gradient, T/m

    parameters['pe_grad_dur']   - duration of the phase encoding
                                  gradient, seconds

    parameters['ro_grad_amp']   - the amplitude of the readout
                                  gradient, T/m

    parameters['ro_grad_dur']   - the duration of the readout
                                  gradient, seconds.

Translated from mri_2d_plot.m

MATLAB implementation author(s):

    mariagrazia.concilio@sjtu.edu.cn
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=mri_2d_plot.m

"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from spintropy import kxlabel, kylabel, spin


def mri_2d_plot(
    mri: np.ndarray,
    parameters: dict,
    method: str,
) -> None:
    """Plots a 2D MRI image, phantom, or k-space representation.

    Parameters
    ----------
    mri : numpy.ndarray
        2D MRI image, phantom, or k-space data.
    parameters : dict
        Acquisition parameters including gradient info.
    method : str
        One of 'image', 'phantom', or 'k-space'.
    """

    # Check consistency
    _grumble(mri, parameters, method)

    # Set the option
    if method == 'image':
        # Get the magnetogyric ratio
        _, gamma, _ = spin(parameters['spins'][0])

        # Get field of view along dimension 1 (phase encoding)
        max_freq = gamma * parameters['pe_grad_dur'] * parameters['pe_grad_amp']
        pixel_size = 1 * np.pi / max_freq
        fov1 = mri.shape[0] * pixel_size

        # Get field of view along dimension 2 (frequency encoding)
        max_freq = gamma * parameters['ro_grad_dur'] * parameters['ro_grad_amp']
        pixel_size = 2 * np.pi / max_freq
        fov2 = mri.shape[1] * pixel_size

        # Compute axis extents
        fov1_axis = [-fov1 / 2, +fov1 / 2]
        fov2_axis = [-fov2 / 2, +fov2 / 2]

        # Do the plotting
        extent = _pixel_centre_extent(fov2_axis, fov1_axis, mri.shape)
        plt.imshow(mri, extent=extent, aspect='equal', origin='upper')

        # Axis labels
        kxlabel('FOV2, m')
        kylabel('FOV1, m')

    elif method == 'phantom':
        # Get axis extents
        fov1_axis = [-parameters['dims'][0] / 2, +parameters['dims'][0] / 2]
        fov2_axis = [-parameters['dims'][1] / 2, +parameters['dims'][1] / 2]

        # Do the plotting
        extent = _pixel_centre_extent(fov2_axis, fov1_axis, mri.shape)
        plt.imshow(mri, extent=extent, aspect='equal', origin='upper')

        # Axis labels
        kxlabel('FOV2, m')
        kylabel('FOV1, m')

    elif method == 'k-space':
        # Get the magnetogyric ratio
        _, gamma, _ = spin(parameters['spins'][0])

        # Get max spatial frequency along dimension 1 (phase encoding)
        max_freq_1 = gamma * parameters['pe_grad_dur'] * parameters['pe_grad_amp']

        # Get max spatial frequency along dimension 2 (frequency encoding)
        max_freq_2 = gamma * parameters['ro_grad_dur'] * parameters['ro_grad_amp']

        # Compute axis extents in Hz/m
        k1_axis = [-max_freq_1, +max_freq_1]
        k1_axis = [x / (2 * np.pi) for x in k1_axis]
        k2_axis = [-max_freq_2 / 2, +max_freq_2 / 2]
        k2_axis = [x / (2 * np.pi) for x in k2_axis]

        # Plot the real part of the k-space signal
        extent = _pixel_centre_extent(k2_axis, k1_axis, mri.shape)
        plt.imshow(np.real(mri), extent=extent, aspect='equal', origin='upper')

        # Axis labels
        kxlabel(r'$k_2$, rad/m')
        kylabel(r'$k_1$, rad/m')

    else:
        # Complain and bomb out
        raise ValueError('unknown plotting method.')

    # Apply the colour map (grayscale contrast)
    plt.set_cmap('gray')

    # Equal data units along both axes, the box shrinking to fit
    axes = plt.gca()
    axes.set_aspect('equal', adjustable='box')

    # Tidy up axis limits to the image edges, the first row on top
    axes.set_xlim(min(extent[0], extent[1]), max(extent[0], extent[1]))
    axes.set_ylim(max(extent[2], extent[3]), min(extent[2], extent[3]))

    # Draw the figure, its layout left to the figure
    plt.draw()


def _pixel_centre_extent(
    x_axis: list[float],
    y_axis: list[float],
    shape: tuple[int, ...],
) -> list[float]:
    """Return the imshow extent that puts pixel CENTRES at the two ends of each axis.

    The two given coordinates of each axis are the centres of its first and last
    pixel, so the image overhangs them by half a pixel pitch. imshow's extent
    names the outer pixel EDGES, so each end is padded by half the pitch. An axis
    with a single pixel has no pitch and keeps its given ends.
    """

    # Half the pixel pitch along each axis
    half_pitch_x = (x_axis[1] - x_axis[0]) / (shape[1] - 1) / 2 if shape[1] > 1 else 0.0
    half_pitch_y = (y_axis[1] - y_axis[0]) / (shape[0] - 1) / 2 if shape[0] > 1 else 0.0

    # Left, right, bottom and top, with row 1 at the top
    return [
        x_axis[0] - half_pitch_x,
        x_axis[1] + half_pitch_x,
        y_axis[1] + half_pitch_y,
        y_axis[0] - half_pitch_y,
    ]


def _grumble(mri: np.ndarray, parameters: dict, method: str) -> None:
    """Consistency enforcement for mri_2d_plot inputs."""

    if not isinstance(method, str):
        raise ValueError('method must be a character string.')

    if method not in ('image', 'phantom', 'k-space'):
        raise ValueError("method must be 'image', 'phantom', or 'k-space'.")

    if method in ('image', 'phantom'):
        if not isinstance(mri, np.ndarray) or not np.isrealobj(mri) or mri.ndim != 2:
            raise ValueError('mri must be a real matrix.')

    elif method == 'k-space':
        if not isinstance(mri, np.ndarray) or mri.ndim != 2:
            raise ValueError('mri must be a numeric matrix.')
        if (
            'spins' not in parameters
            or not isinstance(parameters['spins'], list)
            or len(parameters['spins']) != 1
            or not isinstance(parameters['spins'][0], str)
        ):
            raise ValueError("parameters['spins'] must be a one-element list of character strings.")

    if method in ('image', 'k-space'):
        if 'ro_grad_amp' not in parameters:
            raise ValueError("readout gradient amplitude should be specified in parameters['ro_grad_amp'] variable.")
        if 'ro_grad_dur' not in parameters:
            raise ValueError("readout gradient duration should be specified in parameters['ro_grad_dur'] variable.")
        if 'pe_grad_amp' not in parameters:
            raise ValueError(
                "phase encoding gradient amplitude should be specified in parameters['pe_grad_amp'] variable."
            )
        if 'pe_grad_dur' not in parameters:
            raise ValueError(
                "phase encoding duration gradient should be specified in parameters['pe_grad_dur'] variable."
            )
        val = np.atleast_1d(np.asarray(parameters['ro_grad_amp']))
        if not np.isrealobj(val) or val.size != 1 or not np.all(np.isfinite(val)) or val.item() == 0:
            raise ValueError("parameters['ro_grad_amp'] should be a finite non-zero real scalar.")
        val = np.atleast_1d(np.asarray(parameters['ro_grad_dur']))
        if not np.isrealobj(val) or val.size != 1 or not np.all(np.isfinite(val)) or val.item() <= 0:
            raise ValueError("parameters['ro_grad_dur'] should have exactly one element.")
        val = np.atleast_1d(np.asarray(parameters['pe_grad_amp']))
        if not np.isrealobj(val) or val.size != 1 or not np.all(np.isfinite(val)) or val.item() == 0:
            raise ValueError("parameters['pe_grad_amp'] should be a finite non-zero real scalar.")
        val = np.atleast_1d(np.asarray(parameters['pe_grad_dur']))
        if not np.isrealobj(val) or val.size != 1 or not np.all(np.isfinite(val)) or val.item() <= 0:
            raise ValueError("parameters['pe_grad_dur'] should have exactly one element.")

    if method == 'phantom':
        if 'dims' not in parameters:
            raise ValueError("phantom dimensions must be specified in parameters['dims'] variable.")


# "But I am very poorly today and very stupid and hate
# everybody and everything."
#
# From Charles Darwin's diaries
