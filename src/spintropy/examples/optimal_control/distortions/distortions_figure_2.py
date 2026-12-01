"""
Figure 2 from the paper by Rasulov and Kuprov:

        https://arxiv.org/abs/2502.02198

Demonstrates the effect of amplifier compression (tanh and
root-sigmoidal models) on a Veshtort-Griffin E1000B pulse.

Translated from distortions_figure_2.m

Calculation time: seconds.

MATLAB implementation author(s):

    u.rasulov@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
import matplotlib.pyplot as plt

from spintropy import (
    add_citation,
    amp_root,
    amp_tanh,
    DistortionOutputs,
    kfigure,
    kgrid,
    klegend,
    kxlabel,
    kylabel,
    spinach_capture,
    vg_pulse,
)


@add_citation('Rasulov2025', 'Instrumental distortions in optimal control')
def distortions_figure_2():
    """Amplifier compression effects on an E1000B pulse."""

    # Get E1000B pulse from Spinach
    waveform = vg_pulse('E1000B', 1000, 0.001)
    time_axis = 1e3 * np.linspace(0, 0.001, 1000)

    # Apply amplifier compression
    tanh_waveform, _ = amp_tanh(
        np.vstack([waveform, np.zeros_like(waveform)]), 3e4, n_outputs=DistortionOutputs.JACOBIAN
    )
    tanh_waveform = tanh_waveform[0, :]
    root_waveform, _ = amp_root(
        np.vstack([waveform, np.zeros_like(waveform)]), 3e4, 10, n_outputs=DistortionOutputs.JACOBIAN
    )
    root_waveform = root_waveform[0, :]

    # Plot waveforms
    kfigure()
    ax = plt.gca()
    ax.plot(time_axis, waveform, linewidth=1.5, label='input')
    ax.plot(time_axis, tanh_waveform, linewidth=1.5, label='output, tanh')
    ax.plot(time_axis, root_waveform, linewidth=1.5, label=r'output, $s=10$')

    # Plot saturation levels
    ax.plot([0, 1, np.nan, 1, 0], [3e4, 3e4, np.nan, -3e4, -3e4], 'k--', label='saturation level')

    # Annotate the plot
    kxlabel('time, ms', ax=ax)
    kylabel('nutation frequency, rad/s', ax=ax)
    klegend(ax=ax, loc='best')
    kgrid(ax)
    ax.set_xmargin(0.0)
    plt.show()

    spinach_capture(time_axis=time_axis, waveform=waveform, tanh_waveform=tanh_waveform, root_waveform=root_waveform)


if __name__ == '__main__':
    distortions_figure_2()
