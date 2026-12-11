"""
Figure 1 from the paper by Rasulov and Kuprov:

        https://arxiv.org/abs/2502.02198

Demonstrates the effects of single-pole filters (low-pass),
single-zero filters (high-pass), and RLC bandpass filters on
a pulse waveform composed of frequency-amplitude-phase-time
segments.

Translated from distortions_figure_1.m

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
    fapt2sfo,
    kfigure,
    kgrid,
    klegend,
    kxlabel,
    kylabel,
    scale_figure,
    spf,
    spin,
    spinach_capture,
    szf,
)


@add_citation('Rasulov2025', 'Instrumental distortions in optimal control')
def distortions_figure_1():
    """Filter effects on pulse waveforms: SPF, SZF, and RLC."""

    # Pulse sequence and its discretisation
    fapt = [
        [0, np.pi / 10e-6, 0, 0.0e-6, 5.0e-6],
        [0, 0, 0, 5.0e-6, 5.5e-6],
        [0, np.pi / 10e-6, np.pi / 2, 5.5e-6, 16.0e-6],
        [0, 0, 0, 16.0e-6, 16.5e-6],
        [0, np.pi / 10e-6, 0, 16.5e-6, 20.0e-6],
    ]
    time_grid = np.linspace(-5e-6, 40e-6, 1000)
    wave, _, _ = fapt2sfo(fapt, time_grid)

    # Convert waveform to mT
    _, gamma_H, _ = spin('1H')
    wave = 1e3 * wave / gamma_H

    # Apply a cascade of two single-pole filters
    wave_spf, _ = spf(wave, 0.9 * np.exp(-1j * 0.05))
    wave_spf, _ = spf(wave_spf, 0.9 * np.exp(-1j * 0.05))

    # Original vs second-order low-pass filter
    kfigure()
    scale_figure(np.array([1, 1.6]))
    ax = plt.subplot(3, 1, 1)
    ax.plot(1e6 * time_grid, wave[0, :], 'r-', linewidth=1, label='input, in-phase')
    ax.plot(1e6 * time_grid, wave[1, :], 'b-', linewidth=1, label='input, quadr.')
    ax.plot(1e6 * time_grid, wave_spf[0, :], 'r:', linewidth=1, label='output, in-phase')
    ax.plot(1e6 * time_grid, wave_spf[1, :], 'b:', linewidth=1, label='output, quadr.')
    kgrid(ax)
    ax.set_xmargin(0.0)
    ax.set_ymargin(0.07)
    klegend(ax=ax, loc='best')
    kxlabel(r'time, $\mu$s', ax=ax)
    kylabel(r'$B_1$, mT', ax=ax)

    # Apply a cascade of three single-zero filters
    wave_szf, _ = szf(wave, 0.1 * np.exp(-1j * 0.05))
    wave_szf, _ = szf(wave_szf, 0.1 * np.exp(-1j * 0.05))
    wave_szf, _ = szf(wave_szf, 0.1 * np.exp(-1j * 0.05))

    # Original vs third-order high-pass filter
    ax = plt.subplot(3, 1, 2)
    ax.plot(1e6 * time_grid, wave[0, :], 'r-', linewidth=1, label='input, in-phase')
    ax.plot(1e6 * time_grid, wave[1, :], 'b-', linewidth=1, label='input, quadr.')
    ax.plot(1e6 * time_grid, wave_szf[0, :], 'r:', linewidth=1, label='output, in-phase')
    ax.plot(1e6 * time_grid, wave_szf[1, :], 'b:', linewidth=1, label='output, quadr.')
    kgrid(ax)
    ax.set_xmargin(0.0)
    ax.set_ymargin(0.07)
    klegend(ax=ax, loc='best')
    kxlabel(r'time, $\mu$s', ax=ax)
    kylabel(r'$B_1$, mT', ax=ax)

    # Apply an RLC filter
    wave_spf, _ = spf(wave, 0.9 * np.exp(-1j * 0.5))
    wave_spf, _ = spf(wave_spf, 0.9 * np.exp(+1j * 0.5))

    # Original vs RLC filter
    ax = plt.subplot(3, 1, 3)
    ax.plot(1e6 * time_grid, wave[0, :], 'r-', linewidth=1, label='input, in-phase')
    ax.plot(1e6 * time_grid, wave[1, :], 'b-', linewidth=1, label='input, quadr.')
    ax.plot(1e6 * time_grid, wave_spf[0, :], 'r:', linewidth=1, label='output, in-phase')
    ax.plot(1e6 * time_grid, wave_spf[1, :], 'b:', linewidth=1, label='output, quadr.')
    kgrid(ax)
    ax.set_xmargin(0.0)
    ax.set_ymargin(0.07)
    klegend(ax=ax, loc='best')
    kxlabel(r'time, $\mu$s', ax=ax)
    kylabel(r'$B_1$, mT', ax=ax)

    plt.show()

    spinach_capture(time_grid=time_grid, wave=wave, wave_spf=wave_spf, wave_szf=wave_szf)


if __name__ == '__main__':
    distortions_figure_1()
