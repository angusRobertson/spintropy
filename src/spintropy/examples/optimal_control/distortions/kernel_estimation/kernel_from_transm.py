"""
Response function extraction from the transmission profile
of the HiPER instrument. We are sending a linear chirp via
the AWG from 93.3 GHz to 94.7 GHz over 1400 ns and record-
ing the power response (so a square root must be taken to
obtain the amplitude). The two spikes show when the chirp
starts and finishes.

The measurement has no phase information; the kernel is
therefore taken to be the minimum-phase kernel with the
measured amplitude spectrum, obtained by the real cepstrum
(Kramers-Kronig) construction. The zero-phase alternative
would be symmetric in time and thus non-causal.

Translated from kernel_from_transm.m

MATLAB implementation author(s):

    Rob Hunter
    Hassane el-Mkami
    Graham Smith
    Yujie Zhao
    Shebha Anandhi Jegadeesan
    Guinevere Mathies
    Ilya Kuprov

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.io import loadmat, savemat
from scipy.signal import resample_poly

import matplotlib.pyplot as plt

from spintropy import ifft_time_axis, kfigure, kgrid, klegend, ktitle, kxlabel, kylabel, scale_figure, spinach_capture
from spintropy.demodata import demodata_path


def kernel_from_transm():
    """HiPER response function extracted from the transmission profile."""

    # Load power data and convert to amplitude
    # DIV: f1f41d597f7b4636057842
    # DIV: ecfc7ea03e35f667669d4c
    transmission = loadmat(demodata_path('mat', 'kernel_estimation', 'power_at_eik.mat'))
    freq_axis_ghz = transmission['freq_axis_ghz'].ravel()
    power_at_eik = transmission['power_at_eik'].ravel()
    power_at_eik[power_at_eik < 0] = 0
    amp = np.sqrt(power_at_eik)

    # Normalise to the tallest point of the transmission profile
    # DIV: a1cf18e9a6f2021e342dc3
    amp = amp / np.max(amp)

    # Plot as received
    kfigure()
    scale_figure(np.array([0.75, 1.00]))
    ax = plt.subplot(2, 1, 1)
    ax.plot(freq_axis_ghz, amp, color=(0.85, 0.85, 0.85))
    kxlabel('frequency, GHz', ax=ax)
    kgrid(ax=ax)
    ax.autoscale(enable=True, axis='x', tight=True)
    kylabel('filter ampl.', ax=ax)
    # DIV: b4ea4162738d1b1648361a
    ax.set_ymargin(0.07)
    ktitle('transmission spectrum', ax=ax)

    # Get apodisation weights
    leave_intact = (freq_axis_ghz > 93.4) & (freq_axis_ghz < 94.6)
    np_intact = np.count_nonzero(leave_intact)
    fade_in = np.sin(np.linspace(0, np.pi / 2, np.count_nonzero(~leave_intact) // 2)) ** 4
    weights = np.concatenate([fade_in, np.ones(np_intact), fade_in[::-1]])

    # Apply weights and resample
    # DIV: 6ed13300e2e247f3071277
    amp = resample_poly(amp * weights, 1, 1000)
    freq_axis_ghz = np.linspace(freq_axis_ghz[0], freq_axis_ghz[-1], amp.size)
    ax.plot(freq_axis_ghz, weights[::1000], 'r-')
    ax.plot(freq_axis_ghz, amp, 'k-')
    klegend(['spectrum raw', 'window function', 'spectrum filtered'], ax=ax, loc='best')

    # Zero-fill the amplitude spectrum and put 94.0 GHz at zero frequency
    zero_pad = np.zeros_like(amp)
    amp_spec = np.fft.ifftshift(np.concatenate([zero_pad, zero_pad, amp, zero_pad, zero_pad]))

    # Real cepstrum of the log-amplitude, floored at -60 dB
    # DIV: b0def72d044014d391c302
    cep = np.fft.ifft(np.log(np.maximum(amp_spec, 1e-3)))

    # Minimum-phase kernel by causal cepstrum folding, even-length grid
    npts = amp_spec.size
    cep_win = np.concatenate([[1.0], 2.0 * np.ones(npts // 2 - 1), [1.0], np.zeros(npts // 2 - 1)])
    h = np.fft.ifft(np.exp(np.fft.fft(cep_win * cep)))

    # Resample to a 0.5 ns time step and rescale to keep the DC gain
    df = freq_axis_ghz[1] - freq_axis_ghz[0]
    zf = 2 * amp.size
    _, t, dt = ifft_time_axis(amp.size, df, zf)
    h_old = h[t <= 16] * (0.5 / dt)
    t_old = t[t <= 16]
    t = np.arange(32) / 2

    # Resample the kernel onto the half-nanosecond grid
    # DIV: 1c1b7c4dac0209cfeed683
    h = CubicSpline(t_old, h_old, bc_type='not-a-knot')(t)

    # Archive the kernel for the sibling examples that apply it
    # DIV: 7967aab59437dcd82b297d
    savemat('hiper_kernel_trans.mat', {'h': h.reshape(-1, 1)})

    # Plot the kernel
    ax = plt.subplot(2, 1, 2)
    ax.plot(t, np.column_stack([np.real(h), np.imag(h)]))
    kxlabel('time, ns', ax=ax)
    kgrid(ax=ax)
    ax.autoscale(enable=True, axis='x', tight=True)
    # DIV: 5d5dd5b75e2423d280f020
    ax.set_ymargin(0.07)
    kylabel('filter ampl.', ax=ax)
    klegend(['in-phase', 'quadrature'], ax=ax)
    ktitle('filter kernel at 94.0 GHz offset', ax=ax)

    # Display the figure
    plt.show()

    spinach_capture(freq_axis_ghz=freq_axis_ghz, amp=amp, t=t, h=h)


if __name__ == '__main__':
    kernel_from_transm()
