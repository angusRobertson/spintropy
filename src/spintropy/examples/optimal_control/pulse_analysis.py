"""
An example of spectrogram analysis for a quadratic chirp pulse;
adapted from Matlab example set.

Translated from pulse_analysis.m

Calculation time: seconds.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from scipy.signal import chirp, spectrogram
from scipy.signal.windows import hamming
import matplotlib.pyplot as plt
from spintropy import kfigure, kgrid, kxlabel, kylabel, scale_figure, spinach_capture


def pulse_analysis():
    """Spectrogram analysis for a quadratic chirp pulse."""

    # Quadratic chirp superposition
    fs = 1000
    t = np.arange(0, 2, 1 / fs)
    y = chirp(t, 100, 1, 200, method='quadratic') + chirp(t, 200, 1, 100, method='quadratic')

    # Do the plotting
    kfigure()
    plt.subplot(1, 2, 1)
    plt.plot(t, y)
    kgrid()
    kxlabel('time, seconds')
    kylabel('amplitude, a.u.')
    spectrogram_axes = plt.subplot(1, 2, 2)
    scale_figure(np.array([1.75, 0.75]))

    # Spectrogram
    f, t_spec, Sxx = spectrogram(y, fs, window=hamming(100, sym=True), noverlap=80, nfft=100, detrend=False)

    # Minimum threshold, -50 dB
    threshold = 10 ** (0.1 * -50)
    Sxx[Sxx < threshold] = 0

    # Power in dB
    Sxx_dB = 10 * np.log10(np.abs(Sxx) + np.finfo(float).eps)
    spectrogram_mesh = spectrogram_axes.pcolormesh(
        t_spec, f, Sxx_dB, shading='nearest', vmin=10 * np.log10(threshold + np.finfo(float).eps), vmax=Sxx_dB.max()
    )

    # The colour bar the spectrogram plot carries beside its panel
    plt.colorbar(spectrogram_mesh, ax=spectrogram_axes, label='Power/frequency (dB/Hz)')
    kxlabel('time, seconds', ax=spectrogram_axes)
    kylabel('frequency, Hz', ax=spectrogram_axes)
    plt.show()

    spinach_capture(t=t, y=y)


if __name__ == '__main__':
    pulse_analysis()
