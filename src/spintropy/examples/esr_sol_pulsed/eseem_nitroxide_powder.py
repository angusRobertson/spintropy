"""
Powder-averaged two-pulse ESEEM on a 14N nitroxide radical. Time-domain
simulation in Liouville space with powder averaging over a finite grid.
Set to reproduce Figure 4a in http://dx.doi.org/10.1063/1.453532, ideal
pulses are assumed.

Translated from eseem_nitroxide_powder.m

Calculation time: seconds

MATLAB implementation author(s):

    ledwards@cbs.mpg.de
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

import matplotlib.pyplot as plt

from spintropy import (
    add_citation,
    apodisation,
    basis,
    create,
    eseem,
    fft_freq_axis,
    kfigure,
    kgrid,
    kxlabel,
    operator,
    powder,
    spinach_capture,
    state,
)


@add_citation('Flanagan1987', '14N ESEEM of randomly oriented solids')
def eseem_nitroxide_powder():
    """Powder-averaged two-pulse ESEEM on a 14N nitroxide radical."""

    # Magnet field
    sys = {}
    sys['magnet'] = 0.3249

    # System specification
    sys['isotopes'] = ['14N', 'E']
    inter = {}
    inter['coupling'] = {'eigs': [[None, None], [None, None]], 'euler': [[None, None], [None, None]]}
    inter['coupling']['eigs'][0][0] = np.array([-0.4, -1.6, +2.0]) * 1e5
    inter['coupling']['eigs'][0][1] = np.array([2.0, 2.0, 2.0]) * 1e6
    inter['coupling']['euler'][0][0] = [0, 0, 0]
    inter['coupling']['euler'][0][1] = [0, 0, 0]

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Disable trajectory-level SSR algorithms
    sys['disable'] = ['trajlevel']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Set the sequence parameters
    parameters = {}
    parameters['spins'] = ['E']
    parameters['rho0'] = state(spin_system, 'Lz', 'E')
    parameters['coil'] = state(spin_system, 'L+', 'E')
    parameters['screen'] = state(spin_system, 'L-', 'E')
    parameters['pulse_op'] = operator(spin_system, 'Ly', 'E')
    parameters['offset'] = 0
    parameters['npoints'] = 512
    parameters['timestep'] = 2e-7
    parameters['zerofill'] = 2048
    parameters['grid'] = 'rep_2ang_400pts_sph'

    # Simulation
    fid = powder(spin_system, eseem, parameters, 'esr')

    # Run apodization
    fid = apodisation(spin_system, np.mean(fid) - fid, [['exp', 5]])

    # Run Fourier transform
    spectrum = fftshift(fft(fid, parameters['zerofill']))

    # Plot the time domain signal
    kfigure()
    plt.subplot(2, 1, 1)
    time_axis = np.arange(parameters['npoints']) * parameters['timestep'] * 1e6
    plt.plot(time_axis, np.real(fid))
    kxlabel(r'time, $\mu$s')
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.0)
    kgrid()

    # Frequency axis, interpulse delay increment is timestep/2
    # DIV: f8c0ed3b06d13f380c3b08
    freq_axis, _, _ = fft_freq_axis(
        parameters['npoints'], parameters['timestep'] / 2, parameters['zerofill'] - parameters['npoints']
    )
    freq_axis = freq_axis * 1e-6

    # Plot the spectrum
    plt.subplot(2, 1, 2)
    plt.plot(freq_axis, np.real(spectrum))
    kxlabel('frequency, MHz')
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.0)
    kgrid()

    plt.show()

    spinach_capture(fid=fid, freq_axis=freq_axis, spectrum=spectrum)


if __name__ == '__main__':
    eseem_nitroxide_powder()
