"""
RIDME on a Cu(II)-NO two electron system at Q-band.

The numerical calculation is done by brute-force time propaga-
tion and numerical powder averaging in Liouville space, inclu-
ding g-factor orientation effects on the dipolar coupling.

Relaxation is included as extended T1/T2 theory.

The analytical calculation is done for isotropic parts of the
electron g-factors.

Translated from ridme_cu_nitroxide.m

Calculation time: seconds.

MATLAB implementation author(s):

    alice.bowen@chem.ox.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np

import matplotlib.pyplot as plt

from spintropy import (
    basis,
    create,
    kfigure,
    kgrid,
    klegend,
    ktitle,
    kxlabel,
    powder,
    ridme,
    scale_figure,
    spinach_capture,
    state,
)


def ridme_cu_nitroxide():
    """RIDME on a Cu(II)-NO two electron system at Q-band."""

    # Spin system parameters: the first electron is Cu, the second
    # is NO, and the coordinates are in Angstrom
    sys = {}
    sys['magnet'] = 1.249
    sys['isotopes'] = ['E', 'E']
    inter = {}
    inter['zeeman'] = {
        'eigs': [
            np.array([2.056, 2.056, 2.205]),  # Copper(II)
            np.array([2.009, 2.006, 2.003]),  # Nitroxide
        ],
        'euler': [[0, 0, 0], [0, 0, 0]],
    }
    inter['coordinates'] = [
        [43, 0, 0],
        [0, 0, 0],
    ]

    # Relaxation theory, rates in Hz
    inter['relaxation'] = ['t1_t2']
    inter['r1_rates'] = [1 / (35e-6), 1 / (2e-3)]
    inter['r2_rates'] = [1 / (1.5e-6), 1 / (1.3e-6)]
    inter['rlx_keep'] = 'labframe'
    inter['equilibrium'] = 'zero'

    # Formalism
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Disable trajectory level SSR algorithms
    sys['disable'] = ['trajlevel']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters: the probe spin is the nitroxide, and
    # nsteps holds the numbers of steps in tau1 and tau2
    parameters = {}
    parameters['rho0'] = state(spin_system, 'Lz', 'E')
    parameters['probe_spin'] = 1
    parameters['stepsize'] = 16e-9
    parameters['nsteps'] = [25, 188]
    parameters['tmix'] = 35e-6
    parameters['spins'] = ['E']
    parameters['grid'] = 'rep_2ang_800pts_sph'

    # Simulation
    answer = powder(spin_system, ridme, parameters, 'esr')

    # Phase cycle processing
    answer['ridme_trace'] = {
        'real': (
            answer['pxpxpx']['real'] + answer['pypypx']['real'] + answer['mxmxpx']['real'] + answer['mymypx']['real']
        ),
        'imag': (
            answer['pxpxpx']['imag'] + answer['pypypx']['imag'] + answer['mxmxpx']['imag'] + answer['mymypx']['imag']
        ),
    }

    # Axis ticks and figure frame
    x_axis = np.linspace(
        -parameters['stepsize'] * parameters['nsteps'][0],
        parameters['stepsize'] * parameters['nsteps'][1],
        parameters['nsteps'][0] + parameters['nsteps'][1] + 1,
    )
    kfigure()
    scale_figure(np.array([1.50, 0.75]))

    # Real parts
    plt.subplot(1, 2, 1)
    kgrid()
    plt.plot(1e6 * x_axis, np.real(np.asarray(answer['pxpxpx']['real']).ravel()))
    plt.plot(1e6 * x_axis, np.real(np.asarray(answer['pypypx']['real']).ravel()))
    plt.plot(1e6 * x_axis, np.real(np.asarray(answer['mxmxpx']['real']).ravel()))
    plt.plot(1e6 * x_axis, np.real(np.asarray(answer['mymypx']['real']).ravel()))
    plt.plot(1e6 * x_axis, np.real(np.asarray(answer['ridme_trace']['real']).ravel()))
    kxlabel(r'time, $\mu$s')
    ktitle('real parts')
    plt.gca().set_xmargin(0.0)
    klegend(['PxPxPx', 'PyPyPx', 'MxMxPx', 'MyMyPx', 'RIDME'])

    # Imaginary parts
    plt.subplot(1, 2, 2)
    kgrid()
    plt.plot(1e6 * x_axis, np.real(np.asarray(answer['pxpxpx']['imag']).ravel()))
    plt.plot(1e6 * x_axis, np.real(np.asarray(answer['pypypx']['imag']).ravel()))
    plt.plot(1e6 * x_axis, np.real(np.asarray(answer['mxmxpx']['imag']).ravel()))
    plt.plot(1e6 * x_axis, np.real(np.asarray(answer['mymypx']['imag']).ravel()))
    plt.plot(1e6 * x_axis, np.real(np.asarray(answer['ridme_trace']['imag']).ravel()))
    kxlabel(r'time, $\mu$s')
    ktitle('imag parts')
    plt.gca().set_xmargin(0.0)
    klegend(['PxPxPx', 'PyPyPx', 'MxMxPx', 'MyMyPx', 'RIDME'])

    plt.show()

    # Record the outputs for parity comparison
    spinach_capture(
        x_axis=x_axis,
        answer_pxpxpx_real=answer['pxpxpx']['real'],
        answer_pypypx_real=answer['pypypx']['real'],
        answer_mxmxpx_real=answer['mxmxpx']['real'],
        answer_mymypx_real=answer['mymypx']['real'],
        answer_ridme_trace_real=answer['ridme_trace']['real'],
        answer_pxpxpx_imag=answer['pxpxpx']['imag'],
        answer_pypypx_imag=answer['pypypx']['imag'],
        answer_mxmxpx_imag=answer['mxmxpx']['imag'],
        answer_mymypx_imag=answer['mymypx']['imag'],
        answer_ridme_trace_imag=answer['ridme_trace']['imag'],
    )


if __name__ == '__main__':
    ridme_cu_nitroxide()
