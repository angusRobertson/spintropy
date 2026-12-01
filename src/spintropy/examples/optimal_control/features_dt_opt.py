"""
Optimisation of slice durations in a composite inversion pulse with
specified amplitudes, phases, and a constrained overall duration.
The initial guess is

     270(-x)360(x)90(y)270(-y)360(y)90(x)  [Fig. 3]

from https://doi.org/10.1016/0022-2364(83)90133-6 -- the optimisation
demonstrates that a slightly better pulse of the same power and
duration exists.

Translated from features_dt_opt.m

Calculation time: minutes.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from scipy.sparse.linalg import norm as spnorm
from scipy.optimize import minimize, BFGS, Bounds, LinearConstraint
from numpy.fft import fft, fftshift
import matplotlib.pyplot as plt

from spintropy import (
    acquire,
    add_citation,
    apodisation,
    assume,
    basis,
    create,
    DistortionOutputs,
    hamiltonian,
    kfigure,
    ktitle,
    liquid,
    operator,
    plot_1d,
    scale_figure,
    spinach_capture,
    state,
    step,
    tgrape,
)


@add_citation('Shaka1983', 'Dual-compensated composite pulses')
def features_dt_opt():
    """Optimisation of slice durations in a composite inversion pulse."""

    # Set the magnetic field
    sys = {'magnet': 14.1}

    # Put 100 non-interacting spins at equal intervals over the area
    # that needs to be affected by the pulse (25 kHz either side)
    n_spins = 100
    sys['isotopes'] = ['13C'] * n_spins
    inter = {'zeeman': {'scalar': list(np.linspace(-166, 166, n_spins))}}

    # Select a basis set - IK-2 keeps complete basis on each
    # spin in this case, but ignores multi-spin orders
    bas = {'formalism': 'sphten-liouv', 'approximation': 'IK-2', 'prox_level': 1, 'connectivity': 'scalar_couplings'}

    # Run Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Set up initial and target states
    rho_init = state(spin_system, 'Lz', '13C')
    rho_init = rho_init / spnorm(rho_init)
    # Inversion when minimised
    rho_targ = rho_init

    # Get the control operators
    controls = [operator(spin_system, 'Lx', '13C'), operator(spin_system, 'Ly', '13C')]

    # Get the drift Hamiltonian
    drift, _ = hamiltonian(assume(spin_system, 'nmr'))

    # Specify the pulse sequence (rad/s)
    waveform = 2 * np.pi * 2.5e4 * np.array([[-1, 1, 0, 0, 0, 1], [0, 0, 1, -1, 1, 0]])
    dt_old = 10.0 * np.array([3.0, 4.0, 1.0, 3.0, 4.0, 1.0])
    time_unit = 1e-6

    # Optimisation options
    options = {
        'verbose': 2,
        'maxiter': 1000,
        'gtol': 1e-6,
        'xtol': 1e-10,
        'initial_tr_radius': np.sqrt(len(dt_old)),
        'initial_barrier_parameter': 0.1,
    }

    # Target function for optimisation
    # DIV: 5afc97df18f48d90b2c210
    def target_fun(x):
        return tgrape(
            spin_system,
            drift,
            controls,
            waveform,
            x,
            time_unit,
            rho_init,
            rho_targ,
            n_outputs=DistortionOutputs.JACOBIAN,
        )

    # Non-negative durations, kept feasible at every iterate
    lower_bounds = Bounds(np.zeros(len(dt_old)), np.inf, keep_feasible=True)

    # Linear equality constraint: sum of durations = total_dur
    total_dur = np.sum(dt_old)
    lin_constraint = LinearConstraint(np.ones((1, len(dt_old))), total_dur, total_dur)

    # Use scipy's interior-point optimiser with a total duration constraint
    # DIV: 02483d276063c4249ca788
    result = minimize(
        target_fun,
        dt_old,
        jac=True,
        hess=BFGS(),
        method='trust-constr',
        bounds=lower_bounds,
        constraints=[lin_constraint],
        options=options,
    )
    dt_new = result.x

    # Apply the old and the new pulse
    rho_old = rho_init.copy()
    rho_new = rho_init.copy()
    Lx = controls[0]
    Ly = controls[1]
    for n in range(len(dt_new)):
        rho_old = step(spin_system, drift + waveform[0, n] * Lx + waveform[1, n] * Ly, rho_old, dt_old[n] * time_unit)
        rho_new = step(spin_system, drift + waveform[0, n] * Lx + waveform[1, n] * Ly, rho_new, dt_new[n] * time_unit)

    # Set acquisition parameters
    parameters = {}
    parameters['spins'] = ['13C']
    parameters['coil'] = state(spin_system, 'L+', '13C')
    parameters['decouple'] = []
    parameters['offset'] = 0
    parameters['sweep'] = 55000
    parameters['npoints'] = 2048
    parameters['zerofill'] = 16384
    parameters['axis_units'] = 'Hz'
    parameters['invert_axis'] = 1

    # Run the simulation for the initial guess
    parameters['rho0'] = step(spin_system, Ly, rho_old, np.pi / 2)
    fid = liquid(spin_system, acquire, parameters, 'nmr')
    fid = apodisation(spin_system, fid, [['gauss', 10]])
    spectrum_old = fftshift(fft(fid, parameters['zerofill']))

    # Run the simulation for the optimised pulse
    parameters['rho0'] = step(spin_system, Ly, rho_new, np.pi / 2)
    fid = liquid(spin_system, acquire, parameters, 'nmr')
    fid = apodisation(spin_system, fid, [['gauss', 10]])
    spectrum_new = fftshift(fft(fid, parameters['zerofill']))

    # Plot the spectrum before and after optimisation
    kfigure()
    scale_figure(np.array([2.0, 0.75]))
    plt.subplot(1, 2, 1)
    plot_1d(spin_system, np.real(spectrum_old), parameters)
    ktitle('composite inversion, initial guess')
    plt.subplot(1, 2, 2)
    plot_1d(spin_system, np.real(spectrum_new), parameters)
    ktitle('composite inversion, optimised')
    plt.show()

    # Write the old and the new pulses to the console
    print('Old and new durations (microseconds):')
    print(np.column_stack([dt_old, dt_new]))

    spinach_capture(spectrum_old=spectrum_old, spectrum_new=spectrum_new, dt_old=dt_old, dt_new=dt_new)


if __name__ == '__main__':
    features_dt_opt()
