"""
Simulates toroid hard and shaped pulses under Skinner et al.

Syntax:

    response, fig = toroid_response_map(rf_hz, pulse_dt, offset_hz, radii_m)

Parameters:

    rf_hz      - two-row Cartesian waveform in Hz at the outer
                 radius; np.array([[0], [25e3]]) gives the
                 Fig. 8A hard pulse

    pulse_dt   - slice durations in seconds; 3.74e-6 for Fig. 8A

    offset_hz  - resonance offsets in Hz; Fig. 8A uses +/-1.5 kHz

    radii_m    - sample radii in metres spanning 1-6 mm

Outputs:

    response   - x magnetisation by radius and offset, plus
                 the radial integral at each offset

    fig        - offset-radius response and detected profile

Source: Skinner et al., J. Magn. Reson. 209, 282-290 (2011).
DOI: 10.1016/j.jmr.2011.01.026, Eqs. (1),(3), Fig. 8A.
With np.array([[0], [25e3]]) and 3.74e-6, this simulates the
rectangular Fig. 8A benchmark, not the shaped pulse in Fig. 8B.

Translated from toroid_response_map.m

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from scipy.sparse.linalg import norm as spnorm
import matplotlib.pyplot as plt

from spintropy import (
    add_citation,
    assume,
    basis,
    create,
    hamiltonian,
    kfigure,
    kgrid,
    ktitle,
    kxlabel,
    kylabel,
    kzlabel,
    operator,
    parfor,
    state,
)
from spintropy.examples.optimal_control.case_studies.Skinner_JMR_2011.toroid_offset_column import (
    toroid_offset_column,
)


@add_citation('Skinner2011', 'Robust RF pulses for toroid cavity NMR')
def toroid_response_map(rf_hz, pulse_dt, offset_hz, radii_m):
    """Radius and offset response of a pulse in a toroid probe."""

    # Magnetic field and isotope
    sys = {'magnet': 14.1}
    sys['isotopes'] = ['1H']

    # Chemical shift, ppm
    inter = {'zeeman': {'scalar': [0]}}

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Normalised initial and target states
    rho_z = state(spin_system, 'Lz', 0)
    rho_z = rho_z / spnorm(rho_z)
    rho_x = state(spin_system, 'Lx', 0)
    rho_x = rho_x / spnorm(rho_x)

    # Control and offset operators
    lx = operator(spin_system, 'Lx', 0)
    ly = operator(spin_system, 'Ly', 0)
    lz = operator(spin_system, 'Lz', 0)

    # Drift Hamiltonian
    H, _ = hamiltonian(assume(spin_system, 'nmr'))

    # Preallocate the radius-by-offset response
    mag_x = np.zeros((np.size(radii_m), np.size(offset_hz)))

    # Inverse-radius RF scaling
    rf_scale = 6e-3 / radii_m

    # Loop over resonance offsets
    # DIV: 384358d95be7c6e87c7fde
    columns = parfor(
        toroid_offset_column,
        range(np.size(offset_hz)),
        (H, offset_hz, lz, radii_m, rf_scale, rf_hz, spin_system, lx, ly, pulse_dt, rho_z, rho_x),
    )

    # Store the response columns
    for n_offset, column in enumerate(columns):
        mag_x[:, n_offset] = column

    # Package the radius-by-offset response
    response = {'radii_m': radii_m}
    response['offset_hz'] = offset_hz
    response['mag_x'] = mag_x

    # Apply the equal-radius detection integral
    response['detected'] = np.trapezoid(mag_x, radii_m, axis=0) / (radii_m[-1] - radii_m[0])

    # Start the response figure
    # DIV: 0e6e74d574f79045c6d545
    fig = kfigure()

    # Plot the spatial-offset surface
    # DIV: 9d0f6e21464185136c0213
    ax = fig.add_subplot(1, 2, 1, projection='3d')
    offset_grid, scale_grid = np.meshgrid(offset_hz / 1e3, rf_scale)
    surface = ax.plot_surface(offset_grid, scale_grid, mag_x, edgecolor='none', cmap='viridis')
    kxlabel('offset (kHz)')
    kylabel('relative $B_1$')
    kzlabel('$M_x$')
    ktitle('toroid radial response')
    plt.colorbar(surface, ax=ax)
    ax.view_init(elev=25, azim=35 - 90)
    ax.set_proj_type('ortho')

    # Plot the detected offset profile
    plt.subplot(1, 2, 2)
    plt.plot(offset_hz / 1e3, response['detected'], linewidth=1.5)
    kxlabel('offset (kHz)')
    kylabel('detected $M_x$')
    ktitle('radius-weighted signal')
    plt.ylim([-1, 1])
    kgrid()

    return response, fig
