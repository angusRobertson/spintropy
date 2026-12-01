"""
Amplitude-mode homonuclear TOCSY pulse sequence from:

    https://doi.org/10.1016/0022-2364(83)90226-3
    https://doi.org/10.1021/ja00295a052
    https://doi.org/10.1016/0022-2364(85)90018-6

Syntax:

    fid = tocsy(spin_system, parameters, H, R, K)

Parameters:

    parameters['sweep']     -  sweep widths, Hz

    parameters['npoints']   -  number of points for both
                               dimensions

    parameters['spins']     -  nuclei on which the sequence runs,
                               specified as ['1H'], ['13C'], etc.

    parameters['tmix']      -  mixing time, seconds

    parameters['lamp']      -  spin-lock power, Hz

    parameters['rho0']      -  initial state

    H - Hamiltonian matrix, received from context function

    R - relaxation superoperator, received from context function

    K - kinetics superoperator, received from context function

Outputs:

    fid['cos'], fid['sin']  -  sine and cosine components
                               of the States quadrature

Note: this is an ideal continuous-spin-lock TOCSY, not an
      explicit MLEV, DIPSI, WALTZ, or clean-TOCSY composite
      pulse-train simulation.

Note: the mixing time evolution runs under the full Liouvillian
      L = H + 1j*R + 1j*K, meaning that relaxation and kinetics are
      active during the spin lock.

Translated from tocsy.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=tocsy.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, state, operator, step, evolution


@add_citation('Braunschweiler1983', 'Coherence transfer by isotropic mixing')
@add_citation('Davis1985', 'Homonuclear Hartmann-Hahn spectroscopy')
@add_citation('Bax1985', 'MLEV-17 homonuclear magnetization transfer')
def tocsy(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> dict:
    """Amplitude-mode homonuclear TOCSY pulse sequence."""

    # Consistency check
    _grumble(spin_system, parameters, H, R, K)

    # Compose Liouvillian
    L = H + 1j * R + 1j * K

    # Coherent evolution timestep
    timestep = 1.0 / np.asarray(parameters['sweep'])

    # Detection state
    coil = state(spin_system, 'L+', parameters['spins'][0], 'cheap')

    # Pulse operators
    Lp = operator(spin_system, 'L+', parameters['spins'][0])
    Lx = (Lp + Lp.conj().T) / 2
    Ly = (Lp - Lp.conj().T) / 2j

    # First pulse
    rho = step(spin_system, Lx, parameters['rho0'], np.pi / 2)

    # F1 evolution
    rho_stack = evolution(spin_system, L, None, rho, timestep[0], parameters['npoints'][0] - 1, 'trajectory')

    # Mixing time under spin-lock
    rho_stack_cos = evolution(
        spin_system, L + 2 * np.pi * parameters['lamp'] * Lx, None, rho_stack, parameters['tmix'], 1, 'final'
    )
    rho_stack_sin = evolution(
        spin_system, L + 2 * np.pi * parameters['lamp'] * Ly, None, rho_stack, parameters['tmix'], 1, 'final'
    )

    # F2 evolution
    fid = {}
    fid['cos'] = evolution(spin_system, L, coil, rho_stack_cos, timestep[1], parameters['npoints'][1] - 1, 'observable')
    fid['sin'] = evolution(spin_system, L, coil, rho_stack_sin, timestep[1], parameters['npoints'][1] - 1, 'observable')

    return fid


def _grumble(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> None:
    """Consistency enforcement."""
    if spin_system['bas']['formalism'] not in ('sphten-liouv', 'zeeman-liouv'):
        raise ValueError('this function is only available for sphten-liouv and zeeman-liouv formalisms.')
    for mat in [H, R, K]:
        if not isinstance(mat, (np.ndarray, sps.spmatrix)):
            raise ValueError('H, R and K arguments must be matrices.')
    if not (H.shape == R.shape == K.shape):
        raise ValueError('H, R and K matrices must have the same dimension.')
    if 'sweep' not in parameters:
        raise ValueError('sweep width should be specified in parameters["sweep"] variable.')
    elif len(parameters['sweep']) != 2:
        raise ValueError('parameters["sweep"] array should have exactly two elements.')
    if 'spins' not in parameters:
        raise ValueError('working spins should be specified in parameters["spins"] variable.')
    elif len(parameters['spins']) != 1:
        raise ValueError('parameters["spins"] cell array should have exactly one element.')
    if 'npoints' not in parameters:
        raise ValueError('number of points should be specified in parameters["npoints"] variable.')
    elif len(parameters['npoints']) != 2:
        raise ValueError('parameters["npoints"] array should have exactly two elements.')
    if 'tmix' not in parameters:
        raise ValueError('mixing time should be specified in parameters["tmix"] variable.')
    elif np.size(parameters['tmix']) != 1:
        raise ValueError('parameters["tmix"] array should have exactly one element.')


# There is a theory which states that if ever anyone discovers exactly what
# the Universe is for and why it is here, it will instantly disappear and
# be replaced by something even more bizarre and inexplicable. There is
# another theory mentioned, which states that this has already happened.
#
# Douglas Adams, "Hitchhiker's Guide to the Galaxy"
