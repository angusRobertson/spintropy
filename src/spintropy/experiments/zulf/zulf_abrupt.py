"""
Zero-field magnetometry experiment that propagates the initial condition
through an exponential drop in the external magnetic field and then runs
the detection at zero field. Syntax:

    fid = zulf_abrupt(spin_system, parameters, H, R, K)

Parameters:

    ['drop_field']   - the magnetic field that the sample should
                       be dropped to, starting from the field spe-
                       cified in sys['magnet'], Tesla

    ['drop_time']    - drop time, seconds

    ['drop_npoints'] - number of discretisation points in the drop

    ['drop_rate']    - field drop rate, Hz

    ['sweep']        - sweep width during acquisition

    ['npoints']      - number of points during acquisition

    ['detection']    - 'uniaxial' to emulate common ZULF
                       hardware, 'quadrature' for proper
                       frequency sign discrimination

    ['flip_angle']   - pulse flip angle in radians for
                       protons; for other nuclei, this
                       will be scaled by the gamma ratio

Outputs:

     fid             - the free induction decay detected on the
                       internally generated gamma-weighted state

Note: this function ignores the offset parameter and makes its
      own Hamiltonian.

Translated from zulf_abrupt.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=zulf_abrupt.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import spin, state, equilibrium, operator, assume, expdrop, report, hamiltonian, step, evolution, num2str


def zulf_abrupt(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """Zero-field magnetometry with exponential field drop.

    Parameters
    ----------
    spin_system : dict
        Spin system specification dictionary.
    parameters : dict
        Experiment parameters (see module docstring).
    H : array_like
        Hamiltonian matrix.
    R : array_like
        Relaxation superoperator.
    K : array_like
        Kinetics superoperator.

    Returns
    -------
    fid : np.ndarray
        Free induction decay.
    """

    # Check consistency
    _grumble(parameters, H, R, K)

    # Build the coupling Hamiltonian
    ss_zeeman = assume(spin_system, 'labframe', 'zeeman')
    H_z, _ = hamiltonian(ss_zeeman)
    ss_couplings = assume(spin_system, 'labframe', 'couplings')
    H_c, _ = hamiltonian(ss_couplings)

    # Normalise Zeeman to 1 Tesla
    H_z = H_z / spin_system['inter']['magnet']

    # Generate an exponential drop
    drop = expdrop(
        spin_system['inter']['magnet'],
        parameters['drop_field'],
        parameters['drop_time'],
        parameters['drop_npoints'],
        parameters['drop_rate'],
    )
    time_step = parameters['drop_time'] / parameters['drop_npoints']

    # Isotropic thermal equilibrium
    rho = equilibrium(spin_system)

    # Propagate the system through the drop
    for n in range(len(drop)):
        # Take a propagation step
        report(spin_system, 'magnetic field drop step ' + num2str(n + 1) + '/' + num2str(len(drop)) + '...')
        rho = evolution(spin_system, drop[n] * H_z + H_c + 1j * R + 1j * K, None, rho, time_step, 1, 'final')

    # Magnetogyric ratio weights relative to 1H
    gammas = np.asarray(spin_system['inter']['gammas'])
    _, gamma_1H, _ = spin('1H')
    weights = gammas / gamma_1H

    nspins = spin_system['comp']['nspins']

    # Get gamma-weighted detection state
    coil = 0
    for n in range(nspins):
        coil = coil + weights[n] * state(spin_system, ['L+'], [n])

    # Get gamma-weighted pulse operator
    Sy = sps.csr_matrix(H_c.shape, dtype=complex)
    for n in range(nspins):
        Lp = operator(spin_system, ['L+'], [n])
        Lm = operator(spin_system, ['L-'], [n])
        Sy = Sy + weights[n] * (Lp - Lm) / (2j)

    # Apply the pulse
    rho = step(spin_system, Sy, rho, parameters['flip_angle'])

    # Compute the digitization parameter
    timestep = 1.0 / parameters['sweep']

    # Run the detection at zero field
    fid = evolution(spin_system, H_c + 1j * R + 1j * K, coil, rho, timestep, parameters['npoints'] - 1, 'observable')

    # Emulate detection hardware
    if parameters['detection'] == 'uniaxial':
        fid = np.real(fid)
    elif parameters['detection'] == 'quadrature':
        # Do nothing
        pass

    return fid


def _grumble(
    parameters: dict, H: np.ndarray | sps.spmatrix, R: np.ndarray | sps.spmatrix, K: np.ndarray | sps.spmatrix
) -> None:
    """Consistency enforcement for zulf_abrupt."""
    for name, mat in [('H', H), ('R', R), ('K', K)]:
        if not (isinstance(mat, np.ndarray) or sps.issparse(mat)):
            raise ValueError(f'{name} must be a matrix.')
    if not np.all(np.shape(H) == np.shape(R)) or not np.all(np.shape(R) == np.shape(K)):
        raise ValueError('H, R and K matrices must have the same dimension.')
    if 'sweep' not in parameters:
        raise ValueError("sweep width should be specified in parameters['sweep'] variable.")
    sweep = parameters['sweep']
    if (not np.isreal(sweep)) or (not np.isscalar(sweep)) or (sweep <= 0):
        raise ValueError("parameters['sweep'] should be a positive real number.")
    if 'npoints' not in parameters:
        raise ValueError("number of points should be specified in parameters['npoints'] variable.")
    npoints = parameters['npoints']
    if (not np.isreal(npoints)) or (not np.isscalar(npoints)) or (npoints < 1) or (npoints != int(npoints)):
        raise ValueError("parameters['npoints'] should be a positive integer.")
    if 'drop_field' not in parameters:
        raise ValueError("parameters['drop_field'] field is missing.")
    elif (
        not np.issubdtype(np.asarray(parameters['drop_field']).dtype, np.number)
        or not np.isrealobj(parameters['drop_field'])
        or np.size(parameters['drop_field']) != 1
        or np.asarray(parameters['drop_field']) < 0
    ):
        raise ValueError("parameters['drop_field'] should be a non-negative real scalar.")
    if 'drop_time' not in parameters:
        raise ValueError("parameters['drop_time'] field is missing.")
    elif (
        not np.issubdtype(np.asarray(parameters['drop_time']).dtype, np.number)
        or not np.isrealobj(parameters['drop_time'])
        or np.size(parameters['drop_time']) != 1
        or np.asarray(parameters['drop_time']) <= 0
    ):
        raise ValueError("parameters['drop_time'] should be a positive real scalar.")
    if 'drop_npoints' not in parameters:
        raise ValueError("parameters['drop_npoints'] field is missing.")
    elif (
        not np.issubdtype(np.asarray(parameters['drop_npoints']).dtype, np.number)
        or not np.isrealobj(parameters['drop_npoints'])
        or np.size(parameters['drop_npoints']) != 1
        or np.asarray(parameters['drop_npoints']) < 1
        or np.mod(parameters['drop_npoints'], 1) != 0
    ):
        raise ValueError("parameters['drop_npoints'] should be a positive integer.")
    if 'drop_rate' not in parameters:
        raise ValueError("parameters['drop_rate'] field is missing.")
    elif (
        not np.issubdtype(np.asarray(parameters['drop_rate']).dtype, np.number)
        or not np.isrealobj(parameters['drop_rate'])
        or np.size(parameters['drop_rate']) != 1
        or np.asarray(parameters['drop_rate']) <= 0
    ):
        raise ValueError("parameters['drop_rate'] should be a positive real scalar.")
    if 'detection' not in parameters:
        raise ValueError("detection mode must be specified in parameters['detection'].")
    if parameters['detection'] not in ('uniaxial', 'quadrature'):
        raise ValueError("parameters['detection'] must be 'uniaxial' or 'quadrature'.")
    if 'flip_angle' not in parameters:
        raise ValueError("proton flip angle must be specified in parameters['flip_angle'].")
    elif (
        not np.issubdtype(np.asarray(parameters['flip_angle']).dtype, np.number)
        or not np.isrealobj(parameters['flip_angle'])
        or np.size(parameters['flip_angle']) != 1
    ):
        raise ValueError("parameters['flip_angle'] should be a real scalar.")
