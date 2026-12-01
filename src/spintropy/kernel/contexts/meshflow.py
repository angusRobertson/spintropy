"""
First draft of the magnetohydrodynamics context for microfluidic simu-
lations. Generates evolution generators and passes them on to the pul-
se sequence function, which should be supplied as a handle. Syntax:

    answer = meshflow(spin_system, pulse_sequence, parameters)

Parameters:

    pulse_sequence     - pulse sequence function handle. See the
                         experiments directory for the list of
                         pulse sequences that ship with Spinach.

The following phantoms must be specified: hamiltonian, relaxation, ki-
netics, initial condition, detection state. Operator phantoms must be
specified in the following way:

                  parameters['R_ph'] = [Ph1, Ph2, ..., PhN]
                  parameters['R_op'] = [R1, R2, ..., RN]

where PhN have the same dimension as the sample voxel grid and RN are
relaxation superoperators. Likewise for the following:

                  parameters['K_ph'], parameters['K_op']
                  parameters['H_ph'], parameters['H_op']

The initial condition phantom reflects the fact that different voxels
might start off in a different spin state. It must be specified in the
following way:

                parameters['rho0_ph'] = [Ph1, Ph2, ..., PhN]
                parameters['rho0_st'] = [rho1, rho2, ..., rhoN]

where PhN have the same dimension as the sample voxel grid and rhoN are
spin states obtained from state() function.

The detection state phantom reflects the fact that different voxels mi-
ght be detected at different angles and with different sensitivity. It
must be specified in the following way:

                parameters['coil_ph'] = [Ph1, Ph2, ..., PhN]
                parameters['coil_st'] = [rho1, rho2, ..., rhoN]

where PhN have the same dimension as the sample voxel grid and rhoN are
spin states obtained from state() function.

    parameters['*']    - additional keys may be required by your
                         pulse sequence - check its documentation page

Outputs:

    This function returns whatever the pulse sequence returns.

Translated from meshflow.m

MATLAB implementation author(s):

    a.acharya@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=meshflow.m

"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import scipy.sparse as sps

from spintropy import report, flow_gen, Polyadic, Opium, num2str


def meshflow(
    spin_system: dict,
    pulse_sequence: Callable[..., Any],
    parameters: dict,
) -> object:
    """
    Magnetohydrodynamics context for microfluidic simulations.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system object (must include mesh info).

    pulse_sequence : callable
        Pulse sequence function handle.

    parameters : dict
        Simulation parameters with phantom specifications.

    Returns
    -------
    answer : varies
        Whatever the pulse sequence returns.
    """

    # Check consistency
    _grumble(spin_system, pulse_sequence, parameters)

    # Work on a copy so that the caller's parameters are never written to
    parameters = dict(parameters)

    # Get diffusion and flow generator
    F = flow_gen(spin_system, parameters)

    # Get problem dimensions
    spc_dim = spin_system['mesh']['vor']['ncells']
    spn_dim = spin_system['bas']['basis'].shape[0]
    problem_dim = spc_dim * spn_dim
    report(spin_system, 'lab space problem dimension     ' + num2str(spc_dim))
    report(spin_system, 'spin space problem dimension    ' + num2str(spn_dim))
    report(spin_system, 'Fokker-Planck problem dimension ' + num2str(problem_dim))
    parameters['spc_dim'] = spc_dim
    parameters['spn_dim'] = spn_dim

    # Build Hamiltonian superoperator out of phantoms
    polyadic_cores = [
        [sps.csc_matrix((spc_dim, spc_dim), dtype=complex), sps.csc_matrix((spn_dim, spn_dim), dtype=complex)]
    ]
    for n in range(len(parameters['H_ph'])):
        core = [None, None]
        core[0] = sps.diags(parameters['H_ph'][n].ravel(order='F'), 0, shape=(spc_dim, spc_dim), format='csc')
        core[1] = parameters['H_op'][n]
        polyadic_cores.append(core)
    H = Polyadic(polyadic_cores)

    # Build relaxation superoperator out of phantoms
    polyadic_cores = [
        [sps.csc_matrix((spc_dim, spc_dim), dtype=complex), sps.csc_matrix((spn_dim, spn_dim), dtype=complex)]
    ]
    for n in range(len(parameters['R_ph'])):
        core = [None, None]
        core[0] = sps.diags(parameters['R_ph'][n].ravel(order='F'), 0, shape=(spc_dim, spc_dim), format='csc')
        core[1] = parameters['R_op'][n]
        polyadic_cores.append(core)
    R = Polyadic(polyadic_cores)

    # Build kinetics superoperator out of phantoms
    polyadic_cores = [
        [sps.csc_matrix((spc_dim, spc_dim), dtype=complex), sps.csc_matrix((spn_dim, spn_dim), dtype=complex)]
    ]
    for n in range(len(parameters['K_ph'])):
        core = [None, None]
        core[0] = sps.diags(parameters['K_ph'][n].ravel(order='F'), 0, shape=(spc_dim, spc_dim), format='csc')
        core[1] = parameters['K_op'][n]
        polyadic_cores.append(core)
    K = Polyadic(polyadic_cores)

    # Spin-independent spatial motion
    F = Polyadic([[F, Opium(spn_dim, 1)]])

    # Dummy gradients for now
    G = Polyadic([[sps.csc_matrix((1, 1), dtype=complex)]])

    # Inflate polyadic objects if necessary
    if 'polyadic' not in spin_system['sys'].get('enable', []):
        H = H.inflate()
        R = R.inflate()
        K = K.inflate()
        G = G.inflate()
        F = F.inflate()

    # Build the initial condition out of phantoms
    rho0 = 0
    for n in range(len(parameters['rho0_ph'])):
        ph = parameters['rho0_ph'][n].ravel(order='F').reshape(-1, 1)
        st = parameters['rho0_st'][n]
        st = np.asarray(st.toarray()) if sps.issparse(st) else np.asarray(st)
        rho0 = rho0 + np.kron(ph, st if st.ndim == 2 and min(st.shape) > 1 else st.reshape(-1, 1))

    # A single column stays the vector the pulse sequences receive, a stack keeps its columns
    parameters['rho0'] = rho0.ravel() if np.ndim(rho0) == 2 and rho0.shape[1] == 1 else rho0

    # Build the detection state out of phantoms
    coil = 0
    for n in range(len(parameters['coil_ph'])):
        ph = parameters['coil_ph'][n].ravel(order='F').reshape(-1, 1)
        st = parameters['coil_st'][n]
        st = np.asarray(st.toarray()) if sps.issparse(st) else np.asarray(st)
        coil = coil + np.kron(ph, st if st.ndim == 2 and min(st.shape) > 1 else st.reshape(-1, 1))

    # A single column stays the vector the pulse sequences receive, a stack keeps its columns
    parameters['coil'] = coil.ravel() if np.ndim(coil) == 2 and coil.shape[1] == 1 else coil

    # Call the pulse sequence
    answer = pulse_sequence(spin_system, parameters, H, R, K, G, F)

    return answer


def _grumble(
    spin_system: dict,
    pulse_sequence: Callable[..., Any],
    parameters: dict,
) -> None:
    """Consistency enforcement for meshflow inputs."""
    if 'mesh' not in spin_system:
        raise ValueError('mesh information is missing from the spin_system structure.')
    if 'idx' not in spin_system['mesh']:
        raise ValueError('indexing information is missing from spin_system.mesh structure.')
    if 'vor' not in spin_system['mesh']:
        raise ValueError('Voronoi tessellation information is missing from spin_system.mesh structure.')
    if not callable(pulse_sequence):
        raise ValueError('pulse_sequence argument must be a function handle.')
    if 'H_ph' not in parameters or 'H_op' not in parameters:
        raise ValueError('Hamiltonian phantom must be provided in parameters.H_ph and .H_op')
    if 'R_ph' not in parameters or 'R_op' not in parameters:
        raise ValueError('relaxation phantom must be provided in parameters.R_ph and .R_op')
    if 'K_ph' not in parameters or 'K_op' not in parameters:
        raise ValueError('kinetics phantom must be provided in parameters.K_ph and .K_op')
    if 'rho0_ph' not in parameters or 'rho0_st' not in parameters:
        raise ValueError('initial state phantom must be provided in parameters.rho0_ph and .rho0_st')
    if 'coil_ph' not in parameters or 'coil_st' not in parameters:
        raise ValueError('detection state phantom must be provided in parameters.coil_ph and .coil_st')
