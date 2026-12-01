"""
Fokker-Planck imaging simulation context. Generates the Hamiltonian,
the relaxation superoperator, the kinetics superoperator, the Fokker-
Planck spatial dynamics generator (including diffusion and flow), gra-
dient operators, and passes all of that to the pulse sequence, which
should be supplied as a handle. Syntax:

    answer = imaging(spin_system, pulse_sequence, parameters)

Parameters:

    pulse_sequence        - pulse sequence function handle. See the
                            experiments directory for the list of
                            pulse sequences that ship with Spinach.

    parameters['u']       - X components of the velocity vectors
                            for each point in the sample, m/s

    parameters['v']       - Y components of the velocity vectors
                            for each point in the sample, m/s

    parameters['w']       - Z components of the velocity vectors
                            for each point in the sample, m/s

    parameters['diff']    - diffusion coefficient or 3x3 tensor, m^2/s
                            for situations when this parameter is the
                            same in every voxel

    parameters['dxx']     - Cartesian components of the diffusion
    parameters['dxy']       tensor for each voxel of the sample
         ...
    parameters['dzz']

    parameters['dims']    - dimensions of the 3D box, meters

    parameters['npts']    - number of points in each dimension
                            of the 3D box

    parameters['deriv']   - ['fourier'] uses Fourier diffe-
                            rentiation matrices; ['period', n]
                            requests n-point central finite-
                            difference matrices with periodic
                            boundary conditions

Three types of phantoms must be specified. The relaxation theory phantom
contains relaxation superoperators and their coefficients in each voxel,
specified in the following way:

                parameters['rlx_ph'] = [Ph1, Ph2, ..., PhN]
                parameters['rlx_op'] = [R1, R2, ..., RN]

where PhN have the same dimension as the sample voxel grid and RN are re-
laxation superoperators. The initial condition phantom reflects the fact
that different voxels might start off in a different spin state. It must
be specified in the following way:

                parameters['rho0_ph'] = [Ph1, Ph2, ..., PhN]
                parameters['rho0_st'] = [rho1, rho2, ..., rhoN]

where PhN have the same dimension as the sample voxel grid and rhoN are
spin states obtained from state() function. The detection state phantom
reflects the fact that different voxels might be detected at different
angles and with different sensitivity. It must be specified in the follo-
wing way:

                parameters['coil_ph'] = [Ph1, Ph2, ..., PhN]
                parameters['coil_st'] = [rho1, rho2, ..., rhoN]

where PhN have the same dimension as the sample voxel grid and rhoN are
spin states obtained from state() function.

Outputs:

    This function returns whatever the pulse sequence returns.

Note: the direct product order is Z(x)Y(x)X(x)Spin, this cor-
      responds to a column-wise vectorization of a 3D array
      with dimensions ordered as [X Y Z].

Translated from imaging.m

MATLAB implementation author(s):

    a.j.allami@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=Imaging.m

"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import scipy.sparse as sps

from spintropy import (
    report,
    banner,
    assume,
    hamiltonian,
    frqoffset,
    kinetics,
    g2fplanck,
    v2fplanck,
    Polyadic,
    Opium,
    num2str,
)


def imaging(
    spin_system: dict,
    pulse_sequence: Callable[..., Any],
    parameters: dict,
) -> object:
    """
    Fokker-Planck imaging simulation context.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system object.

    pulse_sequence : callable
        Pulse sequence function handle.

    parameters : dict
        Simulation parameters (see module docstring).

    Returns
    -------
    answer : varies
        Whatever the pulse sequence returns.
    """

    # Show the banner
    banner(spin_system, 'sequence_banner')

    # Shallow copy, so that the work below does not write into the caller's dict
    parameters = dict(parameters)

    # Check consistency
    _grumble(spin_system, parameters)

    # Set NMR assumptions
    spin_system = assume(spin_system, 'nmr')

    # Call Spinach to build Hamiltonian superoperator
    H, _ = hamiltonian(spin_system)

    # Process channel offsets
    H = frqoffset(spin_system, H, parameters)

    # Call Spinach to build kinetics superoperator
    K = kinetics(spin_system)

    # Get problem dimensions
    spc_dim = int(np.prod(parameters['npts']))
    spn_dim = H.shape[0]
    problem_dim = spc_dim * spn_dim
    report(spin_system, 'lab space problem dimension     ' + num2str(spc_dim))
    report(spin_system, 'spin space problem dimension    ' + num2str(spn_dim))
    report(spin_system, 'Fokker-Planck problem dimension ' + num2str(problem_dim))
    parameters['spc_dim'] = spc_dim
    parameters['spn_dim'] = spn_dim

    # Build relaxation superoperator out of phantoms
    polyadic_cores = [
        [sps.csc_matrix((spc_dim, spc_dim), dtype=complex), sps.csc_matrix((spn_dim, spn_dim), dtype=complex)]
    ]
    for n in range(len(parameters['rlx_ph'])):
        core = [None, None]
        core[0] = sps.diags(parameters['rlx_ph'][n].ravel(order='F'), 0, shape=(spc_dim, spc_dim), format='csc')
        core[1] = parameters['rlx_op'][n]

        # The first phantom takes the place of the zero core, the rest extend the list
        polyadic_cores[n : n + 1] = [core]
    R = Polyadic(polyadic_cores)

    # Decide the initial state
    if 'rho0' not in parameters:
        # Build out of phantoms
        rho0 = 0
        for n in range(len(parameters['rho0_ph'])):
            ph = parameters['rho0_ph'][n].ravel(order='F').reshape(-1, 1)
            st = parameters['rho0_st'][n]
            st = np.asarray(st.toarray()) if sps.issparse(st) else np.asarray(st)
            rho0 = rho0 + np.kron(ph, st if st.ndim == 2 and min(st.shape) > 1 else st.reshape(-1, 1))

        # A single column stays the vector the pulse sequences receive, a stack keeps its columns
        parameters['rho0'] = rho0.ravel() if np.ndim(rho0) == 2 and rho0.shape[1] == 1 else rho0
        report(spin_system, 'initial state built out of phantoms.')

    else:
        # Use initial state as received
        report(spin_system, 'initial state supplied by the user.')

    # Decide the coil state
    if 'coil' not in parameters:
        # Build out of phantoms
        coil = 0
        for n in range(len(parameters['coil_ph'])):
            ph = parameters['coil_ph'][n].ravel(order='F').reshape(-1, 1)
            st = parameters['coil_st'][n]
            st = np.asarray(st.toarray()) if sps.issparse(st) else np.asarray(st)
            coil = coil + np.kron(ph, st if st.ndim == 2 and min(st.shape) > 1 else st.reshape(-1, 1))

        # A single column stays the vector the pulse sequences receive, a stack keeps its columns
        parameters['coil'] = coil.ravel() if np.ndim(coil) == 2 and coil.shape[1] == 1 else coil
        report(spin_system, 'coil state built out of phantoms.')

    else:
        # Use coil state as received
        report(spin_system, 'coil state supplied by the user.')

    # Put the same spin dynamics and chemistry into every voxel
    H = Polyadic([[Opium(spc_dim, 1), H]])
    K = Polyadic([[Opium(spc_dim, 1), K]])

    # Get gradient operators
    G = g2fplanck(spin_system, parameters)

    # Get diffusion and hydrodynamics generators
    F = v2fplanck(spin_system, parameters)

    # Inflate polyadic objects to complex matrices; a plain array is only cast
    if 'polyadic' not in spin_system['sys'].get('enable', []):

        def _inflate_complex(m):
            if isinstance(m, Polyadic):
                return m.inflate().astype(complex)
            if m is None:
                return None
            return sps.csc_matrix(m, dtype=complex) if sps.issparse(m) else np.asarray(m, dtype=complex)

        H = _inflate_complex(H)
        R = _inflate_complex(R)
        K = _inflate_complex(K)
        G = [_inflate_complex(g) for g in G]
        F = _inflate_complex(F)

    # Call the pulse sequence
    answer = pulse_sequence(spin_system, parameters, H, R, K, G, F)

    return answer


def _mat_size(a) -> tuple:
    """The shape of an array, with at least two entries and trailing singletons dropped.

    The shape never has fewer than two entries, and trailing singleton
    dimensions beyond the second are dropped. A bare (N,) array is therefore
    read as the column (N, 1), which is also how imaging consumes phantoms
    (ravel(order='F')).
    """
    shape = list(np.shape(a))
    while len(shape) > 2 and shape[-1] == 1:
        shape.pop()
    while len(shape) < 2:
        shape.append(1)
    return tuple(int(x) for x in shape)


def _mat_ndims(a) -> int:
    """The number of dimensions of an array, as counted by _mat_size, never less than two."""
    return len(_mat_size(a))


def _grumble(spin_system: dict, parameters: dict) -> None:
    """Consistency enforcement for imaging inputs."""

    # Enforce relaxation phantom specification
    if 'rlx_ph' not in parameters or 'rlx_op' not in parameters:
        raise ValueError('relaxation phantom must be provided in parameters.rlx_ph and parameters.rlx_op')
    if not isinstance(parameters['rlx_ph'], list) or not isinstance(parameters['rlx_op'], list):
        raise ValueError('parameters.rlx_ph and parameters.rlx_op must be lists.')
    if len(parameters['rlx_ph']) != len(parameters['rlx_op']):
        raise ValueError('parameters.rlx_ph and parameters.rlx_op must have the same number of elements.')

    # Second dimension has one element if the sample is one-dimensional
    npts = tuple(int(n) for n in np.atleast_1d(np.asarray(parameters['npts'])).ravel())
    if len(npts) == 1:
        npts = (npts[0], 1)

    # If initial state is not provided, enforce building blocks
    if 'rho0' not in parameters:
        if 'rho0_ph' not in parameters or 'rho0_st' not in parameters:
            raise ValueError('initial state phantom must be provided in parameters.rho0_ph and parameters.rho0_st')
        if not isinstance(parameters['rho0_ph'], list) or not isinstance(parameters['rho0_st'], list):
            raise ValueError('parameters.rho0_ph and parameters.rho0_st must be lists.')
        if len(parameters['rho0_ph']) != len(parameters['rho0_st']):
            raise ValueError('parameters.rho0_ph and parameters.rho0_st must have the same number of elements.')
        for n in range(len(parameters['rho0_ph'])):
            if _mat_size(parameters['rho0_ph'][n]) != npts:
                raise ValueError('the size of all initial state phantoms must match parameters.npts')
        for n in range(len(parameters['rlx_ph'])):
            for k in range(len(parameters['rho0_ph'])):
                if _mat_ndims(parameters['rlx_ph'][n]) != _mat_ndims(parameters['rho0_ph'][k]):
                    raise ValueError('all phantoms must have the same number of dimensions.')
                if _mat_size(parameters['rlx_ph'][n]) != _mat_size(parameters['rho0_ph'][k]):
                    raise ValueError('all phantoms must have the same size.')

    # If coil state is not provided, enforce building blocks
    if 'coil' not in parameters:
        if 'coil_ph' not in parameters or 'coil_st' not in parameters:
            raise ValueError('detection state phantom must be provided in parameters.coil_ph and parameters.coil_st')
        if not isinstance(parameters['coil_ph'], list) or not isinstance(parameters['coil_st'], list):
            raise ValueError('parameters.coil_ph and parameters.coil_st must be lists.')
        if len(parameters['coil_ph']) != len(parameters['coil_st']):
            raise ValueError('parameters.coil_ph and parameters.coil_st must have the same number of elements.')
        for n in range(len(parameters['coil_ph'])):
            if _mat_size(parameters['coil_ph'][n]) != npts:
                raise ValueError('the size of all coil phantoms must match parameters.npts')
        for n in range(len(parameters['rlx_ph'])):
            for m in range(len(parameters['coil_ph'])):
                if _mat_ndims(parameters['rlx_ph'][n]) != _mat_ndims(parameters['coil_ph'][m]):
                    raise ValueError('all phantoms must have the same number of dimensions.')
                if _mat_size(parameters['rlx_ph'][n]) != _mat_size(parameters['coil_ph'][m]):
                    raise ValueError('all phantoms must have the same size.')

    # Enforce phantom digitisation consistency
    for n in range(len(parameters['rlx_ph'])):
        if _mat_size(parameters['rlx_ph'][n]) != npts:
            raise ValueError('the size of all relaxation phantoms must match parameters.npts')

    # Make sure pixel counts are integers
    if 'image_size' in parameters:
        if not all(x % 2 for x in parameters['image_size']):
            raise ValueError('all elements of parameters.image_size must be odd integers.')

    # Enforce no irrep mathematics
    if spin_system['comp'].get('sym_group'):
        raise ValueError('symmetry treatment is not supported in imaging simulations.')
