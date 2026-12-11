"""
Shaped pulse in amplitude-frequency coordinates using Fokker-Planck
formalism (Eqn. 33 in http://dx.doi.org/10.1016/j.jmr.2016.07.005).

Syntax:

    rho, traj, P = shaped_pulse_af(spin_system, L0, Lx, Ly, rho,
                                    rf_frq_list, rf_amp_list,
                                    rf_dur_list, rf_phi,
                                    max_rank, method)

Parameters:

    L0          - drift Liouvillian that continues
                  running in the background

    Lx          - X projection of the RF operator

    Ly          - Y projection of the RF operator

    rho         - initial state vector or a horizontal
                  stack thereof

    rf_frq_list - a vector of RF frequencies at each
                  time slice (relative to the offsets
                  and/or rotating frames that were
                  used to make the background L0 that
                  you have supplied), Hz

    rf_amp_list - a vector of RF amplitudes at each
                  time slice, rad/s

    rf_dur_list - a vector of time slice durations,
                  in seconds

    rf_phi      - RF phase of the first pulse slice

    max_rank    - maximum rank of the Fokker-Planck
                  theory, increase until the answer
                  stops changing, 2 is a good start

    method      - propagation method, 'expv' for Krylov
                  propagation, 'expm' for exponential
                  propagation, 'evolution' for Spinach
                  evolution function

Outputs:

    rho         - final state vector or a stack thereof

    traj        - system trajectory as a list of length
                  (nsteps+1), the first point is the
                  initial condition

    P           - effective pulse propagator (expensive),
                  only available for the 'expm' method

Note: the pulse is assumed to be piecewise-constant and should be
      supplied with sufficiently fine time discretisation to pro-
      perly reproduce the waveform.

Note: make it dead certain that your frequency has the correct
      sign; wrong sign means that the pulse hits very far away
      from your intended location. This is the principal source
      of bugs when using this function.

With polyadics enabled, expv and evolution use an implicit FFT
phase derivative. The expm method retains an explicit phase
derivative and requires materialisable L0, Lx, and Ly. Action-only
Fourier-flow backgrounds are rejected; disable polyadics before
constructing the background when an explicit propagator is needed.

Translated from shaped_pulse_af.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=shaped_pulse_af.m

"""

from __future__ import annotations

import time
import numpy as np
import scipy.sparse as sps
from spintropy import (
    add_citation,
    report,
    clean_up,
    fourdif,
    isnumeric,
    mtimes_fallback,
    num2str,
    step,
    propagator,
    evolution,
    Opium,
    Polyadic,
)
from spintropy.kernel.backend import get_backend, to_gpu, to_cpu, is_gpu, issparse_any


@add_citation('Kuprov2016', 'Fokker-Planck formalism')
def shaped_pulse_af(
    spin_system: dict,
    L0: np.ndarray | sps.spmatrix,
    Lx: np.ndarray | sps.spmatrix,
    Ly: np.ndarray | sps.spmatrix,
    rho: np.ndarray | sps.spmatrix,
    rf_frq_list: np.ndarray,
    rf_amp_list: np.ndarray,
    rf_dur_list: np.ndarray,
    rf_phi: int | float | np.integer | np.floating,
    max_rank: int,
    method: str = 'expv',
    return_traj: bool = False,
    return_prop: bool = False,
) -> tuple[np.ndarray, list | None, np.ndarray | None]:
    """Shaped pulse in amplitude-frequency coordinates (Fokker-Planck).

    Always returns the triple (rho, traj, P); traj is None unless
    return_traj is set, and P is None unless return_prop is set.

        rho, _, _ = shaped_pulse_af(...)                     # every caller
        rho, traj, _ = shaped_pulse_af(..., return_traj=True)
        rho, _, P = shaped_pulse_af(..., method='expm', return_prop=True)

    Both flags are off by default, so a caller that wants only rho pays
    for neither, which is what every library call site does.

    The trajectory is the expensive one here: building it densifies the
    whole Fokker-Planck state on every pulse slice and RETAINS the folded
    result, so the cost is (nslices+1) x spn_dim x stk_dim complex128. In
    a 3-D imaging context spn_dim runs to tens of millions of voxels x
    spin states, which is tens of GB for a value the caller throws away
    on the next line.
    """

    # Check consistency
    _grumble(spin_system, L0, Lx, Ly, rho, rf_frq_list, rf_amp_list, rf_dur_list, rf_phi, max_rank, method)

    # Ensure RF parameter lists are arrays (scalars become 1-element arrays)
    rf_frq_list = np.atleast_1d(np.asarray(np.real(rf_frq_list), dtype=float))
    rf_amp_list = np.atleast_1d(np.asarray(np.real(rf_amp_list), dtype=float))
    rf_dur_list = np.atleast_1d(np.asarray(np.real(rf_dur_list), dtype=float))

    # Get problem dimensions
    spc_dim = 2 * max_rank + 1
    spn_dim = rho.shape[0]
    stk_dim = rho.shape[1] if rho.ndim > 1 else 1
    report(spin_system, f'lab space problem dimension     {num2str(spc_dim)}')
    report(spin_system, f'spin space problem dimension    {num2str(spn_dim)}')
    report(spin_system, f'state vector stack size         {num2str(stk_dim)}')
    report(spin_system, f'Fokker-Planck problem dimension {num2str(spc_dim * spn_dim)}')

    # Select the phase derivative without changing explicit propagation
    use_poly = 'polyadic' in spin_system['sys']['enable'] and method != 'expm'
    deriv_system = spin_system
    if method == 'expm':
        deriv_system = dict(spin_system)
        deriv_system['sys'] = dict(spin_system['sys'])
        deriv_system['sys']['enable'] = [option for option in spin_system['sys']['enable'] if option != 'polyadic']
    phases, d_dphi = fourdif(deriv_system, spc_dim, 1)

    # Add the overall phase
    phases = phases + rf_phi

    # Build the background Liouvillian
    F0 = Polyadic([[Opium(spc_dim, 1), L0]])

    # Build RF operators at all phases
    cos_diag = sps.diags(np.cos(phases), 0, format='csc')
    sin_diag = sps.diags(np.sin(phases), 0, format='csc')
    F1 = Polyadic([[cos_diag, Lx], [sin_diag, Ly]])

    # Build RF phase turning generator
    M = Polyadic([[d_dphi, Opium(spn_dim, 1)]])

    # Inflate polyadic representations
    if not use_poly:
        F0 = F0.inflate().astype(complex, copy=False)
        F1 = F1.inflate().astype(complex, copy=False)
        M = M.inflate().astype(complex, copy=False)

    # Project the state into the first block
    proj = sps.csc_matrix(([1.0], ([0], [0])), shape=(spc_dim, 1), dtype=complex)
    if sps.issparse(rho):
        if rho.ndim == 1:
            rho = rho.reshape(-1, 1)
        rho = sps.kron(proj, rho, format='csc')
    else:
        proj_d = np.zeros((spc_dim, 1))
        proj_d[0, 0] = 1.0
        if rho.ndim == 1:
            rho = rho.reshape(-1, 1)

        # The projector joins a device state on the device
        # DIV: 6b4d9c6c74c6bdc6b65590
        if is_gpu(rho):
            proj_d = to_gpu(proj_d)
        rho = np.kron(proj_d, rho)

    # Upload pertinent things to GPU
    want_gpu = 'gpu' in spin_system['sys']['enable']
    if want_gpu:
        F0 = to_gpu(F0)
        F1 = to_gpu(F1)
        M = to_gpu(M)
        rho = to_gpu(rho)
        location = 'GPU'
    else:
        location = 'CPU'

    # Get the trajectory going, if requested
    # DIV: 6cd3cdd64dbcd29d2509fa
    traj = None
    if return_traj:
        # Preallocate trajectory array
        traj = [None] * (rf_dur_list.size + 1)

        # Fold the first point state stack back into Liouville space
        traj[0] = _fold_back(rho, spn_dim, spc_dim, stk_dim)

    # Initialize propagator accumulator
    P = None

    # Run the pulse
    if method == 'expv':
        # Start feedback timer
        feedback = time.time()

        # Run Krylov propagation
        for n in range(rf_frq_list.size):
            # Build the generator for this slice
            gen = F0 + rf_amp_list[n] * F1 + 2j * np.pi * rf_frq_list[n] * M

            # Take a step forward
            rho = step(spin_system, gen, rho, rf_dur_list[n])

            # Inform the user
            if (n == rf_frq_list.size - 1) or (time.time() - feedback > 1):
                report(
                    spin_system,
                    f'{location} Krylov propagation step {num2str(n + 1)} of {num2str(rf_frq_list.size)} done.',
                )
                feedback = time.time()

            # Store trajectory
            if return_traj:
                traj[n + 1] = _fold_back(rho, spn_dim, spc_dim, stk_dim)

        # Refuse to compute the propagator
        if return_prop:
            raise ValueError("use 'expm' method to get effective propagator.")

    elif method == 'expm':
        # Get the total propagator going, if requested
        P_tot = None
        if return_prop:
            P_tot = sps.eye(spc_dim * spn_dim, format='csc', dtype=complex)

            # Move the propagator accumulator to GPU
            if want_gpu:
                P_tot = to_gpu(P_tot)

        # Propagate the system
        for n in range(rf_frq_list.size):
            # Build the generator for this slice
            gen = F0 + rf_amp_list[n] * F1 + 2j * np.pi * rf_frq_list[n] * M

            # Compute the exponential propagator explicitly
            PS = propagator(spin_system, gen, rf_dur_list[n])

            # Move the slice propagator to GPU
            if want_gpu:
                PS = to_gpu(PS)

            # Take the step
            # DIV: 487fa6a486303a1aed9749
            rho = mtimes_fallback(spin_system, PS, rho)

            # Store trajectory
            if return_traj:
                traj[n + 1] = _fold_back(rho, spn_dim, spc_dim, stk_dim)

            # Update pulse propagator in Fokker-Planck space
            # DIV: 487fa6a486303a1aed9749
            if return_prop:
                P_tot = clean_up(spin_system, mtimes_fallback(spin_system, PS, P_tot), spin_system['tols']['prop_chop'])

        # Project pulse propagator into Liouville space
        # Break into spatial blocks and sum first column of blocks
        if return_prop:
            # Allocate the block accumulator wherever P_tot lives
            if want_gpu:
                P = get_backend().xp.zeros((spn_dim, spn_dim), dtype=complex)
            else:
                P = np.zeros((spn_dim, spn_dim), dtype=complex)

            # Densify the Fokker-Planck propagator
            if issparse_any(P_tot):
                P_tot_dense = P_tot.toarray()
            elif is_gpu(P_tot):
                P_tot_dense = P_tot
            else:
                P_tot_dense = np.asarray(P_tot)

            for k in range(spc_dim):
                row_start = k * spn_dim
                row_end = (k + 1) * spn_dim
                P = P + P_tot_dense[row_start:row_end, :spn_dim]

    elif method == 'evolution':
        # Use the evolution function
        for n in range(rf_frq_list.size):
            # Build the generator for this slice
            gen = F0 + rf_amp_list[n] * F1 + 2j * np.pi * rf_frq_list[n] * M

            # Call the evolution function
            rho = evolution(spin_system, gen, None, rho, rf_dur_list[n], 1, 'final')

            # Store trajectory
            if return_traj:
                traj[n + 1] = _fold_back(rho, spn_dim, spc_dim, stk_dim)

        # Refuse to compute the propagator
        if return_prop:
            raise ValueError("use 'expm' method to get effective propagator.")

    else:
        # Complain and bomb out
        raise ValueError('unknown propagation method.')

    # Fold the state stack back into Liouville space
    rho = _fold_back(rho, spn_dim, spc_dim, stk_dim)

    # Gather results from the GPU
    if want_gpu:
        rho = to_cpu(rho)
        if return_traj:
            traj = to_cpu(traj)
        if return_prop:
            P = to_cpu(P)

    return rho, traj, P


def _fold_back(rho: np.ndarray | sps.spmatrix, spn_dim: int, spc_dim: int, stk_dim: int) -> np.ndarray:
    """Fold the Fokker-Planck state back into Liouville space.

    Sums over the spatial dimension blocks.
    """

    # Densify the state stack
    if issparse_any(rho):
        rho_full = rho.toarray()
    elif is_gpu(rho):
        rho_full = rho.astype(complex, copy=False)
    else:
        rho_full = np.asarray(rho, dtype=complex)

    # Reshape to (spn_dim, spc_dim, stk_dim) and sum over spatial dim
    reshaped = rho_full.reshape(spn_dim, spc_dim, stk_dim, order='F')
    result = reshaped.sum(axis=1)

    # Squeeze if single stack
    if stk_dim == 1:
        result = result.ravel()

    return result


def _grumble(
    spin_system: dict,
    L0: np.ndarray | sps.spmatrix,
    Lx: np.ndarray | sps.spmatrix,
    Ly: np.ndarray | sps.spmatrix,
    rho: np.ndarray | sps.spmatrix,
    rf_frq_list: np.ndarray,
    rf_amp_list: np.ndarray,
    rf_dur_list: np.ndarray,
    rf_phi: int | float | np.integer | np.floating,
    max_rank: int,
    method: str,
) -> None:
    """Input validation for shaped_pulse_af."""

    if spin_system['bas']['formalism'] not in ('sphten-liouv', 'zeeman-liouv', 'zeeman-wavef'):
        raise ValueError('this function requires a state vector based formalism.')

    for name, mat in [('L0', L0), ('Lx', Lx), ('Ly', Ly)]:
        if not hasattr(mat, 'shape'):
            raise ValueError(f'{name} must be a matrix.')
        if mat.shape[0] != mat.shape[1]:
            raise ValueError('L0, Lx, Ly must be square matrices of the same size.')

    if L0.shape[0] != Lx.shape[0] or Lx.shape[0] != Ly.shape[0]:
        raise ValueError('L0, Lx, Ly must be square matrices of the same size.')

    rho_rows = rho.shape[0]
    if L0.shape[1] != rho_rows:
        raise ValueError('matrix dimensions of L0 and rho must agree.')

    # Test each list as it was passed, before any cast can drop an imaginary part
    rf_frq_array = np.asarray(rf_frq_list) if isnumeric(rf_frq_list) else None
    if (
        rf_frq_array is None
        or (np.iscomplexobj(rf_frq_array) and np.any(rf_frq_array.imag != 0))
        or not np.all(np.isfinite(rf_frq_array))
    ):
        raise ValueError('rf_frq_list must be a vector of finite real numbers.')

    rf_amp_array = np.asarray(rf_amp_list) if isnumeric(rf_amp_list) else None
    if (
        rf_amp_array is None
        or (np.iscomplexobj(rf_amp_array) and np.any(rf_amp_array.imag != 0))
        or not np.all(np.isfinite(rf_amp_array))
    ):
        raise ValueError('rf_amp_list must be a vector of finite real numbers.')

    rf_dur_array = np.asarray(rf_dur_list) if isnumeric(rf_dur_list) else None
    if (
        rf_dur_array is None
        or (np.iscomplexobj(rf_dur_array) and np.any(rf_dur_array.imag != 0))
        or not np.all(np.isfinite(rf_dur_array))
        or np.any(np.real(rf_dur_array) <= 0)
    ):
        raise ValueError('rf_dur_list must be a vector of finite positive real numbers.')

    rf_frq_list = rf_frq_array
    rf_amp_list = rf_amp_array
    rf_dur_list = rf_dur_array

    if rf_frq_list.size != rf_amp_list.size or rf_amp_list.size != rf_dur_list.size:
        raise ValueError('rf_frq_list, rf_amp_list and rf_dur_list must have the same number of elements.')

    if not np.isscalar(rf_phi) or not np.isreal(rf_phi) or not np.isfinite(rf_phi):
        raise ValueError('rf_phi must be a finite real number.')

    if (
        not np.isscalar(max_rank)
        or not np.isreal(max_rank)
        or not np.isfinite(max_rank)
        or max_rank < 1
        or max_rank != int(max_rank)
    ):
        raise ValueError('max_rank must be a finite positive real integer.')

    if not isinstance(method, str):
        raise ValueError('method must be a character string.')
