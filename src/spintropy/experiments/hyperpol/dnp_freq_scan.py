"""
Microwave frequency scan steady-state DNP experiment. Returns the
steady-state population of the user-specified states as a function
of microwave irradiation frequency.

Syntax:

    dnp = dnp_freq_scan(spin_system, parameters, H, R, K)

Parameters:

    parameters['mw_pwr']    - microwave power, rad/s
    parameters['mw_frq']    - row vector of microwave frequency offsets
                              (rad/s) relative to the reference g-factor
    parameters['g_ref']     - reference g-factor around which frequency
                              offsets are specified
    parameters['rho0']      - thermal equilibrium state
    parameters['coil']      - coil state vector or a horizontal stack thereof
    parameters['mw_oper']   - microwave irradiation operator
    parameters['ez_oper']   - Lz operator on the electrons (LvN path)
    parameters['method']    - 'fp-backs', 'fp-gmres' for Fokker-Planck,
                              'lvn-backs', 'lvn-gmres' for Liouville-von Neumann
    parameters['nphases']   - number of MW phases (Fokker-Planck path only)

    H - Hamiltonian matrix, received from context function
    R - relaxation superoperator, received from context function
    K - kinetics superoperator, received from context function

Outputs:

    dnp - an array of steady state expectation values for the
          states specified in parameters['coil'] at each of the
          microwave frequencies supplied

Note: the relaxation superoperator must NOT be thermalized for
      this type of calculation (inter.equilibrium='zero').

With polyadics enabled, fp-gmres uses implicit FFT differentiation
and a static Fourier-block preconditioner. Direct backslash and
LvN methods keep their explicit implementations.

Translated from dnp_freq_scan.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    alexander.karabanov@nottingham.ac.uk
    walter.kockenberger@nottingham.ac.uk
    mariagrazia.concilio@sjtu.edu.cn

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=dnp_freq_scan.m

"""

from __future__ import annotations

import functools

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sps
import scipy.sparse.linalg as spla

from spintropy import Opium, Polyadic, spin, condest, fftdiff, fourdif, isnumeric, parfor


def _dnp_freq_scan_fp_algorithm(
    n, mw_frq, parameters, H_rep, R_rep, K_rep, MW, PT, b, spn_dim, spc_dim, use_poly, static_gen, wave_nums
):
    """One microwave frequency, Fokker-Planck path."""

    # Build the evolution generator without materialising FFT cores
    L = H_rep + 1j * R_rep + 1j * K_rep + MW + 1j * mw_frq[n] * PT
    if not use_poly:
        L = sps.csc_matrix(L)

    # Get the steady state DNP
    if parameters['method'] == 'fp-gmres':
        # Precondition implicit GMRES with spin-sized Fourier blocks
        if use_poly:
            inverses: list = [None] * spc_dim
            for phase in range(spc_dim):
                inverses[phase] = _block_inverse(static_gen, mw_frq[n] * wave_nums[phase], spn_dim)

            # Run using preconditioned GMRES on the generator and preconditioner actions
            # DIV: 9df1d3a9d7a4cb77c3a28b
            precond = functools.partial(_phase_inverse, inverses=inverses, spn_dim=spn_dim, spc_dim=spc_dim)
            big_inv, flag = spla.gmres(
                spla.LinearOperator((b.size, b.size), matvec=functools.partial(_generator_action, L), dtype=complex),
                b,
                restart=min(10, b.size),
                rtol=1e-10,
                maxiter=b.size,
                M=spla.LinearOperator((b.size, b.size), matvec=precond, dtype=complex),
            )
            if flag != 0:
                # DIV: 2a4eb42e77c49ea8ad879c
                relres = np.linalg.norm(precond(b - _generator_action(L, big_inv))) / np.linalg.norm(precond(b))
                raise ValueError(f'implicit DNP GMRES failed: flag={flag:d}, relative residual={relres:g}.')

        else:
            # Run using preconditioned GMRES
            big_inv, _ = spla.gmres(
                -1j * L,
                b,
                restart=10,
                rtol=1e-10,
                maxiter=len(b),
                M=spla.LinearOperator(L.shape, lambda x: spla.spsolve(L, x)),
            )

    elif parameters['method'] == 'fp-backs':
        # Use scipy's sparse solver
        big_inv = spla.spsolve(-1j * L, b)

    else:
        # Complain and bomb out
        raise ValueError('unknown solver.')

    # Fold phase dimension and compute observables
    folded = np.mean(big_inv.reshape((spn_dim, spc_dim), order='F'), axis=1)
    return parameters['coil'].conj().T @ folded


def _generator_action(L, x):
    """The Fokker-Planck generator of the steady state problem, applied to a vector."""

    # Minus the imaginary unit times the evolution generator
    return -1j * (L @ x)


def _block_inverse(static_gen, shift, spn_dim):
    """LU factors of one spin-sized Fourier block, as a function that solves with them."""

    # Sparse blocks are factorised by the sparse solver
    if sps.issparse(static_gen):
        block = sps.csc_matrix(-1j * static_gen + shift * sps.eye(spn_dim, format='csc'))
        return spla.splu(block).solve

    # Dense blocks are factorised by the dense solver
    return functools.partial(sla.lu_solve, sla.lu_factor(-1j * static_gen + shift * np.eye(spn_dim)))


def _phase_inverse(rhs, inverses, spn_dim, spc_dim):
    """Apply the inverse static generator in the Fourier phase basis."""

    # Transform the phase coordinate while keeping spin states contiguous
    answer = np.fft.fft(np.asarray(rhs, dtype=complex).reshape((spn_dim, spc_dim), order='F'), axis=1)

    # Solve the independent spin-sized Fourier blocks
    for phase in range(spc_dim):
        answer[:, phase] = inverses[phase](np.ascontiguousarray(answer[:, phase]))

    # Return to the physical phase coordinate and vectorise
    answer = np.fft.ifft(answer, axis=1)
    return answer.ravel(order='F')


def _dnp_freq_scan_lvn_algorithm(n, mw_frq, parameters, L, b):
    """One microwave frequency, Liouville space path."""

    # Add electron offset terms to the Hamiltonian
    L_curr = sps.csc_matrix(L - mw_frq[n] * parameters['ez_oper'])

    # Get the steady state DNP
    if parameters['method'] == 'lvn-gmres':
        # Get the preconditioner
        ilu = spla.spilu(L_curr, drop_tol=1e-6)
        M = spla.LinearOperator(L_curr.shape, ilu.solve)

        # Run using preconditioned GMRES
        rho_ss, _ = spla.gmres(-1j * L_curr, b, restart=10, rtol=1e-10, maxiter=len(b), M=M)

    elif parameters['method'] == 'lvn-backs':
        # Run using scipy's sparse solver, ordering the columns on the pattern of A+A'
        # DIV: 86f70769665e5a4213d61b
        rho_ss = spla.spsolve(-1j * L_curr, b, permc_spec='MMD_AT_PLUS_A')

    else:
        # Complain and bomb out
        raise ValueError('unknown solver.')

    # Compute observables
    return parameters['coil'].conj().T @ rho_ss


def dnp_freq_scan(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """Microwave frequency scan steady-state DNP experiment."""

    # Check consistency
    _grumble(spin_system, parameters, H, R, K)

    # Damp the trace direction and check
    R_diag = R.diagonal() if sps.issparse(R) else np.diag(R)
    R = R.copy()
    if spin_system['bas']['formalism'] == 'sphten-liouv':
        # Unit state carries the trace
        R[0, 0] = -np.mean(np.abs(R_diag))

    elif spin_system['bas']['formalism'] == 'zeeman-liouv':
        # Trace direction is the stretched unit matrix
        dim = int(np.sqrt(R.shape[0]))
        u0 = sps.eye(dim, format='csc').reshape((dim**2, 1), order='F')
        R = R - (np.mean(np.abs(R_diag)) / dim) * (u0 @ u0.conj().T)

        # A dense superoperator stays an array
        # DIV: 9d555b9c86722ca88311f9
        if isinstance(R, np.matrix):
            R = np.asarray(R)

    # Refuse a Liouvillian the solvers below cannot be trusted on
    Rc = condest(R)
    if Rc > 1e9:
        raise ValueError('R must be non-singular.')
    if any(theory in spin_system['rlx']['theories'] for theory in ('redfield', 'naka-zwan')) and (
        Rc > 1 / spin_system['tols']['rlx_integration']
    ):
        raise ValueError('R acuracy too low, reduce spin_system.tols.rlx_integration')

    mw_frq = np.asarray(parameters['mw_frq']).ravel()

    # Get coil dimensions
    coil = parameters['coil']
    if coil.ndim == 1:
        n_coils = 1
    else:
        n_coils = coil.shape[1]

    # Preallocate the answer
    dnp = np.zeros((len(mw_frq), n_coils), dtype=complex)

    method = parameters['method']

    if method in ('fp-backs', 'fp-gmres'):
        # Fokker-Planck path

        # Translate frequency offsets
        carrier_freq = (
            -spin('E')[1] * (parameters['g_ref'] / spin_system['tols']['freeg']) * spin_system['inter']['magnet']
        )
        mw_frq = carrier_freq + mw_frq

        # Get problem dimensions
        # DIV: b32b0af11887a5d03e9038
        spc_dim = int(parameters['nphases'])
        spn_dim = H.shape[0]

        # Select the implicit derivative for the iterative solver only
        use_poly = ('polyadic' in spin_system['sys']['enable']) and (method == 'fp-gmres')
        deriv_system = dict(spin_system)
        if not use_poly:
            deriv_system['sys'] = dict(spin_system['sys'])
            deriv_system['sys']['enable'] = [option for option in spin_system['sys']['enable'] if option != 'polyadic']
        phases, d_dphi = fourdif(deriv_system, spc_dim, 1)

        # Keep the spin-sized static generator for Fourier-block solves
        static_gen = H + 1j * R + 1j * K
        wave_nums = fftdiff(1, spc_dim, 2 * np.pi / spc_dim)
        if spc_dim % 2 == 0:
            wave_nums[spc_dim // 2] = 0

        # Lift operators without opening implicit Fourier factors
        cosines = sps.diags(np.cos(phases), 0, shape=(spc_dim, spc_dim), format='csc')
        if use_poly:
            PT = Polyadic([[d_dphi, Opium(spn_dim, 1)]])
            H_rep = Polyadic([[Opium(spc_dim, 1), H]])
            R_rep = Polyadic([[Opium(spc_dim, 1), R]])
            K_rep = Polyadic([[Opium(spc_dim, 1), K]])
            MW = Polyadic([[cosines, parameters['mw_pwr'] * parameters['mw_oper']]])
        else:
            PT = sps.kron(d_dphi, sps.eye(spn_dim, format='csc'))
            H_rep = sps.kron(sps.eye(spc_dim, format='csc'), H)
            R_rep = sps.kron(sps.eye(spc_dim, format='csc'), R)
            K_rep = sps.kron(sps.eye(spc_dim, format='csc'), K)
            MW = parameters['mw_pwr'] * sps.kron(cosines, parameters['mw_oper'])

        # Precompute the right hand side
        # DIV: 389af3b546b40cff4b8720
        rho0_dense = (
            parameters['rho0'].toarray().ravel()
            if sps.issparse(parameters['rho0'])
            else np.asarray(parameters['rho0']).ravel()
        )
        b = R_rep @ np.kron(np.ones(spc_dim), rho0_dense)

        # Loop in parallel over the frequencies
        dnp_rows = parfor(
            _dnp_freq_scan_fp_algorithm,
            range(len(mw_frq)),
            (mw_frq, parameters, H_rep, R_rep, K_rep, MW, PT, b, spn_dim, spc_dim, use_poly, static_gen, wave_nums),
        )

        # Collect the frequency rows into the answer
        for n in range(len(mw_frq)):
            dnp[n, :] = dnp_rows[n]

    elif method in ('lvn-gmres', 'lvn-backs'):
        # Liouville space path

        # Translate frequency offsets
        mw_frq = (
            mw_frq
            - spin('E')[1]
            * spin_system['inter']['magnet']
            * (parameters['g_ref'] - spin_system['tols']['freeg'])
            / spin_system['tols']['freeg']
        )

        # Compose the Liouvillian
        L = sps.csc_matrix(H + 1j * R + 1j * K + (parameters['mw_pwr'] / 2) * parameters['mw_oper'])

        # Precompute the right hand side
        b = R @ parameters['rho0']
        if sps.issparse(b):
            b = b.toarray()
        b = np.asarray(b).ravel()

        # Loop in parallel over the frequencies
        dnp_rows = parfor(_dnp_freq_scan_lvn_algorithm, range(len(mw_frq)), (mw_frq, parameters, L, b))

        # Collect the frequency rows into the answer
        for n in range(len(mw_frq)):
            dnp[n, :] = dnp_rows[n]

    else:
        raise ValueError('unknown calculation method.')

    return dnp


# DIV: 5dbc9bdbba76a1269b9374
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
    if (
        not (isinstance(H, np.ndarray) or sps.issparse(H))
        or not (isinstance(R, np.ndarray) or sps.issparse(R))
        or not (isinstance(K, np.ndarray) or sps.issparse(K))
        or not isnumeric(H)
        or not isnumeric(R)
        or not isnumeric(K)
        or not (np.ndim(H) <= 2)
        or not (np.ndim(R) <= 2)
        or not (np.ndim(K) <= 2)
    ):
        raise ValueError('H, R and K arguments must be matrices.')
    if not np.all(np.shape(H) == np.shape(R)) or not np.all(np.shape(R) == np.shape(K)):
        raise ValueError('H, R and K matrices must have the same dimension.')
    if 'mw_pwr' not in parameters:
        raise ValueError("microwave power should be specified in parameters['mw_pwr']")
    elif np.size(parameters['mw_pwr']) != 1:
        raise ValueError("parameters['mw_pwr'] array should have exactly one element.")
    if 'mw_frq' not in parameters:
        raise ValueError("microwave frequencies should be specified in parameters['mw_frq']")
    elif not np.issubdtype(np.asarray(parameters['mw_frq']).dtype, np.number) or not np.isrealobj(parameters['mw_frq']):
        raise ValueError("elements of parameters['mw_frq'] variable must be real numbers.")
    if 'g_ref' not in parameters:
        raise ValueError("reference g-factor should be specified in parameters['g_ref']")
    elif (
        not np.issubdtype(np.asarray(parameters['g_ref']).dtype, np.number)
        or not np.isrealobj(parameters['g_ref'])
        or not (np.size(parameters['g_ref']) == 1)
    ):
        raise ValueError("parameters['g_ref'] should be a real scalar.")
    if 'rho0' not in parameters:
        raise ValueError("thermal equilibrium state must be specified in parameters['rho0']")
    if 'coil' not in parameters:
        raise ValueError("one or more detection states must be specified in parameters['coil']")
    if 'mw_oper' not in parameters:
        raise ValueError("microwave irradiation operator must be specified in parameters['mw_oper']")
    if 'method' not in parameters:
        raise ValueError("calculation method must be specified in parameters['method']")
    if not isinstance(parameters['method'], str):
        raise ValueError("parameters['method'] must be a character string.")
    if parameters['method'] in ('lvn-gmres', 'lvn-backs'):
        if 'ez_oper' not in parameters:
            raise ValueError("electron Lz operator must be provided in parameters['ez_oper']")
        if spin_system['inter']['assumptions'] != 'esr':
            raise ValueError('LvN formalism requires esr assumptions.')
    if parameters['method'] in ('fp-backs', 'fp-gmres'):
        if 'nphases' not in parameters:
            raise ValueError("MW phase grid size must be specified in parameters['nphases']")
        if (
            not np.issubdtype(np.asarray(parameters['nphases']).dtype, np.number)
            or not np.isrealobj(parameters['nphases'])
            or not (np.size(parameters['nphases']) == 1)
            or np.mod(parameters['nphases'], 1) != 0
            or np.asarray(parameters['nphases']) < 1
        ):
            raise ValueError("parameters['nphases'] must be a positive real integer.")
        if spin_system['inter']['assumptions'] != 'labframe':
            raise ValueError('FP formalism requires labframe assumptions.')
