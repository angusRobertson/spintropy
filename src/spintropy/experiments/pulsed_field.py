"""
Magnetisation dynamics under a time-dependent magnetic field along
the Z axis of the laboratory frame with spin-phonon relaxation, as
measured in pulsed-field magnetometry of molecular magnets. The
field profile is replaced by a staircase; on each stair the Hamil-
tonian is constant, the spin-phonon dissipator is rebuilt in the
eigenbasis of that Hamiltonian, and the density matrix is propa-
gated in that eigenbasis by a symmetric split: exact coherent
phases for half a stair, the dissipative step to second order in
the dissipator times the stair width, and the phases again. The
dissipator times the stair width must be small; the coherent part
is treated exactly for any stair width. The dissipator is applied
as Hilbert space matrix products (see rlx_phonon.py), so the cost
of a stair is cubic in the dimension of the Hilbert space. Syntax:

    answer = pulsed_field(spin_system, parameters, H, R, K)

Parameters:

    parameters['field_prof']   - callable returning the field
                                 in Tesla at a time in seconds

    parameters['hzeeman']      - Zeeman operator per Tesla, rad/s/T,
                                 Hilbert space, supplied by the con-
                                 text when 'zeeman_op' is requested
                                 in parameters['needs']

    parameters['timestep']     - stair width, seconds

    parameters['nsteps']       - number of stairs

    parameters['coil']         - Hermitian Hilbert space observable
                                 operator or a list of them

    parameters['phonon_x']     - spin-phonon coupling operator, see
                                 rlx_phonon.py

    parameters['phonon_i0']    - phonon spectral density prefactor,
                                 see rlx_phonon.py

    parameters['phonon_alpha'] - phonon spectral density exponent,
                                 1 or above, see rlx_phonon.py

    parameters['nout']         - number of stairs between recorded
                                 observable values

    H - Hamiltonian received from the context function, Hilbert
        space, containing the Zeeman term at sys['magnet']=1 Tesla;
        the function removes that term and adds the field of
        each stair itself

    R - relaxation superoperator received from the context
        function; ignored, the spin-phonon dissipator is built
        here at every stair

    K - kinetics superoperator received from the context
        function; ignored

Outputs:

    answer['t']     - one-dimensional array of recording times,
                      seconds

    answer['field'] - one-dimensional array of field values at
                      those times, Tesla

    answer['obs']   - two-dimensional array of observable expec-
                      tation values, one row per recording time
                      and one column per coil

Note: the sequence works in zeeman-hilb formalism under the crystal
      and powder contexts, which assemble the anisotropic part of
      the Hamiltonian; the liquid context drops that part, and with
      it the crystal field of a giant spin. The context must be
      called with the labframe assumption set, so that H and the
      Zeeman operator are built consistently; the powder context
      must be called with parameters['sum_up']=False because the
      answer is a dictionary; additional rotating frames (parame-
      ters['rframes']) and frequency offsets (parameters['offset'])
      are not supported because the field operator is added in the
      laboratory frame. The temperature of the phonon bath is
      inter['temperature'].

Note: sys['magnet'] must be 1 Tesla, so that parameters['hzeeman']
      is the Zeeman operator per Tesla; the Hamiltonian received
      from the context then contains the Zeeman term at 1 Tesla,
      which this function removes before adding the field on each
      stair. The initial state is the thermal equilibrium of the
      field-free Hamiltonian at the temperature of the phonon bath.

Note: the Hamiltonian on each stair uses the field at the midpoint
      of the stair; answer['field'] is the profile evaluated at the
      recording times, which are the ends of the recorded stairs.

Translated from pulsed_field.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=pulsed_field.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import num2str, report, rlx_phonon


def pulsed_field(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: object,
    K: object,
) -> dict:
    """Pulsed-field magnetisation dynamics with spin-phonon relaxation."""

    # Check consistency
    _grumble(spin_system, parameters, H)

    # Put the coils into a list
    if isinstance(parameters['coil'], list):
        coils = parameters['coil']
    else:
        coils = [parameters['coil']]

    # Preallocate the output
    nrec = int(np.floor(parameters['nsteps'] / parameters['nout']))
    answer = {'t': np.zeros(nrec), 'field': np.zeros(nrec), 'obs': np.zeros((nrec, len(coils)))}

    # Remove the unit field Zeeman term supplied by the context
    H = H - parameters['hzeeman']
    H = (H + H.conj().T) / 2

    # Thermal equilibrium at zero field as the initial state
    # DIV: 6bb3a783c981466d882766
    E, V = np.linalg.eigh(H.toarray() if sps.issparse(H) else np.asarray(H))
    pops = np.exp(
        -spin_system['tols']['hbar']
        * (E - np.min(E))
        / (spin_system['tols']['kbol'] * spin_system['rlx']['temperature'])
    )
    rho = V @ np.diag(pops / np.sum(pops)) @ V.conj().T
    dt = parameters['timestep']
    nrec = 0

    # Loop over the stairs
    # DIV: 475efb8fbfacdcdf5e4faf
    for n in range(1, int(parameters['nsteps']) + 1):
        # Field at the stair midpoint and the Hamiltonian on the stair
        field = parameters['field_prof']((n - 0.5) * dt)
        if (not _isnumeric(field)) or np.iscomplexobj(field) or (np.ndim(field) != 0) or (not np.isfinite(field)):
            raise ValueError('parameters.field_prof must return a real finite scalar.')
        H_curr = H + field * parameters['hzeeman']
        H_curr = (H_curr + H_curr.conj().T) / 2
        H_curr = H_curr.toarray() if sps.issparse(H_curr) else np.asarray(H_curr)

        # Eigensystem of the stair Hamiltonian and the coherent half-stair phases
        # DIV: 6bb3a783c981466d882766
        E, V = np.linalg.eigh(H_curr)
        phases = np.exp(-1j * (E[:, None] - E[None, :]) * dt / 2)

        # Spin-phonon coupling operator and its thermally dressed form in the eigenbasis
        XE = V.conj().T @ parameters['phonon_x'] @ V
        # KEEP: 8494e5a3e39d19cfa4706e
        XE = (XE + XE.conj().T) / 2
        # KEEP: d2135e3334df7ea5b9e472
        RE = rlx_phonon(
            spin_system,
            np.diag(E),
            XE,
            parameters['phonon_i0'],
            parameters['phonon_alpha'],
            spin_system['rlx']['temperature'],
            'hilb',
        )

        # Dissipator as matrix products in the eigenbasis
        dissip = lambda rho: (
            -np.pi * (XE @ (RE @ rho) - (RE @ rho) @ XE + rho @ (RE.conj().T @ XE) - (XE @ rho) @ RE.conj().T)
        )

        # Symmetric split step in the eigenbasis
        rho_eig = phases * (V.conj().T @ rho @ V)
        drho = dissip(rho_eig)
        rho_eig = rho_eig + dt * drho + (dt**2 / 2) * dissip(drho)
        rho = V @ (phases * rho_eig) @ V.conj().T

        # Record the field at the end of the stair, the observables, and the progress
        if n % parameters['nout'] == 0:
            nrec = nrec + 1
            answer['t'][nrec - 1] = n * dt
            field = parameters['field_prof'](n * dt)
            if (not _isnumeric(field)) or np.iscomplexobj(field) or (np.ndim(field) != 0) or (not np.isfinite(field)):
                raise ValueError('parameters.field_prof must return a real finite scalar.')
            answer['field'][nrec - 1] = field
            for k in range(len(coils)):
                answer['obs'][nrec - 1, k] = np.real(np.trace(coils[k].conj().T @ rho))
            report(
                spin_system,
                'stair '
                + num2str(n)
                + ' of '
                + num2str(parameters['nsteps'])
                + ', field '
                + num2str(field)
                + ' T, observable '
                + num2str(answer['obs'][nrec - 1, 0]),
            )

    return answer


def _isnumeric(value: object) -> bool:
    """True for numeric arrays, sparse matrices and numbers, booleans excluded."""

    # Sparse matrices carry their type in the dtype
    if sps.issparse(value):
        return bool(np.issubdtype(value.dtype, np.number))

    # Numbers and numeric arrays, and nothing else
    if isinstance(value, (int, float, complex, np.number, np.ndarray)):
        return bool(np.issubdtype(np.asarray(value).dtype, np.number))
    return False


def _ishermitian(matrix: np.ndarray | sps.spmatrix) -> bool:
    """True for a square matrix exactly equal to its conjugate transpose."""

    # Only square two-dimensional arrays qualify
    if np.ndim(matrix) != 2 or matrix.shape[0] != matrix.shape[1]:
        return False

    # Exact element-wise equality, so that a NaN anywhere fails the test
    if sps.issparse(matrix):
        return bool((matrix != matrix.conj().T).nnz == 0)
    return bool(np.array_equal(matrix, matrix.conj().T))


def _isfinite(matrix: np.ndarray | sps.spmatrix) -> bool:
    """True when every element of a dense or sparse array is finite."""

    # Structural zeros of a sparse matrix are finite by construction
    if sps.issparse(matrix):
        return bool(np.all(np.isfinite(matrix.data)))
    return bool(np.all(np.isfinite(matrix)))


def _grumble(spin_system: dict, parameters: dict, H: np.ndarray | sps.spmatrix) -> None:
    """Consistency enforcement for pulsed_field."""

    # DIV: 0dd4ea3dc5700dc7e8e96b
    if spin_system['bas']['formalism'] != 'zeeman-hilb':
        raise ValueError('this function is only available in zeeman-hilb formalism.')
    if spin_system['inter']['magnet'] != 1:
        raise ValueError('sys.magnet must be 1 Tesla, the field is set by parameters.field_prof.')
    if spin_system['inter']['assumptions'] != 'labframe':
        raise ValueError('this function requires the labframe assumption set in the context call.')
    if (not _isnumeric(H)) or (np.ndim(H) != 2) or (H.shape[0] != H.shape[1]):
        raise ValueError('H must be a square matrix.')
    if ('field_prof' not in parameters) or (not callable(parameters['field_prof'])):
        raise ValueError('parameters.field_prof must be a function handle returning the field in Tesla.')
    if (
        ('hzeeman' not in parameters)
        or (not _isnumeric(parameters['hzeeman']))
        or (np.shape(parameters['hzeeman']) != H.shape)
    ):
        raise ValueError(
            "parameters.hzeeman must be a matrix of the same dimension as H, add 'zeeman_op' to parameters.needs."
        )
    if (
        ('timestep' not in parameters)
        or (not _isnumeric(parameters['timestep']))
        or np.iscomplexobj(parameters['timestep'])
        or (np.ndim(parameters['timestep']) != 0)
        or (not np.isfinite(parameters['timestep']))
        or (parameters['timestep'] <= 0)
    ):
        raise ValueError('parameters.timestep must be a positive real scalar.')
    if (
        ('nsteps' not in parameters)
        or (not _isnumeric(parameters['nsteps']))
        or (np.ndim(parameters['nsteps']) != 0)
        or (parameters['nsteps'] % 1 != 0)
        or (parameters['nsteps'] < 1)
    ):
        raise ValueError('parameters.nsteps must be a positive integer.')
    if (
        ('nout' not in parameters)
        or (not _isnumeric(parameters['nout']))
        or (np.ndim(parameters['nout']) != 0)
        or (parameters['nout'] % 1 != 0)
        or (parameters['nout'] < 1)
    ):
        raise ValueError('parameters.nout must be a positive integer.')
    if ('coil' not in parameters) or (not (_isnumeric(parameters['coil']) or isinstance(parameters['coil'], list))):
        raise ValueError('parameters.coil must be an observable operator or a cell array of them.')
    if isinstance(parameters['coil'], list):
        coils = parameters['coil']
    else:
        coils = [parameters['coil']]
    if len(coils) == 0:
        raise ValueError('parameters.coil must contain at least one observable operator.')
    for k in range(len(coils)):
        if (
            (not _isnumeric(coils[k]))
            or (np.shape(coils[k]) != H.shape)
            or (not _isfinite(coils[k]))
            or (not _ishermitian(coils[k]))
        ):
            raise ValueError('every coil must be a Hermitian matrix of the same dimension as H with finite elements.')
    if ('rframes' in parameters) and (len(parameters['rframes']) != 0):
        raise ValueError('additional rotating frames are not supported by this function.')
    if ('offset' in parameters) and np.any(np.asarray(parameters['offset']) != 0):
        raise ValueError('frequency offsets are not supported by this function.')
    if ('sum_up' in parameters) and parameters['sum_up']:
        raise ValueError('the powder context must be called with parameters.sum_up=false.')
    if (
        ('phonon_x' not in parameters)
        or (not _isnumeric(parameters['phonon_x']))
        or (np.shape(parameters['phonon_x']) != H.shape)
        or (not _ishermitian(parameters['phonon_x']))
    ):
        raise ValueError('parameters.phonon_x must be a Hermitian matrix of the same dimension as H.')
    # DIV: f89173f93d6c3eeba939c7
    if (
        ('phonon_i0' not in parameters)
        or (not _isnumeric(parameters['phonon_i0']))
        or (np.ndim(parameters['phonon_i0']) != 0)
        or (np.real(parameters['phonon_i0']) < 0)
    ):
        raise ValueError('parameters.phonon_i0 must be a non-negative real scalar.')
    if (
        ('phonon_alpha' not in parameters)
        or (not _isnumeric(parameters['phonon_alpha']))
        or (np.ndim(parameters['phonon_alpha']) != 0)
        or (np.real(parameters['phonon_alpha']) < 1)
    ):
        raise ValueError('parameters.phonon_alpha must be a real scalar not smaller than 1.')
    if (
        ('temperature' not in spin_system['rlx'])
        or (spin_system['rlx']['temperature'] is None)
        or (np.size(spin_system['rlx']['temperature']) == 0)
    ):
        raise ValueError('the phonon bath temperature must be specified in inter.temperature.')


# Experience is the name everyone gives to their mistakes.
#
# Oscar Wilde
