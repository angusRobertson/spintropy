"""
Phase-sensitive NOESY-HSQC sequence described in:

        https://doi.org/10.1021/bi00441a004
        https://doi.org/10.1016/0022-2364(90)90227-Z
        https://doi.org/10.1002/9780470034590.emrstm0563
        https://doi.org/10.1016/j.jmr.2014.04.002

The sequence is hard-wired to {F1,F2,F3} = {1H,15N,1H} with carbon
decoupled throughout.

Syntax:

    fid = noesyhsqc(spin_system, parameters, H, R, K)

Parameters:

    parameters['npoints']    a list of three integers giving the
                             number of points in the three temporal
                             dimensions, ordered as [t1, t2, t3].

    parameters['sweep']      a list of three real numbers giving
                             the sweep widths in the three frequency
                             dimensions, ordered as [f1, f2, f3].

    parameters['J']          J-coupling for the HSQC stage magneti-
                             sation transfer, Hz.

    parameters['tmix']       NOESY stage mixing time, seconds.

    H  - Hamiltonian matrix, received from context function

    R  - relaxation superoperator, received from context function

    K  - kinetics superoperator, received from context function

Outputs:

    fid  - a dict with four keys: fid['pos_pos'], fid['pos_neg'],
           fid['neg_pos'], fid['neg_neg'] that are used in the
           subsequent States quadrature processing

Notes: the sequence starts with a pure Lz on protons at the mo-
       ment and assumes that the relaxation superoperator is not
       thermalised - the relaxation destination is the zero state.
       The first citation is the NOESY-HMQC precursor to this
       NOESY-HSQC implementation.

Translated from noesyhsqc.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    ledwards@cbs.mpg.de

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=noesyhsqc.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, state, operator, step, evolution, coherence, decouple, homospoil, stitch, report


@add_citation('Marion1989', 'NOESY-HMQC proton-nitrogen-15 experiment')
@add_citation('Ikura1990', '3D NOESY-HMQC pulse sequence')
@add_citation('Muhandiram2007', '3D NOESY-HSQC pulse sequence')
@add_citation('Edwards2014b', 'Protein-size spin system simulation algorithm')
def noesyhsqc(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> dict:
    """Phase-sensitive NOESY-HSQC pulse sequence."""

    # Check consistency
    _grumble(spin_system, parameters, H, R, K)

    # Compose Liouvillian
    L = H + 1j * R + 1j * K

    # Decouple carbon
    if '13C' in spin_system['comp']['isotopes']:
        L, _ = decouple(spin_system, L, None, ['13C'])
        R, _ = decouple(spin_system, R, None, ['13C'])
        K, _ = decouple(spin_system, K, None, ['13C'])

    # Evolution time discretization
    t1 = {'nsteps': parameters['npoints'][0], 'timestep': 1.0 / parameters['sweep'][0]}
    t2 = {'nsteps': parameters['npoints'][1], 'timestep': 1.0 / parameters['sweep'][1]}
    t3 = {'nsteps': parameters['npoints'][2], 'timestep': 1.0 / parameters['sweep'][2]}

    # J-coupling transfer time
    delta = abs(1.0 / (4 * parameters['J']))

    # Initial and detection states
    rho = state(spin_system, 'Lz', '1H', 'cheap')
    coil = state(spin_system, 'L+', '1H', 'cheap')

    # Pulse operators
    Hx = operator(spin_system, 'Lx', '1H')
    Hy = operator(spin_system, 'Ly', '1H')
    Nx = operator(spin_system, 'Lx', '15N')

    # Decouple nitrogen during NOESY
    L_dec, _ = decouple(spin_system, L, None, ['15N'])
    R_dec, _ = decouple(spin_system, R, None, ['15N'])
    K_dec, _ = decouple(spin_system, K, None, ['15N'])

    # Run NOESY forward
    rho = step(spin_system, Hx, rho, np.pi / 2)
    rho_stack = evolution(spin_system, L_dec, None, rho, t1['timestep'], t1['nsteps'] - 1, 'trajectory')
    rho_stack_pos = coherence(spin_system, rho_stack, [['1H', +1]])
    rho_stack_neg = coherence(spin_system, rho_stack, [['1H', -1]])
    rho_stack_pos = step(spin_system, Hx, rho_stack_pos, np.pi / 2)
    rho_stack_neg = step(spin_system, Hx, rho_stack_neg, np.pi / 2)
    rho_stack_pos = homospoil(spin_system, rho_stack_pos, 'destroy')
    rho_stack_neg = homospoil(spin_system, rho_stack_neg, 'destroy')
    rho_stack_pos = evolution(
        spin_system,
        1j * R_dec + 1j * K_dec,
        None,
        rho_stack_pos,
        parameters['tmix'],
        1,
        'final',
    )
    rho_stack_neg = evolution(
        spin_system,
        1j * R_dec + 1j * K_dec,
        None,
        rho_stack_neg,
        parameters['tmix'],
        1,
        'final',
    )
    rho_stack_pos = homospoil(spin_system, rho_stack_pos, 'destroy')
    rho_stack_neg = homospoil(spin_system, rho_stack_neg, 'destroy')
    rho_stack_pos = step(spin_system, Hx, rho_stack_pos, np.pi / 2)
    rho_stack_neg = step(spin_system, Hx, rho_stack_neg, np.pi / 2)

    # Run HSQC preparation period forward
    rho_stack_pos = evolution(
        spin_system,
        L,
        None,
        rho_stack_pos,
        delta,
        1,
        'final',
    )
    rho_stack_neg = evolution(
        spin_system,
        L,
        None,
        rho_stack_neg,
        delta,
        1,
        'final',
    )
    rho_stack_pos = step(spin_system, Nx + Hx, rho_stack_pos, np.pi)
    rho_stack_neg = step(spin_system, Nx + Hx, rho_stack_neg, np.pi)
    rho_stack_pos = evolution(
        spin_system,
        L,
        None,
        rho_stack_pos,
        delta,
        1,
        'final',
    )
    rho_stack_neg = evolution(
        spin_system,
        L,
        None,
        rho_stack_neg,
        delta,
        1,
        'final',
    )
    rho_stack_pos = step(spin_system, Hy, rho_stack_pos, np.pi / 2)
    rho_stack_neg = step(spin_system, Hy, rho_stack_neg, np.pi / 2)
    rho_stack_pos = step(spin_system, Nx, rho_stack_pos, np.pi / 2)
    rho_stack_neg = step(spin_system, Nx, rho_stack_neg, np.pi / 2)

    # Run the rest of HSQC backward
    L_dec, _ = decouple(spin_system, L, None, ['15N'])
    coil_stack = evolution(
        spin_system,
        L_dec.conj().T,
        None,
        coil,
        -t3['timestep'],
        t3['nsteps'] - 1,
        'trajectory',
    )
    coil_stack = evolution(spin_system, L.conj().T, None, coil_stack, -delta, 1, 'final')
    coil_stack = step(spin_system, Hx + Nx, coil_stack, -np.pi)
    coil_stack = evolution(spin_system, L.conj().T, None, coil_stack, -delta, 1, 'final')
    coil_stack = step(spin_system, Hx + Nx, coil_stack, -np.pi / 2)
    coil_stack = coherence(spin_system, coil_stack, [['1H', 0]])
    coil_stack_pos = coherence(spin_system, coil_stack, [['15N', +1]])
    coil_stack_neg = coherence(spin_system, coil_stack, [['15N', -1]])

    # Stitch the halves
    report(spin_system, 'stitching forward and backward trajectories...')
    fid = {}
    fid['pos_pos'] = stitch(spin_system, L, rho_stack_pos, coil_stack_pos, [Hx], [np.pi], t1, t2, t3)
    fid['pos_neg'] = stitch(spin_system, L, rho_stack_pos, coil_stack_neg, [Hx], [np.pi], t1, t2, t3)
    fid['neg_pos'] = stitch(spin_system, L, rho_stack_neg, coil_stack_pos, [Hx], [np.pi], t1, t2, t3)
    fid['neg_neg'] = stitch(spin_system, L, rho_stack_neg, coil_stack_neg, [Hx], [np.pi], t1, t2, t3)

    # Permute dimensions
    for name in list(fid.keys()):
        fid[name] = np.transpose(fid[name], (2, 1, 0))

    return fid


def _grumble(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> None:
    """Consistency enforcement."""
    if spin_system['bas']['formalism'] != 'sphten-liouv':
        raise ValueError('this function is only available for sphten-liouv formalism.')
    for mat in [H, R, K]:
        if not isinstance(mat, (np.ndarray, sps.spmatrix)):
            raise ValueError('H, R and K arguments must be matrices.')
    if not (H.shape == R.shape == K.shape):
        raise ValueError('H, R and K matrices must have the same dimension.')
    if 'npoints' not in parameters:
        raise ValueError('number of points must be specified in parameters["npoints"] variable.')
    npoints = parameters['npoints']
    if (
        not hasattr(npoints, '__len__')
        or len(npoints) != 3
        or not all(isinstance(n, (int, np.integer)) for n in npoints)
        or any(n < 1 for n in npoints)
    ):
        raise ValueError('parameters["npoints"] must be a vector of three positive integers.')
    if 'sweep' not in parameters:
        raise ValueError('sweep widths must be specified in parameters["sweep"] variable.')
    sweep = parameters['sweep']
    if (
        not hasattr(sweep, '__len__')
        or len(sweep) != 3
        or not all(isinstance(s, (int, float, np.floating, np.integer)) for s in sweep)
        or not all(np.isreal(s) for s in sweep)
        or not np.all(np.isfinite(sweep))
        or np.any(np.asarray(sweep) <= 0)
    ):
        raise ValueError('parameters["sweep"] must be a vector of three positive real numbers.')
    if 'J' not in parameters:
        raise ValueError('HSQC stage J-coupling must be specified in parameters["J"] variable.')
    if (
        not isinstance(parameters['J'], (int, float, np.floating, np.integer))
        or not np.isreal(parameters['J'])
        or not np.isfinite(parameters['J'])
        or parameters['J'] == 0
    ):
        raise ValueError('parameters["J"] must be a non-zero real number.')
    if 'tmix' not in parameters:
        raise ValueError('NOESY stage mixing time must be specified in parameters["tmix"] variable.')
    if (
        not isinstance(parameters['tmix'], (int, float, np.floating, np.integer))
        or not np.isreal(parameters['tmix'])
        or not np.isfinite(parameters['tmix'])
        or parameters['tmix'] < 0
    ):
        raise ValueError('parameters["tmix"] must be a non-negative real number.')
    if not all(x in spin_system['comp']['isotopes'] for x in ['1H', '15N']):
        raise ValueError('noesyhsqc requires both 1H and 15N isotopes to be present.')


# "The invention of the calculus of quaternions is a step towards the knowledge of
# quantities related to space which can only be compared, for its importance, with
# the invention of triple coordinates by Descartes. The ideas of this calculus, as
# distinguished from its operations and symbols, are fitted to be of the greatest
# use in all parts of science." - James Clerk Maxwell, 1869.
#
# "Quaternions came from Hamilton after his really good work had been done; and,
# though beautifully ingenious, have been an unmixed evil to those who have tou-
# ched them in any way, including Clerk Maxwell." - Lord Kelvin, 1892.
