"""
Phase-sensitive HNCO pulse sequence from

            http://dx.doi.org/10.1016/0022-2364(90)90333-5

using the bidirectional propagation method described in

             http://dx.doi.org/10.1016/j.jmr.2014.04.002

The sequence is hard-wired to work on 1H,13C,15N proteins and uses
PDB labels to select spins that will be affected by otherwise ideal
pulses. F1 is N, F2 is CO, F3 is H. Syntax:

    fid = hnco(spin_system, parameters, H, R, K)

Parameters:

    parameters['npoints']      - a list of three integers giving the
                                 number of points in the three temporal
                                 dimensions, ordered as [t1, t2, t3].

    parameters['sweep']        - a list of three real numbers giving
                                 the sweep widths in the three frequency
                                 dimensions, ordered as [f1, f2, f3].

    parameters['tau']          - the three delays required for the
                                 operation of the sequence (see the
                                 paper) in seconds. Reasonable values
                                 are [2.25e-3, 14e-3, 4e-3]

    parameters['f1_decouple']  - boolean switch controlling proton
                                 decoupling during the T1 period.

    H   - Hamiltonian matrix, received from context function

    R   - relaxation superoperator, received from context function

    K   - kinetics superoperator, received from context function

Outputs:

    fid - a dict with four keys: 'pos_pos', 'pos_neg', 'neg_pos',
          'neg_neg' that are used in the subsequent States
          quadrature processing

Note: spin labels must be set to PDB atom IDs ('CA', 'HA', etc.) in
      sys['labels'] for this sequence to work properly.

Translated from hnco.m

MATLAB implementation author(s):

    ledwards@cbs.mpg.de
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=hnco.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, state, operator, report, coherence, step, evolution, decouple, stitch


@add_citation('Kay1990', 'HNCO triple-resonance sequence')
@add_citation('Edwards2014b', 'Protein-size spin system simulation algorithm')
def hnco(
    spin_system: dict,
    parameters: dict,
    H: sps.spmatrix | np.ndarray,
    R: sps.spmatrix | np.ndarray,
    K: sps.spmatrix | np.ndarray,
) -> dict[str, np.ndarray]:
    """Phase-sensitive HNCO 3D NMR experiment using bidirectional
    propagation."""

    # Consistency check
    _grumble(spin_system, parameters, H, R, K)

    # Compose Liouvillian
    L = H + 1j * R + 1j * K

    # Coherent evolution timesteps
    t1 = {'nsteps': parameters['npoints'][0], 'timestep': 1.0 / parameters['sweep'][0]}
    t2 = {'nsteps': parameters['npoints'][1], 'timestep': 1.0 / parameters['sweep'][1]}
    t3 = {'nsteps': parameters['npoints'][2], 'timestep': 1.0 / parameters['sweep'][2]}

    # Spin indices
    labels = spin_system['comp']['labels']
    HNs = [n for n, lab in enumerate(labels) if lab == 'H']
    COs = [n for n, lab in enumerate(labels) if lab == 'C']
    CAs = [n for n, lab in enumerate(labels) if lab == 'CA']
    Ns = [n for n, lab in enumerate(labels) if lab == 'N']

    # Initial condition - NH protons
    rho = state(spin_system, 'Lz', HNs, 'cheap')

    # Detection state - NH protons
    coil = state(spin_system, 'L+', HNs, 'cheap')

    # Pulse operators on 13CO carbons
    COp = operator(spin_system, 'L+', COs)

    # Pulse operators on 13CA carbons
    CAp = operator(spin_system, 'L+', CAs)

    # Pulse operators on all protons
    Hp = operator(spin_system, 'L+', '1H')

    # Pulse operators on all nitrogens
    Np = operator(spin_system, 'L+', '15N')

    # Cartesian pulse operators
    Nx = (Np + Np.conj().T) / 2
    COx = (COp + COp.conj().T) / 2
    CAx = (CAp + CAp.conj().T) / 2
    Hx = (Hp + Hp.conj().T) / 2
    Hy = (Hp - Hp.conj().T) / 2j

    # Run the first half forward
    rho = step(spin_system, Hx, rho, np.pi / 2)
    rho = evolution(spin_system, L, None, rho, parameters['tau'][0], 1, 'final')
    rho = step(spin_system, Hx + Nx, rho, np.pi)
    rho = evolution(spin_system, L, None, rho, parameters['tau'][0], 1, 'final')
    rho = step(spin_system, Hy + Nx, rho, np.pi / 2)

    # Coherence selection for States quadrature in F1
    rho_pos = coherence(spin_system, rho, [[Ns, +1]])
    rho_neg = coherence(spin_system, rho, [[Ns, -1]])

    # t1 evolution
    rho_stack_pos = evolution(spin_system, L, None, rho_pos, t1['timestep'] / 2, t1['nsteps'] - 1, 'trajectory')
    rho_stack_neg = evolution(spin_system, L, None, rho_neg, t1['timestep'] / 2, t1['nsteps'] - 1, 'trajectory')

    # Conditional F1 proton decoupling
    if parameters['f1_decouple']:
        rho_stack_pos = step(spin_system, Hx + COx + CAx, rho_stack_pos, np.pi)
        rho_stack_neg = step(spin_system, Hx + COx + CAx, rho_stack_neg, np.pi)
    else:
        rho_stack_pos = step(spin_system, COx + CAx, rho_stack_pos, np.pi)
        rho_stack_neg = step(spin_system, COx + CAx, rho_stack_neg, np.pi)

    # The rest of the forward half, on both quadrature branches
    rho_stack_pos = evolution(spin_system, L, None, rho_stack_pos, t1['timestep'] / 2, t1['nsteps'] - 1, 'refocus')
    rho_stack_neg = evolution(spin_system, L, None, rho_stack_neg, t1['timestep'] / 2, t1['nsteps'] - 1, 'refocus')
    rho_stack_pos = evolution(spin_system, L, None, rho_stack_pos, parameters['tau'][1], 1, 'final')
    rho_stack_neg = evolution(spin_system, L, None, rho_stack_neg, parameters['tau'][1], 1, 'final')
    rho_stack_pos = step(spin_system, CAx, rho_stack_pos, np.pi)
    rho_stack_neg = step(spin_system, CAx, rho_stack_neg, np.pi)
    rho_stack_pos = evolution(spin_system, L, None, rho_stack_pos, parameters['tau'][2], 1, 'final')
    rho_stack_neg = evolution(spin_system, L, None, rho_stack_neg, parameters['tau'][2], 1, 'final')
    rho_stack_pos = step(spin_system, COx, rho_stack_pos, np.pi / 2)
    rho_stack_neg = step(spin_system, COx, rho_stack_neg, np.pi / 2)

    # Run the second half backward
    L_dec, coil = decouple(spin_system, L, coil, ['15N', '13C'])
    coil_stack = evolution(
        spin_system,
        L_dec.conj().T,
        None,
        coil,
        -t3['timestep'],
        t3['nsteps'] - 1,
        'trajectory',
    )
    coil_stack = evolution(spin_system, L.conj().T, None, coil_stack, -parameters['tau'][0], 1, 'final')
    coil_stack = step(spin_system, Hx + Nx, coil_stack, -np.pi)
    coil_stack = evolution(spin_system, L.conj().T, None, coil_stack, -parameters['tau'][0], 1, 'final')
    coil_stack = step(spin_system, Hx + Nx, coil_stack, -np.pi / 2)
    coil_stack = evolution(spin_system, L.conj().T, None, coil_stack, -parameters['tau'][1], 1, 'final')
    coil_stack = step(spin_system, CAx, coil_stack, -np.pi)
    coil_stack = evolution(spin_system, L.conj().T, None, coil_stack, -parameters['tau'][2], 1, 'final')
    coil_stack = step(spin_system, COx, coil_stack, -np.pi / 2)

    # Coherence selection for States quadrature in F2
    coil_stack_pos = coherence(spin_system, coil_stack, [[COs, +1]])
    coil_stack_neg = coherence(spin_system, coil_stack, [[COs, -1]])

    # Stitch the halves
    report(spin_system, 'stitching forward and backward trajectories...')
    fid = {
        'pos_pos': stitch(spin_system, L, rho_stack_pos, coil_stack_pos, [Nx + CAx], [np.pi], t1, t2, t3),
        'pos_neg': stitch(spin_system, L, rho_stack_pos, coil_stack_neg, [Nx + CAx], [np.pi], t1, t2, t3),
        'neg_pos': stitch(spin_system, L, rho_stack_neg, coil_stack_pos, [Nx + CAx], [np.pi], t1, t2, t3),
        'neg_neg': stitch(spin_system, L, rho_stack_neg, coil_stack_neg, [Nx + CAx], [np.pi], t1, t2, t3),
    }

    # Dimension reordering
    for name in fid:
        fid[name] = np.transpose(fid[name], (2, 1, 0))

    return fid


def _grumble(
    spin_system: dict,
    parameters: dict,
    H: sps.spmatrix | np.ndarray,
    R: sps.spmatrix | np.ndarray,
    K: sps.spmatrix | np.ndarray,
) -> None:
    """Input validation for hnco."""

    if spin_system['bas']['formalism'] != 'sphten-liouv':
        raise ValueError('this function is only available for sphten-liouv formalisms.')

    for name, mat in [('H', H), ('R', R), ('K', K)]:
        if not (isinstance(mat, np.ndarray) or sps.issparse(mat)):
            raise ValueError('H, R and K arguments must be matrices.')

    if H.shape != R.shape or R.shape != K.shape:
        raise ValueError('H, R and K matrices must have the same dimension.')

    if 'npoints' not in parameters:
        raise ValueError("number of points must be specified in parameters['npoints'].")
    npoints = parameters['npoints']
    if (
        not hasattr(npoints, '__len__')
        or len(npoints) != 3
        or not all(isinstance(n, (int, np.integer)) for n in npoints)
        or any(n < 1 for n in npoints)
    ):
        raise ValueError("parameters['npoints'] must be a list of three positive integers.")

    if 'sweep' not in parameters:
        raise ValueError("sweep widths must be specified in parameters['sweep'].")
    sweep = parameters['sweep']
    if (
        not hasattr(sweep, '__len__')
        or len(sweep) != 3
        or not all(isinstance(s, (int, float)) for s in sweep)
        or not all(np.isreal(s) for s in sweep)
        or not all(np.isfinite(s) for s in sweep)
        or any(s <= 0 for s in sweep)
    ):
        raise ValueError("parameters['sweep'] must be a list of three positive real numbers.")

    if 'tau' not in parameters:
        raise ValueError("sequence delays must be specified in parameters['tau'].")
    tau = parameters['tau']
    if (
        not hasattr(tau, '__len__')
        or len(tau) != 3
        or not all(isinstance(t, (int, float)) for t in tau)
        or not all(np.isreal(t) for t in tau)
        or not all(np.isfinite(t) for t in tau)
        or any(t <= 0 for t in tau)
    ):
        raise ValueError("parameters['tau'] must be a list of three positive real numbers.")

    if 'f1_decouple' not in parameters:
        raise ValueError("F1 decoupling switch must be supplied in parameters['f1_decouple'].")
    if not isinstance(parameters['f1_decouple'], (bool, int, float, np.integer, np.floating, np.bool_)):
        raise ValueError("parameters['f1_decouple'] must be set to True or False.")
    if parameters['f1_decouple'] not in (0, 1, True, False):
        raise ValueError("parameters['f1_decouple'] must be set to True or False.")


# Envy is regarded by most people as a petty, superficial emotion
# and, therefore, it serves as a semihuman cover for so inhuman an
# emotion that those who feel it seldom dare admit it even to them-
# selves... That emotion is: hatred of the good for being the good.
#
# Ayn Rand
