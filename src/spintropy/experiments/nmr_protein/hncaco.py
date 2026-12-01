"""
Protein-specific HN(CA)CO experiment (Figure 7.41 of "Protein NMR
Spectroscopy", 2nd edition) using pre-set values of J-couplings
used in the magnetisation transfer stages. The simulation uses
the bidirectional propagation method described in

          http://dx.doi.org/10.1016/j.jmr.2014.04.002

The sequence is hard-wired to work on 1H,13C,15N proteins and uses
PDB labels to select spins that will be affected by otherwise ideal
pulses. F1 is 15N, F2 is 13C, F3 is 1H. Syntax:

    fid = hncaco(spin_system, parameters, H, R, K)

Parameters:

    parameters['npoints']  - a list of three integers giving the
                             number of points in the three temporal
                             dimensions, ordered as [t1, t2, t3].

    parameters['sweep']    - a list of three real numbers giving
                             the sweep widths in the three frequency
                             dimensions, ordered as [f1, f2, f3].

    parameters['J_nh']     - 1H-15N J-coupling in Hz to be used for
                             magnetisation transfer.

    parameters['T']        - evolution delay in the indirect 15N
                             dimension, in seconds.

    parameters['delta2']   - coherence transfer delay in seconds.

    H   - Hamiltonian matrix, received from context function

    R   - relaxation superoperator, received from context function

    K   - kinetics superoperator, received from context function

Outputs:

    fid - a dict with four keys: 'pos_pos', 'pos_neg', 'neg_pos',
          'neg_neg' that are used in the subsequent States
          quadrature processing

Note: spin labels must be set to PDB atom IDs ('CA', 'HA', etc.) in
      sys['labels'] for this sequence to work properly.

Translated from hncaco.m

MATLAB implementation author(s):

    m.walker@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=hncaco.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, state, operator, coherence, step, evolution, decouple, stitch


@add_citation('Edwards2014b', 'Protein-size spin system simulation algorithm')
def hncaco(
    spin_system: dict,
    parameters: dict,
    H: sps.spmatrix | np.ndarray,
    R: sps.spmatrix | np.ndarray,
    K: sps.spmatrix | np.ndarray,
) -> dict[str, np.ndarray]:
    """Protein-specific HN(CA)CO 3D NMR experiment using bidirectional
    propagation."""

    # Check consistency
    _grumble(spin_system, parameters, H, R, K)

    # Compose Liouvillian
    L = H + 1j * R + 1j * K

    # Coherent evolution timesteps
    t1 = {'nsteps': parameters['npoints'][0], 'timestep': 1.0 / parameters['sweep'][0]}
    t2 = {'nsteps': parameters['npoints'][1], 'timestep': 1.0 / parameters['sweep'][1]}
    t3 = {'nsteps': parameters['npoints'][2], 'timestep': 1.0 / parameters['sweep'][2]}

    # J-coupling evolution time
    tau = abs(1.0 / (4 * parameters['J_nh']))
    delta = abs(1.0 / (2 * parameters['J_nh']))

    # Pulse operators all protons
    Hp = operator(spin_system, 'L+', '1H')
    Hx = (Hp + Hp.conj().T) / 2
    Hy = (Hp - Hp.conj().T) / 2j

    # Spin indices and pulse operator - only on CA carbons
    labels = spin_system['comp']['labels']
    CAs = [n for n, lab in enumerate(labels) if lab == 'CA']
    CAp = operator(spin_system, 'L+', CAs)
    CAx = (CAp + CAp.conj().T) / 2
    CAy = (CAp - CAp.conj().T) / 2j

    # Pulse operators all N
    Np = operator(spin_system, 'L+', '15N')
    Nx = (Np + Np.conj().T) / 2

    # Spin indices and pulse operator - only on CO carbons
    COs = [n for n, lab in enumerate(labels) if lab == 'C']
    COp = operator(spin_system, 'L+', COs)
    COx = (COp + COp.conj().T) / 2

    # Detection state - NH protons
    HNs = [n for n, lab in enumerate(labels) if lab == 'H']
    coil = state(spin_system, 'L+', HNs)

    # == Run the first half forward ==

    # Start in N+/- to emulate the INEPT block
    rho_pos = state(spin_system, 'L+', '15N')
    rho_neg = state(spin_system, 'L-', '15N')

    # Decouple protons
    L_decH = decouple(spin_system, L, None, ['1H'])[0]

    # First half of t1 evolution
    rho_stack_pos = evolution(spin_system, L_decH, None, rho_pos, t1['timestep'] / 2, t1['nsteps'] - 1, 'trajectory')
    rho_stack_neg = evolution(spin_system, L_decH, None, rho_neg, t1['timestep'] / 2, t1['nsteps'] - 1, 'trajectory')

    # Inversion pulse on CO
    rho_stack_pos = step(spin_system, COx, rho_stack_pos, np.pi)
    rho_stack_neg = step(spin_system, COx, rho_stack_neg, np.pi)

    # T/2 evolution
    rho_stack_pos = evolution(spin_system, L_decH, None, rho_stack_pos, parameters['T'] / 2, 1, 'final')
    rho_stack_neg = evolution(spin_system, L_decH, None, rho_stack_neg, parameters['T'] / 2, 1, 'final')

    # Inversion pulses on N and CA
    rho_stack_pos = step(spin_system, Nx + CAx, rho_stack_pos, np.pi)
    rho_stack_neg = step(spin_system, Nx + CAx, rho_stack_neg, np.pi)

    # T/2 evolution
    rho_stack_pos = evolution(spin_system, L_decH, None, rho_stack_pos, parameters['T'] / 2, 1, 'final')
    rho_stack_neg = evolution(spin_system, L_decH, None, rho_stack_neg, parameters['T'] / 2, 1, 'final')

    # -t1/2 evolution
    rho_stack_pos = evolution(
        spin_system, L_decH, None, rho_stack_pos, -t1['timestep'] / 2, t1['nsteps'] - 1, 'refocus'
    )
    rho_stack_neg = evolution(
        spin_system, L_decH, None, rho_stack_neg, -t1['timestep'] / 2, t1['nsteps'] - 1, 'refocus'
    )

    # Pulses on 15N and 13CA
    rho_stack_pos = step(spin_system, Nx + CAx, rho_stack_pos, np.pi / 2)
    rho_stack_neg = step(spin_system, Nx + CAx, rho_stack_neg, np.pi / 2)

    # delta2 evolution
    rho_stack_pos = evolution(spin_system, L_decH, None, rho_stack_pos, parameters['delta2'], 1, 'final')
    rho_stack_neg = evolution(spin_system, L_decH, None, rho_stack_neg, parameters['delta2'], 1, 'final')

    # Inversion pulses on CO and CA
    rho_stack_pos = step(spin_system, COx + CAx, rho_stack_pos, np.pi)
    rho_stack_neg = step(spin_system, COx + CAx, rho_stack_neg, np.pi)

    # delta2 evolution
    rho_stack_pos = evolution(spin_system, L_decH, None, rho_stack_pos, parameters['delta2'], 1, 'final')
    rho_stack_neg = evolution(spin_system, L_decH, None, rho_stack_neg, parameters['delta2'], 1, 'final')

    # Pulse on 13CO, y pulse on 13CA
    rho_stack_pos = step(spin_system, CAy + COx, rho_stack_pos, np.pi / 2)
    rho_stack_neg = step(spin_system, CAy + COx, rho_stack_neg, np.pi / 2)

    # == Run the second half backward ==

    # Get decoupled evolution generator
    L_decN, _ = decouple(spin_system, L, None, ['15N'])

    # Detection on 1H backwards in time under adjoint Liouvillian
    coil_stack = evolution(spin_system, L_decN.conj().T, None, coil, -t3['timestep'], t3['nsteps'] - 1, 'trajectory')

    # tau evolution backwards in time under adjoint Liouvillian
    coil_stack = evolution(spin_system, L.conj().T, None, coil_stack, -tau, 1, 'final')

    # Backward inversion pulses on 1H and 15N
    coil_stack = step(spin_system, Hx + Nx, coil_stack, -np.pi)

    # tau evolution backwards in time under adjoint Liouvillian
    coil_stack = evolution(spin_system, L.conj().T, None, coil_stack, -tau, 1, 'final')

    # Backward pulses on 1H and 15N
    coil_stack = step(spin_system, Hy + Nx, coil_stack, -np.pi / 2)

    # delta evolution backwards in time under adjoint Liouvillian
    coil_stack = evolution(spin_system, L.conj().T, None, coil_stack, -delta, 1, 'final')

    # T/2 - delta evolution backwards in time under adjoint Liouvillian
    coil_stack = evolution(spin_system, L_decH.conj().T, None, coil_stack, -parameters['T'] / 2 + delta, 1, 'final')

    # Backward inversion pulses on 13CA and 15N
    coil_stack = step(spin_system, CAx + Nx, coil_stack, -np.pi)

    # T/2 evolution backwards in time under adjoint Liouvillian
    coil_stack = evolution(spin_system, L_decH.conj().T, None, coil_stack, -parameters['T'] / 2, 1, 'final')

    # Backward pulse on 15N, y pulse on 13CA
    coil_stack = step(spin_system, CAy + Nx, coil_stack, -np.pi / 2)

    # delta2 evolution backwards in time under adjoint Liouvillian
    coil_stack = evolution(spin_system, L_decH.conj().T, None, coil_stack, -parameters['delta2'], 1, 'final')

    # Backward inversion pulses on 13CA and 13CO
    coil_stack = step(spin_system, CAx + COx, coil_stack, -np.pi)

    # delta2 evolution backwards in time under adjoint Liouvillian
    coil_stack = evolution(spin_system, L_decH.conj().T, None, coil_stack, -parameters['delta2'], 1, 'final')

    # Backward pulses on 13CA and 13CO
    coil_stack = step(spin_system, CAx + COx, coil_stack, -np.pi / 2)

    # == Stitch the halves ==

    # Coherence selection for States quadrature in F2
    coil_stack_pos = coherence(spin_system, coil_stack, [[COs, +1]])
    coil_stack_neg = coherence(spin_system, coil_stack, [[COs, -1]])

    # Stitching
    fid = {
        'pos_pos': stitch(spin_system, L_decH, rho_stack_pos, coil_stack_pos, [Nx + CAx], [np.pi], t1, t2, t3),
        'pos_neg': stitch(spin_system, L_decH, rho_stack_pos, coil_stack_neg, [Nx + CAx], [np.pi], t1, t2, t3),
        'neg_pos': stitch(spin_system, L_decH, rho_stack_neg, coil_stack_pos, [Nx + CAx], [np.pi], t1, t2, t3),
        'neg_neg': stitch(spin_system, L_decH, rho_stack_neg, coil_stack_neg, [Nx + CAx], [np.pi], t1, t2, t3),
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
    """Input validation for hncaco."""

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

    if 'J_nh' not in parameters:
        raise ValueError("scalar coupling should be specified in parameters['J_nh'].")
    if not np.isscalar(parameters['J_nh']):
        raise ValueError("parameters['J_nh'] should have exactly one element.")
    if (
        not isinstance(parameters['J_nh'], (int, float, np.integer, np.floating))
        or not np.isreal(parameters['J_nh'])
        or not np.isfinite(parameters['J_nh'])
        or parameters['J_nh'] <= 0
    ):
        raise ValueError("parameters['J_nh'] must be a positive real scalar.")

    if 'T' not in parameters:
        raise ValueError("evolution delay should be specified in parameters['T'].")
    if not np.isscalar(parameters['T']):
        raise ValueError("parameters['T'] should have exactly one element.")
    if (
        not isinstance(parameters['T'], (int, float, np.integer, np.floating))
        or not np.isreal(parameters['T'])
        or not np.isfinite(parameters['T'])
        or parameters['T'] <= 0
    ):
        raise ValueError("parameters['T'] must be a positive real scalar.")

    if 'delta2' not in parameters:
        raise ValueError("coherence transfer delay should be specified in parameters['delta2'].")
    if not np.isscalar(parameters['delta2']):
        raise ValueError("parameters['delta2'] should have exactly one element.")
    if (
        not isinstance(parameters['delta2'], (int, float, np.integer, np.floating))
        or not np.isreal(parameters['delta2'])
        or not np.isfinite(parameters['delta2'])
        or parameters['delta2'] <= 0
    ):
        raise ValueError("parameters['delta2'] must be a positive real scalar.")

    if parameters['T'] <= 1 / parameters['J_nh']:
        raise ValueError("parameters['T'] must be longer than two N-H transfer delays.")


# Censorious puritan colleague: "How did you two meet?"
# IK's Tinder date: "In a church, over a game of scrabble."
