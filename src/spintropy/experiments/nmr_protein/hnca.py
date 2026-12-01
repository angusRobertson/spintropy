"""
Protein-specific HNCA experiment (Figure 7.31a of "Protein NMR
Spectroscopy", 2nd edition) using pre-set values of J-couplings
used in the magnetisation transfer stages. The simulation uses
the bidirectional propagation method described in

          http://dx.doi.org/10.1016/j.jmr.2014.04.002

The sequence is hard-wired to work on 1H,13C,15N proteins and uses
PDB labels to select spins that will be affected by otherwise ideal
pulses. F1 is 15N, F2 is 13C, F3 is 1H. Syntax:

    fid = hnca(spin_system, parameters, H, R, K)

Parameters:

    parameters['npoints']  - a list of three integers giving the
                             number of points in the three temporal
                             dimensions, ordered as [t1, t2, t3].

    parameters['sweep']    - a list of three real numbers giving
                             the sweep widths in the three frequency
                             dimensions, ordered as [f1, f2, f3].

    H   - Hamiltonian matrix, received from context function

    R   - relaxation superoperator, received from context function

    K   - kinetics superoperator, received from context function

Outputs:

    fid - a dict with four keys: 'pos_pos', 'pos_neg', 'neg_pos',
          'neg_neg' that are used in the subsequent States
          quadrature processing

Note: spin labels must be set to PDB atom IDs ('CA', 'HA', etc.) in
      sys['labels'] for this sequence to work properly.

Translated from hnca.m

MATLAB implementation author(s):

    m.walker@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=hnca.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, state, operator, coherence, step, evolution, decouple, stitch


@add_citation('Edwards2014b', 'Protein-size spin system simulation algorithm')
def hnca(
    spin_system: dict,
    parameters: dict,
    H: sps.spmatrix | np.ndarray,
    R: sps.spmatrix | np.ndarray,
    K: sps.spmatrix | np.ndarray,
) -> dict[str, np.ndarray]:
    """Protein-specific HNCA 3D NMR experiment using bidirectional
    propagation."""

    # Check consistency
    _grumble(spin_system, parameters, H, R, K)

    # Work on a copy so that the caller's parameters are never written to
    parameters = dict(parameters)

    # Compose Liouvillian
    L = H + 1j * R + 1j * K

    # Coherent evolution timesteps
    t1 = {'nsteps': parameters['npoints'][0], 'timestep': 1.0 / parameters['sweep'][0]}
    t2 = {'nsteps': parameters['npoints'][1], 'timestep': 1.0 / parameters['sweep'][1]}
    t3 = {'nsteps': parameters['npoints'][2], 'timestep': 1.0 / parameters['sweep'][2]}

    # Hard-coded J-couplings and delays
    J_nh = 92
    tau = abs(1.0 / (4 * J_nh))
    J_nca = 11.5
    delta = abs(1.0 / (4 * J_nca))

    # Initial condition - NH protons
    labels = spin_system['comp']['labels']
    if 'rho0' not in parameters:
        HNs = [n for n, lab in enumerate(labels) if lab == 'H']
        parameters['rho0'] = state(spin_system, 'Lz', HNs, 'cheap')

    # Detection state - NH protons
    if 'coil' not in parameters:
        HNs = [n for n, lab in enumerate(labels) if lab == 'H']
        parameters['coil'] = state(spin_system, 'L+', HNs, 'cheap')

    # Pulse operators all protons
    Hp = operator(spin_system, 'L+', '1H')
    Hx = (Hp + Hp.conj().T) / 2
    Hy = (Hp - Hp.conj().T) / 2j

    # Pulse operator on CA carbons
    CAs = [n for n, lab in enumerate(labels) if lab == 'CA']
    CAp = operator(spin_system, 'L+', CAs)
    CAx = (CAp + CAp.conj().T) / 2

    # Pulse operators all nitrogens
    Np = operator(spin_system, 'L+', '15N')
    Nx = (Np + Np.conj().T) / 2

    # Pulse operator on CO carbons
    COs = [n for n, lab in enumerate(labels) if lab == 'C']
    COp = operator(spin_system, 'L+', COs)
    COx = (COp + COp.conj().T) / 2

    # == Run the first half forward ==

    # Pulse on 1H
    rho = step(spin_system, Hx, parameters['rho0'], np.pi / 2)

    # Coherence selection
    rho = coherence(spin_system, rho, [['1H', 1]])

    # tau evolution
    rho = evolution(spin_system, L, None, rho, tau, 1, 'final')

    # Inversion pulses on 1H and 15N
    rho = step(spin_system, Hx + Nx, rho, np.pi)

    # tau evolution
    rho = evolution(spin_system, L, None, rho, tau, 1, 'final')

    # Pulse on 15N, y pulse on 1H
    rho = step(spin_system, Hy + Nx, rho, np.pi / 2)

    # Coherence selection for States quadrature in F1
    rho_pos = coherence(spin_system, rho, [['15N', +1]])
    rho_neg = coherence(spin_system, rho, [['15N', -1]])

    # t1 evolution
    rho_stack_pos = evolution(spin_system, L, None, rho_pos, t1['timestep'] / 2, t1['nsteps'] - 1, 'trajectory')
    rho_stack_neg = evolution(spin_system, L, None, rho_neg, t1['timestep'] / 2, t1['nsteps'] - 1, 'trajectory')

    # Inversion pulses on 1H, 13CA and 13CO
    rho_stack_pos = step(spin_system, Hx + CAx + COx, rho_stack_pos, np.pi)
    rho_stack_neg = step(spin_system, Hx + CAx + COx, rho_stack_neg, np.pi)

    # t1 rest of the evolution
    rho_stack_pos = evolution(spin_system, L, None, rho_stack_pos, t1['timestep'] / 2, t1['nsteps'] - 1, 'refocus')
    rho_stack_neg = evolution(spin_system, L, None, rho_stack_neg, t1['timestep'] / 2, t1['nsteps'] - 1, 'refocus')

    # delta evolution
    rho_stack_pos = evolution(spin_system, L, None, rho_stack_pos, delta, 1, 'final')
    rho_stack_neg = evolution(spin_system, L, None, rho_stack_neg, delta, 1, 'final')

    # Pulses on 1H and 13CA
    rho_stack_pos = step(spin_system, Hx + CAx, rho_stack_pos, np.pi / 2)
    rho_stack_neg = step(spin_system, Hx + CAx, rho_stack_neg, np.pi / 2)

    # == Run the second half backward ==

    # Get decoupled evolution generator
    L_dec, _ = decouple(spin_system, L, None, ['15N'])

    # Detection on 1H backwards in time under adjoint Liouvillian
    coil_stack = evolution(
        spin_system, L_dec.conj().T, None, parameters['coil'], -t3['timestep'], t3['nsteps'] - 1, 'trajectory'
    )

    # Select single quantum coherence
    coil_stack = coherence(spin_system, coil_stack, [['1H', 1]])

    # tau evolution backwards in time under adjoint Liouvillian
    coil_stack = evolution(spin_system, L.conj().T, None, coil_stack, -tau, 1, 'final')

    # Inversion pulses on 1H and 15N
    coil_stack = step(spin_system, Hx + Nx, coil_stack, -np.pi)

    # tau evolution backwards in time under adjoint Liouvillian
    coil_stack = evolution(spin_system, L.conj().T, None, coil_stack, -tau, 1, 'final')

    # Pulses on 1H and 15N
    coil_stack = step(spin_system, Hx + Nx, coil_stack, -np.pi / 2)

    # delta evolution backwards in time under adjoint Liouvillian
    coil_stack = evolution(spin_system, L.conj().T, None, coil_stack, -delta, 1, 'final')

    # Pulses on 1H and 13CA
    coil_stack = step(spin_system, Hx + CAx, coil_stack, -np.pi / 2)

    # == Stitch the halves ==

    # Coherence selection for States quadrature in F2
    coil_stack_pos = coherence(spin_system, coil_stack, [[CAs, +1]])
    coil_stack_neg = coherence(spin_system, coil_stack, [[CAs, -1]])

    # Stitching
    fid = {
        'pos_pos': stitch(spin_system, L, rho_stack_pos, coil_stack_pos, [Hx + Nx + COx], [np.pi], t1, t2, t3),
        'pos_neg': stitch(spin_system, L, rho_stack_pos, coil_stack_neg, [Hx + Nx + COx], [np.pi], t1, t2, t3),
        'neg_pos': stitch(spin_system, L, rho_stack_neg, coil_stack_pos, [Hx + Nx + COx], [np.pi], t1, t2, t3),
        'neg_neg': stitch(spin_system, L, rho_stack_neg, coil_stack_neg, [Hx + Nx + COx], [np.pi], t1, t2, t3),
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
    """Input validation for hnca."""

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


# "I have lately made an Experiment in Electricity that I
#  desire never to repeat."
#
# Benjamin Franklin, in 1750, about accidentally
# electrocuting himself while trying to kill a
# turkey with electricity.
