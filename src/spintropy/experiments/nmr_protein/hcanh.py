"""
Protein-specific H(CA)NH experiment (Figure 7.37 of "Protein NMR
Spectroscopy", 2nd edition) using pre-set values of J-couplings
used in the magnetisation transfer stages. The simulation uses
the bidirectional propagation method described in

             http://dx.doi.org/10.1016/j.jmr.2014.04.002

The sequence is hard-wired to work on 1H,13C,15N proteins and uses
PDB labels to select spins that will be affected by otherwise ideal
pulses. F1 is 1H, F2 is 15N, F3 is 1H. Syntax:

    fid = hcanh(spin_system, parameters, H, R, K)

Parameters:

    parameters['npoints']  - a list of three integers giving the
                             number of points in the three temporal
                             dimensions, ordered as [t1, t2, t3].

    parameters['sweep']    - a list of three real numbers giving
                             the sweep widths in the three frequency
                             dimensions, ordered as [f1, f2, f3].

    parameters['spins']    - isotopes affected by ideal broadband
                             pulses, specified as a list of
                             strings, e.g. ['1H', '15N', '1H'].

    H   - Hamiltonian matrix, received from context function

    R   - relaxation superoperator, received from context function

    K   - kinetics superoperator, received from context function

Outputs:

    fid - a dict with four keys: 'pos_pos', 'pos_neg', 'neg_pos',
          'neg_neg' that are used in the subsequent States
          quadrature processing

Note: spin labels must be set to PDB atom IDs ('CA', 'HA', etc.) in
      sys['labels'] for this sequence to work properly.

Translated from hcanh.m

MATLAB implementation author(s):

    m.walker@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=hcanh.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, state, operator, coherence, step, evolution, decouple, stitch


@add_citation('Edwards2014b', 'Protein-size spin system simulation algorithm')
def hcanh(
    spin_system: dict,
    parameters: dict,
    H: sps.spmatrix | np.ndarray,
    R: sps.spmatrix | np.ndarray,
    K: sps.spmatrix | np.ndarray,
) -> dict:
    """Protein-specific H(CA)NH 3D NMR experiment using bidirectional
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

    # Hard-coded J-couplings (Hz) from the textbook, and delays (seconds)
    # from the sequence description
    J_ch = 140
    J_nh = 92
    tau1 = abs(1.0 / (4 * J_ch))
    tau2 = abs(1.0 / (4 * J_nh))
    delta1 = abs(1.0 / (4 * J_ch))
    delta2 = 12.5e-3
    delta3 = abs(1.0 / (4 * J_nh))
    delta4 = 23.0e-3

    # Initial condition - CA protons
    if 'rho0' not in parameters:
        labels = spin_system['comp']['labels']
        HAs = [n for n, lab in enumerate(labels) if lab in ('HA', 'HA1', 'HA2', 'HA3')]
        parameters['rho0'] = state(spin_system, 'Lz', HAs, 'cheap')

    # Detection state - NH protons
    if 'coil' not in parameters:
        labels = spin_system['comp']['labels']
        HNs = [n for n, lab in enumerate(labels) if lab == 'H']
        parameters['coil'] = state(spin_system, 'L+', HNs, 'cheap')

    # Pulse operators all protons
    Hp = operator(spin_system, 'L+', parameters['spins'][0])
    Hx = (Hp + Hp.conj().T) / 2
    Hy = (Hp - Hp.conj().T) / 2j

    # Spin indices and pulse operator - only on CA carbons
    labels = spin_system['comp']['labels']
    CAs = [n for n, lab in enumerate(labels) if lab == 'CA']
    CAp = operator(spin_system, 'L+', CAs)
    CAx = (CAp + CAp.conj().T) / 2

    # Pulse operators all N
    Np = operator(spin_system, 'L+', '15N')
    Nx = (Np + Np.conj().T) / 2

    # Spin indices on CO carbons
    COs = [n for n, lab in enumerate(labels) if lab == 'C']

    # == Forward sim from rho0 up to t2 period ==

    # Pulse on 1H
    rho = step(spin_system, Hx, parameters['rho0'], np.pi / 2)

    # Coherence selection for States quadrature in F1
    rho_pos = coherence(spin_system, rho, [['1H', +1]])
    rho_neg = coherence(spin_system, rho, [['1H', -1]])

    # tau1 evolution
    rho_pos = evolution(spin_system, L, None, rho_pos, tau1, 1, 'final')
    rho_neg = evolution(spin_system, L, None, rho_neg, tau1, 1, 'final')

    # t1 evolution
    rho_stack_pos = evolution(spin_system, L, None, rho_pos, t1['timestep'] / 2, t1['nsteps'] - 1, 'trajectory')
    rho_stack_neg = evolution(spin_system, L, None, rho_neg, t1['timestep'] / 2, t1['nsteps'] - 1, 'trajectory')

    # Inversion pulse on 13CA
    rho_stack_pos = step(spin_system, CAx, rho_stack_pos, np.pi)
    rho_stack_neg = step(spin_system, CAx, rho_stack_neg, np.pi)

    # t1 rest of the evolution
    rho_stack_pos = evolution(spin_system, L, None, rho_stack_pos, t1['timestep'] / 2, t1['nsteps'] - 1, 'refocus')
    rho_stack_neg = evolution(spin_system, L, None, rho_stack_neg, t1['timestep'] / 2, t1['nsteps'] - 1, 'refocus')

    # Inversion pulse on 1H
    rho_stack_pos = step(spin_system, Hx, rho_stack_pos, np.pi)
    rho_stack_neg = step(spin_system, Hx, rho_stack_neg, np.pi)

    # tau1 evolution
    rho_stack_pos = evolution(spin_system, L, None, rho_stack_pos, tau1, 1, 'final')
    rho_stack_neg = evolution(spin_system, L, None, rho_stack_neg, tau1, 1, 'final')

    # Pulse on 13CA, y pulse on 1H
    rho_stack_pos = step(spin_system, Hy + CAx, rho_stack_pos, np.pi / 2)
    rho_stack_neg = step(spin_system, Hy + CAx, rho_stack_neg, np.pi / 2)

    # Decoupling of 13CO
    L_decCO, rho_stack_pos = decouple(spin_system, L, rho_stack_pos, COs)
    _, rho_stack_neg = decouple(spin_system, L, rho_stack_neg, COs)

    # delta1 evolution
    rho_stack_pos = evolution(spin_system, L_decCO, None, rho_stack_pos, delta1, 1, 'final')
    rho_stack_neg = evolution(spin_system, L_decCO, None, rho_stack_neg, delta1, 1, 'final')

    # Inversion pulse on 1H
    rho_stack_pos = step(spin_system, Hx, rho_stack_pos, np.pi)
    rho_stack_neg = step(spin_system, Hx, rho_stack_neg, np.pi)

    # delta2 - delta1 evolution
    rho_stack_pos = evolution(spin_system, L_decCO, None, rho_stack_pos, delta2 - delta1, 1, 'final')
    rho_stack_neg = evolution(spin_system, L_decCO, None, rho_stack_neg, delta2 - delta1, 1, 'final')

    # Inversion pulses on 13CA and 15N
    rho_stack_pos = step(spin_system, CAx + Nx, rho_stack_pos, np.pi)
    rho_stack_neg = step(spin_system, CAx + Nx, rho_stack_neg, np.pi)

    # delta2 evolution
    rho_stack_pos = evolution(spin_system, L_decCO, None, rho_stack_pos, delta2, 1, 'final')
    rho_stack_neg = evolution(spin_system, L_decCO, None, rho_stack_neg, delta2, 1, 'final')

    # Pulses on 13CA and 15N
    rho_stack_pos = step(spin_system, CAx + Nx, rho_stack_pos, np.pi / 2)
    rho_stack_neg = step(spin_system, CAx + Nx, rho_stack_neg, np.pi / 2)

    # delta3 evolution
    rho_stack_pos = evolution(spin_system, L_decCO, None, rho_stack_pos, delta3, 1, 'final')
    rho_stack_neg = evolution(spin_system, L_decCO, None, rho_stack_neg, delta3, 1, 'final')

    # == Backward sim from coil up to t2 period ==

    # Get decoupled evolution generator
    L_decCA, _ = decouple(spin_system, L, None, CAs)

    # Detection on 1H backwards in time under adjoint Liouvillian
    coil_stack = evolution(
        spin_system, L_decCA.conj().T, None, parameters['coil'], -t3['timestep'], t3['nsteps'] - 1, 'trajectory'
    )

    # Select single quantum coherence
    coil_stack = coherence(spin_system, coil_stack, [[parameters['spins'][0], 1]])

    # tau2 evolution backwards in time under adjoint Liouvillian
    coil_stack = evolution(spin_system, L.conj().T, None, coil_stack, -tau2, 1, 'final')

    # Backward inversion pulses on 1H and 15N
    coil_stack = step(spin_system, Hx + Nx, coil_stack, -np.pi)

    # tau2 evolution backwards in time under adjoint Liouvillian
    coil_stack = evolution(spin_system, L.conj().T, None, coil_stack, -tau2, 1, 'final')

    # Backward pulses on 1H and 15N
    coil_stack = step(spin_system, Hx + Nx, coil_stack, -np.pi / 2)

    # delta4 evolution backwards in time under adjoint Liouvillian
    coil_stack = evolution(spin_system, L_decCO.conj().T, None, coil_stack, -delta4, 1, 'final')

    # Backward inversion pulse on 15N
    coil_stack = step(spin_system, Nx, coil_stack, -np.pi)

    # == Stitch the halves ==

    # Coherence selection for States quadrature in F2
    coil_stack_pos = coherence(spin_system, coil_stack, [['15N', +1]])
    coil_stack_neg = coherence(spin_system, coil_stack, [['15N', -1]])

    # Stitching
    stitch_ops = [Hx, L_decCO, CAx]
    stitch_pars = [np.pi, abs(delta4 - delta3), np.pi]
    fid = {
        'pos_pos': stitch(spin_system, L_decCO, rho_stack_pos, coil_stack_pos, stitch_ops, stitch_pars, t1, t2, t3),
        'pos_neg': stitch(spin_system, L_decCO, rho_stack_pos, coil_stack_neg, stitch_ops, stitch_pars, t1, t2, t3),
        'neg_pos': stitch(spin_system, L_decCO, rho_stack_neg, coil_stack_pos, stitch_ops, stitch_pars, t1, t2, t3),
        'neg_neg': stitch(spin_system, L_decCO, rho_stack_neg, coil_stack_neg, stitch_ops, stitch_pars, t1, t2, t3),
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
    """Input validation for hcanh."""

    if spin_system['bas']['formalism'] != 'sphten-liouv':
        raise ValueError('this function is only available for sphten-liouv formalism.')

    for name, mat in [('H', H), ('R', R), ('K', K)]:
        if not (isinstance(mat, np.ndarray) or sps.issparse(mat)):
            raise ValueError('H, R and K arguments must be matrices.')

    if H.shape != R.shape or R.shape != K.shape:
        raise ValueError('H, R and K matrices must have the same dimension.')

    if 'sweep' not in parameters:
        raise ValueError("sweep width should be specified in parameters['sweep'].")
    sweep = np.asarray(parameters['sweep'])
    if (
        not np.issubdtype(sweep.dtype, np.number)
        or not np.isrealobj(sweep)
        or sweep.size != 3
        or not np.all(np.isfinite(sweep))
        or np.any(sweep <= 0)
    ):
        raise ValueError("parameters['sweep'] must be a vector of three positive real numbers.")

    if 'spins' not in parameters:
        raise ValueError("working spins should be specified in parameters['spins'].")
    if (
        not isinstance(parameters['spins'], list)
        or len(parameters['spins']) != 3
        or not all(isinstance(item, str) for item in parameters['spins'])
    ):
        raise ValueError("parameters['spins'] must be a three-element list of strings.")

    if 'npoints' not in parameters:
        raise ValueError("number of points should be specified in parameters['npoints'].")
    npoints = parameters['npoints']
    if (
        not hasattr(npoints, '__len__')
        or len(npoints) != 3
        or not all(isinstance(n, (int, np.integer)) for n in npoints)
        or any(n < 1 for n in npoints)
    ):
        raise ValueError("parameters['npoints'] must be a list of three positive integers.")

    if parameters['spins'] != ['1H', '15N', '1H']:
        raise ValueError("parameters['spins'] must be set to ['1H', '15N', '1H'].")


# The running craze is a symptom of our deplorable age [...] Jogging
# is not only undignified but absurd. It is a confession that people
# feel that they lead displeasingly unhealthy lives, but are not pre-
# pared to do anything preventative, rather than remedial, about it.
# The answer for someone who thinks that he is overweight is to eat
# less for a while, not to leap around at unseemly exercises. And
# the way to eat less is, simply, to eat less.
#
# Geoffrey Wheatcroft
