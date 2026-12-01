"""
HCCH-COSY pulse sequence from Figure 7.26a of Protein NMR Spectroscopy
(2nd edition) using the bidirectional propagation method described in

             http://dx.doi.org/10.1016/j.jmr.2014.04.002

The sequence is hard-wired to work on 1H,13C proteins and uses PDB
labels to select spins that will be affected by otherwise ideal pulses.
F1 is 1H, F2 is C, F3 is H. Syntax:

    fid = hcch_cosy(spin_system, parameters, H, R, K)

Parameters:

    parameters['npoints']      - a list of three integers giving the
                                 number of points in the three temporal
                                 dimensions, ordered as [t1, t2, t3].

    parameters['sweep']        - a list of three real numbers giving
                                 the sweep widths in the three frequency
                                 dimensions, ordered as [f1, f2, f3].

    parameters['J_cc']         - 13C-13C J-coupling to be used for
                                 magnetisation transfer, typically 35 Hz

    parameters['J_ch']         - 1H-13C J-coupling to be used for
                                 magnetisation transfer, typically 140 Hz

    parameters['delta']        - evolution delay, see the pulse sequence
                                 diagram, typically 1.1e-3 seconds.

    parameters['decouple_f3']  - list of spins to be decoupled during
                                 the detection period, typically ['13C']

    H   - Hamiltonian matrix, received from context function

    R   - relaxation superoperator, received from context function

    K   - kinetics superoperator, received from context function

Outputs:

    fid - a dict with four keys: 'pos_pos', 'pos_neg', 'neg_pos',
          'neg_neg' that are used in the subsequent States
          quadrature processing

Note: spin labels must be set to PDB atom IDs ('CA', 'HA', etc.) in
      sys['labels'] for this sequence to work properly.

Translated from hcch_cosy.m

MATLAB implementation author(s):

    m.walker@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=hcch_cosy.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, state, operator, coherence, step, evolution, decouple, stitch


@add_citation('Cavanagh2007', 'Protein NMR spectroscopy textbook')
@add_citation('Edwards2014b', 'Protein-size spin system simulation algorithm')
def hcch_cosy(
    spin_system: dict,
    parameters: dict,
    H: sps.spmatrix | np.ndarray,
    R: sps.spmatrix | np.ndarray,
    K: sps.spmatrix | np.ndarray,
) -> dict:
    """HCCH-COSY 3D NMR experiment using bidirectional propagation."""

    # Check consistency
    _grumble(spin_system, parameters, H, R, K)

    # Compose Liouvillian
    L = H + 1j * R + 1j * K

    # Coherent evolution timesteps
    t1 = {'nsteps': parameters['npoints'][0], 'timestep': 1.0 / parameters['sweep'][0]}
    t2 = {'nsteps': parameters['npoints'][1], 'timestep': 1.0 / parameters['sweep'][1]}
    t3 = {'nsteps': parameters['npoints'][2], 'timestep': 1.0 / parameters['sweep'][2]}

    # J-coupling evolution time
    tau_ch = abs(1.0 / (4 * parameters['J_ch']))

    # Coherence transfer delays
    tau_cc = abs(1.0 / (8 * parameters['J_cc']))
    DELTA = tau_cc - parameters['delta']

    # Initial condition
    rho0 = state(spin_system, 'Lz', '1H', 'cheap')

    # Detection state
    coil = state(spin_system, 'L+', '1H', 'cheap')

    # Pulse operators all protons
    Hp = operator(spin_system, 'L+', '1H')
    Hx = (Hp + Hp.conj().T) / 2

    # Pulse operators all carbons
    Cp = operator(spin_system, 'L+', '13C')
    Cx = (Cp + Cp.conj().T) / 2

    # Selective pulse on CO carbons
    labels = spin_system['comp']['labels']
    COs = [n for n, lab in enumerate(labels) if lab == 'C']
    COp = operator(spin_system, 'L+', COs)
    COx = (COp + COp.conj().T) / 2

    # == Forward sim from rho0 up to t2 period ==

    # Pulse on 1H
    rho = step(spin_system, Hx, rho0, np.pi / 2)

    # Coherence selection for States quadrature in F1
    rho_pos = coherence(spin_system, rho, [['1H', +1]])
    rho_neg = coherence(spin_system, rho, [['1H', -1]])

    # t1 evolution
    rho_stack_pos = evolution(spin_system, L, None, rho_pos, t1['timestep'] / 2, t1['nsteps'] - 1, 'trajectory')
    rho_stack_neg = evolution(spin_system, L, None, rho_neg, t1['timestep'] / 2, t1['nsteps'] - 1, 'trajectory')

    # Inversion pulse on 13C
    rho_stack_pos = step(spin_system, Cx, rho_stack_pos, np.pi)
    rho_stack_neg = step(spin_system, Cx, rho_stack_neg, np.pi)

    # t1 rest of the evolution
    rho_stack_pos = evolution(spin_system, L, None, rho_stack_pos, t1['timestep'] / 2, t1['nsteps'] - 1, 'refocus')
    rho_stack_neg = evolution(spin_system, L, None, rho_stack_neg, t1['timestep'] / 2, t1['nsteps'] - 1, 'refocus')

    # tau evolution
    rho_stack_pos = evolution(spin_system, L, None, rho_stack_pos, tau_ch, 1, 'final')
    rho_stack_neg = evolution(spin_system, L, None, rho_stack_neg, tau_ch, 1, 'final')

    # Inversion pulses on 1H and 13C
    rho_stack_pos = step(spin_system, Hx + Cx, rho_stack_pos, np.pi)
    rho_stack_neg = step(spin_system, Hx + Cx, rho_stack_neg, np.pi)

    # tau evolution
    rho_stack_pos = evolution(spin_system, L, None, rho_stack_pos, tau_ch, 1, 'final')
    rho_stack_neg = evolution(spin_system, L, None, rho_stack_neg, tau_ch, 1, 'final')

    # Pulses on 1H and 13C
    rho_stack_pos = step(spin_system, Hx + Cx, rho_stack_pos, np.pi / 2)
    rho_stack_neg = step(spin_system, Hx + Cx, rho_stack_neg, np.pi / 2)

    # == Backward sim from coil up to t2 period ==

    # Get decoupled evolution generator
    L_dec, _ = decouple(spin_system, L, None, parameters['decouple_f3'])

    # Detection on 1H backwards in time under adjoint Liouvillian
    coil_stack = evolution(spin_system, L_dec.conj().T, None, coil, -t3['timestep'], t3['nsteps'] - 1, 'trajectory')

    # Select single quantum coherence
    coil_stack = coherence(spin_system, coil_stack, [['1H', 1]])

    # tau evolution
    coil_stack = evolution(spin_system, L.conj().T, None, coil_stack, -tau_ch, 1, 'final')

    # Inversion pulses on 1H and 13C
    coil_stack = step(spin_system, Hx + Cx, coil_stack, -np.pi)

    # tau evolution
    coil_stack = evolution(spin_system, L.conj().T, None, coil_stack, -tau_ch, 1, 'final')

    # Pulses on 1H and 13C
    coil_stack = step(spin_system, Hx + Cx, coil_stack, -np.pi / 2)

    # delta evolution
    coil_stack = evolution(spin_system, L.conj().T, None, coil_stack, -parameters['delta'], 1, 'final')

    # Inversion pulse on 1H
    coil_stack = step(spin_system, Hx, coil_stack, -np.pi)

    # DELTA evolution
    coil_stack = evolution(spin_system, L.conj().T, None, coil_stack, -DELTA, 1, 'final')

    # Inversion pulse on 13C
    coil_stack = step(spin_system, Cx, coil_stack, -np.pi)

    # DELTA + delta evolution
    coil_stack = evolution(spin_system, L.conj().T, None, coil_stack, -DELTA - parameters['delta'], 1, 'final')

    # Pulse on 13C
    coil_stack = step(spin_system, Cx, coil_stack, -np.pi / 2)

    # delta evolution
    coil_stack = evolution(spin_system, L.conj().T, None, coil_stack, -parameters['delta'], 1, 'final')

    # Inversion pulse on 13C
    coil_stack = step(spin_system, Cx, coil_stack, -np.pi)

    # == Stitch the halves ==

    # Coherence selection for States quadrature in F2
    coil_stack_pos = coherence(spin_system, coil_stack, [['13C', +1]])
    coil_stack_neg = coherence(spin_system, coil_stack, [['13C', -1]])

    # Bidirectional evolution and stitching
    stitch_ops = [COx, L, Hx]
    stitch_pars = [np.pi, parameters['delta'], np.pi]
    fid = {
        'pos_pos': stitch(spin_system, L, rho_stack_pos, coil_stack_pos, stitch_ops, stitch_pars, t1, t2, t3),
        'pos_neg': stitch(spin_system, L, rho_stack_pos, coil_stack_neg, stitch_ops, stitch_pars, t1, t2, t3),
        'neg_pos': stitch(spin_system, L, rho_stack_neg, coil_stack_pos, stitch_ops, stitch_pars, t1, t2, t3),
        'neg_neg': stitch(spin_system, L, rho_stack_neg, coil_stack_neg, stitch_ops, stitch_pars, t1, t2, t3),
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
    """Input validation for hcch_cosy."""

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

    if 'J_ch' not in parameters:
        raise ValueError("scalar coupling should be specified in parameters['J_ch'].")
    if not _is_positive_real_scalar(parameters['J_ch']):
        raise ValueError("parameters['J_ch'] must be a positive real scalar.")

    if 'J_cc' not in parameters:
        raise ValueError("scalar coupling should be specified in parameters['J_cc'].")
    if not _is_positive_real_scalar(parameters['J_cc']):
        raise ValueError("parameters['J_cc'] must be a positive real scalar.")

    if 'delta' not in parameters:
        raise ValueError("delta delay should be specified in parameters['delta'].")
    if not _is_positive_real_scalar(parameters['delta']):
        raise ValueError("parameters['delta'] must be a positive real scalar.")
    if parameters['delta'] >= 1 / (8 * parameters['J_cc']):
        raise ValueError("parameters['delta'] must be shorter than the C-C transfer delay.")

    if 'decouple_f3' not in parameters:
        raise ValueError("decoupling list should be specified in parameters['decouple_f3'].")
    if not isinstance(parameters['decouple_f3'], list) or not all(
        isinstance(item, str) for item in parameters['decouple_f3']
    ):
        raise ValueError("parameters['decouple_f3'] must be a list of strings.")

    if list(parameters['spins']) != ['1H', '13C', '1H']:
        raise ValueError("parameters['spins'] must be set to ['1H', '13C', '1H'].")


def _is_positive_real_scalar(value) -> bool:
    """True for a one-element, finite, real, strictly positive value."""

    # Refuse anything that is not a single finite real number
    arr = np.asarray(value)
    if not np.issubdtype(arr.dtype, np.number) or not np.isrealobj(arr) or arr.size != 1:
        return False

    # A NaN, an infinity or a non-positive value is not a valid delay
    return bool(np.isfinite(arr).all()) and bool(arr > 0)


# Laplace went in state to beg Napoleon to accept a copy of his work [...]
# Someone had told Napoleon that the book contained no mention of the name
# of God; Napoleon, who was fond of putting embarrassing questions, recei-
# ved it with the remark, "M. Laplace, they tell me you have written this
# large book on the system of the universe, and have never even mentioned
# its Creator." Laplace, who, though the most supple of politicians, was
# as stiff as a martyr on every point of his philosophy, drew himself up
# and answered bluntly, "I didn't need this hypothesis." Napoleon, greatly
# amused, told this reply to Lagrange, who exclaimed, "Ah! That is a fine
# hypothesis; it explains a lot."
#
# W. W. Rouse Ball, "A Short Account of the History of Mathematics"
