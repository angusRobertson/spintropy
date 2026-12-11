"""Bloch-Siegert gate in the Liouville-space GRAPE engine.

Target: src/spintropy/kernel/optimcon/grape_liouv.py

Five things are proved here, in the order a reader needs them:

1. the gate reproduces MATLAB. `features_bss.m`'s spin system, driven through
   the producer `bss_ops`, is compared element by element against a
   MATLAB R2025b oracle taken at Spinach `03c62c4e` -- fidelity and the full
   2 x 50 gradient, with `bsiegert` both on and off.
2. the forward generator is right, against an oracle that is not MATLAB: a
   slice-by-slice `expm(-1j*L*dt)` reference built in the test itself.
3. the gradient is the true derivative of this file's own fidelity, by central
   finite differences, on a system whose response term is the same order as
   its linear control term. This is what fails if the chain-rule factor of two
   is dropped, if the backward generator loses its conjugation, or if the
   time reversal is rebased wrongly.
4. `resp_ops` survives the pickling that `parfor` performs on its broadcast
   tuple, which is the only way the response operators can reach a worker --
   `ss_parfor` carries `sys`, `tols` and `bas` and has no `control` key at all.
5. the trapezium gradient is the derivative of the trapezium fidelity, on a
   NON-UNIFORM time grid. The gate itself is rectangle-only in the `.m`, so
   this fifth test defends the other integrator, whose middle-step
   `aux_vec_b` propagation carries a time-step index that a uniform grid
   cannot discriminate.

The section on `fid_type='average'` and `traj_pen` checks them against
identities rather than against `grape_liouv`'s own arithmetic: an `expm`
reference and centred differences of it (rectangle), centred differences of the
engine's fidelity (trapezium), the mean of truncated-pulse terminal fidelities,
the node-mean of the expectation value along the returned trajectory, and a
penalty built from the target that cancels the averaged fidelity exactly through
keyholes. `zeeman-wavef` is covered alongside `zeeman-liouv` because its penalty
source depends on the state. MATLAB R2026a references come from two MATLAB
probes on hand-built problems with no `create()`, the second through keyholes.

The last section covers the stroboscopic steady state, on a hand-built
four-state `sphten-liouv` problem. The orbit's start is checked against
the unit eigenvector of a period propagator built with scipy's `expm`,
the gradient against centred differences of the steady-state fidelity, and all
of it against a MATLAB R2025b run of `grape_liouv.m` on the same problem. A
frozen 1e5 delay, which `step()` refuses, must run through the propagator arm,
and a spy shows that the trajectories never call `step()` under the switch.
Two further identities need neither `grape_liouv` nor MATLAB. The steady-state
gradient is the derivative of the period's unit-pinned fixed point, built from
scipy's `expm` and `expm_frechet` and one linear solve. A full relaxation delay
in mid-period resets the orbit to the drift's equilibrium, derived by hand, so
the slices before the delay cannot reach the fidelity.

The final section covers the rectangle gradient's auxiliary matrix, which the
worker assembles directly in CSC storage rather than through sps.bmat. It must
be sps.bmat's matrix in sps.bmat's storage, bit for bit, and the dense block
formula; storage the direct assembly does not cover must still go through
sps.bmat; and the worker must give the same gradient columns, to the last bit,
while calling neither sps.bmat nor scipy's sparse norm. Its last test holds each
column to Van Loan's block identity, by which the top half of
expm(-i dt [[L, G], [0, L]]) [0; rho] is the Frechet derivative of expm at
-i dt L in the direction -i dt G, applied to rho, from scipy's expm_frechet; it
records the matrix step() is handed for each coordinate, and counts the sparse
matrices the worker constructs inside and outside step() with a profile hook on
scipy's base class constructor, which no route through scipy's sparse
arithmetic avoids.

The last section covers the batch that propagates all of a case's auxiliary
vectors, the gradient's and the Hessian's, in one block-diagonal Taylor series.
Each batched vector must be, to the last bit, what step() gives it on the matrix
sps.bmat assembles; every whole call must give the bytes of the per-step path,
forced by closing the dimension gate; and each case the batch leaves to the
per-step code is shown by what only that code does: its step() calls, step()'s
reports, warnings and refusals. A batch must stop at its cost bound and assemble
only its own blocks, and the Goodwin block's stack of forward derivatives, built
once per control, must give the bytes of the stack built at every time step.
"""

from __future__ import annotations

import pickle
import re
import sys
import warnings
from pathlib import PurePath

import numpy as np
import pytest
import scipy.sparse as sps
from scipy.linalg import expm, expm_frechet

from conftest import needs_a_pool
from _device_standin import install_cupy_backend
from spintropy import basis, comm, create, grape_liouv, hilb2liouv, operator, pauli, spin, state
import spintropy.kernel.optimcon.grape_liouv as grape_liouv_module
import spintropy.kernel.step as step_module
from spintropy.kernel.backend import backend_is_gpu
from spintropy.kernel.backend._numpy_backend import NumpyBackend
from spintropy.kernel.optimcon.bss_ops import bss_ops
from spintropy.kernel.optimcon.grape_liouv import _grape_liouv_rect_grad_algorithm
from spintropy.kernel.optimcon.output_levels import GrapeOutputs

# MATLAB R2025b, Spinach at 03c62c4e, features_bss.m system with one 5e4 Hz Lx
# offset, deterministic guess, printed to 17 significant figures. Rows are
# control channels, four numbers per source line.
_MATLAB_FIDELITY_ON = 8.12527024739031906e-02
_MATLAB_FIDELITY_OFF = 7.94650867104611941e-02

_MATLAB_GRAD_ON = """
    -5.37811377370291466e-08 -5.26674596001578446e-08 -4.98878032261396087e-08 -4.54926065879656399e-08
    -3.95916943285656914e-08 -3.23564584948115966e-08 -2.40194726569931809e-08 -1.48711118839812724e-08
    -5.25284653226629058e-09 4.45298289764414800e-09 1.38369190383437761e-08 2.24794535050093624e-08
    2.99709310197423581e-08 3.59335368073515253e-08 4.00443266151758519e-08 4.20579900379403612e-08
    4.18278122419466519e-08 3.93231456921398346e-08 3.46416520100452367e-08 2.80146527801097588e-08
    1.98041600706792990e-08 1.04905569640571715e-08 6.50467182924215379e-10 -9.07492359622710912e-09
    -1.80199875752831828e-08 -2.55411972253318539e-08 -3.10671677924528703e-08 -3.41484728749149962e-08
    -3.45029039111013615e-08 -3.20515507668355603e-08 -2.69411925778077547e-08 -1.95490801498401193e-08
    -1.04673007523215877e-08 -4.65528792182874971e-10 9.56699546987347738e-09 1.86970984597958676e-08
    2.60353719172058256e-08 3.08282129367565843e-08 3.25448124849448093e-08 3.09488517129906486e-08
    2.61449090333858542e-08 1.85911014350713000e-08 9.07233406075918609e-09 -1.36740604323544549e-09
    -1.15303174593284706e-08 -2.01988739646271603e-08 -2.62849425725602635e-08 -2.89761504579395144e-08
    -2.78595855527692538e-08 -2.30032941832680970e-08
    3.92790208813592906e-07 3.79851145106991035e-07 3.53969602676873635e-07 3.15194097892294515e-07
    2.64122317305159659e-07 2.01952274331848737e-07 1.30508606549683375e-07 5.22373237423555769e-08
    -2.98369591005998346e-08 -1.12195899636382866e-07 -1.90956940095101287e-07 -2.62047193527545013e-07
    -3.21418008191621460e-07 -3.65292559695556486e-07 -3.90434572982068684e-07 -3.94422051933394874e-07
    -3.75906096140340610e-07 -3.34831983787076919e-07 -2.72598205956246933e-07 -1.92129552764913318e-07
    -9.78431114085741544e-08 4.50855862140570458e-09 1.08124664856702565e-07 2.05570733716857422e-07
    2.89304652811498714e-07 3.52284528867661895e-07 3.88614959461684387e-07 3.94176284078985048e-07
    3.67172809612488039e-07 3.08532693646076444e-07 2.22095715814225857e-07 1.14536713262726863e-07
    -5.00759527145177619e-09 -1.25612904925798220e-07 -2.35513416013455912e-07 -3.23253489966962109e-07
    -3.78942779979538705e-07 -3.95482899445249618e-07 -3.69615151706581951e-07 -3.02636543278656391e-07
    -2.00648974238860827e-07 -7.42458130073362038e-08 6.24001513332205328e-08 1.93007655973010989e-07
    3.01093405223391462e-07 3.72109976139927388e-07 3.95546549775784447e-07 3.66688446592258338e-07
    2.87736595287606534e-07 1.68040760137425158e-07
"""

_MATLAB_GRAD_OFF = """
    -4.73440304864749370e-08 -4.55709836345048198e-08 -4.20498059919445516e-08 -3.68621145221728025e-08
    -3.01567340467993425e-08 -2.21507240528137540e-08 -1.31271632695717871e-08 -3.42925240914449807e-09
    6.54955668398508278e-09 1.63794953206720919e-08 2.56123121253287500e-08 3.38025462436547539e-08
    4.05314512257774483e-08 4.54324431697682378e-08 4.82166241379013447e-08 4.86966560530088559e-08
    4.68070662813971545e-08 4.26189901997333959e-08 3.63474324028630177e-08 2.83493847781723264e-08
    1.91115935099959422e-08 9.22741959254758270e-09 -6.36929986193818107e-10 -9.78555249407183845e-09
    -1.75430910828122337e-08 -2.33087546293947879e-08 -2.66099085643956239e-08 -2.71503861552949533e-08
    -2.48483991201022376e-08 -1.98591361203828401e-08 -1.25779039454499526e-08 -3.62101680348161166e-09
    6.21646234079579277e-09 1.60246897718200046e-08 2.48606999639136738e-08 3.18411763567912053e-08
    3.62375328519595420e-08 3.75629660814742390e-08 3.56406104123521387e-08 3.06426708323315250e-08
    2.30925639149565061e-08 1.38256365362165554e-08 3.90872598744761772e-09 -5.47577030604686905e-09
    -1.31701705722741959e-08 -1.81902140611196589e-08 -1.98630404016593742e-08 -1.79343315979879065e-08
    -1.26263750509115295e-08 -4.63369734351351580e-09
    3.93804854727249702e-07 3.81200642176490642e-07 3.55643254485338204e-07 3.17168296384719122e-07
    2.66360275600050689e-07 2.04404354406682245e-07 1.33113318859230325e-07 5.49230491576097438e-08
    -2.71495103149898256e-08 -1.09590521170235426e-07 -1.88518135705278656e-07 -2.59855892070342936e-07
    -3.19546980766212587e-07 -3.63801786195430124e-07 -3.89366851496244374e-07 -3.93799177076086983e-07
    -3.75725945843735764e-07 -3.35066843079753371e-07 -2.73194616481460875e-07 -1.93009905657337303e-07
    -9.89090983966488009e-08 3.37065265390178878e-09 1.07036998952306689e-07 2.04655615874103468e-07
    2.88675417982449070e-07 3.52036244870770465e-07 3.88815730708086595e-07 3.94859984455499721e-07
    3.68334066930983120e-07 3.10124855851301632e-07 2.24032347136184785e-07 1.16696898877346539e-07
    -2.77020211277036301e-09 -1.23457754891333406e-07 -2.33598327763687837e-07 -3.21718761937693905e-07
    -3.77895709134858036e-07 -3.94984439652116230e-07 -3.69670442032347251e-07 -3.03190825896774671e-07
    -2.01589990558221457e-07 -7.54131295858208041e-08 6.11992333499667524e-08 1.91976836102809960e-07
    3.00422853667573571e-07 3.71951347481545597e-07 3.95990797369545460e-07 3.67749757775598648e-07
    2.89345365462742783e-07 1.70047630688554747e-07
"""


def _golden(blob: str) -> np.ndarray:
    """Parse an embedded MATLAB gradient block into a (2, 50) array."""

    # Split the whole block on whitespace and reshape row-major, two channels
    return np.array([float(token) for token in blob.split()]).reshape(2, 50)


def _normalised(vector) -> np.ndarray:
    """Dense, flat, 2-norm normalised copy of a state vector."""

    # Densify whatever state() handed back, then normalise as features_bss.m does
    dense = np.asarray(vector.todense() if sps.issparse(vector) else vector).ravel()
    return dense / np.linalg.norm(dense, 2)


def _one_proton_system() -> dict:
    """The features_bss.m spin system: a single proton with a 1 MHz Larmor frequency."""

    # Larmor frequency of 1 MHz, spin() returns (multiplicity, gamma, data)
    sys_dict = {'magnet': 2 * np.pi * 1e6 / spin('1H')[1], 'isotopes': ['1H'], 'output': 'hush'}

    # Spinach housekeeping
    spin_system = create(sys_dict, {'zeeman': {'scalar': [0.0]}})
    return basis(spin_system, {'formalism': 'sphten-liouv', 'approximation': 'none'})


def _features_bss_problem() -> dict:
    """Rebuild the exact grape_liouv call behind the MATLAB oracle."""

    # Spin system and the two normalised states
    spin_system = _one_proton_system()
    rho_init = _normalised(state(spin_system, ['Lz'], [0]))
    rho_targ = _normalised(state(spin_system, ['Lx'], [0]))

    # Control operators; features_bss.m uses Lx as the offset operator too
    ctrl_x = sps.csc_matrix(operator(spin_system, 'Lx', '1H'))
    ctrl_y = sps.csc_matrix(operator(spin_system, 'Ly', '1H'))

    # Power level, timing grid and the deterministic initial guess
    pwr_level = 0.2 * abs(spin_system['inter']['basefrqs'][0])
    nsteps = 50
    pulse_dt = (8.0 * np.pi / pwr_level / nsteps) * np.ones(nsteps)
    guess = np.vstack([np.linspace(0.1, 0.5, nsteps), 0.05 * np.ones(nsteps)])

    # The drift is zero on resonance, the ensemble member is one 5e4 Hz Lx offset
    drift = sps.csc_matrix(2 * np.pi * 5e4 * ctrl_x)

    # Signed carrier frequency of the channel, one entry per control operator
    carrier_frq = -spin('1H')[1] * spin_system['inter']['magnet']

    # Bloch-Siegert response operators from their producer, bss_ops
    resp_ops = bss_ops(spin_system, ['1H', '1H'], [carrier_frq, carrier_frq])

    # Control structure as optimcon would leave it
    spin_system['control'] = {
        'integrator': 'rectangle',
        'method': 'lbfgs',
        'dead_time': 0,
        'pulse_dt': pulse_dt,
        'pulse_ntpts': nsteps,
        'keyholes': [None] * nsteps,
        'resp_ops': resp_ops,
        'fid_type': 'terminal',
        'traj_pen': [],
        'steady': False,
    }

    # Hand the whole problem back to the caller
    return {
        'spin_system': spin_system,
        'drifts': [drift],
        'controls': [ctrl_x, ctrl_y],
        'waveform': pwr_level * guess,
        'rho_init': rho_init,
        'rho_targ': rho_targ,
    }


def _synthetic_problem(non_hermitian: bool) -> dict:
    """A small system whose response term is the same order as its linear control term.

    `bss_ops` can only build real multiples of Lz today, which are Hermitian and
    order 1e-8, so neither the conjugation nor the chain-rule factor is visible
    in a physical problem. The engine's contract is generic in `resp_ops`, so
    this problem amplifies them and, on request, makes them non-Hermitian.
    """

    # Spin system and the two normalised states
    spin_system = _one_proton_system()
    rho_init = _normalised(state(spin_system, ['Lz'], [0]))
    rho_targ = _normalised(state(spin_system, ['Lx'], [0]))

    # Control operators and the longitudinal operator the response is built from
    ctrl_x = sps.csc_matrix(operator(spin_system, 'Lx', '1H'))
    ctrl_y = sps.csc_matrix(operator(spin_system, 'Ly', '1H'))
    op_z = sps.csc_matrix(operator(spin_system, 'Lz', '1H'))

    # Eight time slices, a waveform that varies along both channels
    nsteps = 8
    pulse_dt = 2.0e-6 * np.ones(nsteps)
    waveform = np.vstack(
        [
            1.0e5 * np.linspace(0.7, 1.3, nsteps),
            0.6e5 * np.linspace(1.2, 0.5, nsteps),
        ]
    )

    # A small longitudinal drift
    drift = sps.csc_matrix(2 * np.pi * 3.0e3 * op_z)

    # Response operators, amplified, optionally non-Hermitian
    if non_hermitian:
        resp_ops = [sps.csc_matrix(1.0e-5 * (op_z + 0.4j * ctrl_x)), sps.csc_matrix(0.7e-5 * (op_z - 0.3j * ctrl_y))]
    else:
        resp_ops = [sps.csc_matrix(1.0e-5 * op_z), sps.csc_matrix(0.7e-5 * op_z)]

    # Control structure as optimcon would leave it
    spin_system['control'] = {
        'integrator': 'rectangle',
        'method': 'lbfgs',
        'dead_time': 0,
        'pulse_dt': pulse_dt,
        'pulse_ntpts': nsteps,
        'keyholes': [None] * nsteps,
        'bsiegert': True,
        'resp_ops': resp_ops,
        'fid_type': 'terminal',
        'traj_pen': [],
        'steady': False,
    }

    # Hand the whole problem back to the caller
    return {
        'spin_system': spin_system,
        'drifts': [drift],
        'controls': [ctrl_x, ctrl_y],
        'waveform': waveform,
        'rho_init': rho_init,
        'rho_targ': rho_targ,
    }


def _trapezium_problem() -> dict:
    """The synthetic problem again, on the trapezium integrator and a NON-UNIFORM grid.

    The trapezium gradient reads two different `pulse_dt` entries per middle
    step, and a uniform grid makes the two indistinguishable. The intervals
    below are deliberately unequal so that the index is discriminated, and the
    drift array holds two DIFFERENT drifts so that `mod(n, ndrifts)` is not
    the identity either.
    """

    # Spin system and the two normalised states
    spin_system = _one_proton_system()
    rho_init = _normalised(state(spin_system, ['Lz'], [0]))
    rho_targ = _normalised(state(spin_system, ['Lx'], [0]))

    # Control operators and the longitudinal operator the drift is built from
    ctrl_x = sps.csc_matrix(operator(spin_system, 'Lx', '1H'))
    ctrl_y = sps.csc_matrix(operator(spin_system, 'Ly', '1H'))
    op_z = sps.csc_matrix(operator(spin_system, 'Lz', '1H'))
    controls = [ctrl_x, ctrl_y]

    # Six unequal intervals, so the waveform carries seven nodes
    nsteps = 6
    pulse_dt = 2.0e-6 * np.array([1.0, 1.6, 0.7, 1.9, 1.2, 0.5])
    waveform = np.vstack(
        [
            1.0e5 * np.linspace(0.7, 1.3, nsteps + 1),
            0.6e5 * np.linspace(1.2, 0.5, nsteps + 1),
        ]
    )

    # Two distinct drifts, so that the drift-cycling index is discriminated too
    drifts = [
        sps.csc_matrix(2 * np.pi * 3.0e3 * op_z),
        sps.csc_matrix(2 * np.pi * 3.0e3 * op_z + 2 * np.pi * 1.1e3 * ctrl_x),
    ]

    # Control-control commutators, exactly as optimcon() precomputes them
    nctrls = len(controls)
    cc_comm: list[list] = [[None] * nctrls for _ in range(nctrls)]
    cc_comm_idx = np.zeros((nctrls, nctrls), dtype=bool)
    for n_op in range(nctrls):
        for m_op in range(nctrls):
            commutator = comm(controls[n_op], controls[m_op])
            cc_comm[n_op][m_op] = commutator
            if sps.issparse(commutator):
                comm_norm = sps.linalg.norm(commutator, 1)
            else:
                comm_norm = np.linalg.norm(commutator, 1)
            cc_comm_idx[n_op, m_op] = comm_norm < spin_system['tols']['liouv_zero']

    # Control structure as optimcon would leave it for the trapezium integrator
    spin_system['control'] = {
        'integrator': 'trapezium',
        'method': 'lbfgs',
        'dead_time': 0,
        'pulse_dt': pulse_dt,
        'pulse_ntpts': nsteps + 1,
        'keyholes': [None] * nsteps,
        'cc_comm': cc_comm,
        'cc_comm_idx': cc_comm_idx,
        'fid_type': 'terminal',
        'traj_pen': [],
        'steady': False,
    }

    # Hand the whole problem back to the caller
    return {
        'spin_system': spin_system,
        'drifts': drifts,
        'controls': controls,
        'waveform': waveform,
        'rho_init': rho_init,
        'rho_targ': rho_targ,
    }


def _call(problem: dict, n_outputs: GrapeOutputs, waveform: np.ndarray | None = None):
    """Invoke grape_liouv on a problem dictionary, optionally with a substitute waveform."""

    # Positional argument order of grape_liouv, with 'real' fidelity throughout
    return grape_liouv(
        problem['spin_system'],
        problem['drifts'],
        problem['controls'],
        problem['waveform'] if waveform is None else waveform,
        problem['rho_init'],
        problem['rho_targ'],
        'real',
        n_outputs,
    )


@pytest.fixture(autouse=True)
def _serial_parfor(monkeypatch):
    """Force the serial parfor path so the suite spawns no worker pool."""

    # poolsize() reads this at call time, so a per-test monkeypatch is enough
    monkeypatch.setenv('SPINTROPY_SERIAL', '1')


def test_bss_ops_reproduces_the_matlab_response_operators():
    """The producer that opens the gate returns MATLAB's response operators exactly."""

    # Build the problem and pull the response operators out of it
    problem = _features_bss_problem()
    resp_ops = problem['spin_system']['control']['resp_ops']

    # Both channels address the same isotope on the same carrier, so both agree
    assert len(resp_ops) == 2
    assert sps.issparse(resp_ops[0])
    assert resp_ops[0].shape == (4, 4)
    assert resp_ops[0].nnz == 2

    # MATLAB reports resp_ops{1}(2,2) and resp_ops{1}(4,4) in 1-based indices
    dense = np.asarray(resp_ops[0].todense())
    assert dense[1, 1] == pytest.approx(-3.97887357729738372e-08, rel=1e-14)
    assert dense[3, 3] == pytest.approx(+3.97887357729738372e-08, rel=1e-14)


@pytest.mark.parametrize(
    'bsiegert, matlab_fidelity, matlab_gradient',
    [
        (True, _MATLAB_FIDELITY_ON, _MATLAB_GRAD_ON),
        (False, _MATLAB_FIDELITY_OFF, _MATLAB_GRAD_OFF),
    ],
    ids=['gate_on', 'gate_off'],
)
def test_bloch_siegert_gate_matches_the_matlab_oracle(bsiegert, matlab_fidelity, matlab_gradient):
    """Fidelity and the whole gradient array agree with MATLAB, gate on and gate off."""

    # Set the gate and run for the gradient
    problem = _features_bss_problem()
    problem['spin_system']['control']['bsiegert'] = bsiegert
    _, fidelity, grad, _ = _call(problem, GrapeOutputs.GRADIENT)

    # The tolerance is set by expm and the Krylov step, not by the gate
    golden = _golden(matlab_gradient)
    assert fidelity == pytest.approx(matlab_fidelity, rel=1e-9)
    assert np.max(np.abs(grad - golden)) / np.max(np.abs(golden)) < 1e-8


def test_the_gate_actually_changes_the_answer():
    """Switching bsiegert on moves the fidelity and the gradient by the amount MATLAB reports."""

    # Run the same problem with the gate on and with the gate off
    problem = _features_bss_problem()
    problem['spin_system']['control']['bsiegert'] = True
    _, fid_on, grad_on, _ = _call(problem, GrapeOutputs.GRADIENT)
    problem['spin_system']['control']['bsiegert'] = False
    _, fid_off, grad_off, _ = _call(problem, GrapeOutputs.GRADIENT)

    # MATLAB reports 2.249561e-02 and 4.638895e-02 for these two ratios
    fid_shift = abs(fid_on - fid_off) / abs(fid_off)
    grad_shift = np.max(np.abs(grad_on - grad_off)) / np.max(np.abs(grad_off))
    assert fid_shift == pytest.approx(2.249561e-02, rel=1e-5)
    assert grad_shift == pytest.approx(4.638895e-02, rel=1e-5)


def test_absent_bsiegert_key_is_not_an_error():
    """Every caller that predates the flag has no 'bsiegert' key, and must still run."""

    # The fixture sets no 'bsiegert' key, so dropping resp_ops leaves exactly what a pre-flag caller builds
    problem = _features_bss_problem()
    del problem['spin_system']['control']['resp_ops']
    _, fidelity, grad, _ = _call(problem, GrapeOutputs.GRADIENT)

    # The answer must be the gate-off answer, bit for bit
    problem_off = _features_bss_problem()
    problem_off['spin_system']['control']['bsiegert'] = False
    _, fidelity_off, grad_off, _ = _call(problem_off, GrapeOutputs.GRADIENT)
    assert fidelity == fidelity_off
    assert np.array_equal(grad, grad_off)


def test_forward_generator_matches_an_independent_expm_reference():
    """The forward generator carries the squared waveform times the response operator."""

    # Run the engine for the fidelity alone
    problem = _synthetic_problem(non_hermitian=True)
    _, fidelity, _, _ = _call(problem, GrapeOutputs.FIDELITY)

    # Rebuild the same propagation from scratch, slice by slice
    waveform = problem['waveform']
    controls = problem['controls']
    resp_ops = problem['spin_system']['control']['resp_ops']
    pulse_dt = problem['spin_system']['control']['pulse_dt']
    rho = problem['rho_init'].astype(complex)
    for n in range(waveform.shape[1]):
        # Drift, then the linear control term, then the quadratic response term
        generator = problem['drifts'][0].toarray().astype(complex)
        for k in range(waveform.shape[0]):
            generator = generator + waveform[k, n] * controls[k].toarray()
        for k in range(waveform.shape[0]):
            generator = generator + waveform[k, n] ** 2 * resp_ops[k].toarray()
        rho = expm(-1j * generator * pulse_dt[n]) @ rho

    # The reference and the engine must agree to numerical noise
    reference = float(np.real(np.conj(problem['rho_targ']) @ rho))
    assert fidelity == pytest.approx(reference, rel=1e-12)

    # The response term is not a rounding correction on this problem
    rho_nobss = problem['rho_init'].astype(complex)
    for n in range(waveform.shape[1]):
        generator = problem['drifts'][0].toarray().astype(complex)
        for k in range(waveform.shape[0]):
            generator = generator + waveform[k, n] * controls[k].toarray()
        rho_nobss = expm(-1j * generator * pulse_dt[n]) @ rho_nobss
    reference_nobss = float(np.real(np.conj(problem['rho_targ']) @ rho_nobss))
    assert abs(reference - reference_nobss) / abs(reference) > 0.2


@pytest.mark.parametrize('non_hermitian', [False, True], ids=['hermitian', 'non_hermitian'])
def test_gradient_is_the_derivative_of_the_fidelity(non_hermitian):
    """Central finite differences of this file's own fidelity reproduce its own gradient.

    A dropped chain-rule factor of two, a backward generator that transposes
    without conjugating, and a mis-rebased time reversal all break this.
    """

    # Analytic gradient from the engine
    problem = _synthetic_problem(non_hermitian=non_hermitian)
    _, _, grad, _ = _call(problem, GrapeOutputs.GRADIENT)

    # Central differences of the fidelity, one waveform entry at a time
    waveform = problem['waveform']
    step = 1.0
    finite_diff = np.zeros_like(waveform, dtype=float)
    for k in range(waveform.shape[0]):
        for n in range(waveform.shape[1]):
            plus = waveform.copy()
            plus[k, n] += step
            minus = waveform.copy()
            minus[k, n] -= step
            fid_plus = _call(problem, GrapeOutputs.FIDELITY, plus)[1]
            fid_minus = _call(problem, GrapeOutputs.FIDELITY, minus)[1]
            finite_diff[k, n] = (fid_plus - fid_minus) / (2 * step)

    # The two must agree far more closely than the size of the response term
    assert np.max(np.abs(grad - finite_diff)) / np.max(np.abs(finite_diff)) < 1e-7


def _rect_broadcast(frozen: np.ndarray | None = None) -> tuple:
    """The rectangle gradient body's broadcast tuple on the synthetic problem, exactly as the call site builds it."""

    # Build the pieces the rectangle gradient worker is handed
    problem = _synthetic_problem(non_hermitian=True)
    spin_system = problem['spin_system']
    ss_parfor = {
        'sys': spin_system['sys'],
        'tols': spin_system['tols'],
        'bas': {'formalism': spin_system['bas']['formalism']},
    }

    # The stripped system genuinely cannot carry the response operators
    assert 'control' not in ss_parfor

    # Precompute the first slice generator the way the engine does
    waveform = problem['waveform']
    resp_ops = spin_system['control']['resp_ops']
    nsteps = waveform.shape[1]
    nctrls = waveform.shape[0]
    generator = problem['drifts'][0].copy()
    for k in range(nctrls):
        generator = generator + waveform[k, 0] * problem['controls'][k]
    for k in range(nctrls):
        generator = generator + waveform[k, 0] ** 2 * resp_ops[k]

    # Assemble the trajectories and the zero blocks
    dim = problem['rho_init'].shape[0]
    fwd_traj = np.tile(problem['rho_init'].astype(complex), (nsteps + 1, 1)).T
    bwd_traj = np.tile(problem['rho_targ'].astype(complex), (nsteps + 1, 1)).T
    zero_state = np.zeros(dim, dtype=complex)
    zero_drift = sps.csc_matrix((dim, dim), dtype=complex)

    # The broadcast tuple exactly as the call site builds it
    return (
        nctrls,
        ss_parfor,
        [generator] * nsteps,
        problem['controls'],
        zero_drift,
        zero_state,
        fwd_traj,
        bwd_traj,
        spin_system['control']['pulse_dt'],
        waveform,
        True,
        resp_ops,
        False,
        None,
        np.zeros(waveform.shape, dtype=bool) if frozen is None else frozen,
    )


def test_response_operators_reach_a_worker_through_the_broadcast_tuple():
    """The parfor broadcast is pickled to workers, and ss_parfor has no 'control' key."""

    # The broadcast tuple exactly as the call site builds it
    broadcast = _rect_broadcast()

    # A round trip through pickle is what parfor's parallel path performs
    direct, direct_pen = _grape_liouv_rect_grad_algorithm(0, *broadcast)
    through_pickle, through_pickle_pen = _grape_liouv_rect_grad_algorithm(0, *pickle.loads(pickle.dumps(broadcast)))
    assert direct_pen is None
    assert through_pickle_pen is None
    assert np.allclose(direct, through_pickle, rtol=0, atol=0)

    # And the gate genuinely changes what that worker computes
    ungated = list(broadcast)
    ungated[10] = False
    ungated[11] = None
    assert not np.allclose(direct, _grape_liouv_rect_grad_algorithm(0, *ungated)[0])


def test_the_trapezium_gradient_is_the_derivative_of_the_trapezium_fidelity():
    """Central finite differences reproduce the trapezium gradient on an unequal time grid.

    The trapezium gradient carries four rebased indices that no other test in
    this file reaches, and each needs a fixture feature to become visible:

    * `aux_vec_b` in the middle-step branch propagates over the interval to
      the LEFT of the node, `dt(n-1)` in the `.m`, while `aux_vec_a` uses the
      one to its right. A uniform grid makes those two numerically identical,
      so `pulse_dt` here is deliberately unequal.
    * the three drift pairs -- one in the last-step branch and two in the
      middle-step branch -- index `drifts` modulo `ndrifts`, which is the
      identity for a single drift, so the array here holds two DIFFERENT
      drifts.

    All four were mutated one at a time and every one of them fails this test.
    """

    # Analytic gradient from the engine, one column per waveform node
    problem = _trapezium_problem()
    _, _, grad, _ = _call(problem, GrapeOutputs.GRADIENT)
    waveform = problem['waveform']
    assert grad.shape == waveform.shape
    assert grad.shape[1] == len(problem['spin_system']['control']['pulse_dt']) + 1

    # Central differences of the fidelity, one waveform entry at a time
    step = 1.0
    finite_diff = np.zeros_like(waveform, dtype=float)
    for k in range(waveform.shape[0]):
        for n in range(waveform.shape[1]):
            plus = waveform.copy()
            plus[k, n] += step
            minus = waveform.copy()
            minus[k, n] -= step
            fid_plus = _call(problem, GrapeOutputs.FIDELITY, plus)[1]
            fid_minus = _call(problem, GrapeOutputs.FIDELITY, minus)[1]
            finite_diff[k, n] = (fid_plus - fid_minus) / (2 * step)

    # Measured agreement is 2.3e-10 relative; a wrong dt index costs 2.9e-01
    assert np.max(np.abs(grad - finite_diff)) / np.max(np.abs(finite_diff)) < 1e-7


# ---------------------------------------------------------------------------
# Time-averaged fidelity and trajectory penalties
# ---------------------------------------------------------------------------

# Spin-1/2 operators written out, so the MATLAB probe and this file build the same matrices
_SX = np.array([[0, 1], [1, 0]], dtype=complex) / 2
_SY = np.array([[0, -1j], [1j, 0]], dtype=complex) / 2
_SZ = np.array([[1, 0], [0, -1]], dtype=complex) / 2

# Six unequal intervals, and waveforms for the two integrators, as in the MATLAB probe
_TRAJ_NSTEPS = 6
_TRAJ_PULSE_DT = np.array([0.11, 0.07, 0.13, 0.09, 0.12, 0.08])
# fmt: off
_TRAJ_WAVE = {
    'rectangle': np.array([[2.0, -1.5,  3.1, 0.7, -2.2,  1.4],
                           [0.9,  2.6, -1.1, 1.8,  0.5, -2.9]]),
    'trapezium': np.array([[2.0, -1.5,  3.1, 0.7, -2.2,  1.4, 0.6],
                           [0.9,  2.6, -1.1, 1.8,  0.5, -2.9, 1.3]]),
}
# fmt: on

# Tolerances, each set from the measurement quoted beside the test that uses it
_TRAJ_VALUE_RTOL = 1e-12
_TRAJ_FD_STEP = 1e-5
_TRAJ_FD_RTOL = 1e-7
_TRAJ_MATLAB_RTOL = 1e-11
_TRAJ_CANCEL_ATOL = 1e-13

# MATLAB R2026a, Spinach 47e537e4, grape_liouv.m on the probe's problems. Keys are
# (formalism, integrator, fid_type, fidelity_type, penalty on); values are the fidelity and
# the gradient with one row per control channel. The penalties are {[0.4;1.0],[0.1;-0.3i]}
# in zeeman-liouv and {0.5*[1 1;1 1],[0.2 0;0 -0.2]} in zeeman-wavef.
# fmt: off
_MATLAB_TRAJ = {
    ('zeeman-liouv', 'rectangle', 'terminal', 'real', True): (
        -0.34678896993922192,
        [
            [-0.022894677366803437, -0.013285783893266241, -0.023620643120379835, -0.01826370346719302,
             -0.020545314158938118, -0.018607074960218205],
            [0.017792386527173146, 0.020984299622815235, 0.046039546577560306, 0.03244767673456259,
             0.0637569488409176, 0.053992354042424084],
        ],
    ),
    ('zeeman-liouv', 'rectangle', 'average', 'square', False): (
        0.56301558695643228,
        [
            [0.048095135162946945, 0.025295305603642633, 0.038293308270291315, 0.018636048225103265,
             0.018502514943020777, 0.006719699052826969],
            [0.10605016149664172, 0.05621184504508059, 0.08224525883283662, 0.03666223623628813,
             0.03545113425756865, 0.012714267237988386],
        ],
    ),
    ('zeeman-liouv', 'rectangle', 'average', 'square', True): (
        -0.33393178256795431,
        [
            [0.046676723750440685, 0.028696317947510225, 0.05292785593415497, 0.025375161596843054,
             0.019601520060647984, 0.008071400069345893],
            [0.030073806228895494, 0.01605932579062523, 0.02192392952117371, 0.009996971772950114,
             0.00982268811993129, 0.00212394979303083],
        ],
    ),
    ('zeeman-liouv', 'trapezium', 'terminal', 'real', True): (
        -0.31129965563007544,
        [
            [-0.013661763692179116, -0.02262366458318868, -0.02247434568122574, -0.023289581375808915,
             -0.02002400258623924, -0.023673116089823146, -0.011126861754777515],
            [0.008354632594534873, 0.017825760112791383, 0.03349102107868775, 0.0418396273402063,
             0.053795741067983016, 0.06082383418700208, 0.02610707791807507],
        ],
    ),
    ('zeeman-liouv', 'trapezium', 'average', 'square', False): (
        0.56133111991386286,
        [
            [0.018890052938965184, 0.025849754728437906, 0.022086343102269073, 0.020352856081049846,
             0.013995690967825287, 0.008543736322035823, 0.0021867364177703035],
            [0.05683564512154347, 0.08720080197643913, 0.07593167450665125, 0.06850723630375559,
             0.04444546818133437, 0.02842443185620271, 0.006990023607415862],
        ],
    ),
    ('zeeman-liouv', 'trapezium', 'average', 'square', True): (
        -0.37180802003886793,
        [
            [0.010564564594063906, 0.01864823456794977, 0.02302481979137276, 0.022529479916538437,
             0.014804317201285342, 0.00972265546583551, 0.0027525975454222584],
            [0.021092700406954372, 0.0326720777413983, 0.02827255712796449, 0.024245405833496617,
             0.014662207622814099, 0.008594697527196226, 0.0019075618560733532],
        ],
    ),
    ('zeeman-wavef', 'rectangle', 'terminal', 'real', True): (
        -0.1126662012418761,
        [
            [-0.02893173197370702, -0.019661588123705755, -0.0350299133977761, -0.024838489270933288,
             -0.03766508284515062, -0.02422069109524565],
            [-0.024615713400941458, -0.011173187239398748, -0.012307730543087383, -0.000987376845713239,
             -0.0031502787146599695, -0.003253589862862091],
        ],
    ),
    ('zeeman-wavef', 'rectangle', 'average', 'square', False): (
        0.8192807826948364,
        [
            [-0.02529983332634731, -0.014394438174227262, -0.024443267898998627, -0.013039676814148351,
             -0.009910412288847922, -0.003579030505706308],
            [0.031487191736450273, 0.01467387545895335, 0.017434560766191536, 0.004382651738424699,
             0.00313775709616379, 0.0015237524457898265],
        ],
    ),
    ('zeeman-wavef', 'rectangle', 'average', 'square', True): (
        -0.032502913498207775,
        [
            [-0.035380654423585324, -0.018269106782081736, -0.026573651910613845, -0.012849700922258206,
             -0.0103666457754914, -0.003317602313909651],
            [-0.009433222884361658, -0.006433984812812481, -0.012247462089128937, -0.008433542791961814,
             -0.008778746342038327, -0.0031367745366565154],
        ],
    ),
    ('zeeman-wavef', 'trapezium', 'terminal', 'real', True): (
        -0.017229379084416241,
        [
            [-0.015205068171762084, -0.024988113654070825, -0.026574707141882606, -0.028623194556006547,
             -0.02856595967782285, -0.02512690258218286, -0.009259941278068035],
            [-0.012495997789284615, -0.01976600862983949, -0.014370779460308201, -0.01023405032683155,
             -0.00672097282877024, -0.004873366435664435, -0.0006948076153661933],
        ],
    ),
    ('zeeman-wavef', 'trapezium', 'average', 'square', False): (
        0.86625131792704979,
        [
            [-0.009527807409266585, -0.015925543702580487, -0.015423765704709965, -0.015015228832002903,
             -0.009374744980745225, -0.006545871349537953, -0.0018605338551324335],
            [0.015359093085185401, 0.022589786533811385, 0.017819536761424996, 0.013737764925026784,
             0.008746150382503799, 0.0055924655346903255, 0.00131979716993385],
        ],
    ),
    ('zeeman-wavef', 'trapezium', 'average', 'square', True): (
        0.04282563227259728,
        [
            [-0.017595626838132927, -0.02626604428999259, -0.022304698330518027, -0.019366023320339244,
             -0.011645373690744532, -0.007009345827898223, -0.0017267427662464585],
            [-0.0060577200270706885, -0.0107773016816132, -0.01095582522995707, -0.012209296840644576,
             -0.008754527689331494, -0.005953423788456026, -0.0015879950754747912],
        ],
    ),
}
# fmt: on

# The second probe: the same problems with keyholes {2} and {4} = @(v)v.*[1;0], for the
# 'average' 'square' fidelity with the penalty on. Keys are (formalism, integrator)
# fmt: off
_MATLAB_TRAJ_KEYHOLES = {
    ('zeeman-liouv', 'rectangle'): (
        -0.30590339156212326,
        [
            [0.006123035373781083, 0.0016718209488865122, 0.01810269197877331, 0.005043429382517665,
             -0.022250756990483858, -0.006662109762958567],
            [0.01268941841109688, 0.005660500103339973, -0.015568058050023526, 0.0020175057767076463,
             -0.020253985884528473, -0.008893522574994789],
        ],
    ),
    ('zeeman-liouv', 'trapezium'): (
        -0.34861387064168858,
        [
            [-0.00021210834255608226, 0.0018984010153872146, 0.006296335482308908, 0.005882912221282864,
             -0.0029301265072591834, -0.005296176604932009, -0.0010200931579236767],
            [0.009322981486056453, 0.013113126081174691, 0.0013989155024860872, -0.0024422807531955396,
             -0.014536227267975836, -0.02063401243807529, -0.0055172618102205875],
        ],
    ),
    ('zeeman-wavef', 'rectangle'): (
        0.12153688851045708,
        [
            [-0.006428401772493982, -0.0006767179205343556, -0.009346449806599143, -0.002119228329278815,
             -0.008346311981119686, -0.002711761774072955],
            [-0.005680629835847736, -0.0012492193583839278, -0.0036513897753460162, -0.0003495955533114538,
             -0.006101592323490992, -0.0020644467380706915],
        ],
    ),
    ('zeeman-wavef', 'trapezium'): (
        0.13345877751158752,
        [
            [-0.0027906306259328933, -0.0028385327265860556, -0.0038911563557110247, -0.003959734043088558,
             -0.005525989465687386, -0.006561609865765443, -0.0015833800596725608],
            [-0.0027344205462119077, -0.003344409929799806, -0.0029072624888501074, -0.0029316238173560487,
             -0.0032350747066756556, -0.004298450098995189, -0.001127587656932281],
        ],
    ),
}
# fmt: on


def _traj_problem(formalism: str, integrator: str, fid_type: str = 'terminal', with_pen: bool = False) -> dict:
    """The MATLAB probe's vector-space problems, as the engine receives them."""

    # zeeman-liouv: the non-Hermitian drift of test_dynamic_optimcon_remaining.m, state-vector penalties
    if formalism == 'zeeman-liouv':
        drifts = [np.array([[0.20, 0.10], [-0.05, -0.10]])]
        if integrator == 'trapezium':
            drifts.append(np.array([[0.10, 0.30], [0.20, -0.20]]))
        controls = [np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, -1j], [1j, 0]])]
        rho_init = np.array([1.0, 0.2])
        rho_targ = np.array([0.3, 1.0])
        traj_pen = [np.array([[0.4], [1.0]]), sps.csc_matrix(np.array([[0.1], [-0.3j]]))]

    # zeeman-wavef: a spin-1/2 wavefunction and Hermitian square penalties, the second sparse
    else:
        drifts = [1.7 * _SZ + 0.4 * _SX]
        if integrator == 'trapezium':
            drifts.append(1.2 * _SZ - 0.3 * _SY)
        controls = [_SX, _SY]
        rho_init = np.array([1.0, 0.0], dtype=complex)
        rho_targ = np.array([np.cos(0.4), np.exp(0.7j) * np.sin(0.4)])
        traj_pen = [0.5 * np.ones((2, 2), dtype=complex), sps.csc_matrix(np.array([[0.2, 0.0], [0.0, -0.2]]))]

    # The control structure optimcon would leave, with the fields the engine reads
    waveform = _TRAJ_WAVE[integrator].copy()
    control = {
        'pulse_dt': _TRAJ_PULSE_DT.copy(),
        'pulse_ntpts': waveform.shape[1],
        'integrator': integrator,
        'dead_time': 0,
        'keyholes': [None] * _TRAJ_NSTEPS,
        'method': 'lbfgs',
        'plotting': [],
        'steady': False,
        'phase_cycle': np.zeros((1, 0)),
        'fid_type': fid_type,
        'traj_pen': traj_pen if with_pen else [],
    }

    # Control-control commutators for the trapezium, as optimcon precomputes them
    if integrator == 'trapezium':
        control['cc_comm'] = [[a @ b - b @ a for b in controls] for a in controls]
        control['cc_comm_idx'] = np.array([[np.linalg.norm(c, 1) < 1e-14 for c in row] for row in control['cc_comm']])

    # The minimal spin system the engine reads
    spin_system = {
        'sys': {'output': 'hush', 'enable': [], 'disable': []},
        'tols': {'liouv_zero': 1e-14, 'small_matrix': 64, 'dense_matrix': 0.5, 'prop_chop': 1e-14},
        'bas': {'formalism': formalism},
        'control': control,
    }
    return {
        'spin_system': spin_system,
        'drifts': drifts,
        'controls': controls,
        'waveform': waveform,
        'rho_init': rho_init,
        'rho_targ': rho_targ,
    }


def _traj_call(problem: dict, fidelity_type: str, n_outputs: GrapeOutputs, waveform: np.ndarray | None = None):
    """Invoke grape_liouv on a problem dictionary with a chosen fidelity type."""

    # Positional argument order of grape_liouv
    return grape_liouv(
        problem['spin_system'],
        problem['drifts'],
        problem['controls'],
        problem['waveform'] if waveform is None else waveform,
        problem['rho_init'],
        problem['rho_targ'],
        fidelity_type,
        n_outputs,
    )


def _traj_penalty(problem: dict, nodes: np.ndarray) -> float:
    """Node-mean of the summed penalty's expectation value, written out per formalism."""

    # Sum the operators densely
    pen_op = sum(op.toarray() if sps.issparse(op) else op for op in problem['spin_system']['control']['traj_pen'])

    # A quadratic form for wavefunctions, a linear functional for state vectors
    if problem['spin_system']['bas']['formalism'] == 'zeeman-wavef':
        values = [np.real(np.vdot(nodes[:, k], pen_op @ nodes[:, k])) for k in range(nodes.shape[1])]
    else:
        values = [np.real(np.vdot(np.ravel(pen_op), nodes[:, k])) for k in range(nodes.shape[1])]
    return float(np.mean(values))


def _traj_reference_objective(problem: dict, fidelity_type: str, waveform: np.ndarray | None = None):
    """The rectangle trajectory objective of grape_liouv.m, by explicit exponentials."""

    # Propagate node by node with the piecewise-constant generator
    control = problem['spin_system']['control']
    wave = problem['waveform'] if waveform is None else waveform
    psi = np.asarray(problem['rho_init'], dtype=complex)
    nodes = []
    for n in range(_TRAJ_NSTEPS):
        generator = problem['drifts'][0] + sum(wave[k, n] * problem['controls'][k] for k in range(2))
        psi = expm(-1j * generator * control['pulse_dt'][n]) @ psi
        nodes.append(psi)
    nodes = np.array(nodes).T

    # Target on the conjugated side, the last node alone or every node with equal weight
    overlaps = np.conj(problem['rho_targ']) @ nodes
    if control['fid_type'] == 'terminal':
        overlaps = overlaps[-1:]
    value = {
        'real': np.mean(np.real(overlaps)),
        'imag': np.mean(np.imag(overlaps)),
        'square': np.mean(np.abs(overlaps) ** 2),
    }[fidelity_type]

    # Subtract the penalty when one is set
    if control['traj_pen']:
        value = value - _traj_penalty(problem, nodes)
    return float(value), nodes


def _traj_central_differences(objective, waveform: np.ndarray) -> np.ndarray:
    """Centred finite differences of a scalar objective, one waveform element at a time."""

    # Difference entry by entry
    grad = np.zeros(waveform.shape)
    for k in range(waveform.shape[0]):
        for n in range(waveform.shape[1]):
            plus = waveform.copy()
            minus = waveform.copy()
            plus[k, n] = plus[k, n] + _TRAJ_FD_STEP
            minus[k, n] = minus[k, n] - _TRAJ_FD_STEP
            grad[k, n] = (objective(plus) - objective(minus)) / (2 * _TRAJ_FD_STEP)
    return grad


_TRAJ_COMBINATIONS = pytest.mark.parametrize(
    'fid_type, with_pen',
    [('terminal', False), ('average', False), ('terminal', True), ('average', True)],
    ids=['terminal', 'average', 'terminal_pen', 'average_pen'],
)


@pytest.mark.parametrize('formalism', ['zeeman-liouv', 'zeeman-wavef'])
@pytest.mark.parametrize('fidelity_type', ['real', 'imag', 'square'])
@_TRAJ_COMBINATIONS
def test_rectangle_trajectory_objective_and_gradient_match_an_independent_propagation(
    formalism, fidelity_type, fid_type, with_pen
):
    """Value and gradient of every cost-term combination, against expm and centred differences of it.

    zeeman-wavef is the only formalism where the penalty source depends on the state,
    so it alone discriminates the factor of two, the conjugation in dot() and the
    per-node source index. Measured: the value agrees to 6.8e-14 relative and the gradient
    to 7.2e-10 of max|grad|, worst over the 24 cases; the smallest imaginary overlap at any
    node is 1.2e-01.
    """

    # Evaluate the engine and the independent reference on the same problem
    problem = _traj_problem(formalism, 'rectangle', fid_type, with_pen)
    _, fidelity, grad, hess = _traj_call(problem, fidelity_type, GrapeOutputs.GRADIENT)
    reference, nodes = _traj_reference_objective(problem, fidelity_type)
    assert hess is None

    # The imaginary fidelity is only a test when the overlaps have an imaginary part
    overlaps = np.conj(problem['rho_targ']) @ nodes
    assert np.min(np.abs(np.imag(overlaps))) > 1e-2, 'the fixture target does not discriminate the imaginary part'

    # The value the gradient belongs to
    assert abs(fidelity - reference) <= _TRAJ_VALUE_RTOL * abs(reference), f'{fidelity!r} against {reference!r}'

    # The gradient, relative to its largest element
    grad_ref = _traj_central_differences(
        lambda wave: _traj_reference_objective(problem, fidelity_type, wave)[0], problem['waveform']
    )
    error = np.max(np.abs(grad - grad_ref)) / np.max(np.abs(grad_ref))
    assert error < _TRAJ_FD_RTOL, f'analytic gradient departs from finite differences by {error:.3e} of max|grad|'


@pytest.mark.parametrize('formalism', ['zeeman-liouv', 'zeeman-wavef'])
@pytest.mark.parametrize('fidelity_type', ['real', 'imag', 'square'])
@_TRAJ_COMBINATIONS
def test_trapezium_trajectory_gradient_is_the_derivative_of_its_fidelity(formalism, fidelity_type, fid_type, with_pen):
    """All four trapezium pen_col sites, against centred differences of the engine's own fidelity.

    The problem has two different drifts and an unequal grid. Measured: 2.0e-09 of max|grad|,
    worst over the 18 cases.
    """

    # Analytic gradient from the engine
    problem = _traj_problem(formalism, 'trapezium', fid_type, with_pen)
    _, _, grad, _ = _traj_call(problem, fidelity_type, GrapeOutputs.GRADIENT)

    # Centred differences of the fidelity the same engine reports
    def objective(wave):
        return _traj_call(problem, fidelity_type, GrapeOutputs.FIDELITY, wave)[1]

    grad_ref = _traj_central_differences(objective, problem['waveform'])
    error = np.max(np.abs(grad - grad_ref)) / np.max(np.abs(grad_ref))
    assert error < _TRAJ_FD_RTOL, f'analytic gradient departs from finite differences by {error:.3e} of max|grad|'


@pytest.mark.parametrize('formalism', ['zeeman-liouv', 'zeeman-wavef'])
@pytest.mark.parametrize('integrator', ['rectangle', 'trapezium'])
@pytest.mark.parametrize('fidelity_type', ['real', 'imag', 'square'])
def test_average_fidelity_is_the_mean_of_the_truncated_pulse_terminal_fidelities(formalism, integrator, fidelity_type):
    """Averaging over nodes 1..N is the terminal fidelity of the pulse cut after each node, averaged.

    The terminal engine is the one the MATLAB goldens above pin, so this checks the
    averaging without trusting the costates. Measured: 4.0e-16 relative, and the average sits
    at least 1.7e-02 relative away from the terminal value.
    """

    # The whole pulse, averaged
    problem = _traj_problem(formalism, integrator, 'average')
    _, fid_avg, _, _ = _traj_call(problem, fidelity_type, GrapeOutputs.FIDELITY)
    _, fid_avg_grad_level, _, _ = _traj_call(problem, fidelity_type, GrapeOutputs.GRADIENT)

    # The same pulse cut after node k, terminal fidelity, for k = 1..N
    truncated = []
    for k in range(1, _TRAJ_NSTEPS + 1):
        cut = _traj_problem(formalism, integrator, 'terminal')
        ncols = k if integrator == 'rectangle' else k + 1
        cut['spin_system']['control']['pulse_dt'] = _TRAJ_PULSE_DT[:k].copy()
        cut['spin_system']['control']['keyholes'] = [None] * k
        cut['spin_system']['control']['pulse_ntpts'] = ncols
        truncated.append(_traj_call(cut, fidelity_type, GrapeOutputs.FIDELITY, cut['waveform'][:, :ncols])[1])

    # The identity, at both output levels
    expected = float(np.mean(truncated))
    assert abs(fid_avg - expected) <= _TRAJ_VALUE_RTOL * abs(expected)
    assert fid_avg_grad_level == fid_avg

    # And the average is not the terminal value in disguise
    assert abs(fid_avg - truncated[-1]) > 1e-3 * abs(truncated[-1])


@pytest.mark.parametrize('formalism', ['zeeman-liouv', 'zeeman-wavef'])
@pytest.mark.parametrize('integrator', ['rectangle', 'trapezium'])
@pytest.mark.parametrize('fid_type', ['terminal', 'average'])
def test_penalty_is_the_node_mean_of_the_expectation_value_along_the_trajectory(formalism, integrator, fid_type):
    """Switching the penalty on subtracts mean_k of the expectation value at nodes 1..N and nothing else.

    The nodes are read back from the returned forward trajectory, and the expectation
    value is written out independently for each formalism. Measured: exact (0.0) on penalties
    of 0.82 to 0.93.
    """

    # The same problem with and without the penalty, returning the trajectory
    problem_off = _traj_problem(formalism, integrator, fid_type, False)
    problem_on = _traj_problem(formalism, integrator, fid_type, True)
    problem_on['spin_system']['control']['return_traj'] = True
    _, fid_off, grad_off, _ = _traj_call(problem_off, 'real', GrapeOutputs.GRADIENT)
    traj_data, fid_on, grad_on, _ = _traj_call(problem_on, 'real', GrapeOutputs.GRADIENT)

    # The subtraction, and a penalty that visibly moves both answers
    penalty = _traj_penalty(problem_on, traj_data['forward'][:, 1:])
    assert abs((fid_off - fid_on) - penalty) < 1e-14
    assert abs(penalty) > 1e-2
    assert np.max(np.abs(grad_on - grad_off)) > 1e-2 * np.max(np.abs(grad_off))


@pytest.mark.parametrize('key', list(_MATLAB_TRAJ), ids=lambda key: '-'.join(str(part) for part in key))
def test_trajectory_terms_match_matlab(key):
    """Fidelity and gradient against grape_liouv.m on the same hand-built problem.

    MATLAB values from the probe of these problems (R2026a, Spinach 47e537e4).
    Measured agreement over all 48 probe cases for this engine: 1.9e-14 relative
    on the fidelity and 1.1e-15 of max|grad| on the gradient.
    """

    # Run the engine on the probe's problem
    formalism, integrator, fid_type, fidelity_type, with_pen = key
    problem = _traj_problem(formalism, integrator, fid_type, with_pen)
    _, fidelity, grad, _ = _traj_call(problem, fidelity_type, GrapeOutputs.GRADIENT)

    # Compare against the MATLAB dump
    ml_fidelity, ml_grad = _MATLAB_TRAJ[key]
    ml_grad = np.array(ml_grad)
    assert abs(fidelity - ml_fidelity) <= _TRAJ_MATLAB_RTOL * abs(ml_fidelity), f'{fidelity!r} against {ml_fidelity!r}'
    error = np.max(np.abs(grad - ml_grad)) / np.max(np.abs(ml_grad))
    assert error < _TRAJ_MATLAB_RTOL, f'gradient departs from MATLAB by {error:.3e} of max|grad|'


@pytest.mark.parametrize('key', list(_MATLAB_TRAJ_KEYHOLES), ids=lambda key: '-'.join(key))
def test_trajectory_terms_through_keyholes_match_matlab(key):
    """Both costates through keyholes on nodes 2 and 4, against grape_liouv.m.

    MATLAB values from the second probe, the same problems through these
    keyholes (R2026a, Spinach 47e537e4). Measured agreement over all 48 keyhole
    probe cases for this engine: 6.3e-15 relative on the fidelity and 1.2e-15
    of max|grad| on the gradient.
    """

    # Run the engine on the probe's problem with the probe's keyholes
    formalism, integrator = key
    problem = _traj_problem(formalism, integrator, 'average', True)
    problem['spin_system']['control']['keyholes'] = [
        None,
        _first_component_keyhole,
        None,
        _first_component_keyhole,
        None,
        None,
    ]
    _, fidelity, grad, _ = _traj_call(problem, 'square', GrapeOutputs.GRADIENT)

    # Compare against the MATLAB dump
    ml_fidelity, ml_grad = _MATLAB_TRAJ_KEYHOLES[key]
    ml_grad = np.array(ml_grad)
    assert abs(fidelity - ml_fidelity) <= _TRAJ_MATLAB_RTOL * abs(ml_fidelity), f'{fidelity!r} against {ml_fidelity!r}'
    error = np.max(np.abs(grad - ml_grad)) / np.max(np.abs(ml_grad))
    assert error < _TRAJ_MATLAB_RTOL, f'gradient departs from MATLAB by {error:.3e} of max|grad|'


def _first_component_keyhole(vector):
    """A linear, idempotent keyhole on a two-element state: keep the first component."""

    # Zero the second element and keep the first
    return vector * np.array([1.0, 0.0])


@pytest.mark.parametrize('formalism', ['zeeman-liouv', 'zeeman-wavef'])
@pytest.mark.parametrize('integrator', ['rectangle', 'trapezium'])
def test_a_penalty_built_from_the_target_cancels_the_averaged_fidelity_through_keyholes(formalism, integrator):
    """The penalty that equals the averaged fidelity makes the objective identically zero.

    zeeman-liouv: traj_pen=[rho_targ] against a 'real' average. zeeman-wavef:
    traj_pen=[|t><t|] against a 'square' average, where the penalty source is
    2*|t><t|psi_k>/N and the fidelity source is <t|psi_k>*t/N inside a doubled real
    part. Both costates then see the same sources through the same keyholes, where
    no finite-difference test can reach. Measured: |fidelity| <= 1.1e-16 and max|grad| <=
    3.5e-18, against 0.26 to 0.80 and 9.3e-03 to 3.2e-02 without the penalty; deleting the keyhole
    from the penalty costate leaves max|grad| between 2.5e-02 and 8.0e-02.
    """

    # Keyholes on two interior nodes
    problem = _traj_problem(formalism, integrator, 'average')
    problem['spin_system']['control']['keyholes'] = [
        None,
        _first_component_keyhole,
        None,
        _first_component_keyhole,
        None,
        None,
    ]
    fidelity_type = 'real' if formalism == 'zeeman-liouv' else 'square'
    target = np.asarray(problem['rho_targ'], dtype=complex)
    if formalism == 'zeeman-liouv':
        penalty = target.reshape(-1, 1)
    else:
        penalty = np.outer(target, np.conj(target))

    # Without the penalty the averaged objective is not small
    _, fid_plain, grad_plain, _ = _traj_call(problem, fidelity_type, GrapeOutputs.GRADIENT)
    assert abs(fid_plain) > 1e-1 and np.max(np.abs(grad_plain)) > 1e-3

    # The keyholes must change the answer, or this is not a test of them
    _, fid_open, _, _ = _traj_call(
        _traj_problem(formalism, integrator, 'average'), fidelity_type, GrapeOutputs.FIDELITY
    )
    assert abs(fid_open - fid_plain) > 1e-2 * abs(fid_plain)

    # With the penalty on, value and gradient cancel
    problem['spin_system']['control']['traj_pen'] = [penalty]
    _, fidelity, grad, _ = _traj_call(problem, fidelity_type, GrapeOutputs.GRADIENT)
    assert abs(fidelity) < _TRAJ_CANCEL_ATOL
    assert np.max(np.abs(grad)) < _TRAJ_CANCEL_ATOL


def test_the_backward_sweep_runs_only_when_a_gradient_is_requested():
    """Keyhole calls count the sweeps: forward only, then the fidelity costate, then the penalty costate.

    grape_liouv.m runs the two sweeps as separate loops and gates the backward one,
    so a bare fidelity propagates no costate.
    """

    # An identity keyhole on every node that counts its calls
    calls = []

    def counting_keyhole(vector):
        calls.append(1)
        return vector

    # Fidelity level: the forward sweep alone
    for integrator in ('rectangle', 'trapezium'):
        problem = _traj_problem('zeeman-wavef', integrator, 'average', True)
        problem['spin_system']['control']['keyholes'] = [counting_keyhole] * _TRAJ_NSTEPS
        calls.clear()
        _traj_call(problem, 'real', GrapeOutputs.FIDELITY)
        assert len(calls) == _TRAJ_NSTEPS

        # Gradient level with a penalty: two costates ride the backward sweep
        calls.clear()
        _traj_call(problem, 'real', GrapeOutputs.GRADIENT)
        assert len(calls) == 3 * _TRAJ_NSTEPS

        # Gradient level without a penalty: one costate
        problem['spin_system']['control']['traj_pen'] = []
        calls.clear()
        _traj_call(problem, 'real', GrapeOutputs.GRADIENT)
        assert len(calls) == 2 * _TRAJ_NSTEPS


@pytest.mark.parametrize('fid_type, with_pen', [('average', False), ('terminal', True)], ids=['average', 'traj_pen'])
def test_hessians_are_refused_with_trajectory_cost_terms(fid_type, with_pen):
    """grape_liouv.m refuses nargout>3 when either term is on, before any propagation."""

    # A rectangle Newton problem asking for the Hessian
    problem = _traj_problem('zeeman-liouv', 'rectangle', fid_type, with_pen)
    problem['spin_system']['control']['method'] = 'newton'
    with pytest.raises(ValueError, match='^Hessians are not available with trajectory cost terms.$'):
        _traj_call(problem, 'real', GrapeOutputs.HESSIAN)


def test_the_hessian_still_runs_with_terminal_defaults():
    """The refusal is gated on the terms, not on the Hessian."""

    # The same Newton problem with neither term
    problem = _traj_problem('zeeman-liouv', 'rectangle')
    problem['spin_system']['control']['method'] = 'newton'
    _, _, grad, hess = _traj_call(problem, 'real', GrapeOutputs.HESSIAN)
    assert grad is not None
    assert hess.shape == (_TRAJ_WAVE['rectangle'].size, _TRAJ_WAVE['rectangle'].size)


@pytest.mark.parametrize('fid_type, with_pen', [('average', False), ('terminal', True)], ids=['average', 'traj_pen'])
def test_trajectory_cost_terms_are_refused_with_a_stroboscopic_steady_state(fid_type, with_pen):
    """The steady state is computed from the waveform, so it cannot be a fixed source for a trajectory term.

    Built on the sphten-liouv rectangle lbfgs problem, which grape_liouv.m's own
    steady-state grumble accepts, so the .m reaches this refusal too.
    """

    # The synthetic sphten-liouv problem with the switch on
    problem = _synthetic_problem(non_hermitian=False)
    control = problem['spin_system']['control']
    control['steady'] = True
    control['fid_type'] = fid_type
    control['phase_cycle'] = np.zeros((1, 0))
    if with_pen:
        control['traj_pen'] = [problem['rho_targ'].reshape(-1, 1)]
    with pytest.raises(ValueError, match='^trajectory cost terms are not available with stroboscopic steady states.$'):
        _call(problem, GrapeOutputs.FIDELITY)


def test_a_penalty_is_refused_with_a_phase_cycle():
    """Phase factors cancel in the overlap but not in the expectation value."""

    # Any non-empty phase cycle
    problem = _traj_problem('zeeman-liouv', 'rectangle', 'terminal', True)
    problem['spin_system']['control']['phase_cycle'] = np.array([[0.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match='^trajectory penalties are not available with phase cycles.$'):
        _traj_call(problem, 'real', GrapeOutputs.FIDELITY)


def test_an_average_fidelity_is_accepted_with_a_phase_cycle_and_the_cycle_is_read_only_behind_a_penalty():
    """Only the penalty reads control.phase_cycle, as the .m's pen_on&&... short-circuit does."""

    # A non-empty phase cycle with an average fidelity and no penalty
    problem = _traj_problem('zeeman-liouv', 'rectangle', 'average')
    problem['spin_system']['control']['phase_cycle'] = np.array([[0.0, 0.0, 0.0]])
    assert np.isfinite(_traj_call(problem, 'real', GrapeOutputs.GRADIENT)[1])

    # The field absent altogether is fine without a penalty
    del problem['spin_system']['control']['phase_cycle']
    assert np.isfinite(_traj_call(problem, 'real', GrapeOutputs.GRADIENT)[1])

    # And a KeyError with one, as MATLAB's unguarded read is an error
    problem['spin_system']['control']['traj_pen'] = [np.array([[0.4], [1.0]])]
    with pytest.raises(KeyError, match='phase_cycle'):
        _traj_call(problem, 'real', GrapeOutputs.GRADIENT)


@pytest.mark.parametrize('bad', ['final', 'Average', 1, None])
def test_an_unknown_fid_type_is_refused_by_the_grumble(bad):
    """grape_liouv.m's grumble checks the field's type and membership."""

    # Any value outside {'terminal', 'average'}
    problem = _traj_problem('zeeman-liouv', 'rectangle')
    problem['spin_system']['control']['fid_type'] = bad
    with pytest.raises(ValueError, match="^spin_system.control.fid_type must be 'terminal' or 'average'.$"):
        _traj_call(problem, 'real', GrapeOutputs.FIDELITY)


@pytest.mark.parametrize('field', ['fid_type', 'traj_pen', 'steady'])
def test_the_trajectory_fields_are_read_unconditionally(field):
    """grape_liouv.m reads all three without an isfield guard in grumble."""

    # Remove one field optimcon() always writes
    problem = _traj_problem('zeeman-liouv', 'rectangle')
    del problem['spin_system']['control'][field]
    with pytest.raises(KeyError, match=field):
        _traj_call(problem, 'real', GrapeOutputs.FIDELITY)


@pytest.mark.parametrize(
    'fid_type, with_pen',
    [('terminal', False), ('average', False), ('terminal', True)],
    ids=['terminal', 'average', 'traj_pen'],
)
def test_an_exactly_zero_objective_is_returned_in_every_mode(fid_type, with_pen):
    """There is no 'exactly zero' refusal: a zero value is valid for an auxiliary costate."""

    # No drift and no waveform keep a state orthogonal to the target
    problem = _traj_problem('zeeman-liouv', 'rectangle', fid_type)
    problem['drifts'] = [np.zeros((2, 2))]
    problem['waveform'] = np.zeros_like(problem['waveform'])
    problem['rho_init'] = np.array([1.0, 0.0])
    problem['rho_targ'] = np.array([0.0, 1.0])
    if with_pen:
        problem['spin_system']['control']['traj_pen'] = [np.array([[0.0], [1.0]])]

    # Every mode returns its zero; the terminal one keeps its live derivative
    _, fidelity, grad, _ = _traj_call(problem, 'real', GrapeOutputs.GRADIENT)
    assert fidelity == 0.0
    assert np.all(np.isfinite(grad))
    if fid_type == 'terminal' and not with_pen:
        assert np.any(grad != 0)


def _commutation_problem() -> dict:
    """One spin-half in zeeman-liouv with commutation superoperators, zero drift and zero waveform."""

    # The trajectory problem's control structure, with Liouville-space generators
    spin_ops = pauli(2)
    problem = _traj_problem('zeeman-liouv', 'rectangle')
    problem['drifts'] = [np.zeros((4, 4))]
    problem['controls'] = [hilb2liouv(spin_ops['x'], 'comm'), hilb2liouv(spin_ops['y'], 'comm')]
    problem['waveform'] = np.zeros_like(problem['waveform'])
    return problem


def test_a_constant_objective_returns_its_exact_zero_gradient():
    """vec(I) to vec(I) is stationary: value 2, gradient exactly zero, and no refusal.

    Commutation superoperators annihilate vec(I), so nothing moves the state. The
    fidelity cannot vanish here, so this isolates the deleted zero-gradient refusal.
    """

    # The unit operator, stretched column-major
    problem = _commutation_problem()
    problem['rho_init'] = np.eye(2).ravel(order='F')
    problem['rho_targ'] = np.eye(2).ravel(order='F')
    _, fidelity, grad, _ = _traj_call(problem, 'real', GrapeOutputs.GRADIENT)
    assert fidelity == 2.0
    assert np.array_equal(grad, np.zeros_like(grad))


def test_a_zero_target_returns_zero_value_and_gradient():
    """A zero impurity costate gives an exact zero value and gradient, and no refusal."""

    # The oracle's zero impurity, on the trajectory problem's generators
    problem = _traj_problem('zeeman-liouv', 'rectangle')
    problem['rho_targ'] = np.zeros(2)
    _, fidelity, grad, _ = _traj_call(problem, 'real', GrapeOutputs.GRADIENT)
    assert fidelity == 0.0
    assert np.array_equal(grad, np.zeros_like(grad))


# ---------------------------------------------------------------------------
# Keyhole Hessians are refused in grumble
# ---------------------------------------------------------------------------

_KEYHOLE_METHOD_MESSAGE = '^Liouville and wavefunction keyholes with Newton/Goodwin Hessians are not implemented.$'
_KEYHOLE_HESSIAN_MESSAGE = '^Liouville and wavefunction keyhole Hessians are not implemented.$'
_TRAJ_HESSIAN_MESSAGE = '^Hessians are not available with trajectory cost terms.$'


def _longitudinal_keyhole(vector):
    """A linear, idempotent keyhole on the one-spin sphten-liouv state: drop the T1+1 and T1-1 coherences.

    Keeping the unit and T10 components leaves the synthetic problem a nonzero
    fidelity (0.8126 against 0.8210 without the keyhole, measured), so the
    reachability test below runs a live objective rather than a trivially zero one.
    """

    # Zero the two coherence components
    return vector * np.array([1.0, 0.0, 1.0, 0.0])


def _keyhole_problem(formalism: str, fid_type: str = 'terminal') -> dict:
    """A state-vector problem with a keyhole on the second node and nowhere else."""

    # sphten-liouv comes from the synthetic one-proton problem, the other two from the trajectory problems
    if formalism == 'sphten-liouv':
        problem = _synthetic_problem(non_hermitian=False)
        problem['spin_system']['control']['fid_type'] = fid_type
        keyhole = _longitudinal_keyhole
    else:
        problem = _traj_problem(formalism, 'rectangle', fid_type)
        keyhole = _first_component_keyhole
    keyholes = [None] * problem['waveform'].shape[1]
    keyholes[1] = keyhole
    problem['spin_system']['control']['keyholes'] = keyholes
    return problem


_KEYHOLE_FORMALISMS = pytest.mark.parametrize('formalism', ['zeeman-liouv', 'sphten-liouv', 'zeeman-wavef'])
_OUTPUT_LEVELS = pytest.mark.parametrize(
    'n_outputs',
    [GrapeOutputs.FIDELITY, GrapeOutputs.GRADIENT, GrapeOutputs.HESSIAN],
    ids=['FIDELITY', 'GRADIENT', 'HESSIAN'],
)


@_KEYHOLE_FORMALISMS
@pytest.mark.parametrize('method', ['newton', 'goodwin'])
@_OUTPUT_LEVELS
def test_newton_and_goodwin_keyholes_are_refused_at_every_output_level(formalism, method, n_outputs):
    """The method refusal does not depend on nargout: a fidelity-only call is refused too."""

    # A keyhole on one node under an exact-Hessian method
    problem = _keyhole_problem(formalism)
    problem['spin_system']['control']['method'] = method
    with pytest.raises(ValueError, match=_KEYHOLE_METHOD_MESSAGE):
        _call(problem, n_outputs)


@_KEYHOLE_FORMALISMS
@pytest.mark.parametrize('method', ['lbfgs', 'rbfgs'])
def test_a_hessian_request_with_keyholes_is_refused_under_first_order_methods(formalism, method):
    """The second refusal: any HESSIAN request with a keyhole, whatever the method."""

    # A keyhole on one node under a first-order method, asking for the Hessian
    problem = _keyhole_problem(formalism)
    problem['spin_system']['control']['method'] = method
    with pytest.raises(ValueError, match=_KEYHOLE_HESSIAN_MESSAGE):
        _call(problem, GrapeOutputs.HESSIAN)


@_KEYHOLE_FORMALISMS
@pytest.mark.parametrize('method', ['lbfgs', 'rbfgs'])
def test_first_order_keyhole_gradients_still_run(formalism, method):
    """Reachability twin of the two refusals: first-order keyhole problems below HESSIAN are not refused."""

    # The same problems, asking only for the gradient
    problem = _keyhole_problem(formalism)
    problem['spin_system']['control']['method'] = method
    _, fidelity, grad, hess = _call(problem, GrapeOutputs.GRADIENT)
    assert np.isfinite(fidelity) and fidelity != 0.0
    assert np.all(np.isfinite(grad)) and np.any(grad != 0)
    assert hess is None


@pytest.mark.parametrize(
    'method, message',
    [('newton', _KEYHOLE_METHOD_MESSAGE), ('lbfgs', _KEYHOLE_HESSIAN_MESSAGE)],
    ids=['newton', 'lbfgs'],
)
def test_the_keyhole_refusals_precede_the_trajectory_refusals(method, message):
    """grape_liouv.m's grumble checks the keyholes before it pulls fid_type and traj_pen."""

    # A keyhole problem with a time-averaged fidelity, asking for the Hessian
    problem = _keyhole_problem('zeeman-liouv', 'average')
    problem['spin_system']['control']['method'] = method
    with pytest.raises(ValueError, match=message):
        _call(problem, GrapeOutputs.HESSIAN)


@pytest.mark.parametrize(
    'method, message',
    [('lbfgs', _KEYHOLE_HESSIAN_MESSAGE), ('newton', _KEYHOLE_METHOD_MESSAGE)],
    ids=['lbfgs', 'newton'],
)
def test_the_formalism_refusal_precedes_the_keyhole_refusals(method, message):
    """grape_liouv.m's grumble refuses a formalism without state vectors before either keyhole check."""

    # A keyhole problem relabelled with a Hilbert-space formalism, asking for the Hessian
    problem = _keyhole_problem('zeeman-liouv')
    problem['spin_system']['control']['method'] = method
    problem['spin_system']['bas']['formalism'] = 'zeeman-hilb'
    with pytest.raises(ValueError, match='^this function requires a state vector based formalism.$'):
        _call(problem, GrapeOutputs.HESSIAN)

    # Reachability: under its own formalism the same problem meets a keyhole refusal
    problem['spin_system']['bas']['formalism'] = 'zeeman-liouv'
    with pytest.raises(ValueError, match=message):
        _call(problem, GrapeOutputs.HESSIAN)


def test_the_trajectory_refusals_now_precede_the_state_checks():
    """97244723 moved the trajectory refusals into grumble, ahead of its rho_init check."""

    # A malformed initial state and a time-averaged fidelity, asking for the Hessian
    problem = _traj_problem('zeeman-liouv', 'rectangle', 'average')
    problem['rho_init'] = np.zeros((2, 1, 1))
    with pytest.raises(ValueError, match=_TRAJ_HESSIAN_MESSAGE):
        _traj_call(problem, 'real', GrapeOutputs.HESSIAN)

    # Reachability: without the trajectory term the state check answers
    problem['spin_system']['control']['fid_type'] = 'terminal'
    with pytest.raises(ValueError, match='^rho_init must be a column vector.$'):
        _traj_call(problem, 'real', GrapeOutputs.HESSIAN)


def test_the_phase_cycle_refusal_now_precedes_the_state_checks():
    """97244723 moved the phase-cycle refusal into grumble too, ahead of its rho_init check."""

    # A malformed initial state, a penalty and a non-empty phase cycle, asking only for the fidelity
    problem = _traj_problem('zeeman-liouv', 'rectangle', 'terminal', True)
    problem['spin_system']['control']['phase_cycle'] = np.array([[0.0, 0.0, 0.0]])
    problem['rho_init'] = np.zeros((2, 1, 1))
    with pytest.raises(ValueError, match='^trajectory penalties are not available with phase cycles.$'):
        _traj_call(problem, 'real', GrapeOutputs.FIDELITY)

    # Reachability: without the phase cycle the state check answers
    problem['spin_system']['control']['phase_cycle'] = np.zeros((1, 0))
    with pytest.raises(ValueError, match='^rho_init must be a column vector.$'):
        _traj_call(problem, 'real', GrapeOutputs.FIDELITY)


def test_the_steady_state_refusal_now_precedes_the_state_checks():
    """97244723 moved the steady-state refusal into grumble too, ahead of its rho_init check."""

    # A malformed initial state and a time-averaged fidelity with the switch on, asking only for the fidelity
    problem = _synthetic_problem(non_hermitian=False)
    control = problem['spin_system']['control']
    control['steady'] = True
    control['fid_type'] = 'average'
    control['phase_cycle'] = np.zeros((1, 0))
    problem['rho_init'] = np.zeros((2, 1, 1))
    with pytest.raises(ValueError, match='^trajectory cost terms are not available with stroboscopic steady states.$'):
        _call(problem, GrapeOutputs.FIDELITY)

    # Reachability: without the switch the state check answers
    control['steady'] = False
    with pytest.raises(ValueError, match='^rho_init must be a column vector.$'):
        _call(problem, GrapeOutputs.FIDELITY)


def test_a_trapezium_hessian_request_meets_the_trajectory_refusal_before_the_integrator_check():
    """The Python-only integrator check (DIV 8638a2b7e4e3057e37d28c) stays last in grumble.

    The trajectory refusals sit in the grumble before it, so the .m's own refusal
    is reported, as MATLAB reports it.
    """

    # A trapezium problem with a time-averaged fidelity, asking for the Hessian
    problem = _traj_problem('zeeman-liouv', 'trapezium', 'average')
    with pytest.raises(ValueError, match=_TRAJ_HESSIAN_MESSAGE):
        _traj_call(problem, 'real', GrapeOutputs.HESSIAN)

    # Reachability: without the trajectory term the integrator check answers
    problem = _traj_problem('zeeman-liouv', 'trapezium')
    with pytest.raises(ValueError, match="^Hessian calculation requires the 'rectangle' integrator.$"):
        _traj_call(problem, 'real', GrapeOutputs.HESSIAN)


@needs_a_pool
def test_the_penalty_costate_survives_a_worker(monkeypatch):
    """pen_on and pen_traj reach the gradient bodies through the pickled broadcast, not through ss_parfor."""

    # Both terms on, both integrators, the state-dependent wavefunction source
    for integrator in ('rectangle', 'trapezium'):
        problem = _traj_problem('zeeman-wavef', integrator, 'average', True)

        # Serial and parallel paths must agree bit for bit
        monkeypatch.setenv('SPINTROPY_SERIAL', '1')
        _, fid_serial, grad_serial, _ = _traj_call(problem, 'square', GrapeOutputs.GRADIENT)
        monkeypatch.setenv('SPINTROPY_SERIAL', '0')
        _, fid_parallel, grad_parallel, _ = _traj_call(problem, 'square', GrapeOutputs.GRADIENT)
        assert fid_serial == fid_parallel
        assert np.array_equal(grad_serial, grad_parallel)


# ---------------------------------------------------------------------------
# grape_liouv.m's freeze mask, folded
# ---------------------------------------------------------------------------

# Two frozen rectangle coordinates whose column-major and row-major positions differ
_FREEZE = np.zeros((2, _TRAJ_NSTEPS), dtype=bool)
_FREEZE[1, 0] = True
_FREEZE[0, 2] = True


def _frozen_traj_problem(formalism: str, integrator: str, freeze, **kwargs) -> dict:
    """`_traj_problem` with `control['freeze']` set, or deleted when `freeze` is the string 'absent'."""

    problem = _traj_problem(formalism, integrator, **kwargs)
    if isinstance(freeze, str):
        problem['spin_system']['control'].pop('freeze', None)
    else:
        problem['spin_system']['control']['freeze'] = freeze
    return problem


@pytest.mark.parametrize('formalism', ['zeeman-liouv', 'zeeman-wavef'])
@pytest.mark.parametrize('fidelity_type', ['real', 'imag', 'square'])
@pytest.mark.parametrize('with_pen', [False, True], ids=['plain', 'traj_pen'])
def test_a_frozen_rectangle_coordinate_is_skipped_and_nothing_else_moves(formalism, fidelity_type, with_pen):
    """`if ~frozen(k,n)` ... `else grad_col(k)=0`: the frozen entries are zero, every other entry is bitwise the same.

    The penalty gradient of a frozen entry stays at its preallocated zero, so the
    subtraction `grad=grad-pen_grad` leaves the frozen entries at zero too.
    """

    free = _frozen_traj_problem(formalism, 'rectangle', 'absent', with_pen=with_pen)
    masked = _frozen_traj_problem(formalism, 'rectangle', _FREEZE.copy(), with_pen=with_pen)
    _, fid_free, grad_free, _ = _traj_call(free, fidelity_type, GrapeOutputs.GRADIENT)
    _, fid, grad, _ = _traj_call(masked, fidelity_type, GrapeOutputs.GRADIENT)
    assert np.all(grad_free[_FREEZE] != 0.0)
    assert np.all(grad[_FREEZE] == 0.0)
    assert fid == fid_free
    assert np.array_equal(grad[~_FREEZE], grad_free[~_FREEZE])


@pytest.mark.parametrize('method', ['newton', 'goodwin'])
@pytest.mark.parametrize('fidelity_type', ['real', 'square'])
def test_the_hessian_decouples_frozen_directions_with_a_block_of_ones(method, fidelity_type):
    """`hess(frozen(:),:)=0; hess(:,frozen(:))=0; hess(frozen(:),frozen(:))=1;` after the fidelity product rule.

    The frozen-by-frozen block is ALL ones, off-diagonal included, and the free
    block is bitwise the unmasked one.
    """

    free = _frozen_traj_problem('zeeman-liouv', 'rectangle', 'absent')
    masked = _frozen_traj_problem('zeeman-liouv', 'rectangle', _FREEZE.copy())
    free['spin_system']['control']['method'] = method
    masked['spin_system']['control']['method'] = method
    _, _, _, hess_free = _traj_call(free, fidelity_type, GrapeOutputs.HESSIAN)
    _, _, grad, hess = _traj_call(masked, fidelity_type, GrapeOutputs.HESSIAN)
    f = _FREEZE.ravel(order='F')
    assert np.all(hess_free[f, :] != 0.0)
    assert np.all(grad[_FREEZE] == 0.0)
    assert np.all(hess[np.ix_(f, f)] == 1.0)
    assert np.all(hess[np.ix_(f, ~f)] == 0.0) and np.all(hess[np.ix_(~f, f)] == 0.0)
    assert np.array_equal(hess[np.ix_(~f, ~f)], hess_free[np.ix_(~f, ~f)])


@pytest.mark.parametrize('dtype', [int, float], ids=['int', 'float'])
def test_a_numeric_mask_reads_as_the_bool_mask(dtype):
    """`frozen` is cast to `bool` on reading: a 0/1 mask of numbers skips and decouples what the `bool` mask does.

    Uncast, an integer mask makes `hess[frozen.ravel(order='F'), :]` an integer
    index that hits rows 0 and 1, silently, and a float mask raises `IndexError`.
    """

    reference = _frozen_traj_problem('zeeman-liouv', 'rectangle', _FREEZE.copy())
    numeric = _frozen_traj_problem('zeeman-liouv', 'rectangle', _FREEZE.astype(dtype))
    reference['spin_system']['control']['method'] = 'newton'
    numeric['spin_system']['control']['method'] = 'newton'
    _, fid_ref, grad_ref, hess_ref = _traj_call(reference, 'real', GrapeOutputs.HESSIAN)
    _, fid, grad, hess = _traj_call(numeric, 'real', GrapeOutputs.HESSIAN)
    f = _FREEZE.ravel(order='F')
    assert np.all(grad[_FREEZE] == 0.0)
    assert np.all(hess[np.ix_(f, f)] == 1.0)
    assert np.all(hess[np.ix_(f, ~f)] == 0.0) and np.all(hess[np.ix_(~f, f)] == 0.0)
    assert fid == fid_ref
    assert np.array_equal(grad, grad_ref) and np.array_equal(hess, hess_ref)


def test_the_trapezium_ignores_the_freeze_mask():
    """The trapezium gradient loop of grape_liouv.m has no freeze check."""

    freeze = np.zeros((2, _TRAJ_NSTEPS + 1), dtype=bool)
    freeze[1, 0] = True
    freeze[0, 3] = True
    free = _frozen_traj_problem('zeeman-liouv', 'trapezium', 'absent')
    masked = _frozen_traj_problem('zeeman-liouv', 'trapezium', freeze)
    _, _, grad_free, _ = _traj_call(free, 'real', GrapeOutputs.GRADIENT)
    _, _, grad, _ = _traj_call(masked, 'real', GrapeOutputs.GRADIENT)
    assert np.all(grad[freeze] != 0.0)
    assert np.array_equal(grad, grad_free)


@pytest.mark.parametrize('spelling', ['none', 'empty', 'all-false'])
@pytest.mark.parametrize('n_outputs', [GrapeOutputs.GRADIENT, GrapeOutputs.HESSIAN])
def test_an_empty_or_all_false_mask_changes_nothing(spelling, n_outputs):
    """`isempty(...freeze)` gives `frozen=false(size(waveform))`; grape_liouv reads a missing key the same way."""

    freeze = {'none': None, 'empty': np.array([], dtype=bool), 'all-false': np.zeros((2, _TRAJ_NSTEPS), dtype=bool)}
    free = _frozen_traj_problem('zeeman-liouv', 'rectangle', 'absent')
    masked = _frozen_traj_problem('zeeman-liouv', 'rectangle', freeze[spelling])
    free['spin_system']['control']['method'] = 'newton'
    masked['spin_system']['control']['method'] = 'newton'
    _, fid_free, grad_free, hess_free = _traj_call(free, 'square', n_outputs)
    _, fid, grad, hess = _traj_call(masked, 'square', n_outputs)
    assert fid == fid_free and np.array_equal(grad, grad_free)
    assert (hess is None and hess_free is None) or np.array_equal(hess, hess_free)


def test_the_freeze_mask_reaches_a_worker_through_the_broadcast_tuple():
    """`frozen` is the last broadcast entry: it survives pickling and zeroes exactly its channel."""

    frozen = np.zeros((2, 8), dtype=bool)
    frozen[1, 0] = True
    broadcast = _rect_broadcast(frozen)
    direct, _ = _grape_liouv_rect_grad_algorithm(0, *broadcast)
    through_pickle, _ = _grape_liouv_rect_grad_algorithm(0, *pickle.loads(pickle.dumps(broadcast)))
    unmasked, _ = _grape_liouv_rect_grad_algorithm(0, *_rect_broadcast())
    assert direct[1] == 0.0 and unmasked[1] != 0.0
    assert direct[0] == unmasked[0]
    assert np.array_equal(direct, through_pickle)


# Stroboscopic steady state. A hand-built four-state sphten-liouv problem: the
# unit state is element 0, the drift's first row is zero and its first column
# thermalises, and every other state decays at 0.1 per unit time whatever the
# Hermitian controls do, so the period propagator has exactly one unit eigenvalue.
_STEADY_DRIFT = np.diag([0, 0.3 - 0.1j, -0.3 - 0.1j, 0.2 - 0.1j])
_STEADY_DRIFT[3, 0] = -0.02j
_STEADY_CONTROLS = [
    np.array([[0, 0, 0, 0], [0, 0, 0.5, 0.3], [0, 0.5, 0, 0.4], [0, 0.3, 0.4, 0]], dtype=complex),
    np.array([[0, 0, 0, 0], [0, 0, -0.4j, 0.2j], [0, 0.4j, 0, -0.3j], [0, -0.2j, 0.3j, 0]]),
]
_STEADY_RHO_TARG = np.array([0, 0.2, 1.0 - 0.3j, 0.6])
_STEADY_PULSE_DT = np.array([0.4, 0.7, 0.5, 0.9, 0.6, 2.0])
_STEADY_WAVE = np.array([[1.2, -0.7, 2.1, 0.4, -1.5, 0.9], [0.3, 1.8, -0.6, -1.1, 0.5, 1.4]])

# The long-delay problem appends a frozen 1e5 drift-only slice, whose |L*dt| is
# past step()'s refusal threshold for state vectors
_LONG_DELAY = 1e5

# MATLAB R2025b, Spinach at b4d1b550, the same hand-built problems through
# grape_liouv.m with return_traj on, printed to 17 significant figures. Per
# fidelity type: the fidelity, the gradient in column-major order, then the
# first and the last forward trajectory column.
# fmt: off
_STEADY_MATLAB = {
    'real': (
        0.019001345030043238,
        [-0.0042861645476856168, -0.0011410765816503921, -0.0062346707377802383, -0.00097566992073483318,
         -0.0039053525831399668, -0.00069803972305597308, -0.0033983887237084677, -0.0010652959062740714,
         0.0019582931036226147, 0.00013559680859157779, 0.016475712684309637, 0.0083323533491677405],
    ),
    'imag': (
        0.058383687396270902,
        [-0.00022600182750356305, -0.0018472515877733437, -0.0014237511487417555, -0.003319623624980738,
         -0.0019858576820502797, -0.0029385510442441554, -0.0090631696631814761, -0.0088331718549778428,
         -0.00646868444705499, -0.0053835166952776485, -0.0032377011676513394, -0.022120208140037165],
    ),
    'square': (
        0.0037697060669362307,
        [-0.00018927542294813515, -0.00025906269815293077, -0.00040318194367099358, -0.00042470181758693705,
         -0.00038029729203703955, -0.00036965427837519716, -0.001187430442239892, -0.0010719103987455419,
         -0.00068091089538018098, -0.00062346606816934868, 0.00024806353695146037, -0.0022662667925772086],
    ),
}
_STEADY_MATLAB_START = (
    np.array([1, -0.0096037087922415838, 0.03612731457765575, -0.016990523116153559])
    + 1j * np.array([0, -0.0073574939321547246, 0.016703046398256458, 0.053856575685251901])
)
_STEADY_MATLAB_END = (
    np.array([1, -0.0096037087922330507, 0.036127314577658484, -0.016990523116154795])
    + 1j * np.array([0, -0.0073574939321532822, 0.016703046398252524, 0.053856575685252484])
)
_LONG_MATLAB_FIDELITY = -0.024000000000000004
_LONG_MATLAB_START = np.array([1, 0, 0, -0.040000000000000001 + 0.080000000000000002j])
# fmt: on

# grape_liouv agrees with these values to at most 1.9e-14, relative to each
# field's largest entry
# KEEP: 76c292e1fcffb6484d1c80
_STEADY_MATLAB_RTOL = 1e-11

# MATLAB gives all fourteen entries of the real long-delay gradient as exact zeros, and grape_liouv gives
# exact zeros for all three fidelity types. The bound sits over thirteen orders of magnitude below 1.6e-2,
# the largest real-gradient entry without the delay: a rounding residue passes, a gradient on that scale fails.
# KEEP: 91e40e9c837aaac51f92f2
_LONG_MATLAB_GRAD_ATOL = 1e-15

# step()'s refusal of a state-vector step whose |L*dt| needs over 1e4 substeps
_STEP_GUARD_MESSAGE = r'^either dt is too long, or L is too big: \|L\*dt\|>1e4, check both.$'


def _steady_problem(long_delay: bool = False) -> dict:
    """The hand-built steady-state problem, as optimcon would leave it."""

    # Timing grid, waveform and freeze mask, with the frozen long delay on request
    pulse_dt = _STEADY_PULSE_DT.copy()
    waveform = _STEADY_WAVE.copy()
    freeze = np.zeros((0, 0), dtype=bool)
    if long_delay:
        pulse_dt = np.append(pulse_dt, _LONG_DELAY)
        waveform = np.hstack([waveform, np.zeros((2, 1))])
        freeze = np.hstack([np.zeros((2, 6), dtype=bool), np.ones((2, 1), dtype=bool)])

    # The control structure, with the switch on
    control = {
        'pulse_dt': pulse_dt,
        'pulse_ntpts': pulse_dt.size,
        'integrator': 'rectangle',
        'dead_time': 0,
        'prefix': None,
        'suffix': None,
        'keyholes': [None] * pulse_dt.size,
        'method': 'lbfgs',
        'plotting': [],
        'freeze': freeze,
        'steady': True,
        'phase_cycle': np.zeros((1, 0)),
        'fid_type': 'terminal',
        'traj_pen': [],
        'return_traj': True,
    }

    # The minimal spin system the engine and steady() read
    spin_system = {
        'sys': {'output': 'hush', 'enable': [], 'disable': []},
        'tols': {'liouv_zero': 1e-14, 'small_matrix': 64, 'dense_matrix': 0.5, 'prop_chop': 1e-14, 'stst_tol': 1e-10},
        'bas': {'formalism': 'sphten-liouv'},
        'control': control,
    }

    # Hand the whole problem back to the caller
    return {
        'spin_system': spin_system,
        'drifts': [_STEADY_DRIFT.copy()],
        'controls': [ctrl.copy() for ctrl in _STEADY_CONTROLS],
        'waveform': waveform,
        'rho_init': np.array([1.0, 0.0, 0.0, 0.0]),
        'rho_targ': _STEADY_RHO_TARG.copy(),
    }


def _steady_call(problem: dict, fidelity_type: str, n_outputs: GrapeOutputs, waveform: np.ndarray | None = None):
    """Invoke grape_liouv on a steady-state problem with a chosen fidelity type."""

    # Positional argument order of grape_liouv
    return grape_liouv(
        problem['spin_system'],
        problem['drifts'],
        problem['controls'],
        problem['waveform'] if waveform is None else waveform,
        problem['rho_init'],
        problem['rho_targ'],
        fidelity_type,
        n_outputs,
    )


def _period_propagator(problem: dict, waveform: np.ndarray | None = None) -> np.ndarray:
    """The product of slice propagators, built with scipy's expm and nothing from spintropy."""

    # Later slices act from the left
    waveform = problem['waveform'] if waveform is None else waveform
    period = np.eye(_STEADY_DRIFT.shape[0], dtype=complex)
    for n, slice_dt in enumerate(problem['spin_system']['control']['pulse_dt']):
        generator = problem['drifts'][0] + sum(waveform[k, n] * problem['controls'][k] for k in range(2))
        period = expm(-1j * slice_dt * generator) @ period
    return period


def _independent_steady_state(period: np.ndarray) -> np.ndarray:
    """The unit eigenvector of the period propagator, scaled so that its unit-state element is one."""

    # The eigenvalue nearest one belongs to the steady state
    eigvals, eigvecs = np.linalg.eig(period)
    unit = np.argmin(np.abs(eigvals - 1))
    return eigvecs[:, unit] / eigvecs[0, unit]


def test_the_steady_orbit_starts_at_a_fixed_point_of_the_period_propagator():
    """The forward trajectory starts at the steady state and returns to it after one period."""

    # The engine's orbit
    problem = _steady_problem()
    traj_data, _, _, _ = _steady_call(problem, 'real', GrapeOutputs.FIDELITY)
    orbit = traj_data['forward']

    # The period propagator and its fixed point, from scipy alone
    period = _period_propagator(problem)
    fixed_point = _independent_steady_state(period)

    # The start is the fixed point, its unit state is pinned, and the orbit closes
    assert orbit[0, 0] == 1
    np.testing.assert_allclose(period @ orbit[:, 0], orbit[:, 0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(orbit[:, 0], fixed_point, rtol=0, atol=1e-12)
    np.testing.assert_allclose(orbit[:, -1], orbit[:, 0], rtol=0, atol=1e-12)

    # And the initial condition really is ignored: it is not a fixed point itself
    assert np.linalg.norm(period @ problem['rho_init'] - problem['rho_init']) > 1e-3


@pytest.mark.parametrize('fidelity_type', ['real', 'imag', 'square'])
def test_the_steady_fidelity_is_the_overlap_with_the_steady_state(fidelity_type):
    """The orbit closes, so the terminal overlap is the overlap with the start of the orbit."""

    # The engine's fidelity, against the overlap with the independent fixed point
    problem = _steady_problem()
    _, fidelity, _, _ = _steady_call(problem, fidelity_type, GrapeOutputs.FIDELITY)
    overlap = problem['rho_targ'].conj() @ _independent_steady_state(_period_propagator(problem))
    expected = {'real': overlap.real, 'imag': overlap.imag, 'square': abs(overlap) ** 2}[fidelity_type]
    np.testing.assert_allclose(fidelity, expected, rtol=1e-11, atol=0)


def test_rho_init_is_ignored_under_a_steady_state():
    """Two different initial states give the same answer, bit for bit."""

    # The same problem from two different starts
    problem = _steady_problem()
    first = _steady_call(problem, 'real', GrapeOutputs.GRADIENT)
    problem['rho_init'] = np.array([1.0, 0.5, -0.2j, 0.3])
    second = _steady_call(problem, 'real', GrapeOutputs.GRADIENT)
    assert first[1] == second[1]
    assert np.array_equal(first[2], second[2])
    assert np.array_equal(first[0]['forward'], second[0]['forward'])


@pytest.mark.parametrize('fidelity_type', ['real', 'imag', 'square'])
def test_the_steady_gradient_is_the_derivative_of_the_steady_fidelity(fidelity_type):
    """Centred differences of the fidelity: the steady state moves with the waveform; the dressed costate sees it."""

    # Analytical gradient
    problem = _steady_problem()
    _, _, grad, _ = _steady_call(problem, fidelity_type, GrapeOutputs.GRADIENT)

    # Centred differences of the engine's own fidelity
    numerical = np.zeros(problem['waveform'].shape)
    for index in np.ndindex(*problem['waveform'].shape):
        plus = problem['waveform'].copy()
        minus = problem['waveform'].copy()
        plus[index] += _TRAJ_FD_STEP
        minus[index] -= _TRAJ_FD_STEP
        f_plus = _steady_call(problem, fidelity_type, GrapeOutputs.FIDELITY, plus)[1]
        f_minus = _steady_call(problem, fidelity_type, GrapeOutputs.FIDELITY, minus)[1]
        numerical[index] = (f_plus - f_minus) / (2 * _TRAJ_FD_STEP)

    # The scale is the largest entry, so a near-zero entry cannot inflate the measure
    np.testing.assert_allclose(grad, numerical, rtol=0, atol=_TRAJ_FD_RTOL * np.max(np.abs(numerical)))


@pytest.mark.parametrize('fidelity_type', ['real', 'imag', 'square'])
def test_the_steady_state_matches_matlab(fidelity_type):
    """grape_liouv.m on the same problem: fidelity, gradient, and both ends of the orbit."""

    # The engine's answer
    problem = _steady_problem()
    traj_data, fidelity, grad, _ = _steady_call(problem, fidelity_type, GrapeOutputs.GRADIENT)
    matlab_fidelity, matlab_grad = _STEADY_MATLAB[fidelity_type]
    matlab_grad = np.array(matlab_grad).reshape(2, 6, order='F')

    # Agreement relative to the largest entry of each field
    np.testing.assert_allclose(fidelity, matlab_fidelity, rtol=_STEADY_MATLAB_RTOL, atol=0)
    np.testing.assert_allclose(grad, matlab_grad, rtol=0, atol=_STEADY_MATLAB_RTOL * np.max(np.abs(matlab_grad)))
    np.testing.assert_allclose(traj_data['forward'][:, 0], _STEADY_MATLAB_START, rtol=0, atol=_STEADY_MATLAB_RTOL)
    np.testing.assert_allclose(traj_data['forward'][:, -1], _STEADY_MATLAB_END, rtol=0, atol=_STEADY_MATLAB_RTOL)


def test_a_frozen_long_delay_runs_under_a_steady_state():
    """A frozen delay whose |L*dt| step() refuses takes the propagator arm, as in grape_liouv.m."""

    # The steady orbit runs, and agrees with MATLAB, whose gradient is all zeros
    problem = _steady_problem(long_delay=True)
    traj_data, fidelity, grad, _ = _steady_call(problem, 'real', GrapeOutputs.GRADIENT)
    np.testing.assert_allclose(fidelity, _LONG_MATLAB_FIDELITY, rtol=_STEADY_MATLAB_RTOL, atol=0)
    np.testing.assert_allclose(traj_data['forward'][:, 0], _LONG_MATLAB_START, rtol=0, atol=_STEADY_MATLAB_RTOL)
    assert grad.shape == (2, _STEADY_PULSE_DT.size + 1)
    np.testing.assert_allclose(grad, np.zeros(grad.shape), rtol=0, atol=_LONG_MATLAB_GRAD_ATOL)

    # The frozen delay's column is exactly zero
    assert not np.any(grad[:, -1])

    # Reachability: the plain propagation of the same problem meets step()'s refusal
    problem['spin_system']['control']['steady'] = False
    with pytest.raises(ValueError, match=_STEP_GUARD_MESSAGE):
        _steady_call(problem, 'real', GrapeOutputs.FIDELITY)


@pytest.mark.parametrize('path', ['batched', 'per_step'])
@pytest.mark.parametrize('steady', [True, False], ids=['steady', 'plain'])
def test_the_trajectories_take_the_propagator_arm_and_never_step(monkeypatch, steady, path):
    """Under a steady state every forward and backward slice is a P{n} product, and step() runs only in the gradient.

    In the gradient it runs only on the per-step path, forced here by closing
    the batch's dimension gate: the batch propagates the auxiliary vectors
    itself, so with it step() is never called on the 8 x 8 auxiliary matrices.
    """

    # The modules whose functions the engine resolves at call time
    import spintropy.kernel.propagator as propagator_module
    import spintropy.kernel.step as step_module

    # The per-step path, where requested, by a gate that no dimension passes
    if path == 'per_step':
        monkeypatch.setattr(grape_liouv_module, '_BATCH_MAX_DIM', 0)

    # Record the dimension of every generator step() and propagator() receive
    stepped = []
    propagated = []
    real_step = step_module.step
    real_propagator = propagator_module.propagator

    def spy_step(spin_system, generator, rho, time_step):
        # Note the generator's dimension, then step as usual
        stepped.append(generator.shape[0])
        return real_step(spin_system, generator, rho, time_step)

    def spy_propagator(spin_system, generator, time_step):
        # Note the generator's dimension, then exponentiate as usual
        propagated.append(generator.shape[0])
        return real_propagator(spin_system, generator, time_step)

    monkeypatch.setattr(step_module, 'step', spy_step)
    monkeypatch.setattr(propagator_module, 'propagator', spy_propagator)

    # One gradient evaluation
    problem = _steady_problem()
    problem['spin_system']['control']['steady'] = steady
    _steady_call(problem, 'real', GrapeOutputs.GRADIENT)
    nsteps = _STEADY_PULSE_DT.size

    # Trajectory steps have the state dimension, gradient steps twice that, and only the per-step path makes those
    trajectory_steps = stepped.count(4)
    gradient_steps = stepped.count(8)
    assert gradient_steps == (2 * nsteps if path == 'per_step' else 0)
    if steady:
        assert trajectory_steps == 0 and propagated == [4] * nsteps
    else:
        assert trajectory_steps == 2 * nsteps and propagated == []


@pytest.mark.parametrize(
    'field, value, message',
    [
        ('method', 'newton', 'Newton-Raphson unavailable for stroboscopic steady states.'),
        ('method', 'goodwin', 'Newton-Raphson unavailable for stroboscopic steady states.'),
        ('integrator', 'trapezium', 'only rectangle integrator supported for stroboscopic steady states.'),
        ('dead_time', 1e-3, 'dead times are inapplicable to stroboscopic steady states.'),
        (
            'prefix',
            lambda spin_system, drift, rho: rho,
            'prefixes and suffixes are inapplicable to stroboscopic steady states.',
        ),
        (
            'suffix',
            lambda spin_system, drift, rho: rho,
            'prefixes and suffixes are inapplicable to stroboscopic steady states.',
        ),
        ('formalism', 'zeeman-liouv', 'sphten-liouv formalism is required for stroboscopic steady states.'),
    ],
    ids=['newton', 'goodwin', 'trapezium', 'dead_time', 'prefix', 'suffix', 'zeeman-liouv'],
)
def test_the_steady_state_grumble_refuses_what_the_steady_state_cannot_do(field, value, message):
    """grape_liouv.m's isfield-guarded steady-state block, message for message (checked against MATLAB)."""

    # The offending setting with the switch on
    problem = _steady_problem()
    if field == 'formalism':
        problem['spin_system']['bas']['formalism'] = value
    else:
        problem['spin_system']['control'][field] = value
    with pytest.raises(ValueError, match='^' + re.escape(message) + '$'):
        _steady_call(problem, 'real', GrapeOutputs.FIDELITY)

    # Reachability: without the switch the same setting is no steady-state matter
    problem['spin_system']['control']['steady'] = False
    try:
        _steady_call(problem, 'real', GrapeOutputs.FIDELITY)
    except ValueError as error:
        assert 'stroboscopic' not in str(error)


def test_the_steady_state_block_precedes_the_state_checks():
    """In grape_liouv.m's grumble the block sits before the rho_init check."""

    # A malformed initial state and a Newton method with the switch on
    problem = _steady_problem()
    problem['spin_system']['control']['method'] = 'newton'
    problem['rho_init'] = np.zeros((4, 1, 1))
    with pytest.raises(ValueError, match='^Newton-Raphson unavailable for stroboscopic steady states.$'):
        _steady_call(problem, 'real', GrapeOutputs.FIDELITY)

    # Reachability: without the switch the state check answers
    problem['spin_system']['control']['steady'] = False
    with pytest.raises(ValueError, match='^rho_init must be a column vector.$'):
        _steady_call(problem, 'real', GrapeOutputs.FIDELITY)


def test_a_target_with_a_unit_state_component_is_refused():
    """The steady-state fidelity is defined only for a traceless target."""

    # A target with a nonzero first element
    problem = _steady_problem()
    problem['rho_targ'][0] = 0.1
    with pytest.raises(ValueError, match='^target state must have a zero trace.$'):
        _steady_call(problem, 'real', GrapeOutputs.FIDELITY)

    # Reachability: without the switch the same target is accepted
    problem['spin_system']['control']['steady'] = False
    assert np.isfinite(_steady_call(problem, 'real', GrapeOutputs.FIDELITY)[1])


@pytest.mark.parametrize('bad', ['abs', 'Real', 1, None])
def test_an_unknown_fidelity_type_is_refused_by_the_grumble(bad):
    """grape_liouv.m's grumble checks fidelity_type before fid_type, so a bad pair names fidelity_type."""

    # Any value outside {'real', 'imag', 'square'}, with a bad fid_type too
    problem = _steady_problem()
    problem['spin_system']['control']['steady'] = False
    problem['spin_system']['control']['fid_type'] = 'final'
    with pytest.raises(ValueError, match="^fidelity_type must be 'real', 'imag', or 'square'.$"):
        _steady_call(problem, bad, GrapeOutputs.FIDELITY)


def test_a_sparse_period_propagator_takes_the_sparse_solve_and_gives_the_same_answer(monkeypatch):
    """clean_up() keeps a big and sparse enough period propagator sparse; the dressing then uses spsolve."""

    # The module whose spsolve the engine resolves at call time
    import scipy.sparse.linalg as sparse_linalg

    # Count the sparse solves the dressing makes
    solves = []
    real_spsolve = sparse_linalg.spsolve

    def spy_spsolve(matrix, rhs):
        # Note the storage of the matrix, then solve as usual
        solves.append(sps.issparse(matrix))
        return real_spsolve(matrix, rhs)

    monkeypatch.setattr(sparse_linalg, 'spsolve', spy_spsolve)

    # The dense answer, with the default tolerances
    dense_problem = _steady_problem()
    dense_traj, dense_fidelity, dense_grad, _ = _steady_call(dense_problem, 'real', GrapeOutputs.GRADIENT)
    assert solves == []

    # Tolerances under which clean_up() keeps a four-by-four product sparse
    sparse_problem = _steady_problem()
    sparse_problem['spin_system']['tols']['small_matrix'] = 2
    sparse_problem['spin_system']['tols']['dense_matrix'] = 0.99
    sparse_traj, sparse_fidelity, sparse_grad, _ = _steady_call(sparse_problem, 'real', GrapeOutputs.GRADIENT)
    assert solves == [True]

    # The same orbit, fidelity and gradient, to the propagators' own accuracy
    np.testing.assert_allclose(sparse_traj['forward'], dense_traj['forward'], rtol=0, atol=1e-12)
    np.testing.assert_allclose(sparse_fidelity, dense_fidelity, rtol=1e-10, atol=0)
    np.testing.assert_allclose(sparse_grad, dense_grad, rtol=0, atol=1e-10 * np.max(np.abs(dense_grad)))


def test_an_exactly_singular_dense_dressing_raises_the_dressing_failure():
    """A non-unit state that nothing moves gives Q an exactly zero row; the error is grape_liouv.m's, not numpy's."""

    # Decouple the last state: zero its drift row and column, thermalise into element 1 instead
    problem = _steady_problem()
    drift = np.diag([0, 0.3 - 0.1j, -0.3 - 0.1j, 0])
    drift[1, 0] = -0.02j
    problem['drifts'] = [drift]
    for ctrl in problem['controls']:
        ctrl[3, :] = 0
        ctrl[:, 3] = 0

    # Every generator leaves the last state alone, so the period propagator keeps
    # it exactly and Q=(I-P_tot)' loses its last row and column
    for generator in [drift, *problem['controls']]:
        assert not np.any(generator[3, :]) and not np.any(generator[:, 3])

    # The dense solve meets an exactly singular matrix, and the .m's error comes out
    with pytest.raises(ValueError, match=r'^destination state dressing failed\.$') as excinfo:
        _steady_call(problem, 'real', GrapeOutputs.FIDELITY)
    assert type(excinfo.value) is ValueError


# Steady-state identities that read neither grape_liouv nor MATLAB. The slice
# propagators come from scipy's expm, their derivatives along each control from
# expm_frechet, and the orbit's start is the fixed point of their product with
# its unit-state element pinned to one, found by one linear solve rather than by
# an eigendecomposition or a Newton iteration. On the problem of _steady_problem()
# this reference agrees with the MATLAB values in _STEADY_MATLAB to 1.7e-13 of the
# largest gradient entry and to 3.3e-14 relative in the fidelity, and grape_liouv
# agrees with it to 1.8e-13 and 4.4e-14, so the tolerance below leaves a factor of
# about 500.
# KEEP: 9355c2dae7f8fdf25619c4
_FRECHET_RTOL = 1e-10

# The frozen long delay sits between the third and the fourth control slice
_MID_DELAY_SLICE = 3

# The drift's own equilibrium, by hand. The unit state is pinned to one; rows
# one and two of the drift are diagonal with nonzero entries, so those elements
# vanish; the last row reads -0.02j + (0.2 - 0.1j) * x = 0, so x = -0.04 + 0.08j.
# The drift is lower triangular and every other eigenvalue of -1j * drift has
# real part -0.1, so a 1e5 delay takes any state whose unit-state element is one
# to this state, to within a small multiple of exp(-1e4).
_DRIFT_EQUILIBRIUM = np.array([1, 0, 0, -0.04 + 0.08j])


def _mid_delay_problem() -> dict:
    """The steady-state problem with the frozen long delay inserted in mid-period."""

    # Three control slices, the drift-only delay, then the other three
    problem = _steady_problem()
    control = problem['spin_system']['control']
    control['pulse_dt'] = np.concatenate(
        [_STEADY_PULSE_DT[:_MID_DELAY_SLICE], [_LONG_DELAY], _STEADY_PULSE_DT[_MID_DELAY_SLICE:]]
    )
    control['pulse_ntpts'] = control['pulse_dt'].size
    control['keyholes'] = [None] * control['pulse_dt'].size
    problem['waveform'] = np.hstack(
        [_STEADY_WAVE[:, :_MID_DELAY_SLICE], np.zeros((2, 1)), _STEADY_WAVE[:, _MID_DELAY_SLICE:]]
    )

    # Only the delay is frozen
    control['freeze'] = np.zeros(problem['waveform'].shape, dtype=bool)
    control['freeze'][:, _MID_DELAY_SLICE] = True
    return problem


def _slice_propagators_and_derivatives(problem: dict, skipped_slices: tuple = ()) -> tuple[list, list]:
    """Slice propagators from scipy's expm, and their derivatives along every control from expm_frechet."""

    # One generator per slice, as the rectangle integrator builds it
    slice_props = []
    slice_derivs: list = []
    for n, slice_dt in enumerate(problem['spin_system']['control']['pulse_dt']):
        generator = problem['drifts'][0] + sum(
            problem['waveform'][k, n] * control_op for k, control_op in enumerate(problem['controls'])
        )
        slice_props.append(expm(-1j * slice_dt * generator))

        # Derivatives along each control, except where the caller has none to take
        if n in skipped_slices:
            slice_derivs.append(None)
        else:
            slice_derivs.append(
                [
                    expm_frechet(-1j * slice_dt * generator, -1j * slice_dt * control_op, compute_expm=False)
                    for control_op in problem['controls']
                ]
            )
    return slice_props, slice_derivs


def _pinned_fixed_point_reference(slice_props: list, slice_derivs: list, rho_targ: np.ndarray) -> tuple:
    """The period's fixed point with its unit-state element pinned to one, the target's overlap with it, and
    the derivative of that overlap along every control of every slice that has derivatives."""

    # The period propagator: later slices act from the left
    dim = rho_targ.size
    period = np.eye(dim, dtype=complex)
    for slice_prop in slice_props:
        period = slice_prop @ period

    # With its first element pinned to one, rho = period @ rho is a linear system in the other elements
    restricted = np.eye(dim - 1) - period[1:, 1:]
    fixed_point = np.concatenate([[1], np.linalg.solve(restricted, period[1:, 0])])
    overlap = rho_targ.conj() @ fixed_point

    # Differentiating rho = period @ rho with the pin held gives the same system, sourced by d(period) @ rho
    nctrls = len(next(derivs for derivs in slice_derivs if derivs is not None))
    d_overlap = np.zeros((nctrls, len(slice_props)), dtype=complex)
    for n, derivs in enumerate(slice_derivs):
        if derivs is None:
            continue

        # The propagators before and after this slice
        before = np.eye(dim, dtype=complex)
        for slice_prop in slice_props[:n]:
            before = slice_prop @ before
        after = np.eye(dim, dtype=complex)
        for slice_prop in slice_props[n + 1 :]:
            after = slice_prop @ after

        # The target is traceless, so only the pinned system's elements reach the overlap
        for k, deriv in enumerate(derivs):
            source = after @ deriv @ before @ fixed_point
            d_overlap[k, n] = rho_targ[1:].conj() @ np.linalg.solve(restricted, source[1:])
    return fixed_point, overlap, d_overlap


def _fidelity_and_gradient(overlap: complex, d_overlap: np.ndarray, fidelity_type: str) -> tuple:
    """The fidelity and its gradient from an overlap and its derivatives."""

    # Real and imaginary parts are linear, and the square takes the product rule
    if fidelity_type == 'real':
        return overlap.real, d_overlap.real
    if fidelity_type == 'imag':
        return overlap.imag, d_overlap.imag
    return abs(overlap) ** 2, 2 * np.real(np.conj(overlap) * d_overlap)


@pytest.mark.parametrize('fidelity_type', ['real', 'imag', 'square'])
def test_the_steady_gradient_is_the_frechet_derivative_of_the_pinned_fixed_point(fidelity_type):
    """The fidelity and gradient are those of the period's unit-pinned fixed point, differentiated with expm_frechet."""

    # The engine's answer
    problem = _steady_problem()
    traj_data, fidelity, grad, _ = _steady_call(problem, fidelity_type, GrapeOutputs.GRADIENT)

    # The reference, from scipy alone, with a gradient large enough to discriminate
    slice_props, slice_derivs = _slice_propagators_and_derivatives(problem)
    fixed_point, overlap, d_overlap = _pinned_fixed_point_reference(slice_props, slice_derivs, problem['rho_targ'])
    expected_fidelity, expected_grad = _fidelity_and_gradient(overlap, d_overlap, fidelity_type)
    scale = np.max(np.abs(expected_grad))
    assert scale > 1e-3

    # The orbit starts at the fixed point, and the fidelity and every gradient element are its own
    np.testing.assert_allclose(traj_data['forward'][:, 0], fixed_point, rtol=0, atol=1e-12)
    np.testing.assert_allclose(fidelity, expected_fidelity, rtol=_FRECHET_RTOL, atol=0)
    np.testing.assert_allclose(grad, expected_grad, rtol=0, atol=_FRECHET_RTOL * scale)


@pytest.mark.parametrize('fidelity_type', ['real', 'imag', 'square'])
def test_a_relaxation_delay_in_mid_period_resets_the_orbit_to_the_drift_equilibrium(fidelity_type):
    """A frozen delay that step() refuses, in mid-period: the orbit passes through the drift's own equilibrium,
    the slices before the delay cannot reach the fidelity, and the slices after it carry the whole gradient."""

    # The hand-derived equilibrium is a null vector of the drift
    np.testing.assert_allclose(_STEADY_DRIFT @ _DRIFT_EQUILIBRIUM, 0, rtol=0, atol=1e-15)

    # The engine's answer
    problem = _mid_delay_problem()
    traj_data, fidelity, grad, _ = _steady_call(problem, fidelity_type, GrapeOutputs.GRADIENT)
    orbit = traj_data['forward']

    # The reference, with the delay as the projector onto the equilibrium along the unit state
    slice_props, slice_derivs = _slice_propagators_and_derivatives(problem, skipped_slices=(_MID_DELAY_SLICE,))
    slice_props[_MID_DELAY_SLICE] = np.outer(_DRIFT_EQUILIBRIUM, np.eye(4)[0])
    fixed_point, overlap, d_overlap = _pinned_fixed_point_reference(slice_props, slice_derivs, problem['rho_targ'])
    expected_fidelity, expected_grad = _fidelity_and_gradient(overlap, d_overlap, fidelity_type)
    scale = np.max(np.abs(expected_grad[:, _MID_DELAY_SLICE + 1 :]))
    assert scale > 1e-3

    # The node after the delay is the drift equilibrium, and the orbit closes on the fixed point
    np.testing.assert_allclose(orbit[:, _MID_DELAY_SLICE + 1], _DRIFT_EQUILIBRIUM, rtol=0, atol=1e-12)
    np.testing.assert_allclose(orbit[:, 0], fixed_point, rtol=0, atol=1e-12)
    np.testing.assert_allclose(orbit[:, -1], fixed_point, rtol=0, atol=1e-12)

    # Nothing before the delay reaches the fidelity, and the slices after it match the reference
    np.testing.assert_allclose(fidelity, expected_fidelity, rtol=_FRECHET_RTOL, atol=0)
    np.testing.assert_allclose(grad[:, : _MID_DELAY_SLICE + 1], 0, rtol=0, atol=_FRECHET_RTOL * scale)
    np.testing.assert_allclose(grad, expected_grad, rtol=0, atol=_FRECHET_RTOL * scale)

    # Reachability: the plain propagation of the same problem meets step()'s refusal at the delay
    problem['spin_system']['control']['steady'] = False
    with pytest.raises(ValueError, match=_STEP_GUARD_MESSAGE):
        _steady_call(problem, fidelity_type, GrapeOutputs.FIDELITY)


# The auxiliary matrix of the rectangle gradient. The worker assembles
# [[L, G], [0, L]] directly in CSC storage instead of through sps.bmat, whose
# per-call cost dominated a gradient evaluation of small systems. The tests
# below hold the direct assembly to the matrix sps.bmat builds, entry for entry
# and bit for bit in the same storage order, and to an independent dense block
# formula; and they count the sps.bmat calls, which only blocks outside the
# direct assembly's cover may still make.
_AUX_RNG_SEED = 20261029


def _aux_dense_block(rng, dim: int, complex_valued: bool) -> np.ndarray:
    """A dense block with about half of its entries exact zeros and its first column all zero."""

    # Random values, then exact zeros at random and down the first column
    block = rng.standard_normal((dim, dim))
    if complex_valued:
        block = block + 1j * rng.standard_normal((dim, dim))
    block[rng.random((dim, dim)) < 0.5] = 0
    block[:, 0] = 0
    return block


def _aux_stored_zeros(block: np.ndarray, fmt: str):
    """A canonical sparse matrix of the block whose first stored entry is an explicit zero."""

    # Convert, then zero one stored value without removing it from the structure
    matrix = sps.csr_matrix(block).asformat(fmt)
    if matrix.nnz > 0:
        matrix.data[0] = 0
    return matrix


def _aux_blocks(kind: str, dim: int) -> tuple:
    """A generator and a direction of one storage kind, as the rectangle worker could receive them."""

    # Two independent dense blocks to store in the requested way
    rng = np.random.default_rng(_AUX_RNG_SEED + dim)
    gen_dense = _aux_dense_block(rng, dim, complex_valued=True)
    dir_dense = _aux_dense_block(rng, dim, complex_valued=True)
    real_dense = _aux_dense_block(rng, dim, complex_valued=False)

    # Kinds the direct assembly covers
    if kind == 'dense':
        return gen_dense, dir_dense
    if kind == 'dense, real direction':
        return gen_dense, real_dense
    if kind == 'np.matrix':
        return np.asmatrix(gen_dense), np.asmatrix(dir_dense)
    if kind == 'dense, zero direction':
        return gen_dense, np.zeros((dim, dim))
    if kind == 'csc, stored zeros':
        return _aux_stored_zeros(gen_dense, 'csc'), _aux_stored_zeros(dir_dense, 'csc')
    if kind == 'csr, stored zeros, real generator':
        return _aux_stored_zeros(real_dense, 'csr'), _aux_stored_zeros(dir_dense, 'csr')
    if kind == 'csr generator, dense direction':
        return sps.csr_matrix(gen_dense), dir_dense
    if kind == 'dense generator, csc direction':
        return gen_dense, sps.csc_matrix(dir_dense)

    # Kinds left to sps.bmat: a sparse array, a COO matrix, single precision
    if kind == 'csr_array':
        return sps.csr_array(gen_dense), sps.csr_array(dir_dense)
    if kind == 'coo_matrix':
        return sps.coo_matrix(gen_dense), dir_dense
    if kind == 'single precision':
        return gen_dense.astype(np.complex64), dir_dense

    # A CSR generator holding a duplicate entry, which sps.bmat sums
    if kind == 'csr with a duplicate entry':
        duplicate = sps.csr_matrix(
            (np.array([1.0 + 2.0j, 3.0 - 1.0j]), np.array([dim - 1, dim - 1]), np.array([0, 2] + [2] * (dim - 1))),
            shape=(dim, dim),
        )
        return duplicate, dir_dense

    # A CSC generator whose rows run backwards in its last column, beside a dense direction
    if kind == 'unsorted csc beside dense':
        unsorted = sps.csc_matrix(
            (np.array([1.0 + 1.0j, 2.0 - 3.0j]), np.array([dim - 1, 0]), np.array([0] * dim + [2])),
            shape=(dim, dim),
        )
        return unsorted, dir_dense

    # No other kind is defined
    raise ValueError(f'unknown block kind {kind!r}')


_AUX_DIRECT_KINDS = [
    'dense',
    'dense, real direction',
    'np.matrix',
    'dense, zero direction',
    'csc, stored zeros',
    'csr, stored zeros, real generator',
    'csr generator, dense direction',
    'dense generator, csc direction',
]
_AUX_BMAT_KINDS = [
    'csr_array',
    'coo_matrix',
    'single precision',
    'csr with a duplicate entry',
    'unsorted csc beside dense',
]


def _counting_bmat(monkeypatch) -> list:
    """Replace sps.bmat by a spy that records each call and then assembles as usual."""

    # Every call appends to the list the caller reads
    calls = []
    real_bmat = sps.bmat

    def counting_bmat(*args, **kwargs):
        # Record the call, then assemble with scipy
        calls.append(1)
        return real_bmat(*args, **kwargs)

    monkeypatch.setattr(sps, 'bmat', counting_bmat)
    return calls


def _same_csc_storage(first, second) -> bool:
    """Whether two CSC matrices are one matrix in one storage: class, dtypes, structure and every value's bits."""

    # Class, shape and dtypes first, then the three storage arrays
    return (
        type(first) is type(second)
        and first.format == second.format == 'csc'
        and first.shape == second.shape
        and first.dtype == second.dtype
        and first.indices.dtype == second.indices.dtype
        and first.indptr.dtype == second.indptr.dtype
        and np.array_equal(first.indptr, second.indptr)
        and np.array_equal(first.indices, second.indices)
        and np.array_equal(first.data.view(np.uint8), second.data.view(np.uint8))
    )


@pytest.mark.filterwarnings('ignore:the matrix subclass:PendingDeprecationWarning')
@pytest.mark.parametrize('dim', [1, 4, 7])
@pytest.mark.parametrize(
    'kind, bmat_calls',
    [(kind, 0) for kind in _AUX_DIRECT_KINDS] + [(kind, 1) for kind in _AUX_BMAT_KINDS],
)
def test_the_auxiliary_matrix_is_the_one_sps_bmat_assembles(monkeypatch, kind, bmat_calls, dim):
    """The direct assembly gives sps.bmat's matrix in sps.bmat's storage, and only uncovered blocks call it."""

    # The two blocks and the empty complex zero block the engine passes
    generator, direction = _aux_blocks(kind, dim)
    zero_drift = sps.csc_matrix((dim, dim), dtype=complex)

    # The reference, assembled by scipy before the spy is in place
    reference = sps.bmat([[generator, direction], [zero_drift, generator]], format='csc')

    # The worker's assembly, with every sps.bmat call counted
    calls = _counting_bmat(monkeypatch)
    aux_matrix = grape_liouv_module._aux_matrix(generator, direction, zero_drift)
    assert len(calls) == bmat_calls

    # Same matrix in the same storage, to the last bit of every stored value
    assert _same_csc_storage(aux_matrix, reference)

    # And the block formula itself, from dense copies that neither assembly touches
    gen_dense = generator.toarray() if sps.issparse(generator) else np.asarray(generator)
    dir_dense = direction.toarray() if sps.issparse(direction) else np.asarray(direction)
    expected = np.block([[gen_dense, dir_dense], [np.zeros((dim, dim)), gen_dense]])
    assert np.array_equal(aux_matrix.toarray(), expected)


def test_a_zero_block_that_is_not_empty_is_left_to_sps_bmat(monkeypatch):
    """The direct assembly assumes an empty lower-left block; a zero block with entries goes through sps.bmat."""

    # A zero block that holds one stored value
    generator, direction = _aux_blocks('dense', 4)
    zero_drift = sps.csc_matrix(([2.0 + 0.5j], ([3], [1])), shape=(4, 4))
    reference = sps.bmat([[generator, direction], [zero_drift, generator]], format='csc')

    # The helper hands it to scipy, and the stored value reaches the result
    calls = _counting_bmat(monkeypatch)
    aux_matrix = grape_liouv_module._aux_matrix(generator, direction, zero_drift)
    assert len(calls) == 1
    assert _same_csc_storage(aux_matrix, reference)
    assert aux_matrix[7, 1] == 2.0 + 0.5j


def test_mismatched_blocks_still_meet_the_sps_bmat_refusal():
    """Blocks of different sizes are left to sps.bmat, which refuses them as before."""

    # A direction one column short of the generator
    generator, _ = _aux_blocks('dense', 4)
    zero_drift = sps.csc_matrix((4, 4), dtype=complex)
    with pytest.raises(ValueError, match='incompatible'):
        grape_liouv_module._aux_matrix(generator, np.ones((4, 3)), zero_drift)


def _hess_block_list(generator, first_direction, second_direction, zero_drift) -> list:
    """The nine blocks of the Hessian's forward auxiliary matrix, in the order sps.bmat reads them."""

    # The zero block fills everything off the two upper diagonals
    return [
        [generator, first_direction, zero_drift],
        [zero_drift, generator, second_direction],
        [zero_drift, zero_drift, generator],
    ]


@pytest.mark.filterwarnings('ignore:the matrix subclass:PendingDeprecationWarning')
@pytest.mark.parametrize('dim', [1, 4, 7])
@pytest.mark.parametrize(
    'kind, bmat_calls',
    [(kind, 0) for kind in _AUX_DIRECT_KINDS] + [(kind, 1) for kind in _AUX_BMAT_KINDS],
)
def test_the_hessian_auxiliary_matrix_is_the_one_sps_bmat_assembles(monkeypatch, kind, bmat_calls, dim):
    """The 3x3 assembly gives sps.bmat's matrix in sps.bmat's storage, and only uncovered blocks call it."""

    # The generator and two directions that differ, so a swapped block cannot pass
    generator, first_direction = _aux_blocks(kind, dim)
    second_direction = 2.5 * first_direction
    zero_drift = sps.csc_matrix((dim, dim), dtype=complex)
    blocks = _hess_block_list(generator, first_direction, second_direction, zero_drift)

    # The reference, assembled by scipy before the spy is in place
    reference = sps.bmat(blocks, format='csc')

    # The Hessian's assembly, with every sps.bmat call counted
    calls = _counting_bmat(monkeypatch)
    aux_matrix = grape_liouv_module._aux_matrix_hess(generator, first_direction, second_direction, zero_drift)
    assert len(calls) == bmat_calls

    # Same matrix in the same storage, to the last bit of every stored value
    assert _same_csc_storage(aux_matrix, reference)

    # And the block formula itself, from dense copies that neither assembly touches
    gen_dense = generator.toarray() if sps.issparse(generator) else np.asarray(generator)
    first_dense = first_direction.toarray() if sps.issparse(first_direction) else np.asarray(first_direction)
    second_dense = second_direction.toarray() if sps.issparse(second_direction) else np.asarray(second_direction)
    empty = np.zeros((dim, dim))
    expected = np.block([[gen_dense, first_dense, empty], [empty, gen_dense, second_dense], [empty, empty, gen_dense]])
    assert np.array_equal(aux_matrix.toarray(), expected)


def test_a_hessian_zero_block_that_is_not_empty_is_left_to_sps_bmat(monkeypatch):
    """The 3x3 assembly assumes empty zero blocks; one with entries goes through sps.bmat."""

    # A zero block that holds one stored value
    generator, direction = _aux_blocks('dense', 4)
    zero_drift = sps.csc_matrix(([2.0 + 0.5j], ([3], [1])), shape=(4, 4))
    reference = sps.bmat(_hess_block_list(generator, direction, direction, zero_drift), format='csc')

    # The helper hands it to scipy, and the stored value reaches the result
    calls = _counting_bmat(monkeypatch)
    aux_matrix = grape_liouv_module._aux_matrix_hess(generator, direction, direction, zero_drift)
    assert len(calls) == 1
    assert _same_csc_storage(aux_matrix, reference)
    assert aux_matrix[7, 1] == 2.0 + 0.5j


def test_mismatched_hessian_blocks_still_meet_the_sps_bmat_refusal():
    """Blocks of different sizes are left to sps.bmat, which refuses them as before."""

    # A second direction one column short of the generator
    generator, direction = _aux_blocks('dense', 4)
    zero_drift = sps.csc_matrix((4, 4), dtype=complex)
    with pytest.raises(ValueError, match='incompatible'):
        grape_liouv_module._aux_matrix_hess(generator, direction, np.ones((4, 3)), zero_drift)


@pytest.mark.parametrize('storage', ['dense', 'sparse'])
@pytest.mark.parametrize('method', ['newton', 'goodwin'])
def test_the_hessian_is_unchanged_to_the_last_bit_without_sps_bmat(monkeypatch, method, storage):
    """The Hessian block's direct assembly gives every output the sps.bmat assembly gives, and calls sps.bmat never.

    The direct assembly is held on the per-step path, forced by closing the
    batch's dimension gate, since the batch builds no auxiliary matrix through
    either helper; the batch's own answer is held to the same bytes.
    """

    # A two-control problem, so that the block's diagonal and off-diagonal arms both run
    problem = _traj_problem('zeeman-liouv', 'rectangle')
    problem['spin_system']['control']['method'] = method
    assert len(problem['controls']) == 2
    if storage == 'sparse':
        problem['drifts'] = [sps.csc_matrix(drift, dtype=complex) for drift in problem['drifts']]
        problem['controls'] = [sps.csc_matrix(control, dtype=complex) for control in problem['controls']]

    # Every output through the batch, then through the per-step assembly as it is, with every sps.bmat call counted
    real_bmat = sps.bmat
    calls = _counting_bmat(monkeypatch)
    batched = _traj_call(problem, 'real', GrapeOutputs.HESSIAN)
    monkeypatch.setattr(grape_liouv_module, '_BATCH_MAX_DIM', 0)
    direct = _traj_call(problem, 'real', GrapeOutputs.HESSIAN)
    assert calls == []

    # The same per-step call with all three auxiliary matrices assembled by sps.bmat
    monkeypatch.setattr(
        grape_liouv_module,
        '_aux_matrix',
        lambda generator, direction, zero_drift: real_bmat(
            [[generator, direction], [zero_drift, generator]], format='csc'
        ),
    )
    monkeypatch.setattr(
        grape_liouv_module,
        '_aux_matrix_hess',
        lambda generator, first_direction, second_direction, zero_drift: real_bmat(
            _hess_block_list(generator, first_direction, second_direction, zero_drift), format='csc'
        ),
    )
    assembled = _traj_call(problem, 'real', GrapeOutputs.HESSIAN)

    # Fidelity, gradient and Hessian are the same bytes on all three routes, and not trivially so
    for batched_output, direct_output, assembled_output in zip(batched[1:], direct[1:], assembled[1:], strict=True):
        assert np.asarray(direct_output).tobytes() == np.asarray(assembled_output).tobytes()
        assert np.asarray(batched_output).tobytes() == np.asarray(assembled_output).tobytes()
    assert np.any(np.asarray(direct[3]) != 0)


def test_a_hessian_block_of_three_storages_acts_as_its_block_formula(monkeypatch):
    """Each block keeps its place when all three differ in storage: M[x;y;z] = [Gx+Ay; Gy+Bz; Gz]."""

    # A real CSR generator with stored zeros, a dense direction and a CSC direction with stored zeros
    rng = np.random.default_rng(20261106)
    dim = 6
    generator = _aux_stored_zeros(_aux_dense_block(rng, dim, complex_valued=False), 'csr')
    first_direction = _aux_dense_block(rng, dim, complex_valued=True)
    second_direction = _aux_stored_zeros(_aux_dense_block(rng, dim, complex_valued=True), 'csc')
    zero_drift = sps.csc_matrix((dim, dim), dtype=complex)

    # The reference, assembled by scipy before the spy is in place
    reference = sps.bmat(_hess_block_list(generator, first_direction, second_direction, zero_drift), format='csc')

    # The direct assembly covers this mixture, and gives scipy's storage
    calls = _counting_bmat(monkeypatch)
    aux_matrix = grape_liouv_module._aux_matrix_hess(generator, first_direction, second_direction, zero_drift)
    assert calls == []
    assert _same_csc_storage(aux_matrix, reference)

    # The action on a vector of three parts, from the three blocks alone
    x_part, y_part, z_part = (rng.normal(size=dim) + 1j * rng.normal(size=dim) for _ in range(3))
    expected = np.concatenate(
        [
            generator @ x_part + first_direction @ y_part,
            generator @ y_part + second_direction @ z_part,
            generator @ z_part,
        ]
    )
    acted = aux_matrix @ np.concatenate([x_part, y_part, z_part])
    np.testing.assert_allclose(acted, expected, rtol=0.0, atol=1e-13)


def test_the_hessian_block_hands_on_each_control_pair_as_the_m_file_orders_it(monkeypatch):
    """controls{k} goes above the diagonal in the first block row and controls{j} in the second, on both arms.

    This holds the per-step loop, forced by closing the batch's dimension gate,
    which builds each block through the helper spied on here. The symmetrised
    Hessian cannot show the order, so the batch's order is held entry by entry
    against this loop by
    test_the_batched_hessian_stores_every_derivative_the_per_step_loop_stores.
    """

    # Every forward auxiliary matrix's two directions, in call order, on the per-step path
    problem = _traj_problem('zeeman-liouv', 'rectangle')
    problem['spin_system']['control']['method'] = 'newton'
    monkeypatch.setattr(grape_liouv_module, '_BATCH_MAX_DIM', 0)
    real_helper = grape_liouv_module._aux_matrix_hess
    directions = []

    def recording_helper(generator, first_direction, second_direction, zero_drift):
        # Record the pair, then assemble as usual
        directions.append((first_direction, second_direction))
        return real_helper(generator, first_direction, second_direction, zero_drift)

    monkeypatch.setattr(grape_liouv_module, '_aux_matrix_hess', recording_helper)
    _traj_call(problem, 'real', GrapeOutputs.HESSIAN)

    # The two controls differ, so each direction names the control it holds
    controls = problem['controls']
    assert not np.array_equal(controls[0], controls[1])
    pairs = [
        tuple(next(k for k in range(2) if np.array_equal(direction, controls[k])) for direction in pair)
        for pair in directions
    ]
    nsteps = problem['waveform'].shape[1]
    assert pairs == [(k, j) for _ in range(nsteps) for k in range(2) for j in range(2)]


@pytest.mark.parametrize('storage', ['sparse', 'dense'])
def test_the_rectangle_gradient_worker_gets_the_same_columns_without_sps_bmat_or_sparse_norm(monkeypatch, storage):
    """The worker's gradient columns are bit for bit those of the sps.bmat assembly, with no scipy assembly or norm."""

    # The broadcast tuple the call site builds, its operators densified on request
    broadcast = list(_rect_broadcast())
    if storage == 'dense':
        broadcast[2] = [generator.toarray() for generator in broadcast[2]]
        broadcast[3] = [control.toarray() for control in broadcast[3]]
        broadcast[11] = [resp_op.toarray() for resp_op in broadcast[11]]
    nsteps = broadcast[9].shape[1]

    # Count the scipy assembly and the scipy sparse norm the worker reaches
    real_bmat = sps.bmat
    bmat_calls = _counting_bmat(monkeypatch)
    norm_calls = []
    real_norm = sps.linalg.norm

    def counting_norm(*args, **kwargs):
        # Record the call, then take the norm with scipy
        norm_calls.append(1)
        return real_norm(*args, **kwargs)

    monkeypatch.setattr(sps.linalg, 'norm', counting_norm)

    # Every time step of the gradient through the worker as it is
    direct_columns = [_grape_liouv_rect_grad_algorithm(n, *broadcast)[0] for n in range(nsteps)]
    assert bmat_calls == [] and norm_calls == []

    # The same time steps with the auxiliary matrix assembled by sps.bmat
    monkeypatch.setattr(
        grape_liouv_module,
        '_aux_matrix',
        lambda generator, direction, zero_drift: real_bmat(
            [[generator, direction], [zero_drift, generator]], format='csc'
        ),
    )
    bmat_columns = [_grape_liouv_rect_grad_algorithm(n, *broadcast)[0] for n in range(nsteps)]

    # Identical to the last bit, and not trivially so
    assert all(np.array_equal(direct, assembled) for direct, assembled in zip(direct_columns, bmat_columns))
    assert all(np.any(column != 0) for column in direct_columns)


# The modules of scipy.sparse that hold its block assembly (bmat, block_array,
# hstack, vstack) and its COO storage, through which sps.bmat goes
_SCIPY_ASSEMBLY_FILES = ('_construct.py', '_coo.py')

# Van Loan's identity holds to rounding: the largest relative difference measured is about 1e-15
_FRECHET_RTOL = 1e-12


class _SparseWorkCounter:
    """A profile hook that counts scipy sparse constructions inside and outside step(), and assembly calls."""

    def __init__(self):
        # The step() spy raises the flag while the real step() runs
        self.inside_step = False
        self.built_outside_step = 0
        self.built_inside_step = 0
        self.assembly_calls = 0

    def __call__(self, frame, event, arg):
        # Only Python-level calls into the modules of scipy.sparse itself are counted
        if event != 'call':
            return
        parts = PurePath(frame.f_code.co_filename).parts
        if parts[-3:-1] != ('scipy', 'sparse'):
            return

        # Every sparse matrix or array runs the base class constructor once
        if parts[-1] == '_base.py' and frame.f_code.co_name == '__init__':
            if self.inside_step:
                self.built_inside_step += 1
            else:
                self.built_outside_step += 1

        # Any call into block assembly or COO storage
        if parts[-1] in _SCIPY_ASSEMBLY_FILES:
            self.assembly_calls += 1


@pytest.mark.parametrize('storage', ['sparse', 'dense'])
def test_the_rectangle_worker_steps_one_van_loan_matrix_per_coordinate_and_constructs_nothing_else(
    monkeypatch, storage
):
    """Each unfrozen coordinate is a Frechet derivative, stepped through one matrix built outside scipy's assembly."""

    # One coordinate frozen and no Bloch-Siegert term, so that each direction is a control as stored
    frozen = np.zeros((2, 8), dtype=bool)
    frozen[1, 3] = True
    broadcast = list(_rect_broadcast(frozen))
    broadcast[10] = False
    broadcast[11] = None
    if storage == 'dense':
        broadcast[2] = [generator.toarray() for generator in broadcast[2]]
        broadcast[3] = [control.toarray() for control in broadcast[3]]
    nctrls, ss_parfor, generators, controls, zero_drift, zero_state, fwd_traj, bwd_traj, pulse_dt = broadcast[:9]
    nsteps = broadcast[9].shape[1]
    assert frozen.shape == (nctrls, nsteps)

    # The unfrozen coordinates in the worker's order, time step outer and channel inner
    coordinates = [(n, k) for n in range(nsteps) for k in range(nctrls) if not frozen[k, n]]
    dim = zero_drift.shape[0]

    # References made before any spy: the Frechet derivative, sps.bmat's matrix and the column stepped through it
    frechet_columns: dict[tuple[int, int], complex] = {}
    bmat_matrices: dict[tuple[int, int], sps.csc_matrix] = {}
    bmat_columns: dict[tuple[int, int], complex] = {}
    for n, k in coordinates:
        gen_dense = generators[n].toarray() if sps.issparse(generators[n]) else generators[n]
        dir_dense = controls[k].toarray() if sps.issparse(controls[k]) else controls[k]
        frechet = expm_frechet(-1j * pulse_dt[n] * gen_dense, -1j * pulse_dt[n] * dir_dense, compute_expm=False)
        frechet_columns[n, k] = bwd_traj[:, n + 1].conj() @ (frechet @ fwd_traj[:, n])
        bmat_matrices[n, k] = sps.bmat([[generators[n], controls[k]], [zero_drift, generators[n]]], format='csc')
        aux_vec = np.concatenate([zero_state, fwd_traj[:, n]])
        aux_vec = np.asarray(step_module.step(ss_parfor, bmat_matrices[n, k], aux_vec, pulse_dt[n]))
        bmat_columns[n, k] = bwd_traj[:, n + 1].conj() @ aux_vec[:dim]

    # A step() spy that keeps each matrix it is handed and flags the real step() to the hook
    real_step = step_module.step
    work = _SparseWorkCounter()
    received: list[object] = []

    def recording_step(spin_system, generator, rho, time_step, *args, **kwargs):
        # Keep the matrix, then step with the flag raised
        received.append(generator)
        work.inside_step = True
        try:
            return real_step(spin_system, generator, rho, time_step, *args, **kwargs)
        finally:
            work.inside_step = False

    monkeypatch.setattr(step_module, 'step', recording_step)

    # Every time step through the worker, under the hook, which is then put back as it was
    previous_hook = sys.getprofile()
    sys.setprofile(work)
    try:
        columns = [_grape_liouv_rect_grad_algorithm(n, *broadcast)[0] for n in range(nsteps)]
    finally:
        sys.setprofile(previous_hook)

    # One matrix reached step() per unfrozen coordinate, each sps.bmat's matrix in sps.bmat's storage
    assert len(received) == len(coordinates) == 15
    assert all(_same_csc_storage(received[idx], bmat_matrices[coordinates[idx]]) for idx in range(len(coordinates)))

    # The worker constructed those matrices and nothing else, step() none, and nothing reached assembly or COO
    assert work.built_outside_step == len(coordinates)
    assert work.built_inside_step == 0
    assert work.assembly_calls == 0

    # Each column is the Frechet derivative to rounding and the sps.bmat column to the last bit, and zero if frozen
    scale = max(abs(value) for value in frechet_columns.values())
    for n in range(nsteps):
        for k in range(nctrls):
            if frozen[k, n]:
                assert columns[n][k] == 0
            else:
                assert abs(columns[n][k] - frechet_columns[n, k]) <= _FRECHET_RTOL * scale
                assert columns[n][k] == bmat_columns[n, k]


# ---------------------------------------------------------------------------
# A case's auxiliary propagations in one batched Taylor series
# ---------------------------------------------------------------------------
#
# The rectangle gradient (DIV: a50d78be3200cee163b589) and the Hessian's
# derivative trajectories (DIV: 6770a3208739b2f74c4bbd) hand all of a case's
# auxiliary vectors to one block-diagonal Taylor series instead of calling
# step() once for each, and leave the case to the per-step code wherever the
# batch does not cover it. Nothing may change by a bit. The tests below hold
# each batched vector to the bytes step() gives it on sps.bmat's matrix, which
# is the per-step arithmetic and owes nothing to the batch's own layout; hold
# whole calls to the per-step path, forced by closing the dimension gate; show
# each case left to the per-step code by what only that code does: its step()
# calls, step()'s reports, warnings and refusals; bound what one batch holds
# and assembles; and hold the Goodwin block's hoisted stack
# (DIV: a0d81ead82ce081d359b3a) to the stacking at every time step it replaces.

# Storage kinds of a block that the direct layout covers
_ENGINE_KINDS = ('dense complex', 'dense real', 'dense imaginary', 'csc, stored zeros', 'csr', 'np.matrix', 'all zero')

# Substep counts the engine test asks step() for, all within its 100
_ENGINE_SUBSTEPS = (1, 2, 5, 13, 40, 77)

# What step() does with each problem the batch must leave to it
_ENGINE_TRIGGERS = (
    'zero time step',
    'infinite time step',
    'nan time step',
    'non-finite generator',
    'non-finite direction',
    'non-finite state',
    'all-zero state',
    '101 substeps',
    '33 Taylor terms',
)


def _batch_spin_system(formalism: str = 'zeeman-liouv') -> dict:
    """The minimal spin system that step(), propagator() and the batch read."""

    # Hushed, on the host, with the tolerances propagator() reads
    return {
        'sys': {'output': 'hush', 'enable': [], 'disable': []},
        'tols': {'liouv_zero': 1e-14, 'small_matrix': 64, 'dense_matrix': 0.5, 'prop_chop': 1e-14},
        'bas': {'formalism': formalism},
    }


def _engine_block(rng, dim: int, kind: str):
    """A dim x dim block in one storage the direct layout covers, about half of its entries exact zeros."""

    # Complex values with exact zeros at random, the first entry always kept
    values = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    values[rng.random((dim, dim)) < 0.5] = 0
    values[0, 0] = 0.7 + 0.4j

    # The requested storage
    if kind == 'dense complex':
        return values
    if kind == 'dense real':
        return values.real.copy()
    if kind == 'dense imaginary':
        return 1j * values.real
    if kind == 'csc, stored zeros':
        return _aux_stored_zeros(values, 'csc')
    if kind == 'csr':
        return sps.csr_matrix(values)
    if kind == 'np.matrix':
        return np.asmatrix(values)
    if kind == 'all zero':
        return np.zeros((dim, dim), dtype=complex)
    raise ValueError(f'unknown block kind {kind!r}')


def _bmat_aux_matrix(blocks: list, dim: int):
    """sps.bmat's auxiliary matrix of a generator and one or two directions: the per-step code's assembly."""

    # The empty complex zero block the engine passes, then two or three block rows
    zero_block = sps.csc_matrix((dim, dim), dtype=complex)
    if len(blocks) == 2:
        return sps.bmat([[blocks[0], blocks[1]], [zero_block, blocks[0]]], format='csc')
    return sps.bmat(_hess_block_list(blocks[0], blocks[1], blocks[2], zero_block), format='csc')


def _one_norm(matrix) -> float:
    """The largest absolute column sum, from a dense copy."""

    # Dense absolute values, summed down each column
    dense = matrix.toarray() if sps.issparse(matrix) else np.asarray(matrix)
    return float(np.abs(dense).sum(axis=0).max())


def _engine_problems(rng, dim: int, n_blocks: int, schedule: str) -> tuple[dict, list, np.ndarray]:
    """Blocks, problems and trajectory columns for the engine.

    Every pair of covered storage kinds is one problem; eight more share one
    sparsity pattern with different values, as one case's time slices do; two
    more have purely imaginary blocks on a real column, whose answers step()
    narrows to real; and one has every block zero, which step() propagates in
    no substep at all. Under the 'mixed' schedule each problem has a time step of
    its own, of either sign, for a substep count of its own; under 'one
    coefficient' every problem shares one short step, and so one Taylor
    coefficient a term. Returns the blocks by key, the problems as
    (keys, traj_col, time_step) triples, and the trajectory.
    """

    # Two blocks of every kind, and eight slices of one pattern
    blocks: dict = {}
    for kind in _ENGINE_KINDS:
        blocks['generator', kind] = _engine_block(rng, dim, kind)
        blocks['direction', kind] = _engine_block(rng, dim, kind)
    pattern = rng.random((dim, dim)) < 0.6
    pattern[0, 0] = True
    for n in range(8):
        slice_values = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
        blocks['slice', n] = sps.csc_matrix(np.where(pattern, slice_values, 0))

    # Trajectory columns, every other one real-valued
    traj = rng.standard_normal((dim, 6)) + 1j * rng.standard_normal((dim, 6))
    traj[:, ::2] = traj[:, ::2].real

    # Every pair of kinds, the slices, and the purely imaginary blocks
    key_lists: list = []
    for gen_kind in _ENGINE_KINDS:
        for position, dir_kind in enumerate(_ENGINE_KINDS):
            second_kind = _ENGINE_KINDS[(position + 1) % len(_ENGINE_KINDS)]
            key_lists.append((('generator', gen_kind), ('direction', dir_kind), ('direction', second_kind))[:n_blocks])
    for n in range(8):
        key_lists.append((('slice', n), ('direction', 'csc, stored zeros'), ('direction', 'dense complex'))[:n_blocks])
    imaginary_keys = (('generator', 'dense imaginary'),) + (('direction', 'dense imaginary'),) * (n_blocks - 1)
    key_lists.extend([imaginary_keys, imaginary_keys])
    key_lists.append((('generator', 'all zero'),) + (('direction', 'all zero'),) * (n_blocks - 1))

    # Each problem's column and time step
    problems = []
    for index, keys in enumerate(key_lists):
        norm = _one_norm(_bmat_aux_matrix([blocks[key] for key in keys], dim))
        traj_col = 0 if keys == imaginary_keys else index % traj.shape[1]
        if schedule == 'one coefficient':
            if norm == 0:
                continue
            problems.append((keys, traj_col, np.float64(1e-3)))
            continue
        if norm == 0:
            problems.append((keys, traj_col, np.float64(0.3)))
            continue

        # A step for the problem's substep count, short enough that no state grows past e^10, where step() would warn
        time_step = (2 * _ENGINE_SUBSTEPS[index % len(_ENGINE_SUBSTEPS)] - 1) / norm
        generator = blocks[keys[0]]
        dense_generator = generator.toarray() if sps.issparse(generator) else np.asarray(generator)
        growth = float(np.max(np.linalg.eigvals(dense_generator).imag))
        if growth > 0:
            time_step = min(time_step, 10 / growth)
        sign = -1 if index % 3 == 0 else 1
        problems.append((keys, traj_col, np.float64(sign * time_step)))
    return blocks, problems, traj


def _engine_answers(problems: list, blocks: dict, dim: int, traj: np.ndarray) -> tuple[list, list]:
    """The engine's vectors in problem order, and its batch sizes; each batch must start where the last one stopped."""

    # Each block's triple, as the adapters hand blocks to the engine
    def block_parts(key):
        # The direct layout's triple, or the fallback the adapters raise
        return grape_liouv_module._batch_block_parts(blocks[key], dim)

    # Every batch, in order
    answers: list = []
    sizes: list[int] = []
    for first, vectors in grape_liouv_module._batched_aux_steps(problems, block_parts, dim, traj):
        assert first == len(answers)
        answers.extend(vectors)
        sizes.append(len(vectors))
    return answers, sizes


def _step_answers(problems: list, blocks: dict, dim: int, traj: np.ndarray) -> list:
    """step()'s answer for every problem, on sps.bmat's matrix and the vector the per-step code builds."""

    # One step() call a problem, as the per-step code makes it
    spin_system = _batch_spin_system()
    answers: list = []
    for keys, traj_col, time_step in problems:
        aux_matrix = _bmat_aux_matrix([blocks[key] for key in keys], dim)
        aux_vec = np.concatenate([np.zeros(dim * (len(keys) - 1), dtype=complex), traj[:, traj_col]])
        answers.append(step_module.step(spin_system, aux_matrix, aux_vec, time_step))
    return answers


def _problem_costs(problems: list, blocks: dict, dim: int) -> list:
    """What each problem counts against the batch bound: stored values plus four times its vector's length."""

    # sps.bmat stores what the direct layout stores, explicit zeros included
    return [_bmat_aux_matrix([blocks[key] for key in keys], dim).nnz + 4 * len(keys) * dim for keys, _, _ in problems]


def _same_vector(first, second) -> bool:
    """Whether two answers are one array: class, dtype, shape and every byte."""

    # Bytes, so that a zero of the other sign differs too
    return (
        type(first) is type(second)
        and first.dtype == second.dtype
        and first.shape == second.shape
        and first.tobytes() == second.tobytes()
    )


@pytest.mark.filterwarnings('ignore:the matrix subclass:PendingDeprecationWarning')
@pytest.mark.parametrize('schedule', ['mixed', 'one coefficient'])
@pytest.mark.parametrize('bound', ['default', 'tight'])
@pytest.mark.parametrize('n_blocks', [2, 3], ids=['2x2', '3x3'])
@pytest.mark.parametrize('dim', [1, 3, 8])
def test_the_engine_gives_every_vector_the_bytes_step_gives_it(monkeypatch, dim, n_blocks, bound, schedule):
    """Each batched vector is step()'s answer on sps.bmat's matrix, to the last bit, whatever batch it lands in.

    The problems mix every covered storage, both signs of time step, substep
    counts from 0 up to 77, real and complex columns, and answers step()
    narrows to real; a tight bound spreads them over many batches.
    """

    # The problems, and step()'s answers, made before anything is patched
    rng = np.random.default_rng(_AUX_RNG_SEED + 10 * dim + n_blocks)
    blocks, problems, traj = _engine_problems(rng, dim, n_blocks, schedule)
    expected = _step_answers(problems, blocks, dim, traj)

    # A tight bound holds about two problems a batch
    if bound == 'tight':
        monkeypatch.setattr(
            grape_liouv_module, '_BATCH_MAX_COST', int(2.5 * max(_problem_costs(problems, blocks, dim)))
        )

    # The batch's answers are step()'s, byte for byte
    answers, sizes = _engine_answers(problems, blocks, dim, traj)
    assert len(answers) == len(expected) == len(problems)
    assert all(_same_vector(answer, reference) for answer, reference in zip(answers, expected, strict=True))

    # And not trivially: one batch or many as bounded, and answers narrowed to real among them
    assert (len(sizes) > 10) if bound == 'tight' else (sizes == [len(problems)])
    assert any(answer.dtype == np.float64 for answer in answers)
    assert any(answer.dtype == np.complex128 for answer in answers)

    # Under the mixed schedule the substep counts run from 0 to 77, by a count of their own
    if schedule == 'mixed':
        counts = {
            int(np.ceil(_one_norm(_bmat_aux_matrix([blocks[key] for key in keys], dim)) * abs(time_step) / 2))
            for keys, _, time_step in problems
        }
        assert {0, 77} <= counts


def _engine_trigger_problem(rng, dim: int, trigger: str) -> tuple[list, np.ndarray, np.float64]:
    """A problem on which step() refuses, reports, warns or returns early: two blocks, a column, a time step."""

    # A Hermitian generator, under which nothing grows, a direction, a complex column, and a step of five substeps
    generator = _engine_block(rng, dim, 'dense complex')
    generator = (generator + generator.conj().T) / 2
    direction = _engine_block(rng, dim, 'dense complex')
    column = rng.standard_normal(dim) + 1j * rng.standard_normal(dim)
    norm = _one_norm(_bmat_aux_matrix([generator, direction], dim))
    time_step = np.float64(9 / norm)

    # The one change that makes step() refuse, report, warn or return its input
    if trigger == 'zero time step':
        time_step = np.float64(0.0)
    elif trigger == 'infinite time step':
        time_step = np.float64(np.inf)
    elif trigger == 'nan time step':
        time_step = np.float64(np.nan)
    elif trigger == 'non-finite generator':
        generator[0, 0] = np.inf
    elif trigger == 'non-finite direction':
        direction[0, 0] = np.nan
    elif trigger == 'non-finite state':
        column[0] = np.nan
    elif trigger == 'all-zero state':
        column = np.zeros(dim, dtype=complex)
    elif trigger == '101 substeps':
        time_step = np.float64(201 / norm)
    elif trigger == '33 Taylor terms':
        # Gain: the state grows by e^100 over about 50 substeps, and the late ones need over 32 terms
        generator = 1j * np.eye(dim, dtype=complex)
        direction = 0.01 * direction
        time_step = np.float64(100.0)
    return [generator, direction], column, time_step


@pytest.mark.parametrize('trigger', _ENGINE_TRIGGERS)
def test_the_engine_leaves_to_step_what_step_refuses_reports_warns_about_or_hands_back(monkeypatch, trigger):
    """step() refuses, reports, warns or returns its input on each trigger; the engine raises its fallback there.

    The trigger comes after several covered problems, so the engine first
    yields the batches that hold none of it, with step()'s bytes, and then
    leaves the case to the per-step code.
    """

    # Six covered problems and the trigger, in batches of about two
    rng = np.random.default_rng(_AUX_RNG_SEED + 7)
    dim = 3
    blocks: dict = {}
    columns: list = []
    problems: list = []
    for index in range(6):
        blocks['generator', index] = _engine_block(rng, dim, 'dense complex')
        blocks['direction', index] = _engine_block(rng, dim, 'csc, stored zeros')
        columns.append(rng.standard_normal(dim) + 1j * rng.standard_normal(dim))
        problems.append(((('generator', index), ('direction', index)), index, np.float64(0.05 * (index + 1))))
    trigger_blocks, trigger_column, trigger_step = _engine_trigger_problem(rng, dim, trigger)
    blocks['generator', 'trigger'], blocks['direction', 'trigger'] = trigger_blocks
    columns.append(trigger_column)
    problems.append(((('generator', 'trigger'), ('direction', 'trigger')), 6, trigger_step))
    traj = np.column_stack(columns)
    covered_answers = _step_answers(problems[:6], blocks, dim, traj)
    monkeypatch.setattr(grape_liouv_module, '_BATCH_MAX_COST', int(2.5 * max(_problem_costs(problems, blocks, dim))))

    # What step() does with the trigger, its reports and warnings caught
    reports: list = []
    monkeypatch.setattr(step_module, 'report', lambda spin_system, message: reports.append(message))
    aux_matrix = _bmat_aux_matrix(trigger_blocks, dim)
    aux_vec = np.concatenate([np.zeros(dim, dtype=complex), trigger_column])
    refusals = {
        'infinite time step': (OverflowError, 'cannot convert float infinity to integer'),
        'nan time step': (ValueError, 'cannot convert float NaN to integer'),
        'non-finite generator': (ValueError, '^evolution generator is not finite.$'),
        'non-finite direction': (ValueError, '^evolution generator is not finite.$'),
        'non-finite state': (ValueError, '^state descriptor is not finite.$'),
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        if trigger in refusals:
            with pytest.raises(refusals[trigger][0], match=refusals[trigger][1]):
                step_module.step(_batch_spin_system(), aux_matrix, aux_vec, trigger_step)
        else:
            answer = step_module.step(_batch_spin_system(), aux_matrix, aux_vec, trigger_step)
    taylor_warnings = [
        str(record.message) for record in caught if 'loss of accuracy in the Taylor series' in str(record.message)
    ]
    if trigger == 'zero time step':
        assert _same_vector(answer, aux_vec)
    if trigger == 'all-zero state':
        assert reports == ['WARNING: all-zero state received']
    if trigger == '101 substeps':
        assert reports == ['WARNING: 101 substeps required, consider using evolution() here.']
    if trigger == '33 Taylor terms':
        assert len(taylor_warnings) > 0
    else:
        assert taylor_warnings == []

    # The engine yields the batches before the trigger's, with step()'s bytes, then falls back
    yielded: list = []
    with pytest.raises(grape_liouv_module._BatchFallback):
        for _, vectors in grape_liouv_module._batched_aux_steps(
            problems, lambda key: grape_liouv_module._batch_block_parts(blocks[key], dim), dim, traj
        ):
            yielded.extend(vectors)
    assert 2 <= len(yielded) < len(problems)
    assert all(_same_vector(vector, reference) for vector, reference in zip(yielded, covered_answers))


@pytest.mark.parametrize(
    'condition',
    [
        'gpu in sys.enable',
        'dimension above the gate',
        'csr zero block',
        'real zero block',
        'zero block holding an entry',
        'zero block of another shape',
    ],
)
def test_the_gate_leaves_to_the_per_step_code_each_case_it_does_not_cover(condition):
    """A spin system that asks for the GPU, a dimension above the gate and any zero block but the empty complex CSC
    one are refused."""

    # A covered case at the gate's own dimension passes
    dim = grape_liouv_module._BATCH_MAX_DIM
    spin_system = _batch_spin_system()
    zero_drift = sps.csc_matrix((dim, dim), dtype=complex)
    grape_liouv_module._batch_gate(spin_system, zero_drift, dim)

    # The same case with one thing changed
    if condition == 'gpu in sys.enable':
        spin_system['sys']['enable'] = ['gpu']
    elif condition == 'dimension above the gate':
        dim = dim + 1
        zero_drift = sps.csc_matrix((dim, dim), dtype=complex)
    elif condition == 'csr zero block':
        zero_drift = sps.csr_matrix((dim, dim), dtype=complex)
    elif condition == 'real zero block':
        zero_drift = sps.csc_matrix((dim, dim))
    elif condition == 'zero block holding an entry':
        zero_drift = sps.csc_matrix(([0j], ([0], [dim - 1])), shape=(dim, dim))
        assert zero_drift.nnz == 1
    elif condition == 'zero block of another shape':
        zero_drift = sps.csc_matrix((dim + 1, dim + 1), dtype=complex)
    with pytest.raises(grape_liouv_module._BatchFallback):
        grape_liouv_module._batch_gate(spin_system, zero_drift, dim)


class _GpuNamedBackend(NumpyBackend):
    """A backend that answers to the GPU backend's name and computes on the host, so that what a GPU session decides
    can be read where there is no GPU."""

    name = 'gpu'


def _activate_gpu_backend(monkeypatch, backend):
    """Make a GPU backend the active one: the stand-in that computes on the host, or CuPy's own where a GPU is."""

    # CuPy's backend needs CuPy and a device, and the test skips without them
    if backend == 'cupy':
        install_cupy_backend(monkeypatch)
    else:
        monkeypatch.setattr('spintropy.kernel.backend._active_backend', _GpuNamedBackend())
    assert backend_is_gpu()


@pytest.mark.parametrize('backend', ['gpu-named host backend', 'cupy'])
def test_under_a_gpu_backend_the_gate_reads_the_spin_system(monkeypatch, backend):
    """Under the GPU backend the gate passes a spin system without 'gpu' and refuses one with it, as step() reads
    the spin system alone: in a GPU session a spin system without 'gpu' keeps its arrays on the host."""

    # A covered case at the gate's own dimension, in a GPU session
    _activate_gpu_backend(monkeypatch, backend)
    dim = grape_liouv_module._BATCH_MAX_DIM
    spin_system = _batch_spin_system()
    zero_drift = sps.csc_matrix((dim, dim), dtype=complex)

    # Without 'gpu' the batch takes it, and with 'gpu' the per-step code does
    grape_liouv_module._batch_gate(spin_system, zero_drift, dim)
    spin_system['sys']['enable'] = ['gpu']
    with pytest.raises(grape_liouv_module._BatchFallback):
        grape_liouv_module._batch_gate(spin_system, zero_drift, dim)


def test_the_dimension_gate_and_the_cost_bound_sit_where_they_were_set():
    """The gate is at dimension 128 and a batch's bound at 2,000,000; neither moves without a new measurement.

    The batch was measured faster per case up to dimension 81 and slower at
    256. The bound counts a batch's stored values and four times its vector
    elements, and is what keeps a case's memory from growing with the case.
    """

    # The designed gate and bound
    assert grape_liouv_module._BATCH_MAX_DIM == 128
    assert grape_liouv_module._BATCH_MAX_COST == 2_000_000


@pytest.mark.filterwarnings('ignore:the matrix subclass:PendingDeprecationWarning')
@pytest.mark.parametrize('kind', _AUX_DIRECT_KINDS + _AUX_BMAT_KINDS + ['int64 indices', 'another shape'])
def test_the_batch_takes_exactly_the_blocks_the_direct_layout_covers(kind):
    """A block _aux_parts lays out gives its triple; one left to sps.bmat, or not dim x dim, is refused."""

    # One block of the kind, at the engine's dimension or not
    dim = 4
    if kind == 'int64 indices':
        block = sps.csc_matrix(_aux_dense_block(np.random.default_rng(_AUX_RNG_SEED), dim, complex_valued=True))
        block.indices = block.indices.astype(np.int64)
        block.indptr = block.indptr.astype(np.int64)
    elif kind == 'another shape':
        block = _aux_dense_block(np.random.default_rng(_AUX_RNG_SEED), dim + 1, complex_valued=True)
    else:
        block, _ = _aux_blocks(kind, dim)
    parts = grape_liouv_module._aux_parts(block)

    # Covered blocks give the triple itself, every other block the fallback
    if kind in _AUX_DIRECT_KINDS:
        triple = grape_liouv_module._batch_block_parts(block, dim)
        assert all(np.array_equal(mine, theirs) for mine, theirs in zip(triple, parts, strict=True))
    else:
        assert (parts is None) != (kind == 'another shape')
        with pytest.raises(grape_liouv_module._BatchFallback):
            grape_liouv_module._batch_block_parts(block, dim)


def test_a_batch_holds_what_its_bound_allows_and_asks_only_for_its_own_blocks(monkeypatch):
    """Problems fill a batch until the next would pass the bound, and a batch assembles its own blocks alone.

    Before each batch is yielded the engine asks for the blocks of that batch's
    problems and of the one problem that ended it, each once, and for no other;
    a bound below every problem's cost puts each problem in a batch of its own.
    """

    # Thirty problems over twelve generators and three directions
    rng = np.random.default_rng(_AUX_RNG_SEED + 99)
    dim = 4
    blocks = {('generator', n): _engine_block(rng, dim, 'dense complex') for n in range(12)}
    blocks.update({('direction', k): _engine_block(rng, dim, 'csc, stored zeros') for k in range(3)})
    problems = [((('generator', n % 12), ('direction', n % 3)), n % 4, np.float64(0.05 + 0.01 * n)) for n in range(30)]
    traj = rng.standard_normal((dim, 4)) + 1j * rng.standard_normal((dim, 4))
    costs = _problem_costs(problems, blocks, dim)
    expected = _step_answers(problems, blocks, dim, traj)

    for bound in (int(3.5 * max(costs)), min(costs) - 1):
        # The engine, with every request for a block and every batch noted in order
        monkeypatch.setattr(grape_liouv_module, '_BATCH_MAX_COST', bound)
        events: list = []

        def block_parts(key):
            # Note the request, then lay the block out
            events.append(('block', key))
            return grape_liouv_module._batch_block_parts(blocks[key], dim)

        answers: list = []
        for first, vectors in grape_liouv_module._batched_aux_steps(problems, block_parts, dim, traj):
            events.append(('batch', first, len(vectors)))
            answers.extend(vectors)
        assert all(_same_vector(answer, reference) for answer, reference in zip(answers, expected, strict=True))

        # Each batch is as full as the bound allows, or holds one problem
        batches = [event[1:] for event in events if event[0] == 'batch']
        assert sum(size for _, size in batches) == len(problems)
        for first, size in batches:
            assert size == 1 or sum(costs[first : first + size]) <= bound
            assert first + size == len(problems) or sum(costs[first : first + size + 1]) > bound
        if bound < min(costs):
            assert [size for _, size in batches] == [1] * len(problems)
        else:
            assert 1 < len(batches) < len(problems)

        # Each batch asked for its own blocks, and the next problem's, once each, and for nothing else
        requested: list = []
        for event in events:
            if event[0] == 'block':
                requested.append(event[1])
                continue
            _, first, size = event
            needed = {key for keys, _, _ in problems[first : first + size] for key in keys}
            allowed = {key for keys, _, _ in problems[first : first + size + 1] for key in keys}
            assert needed <= set(requested) <= allowed
            assert len(requested) == len(set(requested))
            requested = []


def _batch_problem(
    seed: int,
    dim: int,
    nctrls: int,
    nsteps: int,
    *,
    storage: str = 'dense',
    formalism: str = 'zeeman-liouv',
    method: str = 'lbfgs',
    drift_count: int = 1,
    bsiegert: bool = False,
    dissipative: bool = False,
) -> dict:
    """A random problem of a chosen size, on unequal intervals, with its operators in a chosen storage.

    The drifts are complex, not Hermitian, and carry a uniform relaxation of
    0.1; the controls are Hermitian. A dissipative problem has purely imaginary
    generators and real states, so that step() hands its auxiliary vectors
    back narrowed to real.
    """

    # Complex operators, about a third of their entries exact zeros
    rng = np.random.default_rng(seed)

    def random_operator(scale: float) -> np.ndarray:
        # Complex entries with exact zeros at random
        values = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
        values[rng.random((dim, dim)) < 0.35] = 0
        return scale * values

    # Purely imaginary generators on real states, or relaxing drifts and Hermitian controls on complex states
    if dissipative:
        drifts = [-1j * np.abs(random_operator(0.4)) for _ in range(drift_count)]
        controls = [1j * random_operator(0.3).real for _ in range(nctrls)]
        rho_init = rng.standard_normal(dim)
        rho_targ = rng.standard_normal(dim)
    else:
        drifts = [random_operator(0.4) - 0.1j * np.eye(dim) for _ in range(drift_count)]
        unsymmetrised = [random_operator(0.3) for _ in range(nctrls)]
        controls = [(control + control.conj().T) / 2 for control in unsymmetrised]
        rho_init = rng.standard_normal(dim) + 1j * rng.standard_normal(dim)
        rho_targ = rng.standard_normal(dim) + 1j * rng.standard_normal(dim)
    resp_ops = [random_operator(0.05) for _ in range(nctrls)] if bsiegert else []

    def stored(matrix: np.ndarray):
        # The storage the problem asks for
        if storage == 'dense':
            return matrix
        if storage == 'csc':
            return sps.csc_matrix(matrix)
        if storage == 'np.matrix':
            return np.asmatrix(matrix)
        if storage == 'csr_array':
            return sps.csr_array(matrix)
        if storage == 'csc_array':
            return sps.csc_array(matrix)
        raise ValueError(f'unknown storage {storage!r}')

    # The control structure optimcon would leave, with the fields the engine reads
    control = {
        'pulse_dt': rng.uniform(0.05, 0.2, nsteps),
        'pulse_ntpts': nsteps,
        'integrator': 'rectangle',
        'dead_time': 0,
        'keyholes': [None] * nsteps,
        'method': method,
        'plotting': [],
        'steady': False,
        'phase_cycle': np.zeros((1, 0)),
        'fid_type': 'terminal',
        'traj_pen': [],
    }
    if bsiegert:
        control['bsiegert'] = True
        control['resp_ops'] = [stored(resp_op) for resp_op in resp_ops]
    spin_system = _batch_spin_system(formalism)
    spin_system['control'] = control
    return {
        'spin_system': spin_system,
        'drifts': [stored(drift) for drift in drifts],
        'controls': [stored(control_op) for control_op in controls],
        'waveform': rng.uniform(-2.0, 2.0, (nctrls, nsteps)),
        'rho_init': rho_init,
        'rho_targ': rho_targ,
    }


def _with_method(problem: dict, method: str) -> dict:
    """The problem with its optimisation method set, which picks the Hessian's off-diagonal arm."""

    # The method field alone
    problem['spin_system']['control']['method'] = method
    return problem


def _features_bss_on() -> dict:
    """The features_bss.m problem with the Bloch-Siegert gate open: fifty steps, two channels."""

    # The gate is read from the control structure
    problem = _features_bss_problem()
    problem['spin_system']['control']['bsiegert'] = True
    return problem


def _step_log(monkeypatch) -> list:
    """Replace step() by a spy that records each call's generator dimension and time-step sign, then steps."""

    # Every call appends (dimension, sign) to the list the caller reads
    calls: list = []
    real_step = step_module.step

    def recording_step(spin_system, generator, rho, time_step, *args, **kwargs):
        # Note the call, then step as usual
        calls.append((generator.shape[0], int(np.sign(time_step))))
        return real_step(spin_system, generator, rho, time_step, *args, **kwargs)

    monkeypatch.setattr(step_module, 'step', recording_step)
    return calls


def _aux_step_counts(calls: list, dim: int) -> tuple[int, int, int]:
    """step() calls on auxiliary matrices: the gradient's (2 dim, forward), the Hessian's forward and backward."""

    # The trajectories and the Newton chain step at dim, so only auxiliary vectors step at 2 dim or 3 dim
    return calls.count((2 * dim, 1)), calls.count((3 * dim, 1)), calls.count((2 * dim, -1))


def _per_step_counts(problem: dict, n_outputs: GrapeOutputs) -> tuple[int, int, int]:
    """The auxiliary step() calls the per-step path makes: one per unfrozen coordinate, and the Hessian's."""

    # Unfrozen coordinates for the gradient, every (n, k, j) and every (n, k) for the Hessian
    nctrls, nsteps = problem['waveform'].shape
    freeze = problem['spin_system']['control'].get('freeze')
    unfrozen = nctrls * nsteps
    if freeze is not None and np.size(freeze) > 0:
        unfrozen = int(np.count_nonzero(~np.asarray(freeze, dtype=bool)))
    if n_outputs == GrapeOutputs.HESSIAN:
        return unfrozen, nsteps * nctrls**2, nsteps * nctrls
    return unfrozen, 0, 0


def _both_paths(monkeypatch, call) -> dict:
    """A whole call as it runs, then with the per-step path forced by a dimension gate that no case passes.

    Returns, for each path, the answer, the step() calls as (dimension,
    time-step sign), the messages step() reported, and the warnings raised.
    """

    # step() and its reports, noted for both runs
    calls = _step_log(monkeypatch)
    reports: list = []
    monkeypatch.setattr(step_module, 'report', lambda spin_system, message: reports.append(message))

    # The call on each path, every warning recorded
    runs: dict = {}
    for path in ('batched', 'per_step'):
        calls.clear()
        reports.clear()
        with monkeypatch.context() as patch, warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            if path == 'per_step':
                patch.setattr(grape_liouv_module, '_BATCH_MAX_DIM', 0)
            answer = call()
        runs[path] = {
            'answer': answer,
            'calls': list(calls),
            'reports': list(reports),
            'warnings': [str(record.message) for record in caught if record.category is not PendingDeprecationWarning],
        }
    return runs


def _engine_dtypes(monkeypatch) -> list:
    """Wrap the engine so that the dtype of every vector it hands back is noted, in order."""

    # Every batch's dtypes go to the list the caller reads
    dtypes: list = []
    real_engine = grape_liouv_module._batched_aux_steps

    def noting_engine(problems, block_parts, dim, traj):
        # Note each batch's dtypes, then hand the batch on
        for first, vectors in real_engine(problems, block_parts, dim, traj):
            dtypes.extend(vector.dtype for vector in vectors)
            yield first, vectors

    monkeypatch.setattr(grape_liouv_module, '_batched_aux_steps', noting_engine)
    return dtypes


def _same_answers(first: tuple, second: tuple) -> bool:
    """Whether two grape_liouv answers are the same bytes: forward trajectory, fidelity, gradient and Hessian."""

    # Unwrap the trajectory dictionary, then compare part by part
    for first_part, second_part in zip(first, second, strict=True):
        if isinstance(first_part, dict):
            first_part, second_part = first_part['forward'], second_part['forward']
        if first_part is None or second_part is None:
            if first_part is not second_part:
                return False
            continue
        if type(first_part) is not type(second_part):
            return False
        first_array, second_array = np.asarray(first_part), np.asarray(second_part)
        if (first_array.dtype, first_array.shape) != (second_array.dtype, second_array.shape):
            return False
        if first_array.tobytes() != second_array.tobytes():
            return False
    return True


# Whole calls that reach every arm the batch serves: the problem, the fidelity type and the output level
_WHOLE_CALLS = {
    'zeeman-liouv, real, gradient': (lambda: _traj_problem('zeeman-liouv', 'rectangle'), 'real', GrapeOutputs.GRADIENT),
    'zeeman-liouv, imag, penalty': (
        lambda: _traj_problem('zeeman-liouv', 'rectangle', 'terminal', True),
        'imag',
        GrapeOutputs.GRADIENT,
    ),
    'zeeman-wavef, square, average, penalty': (
        lambda: _traj_problem('zeeman-wavef', 'rectangle', 'average', True),
        'square',
        GrapeOutputs.GRADIENT,
    ),
    'sphten-liouv, Bloch-Siegert, non-Hermitian': (
        lambda: _synthetic_problem(non_hermitian=True),
        'real',
        GrapeOutputs.GRADIENT,
    ),
    'features_bss, fifty steps': (_features_bss_on, 'real', GrapeOutputs.GRADIENT),
    'steady state': (_steady_problem, 'square', GrapeOutputs.GRADIENT),
    'keyhole, first order': (lambda: _keyhole_problem('zeeman-liouv'), 'real', GrapeOutputs.GRADIENT),
    'freeze mask, newton': (
        lambda: _with_method(_frozen_traj_problem('zeeman-liouv', 'rectangle', _FREEZE.copy()), 'newton'),
        'square',
        GrapeOutputs.HESSIAN,
    ),
    'newton, real': (
        lambda: _with_method(_traj_problem('zeeman-liouv', 'rectangle'), 'newton'),
        'real',
        GrapeOutputs.HESSIAN,
    ),
    'goodwin, square': (
        lambda: _with_method(_traj_problem('zeeman-liouv', 'rectangle'), 'goodwin'),
        'square',
        GrapeOutputs.HESSIAN,
    ),
    'random csc, three controls, newton': (
        lambda: _batch_problem(1, 7, 3, 9, storage='csc', method='newton'),
        'square',
        GrapeOutputs.HESSIAN,
    ),
    'random dense, goodwin': (lambda: _batch_problem(2, 12, 2, 10, method='goodwin'), 'real', GrapeOutputs.HESSIAN),
    'random, two drifts, Bloch-Siegert': (
        lambda: _batch_problem(3, 5, 2, 8, drift_count=2, bsiegert=True),
        'imag',
        GrapeOutputs.GRADIENT,
    ),
    'random np.matrix, newton': (
        lambda: _batch_problem(4, 6, 2, 6, storage='np.matrix', method='newton'),
        'real',
        GrapeOutputs.HESSIAN,
    ),
    'random dissipative, goodwin': (
        lambda: _batch_problem(5, 6, 2, 8, dissipative=True, method='goodwin'),
        'real',
        GrapeOutputs.HESSIAN,
    ),
    'random dissipative, newton': (
        lambda: _batch_problem(6, 6, 2, 8, dissipative=True, method='newton'),
        'square',
        GrapeOutputs.HESSIAN,
    ),
    'random zeeman-wavef, goodwin': (
        lambda: _batch_problem(7, 4, 2, 7, formalism='zeeman-wavef', method='goodwin'),
        'square',
        GrapeOutputs.HESSIAN,
    ),
    'random csc, dimension 40, newton': (
        lambda: _batch_problem(8, 40, 2, 4, storage='csc', method='newton'),
        'real',
        GrapeOutputs.HESSIAN,
    ),
}


@pytest.mark.filterwarnings('ignore:the matrix subclass:PendingDeprecationWarning')
@pytest.mark.parametrize('case', list(_WHOLE_CALLS))
def test_a_whole_call_gives_the_per_step_bytes_and_steps_no_auxiliary_vector(monkeypatch, case):
    """Every output is the per-step path's bytes, and only that path steps an auxiliary vector.

    The dissipative problems' auxiliary vectors come back from the batch
    narrowed to real, as step() narrows them, so the real arm runs end to end.
    """

    # The problem, and the auxiliary step() calls the per-step path makes for it
    build, fidelity_type, n_outputs = _WHOLE_CALLS[case]
    problem = build()
    problem['spin_system']['control']['return_traj'] = True
    dim = np.asarray(problem['rho_init']).shape[0]

    # Both paths, with the dtype of every vector the batch hands back noted
    dtypes = _engine_dtypes(monkeypatch)
    runs = _both_paths(monkeypatch, lambda: _traj_call(problem, fidelity_type, n_outputs))
    batched, per_step = runs['batched'], runs['per_step']
    assert len(dtypes) == sum(_per_step_counts(problem, n_outputs))
    if 'dissipative' in case:
        assert np.dtype(np.float64) in dtypes

    # The same bytes, by two routes, and the same reports and warnings from step()
    assert _same_answers(batched['answer'], per_step['answer'])
    assert _aux_step_counts(batched['calls'], dim) == (0, 0, 0)
    assert _aux_step_counts(per_step['calls'], dim) == _per_step_counts(problem, n_outputs)
    assert batched['reports'] == per_step['reports']
    assert batched['warnings'] == per_step['warnings']

    # And not trivially: the derivatives are live
    assert np.any(batched['answer'][2] != 0)
    if n_outputs == GrapeOutputs.HESSIAN:
        assert np.any(batched['answer'][3] != 0)


@pytest.mark.parametrize('n_outputs', [GrapeOutputs.GRADIENT, GrapeOutputs.HESSIAN], ids=['gradient', 'hessian'])
def test_the_dimension_gate_batches_128_and_leaves_129_to_step(monkeypatch, n_outputs):
    """At dimension 128 the batch runs and at 129 the per-step code does; each gives the other's bytes."""

    # One control over two intervals, dense, on each side of the gate
    calls = _step_log(monkeypatch)
    for dim in (128, 129):
        problem = _batch_problem(9, dim, 1, 2, method='newton')
        calls.clear()
        as_gated = _traj_call(problem, 'real', n_outputs)
        gated_counts = _aux_step_counts(calls, dim)

        # The other path: the gate closed below 128, or opened above 129
        with monkeypatch.context() as patch:
            patch.setattr(grape_liouv_module, '_BATCH_MAX_DIM', 1000 if dim > 128 else 0)
            calls.clear()
            other_path = _traj_call(problem, 'real', n_outputs)
            other_counts = _aux_step_counts(calls, dim)

        # The batch at 128, step() at 129, and the same bytes either way
        per_step_counts = _per_step_counts(problem, n_outputs)
        assert gated_counts == ((0, 0, 0) if dim == 128 else per_step_counts)
        assert other_counts == (per_step_counts if dim == 128 else (0, 0, 0))
        assert _same_answers(as_gated, other_path)


@pytest.mark.parametrize('n_outputs', [GrapeOutputs.GRADIENT, GrapeOutputs.HESSIAN], ids=['gradient', 'hessian'])
def test_a_gpu_run_leaves_every_auxiliary_vector_to_step(monkeypatch, n_outputs):
    """'gpu' in sys.enable sends each auxiliary vector through step() as before, under either backend.

    step() is made to keep its arrays on the host, so that the flag can be
    raised where no GPU is; the answers are then the host path's bytes.
    """

    # The host answer, batched
    monkeypatch.setattr(step_module, 'to_gpu', lambda array: array)
    problem = _with_method(_traj_problem('zeeman-liouv', 'rectangle'), 'newton')
    calls = _step_log(monkeypatch)
    host = _traj_call(problem, 'real', n_outputs)
    assert _aux_step_counts(calls, 2) == (0, 0, 0)

    # 'gpu' in sys.enable: every auxiliary vector through step()
    calls.clear()
    problem['spin_system']['sys']['enable'] = ['gpu']
    flagged = _traj_call(problem, 'real', n_outputs)
    assert _aux_step_counts(calls, 2) == _per_step_counts(problem, n_outputs)
    assert _same_answers(flagged, host)

    # The flag raised and the GPU backend active, as a forced-GPU run leaves both: the same
    calls.clear()
    _activate_gpu_backend(monkeypatch, 'gpu-named host backend')
    backend = _traj_call(problem, 'real', n_outputs)
    assert _aux_step_counts(calls, 2) == _per_step_counts(problem, n_outputs)
    assert _same_answers(backend, host)


@pytest.mark.parametrize('backend', ['gpu-named host backend', 'cupy'])
@pytest.mark.parametrize('n_outputs', [GrapeOutputs.GRADIENT, GrapeOutputs.HESSIAN], ids=['gradient', 'hessian'])
def test_under_a_gpu_backend_the_gate_reads_the_spin_system_so_a_host_one_batches(monkeypatch, n_outputs, backend):
    """In a GPU session a spin system without 'gpu' keeps its arrays on the host, so its auxiliary vectors take the
    batch, and the answers are the bytes the CPU backend gives."""

    # The answer under the CPU backend, batched
    problem = _with_method(_traj_problem('zeeman-liouv', 'rectangle'), 'newton')
    assert problem['spin_system']['sys']['enable'] == []
    calls = _step_log(monkeypatch)
    host = _traj_call(problem, 'real', n_outputs)
    assert _aux_step_counts(calls, 2) == (0, 0, 0)

    # The same spin system in a GPU session: batched too, with the same bytes
    calls.clear()
    _activate_gpu_backend(monkeypatch, backend)
    in_session = _traj_call(problem, 'real', n_outputs)
    assert _aux_step_counts(calls, 2) == (0, 0, 0)
    assert _same_answers(in_session, host)


@pytest.mark.parametrize('storage', ['csr_array', 'csc_array'])
@pytest.mark.parametrize('n_outputs', [GrapeOutputs.GRADIENT, GrapeOutputs.HESSIAN], ids=['gradient', 'hessian'])
def test_operators_the_direct_layout_does_not_cover_go_through_step(monkeypatch, storage, n_outputs):
    """Operators held as scipy sparse arrays leave every auxiliary vector to step(), with the per-step bytes.

    Arithmetic keeps a sparse array a sparse array, which the direct layout
    leaves to sps.bmat; index arrays of int64 would not survive it, since
    scipy narrows them to int32 when it builds the sums.
    """

    # A small problem in the storage the direct layout leaves to sps.bmat
    problem = _batch_problem(10, 5, 2, 4, storage=storage, method='newton')
    runs = _both_paths(monkeypatch, lambda: _traj_call(problem, 'square', n_outputs))

    # Both runs took the per-step path, and agree
    per_step_counts = _per_step_counts(problem, n_outputs)
    assert _aux_step_counts(runs['batched']['calls'], 5) == per_step_counts
    assert _aux_step_counts(runs['per_step']['calls'], 5) == per_step_counts
    assert _same_answers(runs['batched']['answer'], runs['per_step']['answer'])


@pytest.mark.parametrize('n_outputs', [GrapeOutputs.GRADIENT, GrapeOutputs.HESSIAN], ids=['gradient', 'hessian'])
def test_an_all_zero_state_is_left_to_step_which_reports_it_and_hands_back_zeros(monkeypatch, n_outputs):
    """A zero initial state is valid: step() reports each zero vector and hands it back; the derivatives are zero."""

    # Nothing to propagate forwards
    problem = _with_method(_traj_problem('zeeman-liouv', 'rectangle'), 'newton')
    problem['rho_init'] = np.zeros(2)
    runs = _both_paths(monkeypatch, lambda: _traj_call(problem, 'real', n_outputs))
    batched, per_step = runs['batched'], runs['per_step']

    # The per-step path on both runs, step()'s reports alike, and exact zeros, not NaN
    assert _aux_step_counts(batched['calls'], 2) == _per_step_counts(problem, n_outputs)
    assert batched['reports'] == per_step['reports']
    assert 'WARNING: all-zero state received' in batched['reports']
    assert _same_answers(batched['answer'], per_step['answer'])
    assert np.array_equal(batched['answer'][2], np.zeros((2, _TRAJ_NSTEPS)))


def _long_interval_problem() -> dict:
    """Three states, two strong controls driven weakly, and a middle interval a hundred times the others.

    The controls' columns sum to 30 and the waveform is about 0.01, so the
    trajectories' generators stay near the drift's size while each auxiliary
    matrix carries a whole control. Over the long interval step() needs over
    150 substeps for an auxiliary vector and about 10 for a trajectory; the
    drift relaxes, so no state grows to need more than 32 Taylor terms.
    """

    # A relaxing Hermitian drift, controls scaled to a 1-norm of 30, a weak waveform, one long interval
    problem = _batch_problem(11, 3, 2, 5, method='newton')
    drift = problem['drifts'][0]
    problem['drifts'] = [(drift + drift.conj().T) / 2 - 0.3j * np.eye(3)]
    problem['controls'] = [30 * control / _one_norm(control) for control in problem['controls']]
    problem['waveform'] = 0.01 * problem['waveform']
    problem['spin_system']['control']['pulse_dt'] = np.array([0.1, 0.1, 10.0, 0.1, 0.1])
    return problem


@pytest.mark.parametrize('n_outputs', [GrapeOutputs.GRADIENT, GrapeOutputs.HESSIAN], ids=['gradient', 'hessian'])
def test_an_interval_past_100_substeps_is_left_to_step_after_the_batches_before_it(monkeypatch, n_outputs):
    """Over 100 substeps, where step() reports, the per-step code answers, with its reports, even after earlier batches.

    The Hessian's case is the one a Hessian batch without a fallback raised on.
    """

    # The batches of the early intervals finish before the long one is reached
    problem = _long_interval_problem()
    monkeypatch.setattr(grape_liouv_module, '_BATCH_MAX_COST', 150)
    real_engine = grape_liouv_module._batched_aux_steps
    engine_runs: list = []

    def counting_engine(problems, block_parts, dim, traj):
        # Count the batches each engine call yields before it returns or falls back
        yielded = 0
        try:
            for batch in real_engine(problems, block_parts, dim, traj):
                yielded = yielded + 1
                yield batch
        except grape_liouv_module._BatchFallback:
            engine_runs.append((yielded, 'fallback'))
            raise
        engine_runs.append((yielded, 'done'))

    monkeypatch.setattr(grape_liouv_module, '_batched_aux_steps', counting_engine)
    runs = _both_paths(monkeypatch, lambda: _traj_call(problem, 'real', n_outputs))
    batched, per_step = runs['batched'], runs['per_step']

    # The gradient's engine call, and the Hessian's forward one, finished batches, then fell back
    assert len(engine_runs) == (2 if n_outputs == GrapeOutputs.HESSIAN else 1)
    assert all(yielded >= 1 and outcome == 'fallback' for yielded, outcome in engine_runs)

    # step() answered every auxiliary vector, reported each long one, and the bytes agree
    nctrls = 2
    long_ones = nctrls + (nctrls**2 + nctrls if n_outputs == GrapeOutputs.HESSIAN else 0)
    assert _aux_step_counts(batched['calls'], 3) == _per_step_counts(problem, n_outputs)
    assert batched['reports'] == per_step['reports']
    assert len(batched['reports']) == long_ones
    assert all(
        re.fullmatch(r'WARNING: 1\d\d substeps required, consider using evolution\(\) here\.', message)
        for message in batched['reports']
    )
    assert _same_answers(batched['answer'], per_step['answer'])


def _row_control_problem() -> dict:
    """Eight states and a control whose only nonzero row is its first: its columns sum to 300, its rows to 2400.

    The gradient's and the Hessian's forward auxiliary matrices carry the
    control, and need about 15 substeps over each 0.1 interval; the Hessian's
    backward ones carry its conjugate transpose, whose first column sums to
    2400, and need about 120. Only the backward vectors are past step()'s 100.
    """

    # A weakly driven row control beside a small Hermitian one, on equal intervals
    problem = _batch_problem(12, 8, 2, 5, method='newton')
    row_control = np.zeros((8, 8), dtype=complex)
    row_control[0, :] = 300.0
    problem['controls'][0] = row_control
    problem['waveform'] = 0.001 * problem['waveform']
    problem['spin_system']['control']['pulse_dt'] = np.full(5, 0.1)
    return problem


def test_the_hessian_backward_vectors_fall_back_after_every_forward_batch_has_finished(monkeypatch):
    """A fallback in the last engine call, after every forward batch was stored, still gives the per-step bytes.

    The per-step loop then overwrites, entry by entry, whatever the forward
    batches stored, and the gradient keeps its batched columns.
    """

    # Several forward batches, then the backward call's first batch falls back
    problem = _row_control_problem()
    monkeypatch.setattr(grape_liouv_module, '_BATCH_MAX_COST', 600)
    real_engine = grape_liouv_module._batched_aux_steps
    engine_runs: list = []

    def counting_engine(problems, block_parts, dim, traj):
        # Count the problems each engine call hands back before it returns or falls back
        handed_back = 0
        try:
            for first, vectors in real_engine(problems, block_parts, dim, traj):
                handed_back = handed_back + len(vectors)
                yield first, vectors
        except grape_liouv_module._BatchFallback:
            engine_runs.append((len(problems), handed_back, 'fallback'))
            raise
        engine_runs.append((len(problems), handed_back, 'done'))

    monkeypatch.setattr(grape_liouv_module, '_batched_aux_steps', counting_engine)
    runs = _both_paths(monkeypatch, lambda: _traj_call(problem, 'square', GrapeOutputs.HESSIAN))
    batched, per_step = runs['batched'], runs['per_step']

    # The gradient and the forward call finished; the backward call fell back at once
    nsteps, nctrls = 5, 2
    assert engine_runs == [
        (nsteps * nctrls, nsteps * nctrls, 'done'),
        (nsteps * nctrls**2, nsteps * nctrls**2, 'done'),
        (nsteps * nctrls, 0, 'fallback'),
    ]

    # The gradient batched, the Hessian's vectors all through step(), its long ones reported, and the bytes agree
    assert _aux_step_counts(batched['calls'], 8) == (0, nsteps * nctrls**2, nsteps * nctrls)
    assert batched['reports'] == per_step['reports']
    assert len(batched['reports']) == nsteps
    assert _same_answers(batched['answer'], per_step['answer'])


def test_an_auxiliary_vector_past_the_substep_limit_meets_step_s_refusal(monkeypatch):
    """An auxiliary step past 1e4 substeps meets step()'s refusal, as on the per-step path; the trajectories step."""

    # A control of 1-norm 3e5 driven at about 1e-6: the trajectories take one substep, the auxiliary vectors 15,000
    problem = _batch_problem(13, 3, 1, 3)
    problem['controls'] = [3e5 * problem['controls'][0] / _one_norm(problem['controls'][0])]
    problem['waveform'] = 1e-6 * problem['waveform']
    problem['spin_system']['control']['pulse_dt'] = np.full(3, 0.1)
    _traj_call(problem, 'real', GrapeOutputs.FIDELITY)

    # Refused on both paths
    with pytest.raises(ValueError, match=_STEP_GUARD_MESSAGE):
        _traj_call(problem, 'real', GrapeOutputs.GRADIENT)
    monkeypatch.setattr(grape_liouv_module, '_BATCH_MAX_DIM', 0)
    with pytest.raises(ValueError, match=_STEP_GUARD_MESSAGE):
        _traj_call(problem, 'real', GrapeOutputs.GRADIENT)


def _gain_problem() -> dict:
    """The two-state trajectory problem with gain on its third interval: the state grows by e^100 across it.

    One drift per interval, the third with a gain of 770 per unit time over
    0.13: step() takes about 51 substeps there, and the late ones need over 32
    Taylor terms, on the trajectories and on the auxiliary vectors alike.
    """

    # Six drifts, the third with gain on the first state
    problem = _traj_problem('zeeman-liouv', 'rectangle')
    drift = problem['drifts'][0].astype(complex)
    gain = drift + np.diag([770j, 0])
    problem['drifts'] = [drift, drift, gain, drift, drift, drift]
    return problem


def test_a_taylor_series_past_32_terms_is_left_to_step_which_warns(monkeypatch):
    """Where step() warns of more than 32 terms, the per-step code answers, and every warning is the per-step path's."""

    # Both paths on the gain problem
    problem = _gain_problem()
    runs = _both_paths(monkeypatch, lambda: _traj_call(problem, 'real', GrapeOutputs.GRADIENT))
    batched, per_step = runs['batched'], runs['per_step']

    # step() answered every auxiliary vector and warned alike
    taylor = [message for message in batched['warnings'] if 'loss of accuracy in the Taylor series' in message]
    assert _aux_step_counts(batched['calls'], 2) == _per_step_counts(problem, GrapeOutputs.GRADIENT)
    assert batched['warnings'] == per_step['warnings']
    assert _same_answers(batched['answer'], per_step['answer'])

    # The trajectories alone, with every coordinate frozen, warn less: the auxiliary vectors warned too
    problem['spin_system']['control']['freeze'] = np.ones((2, _TRAJ_NSTEPS), dtype=bool)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        _traj_call(problem, 'real', GrapeOutputs.GRADIENT)
    trajectories_only = [str(record.message) for record in caught if 'loss of accuracy' in str(record.message)]
    assert 0 < len(trajectories_only) < len(taylor)


def test_a_fully_frozen_pulse_gives_the_batch_nothing_and_a_zero_gradient(monkeypatch):
    """With every coordinate frozen the batch has no vector to propagate, and returns the zero columns."""

    # Every coordinate frozen, and the engine call noted
    problem = _frozen_traj_problem('zeeman-liouv', 'rectangle', np.ones((2, _TRAJ_NSTEPS), dtype=bool))
    real_engine = grape_liouv_module._batched_aux_steps
    engine_calls: list = []

    def noting_engine(problems, block_parts, dim, traj):
        # Note how many problems the engine was handed, then run it
        engine_calls.append(len(problems))
        yield from real_engine(problems, block_parts, dim, traj)

    monkeypatch.setattr(grape_liouv_module, '_batched_aux_steps', noting_engine)
    runs = _both_paths(monkeypatch, lambda: _traj_call(problem, 'real', GrapeOutputs.GRADIENT))

    # The batch was handed nothing, and both paths give exact zeros
    assert engine_calls == [0]
    assert _same_answers(runs['batched']['answer'], runs['per_step']['answer'])
    assert np.array_equal(runs['batched']['answer'][2], np.zeros((2, _TRAJ_NSTEPS)))


@pytest.mark.parametrize(
    'variant', ['Bloch-Siegert', 'plain', 'frozen', 'penalty', 'dense'], ids=lambda variant: variant.lower()
)
def test_the_batched_gradient_hands_back_the_columns_the_per_step_worker_does(variant):
    """The batched rectangle gradient returns the parfor's list over the worker, pair for pair, byte for byte."""

    # The call site's broadcast, with a generator, a forward column and a backward column of its own for every step
    rng = np.random.default_rng(_AUX_RNG_SEED + 5)
    broadcast = list(_rect_broadcast())
    nsteps = broadcast[9].shape[1]
    dim = broadcast[5].size
    broadcast[2] = [broadcast[2][0] + 1e5 * (n + 1) * broadcast[3][n % 2] for n in range(nsteps)]
    broadcast[6] = rng.standard_normal((dim, nsteps + 1)) + 1j * rng.standard_normal((dim, nsteps + 1))
    broadcast[7] = rng.standard_normal((dim, nsteps + 1)) + 1j * rng.standard_normal((dim, nsteps + 1))

    # The variant
    if variant == 'plain':
        broadcast[10] = False
        broadcast[11] = None
    elif variant == 'frozen':
        frozen = np.zeros((2, nsteps), dtype=bool)
        frozen[0, 1] = frozen[1, 4] = True
        broadcast[14] = frozen
    elif variant == 'penalty':
        broadcast[12] = True
        broadcast[13] = rng.standard_normal((dim, nsteps + 1)) + 1j * rng.standard_normal((dim, nsteps + 1))
    elif variant == 'dense':
        broadcast[2] = [generator.toarray() for generator in broadcast[2]]
        broadcast[3] = [control.toarray() for control in broadcast[3]]
        broadcast[11] = [resp_op.toarray() for resp_op in broadcast[11]]

    # Pair for pair, byte for byte, and not trivially
    columns = grape_liouv_module._grape_liouv_rect_grad_batched(nsteps, *broadcast)
    expected = [_grape_liouv_rect_grad_algorithm(n, *broadcast) for n in range(nsteps)]
    assert len(columns) == nsteps
    for (grad_col, pen_col), (expected_grad, expected_pen) in zip(columns, expected, strict=True):
        assert _same_vector(grad_col, expected_grad)
        assert (pen_col is None and expected_pen is None) or _same_vector(pen_col, expected_pen)
    assert sum(np.count_nonzero(grad_col) for grad_col, _ in columns) == 2 * nsteps - (2 if variant == 'frozen' else 0)


@pytest.mark.parametrize('method', ['newton', 'goodwin'])
def test_the_batched_hessian_stores_every_derivative_the_per_step_loop_stores(monkeypatch, method):
    """fwd_dP, bwd_dP and fwd_d2P hold, entry by entry, what the per-step loop stores, each pair in the .m's order.

    The symmetrised Hessian cannot tell fwd_d2P[k][j] from fwd_d2P[j][k], so
    the order is held here, on three distinct controls, at the containers.
    """

    # Three distinct controls, so that every ordered pair is a different direction
    problem = _batch_problem(14, 5, 3, 6, method=method)
    real_batched = grape_liouv_module._grape_liouv_hess_derivatives_batched
    real_per_step = grape_liouv_module._grape_liouv_hess_derivatives_per_step
    compared: list = []
    ordered: list = []

    def comparing_batched(fwd_dP, bwd_dP, fwd_d2P, *operands):
        # The batch fills the call's containers; the per-step loop fills fresh ones from the same operands
        real_batched(fwd_dP, bwd_dP, fwd_d2P, *operands)
        nsteps, nctrls = operands[-2], operands[-1]
        loop_fwd_dP = [[None] * nsteps for _ in range(nctrls)]
        loop_bwd_dP = [[None] * nsteps for _ in range(nctrls)]
        loop_fwd_d2P = [[[None] * nsteps for _ in range(nctrls)] for _ in range(nctrls)]
        real_per_step(loop_fwd_dP, loop_bwd_dP, loop_fwd_d2P, *operands)

        # Every entry at once, before the Goodwin arm rewrites the containers
        for k in range(nctrls):
            for n in range(nsteps):
                compared.append(_same_vector(fwd_dP[k][n], loop_fwd_dP[k][n]))
                compared.append(_same_vector(bwd_dP[k][n], loop_bwd_dP[k][n]))
                for j in range(nctrls):
                    compared.append(_same_vector(fwd_d2P[k][j][n], loop_fwd_d2P[k][j][n]))
                    ordered.append(k == j or not np.array_equal(fwd_d2P[k][j][n], fwd_d2P[j][k][n]))

    monkeypatch.setattr(grape_liouv_module, '_grape_liouv_hess_derivatives_batched', comparing_batched)
    _traj_call(problem, 'real', GrapeOutputs.HESSIAN)

    # Every entry alike, and the order of each pair visible
    assert len(compared) == 6 * 3 * (2 + 3) and all(compared)
    assert all(ordered)


@pytest.mark.parametrize('environment', ['SPINTROPY_SERIAL=1', 'SPINTROPY_WORKER=1'])
def test_the_batch_runs_inside_a_worker_and_in_serial_mode_alike(monkeypatch, environment):
    """A case in an ensemble() worker, where parfor is serial, is batched as a serial client's is, to its bytes."""

    # The serial client's answer, batched
    problem = _with_method(_traj_problem('zeeman-liouv', 'rectangle'), 'newton')
    calls = _step_log(monkeypatch)
    reference = _traj_call(problem, 'real', GrapeOutputs.HESSIAN)

    # The same call in the environment named
    name, value = environment.split('=')
    monkeypatch.setenv('SPINTROPY_SERIAL', '0')
    monkeypatch.setenv(name, value)
    calls.clear()
    answer = _traj_call(problem, 'real', GrapeOutputs.HESSIAN)
    assert _aux_step_counts(calls, 2) == (0, 0, 0)
    assert _same_answers(answer, reference)


@needs_a_pool
def test_the_batch_and_the_per_step_gradient_across_a_pool_give_the_same_bytes(monkeypatch):
    """With a pool, the batch in the client and the per-step worker's parfor across the pool agree to the last bit."""

    # The batch, with a pool available
    monkeypatch.setenv('SPINTROPY_SERIAL', '0')
    problem = _synthetic_problem(non_hermitian=True)
    batched = _call(problem, GrapeOutputs.GRADIENT)

    # The per-step worker across the pool, by a gate that no case passes
    with monkeypatch.context() as patch:
        patch.setattr(grape_liouv_module, '_BATCH_MAX_DIM', 0)
        pooled = _call(problem, GrapeOutputs.GRADIENT)

    # And the serial client
    monkeypatch.setenv('SPINTROPY_SERIAL', '1')
    serial = _call(problem, GrapeOutputs.GRADIENT)
    assert _same_answers(batched, pooled)
    assert _same_answers(batched, serial)


@pytest.mark.parametrize('dim, nsteps', [(9, 40), (16, 30)])
def test_the_goodwin_stack_built_once_gives_the_bytes_of_the_stack_built_at_every_step(monkeypatch, dim, nsteps):
    """The Hessian with each control's derivatives stacked once is the Hessian with them stacked at every (n, k, j).

    The stack is used, not passed over: it is built for both controls. The
    square fidelity carries both parts of each complex Hessian entry into the
    answer. On this numpy and BLAS the product with a strided prefix of a
    stack, in place of its contiguous copy, differed in the last bit for one
    prefix length in every size tried at dimension 16 and up, and at dimension
    9 from 20 columns, and in none at dimension 2 or 4 (measured on random
    vectors).
    """

    # The Goodwin Hessian with the stack built once, each stack noted
    problem = _batch_problem(15, dim, 2, nsteps, method='goodwin')
    real_stack = grape_liouv_module._goodwin_fwd_stack
    stacks: list = []

    def noting_stack(vectors):
        # Note what the helper hands back, then hand it on
        stacks.append(real_stack(vectors))
        return stacks[-1]

    monkeypatch.setattr(grape_liouv_module, '_goodwin_fwd_stack', noting_stack)
    once = _traj_call(problem, 'square', GrapeOutputs.HESSIAN)
    assert len(stacks) == 2 and all(stack is not None for stack in stacks)

    # The same call stacking anew at every (n, k, j)
    monkeypatch.setattr(grape_liouv_module, '_goodwin_fwd_stack', lambda vectors: None)
    every_step = _traj_call(problem, 'square', GrapeOutputs.HESSIAN)
    assert _same_answers(once, every_step)
    assert np.any(once[3] != 0)


@pytest.mark.parametrize(
    'members',
    [
        'complex',
        'real',
        'one real among complex',
        'last one shorter',
        'one column of shape (n, 1)',
        'rows of shape (1, n)',
        'one list',
    ],
)
def test_the_goodwin_stack_is_built_only_where_its_prefixes_are_the_stacks_of_the_prefixes(members):
    """Uniform 1-D arrays give np.column_stack's array, whose contiguous prefixes stack the prefixes; others give None.

    The per-step stacking never stacks the last vector, and a leading block of
    columns takes its own vectors' dtype, so a stack of anything less uniform
    could change an array or raise where the stacking at each step does not.
    Rows of shape (1, n), all alike, are joined end to end by np.column_stack,
    so the first columns of their stack are not the stack of the first rows.
    """

    # Seven vectors of one kind, or with one exception at its place
    rng = np.random.default_rng(_AUX_RNG_SEED + 3)
    vectors = [rng.standard_normal(5) + 1j * rng.standard_normal(5) for _ in range(7)]
    if members == 'real':
        vectors = [vector.real.copy() for vector in vectors]
    elif members == 'one real among complex':
        vectors[0] = vectors[0].real.copy()
    elif members == 'last one shorter':
        vectors[-1] = vectors[-1][:4].copy()
    elif members == 'one column of shape (n, 1)':
        vectors[2] = vectors[2].reshape(5, 1)
    elif members == 'rows of shape (1, n)':
        vectors = [vector.reshape(1, 5) for vector in vectors]
    elif members == 'one list':
        vectors[3] = list(vectors[3])
    stack = grape_liouv_module._goodwin_fwd_stack(vectors)

    # Uniform arrays: the stack and every contiguous prefix are what np.column_stack gives
    if members in ('complex', 'real'):
        assert _same_vector(stack, np.column_stack(vectors)) and stack.flags.c_contiguous
        for n in range(1, len(vectors)):
            prefix = np.ascontiguousarray(stack[:, :n])
            assert _same_vector(prefix, np.column_stack(vectors[:n])) and prefix.flags.c_contiguous
        return

    # Anything else: no stack, and the reason it would not do
    assert stack is None
    if members == 'one real among complex':
        assert np.column_stack(vectors[:1]).dtype != np.column_stack(vectors).dtype
    if members == 'last one shorter':
        np.column_stack(vectors[:-1])
        with pytest.raises(ValueError):
            np.column_stack(vectors)
    if members == 'rows of shape (1, n)':
        assert np.ascontiguousarray(np.column_stack(vectors)[:, :2]).shape != np.column_stack(vectors[:2]).shape
