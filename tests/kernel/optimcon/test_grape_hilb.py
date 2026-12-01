"""`grape_hilb`'s Bloch-Siegert gate, against the MATLAB golden and an independent reference.

Target: src/spintropy/kernel/optimcon/grape_hilb.py

Three sites of `grape_hilb.m` carry the gate: one pulls `control.bsiegert` and
the response operators, one adds `waveform(k,n)^2*resp_ops{k}` to the interval
Hamiltonian, and one pulls the derivative direction through the same map as
`controls{k}+2*waveform(k,n)*resp_ops{k}`. Nothing below is asserted against
`grape_hilb`'s own arithmetic.

**The shipped derivative test is a weak oracle and is deliberately not used.**
Under MATLAB R2025b, a dropped factor of two in the engine moves the three
gradient entries `examples/fundamentals/derivative_tests/difdiff_bs_rect.m`
probes by 3.6e-10, 1.4e-09 and 5.7e-10 relative, against its own 5e-6
threshold. It passes with the factor missing.

Three independent references are used instead.

**MATLAB, through the golden dump.** The oracle ran `features_bss.m`'s
system -- one proton at a 1 MHz Larmor frequency, driven at 0.2 of it, one
transverse 5e4 Hz `Lx` offset, the example's own deterministic guess -- under
MATLAB R2025b, Spinach at `03c62c4e`, and printed the fidelity and the whole
2x50 gradient to 17 figures with `control.bsiegert` both true and false. Those
numbers are transcribed below. They come from `grape_liouv`, the
*Liouville*-space engine, because that is the formalism `features_bss.m` uses;
the same physics reaches `grape_hilb` through the state normalisation the two
formalisms differ by, and that ratio was measured rather than assumed.
**Measured: it is 2, to 2e-8, on every one of the 102 numbers involved -- a
fidelity and a 2x50 gradient -- and in both gate states.** The constant is the
ratio of the two state normalisations: `Lz` is scaled to unit spectral norm
here against unit 2-norm of the spherical-tensor coefficient vector there,
`(||Lz||_F/||Lz||_2)**2` is `2.0000000000000004`, and `grape_hilb`, given both
states re-normalised to unit Frobenius norm, reproduces the Liouville golden
with **no constant at all**: 1.2e-11 (gate on) and 4.3e-11 (gate off) on the
fidelity, 1.2e-10 on the gradient in both states. Agreement after the halving
is 1.2e-11 on the fidelity and 1.2e-10 on the gradient, relative to
`max|grad|`; the tolerances below are set from it.

**An independent Hilbert-space propagation.** `scipy.linalg.expm` on the
explicit generator `drift + sum_k w_k C_k + sum_k w_k^2 R_k`, stepped by hand,
with centred finite differences of it for the gradient. Measured at a step of
10 rad/s, the analytic gradient matches that finite difference to 2.1e-11
relative.

**The diagonal of the interval generator.** `drift`, `Lx` and `Ly` are purely
off-diagonal for one spin, so in this system the Bloch-Siegert term is the
*only* contribution to the diagonal of `H{n}`. It can therefore be read off
exactly rather than inferred, which is what `test_grape_hilb_bss_generator_term`
does.

Every test in this file but `test_grape_hilb_bss_resp_ops_are_indexed_per_channel`
gives both channels the *same* response operator, exactly as `features_bss.m`
does, so that test alone tells `resp_ops[k]` from `resp_ops[0]`.

The section at the end of this file checks `fid_type='average'` and `traj_pen`
against identities rather than against `grape_hilb`'s own arithmetic: an `expm`
propagation and centred differences of it for both integrators, the mean of
truncated-pulse terminal fidelities, the node-mean of the expectation value, and
a penalty equal to the target that cancels the averaged fidelity exactly through
keyholes. MATLAB R2026a references come from two MATLAB probes on hand-built
problems with no `create()`, the second through keyholes.
"""

from __future__ import annotations

import importlib
import pickle

import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse as sps

from conftest import needs_a_pool
from _device_standin import DeviceArray, install_device_backend
from spintropy import GrapeOutputs, grape_hilb, hdot, pauli
from spintropy.kernel.optimcon.grape_hilb import _grape_hilb_rect_prop_algorithm

# features_bss.m: sys.magnet is set so that the proton Larmor frequency is 1 MHz
LARMOR = 2 * np.pi * 1e6

# inter.basefrqs(1) = -spin('1H')*magnet, and the transmitter sits on resonance
OMEGA_SPIN = -LARMOR
OMEGA_CARRIER = -LARMOR

# bss_ops.m for a spin addressed by its own channel: the never-resonant term alone
BSS_COEFF = 1.0 / (2.0 * (OMEGA_SPIN + OMEGA_CARRIER))

# control.pwr_levels = 0.2*abs(basefrqs(1)), control.pulse_dt = 8*pi/pwr/50
PWR_LEVEL = 0.2 * abs(OMEGA_SPIN)
NSTEPS = 50
NCTRLS = 2

# The example's deliberately transverse offset ensemble, one member, Hz
OFFSET_HZ = 5e4

# MATLAB fidelities from the golden dump, Liouville space, 17 figures
ML_FIDELITY_ON = 8.12527024739031906e-02
ML_FIDELITY_OFF = 7.94650867104611941e-02

# The Liouville-to-Hilbert state normalisation ratio, measured on all 102 numbers
ML_NORMALISATION = 2.0

# Tolerances, all set from the measurements quoted in the module docstring
FIDELITY_RTOL = 1e-09
GRADIENT_RTOL = 1e-08
GENERATOR_RTOL = 1e-14
FD_STEP = 10.0

# MATLAB gradients from the same golden, rows are control channels
# fmt: off
ML_GRAD_ON = np.array(
    [
        [
            -5.37811377370291466e-08, -5.26674596001578446e-08, -4.98878032261396087e-08, -4.54926065879656399e-08,
            -3.95916943285656914e-08, -3.23564584948115966e-08, -2.40194726569931809e-08, -1.48711118839812724e-08,
            -5.25284653226629058e-09, 4.45298289764414800e-09, 1.38369190383437761e-08, 2.24794535050093624e-08,
            2.99709310197423581e-08, 3.59335368073515253e-08, 4.00443266151758519e-08, 4.20579900379403612e-08,
            4.18278122419466519e-08, 3.93231456921398346e-08, 3.46416520100452367e-08, 2.80146527801097588e-08,
            1.98041600706792990e-08, 1.04905569640571715e-08, 6.50467182924215379e-10, -9.07492359622710912e-09,
            -1.80199875752831828e-08, -2.55411972253318539e-08, -3.10671677924528703e-08, -3.41484728749149962e-08,
            -3.45029039111013615e-08, -3.20515507668355603e-08, -2.69411925778077547e-08, -1.95490801498401193e-08,
            -1.04673007523215877e-08, -4.65528792182874971e-10, 9.56699546987347738e-09, 1.86970984597958676e-08,
            2.60353719172058256e-08, 3.08282129367565843e-08, 3.25448124849448093e-08, 3.09488517129906486e-08,
            2.61449090333858542e-08, 1.85911014350713000e-08, 9.07233406075918609e-09, -1.36740604323544549e-09,
            -1.15303174593284706e-08, -2.01988739646271603e-08, -2.62849425725602635e-08, -2.89761504579395144e-08,
            -2.78595855527692538e-08, -2.30032941832680970e-08,
        ],
        [
            3.92790208813592906e-07, 3.79851145106991035e-07, 3.53969602676873635e-07, 3.15194097892294515e-07,
            2.64122317305159659e-07, 2.01952274331848737e-07, 1.30508606549683375e-07, 5.22373237423555769e-08,
            -2.98369591005998346e-08, -1.12195899636382866e-07, -1.90956940095101287e-07, -2.62047193527545013e-07,
            -3.21418008191621460e-07, -3.65292559695556486e-07, -3.90434572982068684e-07, -3.94422051933394874e-07,
            -3.75906096140340610e-07, -3.34831983787076919e-07, -2.72598205956246933e-07, -1.92129552764913318e-07,
            -9.78431114085741544e-08, 4.50855862140570458e-09, 1.08124664856702565e-07, 2.05570733716857422e-07,
            2.89304652811498714e-07, 3.52284528867661895e-07, 3.88614959461684387e-07, 3.94176284078985048e-07,
            3.67172809612488039e-07, 3.08532693646076444e-07, 2.22095715814225857e-07, 1.14536713262726863e-07,
            -5.00759527145177619e-09, -1.25612904925798220e-07, -2.35513416013455912e-07, -3.23253489966962109e-07,
            -3.78942779979538705e-07, -3.95482899445249618e-07, -3.69615151706581951e-07, -3.02636543278656391e-07,
            -2.00648974238860827e-07, -7.42458130073362038e-08, 6.24001513332205328e-08, 1.93007655973010989e-07,
            3.01093405223391462e-07, 3.72109976139927388e-07, 3.95546549775784447e-07, 3.66688446592258338e-07,
            2.87736595287606534e-07, 1.68040760137425158e-07,
        ],
    ]
)

ML_GRAD_OFF = np.array(
    [
        [
            -4.73440304864749370e-08, -4.55709836345048198e-08, -4.20498059919445516e-08, -3.68621145221728025e-08,
            -3.01567340467993425e-08, -2.21507240528137540e-08, -1.31271632695717871e-08, -3.42925240914449807e-09,
            6.54955668398508278e-09, 1.63794953206720919e-08, 2.56123121253287500e-08, 3.38025462436547539e-08,
            4.05314512257774483e-08, 4.54324431697682378e-08, 4.82166241379013447e-08, 4.86966560530088559e-08,
            4.68070662813971545e-08, 4.26189901997333959e-08, 3.63474324028630177e-08, 2.83493847781723264e-08,
            1.91115935099959422e-08, 9.22741959254758270e-09, -6.36929986193818107e-10, -9.78555249407183845e-09,
            -1.75430910828122337e-08, -2.33087546293947879e-08, -2.66099085643956239e-08, -2.71503861552949533e-08,
            -2.48483991201022376e-08, -1.98591361203828401e-08, -1.25779039454499526e-08, -3.62101680348161166e-09,
            6.21646234079579277e-09, 1.60246897718200046e-08, 2.48606999639136738e-08, 3.18411763567912053e-08,
            3.62375328519595420e-08, 3.75629660814742390e-08, 3.56406104123521387e-08, 3.06426708323315250e-08,
            2.30925639149565061e-08, 1.38256365362165554e-08, 3.90872598744761772e-09, -5.47577030604686905e-09,
            -1.31701705722741959e-08, -1.81902140611196589e-08, -1.98630404016593742e-08, -1.79343315979879065e-08,
            -1.26263750509115295e-08, -4.63369734351351580e-09,
        ],
        [
            3.93804854727249702e-07, 3.81200642176490642e-07, 3.55643254485338204e-07, 3.17168296384719122e-07,
            2.66360275600050689e-07, 2.04404354406682245e-07, 1.33113318859230325e-07, 5.49230491576097438e-08,
            -2.71495103149898256e-08, -1.09590521170235426e-07, -1.88518135705278656e-07, -2.59855892070342936e-07,
            -3.19546980766212587e-07, -3.63801786195430124e-07, -3.89366851496244374e-07, -3.93799177076086983e-07,
            -3.75725945843735764e-07, -3.35066843079753371e-07, -2.73194616481460875e-07, -1.93009905657337303e-07,
            -9.89090983966488009e-08, 3.37065265390178878e-09, 1.07036998952306689e-07, 2.04655615874103468e-07,
            2.88675417982449070e-07, 3.52036244870770465e-07, 3.88815730708086595e-07, 3.94859984455499721e-07,
            3.68334066930983120e-07, 3.10124855851301632e-07, 2.24032347136184785e-07, 1.16696898877346539e-07,
            -2.77020211277036301e-09, -1.23457754891333406e-07, -2.33598327763687837e-07, -3.21718761937693905e-07,
            -3.77895709134858036e-07, -3.94984439652116230e-07, -3.69670442032347251e-07, -3.03190825896774671e-07,
            -2.01589990558221457e-07, -7.54131295858208041e-08, 6.11992333499667524e-08, 1.91976836102809960e-07,
            3.00422853667573571e-07, 3.71951347481545597e-07, 3.95990797369545460e-07, 3.67749757775598648e-07,
            2.89345365462742783e-07, 1.70047630688554747e-07,
        ],
    ]
)
# fmt: on


@pytest.fixture(autouse=True)
def _serial_parfor(monkeypatch):
    """Keep the engine's parfor sites in this process, except where a test says otherwise."""

    # A pool would fork eight workers for fifty 2x2 propagators
    monkeypatch.setenv('SPINTROPY_SERIAL', '1')


def _bss_system(bsiegert):
    """Build features_bss.m's system in Hilbert space, with the gate in the requested state."""

    # One spin-1/2: Lx, Ly and Lz at half the Pauli matrices
    spin_ops = pauli(2)

    # bss_ops.m builds the response operator as a real multiple of Lz
    resp_op = (BSS_COEFF * spin_ops['z']).tocsc()

    # The example's timing grid: fifty equal intervals of a 4-turn drive
    pulse_dt = np.full(NSTEPS, 8.0 * np.pi / PWR_LEVEL / NSTEPS)

    # control.operators = {Lx, Ly} on the proton channel
    controls = [spin_ops['x'], spin_ops['y']]

    # One member of the transverse offset ensemble, added to a zero drift
    drifts = [(2 * np.pi * OFFSET_HZ * spin_ops['x']).tocsc()]

    # The example's deterministic guess, scaled by the power level as ensemble.m does
    guess = np.vstack([np.linspace(0.1, 0.5, NSTEPS), 0.05 * np.ones(NSTEPS)])
    waveform = PWR_LEVEL * guess

    # Source and target states, each normalised to unit spectral norm
    rho_init = spin_ops['z'].toarray() / np.linalg.norm(spin_ops['z'].toarray(), 2)
    rho_targ = spin_ops['x'].toarray() / np.linalg.norm(spin_ops['x'].toarray(), 2)

    # The minimal control structure the engine reads
    spin_system = {
        'sys': {'output': 'hush', 'enable': [], 'disable': []},
        'tols': {'liouv_zero': 1e-14, 'small_matrix': 64, 'dense_matrix': 0.5, 'prop_chop': 1e-10},
        'bas': {'formalism': 'zeeman-hilb'},
        'control': {
            'pulse_dt': pulse_dt,
            'pulse_ntpts': NSTEPS,
            'integrator': 'rectangle',
            'keyholes': [None] * NSTEPS,
            'dead_time': 0,
            'method': 'lbfgs',
            'plotting': [],
            'resp_ops': [resp_op, resp_op],
            'fid_type': 'terminal',
            'traj_pen': [],
        },
    }

    # An absent flag is the state every pre-Bloch-Siegert caller is in
    if bsiegert is not None:
        spin_system['control']['bsiegert'] = bsiegert

    return spin_system, drifts, controls, waveform, rho_init, rho_targ


def test_the_dead_time_step_and_the_hooks_see_the_callers_output_setting(monkeypatch):
    """`grape_hilb` hushes only ss_parfor; the .m hushes the whole object before these three calls."""

    step_module = importlib.import_module('spintropy.kernel.step')
    seen = []

    def recording_step(spin_system, _generator, rho, _time_step):
        seen.append(('step', spin_system['sys']['output']))
        return rho

    def recording_hook(name):
        def hook(spin_system, _drift, rho):
            seen.append((name, spin_system['sys']['output']))
            return rho

        return hook

    monkeypatch.setattr(step_module, 'step', recording_step)
    spin_system, drifts, controls, waveform, rho_init, rho_targ = _bss_system(None)
    spin_system['sys']['output'] = 'console'
    spin_system['control']['dead_time'] = 1e-3
    spin_system['control']['prefix'] = recording_hook('prefix')
    spin_system['control']['suffix'] = recording_hook('suffix')
    grape_hilb(spin_system, drifts, controls, waveform, rho_init, rho_targ, 'real', n_outputs=GrapeOutputs.FIDELITY)
    assert seen == [('step', 'console'), ('prefix', 'console'), ('suffix', 'console')]


def _run(bsiegert, n_outputs=GrapeOutputs.GRADIENT):
    """Run the engine on the Bloch-Siegert system and hand back fidelity and gradient."""

    # Assemble the problem and evaluate it
    spin_system, drifts, controls, waveform, rho_init, rho_targ = _bss_system(bsiegert)
    _, fidelity, grad, _ = grape_hilb(
        spin_system, drifts, controls, waveform, rho_init, rho_targ, 'real', n_outputs=n_outputs
    )
    return fidelity, grad


def _reference_fidelity(drifts, controls, resp_ops, waveform, pulse_dt, rho_init, rho_targ, bss_on):
    """Propagate the density matrix by explicit matrix exponentials, independently of the engine."""

    # Start at the source state
    rho = rho_init

    # Walk the timing grid one interval at a time
    for n in range(waveform.shape[1]):
        # Interval generator: drift, then the linear controls, then the response terms
        ham = drifts[0].toarray().astype(complex)
        for k in range(waveform.shape[0]):
            ham = ham + waveform[k, n] * controls[k].toarray()
        if bss_on:
            for k in range(waveform.shape[0]):
                ham = ham + waveform[k, n] ** 2 * resp_ops[k].toarray()

        # Sandwich the state with the interval propagator
        prop = sla.expm(-1j * ham * pulse_dt[n])
        rho = prop @ rho @ prop.conj().T

    # Project onto the target, target on the conjugated side as the engine does
    return float(np.real(hdot(rho_targ, rho)))


def test_grape_hilb_bss_generator_term():
    """The gate must add waveform(k,n)^2*resp_ops{k} to the interval generator, and only that."""

    # Assemble the problem and the stripped object the worker body receives
    spin_system, drifts, controls, waveform, _, _ = _bss_system(True)
    resp_ops = spin_system['control']['resp_ops']
    ss_parfor = {
        'sys': dict(spin_system['sys']),
        'tols': spin_system['tols'],
        'bas': {'formalism': spin_system['bas']['formalism']},
    }
    pulse_dt = spin_system['control']['pulse_dt']

    # Check a spread of time slices rather than only the first
    for n in (0, 1, NSTEPS // 2, NSTEPS - 1):
        # Run the worker body with the gate open and shut
        ham_on, _ = _grape_hilb_rect_prop_algorithm(
            n, ss_parfor, drifts, 1, controls, NCTRLS, waveform, pulse_dt, True, resp_ops
        )
        ham_off, _ = _grape_hilb_rect_prop_algorithm(
            n, ss_parfor, drifts, 1, controls, NCTRLS, waveform, pulse_dt, False, None
        )
        ham_on = np.asarray(ham_on.todense() if sps.issparse(ham_on) else ham_on)
        ham_off = np.asarray(ham_off.todense() if sps.issparse(ham_off) else ham_off)

        # The drift and both controls are off-diagonal here, so the response term stands alone
        expected = sum(waveform[k, n] ** 2 * BSS_COEFF for k in range(NCTRLS)) * np.array([0.5, -0.5])
        assert np.allclose(np.diag(ham_on), expected, rtol=GENERATOR_RTOL, atol=0), (
            f'slice {n}: generator diagonal {np.diag(ham_on)} is not the response term {expected}'
        )

        # Nothing else may move: the gate is additive and touches no other element
        assert np.allclose(ham_on - np.diag(np.diag(ham_on)), ham_off, rtol=GENERATOR_RTOL, atol=0), (
            f'slice {n}: the gate changed the off-diagonal part of the generator'
        )

        # And with the gate shut the diagonal must be empty
        assert np.array_equal(np.diag(ham_off), np.zeros(2)), (
            f'slice {n}: the generator carries a response term with the gate shut'
        )


def test_grape_hilb_bss_fidelity_matches_matlab():
    """Fidelity must match the MATLAB golden in both gate states."""

    # Run the engine with the gate open and shut
    fid_on, _ = _run(True, GrapeOutputs.FIDELITY)
    fid_off, _ = _run(False, GrapeOutputs.FIDELITY)

    # Compare against the golden, halved by the state normalisation
    for label, value, target in (('on', fid_on, ML_FIDELITY_ON), ('off', fid_off, ML_FIDELITY_OFF)):
        error = abs(value / ML_NORMALISATION - target) / abs(target)
        assert error < FIDELITY_RTOL, f'gate {label}: fidelity {value / 2!r} against MATLAB {target!r}, rel {error:.3e}'

    # The gate must actually change the answer, or nothing above is a test of it
    assert abs(fid_on - fid_off) / abs(fid_off) > 1e-03, 'the Bloch-Siegert gate made no difference to the fidelity'


def test_grape_hilb_bss_gradient_matches_matlab():
    """The whole 2x50 gradient must match the MATLAB golden in both gate states."""

    # Run the engine with the gate open and shut
    _, grad_on = _run(True)
    _, grad_off = _run(False)

    # Compare every entry, scaled by the largest, as the arrays cross zero
    for label, value, target in (('on', grad_on, ML_GRAD_ON), ('off', grad_off, ML_GRAD_OFF)):
        error = np.max(np.abs(value / ML_NORMALISATION - target)) / np.max(np.abs(target))
        assert error < GRADIENT_RTOL, f'gate {label}: gradient departs from MATLAB by {error:.3e} of max|grad|'

    # The response term reaches the gradient twice, so the two must differ
    change = np.max(np.abs(grad_on - grad_off)) / np.max(np.abs(grad_off))
    assert change > 1e-03, 'the Bloch-Siegert gate made no difference to the gradient'


def test_grape_hilb_bss_gradient_finite_difference():
    """The analytic gradient must match centred differences of an independent propagation."""

    # Assemble the problem with the gate open
    spin_system, drifts, controls, waveform, rho_init, rho_targ = _bss_system(True)
    resp_ops = spin_system['control']['resp_ops']
    pulse_dt = spin_system['control']['pulse_dt']

    # Evaluate the engine's own answer
    _, fidelity, grad, _ = grape_hilb(
        spin_system, drifts, controls, waveform, rho_init, rho_targ, 'real', n_outputs=GrapeOutputs.GRADIENT
    )

    # The independent propagation must agree with the engine's fidelity first
    reference = _reference_fidelity(drifts, controls, resp_ops, waveform, pulse_dt, rho_init, rho_targ, True)
    assert abs(fidelity - reference) / abs(reference) < FIDELITY_RTOL, (
        f'engine fidelity {fidelity!r} against explicit exponentiation {reference!r}'
    )

    # Difference that independent propagation, one waveform element at a time
    grad_ref = np.zeros(waveform.shape)
    for k in range(NCTRLS):
        for n in range(NSTEPS):
            wf_plus = waveform.copy()
            wf_minus = waveform.copy()
            wf_plus[k, n] = wf_plus[k, n] + FD_STEP
            wf_minus[k, n] = wf_minus[k, n] - FD_STEP
            fid_plus = _reference_fidelity(drifts, controls, resp_ops, wf_plus, pulse_dt, rho_init, rho_targ, True)
            fid_minus = _reference_fidelity(drifts, controls, resp_ops, wf_minus, pulse_dt, rho_init, rho_targ, True)
            grad_ref[k, n] = (fid_plus - fid_minus) / (2 * FD_STEP)

    # The factor of two in the derivative direction is what this measures
    error = np.max(np.abs(grad - grad_ref)) / np.max(np.abs(grad_ref))
    assert error < GRADIENT_RTOL, f'analytic gradient departs from finite differences by {error:.3e} of max|grad|'


def test_grape_hilb_bss_resp_ops_are_indexed_per_channel():
    """Each channel must take its OWN response operator, at both of the two sites that read one."""

    # features_bss.m gives both channels the same operator, which makes resp_ops[k] and resp_ops[0] agree
    spin_system, drifts, controls, waveform, rho_init, rho_targ = _bss_system(True)
    resp_ops = [spin_system['control']['resp_ops'][0], 3 * spin_system['control']['resp_ops'][1]]
    spin_system['control']['resp_ops'] = resp_ops
    pulse_dt = spin_system['control']['pulse_dt']

    # The stripped object the worker body receives
    ss_parfor = {
        'sys': dict(spin_system['sys']),
        'tols': spin_system['tols'],
        'bas': {'formalism': spin_system['bas']['formalism']},
    }

    # The forward generator: channel one now weighs three times channel zero on the diagonal
    for n in (0, NSTEPS // 2, NSTEPS - 1):
        ham_on, _ = _grape_hilb_rect_prop_algorithm(
            n, ss_parfor, drifts, 1, controls, NCTRLS, waveform, pulse_dt, True, resp_ops
        )
        ham_on = np.asarray(ham_on.todense() if sps.issparse(ham_on) else ham_on)
        expected = (waveform[0, n] ** 2 + 3 * waveform[1, n] ** 2) * BSS_COEFF * np.array([0.5, -0.5])
        assert np.allclose(np.diag(ham_on), expected, rtol=GENERATOR_RTOL, atol=0), (
            f'slice {n}: generator diagonal {np.diag(ham_on)} is not the per-channel response term {expected}'
        )

    # The derivative direction reads the same index, and only the gradient can see that
    _, fidelity, grad, _ = grape_hilb(
        spin_system, drifts, controls, waveform, rho_init, rho_targ, 'real', n_outputs=GrapeOutputs.GRADIENT
    )

    # The independent propagation indexes per channel too, so it must agree on the fidelity first
    reference = _reference_fidelity(drifts, controls, resp_ops, waveform, pulse_dt, rho_init, rho_targ, True)
    assert abs(fidelity - reference) / abs(reference) < FIDELITY_RTOL, (
        f'engine fidelity {fidelity!r} against explicit exponentiation {reference!r}'
    )

    # Difference that propagation one waveform element at a time, as the finite-difference test does
    grad_ref = np.zeros(waveform.shape)
    for k in range(NCTRLS):
        for n in range(NSTEPS):
            wf_plus = waveform.copy()
            wf_minus = waveform.copy()
            wf_plus[k, n] = wf_plus[k, n] + FD_STEP
            wf_minus[k, n] = wf_minus[k, n] - FD_STEP
            fid_plus = _reference_fidelity(drifts, controls, resp_ops, wf_plus, pulse_dt, rho_init, rho_targ, True)
            fid_minus = _reference_fidelity(drifts, controls, resp_ops, wf_minus, pulse_dt, rho_init, rho_targ, True)
            grad_ref[k, n] = (fid_plus - fid_minus) / (2 * FD_STEP)

    # A resp_ops[0] in deriv_op would put channel zero's operator on channel one's derivative
    error = np.max(np.abs(grad - grad_ref)) / np.max(np.abs(grad_ref))
    assert error < GRADIENT_RTOL, f'analytic gradient departs from finite differences by {error:.3e} of max|grad|'


def test_grape_hilb_bss_absent_flag_is_off():
    """An absent control.bsiegert must read as off rather than raise, and must not read resp_ops."""

    # Every caller that predates the gate is in exactly this state
    spin_system, drifts, controls, waveform, rho_init, rho_targ = _bss_system(None)
    assert 'bsiegert' not in spin_system['control'], 'the absent-flag case must not set the flag'

    # Remove the response operators too: an unguarded read would raise KeyError
    del spin_system['control']['resp_ops']

    # The engine must run and must give the gate-shut answer
    _, fidelity, _, _ = grape_hilb(
        spin_system, drifts, controls, waveform, rho_init, rho_targ, 'real', n_outputs=GrapeOutputs.FIDELITY
    )
    error = abs(fidelity / ML_NORMALISATION - ML_FIDELITY_OFF) / abs(ML_FIDELITY_OFF)
    assert error < FIDELITY_RTOL, f'absent flag gave {fidelity / 2!r}, not the gate-shut MATLAB value'


def test_grape_hilb_bss_trapezium_has_no_gate():
    """`grape_hilb.m` gates only the rectangle path, so the trapezium branch must ignore resp_ops."""

    # Build a trapezium problem: one more waveform column than there are intervals
    spin_system, drifts, controls, waveform, rho_init, rho_targ = _bss_system(True)
    spin_system['control']['integrator'] = 'trapezium'
    spin_system['control']['pulse_dt'] = spin_system['control']['pulse_dt'][:-1]
    spin_system['control']['keyholes'] = [None] * (NSTEPS - 1)

    # The gate is on, and the trapezium branch must still run: its broadcast is unextended
    _, fid_on, _, _ = grape_hilb(
        spin_system, drifts, controls, waveform, rho_init, rho_targ, 'real', n_outputs=GrapeOutputs.FIDELITY
    )

    # The same problem with the gate off must give the identical number
    spin_system['control']['bsiegert'] = False
    _, fid_off, _, _ = grape_hilb(
        spin_system, drifts, controls, waveform, rho_init, rho_targ, 'real', n_outputs=GrapeOutputs.FIDELITY
    )
    assert fid_on == fid_off, 'the trapezium branch responded to control.bsiegert, which upstream never gates'


def test_grape_hilb_bss_broadcast_survives_a_worker(monkeypatch):
    """resp_ops cannot reach a worker through ss_parfor, so it must survive the broadcast instead."""

    # The stripped object the workers receive carries sys, tols and bas only
    spin_system, drifts, controls, waveform, rho_init, rho_targ = _bss_system(True)
    resp_ops = spin_system['control']['resp_ops']

    # Pickling is what the parallel path does to every broadcast element
    revived = pickle.loads(pickle.dumps((True, resp_ops)))
    assert revived[0] is True, 'the gate flag did not survive pickling'
    assert np.array_equal(revived[1][0].toarray(), resp_ops[0].toarray()), 'resp_ops did not survive pickling'

    # Run the engine on both parfor paths and demand the same answer
    monkeypatch.setenv('SPINTROPY_SERIAL', '1')
    _, fid_serial, grad_serial, _ = grape_hilb(
        spin_system, drifts, controls, waveform, rho_init, rho_targ, 'real', n_outputs=GrapeOutputs.GRADIENT
    )
    monkeypatch.setenv('SPINTROPY_SERIAL', '0')
    _, fid_parallel, grad_parallel, _ = grape_hilb(
        spin_system, drifts, controls, waveform, rho_init, rho_targ, 'real', n_outputs=GrapeOutputs.GRADIENT
    )
    assert fid_serial == fid_parallel, 'the two parfor paths disagree on the fidelity'
    assert np.array_equal(grad_serial, grad_parallel), 'the two parfor paths disagree on the gradient'


# ---------------------------------------------------------------------------
# Time-averaged fidelity and trajectory penalties
# ---------------------------------------------------------------------------

# Spin-1/2 operators written out, so the MATLAB probe and this file build the same matrices
TRAJ_SX = np.array([[0, 1], [1, 0]], dtype=complex) / 2
TRAJ_SY = np.array([[0, -1j], [1j, 0]], dtype=complex) / 2
TRAJ_SZ = np.array([[1, 0], [0, -1]], dtype=complex) / 2

# Six unequal intervals, and waveforms for the two integrators, as in the MATLAB probe
TRAJ_NSTEPS = 6
TRAJ_PULSE_DT = np.array([0.11, 0.07, 0.13, 0.09, 0.12, 0.08])
# fmt: off
TRAJ_WAVE_RECT = np.array([[2.0, -1.5,  3.1, 0.7, -2.2,  1.4],
                           [0.9,  2.6, -1.1, 1.8,  0.5, -2.9]])
TRAJ_WAVE_TRAP = np.array([[2.0, -1.5,  3.1, 0.7, -2.2,  1.4, 0.6],
                           [0.9,  2.6, -1.1, 1.8,  0.5, -2.9, 1.3]])
# fmt: on

# Tolerances, each set from the measurement quoted beside the test that uses it
TRAJ_VALUE_RTOL = 1e-12
TRAJ_FD_STEP = 1e-5
TRAJ_FD_RTOL = 1e-7
TRAJ_MATLAB_RTOL = 1e-11
TRAJ_CANCEL_ATOL = 1e-13

# MATLAB R2026a, Spinach 47e537e4, grape_hilb.m on the probe's problem. Keys are
# (integrator, fid_type, fidelity_type, penalty on); values are the fidelity and the
# gradient with one row per control channel. The penalty is {0.5*eye(2)+S.x, 0.3*S.y}.
# fmt: off
MATLAB_TRAJ = {
    ('rectangle', 'terminal', 'real', True): (
        0.084295676207697595,
        [
            [0.02990732672581438, 0.01816665184823949, 0.029882313633530524, 0.01724952402753214,
             0.01627966310450749, 0.004487482242175305],
            [-0.020440815174355597, -0.004205866231395385, 0.008890457948157925, 0.01653651782289197,
             0.03329895350594869, 0.028626318726487743],
        ],
    ),
    ('rectangle', 'average', 'square', False): (
        0.070176265021826847,
        [
            [0.02103219594491278, 0.011205177418897018, 0.01764280887985812, 0.007940873998804505,
             0.005506112768897816, 0.0017933713321416924],
            [0.005706415121580995, 0.00486106345903019, 0.009550610643585417, 0.006994355040552739,
             0.0073232520729594065, 0.0023410555767248804],
        ],
    ),
    ('rectangle', 'average', 'square', True): (
        -0.06410490937889661,
        [
            [0.012613738211202383, 0.008079068123948563, 0.016240957127047134, 0.009253592412999473,
             0.00684582901836015, 0.0027881837457276316],
            [-0.04581547416703352, -0.022446171303540097, -0.02957521628592348, -0.010540952152905656,
             -0.008873866023760868, -0.0036026968943145303],
        ],
    ),
    ('trapezium', 'terminal', 'real', True): (
        0.0017391188476676561,
        [
            [0.015480782308822376, 0.025097327145800853, 0.024713520455354583, 0.02365447034612403,
             0.01611840893941557, 0.009074762063026116, 0.0016051763245690286],
            [-0.008363396281815847, -0.00869064523384501, 0.005127600337261368, 0.016496893730498487,
             0.02805803634363751, 0.03472604163803823, 0.0159459959847231],
        ],
    ),
    ('trapezium', 'average', 'square', False): (
        0.027464066551264484,
        [
            [0.006505218284394637, 0.009874019133339525, 0.009162743440065157, 0.0077310430922382664,
             0.004049351551561111, 0.0023336903910269697, 0.0006298824819881855],
            [0.003978009378942771, 0.006841455046930471, 0.0071301033399635005, 0.007546453634545508,
             0.004882130237915623, 0.002877644850273527, 0.0006944135327448144],
        ],
    ),
    ('trapezium', 'average', 'square', True): (
        -0.083888732811489827,
        [
            [0.0025217272540775625, 0.005996390946385432, 0.007709378609890948, 0.00875049579920253,
             0.00561960204675571, 0.004549518009232691, 0.0014559816150919811],
            [-0.02279074961708249, -0.03450654430219206, -0.02846347826277644, -0.02390938740471716,
             -0.015768868464619543, -0.010327328836621633, -0.00255022449193367],
        ],
    ),
}
# fmt: on

# The second probe: the same problem with keyholes {2} and {4} = @(rho)diag(diag(rho)), for the
# 'average' 'square' fidelity with the penalty on. Keys are the integrator
# fmt: off
MATLAB_TRAJ_KEYHOLES = {
    'rectangle': (
        0.032554916716051319,
        [
            [0.0031063580015469683, -0.0005423068903348509, 0.004194653191994194, -0.0006207898509858383,
             0.00024862115289743135, 0.0009637401356827008],
            [-0.009822255243163998, -0.0010010969785702512, -0.01104319991174802, -0.00010240773419605229,
             -0.0166382716710733, -0.005939430506765484],
        ],
    ),
    'trapezium': (
        0.029332624862341741,
        [
            [0.0008324464430702327, 0.0008792284735999308, 0.001472858544663968, 0.0015532215197010973,
             0.0009101748971666905, 0.002845826838976617, 0.001040161362722859],
            [-0.004377080579415026, -0.004713886784683241, -0.005954919515940668, -0.005669694617097249,
             -0.011499594543011186, -0.014850192539362412, -0.0037180245865639687],
        ],
    ),
}
# fmt: on


def _traj_problem(integrator, fid_type='terminal', with_pen=False, keyholes=None):
    """The MATLAB probe's Hilbert-space problem, as the engine receives it."""

    # Drift generators: one for the rectangle, two different ones for the trapezium
    if integrator == 'rectangle':
        drifts = [1.7 * TRAJ_SZ + 0.4 * TRAJ_SX]
        waveform = TRAJ_WAVE_RECT.copy()
    else:
        drifts = [1.7 * TRAJ_SZ + 0.4 * TRAJ_SX, 1.2 * TRAJ_SZ - 0.3 * TRAJ_SY]
        waveform = TRAJ_WAVE_TRAP.copy()
    controls = [TRAJ_SX, TRAJ_SY]

    # A Hermitian source and a non-Hermitian target, so the imaginary overlap is not zero
    rho_init = TRAJ_SZ.copy()
    rho_targ = TRAJ_SX + 1j * TRAJ_SY

    # Two penalty operators, the second sparse, so the engine has to sum and densify
    traj_pen = [0.5 * np.eye(2) + TRAJ_SX, sps.csc_matrix(0.3 * TRAJ_SY)] if with_pen else []

    # The control structure optimcon would leave, with the fields the engine reads
    control = {
        'pulse_dt': TRAJ_PULSE_DT.copy(),
        'pulse_ntpts': waveform.shape[1],
        'integrator': integrator,
        'dead_time': 0,
        'keyholes': [None] * TRAJ_NSTEPS if keyholes is None else keyholes,
        'method': 'lbfgs',
        'plotting': [],
        'phase_cycle': np.zeros((1, 0)),
        'fid_type': fid_type,
        'traj_pen': traj_pen,
    }

    # Control-control commutators for the trapezium, as optimcon precomputes them
    if integrator == 'trapezium':
        control['cc_comm'] = [[a @ b - b @ a for b in controls] for a in controls]
        control['cc_comm_idx'] = np.array([[np.linalg.norm(c, 1) < 1e-14 for c in row] for row in control['cc_comm']])

    # The minimal spin system the engine reads
    spin_system = {
        'sys': {'output': 'hush', 'enable': [], 'disable': []},
        'tols': {'liouv_zero': 1e-14, 'small_matrix': 64, 'dense_matrix': 0.5, 'prop_chop': 1e-14},
        'bas': {'formalism': 'zeeman-hilb'},
        'control': control,
    }
    return spin_system, drifts, controls, waveform, rho_init, rho_targ


def _traj_run(problem, fidelity_type, n_outputs=GrapeOutputs.GRADIENT, waveform=None):
    """Call the engine on a _traj_problem tuple, optionally with a substitute waveform."""

    # Unpack the problem and evaluate it
    spin_system, drifts, controls, wave, rho_init, rho_targ = problem
    return grape_hilb(
        spin_system,
        drifts,
        controls,
        wave if waveform is None else waveform,
        rho_init,
        rho_targ,
        fidelity_type,
        n_outputs=n_outputs,
    )


def _traj_reference_nodes(integrator, drifts, controls, waveform, pulse_dt, rho_init):
    """Density matrices at nodes 1..N by explicit matrix exponentials, independently of the engine."""

    # Start at the source state
    rho = np.asarray(rho_init, dtype=complex)
    nodes = []

    # Walk the timing grid one interval at a time
    for n in range(len(pulse_dt)):
        # Interval generator: piecewise-constant, or the two-point Lie quadrature of the .m
        left = drifts[n % len(drifts)] + sum(waveform[k, n] * controls[k] for k in range(len(controls)))
        if integrator == 'rectangle':
            ham = left
        else:
            right = drifts[(n + 1) % len(drifts)] + sum(waveform[k, n + 1] * controls[k] for k in range(len(controls)))
            ham = (left + right) / 2 + 1j * pulse_dt[n] * (left @ right - right @ left) / 12

        # Sandwich the state with the interval propagator
        prop = sla.expm(-1j * ham * pulse_dt[n])
        rho = prop @ rho @ prop.conj().T
        nodes.append(rho)
    return nodes


def _traj_reference_objective(problem, fidelity_type, waveform=None):
    """The trajectory objective of grape_hilb.m, rebuilt from _traj_reference_nodes."""

    # Propagate the problem independently
    spin_system, drifts, controls, wave, rho_init, rho_targ = problem
    control = spin_system['control']
    wave = wave if waveform is None else waveform
    nodes = _traj_reference_nodes(control['integrator'], drifts, controls, wave, control['pulse_dt'], rho_init)

    # Target on the conjugated side of the Frobenius inner product
    overlaps = np.array([np.sum(np.conj(rho_targ) * rho) for rho in nodes])

    # The last node alone, or every node with equal weight
    if control['fid_type'] == 'terminal':
        overlaps = overlaps[-1:]
    value = {
        'real': np.mean(np.real(overlaps)),
        'imag': np.mean(np.imag(overlaps)),
        'square': np.mean(np.abs(overlaps) ** 2),
    }[fidelity_type]

    # The penalty is the node-mean of the summed operator's expectation value
    penalty = 0.0
    if control['traj_pen']:
        pen_op = sum(op.toarray() if sps.issparse(op) else op for op in control['traj_pen'])
        penalty = np.mean([np.real(np.sum(np.conj(pen_op) * rho)) for rho in nodes])
    return float(value - penalty), nodes


def _traj_reference_gradient(problem, fidelity_type):
    """Centred finite differences of _traj_reference_objective, one waveform element at a time."""

    # Difference the independent objective entry by entry
    waveform = problem[3]
    grad = np.zeros(waveform.shape)
    for k in range(waveform.shape[0]):
        for n in range(waveform.shape[1]):
            plus = waveform.copy()
            minus = waveform.copy()
            plus[k, n] = plus[k, n] + TRAJ_FD_STEP
            minus[k, n] = minus[k, n] - TRAJ_FD_STEP
            fid_plus, _ = _traj_reference_objective(problem, fidelity_type, plus)
            fid_minus, _ = _traj_reference_objective(problem, fidelity_type, minus)
            grad[k, n] = (fid_plus - fid_minus) / (2 * TRAJ_FD_STEP)
    return grad


def _diagonal_keyhole(rho):
    """A linear, idempotent keyhole: dephase onto the Zeeman populations."""

    # Keep the diagonal of the density matrix and drop the coherences
    return np.diag(np.diag(rho))


@pytest.mark.parametrize('integrator', ['rectangle', 'trapezium'])
@pytest.mark.parametrize('fidelity_type', ['real', 'imag', 'square'])
@pytest.mark.parametrize(
    'fid_type, with_pen',
    [('terminal', False), ('average', False), ('terminal', True), ('average', True)],
    ids=['terminal', 'average', 'terminal_pen', 'average_pen'],
)
def test_trajectory_objective_and_gradient_match_an_independent_propagation(
    integrator, fidelity_type, fid_type, with_pen
):
    """Value and gradient of every cost-term combination, against expm and centred differences of it.

    Measured: the value agrees to 8.0e-15 relative and the gradient to 3.2e-10 of max|grad|,
    worst over the 24 cases; the smallest imaginary overlap at any node is 1.9e-02.
    """

    # Evaluate the engine and the independent reference on the same problem
    problem = _traj_problem(integrator, fid_type, with_pen)
    _, fidelity, grad, hess = _traj_run(problem, fidelity_type)
    reference, nodes = _traj_reference_objective(problem, fidelity_type)
    assert hess is None

    # The imaginary fidelity is only a test when the overlaps have an imaginary part
    overlaps = np.array([np.sum(np.conj(problem[5]) * rho) for rho in nodes])
    assert np.min(np.abs(np.imag(overlaps))) > 1e-2, 'the fixture target does not discriminate the imaginary part'

    # The value the gradient belongs to
    assert abs(fidelity - reference) <= TRAJ_VALUE_RTOL * abs(reference), (
        f'engine {fidelity!r} against independent propagation {reference!r}'
    )

    # The gradient, relative to its largest element
    grad_ref = _traj_reference_gradient(problem, fidelity_type)
    error = np.max(np.abs(grad - grad_ref)) / np.max(np.abs(grad_ref))
    assert error < TRAJ_FD_RTOL, f'analytic gradient departs from finite differences by {error:.3e} of max|grad|'


@pytest.mark.parametrize('integrator', ['rectangle', 'trapezium'])
@pytest.mark.parametrize('fidelity_type', ['real', 'imag', 'square'])
def test_average_fidelity_is_the_mean_of_the_truncated_pulse_terminal_fidelities(integrator, fidelity_type):
    """Averaging over nodes 1..N is the terminal fidelity of the pulse cut after each node, averaged.

    The terminal engine is the one the MATLAB goldens above pin, so this checks the
    averaging without trusting the costates. Measured agreement: 1.3e-16 relative, and the
    average sits at least 1.4e-02 relative away from the terminal value.
    """

    # The whole pulse, averaged
    problem = _traj_problem(integrator, 'average')
    _, fid_avg, _, _ = _traj_run(problem, fidelity_type, GrapeOutputs.FIDELITY)
    _, fid_avg_grad_level, _, _ = _traj_run(problem, fidelity_type, GrapeOutputs.GRADIENT)

    # The same pulse cut after node k, terminal fidelity, for k = 1..N
    truncated = []
    for k in range(1, TRAJ_NSTEPS + 1):
        spin_system, drifts, controls, waveform, rho_init, rho_targ = _traj_problem(integrator, 'terminal')
        ncols = k if integrator == 'rectangle' else k + 1
        spin_system['control']['pulse_dt'] = TRAJ_PULSE_DT[:k].copy()
        spin_system['control']['keyholes'] = [None] * k
        spin_system['control']['pulse_ntpts'] = ncols
        _, fid_k, _, _ = grape_hilb(
            spin_system, drifts, controls, waveform[:, :ncols], rho_init, rho_targ, fidelity_type
        )
        truncated.append(fid_k)

    # The identity, at both output levels
    expected = float(np.mean(truncated))
    assert abs(fid_avg - expected) <= TRAJ_VALUE_RTOL * abs(expected)
    assert fid_avg_grad_level == fid_avg

    # And the average is not the terminal value in disguise
    assert abs(fid_avg - truncated[-1]) > 1e-3 * abs(truncated[-1])


@pytest.mark.parametrize('integrator', ['rectangle', 'trapezium'])
@pytest.mark.parametrize('fid_type', ['terminal', 'average'])
def test_penalty_is_the_node_mean_of_the_expectation_value(integrator, fid_type):
    """Switching the penalty on subtracts mean_k Re<pen, rho_k> and nothing else.

    rho_k comes from the independent propagation. Measured: 2.8e-17 absolute, on a penalty
    of 0.11 to 0.13.
    """

    # The same problem with and without the penalty, at gradient level
    _, fid_off, grad_off, _ = _traj_run(_traj_problem(integrator, fid_type, False), 'real')
    problem = _traj_problem(integrator, fid_type, True)
    _, fid_on, grad_on, _ = _traj_run(problem, 'real')

    # Node-mean of the summed operator's expectation value, from explicit exponentials
    _, nodes = _traj_reference_objective(problem, 'real')
    pen_op = TRAJ_SX + 0.5 * np.eye(2) + 0.3 * TRAJ_SY
    penalty = np.mean([np.real(np.sum(np.conj(pen_op) * rho)) for rho in nodes])

    # The subtraction, and a penalty that visibly moves both answers
    assert abs((fid_off - fid_on) - penalty) < 1e-14
    assert abs(penalty) > 1e-2
    assert np.max(np.abs(grad_on - grad_off)) > 1e-2 * np.max(np.abs(grad_off))


@pytest.mark.parametrize('key', list(MATLAB_TRAJ), ids=lambda key: '-'.join(str(part) for part in key))
def test_trajectory_terms_match_matlab(key):
    """Fidelity and gradient against grape_hilb.m on the same hand-built problem.

    MATLAB values from the probe of this problem (R2026a, Spinach 47e537e4).
    Measured agreement over all 24 probe cases for this engine: 1.1e-14 relative
    on the fidelity and 1.8e-15 of max|grad| on the gradient.
    """

    # Run the engine on the probe's problem
    integrator, fid_type, fidelity_type, with_pen = key
    _, fidelity, grad, _ = _traj_run(_traj_problem(integrator, fid_type, with_pen), fidelity_type)

    # Compare against the MATLAB dump
    ml_fidelity, ml_grad = MATLAB_TRAJ[key]
    ml_grad = np.array(ml_grad)
    assert abs(fidelity - ml_fidelity) <= TRAJ_MATLAB_RTOL * abs(ml_fidelity), f'{fidelity!r} against {ml_fidelity!r}'
    error = np.max(np.abs(grad - ml_grad)) / np.max(np.abs(ml_grad))
    assert error < TRAJ_MATLAB_RTOL, f'gradient departs from MATLAB by {error:.3e} of max|grad|'


@pytest.mark.parametrize('integrator', list(MATLAB_TRAJ_KEYHOLES))
def test_trajectory_terms_through_keyholes_match_matlab(integrator):
    """Both costates through keyholes on nodes 2 and 4, against grape_hilb.m.

    MATLAB values from the second probe, the same problem through these keyholes
    (R2026a, Spinach 47e537e4). Measured agreement over all 24 keyhole probe
    cases for this engine: 2.8e-14 relative on the fidelity and 1.9e-15 of
    max|grad| on the gradient.
    """

    # Run the engine on the probe's problem with the probe's keyholes
    keyholes = [None, _diagonal_keyhole, None, _diagonal_keyhole, None, None]
    problem = _traj_problem(integrator, 'average', True, keyholes=keyholes)
    _, fidelity, grad, _ = _traj_run(problem, 'square')

    # Compare against the MATLAB dump
    ml_fidelity, ml_grad = MATLAB_TRAJ_KEYHOLES[integrator]
    ml_grad = np.array(ml_grad)
    assert abs(fidelity - ml_fidelity) <= TRAJ_MATLAB_RTOL * abs(ml_fidelity), f'{fidelity!r} against {ml_fidelity!r}'
    error = np.max(np.abs(grad - ml_grad)) / np.max(np.abs(ml_grad))
    assert error < TRAJ_MATLAB_RTOL, f'gradient departs from MATLAB by {error:.3e} of max|grad|'


@pytest.mark.parametrize('integrator', ['rectangle', 'trapezium'])
def test_a_penalty_equal_to_the_target_cancels_the_average_real_fidelity_through_keyholes(integrator):
    """traj_pen=[rho_targ] under a 'real' average makes the objective identically zero.

    Both costates then carry the same sources through the same keyholes, so the
    cancellation holds with keyholes present, where no finite-difference test can
    reach: the keyhole gradient is not the exact derivative of the keyholed fidelity.
    Measured: |fidelity| 5.6e-17 and max|grad| 0.0; deleting the keyhole from the
    penalty costate leaves max|grad| at 4.0e-02 on the rectangle and 3.3e-02 on the
    trapezium.
    """

    # Keyholes on two interior nodes, and a Hermitian target
    keyholes = [None, _diagonal_keyhole, None, _diagonal_keyhole, None, None]
    spin_system, drifts, controls, waveform, rho_init, _ = _traj_problem(integrator, 'average', keyholes=keyholes)
    rho_targ = TRAJ_SZ + TRAJ_SX

    # Without the penalty the averaged objective is not small
    _, fid_plain, grad_plain, _ = grape_hilb(
        spin_system, drifts, controls, waveform, rho_init, rho_targ, 'real', n_outputs=GrapeOutputs.GRADIENT
    )
    assert abs(fid_plain) > 1e-1 and np.max(np.abs(grad_plain)) > 1e-3

    # The keyholes must change the answer, or this is not a test of them
    no_keyholes = _traj_problem(integrator, 'average')[0]
    _, fid_open, _, _ = grape_hilb(no_keyholes, drifts, controls, waveform, rho_init, rho_targ, 'real')
    assert abs(fid_open - fid_plain) > 1e-2 * abs(fid_plain)

    # With the target as the penalty, value and gradient cancel
    spin_system['control']['traj_pen'] = [rho_targ.copy()]
    _, fidelity, grad, _ = grape_hilb(
        spin_system, drifts, controls, waveform, rho_init, rho_targ, 'real', n_outputs=GrapeOutputs.GRADIENT
    )
    assert abs(fidelity) < TRAJ_CANCEL_ATOL
    assert np.max(np.abs(grad)) < TRAJ_CANCEL_ATOL


def test_the_backward_sweep_carries_the_penalty_costate_and_only_on_demand():
    """Keyhole calls count the sweeps: forward only, then the fidelity costate, then the penalty costate."""

    # An identity keyhole on every node that counts its calls
    calls = []

    def counting_keyhole(rho):
        calls.append(1)
        return rho

    # Fidelity level: the forward sweep alone
    problem = _traj_problem('rectangle', 'average', True, keyholes=[counting_keyhole] * TRAJ_NSTEPS)
    _traj_run(problem, 'real', GrapeOutputs.FIDELITY)
    assert len(calls) == TRAJ_NSTEPS

    # Gradient level without a penalty: one backward costate
    calls.clear()
    problem[0]['control']['traj_pen'] = []
    _traj_run(problem, 'real', GrapeOutputs.GRADIENT)
    assert len(calls) == 2 * TRAJ_NSTEPS

    # Gradient level with a penalty: the penalty costate rides the same sweep
    calls.clear()
    problem = _traj_problem('rectangle', 'average', True, keyholes=[counting_keyhole] * TRAJ_NSTEPS)
    _traj_run(problem, 'real', GrapeOutputs.GRADIENT)
    assert len(calls) == 3 * TRAJ_NSTEPS


@pytest.mark.parametrize('fid_type, with_pen', [('average', False), ('terminal', True)], ids=['average', 'traj_pen'])
def test_hessians_are_refused_with_trajectory_cost_terms(fid_type, with_pen):
    """grape_hilb.m refuses nargout>3 when either term is on, before any propagation."""

    # A rectangle Newton problem asking for the Hessian
    problem = _traj_problem('rectangle', fid_type, with_pen)
    problem[0]['control']['method'] = 'newton'
    with pytest.raises(ValueError, match='^Hessians are not available with trajectory cost terms.$'):
        _traj_run(problem, 'real', GrapeOutputs.HESSIAN)


def test_the_hessian_still_runs_with_terminal_defaults():
    """The refusal is gated on the terms, not on the Hessian."""

    # The same Newton problem with neither term
    problem = _traj_problem('rectangle', 'terminal', False)
    problem[0]['control']['method'] = 'newton'
    _, _, grad, hess = _traj_run(problem, 'real', GrapeOutputs.HESSIAN)
    assert grad is not None
    assert hess.shape == (TRAJ_WAVE_RECT.size, TRAJ_WAVE_RECT.size)


def test_a_trapezium_hessian_request_is_refused_by_the_port_only_integrator_check_first():
    """DIV e59f0c428d7eb819df7a8c in _grumble runs before the body's trajectory refusal.

    The .m has no integrator check, so MATLAB would report the trajectory refusal here.
    """

    # A trapezium problem with an average fidelity, asking for the Hessian
    problem = _traj_problem('trapezium', 'average', False)
    with pytest.raises(ValueError, match="^Hessian calculation requires the 'rectangle' integrator.$"):
        _traj_run(problem, 'real', GrapeOutputs.HESSIAN)


def test_a_penalty_is_refused_with_a_phase_cycle():
    """Phase factors cancel in the overlap but not in the expectation value."""

    # Any non-empty phase cycle
    problem = _traj_problem('rectangle', 'terminal', True)
    problem[0]['control']['phase_cycle'] = np.array([[0.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match='^trajectory penalties are not available with phase cycles.$'):
        _traj_run(problem, 'real', GrapeOutputs.FIDELITY)


def test_an_average_fidelity_is_accepted_with_a_phase_cycle():
    """Only the penalty is refused: the averaged overlap is phase-safe."""

    # A non-empty phase cycle with an average fidelity and no penalty
    problem = _traj_problem('rectangle', 'average', False)
    problem[0]['control']['phase_cycle'] = np.array([[0.0, 0.0, 0.0]])
    _, fidelity, _, _ = _traj_run(problem, 'real', GrapeOutputs.FIDELITY)
    assert np.isfinite(fidelity)


def test_the_phase_cycle_is_read_only_when_a_penalty_is_on():
    """The .m reads control.phase_cycle behind pen_on, so its absence is not an error without one."""

    # Remove the field outright
    problem = _traj_problem('rectangle', 'average', False)
    del problem[0]['control']['phase_cycle']
    _, fidelity, _, _ = _traj_run(problem, 'real', GrapeOutputs.GRADIENT)
    assert np.isfinite(fidelity)

    # With a penalty the same absence is a KeyError, as MATLAB's unguarded read is an error
    problem = _traj_problem('rectangle', 'average', True)
    del problem[0]['control']['phase_cycle']
    with pytest.raises(KeyError, match='phase_cycle'):
        _traj_run(problem, 'real', GrapeOutputs.GRADIENT)


@pytest.mark.parametrize('bad', ['final', 'Average', 1, None])
def test_an_unknown_fid_type_is_refused_by_the_grumble(bad):
    """grape_hilb.m's grumble checks the field's type and membership."""

    # Any value outside {'terminal', 'average'}
    problem = _traj_problem('rectangle')
    problem[0]['control']['fid_type'] = bad
    with pytest.raises(ValueError, match="^spin_system.control.fid_type must be 'terminal' or 'average'.$"):
        _traj_run(problem, 'real', GrapeOutputs.FIDELITY)


@pytest.mark.parametrize('field', ['fid_type', 'traj_pen'])
def test_the_trajectory_fields_are_read_unconditionally(field):
    """The .m reads both without an isfield guard, so an engine call without optimcon() needs them."""

    # Remove one of the two fields optimcon() always writes
    problem = _traj_problem('rectangle')
    del problem[0]['control'][field]
    with pytest.raises(KeyError, match=field):
        _traj_run(problem, 'real', GrapeOutputs.FIDELITY)


@pytest.mark.parametrize(
    'fid_type, with_pen',
    [('terminal', False), ('average', False), ('terminal', True)],
    ids=['terminal', 'average', 'traj_pen'],
)
def test_an_exactly_zero_objective_is_returned_in_every_mode(fid_type, with_pen):
    """There is no 'exactly zero' refusal: a zero value is valid for an auxiliary costate."""

    # No drift and no waveform keep Lz, which has exactly zero overlap with Lx
    spin_system, _, controls, waveform, _, _ = _traj_problem('rectangle', fid_type)
    drifts = [np.zeros((2, 2), dtype=complex)]
    waveform = np.zeros_like(waveform)
    if with_pen:
        spin_system['control']['traj_pen'] = [TRAJ_SX.copy()]

    # Every mode returns its zero; the terminal one keeps its live derivative
    _, fidelity, grad, _ = grape_hilb(
        spin_system, drifts, controls, waveform, TRAJ_SZ, TRAJ_SX, 'real', GrapeOutputs.GRADIENT
    )
    assert fidelity == 0.0
    assert np.all(np.isfinite(grad))
    if fid_type == 'terminal' and not with_pen:
        assert np.any(grad != 0)


def test_a_constant_objective_returns_its_exact_zero_gradient():
    """Identity to identity is stationary: value 2, gradient exactly zero, and no refusal.

    The fidelity cannot vanish here, so this isolates the deleted zero-gradient refusal.
    """

    # The unit operator commutes with every generator, so nothing moves it
    spin_system, _, controls, waveform, _, _ = _traj_problem('rectangle')
    drifts = [np.zeros((2, 2), dtype=complex)]
    waveform = np.zeros_like(waveform)
    _, fidelity, grad, _ = grape_hilb(
        spin_system, drifts, controls, waveform, np.eye(2), np.eye(2), 'real', GrapeOutputs.GRADIENT
    )
    assert fidelity == 2.0
    assert np.array_equal(grad, np.zeros_like(grad))


def test_a_zero_target_returns_zero_value_and_gradient():
    """A zero impurity costate gives an exact zero value and gradient, and no refusal."""

    # The oracle's zero impurity, on the trajectory problem's generators
    spin_system, drifts, controls, waveform, rho_init, _ = _traj_problem('rectangle')
    _, fidelity, grad, _ = grape_hilb(
        spin_system, drifts, controls, waveform, rho_init, np.zeros((2, 2)), 'real', GrapeOutputs.GRADIENT
    )
    assert fidelity == 0.0
    assert np.array_equal(grad, np.zeros_like(grad))


@needs_a_pool
def test_the_penalty_costate_survives_a_worker(monkeypatch):
    """pen_on and pen_traj reach the gradient bodies through the pickled broadcast, not through ss_parfor."""

    # Both terms on, both integrators
    for integrator in ('rectangle', 'trapezium'):
        problem = _traj_problem(integrator, 'average', True)

        # Serial and parallel paths must agree bit for bit
        monkeypatch.setenv('SPINTROPY_SERIAL', '1')
        _, fid_serial, grad_serial, _ = _traj_run(problem, 'square')
        monkeypatch.setenv('SPINTROPY_SERIAL', '0')
        _, fid_parallel, grad_parallel, _ = _traj_run(problem, 'square')
        assert fid_serial == fid_parallel
        assert np.array_equal(grad_serial, grad_parallel)


@pytest.mark.parametrize('hook', ['prefix', 'suffix'])
def test_device_states_from_the_hooks_are_brought_back_to_the_host(monkeypatch, hook):
    """Under 'gpu', a prefix or suffix built on `step()` hands back a device state, as `step()` does on that backend,
    while the engine's propagators and trajectories are host arrays. The engine gathers both states once, after the
    hooks, so the fidelity is the host fidelity: the stand-in computes in NumPy."""

    spin_system, drifts, controls, waveform, rho_init, rho_targ = _bss_system(None)
    host_hooked = dict(spin_system['control'], **{hook: lambda spin_system, drift, rho: rho})
    _, host_fidelity, _, _ = grape_hilb(
        dict(spin_system, control=host_hooked),
        drifts,
        controls,
        waveform,
        rho_init,
        rho_targ,
        'real',
        n_outputs=GrapeOutputs.FIDELITY,
    )
    install_device_backend(monkeypatch)
    device_hooked = dict(spin_system['control'], **{hook: lambda spin_system, drift, rho: DeviceArray(np.asarray(rho))})
    _, device_fidelity, _, _ = grape_hilb(
        dict(spin_system, control=device_hooked),
        drifts,
        controls,
        waveform,
        rho_init,
        rho_targ,
        'real',
        n_outputs=GrapeOutputs.FIDELITY,
    )
    assert device_fidelity == host_fidelity
