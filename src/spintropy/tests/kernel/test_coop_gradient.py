"""
Tests cooperative phase gradients and the initial gradient guard.
Syntax:

    test_coop_gradient()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

Two noncommuting pulses are checked in Hilbert and Liouville space,
with unit and nonunit targets, a complex detection operator, and a
power ensemble, zero impurity, purely imaginary auxiliary overlaps,
and cancellation of primary transfer by the impurity penalty, including
an anonymous forwarding adapter, and distinct freeze masks for the two pulses.
Independent matrix propagation checks the objective;
centred differences at four increments check its phase gradient.
All four optimiser methods must reject unusable assembled initial
guesses while permitting objective-only calls and valid optimisation.

Translated from test_coop_gradient.m

MATLAB implementation author(s):

    talos@spindynamics.org

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from typing import Any

import copy
import warnings

import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse as sps

from spintropy import (
    fmaxnewton,
    grape_coop,
    grape_hilb,
    grape_liouv,
    grape_phase,
    grape_xy,
    GrapeOutputs,
    hdot,
    optimcon,
    pauli,
)
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_true import test_true

pytestmark = [pytest.mark.physics]


def test_coop_gradient():
    """The primary fidelity and squared impurity must share one gradient."""

    # Set the small-system numerical environment
    spin_system: dict[str, Any] = {}
    spin_system['sys'] = {'output': 'hush', 'enable': [], 'disable': []}
    spin_system['tols'] = {'liouv_zero': 1e-14, 'small_matrix': 64, 'dense_matrix': 0.5, 'prop_chop': 1e-14}
    spin_system['comp'] = {'isotopes': ['1H']}
    spin_ops = pauli(2)
    formalisms = ['zeeman-liouv', 'zeeman-hilb']
    measures = ['real', 'square']
    methods = ['lbfgs', 'rbfgs', 'newton', 'goodwin']
    steps = [1e-3, 1e-4, 1e-5, np.finfo(np.float64).eps ** (1 / 3)]

    # Dense copies of the operators for the independent matrix propagation
    # DIV: 1b14d9de2c2aa01350ad85
    sx = spin_ops['x'].toarray()
    sy = spin_ops['y'].toarray()
    sz = spin_ops['z'].toarray()

    # Exercise a unit target and a nonunit complex detection operator
    for fixture in range(1, 5):
        amplitudes = np.array([3.0, 4.0, 2.0])
        pulse_dt = np.array([0.04, 0.05, 0.06])
        drift_scale = 0.7
        if fixture == 1:
            rho_init = spin_ops['x']
            rho_targ = spin_ops['x'] + 0.3 * spin_ops['z']
            rho_targ = rho_targ / sps.linalg.norm(rho_targ, 'fro')
            phase_pair = np.array([[0.2, -0.3, 0.5], [-0.1, 0.4, 0.7]])
            powers = 1
        elif fixture == 2:
            rho_init = spin_ops['y'] + 0.2 * spin_ops['z']
            rho_targ = 1.7 * (spin_ops['z'] - 0.4 * spin_ops['x'] + 1j * spin_ops['y'])
            phase_pair = np.array([[-0.6, 0.9, -0.2], [0.8, -0.5, 1.1]])
            powers = np.array([0.8, 1.1])
        elif fixture == 3:
            rho_init = np.array([[0.0, 1.0], [0.0, 0.0]])
            rho_targ = np.array([[1.0, 3.0], [1.0 + 1.0j, 0.0]])
            phase_pair = np.array([[0.0, np.pi], [0.0, 0.0]])
            powers = 1
            amplitudes = np.array([1.0, 1.0])
            pulse_dt = np.array([np.pi / 2, np.pi / 2])
            drift_scale = 0.0
        else:
            rho_init = np.eye(2)
            rho_targ = np.eye(2)
            phase_pair = np.array([[0.2, -0.3], [-0.1, 0.4]])
            powers = 1
            amplitudes = np.array([0.0, 0.0])
            pulse_dt = np.array([0.1, 0.2])
            drift_scale = 0.0

        # Independently propagate both experiments in Hilbert space
        power_list = np.atleast_1d(powers)
        targ = _full(rho_targ)
        overlaps = np.zeros((power_list.size, 2), dtype=complex)
        dirt_cost = np.zeros(power_list.size)
        for power_idx in range(power_list.size):
            dirt_sum = np.zeros((2, 2), dtype=complex)
            for pulse_idx in range(2):
                rho = _full(rho_init)
                for slice_idx in range(pulse_dt.size):
                    H = drift_scale * sz + power_list[power_idx] * amplitudes[slice_idx] * (
                        np.cos(phase_pair[pulse_idx, slice_idx]) * sx + np.sin(phase_pair[pulse_idx, slice_idx]) * sy
                    )
                    P = sla.expm(-1j * H * pulse_dt[slice_idx])
                    rho = P @ rho @ P.conj().T
                overlap = np.sum(np.conj(targ) * rho)
                overlaps[power_idx, pulse_idx] = overlap
                dirt_sum = dirt_sum + rho - targ * overlap / np.linalg.norm(targ, 'fro') ** 2
            dirt_cost[power_idx] = np.linalg.norm(dirt_sum, 'fro') ** 2

        # Configure equivalent density-operator representations
        for form_idx in range(len(formalisms)):
            spin_system['bas'] = {'formalism': formalisms[form_idx]}
            control: dict[str, Any] = {}
            control['isotopes'] = ['1H']
            control['channels'] = np.array([1, 1])
            if form_idx == 0:
                lx = sps.kron(sps.eye(2), spin_ops['x'], format='csc') - sps.kron(
                    spin_ops['x'].T, sps.eye(2), format='csc'
                )
                ly = sps.kron(sps.eye(2), spin_ops['y'], format='csc') - sps.kron(
                    spin_ops['y'].T, sps.eye(2), format='csc'
                )
                lz = sps.kron(sps.eye(2), spin_ops['z'], format='csc') - sps.kron(
                    spin_ops['z'].T, sps.eye(2), format='csc'
                )
                # DIV: f9762898d3afa16e5deb8f
                control['rho_init'] = [_full(rho_init).ravel(order='F')]
                control['rho_targ'] = [_full(rho_targ).ravel(order='F')]
            else:
                lx = spin_ops['x']
                ly = spin_ops['y']
                lz = spin_ops['z']
                control['rho_init'] = [rho_init]
                control['rho_targ'] = [rho_targ]
            control['operators'] = [lx, ly]
            control['drifts'] = [[drift_scale * lz]]
            control['pwr_levels'] = powers
            control['pulse_dt'] = pulse_dt
            control['method'] = 'lbfgs'
            control['max_iter'] = 0
            control['penalties'] = ['none']
            control['p_weights'] = 0
            control['l_bound'] = -100
            control['u_bound'] = 100
            control['plotting'] = []
            control['amplitudes'] = amplitudes

            # Preserve each primary fidelity while penalising squared impurity
            for measure_idx in range(len(measures)):
                control['fidelity'] = measures[measure_idx]
                # DIV: 10749a1e59c306a6faa924
                local_system = optimcon(copy.deepcopy(spin_system), control)
                traj_data, fidelity, gradient, _ = grape_coop(phase_pair, local_system, n_outputs=GrapeOutputs.GRADIENT)
                gradient = gradient[:, :, 0]
                if measures[measure_idx] == 'real':
                    primary = np.real(overlaps)
                elif measures[measure_idx] == 'square':
                    primary = np.abs(overlaps) ** 2
                expected = np.mean(primary) - np.mean(dirt_cost)
                label = f'fixture {fixture:d} {formalisms[form_idx]} {measures[measure_idx]}'
                test_close(
                    label + ' objective',
                    fidelity[0],
                    expected,
                    1e-11,
                    0,
                    'Independent propagation must retain the requested primary measure.',
                )

                # Keep both trajectory branches
                test_true(
                    label + ' trajectories',
                    len(traj_data) == 2 and isinstance(traj_data[0], list) and isinstance(traj_data[1], list),
                    'The cooperative objective must return both pulse trajectories.',
                )

                # Compare every phase derivative at four finite-difference increments
                for step_size in steps:
                    fd_grad = np.zeros(phase_pair.shape)
                    for n in range(phase_pair.size):
                        element = np.unravel_index(n, phase_pair.shape, order='F')
                        plus = phase_pair.copy()
                        minus = phase_pair.copy()
                        plus[element] = plus[element] + step_size
                        minus[element] = minus[element] - step_size
                        _, fp, _, _ = grape_coop(plus, local_system)
                        _, fm, _, _ = grape_coop(minus, local_system)
                        fd_grad[element] = (fp[0] - fm[0]) / (2 * step_size)
                    print(
                        f'COOP {label} h={step_size:.1e} error={np.linalg.norm(gradient - fd_grad, "fro"):.12e} '
                        f'scale={np.linalg.norm(fd_grad, "fro"):.12e}'
                    )

                    # Scale the second-order error allowance with the reference gradient
                    test_close(
                        f'{label} h={step_size:.1e}',
                        gradient,
                        fd_grad,
                        2e-9,
                        2 * step_size**2,
                        'The derivative must match centred differences to second order.',
                    )

                # Check distinct pulse masks against the independent phase differences
                if fixture <= 2:
                    for mask_case in range(1, 4):
                        freeze = np.zeros(phase_pair.shape, dtype=bool)
                        if mask_case > 1:
                            freeze[0, 0] = True
                            freeze[1, -1] = True
                            if mask_case == 3:
                                freeze = ~freeze
                        masked_system = copy.deepcopy(local_system)
                        masked_system['control']['freeze'] = freeze
                        _, masked_fid, masked_grad, _ = grape_coop(
                            phase_pair, masked_system, n_outputs=GrapeOutputs.GRADIENT
                        )
                        masked_grad = masked_grad[:, :, 0]
                        mask_label = f'{label} mask {mask_case:d}'
                        test_close(
                            mask_label + ' objective',
                            masked_fid,
                            fidelity,
                            0,
                            0,
                            'Freezing derivatives must not change the propagated objective.',
                        )
                        test_close(
                            mask_label + ' frozen zeros',
                            masked_grad[freeze],
                            np.zeros(np.count_nonzero(freeze)),
                            0,
                            0,
                            'Each pulse must zero only its own frozen phase coordinates.',
                        )
                        test_close(
                            mask_label + ' free derivatives',
                            masked_grad[~freeze],
                            fd_grad[~freeze],
                            2e-9,
                            2 * steps[-1] ** 2,
                            'Unfrozen cooperative derivatives must retain both impurity contributions.',
                        )

            # Check exact zeros without confusing a costate with a primary target
            if fixture == 3:
                rho_a = np.array([[0.0, 1.0], [0.0, 0.0]])
                rho_b = np.array([[0.0, 0.0], [1.0, 0.0]])
                dirt_sum = rho_a + rho_b - rho_targ * hdot(rho_targ, rho_a + rho_b) / hdot(rho_targ, rho_targ)
                overlap = hdot(dirt_sum, rho_a)
                test_true(
                    formalisms[form_idx] + ' imaginary auxiliary',
                    np.real(overlap) == 0 and np.imag(overlap) != 0,
                    'A valid auxiliary overlap is exactly nonzero and purely imaginary.',
                )
                if form_idx == 0:
                    engine = grape_liouv
                    source = rho_a.ravel(order='F')
                    target = dirt_sum.ravel(order='F')
                    identity = np.eye(2).reshape(-1, order='F')
                else:
                    engine = grape_hilb
                    source = rho_a
                    target = dirt_sum
                    identity = np.eye(2)
                waveform = np.zeros((2, 2))
                _, aux_fid, aux_grad, _ = engine(
                    local_system,
                    control['drifts'][0],
                    control['operators'],
                    waveform,
                    source,
                    target,
                    'real',
                    n_outputs=GrapeOutputs.GRADIENT,
                )
                test_close(
                    formalisms[form_idx] + ' zero real auxiliary',
                    aux_fid,
                    0,
                    0,
                    0,
                    'Zero real overlap must return its nonzero derivative.',
                )
                test_true(
                    formalisms[form_idx] + ' nonzero auxiliary gradient',
                    np.linalg.norm(aux_grad, 'fro') > 0,
                    'The real-linear auxiliary derivative is nonzero.',
                )

                # Difference independent matrix exponentials, not engine fidelities
                for step_size in steps:
                    fd_grad = np.zeros(waveform.shape)
                    for n in range(waveform.size):
                        element = np.unravel_index(n, waveform.shape, order='F')
                        values = np.zeros(2)
                        for side in range(1, 3):
                            perturbed = waveform.copy()
                            perturbed[element] = (3 - 2 * side) * step_size
                            rho = rho_a
                            for slice_idx in range(pulse_dt.size):
                                H = perturbed[0, slice_idx] * sx + perturbed[1, slice_idx] * sy
                                P = sla.expm(-1j * H * pulse_dt[slice_idx])
                                rho = P @ rho @ P.conj().T
                            values[side - 1] = np.real(np.sum(np.conj(dirt_sum) * rho))
                        fd_grad[element] = (values[0] - values[1]) / (2 * step_size)
                    print(
                        f'AUX {formalisms[form_idx]} h={step_size:.1e} '
                        f'error={np.linalg.norm(aux_grad - fd_grad, "fro"):.12e} '
                        f'scale={np.linalg.norm(fd_grad, "fro"):.12e}'
                    )
                    test_close(
                        f'{formalisms[form_idx]} auxiliary h={step_size:.1e}',
                        aux_grad,
                        fd_grad,
                        2 * step_size**2 + 2e-9,
                        0,
                        'The zero-value auxiliary derivative must match independent propagation.',
                    )

                # Vanishing impurity has a vanishing derivative in both formalisms
                _, zero_fid, zero_grad, _ = engine(
                    local_system,
                    control['drifts'][0],
                    control['operators'],
                    waveform,
                    source,
                    np.zeros(target.shape),
                    'real',
                    n_outputs=GrapeOutputs.GRADIENT,
                )
                test_close(
                    formalisms[form_idx] + ' zero impurity',
                    np.concatenate([[zero_fid], zero_grad.ravel(order='F')]),
                    np.zeros(5),
                    0,
                    0,
                    'A zero impurity costate must give exact zero value and gradient.',
                )
                _, const_fid, const_grad, _ = engine(
                    local_system,
                    control['drifts'][0],
                    control['operators'],
                    waveform,
                    identity,
                    identity,
                    'real',
                    n_outputs=GrapeOutputs.GRADIENT,
                )
                test_close(
                    formalisms[form_idx] + ' constant overlap',
                    np.concatenate([[const_fid], const_grad.ravel(order='F')]),
                    np.concatenate([[2.0], np.zeros(4)]),
                    0,
                    0,
                    'A nonzero constant overlap must have an exact zero gradient.',
                )

                # Check the assembled-objective safeguard for every optimiser method
                local_system['control']['fidelity'] = 'real'
                local_system['control']['pulse_dt'] = np.array([0.1, 0.2])
                for method_idx in range(len(methods)):
                    local_system['control']['method'] = methods[method_idx]
                    local_system['control']['max_iter'] = 1
                    local_system['control']['freeze'] = np.array([], dtype=bool)
                    label = formalisms[form_idx] + ' ' + methods[method_idx]
                    for guard_case in range(1, 3):
                        if guard_case == 1:
                            local_system['control']['rho_init'] = [source]
                            local_system['control']['rho_targ'] = [target]
                        else:
                            local_system['control']['rho_init'] = [identity]
                            local_system['control']['rho_targ'] = [identity]
                        caught, warn_text = _caught_and_last_warning(fmaxnewton, local_system, grape_xy, waveform)
                        if guard_case == 1:
                            test_true(
                                label + ' zero-value admission',
                                caught == '' and warn_text == '',
                                'A nonzero derivative must be admitted even when the value vanishes.',
                            )
                        else:
                            test_true(
                                label + ' zero-gradient guard',
                                caught == 'gradient too small at iter 1, find a better guess.' and warn_text == '',
                                'A stationary guess must fail before a singular solve.',
                            )

                    # Preserve objective-only evaluation of constant objectives
                    local_system['control']['max_iter'] = 0
                    point, data = fmaxnewton(local_system, grape_xy, waveform)
                    test_true(
                        label + ' objective only',
                        np.array_equal(point, waveform)
                        and data['count']['fx'] == 1
                        and data['count']['gfx'] == 0
                        and data['count']['hfx'] == 0,
                        'Zero iterations must not request derivatives or reject a constant objective.',
                    )

                    # Optimise a nonstationary physical transfer with each supported method
                    source_ref = spin_ops['x']
                    target_ref = spin_ops['x'] + 0.3 * spin_ops['z']
                    if form_idx == 0:
                        local_system['control']['rho_init'] = [source_ref.toarray().ravel(order='F')]
                        local_system['control']['rho_targ'] = [target_ref.toarray().ravel(order='F')]
                    else:
                        local_system['control']['rho_init'] = [source_ref]
                        local_system['control']['rho_targ'] = [target_ref]
                    local_system['control']['max_iter'] = 3
                    guess = np.array([[0.2, -0.3], [0.4, 0.5]])
                    _, before, _, _ = grape_xy(guess, local_system)
                    point, data = fmaxnewton(local_system, grape_xy, guess)
                    _, after, _, _ = grape_xy(point, local_system)
                    print(
                        f'OPTIMISER {label} before={before[0]:.15g} after={after[0]:.15g} '
                        f'iter={data["count"]["iter"]:d} hfx={data["count"]["hfx"]:d}'
                    )
                    test_true(
                        label + ' nonzero objective',
                        bool(np.all(np.isfinite(point))) and after[0] > before[0],
                        'A valid initial guess must still improve its transfer fidelity.',
                    )
                    test_true(
                        label + ' derivative counts',
                        data['count']['iter'] > 1
                        and data['count']['hfx']
                        == data['count']['iter'] * (methods[method_idx] in ('newton', 'goodwin')),
                        'Only Hessian methods request Hessians, once per iteration.',
                    )

                    # Refuse a nonzero gradient when every input coordinate is frozen
                    local_system['control']['freeze'] = np.ones(guess.shape, dtype=bool)
                    caught, warn_text = _caught_and_last_warning(fmaxnewton, local_system, grape_xy, guess)
                    test_true(
                        label + ' frozen gradient',
                        caught == 'gradient too small at iter 1, find a better guess.' and warn_text == '',
                        'Only unfrozen coordinates may contribute to the initial gradient.',
                    )

    # Check a nonstationary cooperative objective at a zero-score cancellation
    spin_system['bas'] = {'formalism': 'zeeman-hilb'}
    coop_control: dict[str, Any] = {}
    coop_control['isotopes'] = ['1H']
    coop_control['channels'] = np.array([1, 1])
    coop_control['operators'] = [spin_ops['x'], spin_ops['y']]
    coop_control['drifts'] = [[0.1 * spin_ops['z']]]
    coop_control['rho_init'] = [spin_ops['x']]
    coop_control['rho_targ'] = [
        (spin_ops['x'] + 0.3 * spin_ops['z']) / sps.linalg.norm(spin_ops['x'] + 0.3 * spin_ops['z'], 'fro')
    ]
    coop_control['pwr_levels'] = 1
    coop_control['pulse_dt'] = np.array([0.2, 0.2])
    coop_control['method'] = 'lbfgs'
    coop_control['max_iter'] = 1
    coop_control['penalties'] = ['none']
    coop_control['p_weights'] = 0
    coop_control['l_bound'] = -100
    coop_control['u_bound'] = 100
    coop_control['plotting'] = []
    coop_control['amplitudes'] = np.array([10.0, 10.0])
    coop_system = optimcon(copy.deepcopy(spin_system), coop_control)
    coop_guess = 0.364110104613 * np.ones((2, 2))
    _, coop_before, coop_gradient, _ = grape_coop(coop_guess, coop_system, n_outputs=GrapeOutputs.GRADIENT)
    _, primary_a, _, _ = grape_phase(coop_guess[0:1, :], coop_system)
    _, primary_b, _, _ = grape_phase(coop_guess[1:2, :], coop_system)
    primary = (primary_a[0] + primary_b[0]) / 2
    test_true(
        'cooperative cancellation fixture',
        abs(coop_before[0]) < 1e-6 and primary > 1e-3 and np.linalg.norm(coop_gradient[:, :, 0], 'fro') > 1e-3,
        'The nearly zero composite score hides substantial primary transfer and gradient.',
    )
    coop_caught = ''
    try:
        coop_point, coop_data = fmaxnewton(coop_system, grape_coop, coop_guess)
    except Exception as err:
        coop_caught = str(err)
    test_true(
        'cooperative cancellation admitted',
        coop_caught == '',
        'The optimiser must not confuse impurity cancellation with zero primary transfer.',
    )
    if coop_caught == '':
        _, coop_after, _, _ = grape_coop(coop_point, coop_system)
        test_true(
            'cooperative cancellation improves',
            coop_after[0] > coop_before[0] and coop_data['count']['iter'] == 1,
            'A nonstationary zero-score waveform must improve in a real optimiser step.',
        )

    # Check identical cooperative admission through an anonymous adapter
    # DIV: a2faea3384bb7fcb41e144
    def coop_adapter(wave, system, n_outputs: GrapeOutputs = GrapeOutputs.FIDELITY):
        return grape_coop(wave, system, n_outputs=n_outputs)

    coop_caught = ''
    try:
        adapt_point, adapt_data = fmaxnewton(coop_system, coop_adapter, coop_guess)
    except Exception as err:
        coop_caught = str(err)
    test_true(
        'forwarded cooperative cancellation admitted',
        coop_caught == '',
        'Callback forwarding must not turn a composite score into primary transfer.',
    )
    if coop_caught == '':
        _, adapt_after, _, _ = grape_coop(adapt_point, coop_system)
        test_true(
            'forwarded cooperative cancellation improves',
            adapt_after[0] > coop_before[0]
            and adapt_data['count']['iter'] == 1
            and adapt_data['count']['fx'] == coop_data['count']['fx'],
            'The forwarded objective must improve in a real optimiser step.',
        )

    # Admit a nonstationary impurity direction with no primary transfer
    zero_system = copy.deepcopy(coop_system)
    zero_system['control']['rho_targ'] = [np.eye(2)]
    zero_guess = coop_guess.copy()
    zero_guess[1, 0] = zero_guess[1, 0] + np.pi / 4
    _, zero_before, zero_gradient, _ = grape_coop(zero_guess, zero_system, n_outputs=GrapeOutputs.GRADIENT)
    test_true(
        'zero primary cooperative fixture',
        zero_before[0] < 0 and np.linalg.norm(zero_gradient[:, :, 0], 'fro') > 1e-3,
        'A nonzero impurity gradient is sufficient for optimisation.',
    )
    zero_caught = ''
    try:
        zero_point, zero_data = fmaxnewton(zero_system, grape_coop, zero_guess)
    except Exception as err:
        zero_caught = str(err)
    test_true(
        'zero primary cooperative admitted',
        zero_caught == '',
        'The optimiser must admit a nonzero assembled gradient.',
    )
    if zero_caught == '':
        _, zero_after, _, _ = grape_coop(zero_point, zero_system)
        test_true(
            'zero primary cooperative improves',
            zero_after[0] > zero_before[0] and zero_data['count']['iter'] == 1,
            'The impurity gradient must improve the cooperative objective.',
        )

    # Optimise distinct partial masks with both supported cooperative methods
    coop_system['control']['freeze'] = np.array([[1, 0], [0, 1]], dtype=bool)
    for method_idx in range(2):
        coop_system['control']['method'] = methods[method_idx]
        frozen_point, frozen_data = fmaxnewton(coop_system, grape_coop, coop_guess)
        freeze = coop_system['control']['freeze']
        test_close(
            methods[method_idx] + ' frozen cooperative phases',
            frozen_point[freeze],
            coop_guess[freeze],
            0,
            0,
            "Optimisation must leave each pulse's frozen phase coordinates unchanged.",
        )
        _, frozen_after, _, _ = grape_coop(frozen_point, coop_system)
        test_true(
            methods[method_idx] + ' partial cooperative improvement',
            frozen_after[0] > coop_before[0] and frozen_data['count']['iter'] == 1,
            'A nonstationary unfrozen direction must still improve the cooperative score.',
        )

    # Keep the assembled-gradient guard when every cooperative phase is frozen
    coop_system['control']['freeze'] = np.ones(coop_guess.shape, dtype=bool)
    coop_caught = ''
    try:
        fmaxnewton(coop_system, grape_coop, coop_guess)
    except Exception as err:
        coop_caught = str(err)
    test_true(
        'frozen cooperative gradient rejected',
        coop_caught == 'gradient too small at iter 1, find a better guess.',
        'Frozen coordinates must retain the assembled-gradient guard.',
    )


def _caught_and_last_warning(function, *args) -> tuple[str, str]:
    """The .m's caught=''; lastwarn(''); try ... catch ... end; warn_text=lastwarn;

    Parameters
    ----------
    function : callable
        The call under test.
    *args
        Its positional arguments.

    Returns
    -------
    caught : str
        The message of the exception the call raised, '' if it returned.
    warn_text : str
        The message of the last warning the call issued, '' if none.
    """

    # Record every warning the call issues, repeats included
    # DIV: 9b2f68a2b6c06a95eebfa5
    caught = ''
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter('always')
        try:
            function(*args)
        except Exception as err:
            caught = str(err)
    warn_text = str(seen[-1].message) if seen else ''
    return caught, warn_text


def _full(matrix) -> np.ndarray:
    """A dense copy of a sparse matrix, a dense matrix unchanged.

    Parameters
    ----------
    matrix : ndarray or sparse matrix
        A density matrix of the test's fixtures.

    Returns
    -------
    dense : np.ndarray
        The same matrix in dense storage.
    """

    # Sparse storage is densified, dense storage is returned as it is
    if sps.issparse(matrix):
        return matrix.toarray()
    return np.asarray(matrix)
