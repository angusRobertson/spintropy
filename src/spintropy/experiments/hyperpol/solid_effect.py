"""
Solid effect DNP experiment, computed using the large-scale formalism
described in (http://dx.doi.org/10.1039/C2CP23233B). The system is re-
stricted to one electron and one nucleus type, but the number of nuc-
lei may be very large. Syntax:

    answer = solid_effect(spin_system, parameters)

Parameters:

    parameters['mw_pwr']       - microwave power in rad/s

    parameters['theory']       - level of theory. Set to 'exact' for
                                 the electron rotating frame calcula-
                                 tion or to any of the following six
                                 options for the average Hamiltonian
                                 theory calculation on top of the el-
                                 ectron + nuclear rotating frame:
                                 'ah_first_order', 'ah_second_order',
                                 'ah_third_order', 'kb_first_order',
                                 'kb_second_order', 'kb_third_order'.
                                 See average function for the mea-
                                 ning of these options.

    parameters['nuclear_frq']  - nuclear Zeeman frequency in rad/s

    parameters['calc_type']    - set to 'time_dependence' to get the
                                 time dependence of the longitudinal
                                 magnetization and to 'steady_state'
                                 to get the asymptotic longitudinal
                                 magnetization; 'trajectory' returns
                                 the state trajectory.

    parameters['time_step']    - if 'time_dependence' is set in the
                                 calc_type parameter, sets the time
                                 step, seconds.

    parameters['n_steps']      - if 'time_dependence' is set in the
                                 calc_type parameter, sets the num-
                                 ber of time steps.

    parameters['coil']         - (optional) detection state(s)

Outputs:

    answer  -  with the 'time_dependence' calculation type, the
               function returns the observables detected using
               the coil states specified at each point in time;
               with the 'steady_state' option specified, the
               function returns the steady state values detec-
               ted using the coil states specified; with the
               'trajectory' option, the state trajectory.

Note: this function generates its own Liouvillian and should be
      called directly, without a context wrapper.

Translated from solid_effect.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    alexander.karabanov@nottingham.ac.uk
    walter.kockenberger@nottingham.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=solid_effect.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import (
    add_citation,
    operator,
    state,
    unit_state,
    hamiltonian,
    assume,
    orientation,
    report,
    equilibrium,
    relaxation,
    evolution,
    average,
)


@add_citation('Karabanov2012b', 'Krylov-Bogolyubov averaging for solid effect DNP')
def solid_effect(spin_system: dict, parameters: dict) -> np.ndarray:
    """Solid effect DNP experiment."""

    # Check consistency
    _grumble(spin_system, parameters)

    # Work on a copy of the relaxation settings, which the branches below write to
    spin_system = dict(spin_system)
    spin_system['rlx'] = dict(spin_system['rlx'])

    # Build H+ and add microwave term
    report(spin_system, 'solid_effect: building H+...')
    Hp, Q = hamiltonian(assume(spin_system, 'se_dnp_h+'), compute_aniso=True)
    Hp = Hp + orientation(Q, [0, 0, 0]) + 0.25 * parameters['mw_pwr'] * operator(spin_system, 'L-', 'E')

    # Build H0
    report(spin_system, 'solid_effect: building H0...')
    H0, Q = hamiltonian(assume(spin_system, 'se_dnp_h0'), compute_aniso=True)
    H0 = H0 + orientation(Q, [0, 0, 0])

    # Build H- and add microwave term
    report(spin_system, 'solid_effect: building H-...')
    Hm, Q = hamiltonian(assume(spin_system, 'se_dnp_h-'), compute_aniso=True)
    Hm = Hm + orientation(Q, [0, 0, 0]) + 0.25 * parameters['mw_pwr'] * operator(spin_system, 'L+', 'E')

    # Decide how to proceed
    if parameters['theory'] == 'exact':
        # Build the exact Hamiltonian
        H = (
            Hp
            + H0
            + Hm
            + parameters['nuclear_frq'] * operator(spin_system, 'Lz', 'nuclei')
            - parameters['nuclear_frq'] * operator(spin_system, 'Lz', 'E')
        )

    else:
        # Build an average Hamiltonian
        H = average(spin_system, Hp, H0, Hm, parameters['nuclear_frq'], parameters['theory'])

    # Set state option
    if 'coil' in parameters:
        # Use user-specified states
        coils = parameters['coil']

    else:
        # Set detection states to Lz on every spin
        nspins = spin_system['comp']['nspins']
        coil_list = []
        for n in range(nspins):
            coil_list.append(state(spin_system, ['Lz'], [n]))

        # Stack the detection states as dense columns
        # DIV: 215e67755950f52942f6d3
        coils = np.column_stack([c.toarray().ravel() if sps.issparse(c) else np.asarray(c).ravel() for c in coil_list])

    # Set the initial state to thermal equilibrium
    I, Q = hamiltonian(assume(spin_system, 'labframe'), 'left', compute_aniso=True)
    rho_eq = equilibrium(spin_system, I, Q, [0, 0, 0])

    # Decide the output
    calc_type = parameters['calc_type']

    if calc_type == 'time_dependence':
        # Get thermalized relaxation superoperator
        spin_system['rlx']['equilibrium'] = 'IME'
        R = relaxation(spin_system, [0, 0, 0])

        # Run the simulation
        answer = evolution(
            spin_system, H + 1j * R, coils, rho_eq, parameters['time_step'], parameters['n_steps'], 'multichannel'
        )

    elif calc_type == 'steady_state':
        # Get unthermalized relaxation superoperator
        spin_system['rlx']['equilibrium'] = 'zero'
        R = relaxation(spin_system, [0, 0, 0])

        # Remove unit state singularity
        rho_unit = unit_state(spin_system)
        if sps.issparse(rho_unit):
            # Sparse outer product: rho_unit @ rho_unit'
            rho_col = sps.csc_matrix(rho_unit.reshape(-1, 1)) if rho_unit.ndim == 1 else sps.csc_matrix(rho_unit)
            R = R - rho_col @ rho_col.conj().T
        else:
            rho_vec = np.asarray(rho_unit).ravel()
            R = R - np.outer(rho_vec, rho_vec.conj())

        # Run the simulation
        answer = evolution(spin_system, H + 1j * R, coils, -R @ rho_eq, None, None, 'total')

    elif calc_type == 'trajectory':
        # Get thermalized relaxation superoperator
        spin_system['rlx']['equilibrium'] = 'IME'
        R = relaxation(spin_system)

        # Run the simulation
        answer = evolution(
            spin_system, H + 1j * R, None, rho_eq, parameters['time_step'], parameters['n_steps'], 'trajectory'
        )

    return answer


def _grumble(spin_system: dict, parameters: dict) -> None:
    """Consistency enforcement."""

    if spin_system['bas']['formalism'] not in ('sphten-liouv', 'zeeman-liouv'):
        raise ValueError('this function is only available for sphten-liouv and zeeman-liouv formalisms.')

    isotopes = spin_system['comp']['isotopes']
    electron_count = sum(1 for iso in isotopes if iso.startswith('E'))
    if electron_count != 1:
        raise ValueError('the system must have exactly one electron.')

    if 'mw_pwr' not in parameters:
        raise ValueError("microwave power should be specified in parameters['mw_pwr'] variable.")
    if np.size(parameters['mw_pwr']) != 1:
        raise ValueError("parameters['mw_pwr'] array should have exactly one element.")

    if 'theory' not in parameters:
        raise ValueError("theory level should be specified in parameters['theory'] variable.")
    if not isinstance(parameters['theory'], str):
        raise ValueError("parameters['theory'] variable must be a character string.")
    valid_theories = (
        'exact',
        'ah_first_order',
        'ah_second_order',
        'ah_third_order',
        'kb_first_order',
        'kb_second_order',
        'kb_third_order',
        'matrix_log',
    )
    if parameters['theory'] not in valid_theories:
        raise ValueError("incorrect parameters['theory'] specification, see the function header.")

    if 'calc_type' not in parameters:
        raise ValueError("calculation type should be specified in parameters['calc_type'] variable.")
    if not isinstance(parameters['calc_type'], str):
        raise ValueError("parameters['calc_type'] variable must be a character string.")
    if parameters['calc_type'] not in ('time_dependence', 'steady_state', 'trajectory'):
        raise ValueError("incorrect parameters['calc_type'] specification, see the function header.")

    if 'nuclear_frq' not in parameters:
        raise ValueError("nuclear frequency should be specified in parameters['nuclear_frq'] variable.")
    if np.size(parameters['nuclear_frq']) != 1:
        raise ValueError("parameters['nuclear_frq'] array should have exactly one element.")

    if parameters['calc_type'] in ('time_dependence', 'trajectory'):
        if 'n_steps' not in parameters:
            raise ValueError("number of time steps should be specified in parameters['n_steps'] variable.")
        if (
            not np.issubdtype(np.asarray(parameters['n_steps']).dtype, np.number)
            or not np.isrealobj(parameters['n_steps'])
            or np.size(parameters['n_steps']) != 1
            or not np.all(np.isfinite(parameters['n_steps']))
            or np.asarray(parameters['n_steps']) < 1
            or np.mod(parameters['n_steps'], 1) != 0
        ):
            raise ValueError("parameters['n_steps'] must be a finite positive real integer.")
        if 'time_step' not in parameters:
            raise ValueError("time step length should be specified in parameters['time_step'] variable.")
        if (
            not np.issubdtype(np.asarray(parameters['time_step']).dtype, np.number)
            or not np.isrealobj(parameters['time_step'])
            or np.size(parameters['time_step']) != 1
            or not np.all(np.isfinite(parameters['time_step']))
            or np.asarray(parameters['time_step']) <= 0
        ):
            raise ValueError("parameters['time_step'] must be a finite positive real scalar.")
