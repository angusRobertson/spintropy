"""
Validates optimal control options and updates the spin system
object.

Syntax:

         spin_system = optimcon(spin_system, control)

Parameters:

     spin_system  - primary Spinach data structure, created
                    by create and updated by basis functions

     control      - control data structure described in detail
                    in the online manual

Outputs:

     spin_system  - updated Spinach data structure

Note: this function freezes the optimisation problem. The ensemble
      case catalog is built here, its cases are assigned to the
      parallel pool workers in contiguous blocks recorded in
      spin_system.control.worker_cases, and the frozen problem is
      recorded once for the workers: the common part as a snapshot
      in spin_system.control.invariants, the drift generators as one
      slice per block in spin_system.control.drift_slices, so that
      each block receives the drifts its cases use and nothing else.
      Heavy invariants - the drift generators, the control operators,
      the offset operators, the control commutators, and the
      Bloch-Siegert response operators - are then removed from the
      returned structure, and their names are recorded in
      spin_system.control.frozen_fields. All other control fields
      stay live: ensemble() re-sends them to the workers at every
      evaluation, and they may be overwritten between optimisations.
      Among them are the Bloch-Siegert channel carrier frequencies,
      kept in spin_system.control.carrier_frq, from which
      bloch_siegert() rebuilds the response operators when a
      waveform is replayed on the client. Changes to the ensemble
      composition, the operators, the generators, the channel
      isotopes, or the carrier frequencies require a fresh
      optimcon() call: the frozen response operators are built from
      the carriers seen here, and editing them afterwards would
      replay physics that the optimiser never saw.

Note: nonempty keyhole schedules with 'newton' or 'goodwin' are not
      implemented for 'sphten-liouv', 'zeeman-liouv', or 'zeeman-wavef'.
      First-order 'lbfgs' and 'rbfgs' keyhole methods, empty schedules,
      and existing Hilbert-space keyhole Hessians remain available.

Translated from optimcon.m

MATLAB implementation author(s):

    david.goodwin@inano.au.dk
    u.rasulov@soton.ac.uk
    ilya.kuprov@weizmann.ac.il
    m.keitel@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=optimcon.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps
from copy import deepcopy


def optimcon(spin_system: dict, control: dict) -> dict:
    """Validate optimal control options and update the spin system.

    Parameters
    ----------
    spin_system : dict
        Primary Spinach data structure.
    control : dict
        Control data structure with optimal control parameters.

    Returns
    -------
    spin_system : dict
        Updated Spinach data structure with 'control' field.
    """
    # Check consistency
    _grumble(spin_system, control)

    # Lazy imports
    from spintropy import (
        report,
        banner,
        bss_ops,
        clean_up,
        comm,
        ens_catalog,
        hdot,
        int2str,
        mlinspace,
        no_dist,
        num2str,
        operator,
        poolsize,
        spin,
    )

    # Make a working copy of control to track consumed fields
    control = deepcopy(control)

    # Delete the previous control structure
    if 'control' in spin_system:
        del spin_system['control']
        report(spin_system, 'WARNING: pre-existing control structure deleted.')

    # Initialise the control structure
    spin_system['control'] = {}

    # Show the banner
    banner(spin_system, 'optimcon')

    # Process fidelity type
    if 'fidelity' in control:
        # Input validation
        if not isinstance(control['fidelity'], str):
            raise ValueError('control.fidelity must be a character string.')

        # Absorb the input
        spin_system['control']['fidelity'] = control.pop('fidelity')

    else:
        # Default is Re(<targ|P|init>)
        spin_system['control']['fidelity'] = 'real'

    # Inform the user
    fid_type = spin_system['control']['fidelity']
    if fid_type == 'real':
        report(spin_system, f'{"Fidelity measure, range [-1,+1]":60s}Re(<target|rho(T)>)')
    elif fid_type == 'imag':
        report(spin_system, f'{"Fidelity measure, range [-1,+1]":60s}Im(<target|rho(T)>)')
    elif fid_type == 'square':
        report(spin_system, f'{"Fidelity measure, range [0,+1]":60s}|<target|rho(T)>|^2')
    else:
        raise ValueError("control.fidelity can be 'real', 'imag', or 'square'.")

    # Process integrator type
    if 'integrator' in control:
        # Input validation
        if not isinstance(control['integrator'], str):
            raise ValueError('control.integrator must be a character string.')
        if control['integrator'] not in ('rectangle', 'trapezium'):
            raise ValueError("control.integrator must be either 'rectangle' or 'trapezium'.")

        # Absorb integrator type
        spin_system['control']['integrator'] = control.pop('integrator')

    else:
        # Default is piecewise-constant
        spin_system['control']['integrator'] = 'rectangle'

    # Inform the user
    report(spin_system, f'{"Equation of motion integrator":60s}{spin_system["control"]["integrator"]}')

    # Process optimisation method
    if 'method' in control:
        # Input validation
        if not isinstance(control['method'], str) or control['method'] not in (
            'lbfgs',
            'rbfgs',
            'newton',
            'goodwin',
        ):
            raise ValueError("control.method must be 'lbfgs', 'rbfgs', 'newton', or 'goodwin'.")

        # Absorb the method
        spin_system['control']['method'] = control.pop('method')

        # Refuse to run Newton for trapezium integrator
        if spin_system['control']['method'] == 'newton' and spin_system['control']['integrator'] == 'trapezium':
            raise ValueError('Newton optimiser is not available for trapezium integrator.')

        # Refuse to run Goodwin for trapezium integrator
        if spin_system['control']['method'] == 'goodwin' and spin_system['control']['integrator'] == 'trapezium':
            raise ValueError('Goodwin optimiser is not available for trapezium integrator.')

    else:
        # Default is LBFGS
        spin_system['control']['method'] = 'lbfgs'

    # Inform the user
    report(spin_system, f'{"Optimisation method":60s}{spin_system["control"]["method"]}')

    # Hilbert space, wavefunctions, and Goodwin's Hessian need unitary propagation
    need_herm_gens = spin_system['bas']['formalism'] in ('zeeman-hilb', 'zeeman-wavef') or (
        spin_system['control']['method'] == 'goodwin'
    )

    # Process isotope list
    if 'isotopes' in control:
        # Input validation
        if not isinstance(control['isotopes'], list) or not all(isinstance(iso, str) for iso in control['isotopes']):
            raise ValueError('control.isotopes must be a list of character strings.')
        for iso in control['isotopes']:
            if iso not in spin_system['comp']['isotopes']:
                raise ValueError('control.isotopes refers to spins that are not present.')

        # Absorb isotope list
        spin_system['control']['isotopes'] = control.pop('isotopes')

    else:
        # Complain and bomb out
        raise ValueError('active isotope list must be supplied in control.isotopes field.')

    # Process control channel map
    if 'channels' in control:
        # Input validation
        # KEEP: 61e1d57b716421d586bb61
        channels = np.asarray(control['channels'])
        is_vector = channels.ndim < 2 or (channels.ndim == 2 and min(channels.shape) == 1)
        if (
            not np.issubdtype(channels.dtype, np.number)
            or not np.isrealobj(channels)
            or not is_vector
            or channels.size == 0
        ):
            raise ValueError('control.channels must be a real numeric vector.')
        channels = channels.reshape(-1)
        if np.any(np.mod(channels, 1) != 0) or np.any(channels < 1):
            raise ValueError('elements of control.channels must be positive integers.')
        if np.any(channels > len(spin_system['control']['isotopes'])):
            raise ValueError('elements of control.channels must not exceed isotope count.')

        # Absorb control channel map
        # DIV: 6d32eed82036211946e0e2
        spin_system['control']['channels'] = channels.astype(int)
        del control['channels']

    else:
        # Complain and bomb out
        raise ValueError('control channel map must be supplied in control.channels field.')

    # Process control operators
    if 'operators' in control:
        # Input validation
        if not isinstance(control['operators'], list):
            raise ValueError('control.operators must be a list of matrices.')

        # Reject non-Hermitian controls where unitarity is required
        if need_herm_gens:
            _check_hermiticity(control['operators'], 'control generators')

        # Control operator count
        spin_system['control']['ncontrols'] = len(control['operators'])

        # Match the channel map to the control operators
        if len(spin_system['control']['channels']) != spin_system['control']['ncontrols']:
            raise ValueError('control.channels must have one element per control operator.')

        # Absorb control operators and clean them up
        spin_system['control']['operators'] = []
        for n in range(spin_system['control']['ncontrols']):
            spin_system['control']['operators'].append(
                clean_up(spin_system, control['operators'][n], spin_system['tols']['liouv_zero'])
            )
        del control['operators']

        # Inform the user
        report(spin_system, f'{"Number of control operators":60s}{spin_system["control"]["ncontrols"]}')

        # Precompute control-control commutators if necessary
        if spin_system['control']['integrator'] == 'trapezium':
            nc = spin_system['control']['ncontrols']

            # Commutator array and index preallocation
            spin_system['control']['cc_comm'] = [[None] * nc for _ in range(nc)]
            spin_system['control']['cc_comm_idx'] = np.zeros((nc, nc), dtype=bool)

            # Commutator calculation
            for n_op in range(nc):
                for m_op in range(nc):
                    # Commutator itself
                    spin_system['control']['cc_comm'][n_op][m_op] = comm(
                        spin_system['control']['operators'][n_op], spin_system['control']['operators'][m_op]
                    )

                    # Keep a logical table (True when they commute)
                    cc = spin_system['control']['cc_comm'][n_op][m_op]
                    if sps.issparse(cc):
                        comm_norm = sps.linalg.norm(cc, 1)
                    else:
                        comm_norm = np.linalg.norm(cc, 1)
                    spin_system['control']['cc_comm_idx'][n_op, m_op] = comm_norm < spin_system['tols']['liouv_zero']

            # Inform the user
            n_commute = (np.sum(spin_system['control']['cc_comm_idx']) - nc) // 2
            report(spin_system, f'{"Number of commuting control pairs":60s}{n_commute}')

    else:
        # Complain and bomb out
        raise ValueError('control operators must be supplied in control.operators field.')

    # Process initial states
    if 'rho_init' in control:
        # Input validation
        if not isinstance(control['rho_init'], list):
            raise ValueError('control.rho_init must be a list of vectors.')

        # Absorb initial states
        spin_system['control']['rho_init'] = control.pop('rho_init')

        # Inform the user
        report(spin_system, f'{"Initial states per ensemble member":60s}{len(spin_system["control"]["rho_init"])}')

    else:
        # Complain and bomb out
        raise ValueError('initial states must be supplied in control.rho_init field.')

    # Process target states
    if 'rho_targ' in control:
        # Input validation
        if not isinstance(control['rho_targ'], list):
            raise ValueError('control.rho_targ must be a list of vectors.')

        # Source-target pair consistency
        if len(control['rho_targ']) != len(spin_system['control']['rho_init']):
            raise ValueError('control.rho_targ must have the same size as control.rho_init.')

        # Absorb target states
        spin_system['control']['rho_targ'] = control.pop('rho_targ')

        # Inform the user
        report(spin_system, f'{"Target states per ensemble member":60s}{len(spin_system["control"]["rho_targ"])}')

    else:
        # Complain and bomb out
        raise ValueError('target states must be supplied in control.rho_targ field.')

    # Stroboscopic steady state switch
    if 'steady' in control:
        # Input validation
        if not isinstance(control['steady'], bool):
            raise ValueError('control.steady must be True or False.')
        if control['steady'] and spin_system['bas']['formalism'] != 'sphten-liouv':
            raise ValueError('stroboscopic steady states require sphten-liouv formalism.')

        # Absorb stroboscopic steady state switch
        spin_system['control']['steady'] = control.pop('steady')

    else:
        # Default is user-specified states
        spin_system['control']['steady'] = False

    # Inform the user
    report(spin_system, f'{"Stroboscopic steady state":60s}{"on" if spin_system["control"]["steady"] else "off"}')

    # Process prefix function
    if 'prefix' in control:
        # Input validation
        if not callable(control['prefix']):
            raise ValueError('control.prefix must contain a callable.')

        # Absorb prefix function
        spin_system['control']['prefix'] = control.pop('prefix')

        # Inform the user
        report(
            spin_system,
            f'{"Prefix sequence function":60s}@{getattr(spin_system["control"]["prefix"], "__name__", "anonymous")}',
        )

    else:
        # Empty prefix function
        spin_system['control']['prefix'] = None
        report(spin_system, f'{"Prefix sequence function":60s}none')

    # Process suffix function
    if 'suffix' in control:
        # Input validation
        if not callable(control['suffix']):
            raise ValueError('control.suffix must contain a callable.')

        # Absorb suffix function
        spin_system['control']['suffix'] = control.pop('suffix')

        # Inform the user
        report(
            spin_system,
            f'{"Suffix sequence function":60s}@{getattr(spin_system["control"]["suffix"], "__name__", "anonymous")}',
        )

    else:
        # Empty suffix function
        spin_system['control']['suffix'] = None
        report(spin_system, f'{"Suffix sequence function":60s}none')

    # Process distortion functions
    if 'distortion' in control:
        # Input validation
        if not isinstance(control['distortion'], list):
            raise ValueError('control.distortion must be a list of callables.')
        for item in control['distortion']:
            if isinstance(item, list):
                for sub_item in item:
                    if not callable(sub_item):
                        raise ValueError('control.distortion must be a list of callables.')
            elif not callable(item):
                raise ValueError('control.distortion must be a list of callables.')

        # Absorb distortion functions
        spin_system['control']['distortion'] = control.pop('distortion')

        # Inform the user
        if isinstance(spin_system['control']['distortion'][0], list):
            n_stages = len(spin_system['control']['distortion'][0])
            n_ens = len(spin_system['control']['distortion'])
        else:
            n_stages = len(spin_system['control']['distortion'])
            n_ens = 1
        report(spin_system, f'{"Waveform distortion stage count":60s}{n_stages}')
        report(spin_system, f'{"Waveform distortion ensemble size":60s}{n_ens}')

        # Block methods that use exact Hessians
        if spin_system['control']['method'] in ('newton', 'goodwin'):
            raise ValueError('waveform distortions are only available with LBFGS optimiser.')

    else:
        # Only one function that does nothing
        spin_system['control']['distortion'] = [no_dist]

        # Inform the user
        report(spin_system, f'{"Waveform distortion stages":60s}none')
        report(spin_system, f'{"Waveform distortion ensemble":60s}none')

    # Process dead time
    if 'dead_time' in control:
        # Input validation
        dt_val = control['dead_time']
        if not isinstance(dt_val, (int, float)) or dt_val < 0:
            raise ValueError('control.dead_time must be a non-negative real number.')

        # Absorb dead time
        spin_system['control']['dead_time'] = control.pop('dead_time')

    else:
        # Default is zero dead time
        spin_system['control']['dead_time'] = 0

    # Inform the user
    report(spin_system, f'{"Dead time, seconds":60s}{spin_system["control"]["dead_time"]:.9g}')

    # Process power levels
    if 'pwr_levels' in control:
        # Input validation
        # DIV: f14bb7c36d2b6479a2e5cf
        pwr = np.atleast_1d(np.asarray(control['pwr_levels']))
        if (
            not np.issubdtype(pwr.dtype, np.number)
            or np.any(np.imag(pwr) != 0)
            or pwr.ndim != 1
            or np.any(~np.isfinite(pwr))
            or np.any(pwr.real <= 0)
        ):
            raise ValueError('control.pwr_levels must be a row vector of finite positive real numbers.')

        # Absorb power levels
        spin_system['control']['pwr_levels'] = np.asarray(pwr.real, dtype=float)
        del control['pwr_levels']

        # Inform the user
        report(spin_system, f'{"Control power ensemble size":60s}{len(spin_system["control"]["pwr_levels"])}')
        report(
            spin_system,
            f'{"   Max power multiplier, Hz":60s}{np.max(spin_system["control"]["pwr_levels"]) / (2 * np.pi):.9g}',
        )
        report(
            spin_system,
            f'{"   Min power multiplier, Hz":60s}{np.min(spin_system["control"]["pwr_levels"]) / (2 * np.pi):.9g}',
        )

    else:
        # Complain and bomb out
        raise ValueError('power levels must be specified in control.pwr_levels field.')

    # Process offset distributions
    if 'offsets' in control and 'off_ops' in control:
        # Basic type validation
        if not isinstance(control['offsets'], list):
            raise ValueError('control.offsets must be a list of arrays.')
        if not isinstance(control['off_ops'], list):
            raise ValueError('control.off_ops must be a list of square matrices.')
        if len(control['offsets']) != len(control['off_ops']):
            raise ValueError('control.offsets and control.off_ops must have the same size.')

        # Content validation
        for off_op in control['off_ops']:
            if np.shape(off_op)[0] != np.shape(spin_system['control']['operators'][0])[0]:
                raise ValueError('control.off_ops must have the same dimension as the control operators.')

        # Reject non-Hermitian offsets where unitarity is required
        if need_herm_gens:
            _check_hermiticity(control['off_ops'], 'offset operators')

        # Absorb offset distributions
        spin_system['control']['offsets'] = control.pop('offsets')

        # Clean up and absorb offset operators
        spin_system['control']['off_ops'] = [
            clean_up(spin_system, op, spin_system['tols']['liouv_zero']) for op in control.pop('off_ops')
        ]

        # Inform the user
        report(spin_system, f'{"Number of offset channels":60s}{len(spin_system["control"]["offsets"])}')
        for n_ch in range(len(spin_system['control']['offsets'])):
            offs = spin_system['control']['offsets'][n_ch]
            report(spin_system, f'{"   Channel " + num2str(n_ch + 1) + ", ensemble size":60s}{len(offs)}')
            report(spin_system, f'{"   Channel " + num2str(n_ch + 1) + ", min offset, Hz":60s}{np.min(offs):+.9g}')
            report(spin_system, f'{"   Channel " + num2str(n_ch + 1) + ", max offset, Hz":60s}{np.max(offs):+.9g}')

    else:
        # Default is no offsets
        spin_system['control']['offsets'] = []
        spin_system['control']['off_ops'] = []

    # Process Bloch-Siegert settings
    if 'bsiegert' in control:
        # Input validation
        if not isinstance(control['bsiegert'], bool):
            raise ValueError('control.bsiegert must be a logical scalar.')

        # Absorb the switch
        spin_system['control']['bsiegert'] = control.pop('bsiegert')

        # Branch on the switch
        if spin_system['control']['bsiegert']:
            # Refuse methods that use exact Hessians
            if spin_system['control']['method'] in ('newton', 'goodwin'):
                raise ValueError('Bloch-Siegert corrections are only available with BFGS optimisers.')

            # Refuse the trapezium integrator
            if spin_system['control']['integrator'] == 'trapezium':
                raise ValueError('Bloch-Siegert corrections are not available for trapezium integrator.')

            # Get the isotope for each control channel
            ch_isotopes = [spin_system['control']['isotopes'][n - 1] for n in spin_system['control']['channels']]

            # Corrected channels need waveform values to be physical nutation frequencies
            for n_ch, ch_isotope in enumerate(ch_isotopes):
                # Canonical transverse operators of the channel
                lx_ch = operator(spin_system, 'Lx', ch_isotope)
                ly_ch = operator(spin_system, 'Ly', ch_isotope)

                # Project the control operator onto the quadratures
                ctrl_op = spin_system['control']['operators'][n_ch]
                quad_x = hdot(lx_ch, ctrl_op) / hdot(lx_ch, lx_ch)
                quad_y = hdot(ly_ch, ctrl_op) / hdot(ly_ch, ly_ch)

                # Require a unit quadrature of the canonical operators
                # KEEP: 30813009074f55400a9b8e
                resid = ctrl_op - quad_x * lx_ch - quad_y * ly_ch
                if (_frobenius(resid) > 1e-6 * _frobenius(lx_ch)) or (abs(quad_x**2 + quad_y**2 - 1) > 1e-6):
                    raise ValueError(
                        'with control.bsiegert, control operators must be unit quadratures of Lx and Ly '
                        'on their channel isotope.'
                    )

            # Carrier frequency of each control channel
            # KEEP: 24c475479884c5fbc7a0f0
            carrier_frq = np.zeros(len(ch_isotopes))
            for n_ch, ch_isotope in enumerate(ch_isotopes):
                carrier_frq[n_ch] = -spin(ch_isotope)[1] * spin_system['inter']['magnet']

            # Keep the carriers in the data structure
            spin_system['control']['carrier_frq'] = carrier_frq

            # Build the response operators, stored without clean-up
            spin_system['control']['resp_ops'] = bss_ops(spin_system, ch_isotopes, carrier_frq)

            # Inform the user
            report(spin_system, f'{"Bloch-Siegert shifts":60s}enabled')

        else:
            # Inform the user
            report(spin_system, f'{"Bloch-Siegert shifts":60s}disabled')

    else:
        # Default is disabled
        spin_system['control']['bsiegert'] = False

    # Process sequence timing
    if 'pulse_dt' in control:
        # Input validation
        pdt = np.asarray(control['pulse_dt']).ravel()
        if not np.isrealobj(pdt) or np.any(~np.isfinite(pdt)) or np.any(pdt <= 0):
            raise ValueError('control.pulse_dt must be a row vector of positive real numbers.')

        # Extract timing parameters
        spin_system['control']['pulse_dt'] = pdt
        spin_system['control']['pulse_dur'] = np.sum(pdt)
        spin_system['control']['pulse_nsteps'] = len(pdt)
        del control['pulse_dt']

        # Inform the user
        report(
            spin_system, f'{"Duration of the control sequence, seconds":60s}{spin_system["control"]["pulse_dur"]:.9g}'
        )
        report(
            spin_system, f'{"Number of intervals in the control sequence":60s}{spin_system["control"]["pulse_nsteps"]}'
        )

        # Specify the number of values
        if spin_system['control']['integrator'] == 'rectangle':
            spin_system['control']['pulse_ntpts'] = spin_system['control']['pulse_nsteps']
        elif spin_system['control']['integrator'] == 'trapezium':
            spin_system['control']['pulse_ntpts'] = spin_system['control']['pulse_nsteps'] + 1
        else:
            raise ValueError('unknown integrator type.')

        # Inform the user
        report(spin_system, f'{"Control coefficient array length":60s}{spin_system["control"]["pulse_ntpts"]}')

    else:
        # Complain and bomb out
        raise ValueError('interval duration information in control.pulse_dt must be provided.')

    # Process drift generators
    if 'drifts' in control:
        # Input validation
        if not isinstance(control['drifts'], list):
            raise ValueError('control.drifts must be a list of lists of matrices.')

        # Over drift ensemble, checking each member's clauses in a fixed order
        pulse_ntpts = spin_system['control']['pulse_ntpts']
        ref_shape = tuple(np.shape(spin_system['control']['operators'][0]))
        for n, member in enumerate(control['drifts'], start=1):
            # Structure validation
            if not isinstance(member, list) or not all(np.ndim(slice_op) == 2 for slice_op in member):
                raise ValueError('control.drifts must be a list of lists of matrices.')

            # Time slice count validation, the message numbering the members from one
            if len(member) != 1 and len(member) != pulse_ntpts:
                raise ValueError(
                    f'need either 1 or {pulse_ntpts} elements in control.drift{{{n}}}, found {len(member)} elements.'
                )

            # Content validation
            if not all(tuple(np.shape(slice_op)) == ref_shape for slice_op in member):
                raise ValueError('drift generators must have the same dimension as the control operators.')

        # All members must have the same number of time slices
        if not all(len(member) == len(control['drifts'][0]) for member in control['drifts']):
            raise ValueError('all time-dependent drifts must have the same number of time slices.')

        # Reject non-Hermitian drifts where unitarity is required
        if need_herm_gens:
            # Over drift ensemble
            for member in control['drifts']:
                _check_hermiticity(member, 'drift generators')

        # Inform the user
        report(spin_system, f'{"Drift generator ensemble size":60s}{len(control["drifts"])}')
        if isinstance(control['drifts'][0], list) and len(control['drifts'][0]) == 1:
            report(spin_system, f'{"Time-dependent drift generator":60s}no')
        else:
            report(spin_system, f'{"Time-dependent drift generator":60s}yes')

        # Absorb drift generators and their count
        spin_system['control']['drifts'] = control.pop('drifts')
        spin_system['control']['ndrifts'] = len(spin_system['control']['drifts'])

    else:
        # Complain and bomb out
        raise ValueError('drift generators must be supplied in control.drifts field.')

    # Absorb the amplitude profile
    if 'amplitudes' in control:
        spin_system['control']['amplitudes'] = control.pop('amplitudes')

    # Process freeze mask
    if 'freeze' in control:
        # Freeze masks act on time points, waveform bases mix them
        if 'basis' in control:
            raise ValueError('control.freeze cannot be combined with control.basis.')

        # Store the mask (validated in fmaxnewton)
        spin_system['control']['freeze'] = np.asarray(control.pop('freeze'), dtype=bool)

        # Make sure not everything is frozen
        if np.all(spin_system['control']['freeze']):
            raise ValueError('the entire waveform is frozen.')

        # Inform the user
        report(spin_system, f'{"Freeze mask supplied":60s}yes')

    else:
        # Store an empty array
        spin_system['control']['freeze'] = np.array([], dtype=bool)

        # Inform the user
        report(spin_system, f'{"Freeze mask supplied":60s}no')

    # Process iteration limit
    if 'max_iter' in control:
        # Input validation
        mi = control['max_iter']
        if not isinstance(mi, (int, float)) or mi < 0 or mi != int(mi):
            raise ValueError('control.max_iter must be a non-negative real integer.')

        # Absorb the specification
        spin_system['control']['max_iter'] = int(control.pop('max_iter'))

    else:
        # Default is 100
        spin_system['control']['max_iter'] = 100

    # Inform the user
    report(spin_system, f'{"Maximum number of iterations":60s}{spin_system["control"]["max_iter"]}')

    # Process step norm tolerance
    if 'tol_x' in control:
        # Input validation
        if not isinstance(control['tol_x'], (int, float)) or control['tol_x'] < 0:
            raise ValueError('control.tol_x must be a non-negative real scalar.')

        # Absorb the spec
        spin_system['control']['tol_x'] = control.pop('tol_x')

    else:
        # Default is 0.1%
        spin_system['control']['tol_x'] = 1e-3

    # Inform the user
    report(spin_system, f'{"Termination tolerance on |delta_x|":60s}{spin_system["control"]["tol_x"]:.8g}')

    # Process gradient norm tolerance
    if 'tol_g' in control:
        # Input validation
        if not isinstance(control['tol_g'], (int, float)) or control['tol_g'] < 0:
            raise ValueError('control.tol_g must be a non-negative real scalar.')

        # Absorb the spec
        spin_system['control']['tol_g'] = control.pop('tol_g')

    else:
        # Default is 1e-6
        spin_system['control']['tol_g'] = 1e-6

    # Inform the user
    report(spin_system, f'{"Termination tolerance on |grad(x)|":60s}{spin_system["control"]["tol_g"]:.8g}')

    # Set up BFGS history
    if spin_system['control']['method'] in ('lbfgs', 'rbfgs'):
        # Decide history length
        if 'n_grads' in control:
            # Input validation
            ng = control['n_grads']
            if not isinstance(ng, (int, float)) or ng < 2 or ng != int(ng):
                raise ValueError('control.n_grads must be a real integer greater than 1.')

            # Absorb the spec
            spin_system['control']['n_grads'] = int(control.pop('n_grads'))

        else:
            # Default is 50 gradients
            spin_system['control']['n_grads'] = 50

        # Inform the user
        report(spin_system, f'{"Number of gradients in BFGS history":60s}{spin_system["control"]["n_grads"]}')

    # Process phase cycle
    if 'phase_cycle' in control:
        # Input validation
        pc = np.asarray(control['phase_cycle'])
        if not np.isrealobj(pc):
            raise ValueError('control.phase_cycle must be a real numeric array.')
        if spin_system['control']['ncontrols'] % 2 != 0:
            raise ValueError('phase cycles require an even number of control operators.')
        expected_cols = spin_system['control']['ncontrols'] // 2 + 2
        if pc.shape[1] != expected_cols:
            raise ValueError(f'each phase cycle line must have {expected_cols} elements.')

        # Absorb phase cycle specification
        spin_system['control']['phase_cycle'] = pc
        del control['phase_cycle']

        # Inform the user
        report(spin_system, f'{"Number of phase cycle elements":60s}{spin_system["control"]["phase_cycle"].shape[0]}')

    else:
        # Empty array with one row
        spin_system['control']['phase_cycle'] = np.zeros((1, 0))

        # Inform the user
        report(spin_system, f'{"Number of phase cycle elements":60s}0')

    # Process basis set
    if 'basis' in control:
        # Input validation
        bas = np.asarray(control['basis'])
        if not np.isrealobj(bas):
            raise ValueError('control.basis must be a real matrix.')
        if bas.shape[1] != spin_system['control']['pulse_ntpts']:
            raise ValueError(f'the number of columns in control.basis must be {spin_system["control"]["pulse_ntpts"]}')
        overlap_matrix = bas @ bas.T
        if np.linalg.norm(overlap_matrix - np.eye(overlap_matrix.shape[0]), 1) > 1e-6:
            raise ValueError('waveform basis is not orthonormal.')

        # Absorb waveform basis
        spin_system['control']['basis'] = bas
        del control['basis']

        # Inform the user
        report(spin_system, f'{"Number of waveform basis functions":60s}{spin_system["control"]["basis"].shape[0]}')

    else:
        # Empty array for the basis set
        spin_system['control']['basis'] = None

    # Process keyhole schedule
    if 'keyholes' in control:
        # Input validation
        if spin_system['control']['integrator'] == 'trapezium':
            raise ValueError('keyholes are not supported with trapezium integrator.')
        if not isinstance(control['keyholes'], list):
            raise ValueError('control.keyholes must be a list.')
        if len(control['keyholes']) != spin_system['control']['pulse_ntpts']:
            raise ValueError(
                'control.keyholes must have ' + int2str(spin_system['control']['pulse_ntpts']) + ' elements.'
            )
        for keyhole in control['keyholes']:
            if (keyhole is not None) and (not callable(keyhole)):
                raise ValueError('non-empty elements of control.keyholes must be callables.')
            if callable(keyhole):
                # Random probes; the norms are taken before any keyhole call, so that a
                # keyhole working in place cannot leave a zero denominator
                probe_shape = np.shape(spin_system['control']['rho_init'][0])
                a = np.random.randn(*probe_shape)
                b = np.random.randn(*probe_shape)
                norm_a = np.linalg.norm(a, 2)
                norm_ab = np.linalg.norm(a + b, 2)
                if np.linalg.norm(keyhole(a.copy()) - keyhole(keyhole(a.copy())), 2) / norm_a > 1e-6:
                    raise ValueError('keyhole functions must be idempotent.')
                if np.linalg.norm(keyhole(a.copy()) + keyhole(b.copy()) - keyhole((a + b).copy()), 2) / norm_ab > 1e-6:
                    raise ValueError('keyhole functions must be linear.')

        # Absorb keyhole schedule
        spin_system['control']['keyholes'] = control.pop('keyholes')

        # Inform the user
        report(spin_system, f'{"Keyholes present":60s}yes')

    else:
        # Set up empty keyhole schedule
        spin_system['control']['keyholes'] = [None] * spin_system['control']['pulse_ntpts']

        # Inform the user
        report(spin_system, f'{"Keyholes present":60s}no')

    # Process penalties
    if 'penalties' in control and 'p_weights' in control:
        # Input validation
        if not isinstance(control['penalties'], list):
            raise ValueError('control.penalties must be a list of character strings.')
        valid_pens = {'none', 'NS', 'SNS', 'DNS', 'SNSA'}
        for pen in control['penalties']:
            if pen not in valid_pens:
                raise ValueError("elements of control.penalties can be 'none', 'NS', 'SNS', 'SNSA', or 'DNS'.")

        pw = np.asarray(control['p_weights']).ravel()
        if not np.isrealobj(pw) or np.any(pw < 0):
            raise ValueError('control.p_weights must be a row vector of non-negative real numbers.')
        if pw.size != len(control['penalties']):
            raise ValueError('control.p_weights must have one weight per entry in control.penalties.')

        # Absorb penalties and their weights
        spin_system['control']['penalties'] = control.pop('penalties')
        spin_system['control']['p_weights'] = pw
        del control['p_weights']

    else:
        # Default is SNS penalty
        spin_system['control']['penalties'] = ['SNS']
        spin_system['control']['p_weights'] = np.array([100.0])

    # Inform the user
    for n_pen in range(len(spin_system['control']['penalties'])):
        weight = format(spin_system['control']['p_weights'][n_pen], '.9g')
        label = f'Penalty function {n_pen + 1}, weight {weight}'
        report(spin_system, f'{label:60s}{spin_system["control"]["penalties"][n_pen]}')

    # Process lower and upper bounds
    if 'u_bound' in control and 'l_bound' in control:
        # Expected waveform dimensions
        wf_dims = (spin_system['control']['ncontrols'], spin_system['control']['pulse_ntpts'])

        # Input validation
        u_bound = np.asarray(control['u_bound'])
        l_bound = np.asarray(control['l_bound'])
        if not np.issubdtype(u_bound.dtype, np.number) or not np.isrealobj(u_bound) or np.any(np.isnan(u_bound)):
            raise ValueError('control.u_bound must be a real scalar or a real array, free of NaN.')
        if not np.issubdtype(l_bound.dtype, np.number) or not np.isrealobj(l_bound) or np.any(np.isnan(l_bound)):
            raise ValueError('control.l_bound must be a real scalar or a real array, free of NaN.')
        if u_bound.size != 1 and u_bound.shape != wf_dims:
            raise ValueError('control.u_bound must be a scalar or have dimensions ' + int2str(wf_dims) + '.')
        if l_bound.size != 1 and l_bound.shape != wf_dims:
            raise ValueError('control.l_bound must be a scalar or have dimensions ' + int2str(wf_dims) + '.')
        if np.any(u_bound - l_bound < 0):
            raise ValueError('control.u_bound must be greater than or equal to control.l_bound.')
        if (u_bound.size != 1 or l_bound.size != 1) and 'SNSA' in spin_system['control']['penalties']:
            raise ValueError('array bounds are not supported with SNSA amplitude penalty.')
        if (u_bound.size != 1 or l_bound.size != 1) and 'amplitudes' in spin_system['control']:
            raise ValueError('array bounds are not supported for phase-modulated optimisations.')

        # Absorb bounds
        spin_system['control']['u_bound'] = control.pop('u_bound')
        spin_system['control']['l_bound'] = control.pop('l_bound')

    else:
        # Default is nominal power
        spin_system['control']['u_bound'] = +1
        spin_system['control']['l_bound'] = -1

    # Inform the user
    report(
        spin_system,
        f'{"SNS penalty ceiling, fraction of power level":60s}' + _bound_report(spin_system['control']['u_bound']),
    )
    report(
        spin_system,
        f'{"SNS penalty floor, fraction of power level":60s}' + _bound_report(spin_system['control']['l_bound']),
    )

    # Process ensemble correlations
    if 'ens_corrs' in control:
        # Input validation
        if not isinstance(control['ens_corrs'], list):
            raise ValueError('control.ens_corrs must be a list of character strings.')
        valid_ens = {'rho_ens', 'rho_drift', 'power_drift'}
        for ec in control['ens_corrs']:
            if ec not in valid_ens:
                raise ValueError('control.ens_corrs contains an unknown ensemble correlation setting.')
        if 'rho_ens' in control['ens_corrs'] and len(control['ens_corrs']) > 1:
            raise ValueError('rho_ens cannot be combined with other ensemble correlations.')
        if 'rho_drift' in control['ens_corrs'] and (
            len(spin_system['control']['rho_init']) != spin_system['control']['ndrifts']
        ):
            raise ValueError('rho_drift correlation needs one state pair per drift.')
        if 'power_drift' in control['ens_corrs'] and (
            len(spin_system['control']['pwr_levels']) != spin_system['control']['ndrifts']
        ):
            raise ValueError('power_drift correlation needs one power level per drift.')

        # Absorb ensemble correlations
        spin_system['control']['ens_corrs'] = control.pop('ens_corrs')

    else:
        # No ensemble correlations
        spin_system['control']['ens_corrs'] = []

    # Inform the user
    for ec in spin_system['control']['ens_corrs']:
        report(spin_system, f'{"Ensemble correlation":60s}{ec}')

    # Process ensemble budget
    if 'budget' in control:
        # Input validation
        budget = np.asarray(control['budget'])
        if (
            not np.issubdtype(budget.dtype, np.number)
            or not np.isrealobj(budget)
            or budget.size != 1
            or np.isnan(budget)
            or budget <= 0
        ):
            raise ValueError('control.budget must be a positive real scalar.')
        if np.isfinite(budget) and budget > 1 and np.any(np.mod(budget, 1) != 0):
            raise ValueError('a control.budget above one must be an integer member count.')

        # Absorb ensemble budget
        spin_system['control']['budget'] = control.pop('budget')

    else:
        # Default is all ensemble members
        spin_system['control']['budget'] = np.inf

    # Inform the user
    if np.isfinite(spin_system['control']['budget']):
        if spin_system['control']['budget'] > 1:
            report(spin_system, f'{"Ensemble budget":60s}{format(float(spin_system["control"]["budget"]), ".9g")}')
        else:
            report(
                spin_system,
                f'{"Ensemble budget fraction":60s}{format(float(spin_system["control"]["budget"]), ".9g")}',
            )
    else:
        report(spin_system, f'{"Ensemble budget":60s}all')

    # Plotting options
    if 'plotting' in control:
        # Input validation
        valid_plots = {
            'xy_controls',
            'phi_controls',
            'trajectory',
            'amp_controls',
            'frq_controls',
            'correlation_order',
            'coherence_order',
            'local_each_spin',
            'total_each_spin',
            'level_populations',
            'robustness',
            'spectrogram',
            'time_by_slice',
        }
        if not isinstance(control['plotting'], list):
            raise ValueError('control.plotting must be a list of character strings.')
        for p in control['plotting']:
            if p not in valid_plots:
                raise ValueError(f'unrecognised element encountered in control.plotting: {p}')

        # Absorb the specification
        spin_system['control']['plotting'] = control.pop('plotting')

    else:
        # Default is no plotting
        spin_system['control']['plotting'] = []

    # Distortion before plotting
    if 'distplot' in control:
        # Input validation
        if not isinstance(control['distplot'], list) or not all(callable(f) for f in control['distplot']):
            raise ValueError('control.distplot must be a list of callables.')

        # Absorb the specification
        spin_system['control']['distplot'] = control.pop('distplot')

    else:
        # Plot ideal waveform by default
        spin_system['control']['distplot'] = []

    # Process trajectory options
    if 'traj_opts' in control:
        # Input validation
        if not isinstance(control['traj_opts'], list) or not all(isinstance(opt, str) for opt in control['traj_opts']):
            raise ValueError('control.traj_opts must be a list of character strings.')
        if not all(opt == 'average' for opt in control['traj_opts']):
            raise ValueError('unrecognised element encountered in control.traj_opts')

        # Absorb the specification
        spin_system['control']['traj_opts'] = control.pop('traj_opts')

    else:
        # Default is no sum
        spin_system['control']['traj_opts'] = []

    # Process trajectory penalty operators
    if 'traj_pen' in control:
        # Input validation
        if not isinstance(control['traj_pen'], list) or len(control['traj_pen']) == 0:
            raise ValueError('control.traj_pen must be a non-empty list.')
        for traj_op in control['traj_pen']:
            is_numeric = (isinstance(traj_op, np.ndarray) or sps.issparse(traj_op)) and np.issubdtype(
                traj_op.dtype, np.number
            )
            if spin_system['bas']['formalism'] in ('sphten-liouv', 'zeeman-liouv'):
                if (
                    (not is_numeric)
                    or (not (np.ndim(traj_op) == 1 or (np.ndim(traj_op) == 2 and np.shape(traj_op)[1] == 1)))
                    or (np.prod(np.shape(traj_op)) != np.prod(np.shape(spin_system['control']['rho_init'][0])))
                ):
                    raise ValueError('control.traj_pen must be a list of state-sized column vectors.')
            elif spin_system['bas']['formalism'] in ('zeeman-hilb', 'zeeman-wavef'):
                if (
                    (not is_numeric)
                    or (np.ndim(traj_op) != 2)
                    or (np.shape(traj_op)[0] != np.shape(traj_op)[1])
                    or (np.shape(traj_op)[0] != np.shape(spin_system['control']['rho_init'][0])[0])
                ):
                    raise ValueError('control.traj_pen must be a list of square matrices of the drift dimension.')
            else:
                raise ValueError('unrecognised formalism specification.')

        # A column vector has two forms, one- and two-dimensional, and they do not add
        # DIV: c78b789868ee87dfcd7915
        if spin_system['bas']['formalism'] in ('sphten-liouv', 'zeeman-liouv') and (
            len({np.ndim(traj_op) for traj_op in control['traj_pen']}) > 1
        ):
            raise ValueError('control.traj_pen must be a list of state-sized column vectors.')
        if spin_system['bas']['formalism'] in ('zeeman-hilb', 'zeeman-wavef'):
            _check_hermiticity(control['traj_pen'], 'trajectory penalty operators')
        if spin_system['control']['method'] in ('newton', 'goodwin'):
            raise ValueError('trajectory penalties are not available with Hessian-based methods.')
        if spin_system['control']['steady']:
            raise ValueError('trajectory penalties are not available with stroboscopic steady states.')
        if spin_system['control']['phase_cycle'].size > 0:
            raise ValueError('trajectory penalties are not available with phase cycles.')

        # Absorb the specification
        spin_system['control']['traj_pen'] = control.pop('traj_pen')

    else:
        # Default is no trajectory penalty
        spin_system['control']['traj_pen'] = []

    # Inform the user
    report(spin_system, f'{"Trajectory penalty operators":60s}{len(spin_system["control"]["traj_pen"])}')

    # Process fidelity time weighting
    if 'fid_type' in control:
        # Input validation
        if not isinstance(control['fid_type'], str) or control['fid_type'] not in ('terminal', 'average'):
            raise ValueError("control.fid_type can be 'terminal' or 'average'.")
        if control['fid_type'] == 'average' and spin_system['control']['method'] in ('newton', 'goodwin'):
            raise ValueError('time-averaged fidelity is not available with Hessian-based methods.')
        if control['fid_type'] == 'average' and spin_system['control']['steady']:
            raise ValueError('time-averaged fidelity is not available with stroboscopic steady states.')

        # Absorb the specification
        spin_system['control']['fid_type'] = control.pop('fid_type')

    else:
        # Default is the fidelity at the last node
        spin_system['control']['fid_type'] = 'terminal'

    # Inform the user
    if spin_system['control']['fid_type'] == 'terminal':
        report(spin_system, f'{"Fidelity timing":60s}endpoint')
    elif spin_system['control']['fid_type'] == 'average':
        report(spin_system, f'{"Fidelity timing":60s}average')

    # Process checkpoint file
    if 'checkpoint' in control:
        # Input validation
        if not isinstance(control['checkpoint'], str):
            raise ValueError('control.checkpoint must be a character string.')

        # Store checkpoint file name
        spin_system['control']['checkpoint'] = control.pop('checkpoint')

        # Inform the user
        report(spin_system, f'{"Checkpoint file name (scratch directory)":60s}{spin_system["control"]["checkpoint"]}')

    # Process video file name
    if spin_system['control']['plotting'] and 'video_file' in control:
        # No AVI writer ships with the package, so the file could not be written
        # GAP: aac9d19e51837aa7551da5
        raise ValueError('control.video_file is not available: this port has no AVI writer.')

    # Warn that plotting is expensive
    if spin_system['control']['plotting']:
        report(spin_system, 'WARNING: diagnostic plots are computationally expensive')

    # Warn that StStSt ignores the initial condition
    if spin_system['control']['steady']:
        report(spin_system, 'WARNING: stroboscopic steady state mode, rho_init ignored.')

    # Internal parameters that users do not need to know about, first the line search:
    # sufficient decrease and gradient curvature conditions, bracket expansion factor,
    # and left and right section contractions
    spin_system['control']['ls_c1'] = 1e-2
    spin_system['control']['ls_c2'] = 0.9
    spin_system['control']['ls_tau1'] = 3
    spin_system['control']['ls_tau2'] = 0.1
    spin_system['control']['ls_tau3'] = 0.5

    # RFO: max regularisation iterations, initial scaling factor, conditioning
    # multiplier and max condition number
    spin_system['control']['reg_max_iter'] = 2500
    spin_system['control']['reg_alpha'] = 1
    spin_system['control']['reg_phi'] = 0.5
    spin_system['control']['reg_max_cond'] = np.finfo(float).eps ** (-1 / 3) / (2 * np.pi)

    # Accept pulse sequence parameters
    if 'parameters' in control:
        spin_system['control']['parameters'] = control.pop('parameters')
        report(spin_system, 'control.parameters received without parsing.')

    # Catch unparsed fields
    unparsed = list(control.keys())
    if unparsed:
        for field in unparsed:
            report(spin_system, f'ERROR: unrecognised or mismatched option - {field}')
        raise ValueError('there are problems with the control structure.')

    # Build the ensemble case catalog
    spin_system['control']['catalog'], spin_system['control']['ens_sizes'] = ens_catalog(spin_system['control'])
    n_cases = int(spin_system['control']['catalog'].shape[0])

    # Match the state pair list to the correlated ensemble
    if 'rho_ens' in spin_system['control']['ens_corrs'] and (
        len(spin_system['control']['rho_init']) != int(np.prod(spin_system['control']['ens_sizes'][1:]))
    ):
        raise ValueError('rho_ens correlation needs one state pair per ensemble member.')

    # Inform the user
    report(spin_system, f'{"Ensemble cases per objective evaluation":60s}{int2str(n_cases)}')

    # Report the parallel load balance ceiling
    # DIV: dac97b8be7d804d274d67b
    nworkers = poolsize()
    if nworkers > 0:
        balance = n_cases / (nworkers * ((n_cases + nworkers - 1) // nworkers))
        report(spin_system, f'{"Parallel pool size, workers":60s}{int2str(nworkers)}')
        report(spin_system, f'{"Ensemble parallel efficiency ceiling":60s}{balance:.3f}')

    # Record the names of the worker-resident invariants
    frozen_fields = ('drifts', 'operators', 'off_ops', 'cc_comm', 'cc_comm_idx', 'resp_ops')
    spin_system['control']['frozen_fields'] = [name for name in frozen_fields if name in spin_system['control']]

    # Assign ensemble cases to workers in blocks that are contiguous in the drift generator index
    # KEEP: 2c4f27f265157f2a637aa9
    order = np.argsort(spin_system['control']['catalog'][:, 1], kind='stable')
    nblocks = max(nworkers, 1)
    edges = mlinspace(0, n_cases, nblocks + 1)
    # KEEP: 211739f282b9b88ea87a4a
    edges = np.where(np.mod(edges, 1) == 0.5, np.ceil(edges), np.round(edges)).astype(np.int64)
    # DIV: 47f6200bd6cc49e14e8e99
    spin_system['control']['worker_cases'] = [order[edges[b] : edges[b + 1]] for b in range(nblocks)]

    # Record the pool identity, zero when there is no pool
    spin_system['control']['pool_id'] = 0
    # DIV: 58ebb2e5d97ca8ba0f379c
    if nworkers > 0:
        # DIV: dc70d0b85472d8db396504
        spin_system['control']['pool_id'] = nworkers

    # Publish the common frozen problem once
    # DIV: 5cde23997a45e1b7bd750f
    spin_system['control']['invariants'] = {
        key: ({name: field for name, field in value.items() if name != 'drifts'} if key == 'control' else value)
        for key, value in spin_system.items()
    }

    # Publish the drift generators, each block getting only the drifts its cases use
    if nworkers > 0:
        drift_slices = []
        for w in range(nworkers):
            needed = np.unique(spin_system['control']['catalog'][spin_system['control']['worker_cases'][w], 1])
            drift_slice = [None] * len(spin_system['control']['drifts'])
            for n in needed:
                drift_slice[n - 1] = spin_system['control']['drifts'][n - 1]
            drift_slices.append(drift_slice)
        spin_system['control']['drift_slices'] = drift_slices
    else:
        # DIV: 8450aaf4c04c4e4efe071a
        spin_system['control']['drift_slices'] = [spin_system['control']['drifts']]

    # Keep heavy invariants off the per-evaluation communication path
    for name in spin_system['control']['frozen_fields']:
        del spin_system['control'][name]

    return spin_system


def _check_hermiticity(generators: list, generator_kind: str) -> None:
    """Refuse a set of generators when any of them is not Hermitian.

    Parameters
    ----------
    generators : list
        Generators to be tested, each a dense or a sparse square matrix.
    generator_kind : str
        Name of the generator set, spliced into the error message.
    """

    # Lazy import of the norm estimator
    from spintropy import cheap_norm

    # Over the supplied generators
    for generator in generators:
        # Get pertinent norms
        norm_a = cheap_norm(generator - generator.conj().T)
        norm_b = cheap_norm(generator)

        # Check the norms
        if norm_a > 1e-10 * norm_b:
            raise ValueError(
                'all '
                + generator_kind
                + ' must be Hermitian in zeeman-hilb '
                + 'and zeeman-wavef formalisms, and under '
                + "control.method='goodwin'."
            )


def _frobenius(matrix) -> float:
    """Frobenius norm of a dense or a sparse matrix.

    Parameters
    ----------
    matrix : np.ndarray or scipy.sparse.spmatrix
        Matrix whose Frobenius norm is required.

    Returns
    -------
    float
        Frobenius norm of the matrix.
    """

    # Sparse and dense norms live in different modules, and both default to Frobenius
    if sps.issparse(matrix):
        return float(sps.linalg.norm(matrix))
    return float(np.linalg.norm(matrix))


def _bound_report(bound) -> str:
    """Render an SNS penalty bound for the console, scalar or array."""

    # Lazy import of the integer formatter
    from spintropy import int2str

    # A scalar bound is printed as a signed number
    arr = np.asarray(bound)
    if arr.size == 1:
        return format(float(arr.reshape(-1)[0]), '+.9g')

    # An array bound is printed as its dimensions and its range
    return (
        'array '
        + int2str(arr.shape)
        + ', range ['
        + format(float(arr.min()), '+.9g')
        + ','
        + format(float(arr.max()), '+.9g')
        + ']'
    )


def _grumble(spin_system: dict, control: dict) -> None:
    """Consistency enforcement."""
    if not isinstance(spin_system, dict):
        raise ValueError('spin_system must be a Spinach data structure.')
    if not isinstance(control, dict):
        raise ValueError('control must be a structure.')
    if (
        'method' in control
        and control['method'] in ('newton', 'goodwin')
        and 'keyholes' in control
        and isinstance(control['keyholes'], list)
        and spin_system['bas']['formalism'] in ('sphten-liouv', 'zeeman-liouv', 'zeeman-wavef')
        and any(keyhole is not None for keyhole in control['keyholes'])
    ):
        raise ValueError('Liouville and wavefunction keyholes with Newton/Goodwin Hessians are not implemented.')
