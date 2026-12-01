"""
Tolerances and fundamental constants. Sets various accuracy cut-offs,
constants and tolerances used by the Spinach kernel. Syntax:

    spin_system, sys = tolerances(spin_system, sys)

Parameters:

    spin_system  - Spinach system description dictionary

    sys          - system specification dictionary described
                   in the input preparation section of
                   the manual

Outputs:

    spin_system  - updated system description dictionary

    sys          - system specification dictionary with
                   the tolerance sub-dictionary parsed out

Notes: direct calls and modifications to this function are discouraged:
       the accuracy settings should be modified by setting the sys['tols']
       dictionary, see the input preparation manual.

Translated from tolerances.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    hannah.hogben@chem.ox.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=tolerances.m

"""

from __future__ import annotations

import math
import numpy as np

from spintropy import num2str, report


def tolerances(spin_system: dict, sys: dict) -> tuple[dict, dict]:
    """
    Sets up tolerances and fundamental constants in the spin_system
    dictionary. Parses user-specified values from sys['tols'],
    falling back to defaults based on 'paranoia' or 'cowboy' modes.

    Parameters
    ----------
    spin_system : dict
        Spinach system description dictionary.

    sys : dict
        System specification dictionary, possibly containing
        a 'tols' sub-dictionary with user-specified tolerances.

    Returns
    -------
    spin_system : dict
        Updated system description dictionary with tolerances
        and fundamental constants in spin_system['tols'].

    sys : dict
        System specification dictionary with the 'tols'
        sub-dictionary removed after parsing.
    """

    # Check consistency
    _grumble(spin_system, sys)

    # Ensure tols sub-dictionary exists
    if 'tols' not in spin_system:
        spin_system['tols'] = {}

    # Determine mode flags
    enable = spin_system['sys']['enable']
    paranoia = 'paranoia' in enable
    cowboy = 'cowboy' in enable

    # Interaction tensor clean-up tolerance
    if 'tols' in sys and 'inter_cutoff' in sys.get('tols', {}):
        spin_system['tols']['inter_cutoff'] = sys['tols'].pop('inter_cutoff')
        report(
            spin_system,
            f'{"Drop interaction tensors with 2-norms below (Hz)":<65}'
            f'{spin_system["tols"]["inter_cutoff"]:<20.8e} (user-specified)',
        )
    elif paranoia:
        spin_system['tols']['inter_cutoff'] = np.finfo(float).eps
        report(
            spin_system,
            f'{"Drop interaction tensors with 2-norms below (Hz)":<65}'
            f'{spin_system["tols"]["inter_cutoff"]:<20.8e} (paranoid)',
        )
    elif cowboy:
        spin_system['tols']['inter_cutoff'] = 1e-2
        report(
            spin_system,
            f'{"Drop interaction tensors with 2-norms below (Hz)":<65}'
            f'{spin_system["tols"]["inter_cutoff"]:<20.8e} (loose)',
        )
    else:
        spin_system['tols']['inter_cutoff'] = 1e-10
        report(
            spin_system,
            f'{"Drop interaction tensors with 2-norms below (Hz)":<65}'
            f'{spin_system["tols"]["inter_cutoff"]:<20.8e} (safe default)',
        )

    # Liouvillian matrix element zero tolerance
    if 'tols' in sys and 'liouv_zero' in sys.get('tols', {}):
        spin_system['tols']['liouv_zero'] = sys['tols'].pop('liouv_zero')
        report(
            spin_system,
            f'{"Drop Liouvillian elements with norm below (rad/s)":<65}'
            f'{spin_system["tols"]["liouv_zero"]:<20.8e} (user-specified)',
        )
    elif paranoia:
        spin_system['tols']['liouv_zero'] = np.finfo(float).eps
        report(
            spin_system,
            f'{"Drop Liouvillian elements with norm below (rad/s)":<65}'
            f'{spin_system["tols"]["liouv_zero"]:<20.8e} (paranoid)',
        )
    elif cowboy:
        spin_system['tols']['liouv_zero'] = 1e-5
        report(
            spin_system,
            f'{"Drop Liouvillian elements with norm below (rad/s)":<65}'
            f'{spin_system["tols"]["liouv_zero"]:<20.8e} (loose)',
        )
    else:
        spin_system['tols']['liouv_zero'] = 1e-10
        report(
            spin_system,
            f'{"Drop Liouvillian elements with norm below (rad/s)":<65}'
            f'{spin_system["tols"]["liouv_zero"]:<20.8e} (safe default)',
        )

    # Relaxation superoperator element zero tolerance
    if 'tols' in sys and 'rlx_zero' in sys.get('tols', {}):
        spin_system['tols']['rlx_zero'] = sys['tols'].pop('rlx_zero')
        report(
            spin_system,
            f'{"Drop relaxation superoperator elements with norm below (Hz)":<65}'
            f'{spin_system["tols"]["rlx_zero"]:<20.8e} (user-specified)',
        )
    elif paranoia:
        spin_system['tols']['rlx_zero'] = np.finfo(float).eps
        report(
            spin_system,
            f'{"Drop relaxation superoperator elements with norm below (Hz)":<65}'
            f'{spin_system["tols"]["rlx_zero"]:<20.8e} (paranoid)',
        )
    elif cowboy:
        spin_system['tols']['rlx_zero'] = 1e-5
        report(
            spin_system,
            f'{"Drop relaxation superoperator elements with norm below (Hz)":<65}'
            f'{spin_system["tols"]["rlx_zero"]:<20.8e} (loose)',
        )
    else:
        spin_system['tols']['rlx_zero'] = 1e-10
        report(
            spin_system,
            f'{"Drop relaxation superoperator elements with norm below (Hz)":<65}'
            f'{spin_system["tols"]["rlx_zero"]:<20.8e} (safe default)',
        )

    # Propagator matrix element zero tolerance
    if 'tols' in sys and 'prop_chop' in sys.get('tols', {}):
        spin_system['tols']['prop_chop'] = sys['tols'].pop('prop_chop')
        report(
            spin_system,
            f'{"Drop propagator elements with norm below":<65}'
            f'{spin_system["tols"]["prop_chop"]:<20.8e} (user-specified)',
        )
    elif paranoia:
        spin_system['tols']['prop_chop'] = np.finfo(float).eps
        report(
            spin_system,
            f'{"Drop propagator elements with norm below":<65}{spin_system["tols"]["prop_chop"]:<20.8e} (paranoid)',
        )
    elif cowboy:
        spin_system['tols']['prop_chop'] = 1e-8
        report(
            spin_system,
            f'{"Drop propagator elements with norm below":<65}{spin_system["tols"]["prop_chop"]:<20.8e} (loose)',
        )
    else:
        spin_system['tols']['prop_chop'] = 1e-10
        report(
            spin_system,
            f'{"Drop propagator elements with norm below":<65}{spin_system["tols"]["prop_chop"]:<20.8e} (safe default)',
        )

    # Subspace population tolerance
    if 'tols' in sys and 'subs_drop' in sys.get('tols', {}):
        spin_system['tols']['subs_drop'] = sys['tols'].pop('subs_drop')
        report(
            spin_system,
            f'{"Drop subspaces with population below":<65}{spin_system["tols"]["subs_drop"]:<20.8e} (user-specified)',
        )
    elif paranoia:
        spin_system['tols']['subs_drop'] = np.finfo(float).eps
        report(
            spin_system,
            f'{"Drop subspaces with populations below":<65}{spin_system["tols"]["subs_drop"]:<20.8e} (paranoid)',
        )
    elif cowboy:
        spin_system['tols']['subs_drop'] = 1e-2
        report(
            spin_system,
            f'{"Drop subspaces with populations below":<65}{spin_system["tols"]["subs_drop"]:<20.8e} (loose)',
        )
    else:
        spin_system['tols']['subs_drop'] = 1e-10
        report(
            spin_system,
            f'{"Drop subspaces with populations below":<65}{spin_system["tols"]["subs_drop"]:<20.8e} (safe default)',
        )

    # Irrep population tolerance
    if 'tols' in sys and 'irrep_drop' in sys.get('tols', {}):
        spin_system['tols']['irrep_drop'] = sys['tols'].pop('irrep_drop')
        report(
            spin_system,
            f'{"Drop irreps with populations below":<65}{spin_system["tols"]["irrep_drop"]:<20.8e} (user-specified)',
        )
    elif paranoia:
        spin_system['tols']['irrep_drop'] = np.finfo(float).eps
        report(
            spin_system,
            f'{"Drop irreps with populations below":<65}{spin_system["tols"]["irrep_drop"]:<20.8e} (paranoid)',
        )
    elif cowboy:
        spin_system['tols']['irrep_drop'] = 1e-2
        report(
            spin_system, f'{"Drop irreps with populations below":<65}{spin_system["tols"]["irrep_drop"]:<20.8e} (loose)'
        )
    else:
        spin_system['tols']['irrep_drop'] = 1e-10
        report(
            spin_system,
            f'{"Drop irreps with populations below":<65}{spin_system["tols"]["irrep_drop"]:<20.8e} (safe default)',
        )

    # Steady state convergence tolerance
    if 'tols' in sys and 'stst_tol' in sys.get('tols', {}):
        spin_system['tols']['stst_tol'] = sys['tols'].pop('stst_tol')
        report(
            spin_system,
            f'{"Steady state convergence tolerance":<65}{spin_system["tols"]["stst_tol"]:<20.8e} (user-specified)',
        )
    elif paranoia:
        spin_system['tols']['stst_tol'] = np.finfo(float).eps
        report(
            spin_system,
            f'{"Steady state convergence tolerance":<65}{spin_system["tols"]["stst_tol"]:<20.8e} (paranoid)',
        )
    elif cowboy:
        spin_system['tols']['stst_tol'] = 1e-6
        report(
            spin_system,
            f'{"Steady state convergence tolerance":<65}{spin_system["tols"]["stst_tol"]:<20.8e} (loose)',
        )
    else:
        spin_system['tols']['stst_tol'] = 1e-8
        report(
            spin_system,
            f'{"Steady state convergence tolerance":<65}{spin_system["tols"]["stst_tol"]:<20.8e} (safe default)',
        )

    # ZTE sample length
    if 'tols' in sys and 'zte_nsteps' in sys.get('tols', {}):
        spin_system['tols']['zte_nsteps'] = sys['tols'].pop('zte_nsteps')
        report(
            spin_system,
            f'{"Number of time steps in ZTE sample":<65}'
            f'{num2str(spin_system["tols"]["zte_nsteps"]):<20} (user-specified)',
        )
    elif cowboy:
        spin_system['tols']['zte_nsteps'] = 16
        report(
            spin_system,
            f'{"Number of time steps in ZTE sample":<65}{num2str(spin_system["tols"]["zte_nsteps"]):<20} (loose)',
        )
    elif paranoia:
        spin_system['tols']['zte_nsteps'] = np.nan
        report(spin_system, f'{"Number of time steps in ZTE sample":<65}{"ZTE disabled":<20} (paranoid)')
    else:
        spin_system['tols']['zte_nsteps'] = 32
        report(
            spin_system,
            f'{"Number of time steps in ZTE sample":<65}'
            f'{num2str(spin_system["tols"]["zte_nsteps"]):<20} (safe default)',
        )

    # ZTE zero track tolerance
    if 'tols' in sys and 'zte_tol' in sys.get('tols', {}):
        spin_system['tols']['zte_tol'] = sys['tols'].pop('zte_tol')
        report(spin_system, f'{"ZTE track drop threshold":<65}{spin_system["tols"]["zte_tol"]:<20.8e} (user-specified)')
    elif cowboy:
        spin_system['tols']['zte_tol'] = 1e-6
        report(spin_system, f'{"ZTE track drop threshold":<65}{spin_system["tols"]["zte_tol"]:<20.8e} (loose)')
    elif paranoia:
        spin_system['tols']['zte_tol'] = np.nan
        report(spin_system, f'{"ZTE track drop threshold":<65}{"ZTE disabled":<20} (paranoid)')
    else:
        spin_system['tols']['zte_tol'] = 1e-24
        report(spin_system, f'{"ZTE track drop threshold":<65}{spin_system["tols"]["zte_tol"]:<20.8e} (safe default)')

    # ZTE state vector density threshold
    if 'tols' in sys and 'zte_maxden' in sys.get('tols', {}):
        spin_system['tols']['zte_maxden'] = sys['tols'].pop('zte_maxden')
        report(
            spin_system,
            f'{"ZTE off for state vector densities above":<65}'
            f'{num2str(spin_system["tols"]["zte_maxden"]):<20} (user-specified)',
        )
    elif paranoia:
        spin_system['tols']['zte_maxden'] = np.nan
        report(spin_system, f'{"ZTE off for state vector densities above":<65}{"ZTE disabled":<20} (paranoid)')
    else:
        spin_system['tols']['zte_maxden'] = 0.5
        report(
            spin_system,
            f'{"ZTE off for state vector densities above":<65}'
            f'{num2str(spin_system["tols"]["zte_maxden"]):<20} (safe default)',
        )

    # Proximity tolerance for dipolar couplings
    # (TODO: replace with energy tolerance)
    if 'tols' in sys and 'prox_cutoff' in sys.get('tols', {}):
        spin_system['tols']['prox_cutoff'] = sys['tols'].pop('prox_cutoff')
        report(
            spin_system,
            f'{"Drop dipolar couplings over more than (Angstrom)":<65}'
            f'{num2str(spin_system["tols"]["prox_cutoff"]):<20} (user-specified)',
        )
    elif paranoia:
        spin_system['tols']['prox_cutoff'] = np.inf
        report(
            spin_system,
            f'{"Drop dipolar couplings over more than (Angstrom)":<65}'
            f'{num2str(spin_system["tols"]["prox_cutoff"]):<20} (paranoid)',
        )
    elif cowboy:
        spin_system['tols']['prox_cutoff'] = 3.5
        report(
            spin_system,
            f'{"Drop dipolar couplings over more than (Angstrom)":<65}'
            f'{num2str(spin_system["tols"]["prox_cutoff"]):<20} (loose)',
        )
    else:
        spin_system['tols']['prox_cutoff'] = 100
        report(
            spin_system,
            f'{"Drop dipolar couplings over more than (Angstrom)":<65}'
            f'{num2str(spin_system["tols"]["prox_cutoff"]):<20} (safe default)',
        )

    # Krylov method switchover
    if 'tols' in sys and 'krylov_tol' in sys.get('tols', {}):
        spin_system['tols']['krylov_tol'] = sys['tols'].pop('krylov_tol')
        report(
            spin_system,
            f'{"Krylov propagation for dimensions above":<65}'
            f'{num2str(spin_system["tols"]["krylov_tol"]):<20} (user-specified)',
        )
    else:
        spin_system['tols']['krylov_tol'] = 10000
        report(
            spin_system,
            f'{"Krylov propagation for dimensions above":<65}'
            f'{num2str(spin_system["tols"]["krylov_tol"]):<20} (safe default)',
        )

    # Basis printing hush tolerance
    if 'tols' in sys and 'basis_hush' in sys.get('tols', {}):
        spin_system['tols']['basis_hush'] = sys['tols'].pop('basis_hush')
        report(
            spin_system,
            f'{"Basis set printing hush threshold":<65}'
            f'{num2str(spin_system["tols"]["basis_hush"]):<20} (user-specified)',
        )
    else:
        spin_system['tols']['basis_hush'] = 256
        report(
            spin_system,
            f'{"Basis set printing hush threshold":<65}{num2str(spin_system["tols"]["basis_hush"]):<20} (safe default)',
        )

    # Subspace bundle size
    if 'tols' in sys and 'merge_dim' in sys.get('tols', {}):
        spin_system['tols']['merge_dim'] = sys['tols'].pop('merge_dim')
        report(
            spin_system,
            f'{"Collect small subspaces into bundles of dimension":<65}'
            f'{num2str(spin_system["tols"]["merge_dim"]):<20} (user-specified)',
        )
    else:
        spin_system['tols']['merge_dim'] = 1000
        report(
            spin_system,
            f'{"Collect small subspaces into bundles of dimension":<65}'
            f'{num2str(spin_system["tols"]["merge_dim"]):<20} (safe default)',
        )

    # Sparse algebra tolerance on density
    if 'tols' in sys and 'dense_matrix' in sys.get('tols', {}):
        spin_system['tols']['dense_matrix'] = sys['tols'].pop('dense_matrix')
        report(
            spin_system,
            f'{"Force sparse algebra for matrix density below":<65}'
            f'{num2str(spin_system["tols"]["dense_matrix"]):<20} (user-specified)',
        )
    else:
        spin_system['tols']['dense_matrix'] = 0.15
        report(
            spin_system,
            f'{"Force sparse algebra for matrix density below":<65}'
            f'{num2str(spin_system["tols"]["dense_matrix"]):<20} (safe default)',
        )

    # Sparse algebra tolerance on dimension
    if 'tols' in sys and 'small_matrix' in sys.get('tols', {}):
        spin_system['tols']['small_matrix'] = sys['tols'].pop('small_matrix')
        report(
            spin_system,
            f'{"Force full algebra for matrix dimension below":<65}'
            f'{num2str(spin_system["tols"]["small_matrix"]):<20} (user-specified)',
        )
    else:
        spin_system['tols']['small_matrix'] = 200
        report(
            spin_system,
            f'{"Force full algebra for matrix dimension below":<65}'
            f'{num2str(spin_system["tols"]["small_matrix"]):<20} (safe default)',
        )

    # Relative accuracy of the elements of Redfield superoperator
    if 'tols' in sys and 'rlx_integration' in sys.get('tols', {}):
        spin_system['tols']['rlx_integration'] = sys['tols'].pop('rlx_integration')
        report(
            spin_system,
            f'{"Rel. acc. for the elements of Redfield superoperator":<65}'
            f'{spin_system["tols"]["rlx_integration"]:<20.8e} (user-specified)',
        )
    elif paranoia:
        spin_system['tols']['rlx_integration'] = 1e-6
        report(
            spin_system,
            f'{"Rel. acc. for the elements of Redfield superoperator":<65}'
            f'{spin_system["tols"]["rlx_integration"]:<20.8e} (paranoid)',
        )
    elif cowboy:
        spin_system['tols']['rlx_integration'] = 1e-2
        report(
            spin_system,
            f'{"Rel. acc. for the elements of Redfield superoperator":<65}'
            f'{spin_system["tols"]["rlx_integration"]:<20.8e} (loose)',
        )
    else:
        spin_system['tols']['rlx_integration'] = 1e-4
        report(
            spin_system,
            f'{"Rel. acc. for the elements of Redfield superoperator":<65}'
            f'{spin_system["tols"]["rlx_integration"]:<20.8e} (safe default)',
        )

    # Algorithm selection for propagator derivatives
    if 'tols' in sys and 'dP_method' in sys.get('tols', {}):
        spin_system['tols']['dP_method'] = sys['tols'].pop('dP_method')
        report(
            spin_system,
            f'{"Matrix exponential differentiation algorithm":<65}'
            f'{spin_system["tols"]["dP_method"]:<20} (user-specified)',
        )
    else:
        spin_system['tols']['dP_method'] = 'auxmat'
        report(
            spin_system,
            f'{"Matrix exponential differentiation algorithm":<65}'
            f'{spin_system["tols"]["dP_method"]:<20} (safe default)',
        )

    # Number of PBC images for dipolar couplings
    if 'tols' in sys and 'dd_ncells' in sys.get('tols', {}):
        spin_system['tols']['dd_ncells'] = sys['tols'].pop('dd_ncells')
        report(
            spin_system,
            f'{"Number of PBC images for DD couplings in PBC systems":<65}'
            f'{num2str(spin_system["tols"]["dd_ncells"]):<20} (user-specified)',
        )
    else:
        spin_system['tols']['dd_ncells'] = 2
        report(
            spin_system,
            f'{"Number of PBC images for DD couplings in PBC systems":<65}'
            f'{num2str(spin_system["tols"]["dd_ncells"]):<20} (safe default)',
        )

    # Cache storage timeout
    if 'tols' in sys and 'cache_mem' in sys.get('tols', {}):
        spin_system['tols']['cache_mem'] = sys['tols'].pop('cache_mem')
        report(
            spin_system,
            f'{"Number of days before a cache record is deleted":<65}'
            f'{num2str(spin_system["tols"]["cache_mem"]):<20} (user-specified)',
        )
    else:
        spin_system['tols']['cache_mem'] = 365
        report(
            spin_system,
            f'{"Number of days before a cache record is deleted":<65}'
            f'{num2str(spin_system["tols"]["cache_mem"]):<20} (safe default)',
        )

    # Fundamental constants
    # J*s, exact number
    spin_system['tols']['hbar'] = 6.62607015e-34 / (2 * math.pi)
    report(spin_system, f'{"Planck constant (hbar)":<65}{spin_system["tols"]["hbar"]:<20.8e}')

    # J*K^{-1}, exact number
    spin_system['tols']['kbol'] = 1.380649e-23
    report(spin_system, f'{"Boltzmann constant (k)":<65}{spin_system["tols"]["kbol"]:<20.8e}')

    # Free electron g-factor, CODATA 2022
    spin_system['tols']['freeg'] = 2.00231930436092
    report(spin_system, f'{"Free electron g-factor":<65}{spin_system["tols"]["freeg"]:<20.8e}')

    # N A^-2 = T^2 m^3 J^-1, CODATA 2022
    spin_system['tols']['mu0'] = 1.25663706127e-6
    report(spin_system, f'{"Vacuum permeability":<65}{spin_system["tols"]["mu0"]:<20.8e}')

    # J T^-1, CODATA 2022
    spin_system['tols']['muB'] = 9.2740100657e-24
    report(spin_system, f'{"Bohr magneton":<65}{spin_system["tols"]["muB"]:<20.8e}')

    # Paranoia switches
    # DIV: b684d499948d5ab26eea84
    if paranoia:
        # Make sure zero track elimination is disabled
        if 'disable' not in spin_system['sys']:
            spin_system['sys']['disable'] = []
        if 'zte' not in spin_system['sys']['disable']:
            spin_system['sys']['disable'].append('zte')

        # Make sure operator, Hamiltonian, and propagator caching is not enabled
        spin_system['sys']['enable'] = [
            e for e in spin_system['sys']['enable'] if e not in ('op_cache', 'prop_cache', 'ham_cache')
        ]

    # Catch unparsed options
    if 'tols' in sys:
        unparsed = list(sys['tols'].keys())
        if unparsed:
            for name in unparsed:
                report(spin_system, 'unrecognised option - ' + name)
            raise ValueError("unrecognised options in sys['tols']")
        del sys['tols']

    return spin_system, sys


def _grumble(spin_system: dict, sys: dict) -> None:
    """Consistency enforcement for tolerances function inputs."""

    # DIV: 0f8de6ef34ab428346c178
    if 'tols' in sys and 'inter_cutoff' in sys.get('tols', {}):
        val = sys['tols']['inter_cutoff']
        if not isinstance(val, (int, float)) or not np.isreal(val) or np.isnan(val) or val < 0:
            raise ValueError("sys['tols']['inter_cutoff'] must be a non-negative real number.")

    if 'tols' in sys and 'liouv_zero' in sys.get('tols', {}):
        val = sys['tols']['liouv_zero']
        if not isinstance(val, (int, float)) or not np.isreal(val) or np.isnan(val) or val < 0:
            raise ValueError("sys['tols']['liouv_zero'] must be a non-negative real number.")

    if 'tols' in sys and 'prop_chop' in sys.get('tols', {}):
        val = sys['tols']['prop_chop']
        if not isinstance(val, (int, float)) or not np.isreal(val) or np.isnan(val) or val < 0:
            raise ValueError("sys['tols']['prop_chop'] must be a non-negative real number.")

    if 'tols' in sys and 'subs_drop' in sys.get('tols', {}):
        val = sys['tols']['subs_drop']
        if not isinstance(val, (int, float)) or not np.isreal(val) or np.isnan(val) or val < 0:
            raise ValueError("sys['tols']['subs_drop'] must be a non-negative real number.")

    if 'tols' in sys and 'irrep_drop' in sys.get('tols', {}):
        val = sys['tols']['irrep_drop']
        if not isinstance(val, (int, float)) or not np.isreal(val) or np.isnan(val) or val < 0:
            raise ValueError("sys['tols']['irrep_drop'] must be a non-negative real number.")

    if 'tols' in sys and 'path_drop' in sys.get('tols', {}):
        val = sys['tols']['path_drop']
        if not isinstance(val, (int, float)) or not np.isreal(val) or np.isnan(val) or val < 0:
            raise ValueError("sys['tols']['path_drop'] must be a non-negative real number.")

    if 'tols' in sys and 'zte_tol' in sys.get('tols', {}):
        val = sys['tols']['zte_tol']
        if not isinstance(val, (int, float)) or not np.isreal(val) or np.isnan(val) or val < 0:
            raise ValueError("sys['tols']['zte_tol'] must be a non-negative real number.")

    if 'tols' in sys and 'zte_nsteps' in sys.get('tols', {}):
        val = sys['tols']['zte_nsteps']
        if not isinstance(val, (int, float)) or not np.isreal(val) or np.isnan(val) or val % 1 != 0 or val < 1:
            raise ValueError("sys['tols']['zte_nsteps'] must be a positive real integer.")

    if 'tols' in sys and 'zte_maxden' in sys.get('tols', {}):
        val = sys['tols']['zte_maxden']
        if not isinstance(val, (int, float)) or not np.isreal(val) or np.isnan(val) or val < 0 or val > 1:
            raise ValueError("sys['tols']['zte_maxden'] must be a real number between 0 and 1.")

    if 'tols' in sys and 'dense_matrix' in sys.get('tols', {}):
        val = sys['tols']['dense_matrix']
        if not isinstance(val, (int, float)) or not np.isreal(val) or np.isnan(val) or val < 0 or val > 1:
            raise ValueError("sys['tols']['dense_matrix'] must be a real number between 0 and 1.")

    if 'tols' in sys and 'rlx_integration' in sys.get('tols', {}):
        val = sys['tols']['rlx_integration']
        if not isinstance(val, (int, float)) or not np.isreal(val) or np.isnan(val) or val <= 0:
            raise ValueError("sys['tols']['rlx_integration'] must be a positive real number.")

    if 'tols' in sys and 'prox_cutoff' in sys.get('tols', {}):
        val = sys['tols']['prox_cutoff']
        if not isinstance(val, (int, float)) or not np.isreal(val) or np.isnan(val) or val < 0:
            raise ValueError("sys['tols']['prox_cutoff'] must be a non-negative real number.")

    if 'tols' in sys and 'krylov_tol' in sys.get('tols', {}):
        val = sys['tols']['krylov_tol']
        if not isinstance(val, (int, float)) or not np.isreal(val) or np.isnan(val) or val % 1 != 0 or val < 1:
            raise ValueError("sys['tols']['krylov_tol'] must be a positive real integer.")

    if 'tols' in sys and 'basis_hush' in sys.get('tols', {}):
        val = sys['tols']['basis_hush']
        if not isinstance(val, (int, float)) or not np.isreal(val) or np.isnan(val) or val % 1 != 0 or val < 1:
            raise ValueError("sys['tols']['basis_hush'] must be a positive real integer.")

    if 'tols' in sys and 'merge_dim' in sys.get('tols', {}):
        val = sys['tols']['merge_dim']
        if not isinstance(val, (int, float)) or not np.isreal(val) or np.isnan(val) or val % 1 != 0 or val < 1:
            raise ValueError("sys['tols']['merge_dim'] must be a positive real integer.")

    if 'tols' in sys and 'small_matrix' in sys.get('tols', {}):
        val = sys['tols']['small_matrix']
        if not isinstance(val, (int, float)) or not np.isreal(val) or np.isnan(val) or val % 1 != 0 or val < 1:
            raise ValueError("sys['tols']['small_matrix'] must be a positive real integer.")

    if 'tols' in sys and 'dd_ncells' in sys.get('tols', {}):
        val = sys['tols']['dd_ncells']
        if not isinstance(val, (int, float)) or not np.isreal(val) or np.isnan(val) or val % 1 != 0 or val < 1:
            raise ValueError("sys['tols']['dd_ncells'] must be a positive real integer.")

    if 'tols' in sys and 'cache_mem' in sys.get('tols', {}):
        val = sys['tols']['cache_mem']
        if not isinstance(val, (int, float)) or not np.isreal(val) or np.isnan(val) or val < 0:
            raise ValueError("sys['tols']['cache_mem'] must be a non-negative real number.")

    if 'tols' in sys and 'dP_method' in sys.get('tols', {}):
        val = sys['tols']['dP_method']
        if not isinstance(val, str):
            raise ValueError("sys['tols']['dP_method'] must be a character string.")


# Man once surrendering his reason, has no remaining guard against
# absurdities the most monstrous, and like a ship without rudder,
# is the sport of every wind.
#
# Thomas Jefferson
