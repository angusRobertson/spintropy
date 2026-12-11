"""
The entry function of the Spinach kernel that creates the spin
system dictionary that the rest of the library requires to run. It
checks and absorbs interaction specifications, and writes some
useful diagnostics to the console. Syntax:

    spin_system = create(sys, inter)

Parameters:

    sys    - spin system and instrument specification dictionary,
             see the spin system specification section of the online
             manual

    inter  - interaction specification dictionary, see the spin
             system specification section of the online manual

Outputs:

    spin_system  - the primary dictionary used by Spinach to store
                   simulation information

Note: inter['modes']['carriers'] declares, for each bosonic mode, the labo-
      ratory frequency of the rotating frame in which inter['modes']['frqs']
      is specified; declared frequencies are then detunings and may be
      negative, and thermal occupations are computed from the physical
      frequency, meaning the sum of the carrier and the detuning.

Note: inter['modes']['t2_times'] is interpreted at the declared temperature:
      the pure dephasing rate is extracted as 1/T2-kappa*(1+2*nbar)/2,
      where kappa is the amplitude damping rate and nbar the thermal
      occupation at the physical mode frequency.

Note: quadrature operators of bosonic modes follow the (a+a')/sqrt(2)
      normalisation everywhere, in inter['modes']['longitudinal'] as well
      as in the modulation channels.

Translated from create.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    hannah.hogben@chem.ox.ac.uk
    kpervushin@ntu.edu.sg
    luke.edwards@chem.ox.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=create.m

"""

from __future__ import annotations

import os
import re
import copy
import time

import numpy as np
import scipy.sparse as sps

from spintropy._paths import scratch_dir
from spintropy.kernel.backend import set_backend
from spintropy.kernel.utilities.parallel import _running_pool_width
from spintropy.kernel.utilities.poolsize import _request_pool_width
from spintropy import (
    report,
    banner,
    summary_zeeman,
    summary_chemistry,
    summary_coordinates,
    summary_pbc,
    summary_couplings,
    summary_rlx_lindblad,
    summary_rlx_nott,
    summary_rlx_weiz,
    tolerances,
    existentials,
    spin,
    isnucleus,
    isworkernode,
    poolsize,
    dipolar,
    autoexec,
    md5_hash,
    euler2dcm,
    xyz2pms,
    wigner,
    num2str,
    int2str,
    summary_modes,
    summary_mode_coup,
    summary_mode_mods,
)

# The complete schema of inter['modes']
_MODE_FIELDS = frozenset(
    {
        'frqs',
        'carriers',
        'anharms',
        'lifetimes',
        'linewidths',
        'qfactors',
        't2_times',
        'exchange',
        'kerr',
        'longitudinal',
        'dispersive',
        'coupling_mod',
        'zeeman_mod',
    }
)

# Every top-level inter field this function consumes
# DIV: fce02a6e6ae7c6d2ac6f3a
_INTER_FIELDS = frozenset(
    {
        'chem',
        'coordinates',
        'coupling',
        'damp_rate',
        'equilibrium',
        'giant',
        'ignore',
        'lind_r1_rates',
        'lind_r2_rates',
        'modes',
        'nott_r1e',
        'nott_r1n',
        'nott_r2e',
        'nott_r2n',
        'nz_onshell',
        'nz_shift',
        'order_matrix',
        'pbc',
        'r1_rates',
        'r2_rates',
        'relaxation',
        'rlx_dfs',
        'rlx_keep',
        'srfk_mdepth',
        'srfk_tau_c',
        'srsk_sources',
        'suscept',
        'tau_c',
        'temperature',
        'weiz_r1d',
        'weiz_r1e',
        'weiz_r1n',
        'weiz_r2d',
        'weiz_r2e',
        'weiz_r2n',
        'zeeman',
    }
)


def create(sys: dict, inter: dict) -> dict:
    """Creates the spin system dictionary from user-supplied specifications.

    Parameters
    ----------
    sys : dict
        Spin system and instrument specification dictionary.

    inter : dict
        Interaction specification dictionary.

    Returns
    -------
    spin_system : dict
        The primary dictionary used by Spinach to store all simulation
        information, including composition, interactions, relaxation,
        tolerances, and system settings.
    """

    # Work on copies so we can pop fields without mutating user input
    sys = copy.deepcopy(sys)
    inter = copy.deepcopy(inter)

    # Validate input
    _grumble(sys, inter)

    # Initialise the spin_system dictionary
    spin_system: dict = {'sys': {}, 'comp': {}, 'inter': {}, 'rlx': {}, 'tols': {}, 'chem': {}}

    # Locate the root directory (spintropy package directory)
    # __file__ is .../spintropy/kernel/create.py, so two levels up
    # gives .../spintropy/ which is the package root
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    spin_system['sys']['root_dir'] = root_dir

    # Run overrides
    sys = autoexec(sys)

    # Run existential checks
    if ('disable' not in sys) or ('hygiene' not in sys.get('disable', [])):
        existentials()

    # Decide output destination
    if 'output' in sys:
        # String specifications
        if sys['output'] == 'hush':
            # Hush the output
            spin_system['sys']['output'] = 'hush'

        elif sys['output'] == 'console':
            # Print to the console
            spin_system['sys']['output'] = 1

        else:
            # Print to a user-specified file
            spin_system['sys']['output'] = open(sys['output'], 'a')

        # Parse out
        del sys['output']

    else:
        # Print to the console
        spin_system['sys']['output'] = 1

    # Decide scratch destination
    if 'scratch' in sys:
        # Scratch to a user-specified directory
        spin_system['sys']['scratch'] = sys['scratch']

        # Parse out
        del sys['scratch']

    else:
        # Scratch to the per-user cache directory
        # DIV: 2c8b03e6ad749f105bae32
        spin_system['sys']['scratch'] = scratch_dir()

    # If scratch directory does not exist, create it
    if not os.path.isdir(spin_system['sys']['scratch']):
        os.makedirs(spin_system['sys']['scratch'], exist_ok=True)

    # Refuse a scratch directory that cannot be written into
    # DIV: bc92410033c81a47e51544
    if not os.access(spin_system['sys']['scratch'], os.W_OK | os.X_OK):
        raise ValueError(f'Unable to write into {spin_system["sys"]["scratch"]}')

    # Report scratch location
    report(spin_system, 'scratch location: ' + spin_system['sys']['scratch'])

    # Show version banner
    banner(spin_system, 'version_banner')

    # Internal algorithms to disable
    if 'disable' in sys:
        # Absorb user-specified values
        spin_system['sys']['disable'] = sys['disable']

        # Parse out
        del sys['disable']

    else:
        # Disable nothing by default
        spin_system['sys']['disable'] = []

    # Internal algorithms to enable
    if 'enable' in sys:
        # Absorb user-specified values
        spin_system['sys']['enable'] = sys['enable']

        # Parse out
        del sys['enable']

    else:
        # Enable nothing by default
        spin_system['sys']['enable'] = []

    # Process internal tolerances
    spin_system, sys = tolerances(spin_system, sys)

    # Disabled features report
    if spin_system['sys']['disable']:
        report(spin_system, 'WARNING: the following functionality is disabled by the user')
        if 'hygiene' in spin_system['sys']['disable']:
            report(spin_system, '         > health checks at start-up')
        if 'pt' in spin_system['sys']['disable']:
            report(spin_system, '         > detection of non-interacting subspaces')
        if 'symmetry' in spin_system['sys']['disable']:
            report(spin_system, '         > permutation symmetry factorisation')
        if 'krylov' in spin_system['sys']['disable']:
            report(spin_system, '         > Krylov propagation inside evolution() function')
        if 'clean-up' in spin_system['sys']['disable']:
            report(spin_system, '         > sparse array clean-up')
        if 'dss' in spin_system['sys']['disable']:
            report(spin_system, '         > destination state screening inside evolution() function')
        if 'expv' in spin_system['sys']['disable']:
            report(spin_system, '         > Krylov propagation inside step() function')
        if 'trajlevel' in spin_system['sys']['disable']:
            report(spin_system, '         > trajectory analysis inside evolution() function')
        if 'merge' in spin_system['sys']['disable']:
            report(spin_system, '         > small subspace merging inside evolution() function')
        if 'colorbar' in spin_system['sys']['disable']:
            report(spin_system, '         > colorbar drawing by plotting utilities')
        if 'asyredf' in spin_system['sys']['disable']:
            report(spin_system, '         > asynchronous Redfied superoperator evaluation')

    # Enabled features report
    if spin_system['sys']['enable']:
        report(spin_system, 'WARNING: the following functionality is enabled by the user')
        if 'zte' in spin_system['sys']['enable']:
            report(spin_system, '         > elimination of unpopulated states')
        if 'gpu' in spin_system['sys']['enable']:
            report(spin_system, '         > GPU arithmetic')
        if 'op_cache' in spin_system['sys']['enable']:
            report(spin_system, '         > operator caching')
        if 'ham_cache' in spin_system['sys']['enable']:
            report(spin_system, '         > Hamiltonian caching')
        if 'prop_cache' in spin_system['sys']['enable']:
            report(spin_system, '         > propagator caching')
        if 'greedy' in spin_system['sys']['enable']:
            report(spin_system, '         > greedy parallelisation')
        if 'paranoia' in spin_system['sys']['enable']:
            report(spin_system, '         > paranoid numerical accuracy settings')
        if 'cowboy' in spin_system['sys']['enable']:
            report(spin_system, '         > loose numerical accuracy settings')
        if 'polyadic' in spin_system['sys']['enable']:
            report(spin_system, '         > polyadic arithmetic with spatial degrees of freedom')
        if 'dafuq' in spin_system['sys']['enable']:
            report(spin_system, '         > detailed parallel profiling')
        if 'sodd' in spin_system['sys']['enable']:
            report(spin_system, '         > spin-orbit corrections to dipolar couplings')

    # Get a unique job identifier
    spin_system['sys']['job_id'] = md5_hash([time.time(), os.getpid()])
    report(spin_system, 'job identifier: ' + spin_system['sys']['job_id'])

    # DIV: 98e6ee92d6087e471c0b69

    # Head node setup
    if not isworkernode():
        # Shuffle the random number generator
        np.random.seed(None)
        report(spin_system, 'random number generator shuffled')

        # Check for running pools
        # DIV: 1cbfeb855aa93355b540a8
        running_width = _running_pool_width()
        if running_width is not None:
            # Use the existing pool
            spin_system['sys']['parallel'] = ['processes', running_width]
            report(spin_system, 'a running Spinach parallel pool found:')
            report(spin_system, '         > parallel profile: ' + spin_system['sys']['parallel'][0])
            report(spin_system, '         > worker processes: ' + num2str(spin_system['sys']['parallel'][1]))
            report(spin_system, 'WARNING - this pool will be re-used')

        else:
            # Absorb parallel profile, the default asking for no worker count
            if 'parallel' in sys:
                profile = sys['parallel'][0]
                workers = int(sys['parallel'][1])
            else:
                profile = 'processes'
                workers = None

            # Only the process pool exists here, and 'local' is its older name
            # DIV: 9d4d579dcb69b73945e21d
            if profile not in ('processes', 'local'):
                report(
                    spin_system,
                    "WARNING - parallel profile '" + profile + "' is not available, the process pool will be used",
                )

            # Set the width that the first parallel loop starts the pool with
            _request_pool_width(workers)
            spin_system['sys']['parallel'] = ['processes', poolsize()]
            report(spin_system, 'parallel pool parameters, applied at the first parallel loop:')
            report(spin_system, '         > parallel profile:  ' + spin_system['sys']['parallel'][0])
            report(spin_system, '         > workers requested: ' + num2str(poolsize() if workers is None else workers))

    # Parse out parallel settings
    if 'parallel' in sys:
        del sys['parallel']
    if 'parprops' in sys:
        del sys['parprops']

    # DIV: b77214cff22ac710278261

    # GPU initialization
    # SPINTROPY_FORCE_GPU=1 adds GPU to sys.enable, for testing the GPU paths; it is
    # read before the suppressor below, so that SPINTROPY_DISABLE_GPU wins over it
    if os.environ.get('SPINTROPY_FORCE_GPU', '0') == '1' and 'gpu' not in spin_system['sys']['enable']:
        report(spin_system, 'SPINTROPY_FORCE_GPU set - GPU added to sys.enable')
        spin_system['sys']['enable'] = list(spin_system['sys']['enable']) + ['gpu']

    # SPINTROPY_DISABLE_GPU=1 suppresses GPU entirely (CPU benchmarking).
    if os.environ.get('SPINTROPY_DISABLE_GPU', '0') == '1' and 'gpu' in spin_system['sys']['enable']:
        report(spin_system, 'SPINTROPY_DISABLE_GPU set - GPU suppressed, running on CPU')
        spin_system['sys']['enable'] = [x for x in spin_system['sys']['enable'] if x != 'gpu']

    if 'gpu' in spin_system['sys']['enable']:
        try:
            # Check CuPy availability
            import cupy

            # Detect GPU devices
            device_count = cupy.cuda.runtime.getDeviceCount()
            if device_count == 0:
                raise RuntimeError('no CUDA capable GPUs found')

            # Select GPU device (respect sys.gpuids if specified)
            # GAP: e97089cf3e6f9e2b31517c
            gpu_id = 0
            if 'gpuids' in sys:
                gpu_id = sys['gpuids'][0] if isinstance(sys['gpuids'], list) else sys['gpuids']
            if gpu_id >= device_count:
                raise RuntimeError(f'GPU device {gpu_id} requested but only {device_count} device(s) available')

            # The head node selects the device, the backend and the memory reset;
            # a worker keeps the device and the backend its pool gave it
            # DIV: 87f27996a5ba6b9a22ee9a
            if isworkernode():
                gpu_id = cupy.cuda.Device().id
            else:
                cupy.cuda.Device(gpu_id).use()

            # Get device info
            props = cupy.cuda.runtime.getDeviceProperties(gpu_id)
            device_name = props['name']
            if isinstance(device_name, bytes):
                device_name = device_name.decode('utf-8')
            total_mem = cupy.cuda.Device(gpu_id).mem_info[1]

            # Clear GPU memory on the head node, unless memory hygiene is disabled
            if (not isworkernode()) and ('hygiene' not in spin_system['sys']['disable']):
                cupy.get_default_memory_pool().free_all_blocks()
                cupy.get_default_pinned_memory_pool().free_all_blocks()

            # Activate GPU backend
            if not isworkernode():
                set_backend('gpu')

            # Store device info in spin_system
            spin_system['sys']['gpu_info'] = {
                'device_id': gpu_id,
                'device_name': device_name,
                'total_memory': total_mem,
            }

            # Report GPU device
            report(spin_system, f'GPU initialized: {device_name}, {total_mem / (1024**3):.1f} GB')

        except (ImportError, RuntimeError) as e:
            # Graceful fallback to CPU
            report(spin_system, f'GPU not available ({e}) - running on CPU...')
            spin_system['sys']['enable'] = [x for x in spin_system['sys']['enable'] if x != 'gpu']

    # Spin system banner
    banner(spin_system, 'spin_system_banner')

    # Number and types of particles
    spin_system['comp']['isotopes'] = sys['isotopes']
    spin_system['comp']['nspins'] = len(spin_system['comp']['isotopes'])
    spin_system['comp']['types'] = [None] * spin_system['comp']['nspins']
    for n in range(spin_system['comp']['nspins']):
        # Determine the particle type
        name = spin_system['comp']['isotopes'][n]
        # DIV: 7b0f2c4a91d6e35c8af204
        if re.fullmatch(r'[CVT]\d+', name):
            # Cavity mode, phonon mode, or transmon, Weil algebra
            spin_system['comp']['types'][n] = name[0]

        else:
            # Spin, Lie algebra
            spin_system['comp']['types'][n] = 'S'

    del sys['isotopes']

    # Hash isotopes array for caching operations later
    if 'op_cache' in spin_system['sys']['enable'] or 'ham_cache' in spin_system['sys']['enable']:
        spin_system['comp']['iso_hash'] = md5_hash(spin_system['comp']['isotopes'])

    # Text labels for spins
    if 'labels' in sys:
        # Get labels from the user
        spin_system['comp']['labels'] = sys['labels']
        del sys['labels']

    else:
        # Set labels to empty
        spin_system['comp']['labels'] = [None] * spin_system['comp']['nspins']

    # Multiplicities and magnetogyric ratios
    nspins = spin_system['comp']['nspins']
    spin_system['comp']['mults'] = np.zeros(nspins, dtype=int)
    spin_system['inter']['gammas'] = np.zeros(nspins)
    for n in range(nspins):
        mult_n, gamma_n, _ = spin(spin_system['comp']['isotopes'][n])
        spin_system['inter']['gammas'][n] = gamma_n
        spin_system['comp']['mults'][n] = mult_n

    # Report spin count
    n_zero_spin = int(np.sum(spin_system['comp']['mults'] == 1))
    report(
        spin_system,
        'a total of '
        + num2str(nspins)
        + ' particles in the simulation, of which '
        + num2str(n_zero_spin)
        + ' have a zero spin.',
    )

    # Primary magnet
    spin_system['inter']['magnet'] = sys['magnet']
    del sys['magnet']

    # Report magnetic field
    proton_gamma = spin('1H')[1]
    electron_gamma = spin('E')[1]
    report(
        spin_system,
        'magnetic induction of '
        + f'{spin_system["inter"]["magnet"]:.5g}'
        + ' Tesla ('
        + f'{-1e-6 * spin_system["inter"]["magnet"] * proton_gamma / (2 * np.pi):.5g}'
        + ' MHz proton frequency, '
        + f'{-1e-9 * spin_system["inter"]["magnet"] * electron_gamma / (2 * np.pi):.5g}'
        + ' GHz electron frequency).',
    )

    # Compute carrier frequencies
    spin_system['inter']['basefrqs'] = -spin_system['inter']['gammas'] * spin_system['inter']['magnet']

    # Absorb bosonic mode parameters
    if 'modes' in inter:
        # Locate bosonic modes
        mode_mask = np.array([t in ('C', 'V', 'T') for t in spin_system['comp']['types']])

        # Preallocate per-mode parameter arrays
        spin_system['inter']['modes'] = {}
        # DIV: 79b4e87136fc0642ecd75e
        modes = spin_system['inter']['modes']
        modes['frqs'] = np.zeros(nspins)
        modes['carriers'] = np.zeros(nspins)
        modes['anharms'] = np.zeros(nspins)
        modes['damp'] = np.zeros(nspins)
        modes['dephase'] = np.zeros(nspins)

        # Preallocate pairwise coupling arrays
        modes['exchange'] = [[None] * nspins for _ in range(nspins)]
        modes['kerr'] = [[None] * nspins for _ in range(nspins)]
        modes['longitudinal'] = [[None] * nspins for _ in range(nspins)]
        modes['dispersive'] = [[None] * nspins for _ in range(nspins)]
        modes['coupling_mod'] = [[None] * nspins for _ in range(nspins)]
        modes['zeeman_mod'] = [[None] * nspins for _ in range(nspins)]

        # Absorb mode frequencies
        if 'frqs' in inter['modes']:
            for n in np.flatnonzero(mode_mask):
                if not _mode_empty(inter['modes']['frqs'][n]):
                    modes['frqs'][n] = 2 * np.pi * inter['modes']['frqs'][n]

        # Absorb rotating frame carrier frequencies
        if 'carriers' in inter['modes']:
            for n in np.flatnonzero(mode_mask):
                if not _mode_empty(inter['modes']['carriers'][n]):
                    modes['carriers'][n] = 2 * np.pi * inter['modes']['carriers'][n]

        # Absorb mode anharmonicities
        if 'anharms' in inter['modes']:
            for n in np.flatnonzero(mode_mask):
                if not _mode_empty(inter['modes']['anharms'][n]):
                    modes['anharms'][n] = 2 * np.pi * inter['modes']['anharms'][n]
                    if inter['modes']['anharms'][n] > 0 and spin_system['comp']['types'][n] == 'T':
                        report(spin_system, 'WARNING - positive anharmonicity on transmon ' + int2str(n + 1))

        # Physical mode frequencies, laboratory carriers included where declared
        phys_frqs = np.abs(modes['frqs'])
        carr_mask = modes['carriers'] > 0
        phys_frqs[carr_mask] = modes['carriers'][carr_mask] + modes['frqs'][carr_mask]

        # Absorb mode damping in its three equivalent forms
        for n in np.flatnonzero(mode_mask):
            # KEEP: bc16ac4921f06f57803233
            if 'lifetimes' in inter['modes'] and not _mode_empty(inter['modes']['lifetimes'][n]):
                modes['damp'][n] = 1 / inter['modes']['lifetimes'][n]

            elif 'linewidths' in inter['modes'] and not _mode_empty(inter['modes']['linewidths'][n]):
                modes['damp'][n] = 2 * np.pi * inter['modes']['linewidths'][n]

            # KEEP: b8f24d972b96d2516a7ef4
            elif 'qfactors' in inter['modes'] and not _mode_empty(inter['modes']['qfactors'][n]):
                modes['damp'][n] = phys_frqs[n] / inter['modes']['qfactors'][n]

        # Refuse the default temperature when the modes are damped
        # KEEP: be2becc3bd3132d02b884b
        if 'temperature' not in inter and np.any(modes['damp'] > 0):
            nbar_list = ''
            for n in np.flatnonzero(modes['damp'] > 0):
                # DIV: 82c0cbf7c3cad005ed2957
                with np.errstate(divide='ignore', over='ignore'):
                    nbar_298 = 1 / (
                        np.exp(spin_system['tols']['hbar'] * phys_frqs[n] / (spin_system['tols']['kbol'] * 298)) - 1
                    )
                nbar_list = nbar_list + ' mode ' + int2str(n + 1) + ': nbar=' + num2str(nbar_298, 4) + ';'
            raise ValueError(
                'bosonic mode damping is specified, but inter.temperature is not; '
                'the 298 Kelvin default would give' + nbar_list + ' supply inter.temperature '
                'explicitly, zero selects the zero temperature limit for mode baths.'
            )

        # Temperature at which mode thermal occupations are computed
        if 'temperature' in inter:
            mode_temp = inter['temperature']

        else:
            mode_temp = 298

        # Thermal occupations of the damped modes at the declared temperature
        # DIV: 34fd4b7d2251078837983f
        nbars = np.zeros(nspins)
        # KEEP: dd58508d9a578847b8110c
        therm_mask = (modes['damp'] > 0) & (phys_frqs > 2 * np.pi * spin_system['tols']['inter_cutoff'])
        if mode_temp is not None and np.real(mode_temp) > 0:
            beta_facs = spin_system['tols']['hbar'] * phys_frqs[therm_mask] / (spin_system['tols']['kbol'] * mode_temp)
            # DIV: cb71e4e06c03f3a8aa3d7e
            with np.errstate(divide='ignore', over='ignore'):
                nbars[therm_mask] = 1.0 / (np.exp(beta_facs) - 1)

        # Absorb mode coherence times as pure dephasing rates
        if 't2_times' in inter['modes']:
            for n in np.flatnonzero(mode_mask):
                if not _mode_empty(inter['modes']['t2_times'][n]):
                    kappa = modes['damp'][n]
                    if 1 / inter['modes']['t2_times'][n] < kappa * (1 + 2 * nbars[n]) / 2:
                        # DIV: 86c378fa8477a54ddcec32
                        with np.errstate(divide='ignore'):
                            floor_val = 2 / (kappa * (1 + 2 * nbars[n]))
                        raise ValueError(
                            'inter.modes.t2_times for mode '
                            + int2str(n + 1)
                            + ' exceeds the coherence lifetime floor of '
                            + num2str(floor_val, 6)
                            + ' seconds set by the damping at '
                            + _temperature_text(mode_temp)
                            + ' Kelvin.'
                        )
                    modes['dephase'][n] = 1 / inter['modes']['t2_times'][n] - kappa * (1 + 2 * nbars[n]) / 2

        # Absorb significant exchange couplings
        if 'exchange' in inter['modes']:
            rows, cols = _find_nonempty(inter['modes']['exchange'])
            for n in range(len(rows)):
                # KEEP: 0378f9c33d7298c6002db3
                if abs(inter['modes']['exchange'][rows[n]][cols[n]]) > spin_system['tols']['inter_cutoff']:
                    modes['exchange'][rows[n]][cols[n]] = 2 * np.pi * inter['modes']['exchange'][rows[n]][cols[n]]

                else:
                    report(
                        spin_system,
                        'WARNING - exchange coupling '
                        + int2str(rows[n] + 1)
                        + ','
                        + int2str(cols[n] + 1)
                        + ' is below the interaction cutoff, ignored.',
                    )

        # Absorb significant cross-Kerr couplings
        if 'kerr' in inter['modes']:
            rows, cols = _find_nonempty(inter['modes']['kerr'])
            for n in range(len(rows)):
                if abs(inter['modes']['kerr'][rows[n]][cols[n]]) > spin_system['tols']['inter_cutoff']:
                    modes['kerr'][rows[n]][cols[n]] = 2 * np.pi * inter['modes']['kerr'][rows[n]][cols[n]]

                else:
                    report(
                        spin_system,
                        'WARNING - cross-Kerr coupling '
                        + int2str(rows[n] + 1)
                        + ','
                        + int2str(cols[n] + 1)
                        + ' is below the interaction cutoff, ignored.',
                    )

        # Absorb significant longitudinal couplings
        if 'longitudinal' in inter['modes']:
            rows, cols = _find_nonempty(inter['modes']['longitudinal'])
            for n in range(len(rows)):
                if abs(inter['modes']['longitudinal'][rows[n]][cols[n]]) > spin_system['tols']['inter_cutoff']:
                    modes['longitudinal'][rows[n]][cols[n]] = (
                        2 * np.pi * inter['modes']['longitudinal'][rows[n]][cols[n]]
                    )

                else:
                    report(
                        spin_system,
                        'WARNING - longitudinal coupling '
                        + int2str(rows[n] + 1)
                        + ','
                        + int2str(cols[n] + 1)
                        + ' is below the interaction cutoff, ignored.',
                    )

        # Absorb significant dispersive couplings
        if 'dispersive' in inter['modes']:
            rows, cols = _find_nonempty(inter['modes']['dispersive'])
            for n in range(len(rows)):
                if abs(inter['modes']['dispersive'][rows[n]][cols[n]]) > spin_system['tols']['inter_cutoff']:
                    modes['dispersive'][rows[n]][cols[n]] = 2 * np.pi * inter['modes']['dispersive'][rows[n]][cols[n]]

                else:
                    report(
                        spin_system,
                        'WARNING - dispersive coupling '
                        + int2str(rows[n] + 1)
                        + ','
                        + int2str(cols[n] + 1)
                        + ' is below the interaction cutoff, ignored.',
                    )

        # Absorb coupling tensor derivatives
        if 'coupling_mod' in inter['modes']:
            rows, cols = _find_nonempty(inter['modes']['coupling_mod'])
            for n in range(len(rows)):
                deriv_orders = inter['modes']['coupling_mod'][rows[n]][cols[n]]
                for m in range(len(deriv_orders)):
                    if not _mode_empty(deriv_orders[m]):
                        target = _grow_orders(modes['coupling_mod'], rows[n], cols[n], m)
                        target[m] = [
                            [None if _mode_empty(e) else 2 * np.pi * np.asarray(e) for e in row]
                            for row in deriv_orders[m]
                        ]

        # Absorb effective field derivatives
        if 'zeeman_mod' in inter['modes']:
            rows, cols = _find_nonempty(inter['modes']['zeeman_mod'])
            for n in range(len(rows)):
                deriv_orders = inter['modes']['zeeman_mod'][rows[n]][cols[n]]
                for m in range(len(deriv_orders)):
                    if not _mode_empty(deriv_orders[m]):
                        target = _grow_orders(modes['zeeman_mod'], rows[n], cols[n], m)
                        target[m] = [None if _mode_empty(e) else 2 * np.pi * np.asarray(e) for e in deriv_orders[m]]

        # Report mode parameters to the user
        summary_modes(spin_system, 'bosonic mode summary')

        # Report mode couplings to the user
        # KEEP: f8778009828bc030f0aeb3
        if any(
            entry is not None
            for name in ('exchange', 'kerr', 'longitudinal', 'dispersive')
            for row in modes[name]
            for entry in row
        ):
            summary_mode_coup(spin_system, 'summary of bosonic mode couplings (Hz)')

        # Report modulation tensors to the user
        if any(entry is not None for name in ('coupling_mod', 'zeeman_mod') for row in modes[name] for entry in row):
            summary_mode_mods(spin_system, 'summary of spin Hamiltonian modulation by modes')

    # KEEP: f630be7dede66283bcf6f6
    elif any(t in spin_system['comp']['types'] for t in ('C', 'V', 'T')):
        # Warn the user that mode parameters have not been found
        report(spin_system, 'WARNING - no bosonic mode parameters given, zeros assumed.')

    # Preallocate Zeeman tensor array
    spin_system['inter']['zeeman'] = {}
    spin_system['inter']['zeeman']['matrix'] = [np.zeros((3, 3)) for _ in range(nspins)]
    spin_system['inter']['zeeman']['ddscal'] = [np.zeros((3, 3)) for _ in range(nspins)]

    # Process paramagnetic shifts
    if 'suscept' in inter:
        # Loop over the susceptibility centres
        for s in range(len(inter['suscept']['chi'])):
            # Get the reporting going
            report(spin_system, ' ')
            report(spin_system, 'nuclear paramagnetic shift summary, susceptibility centre ' + num2str(s + 1))
            report(spin_system, '======================================================================')
            report(spin_system, ' Spin   Isotope              PMS tensor / ppm               PCS / ppm ')
            report(spin_system, '======================================================================')

            # Loop over the spins
            for n in range(nspins):
                # Only process nuclei, and only the ones with coordinates available
                if (
                    isnucleus(spin_system['comp']['isotopes'][n])
                    and inter['coordinates'][n] is not None
                    and np.size(inter['coordinates'][n]) > 0
                ):
                    # Compute the paramagnetic shielding
                    pms_tensor = xyz2pms(
                        inter['coordinates'][n], inter['suscept']['xyz'][s], inter['suscept']['chi'][s]
                    )

                    # Report to the user
                    report(
                        spin_system,
                        '                    '
                        + f'{pms_tensor[0, 0]:+.3e}'.ljust(12)
                        + f'{pms_tensor[0, 1]:+.3e}'.ljust(12)
                        + f'{pms_tensor[0, 2]:+.3e}'.ljust(12),
                    )

                    # Spin label (1-based for display)
                    label_str = ''
                    if spin_system['comp']['labels'][n] is not None:
                        label_str = spin_system['comp']['labels'][n]
                    report(
                        spin_system,
                        ' '
                        + num2str(n + 1).ljust(7)
                        + spin_system['comp']['isotopes'][n].ljust(12)
                        + f'{pms_tensor[1, 0]:+.3e}'.ljust(12)
                        + f'{pms_tensor[1, 1]:+.3e}'.ljust(12)
                        + f'{pms_tensor[1, 2]:+.3e}'.ljust(15)
                        + f'{np.trace(pms_tensor) / 3:+.3e}'.ljust(14)
                        + label_str,
                    )

                    report(
                        spin_system,
                        '                    '
                        + f'{pms_tensor[2, 0]:+.3e}'.ljust(12)
                        + f'{pms_tensor[2, 1]:+.3e}'.ljust(12)
                        + f'{pms_tensor[2, 2]:+.3e}'.ljust(12),
                    )

                    if n < nspins - 1:
                        report(spin_system, ' ')

                    # Update the Zeeman tensor
                    spin_system['inter']['zeeman']['matrix'][n] = (
                        spin_system['inter']['zeeman']['matrix'][n] + pms_tensor
                    )

            # Finish up the reporting
            report(spin_system, '======================================================================')

    # Process Zeeman interactions
    if 'zeeman' in inter:
        # Absorb eigenvalues and Euler angles
        if 'eigs' in inter['zeeman']:
            for n in range(nspins):
                if (
                    inter['zeeman']['eigs'][n] is not None
                    and np.size(inter['zeeman']['eigs'][n]) > 0
                    and np.max(np.abs(inter['zeeman']['eigs'][n])) > 0
                ):
                    if (
                        ('euler' not in inter['zeeman'])
                        or inter['zeeman']['euler'][n] is None
                        or len(inter['zeeman']['euler'][n]) == 0
                    ):
                        S = np.eye(3)
                    else:
                        S = euler2dcm(inter['zeeman']['euler'][n])
                    component = S @ np.diag(inter['zeeman']['eigs'][n]) @ S.T
                    component = (component + component.T) / 2
                    spin_system['inter']['zeeman']['matrix'][n] = (
                        spin_system['inter']['zeeman']['matrix'][n] + component
                    )

        # Absorb tensors
        if 'matrix' in inter['zeeman']:
            for n in range(nspins):
                if (
                    inter['zeeman']['matrix'][n] is not None
                    and np.linalg.norm(np.asarray(inter['zeeman']['matrix'][n])) > 0
                ):
                    spin_system['inter']['zeeman']['matrix'][n] = (
                        spin_system['inter']['zeeman']['matrix'][n] + inter['zeeman']['matrix'][n]
                    )

        # Absorb scalars
        if 'scalar' in inter['zeeman']:
            for n in range(nspins):
                if inter['zeeman']['scalar'][n] is not None and np.abs(inter['zeeman']['scalar'][n]) > 0:
                    spin_system['inter']['zeeman']['matrix'][n] = (
                        spin_system['inter']['zeeman']['matrix'][n] + np.eye(3) * inter['zeeman']['scalar'][n]
                    )

        # Report back to the user
        summary_zeeman(
            spin_system,
            'summary of Zeeman tensors and their anisotropies (ppm for nuclei, g-tensor for electrons)',
        )

    # Convert Zeeman tensors to angular frequencies
    if 'zeeman' in inter or 'suscept' in inter:
        # Loop over the spins
        for n in range(nspins):
            # Look at the type of the spin
            if spin_system['comp']['isotopes'][n][0] == 'E':
                # Store the scaling multiplier for dipolar couplings
                spin_system['inter']['zeeman']['ddscal'][n] = (
                    spin_system['inter']['zeeman']['matrix'][n] / spin_system['tols']['freeg']
                )

                # For electrons, assume the g-tensor is in Bohr magneton units
                spin_system['inter']['zeeman']['matrix'][n] = (
                    spin_system['inter']['zeeman']['matrix'][n]
                    * spin_system['inter']['basefrqs'][n]
                    / spin_system['tols']['freeg']
                )

            else:
                # Store the scaling multiplier for dipolar couplings
                spin_system['inter']['zeeman']['ddscal'][n] = (
                    np.eye(3) + 1e-6 * spin_system['inter']['zeeman']['matrix'][n]
                )

                # For nuclei, assume the chemical shift is given in ppm
                spin_system['inter']['zeeman']['matrix'][n] = (
                    np.eye(3) + 1e-6 * spin_system['inter']['zeeman']['matrix'][n]
                ) * spin_system['inter']['basefrqs'][n]

    # Handle the case when no Zeeman interactions are specified
    if 'zeeman' not in inter and 'suscept' not in inter:
        # Warn the user that Zeeman tensors have not been found
        report(spin_system, 'WARNING - no Zeeman interactions supplied, magnet frequencies assumed.')

        # Fill in magnet frequencies and dipole interaction scaling factors
        for n in range(nspins):
            spin_system['inter']['zeeman']['matrix'][n] = np.eye(3) * spin_system['inter']['basefrqs'][n]
            spin_system['inter']['zeeman']['ddscal'][n] = np.eye(3)

    # Process giant spin terms
    if 'giant' in inter:
        # Get the array going
        spin_system['inter']['giant'] = {}
        spin_system['inter']['giant']['coeff'] = [None] * nspins

        # Loop over spins
        for n in range(nspins):
            # Absorb the coefficients and the Euler angles
            spin_system['inter']['giant']['coeff'][n] = []
            if inter['giant']['coeff'][n] is not None:
                for k in range(len(inter['giant']['coeff'][n])):
                    # Get the rotation matrix of rank k+1
                    D = wigner(
                        k + 1,
                        inter['giant']['euler'][n][k][0],
                        inter['giant']['euler'][n][k][1],
                        inter['giant']['euler'][n][k][2],
                    )

                    # Apply the rotation, convert to angular frequencies
                    coeff_vec = np.asarray(inter['giant']['coeff'][n][k]).flatten()
                    spin_system['inter']['giant']['coeff'][n].append(2 * np.pi * D @ coeff_vec)

    else:
        # Warn the user that giant spin terms have not been found
        report(spin_system, 'WARNING - no giant spin terms supplied, zeros assumed.')

        # Set empty arrays
        spin_system['inter']['giant'] = {}
        spin_system['inter']['giant']['coeff'] = [None] * nspins

    # Absorb chemical subsystems
    if 'chem' in inter and 'parts' in inter['chem']:
        # Assign the data structure, with zero-based spin indices
        # DIV: f7db4df66be56f915a626c
        spin_system['chem']['parts'] = []
        for part in inter['chem']['parts']:
            spin_system['chem']['parts'].append(sorted(part))

        # Sort spin indices within part specifications
        for n in range(len(inter['chem']['parts'])):
            inter['chem']['parts'][n] = sorted(inter['chem']['parts'][n])

    else:
        # Default is one chemical subsystem
        spin_system['chem']['parts'] = [list(range(nspins))]

    # Absorb concentrations
    if 'chem' in inter and 'concs' in inter['chem']:
        # Assign the data structure
        spin_system['chem']['concs'] = inter['chem']['concs']

    else:
        # Default is unit concentration of one subsystem
        if len(spin_system['chem']['parts']) == 1:
            spin_system['chem']['concs'] = 1
        else:
            raise ValueError("concentrations (inter['chem']['concs']) must be provided.")

    # Absorb exchange reaction rates (linear kinetics)
    if 'chem' in inter and 'rates' in inter['chem']:
        # Assign the data structure as a matrix, since a caller may write the rates
        # as a nested list; sparse input is left sparse
        if sps.issparse(inter['chem']['rates']):
            spin_system['chem']['rates'] = inter['chem']['rates']
        else:
            spin_system['chem']['rates'] = np.atleast_2d(np.asarray(inter['chem']['rates'], dtype=float))

    else:
        # No exchange reactions
        spin_system['chem']['rates'] = None

    # Absorb magnetization flux rates
    if 'chem' in inter and 'flux_rate' in inter.get('chem', {}) and 'flux_type' in inter.get('chem', {}):
        # Assign the data structure
        spin_system['chem']['flux_rate'] = inter['chem']['flux_rate']
        spin_system['chem']['flux_type'] = inter['chem']['flux_type']

    else:
        # No magnetization fluxes
        spin_system['chem']['flux_rate'] = None
        spin_system['chem']['flux_type'] = ''

    # Report back to the user
    summary_chemistry(spin_system)

    # Order matrices
    if 'order_matrix' in inter:
        # Absorb the data
        spin_system['inter']['order_matrix'] = inter['order_matrix']

        # Inform the user
        report(spin_system, 'order matrices supplied by the user:')
        for n in range(len(spin_system['chem']['parts'])):
            report(spin_system, '  Chemical subsystem ' + num2str(n + 1) + ':')
            om = spin_system['inter']['order_matrix'][n]
            report(spin_system, '     ' + f'{om[0, 0]:+10.6e}  {om[0, 1]:+10.6e}  {om[0, 2]:+10.6e}')
            report(spin_system, '     ' + f'{om[1, 0]:+10.6e}  {om[1, 1]:+10.6e}  {om[1, 2]:+10.6e}')
            report(spin_system, '     ' + f'{om[2, 0]:+10.6e}  {om[2, 1]:+10.6e}  {om[2, 2]:+10.6e}')

    else:
        # Empty list
        spin_system['inter']['order_matrix'] = []

    # Preallocate coupling tensor array
    report(spin_system, 'initializing interaction arrays...')
    spin_system['inter']['coupling'] = {}
    spin_system['inter']['coupling']['matrix'] = [[np.zeros((3, 3)) for _ in range(nspins)] for _ in range(nspins)]

    # Process coordinates
    if 'coordinates' in inter:
        # Normalize empty coordinate entries to None so that
        # downstream code can rely on a simple 'is not None' check
        for n in range(len(inter['coordinates'])):
            coord_n = inter['coordinates'][n]
            if coord_n is not None:
                coord_arr = np.asarray(coord_n)
                if coord_arr.size == 0:
                    inter['coordinates'][n] = None

        # Absorb coordinates into data structure
        spin_system['inter']['coordinates'] = inter['coordinates']

        # Report back to the user
        summary_coordinates(spin_system, 'atomic coordinates (Angstrom)')

        # Process periodic boundary conditions
        if 'pbc' in inter:
            # Absorb translation vectors into the data structure
            spin_system['inter']['pbc'] = inter['pbc']

            # Report back to the user
            summary_pbc(spin_system, 'PBC translation vectors (Angstrom)')

        else:
            # Write an empty list
            spin_system['inter']['pbc'] = []

            # Report back to the user
            report(spin_system, 'periodic boundary conditions not specified, assuming a standalone spin system.')

        # Call dipolar coupling module
        spin_system = dipolar(spin_system)

    else:
        # Warn the user that coordinates have not been found
        report(spin_system, 'WARNING - no coordinates given, point dipolar interactions assumed to be zero.')

        # Set an empty coordinate array
        spin_system['inter']['coordinates'] = [None] * nspins

        # Set proximity matrix to isolated spins
        spin_system['inter']['proxmatrix'] = sps.eye(nspins, nspins, format='csc')

    # Absorb user-specified couplings
    if 'coupling' in inter:
        # Inform the user
        report(spin_system, 'processing coupling data...')

        # Absorb eigenvalues and Euler angles
        if 'eigs' in inter['coupling']:
            # Get coupling norms
            norms = np.zeros((nspins, nspins))
            for row in range(nspins):
                for col in range(nspins):
                    eigs_val = inter['coupling']['eigs'][row][col]
                    if eigs_val is not None and len(eigs_val) > 0:
                        norms[row, col] = np.linalg.norm(np.diag(eigs_val), 2)

            # Find significant couplings (Hz at this point)
            rows, cols = np.where(norms > spin_system['tols']['inter_cutoff'])

            # Loop over significant couplings
            for idx in range(len(rows)):
                r, c = rows[idx], cols[idx]

                # Convert Euler angles into DCM
                euler_val = inter['coupling']['euler'][r][c]
                if euler_val is None or len(euler_val) == 0:
                    S = np.eye(3)
                else:
                    S = euler2dcm(euler_val)

                # Rotate and convert to rad/s
                component = 2 * np.pi * S @ np.diag(inter['coupling']['eigs'][r][c]) @ S.T

                # Tidy up the numerics
                component = (component + component.T) / 2

                # Add to the total
                spin_system['inter']['coupling']['matrix'][r][c] = (
                    spin_system['inter']['coupling']['matrix'][r][c] + component
                )

        # Absorb coupling tensors
        if 'matrix' in inter['coupling']:
            # Find significant couplings using 2-norm criterion (Hz)
            rows_list = []
            cols_list = []
            for row in range(nspins):
                for col in range(nspins):
                    mat_val = inter['coupling']['matrix'][row][col]
                    # Spectral 2-norm criterion; numpy's default Frobenius norm is up to
                    # sqrt(3) larger for a 3x3 tensor and would let weak couplings through
                    if (
                        mat_val is not None
                        and np.linalg.norm(np.asarray(mat_val), 2) > spin_system['tols']['inter_cutoff']
                    ):
                        rows_list.append(row)
                        cols_list.append(col)

            # Loop over significant couplings
            for idx in range(len(rows_list)):
                r, c = rows_list[idx], cols_list[idx]

                # Convert to rad/s and add to the total
                coupling_tensor = np.asarray(inter['coupling']['matrix'][r][c])
                spin_system['inter']['coupling']['matrix'][r][c] = (
                    spin_system['inter']['coupling']['matrix'][r][c] + 2 * np.pi * coupling_tensor
                )

        # Absorb scalar couplings
        if 'scalar' in inter['coupling']:
            # Find significant couplings using 2-norm criterion (Hz)
            rows_list = []
            cols_list = []
            for row in range(nspins):
                for col in range(nspins):
                    sc_val = inter['coupling']['scalar'][row][col]
                    if sc_val is not None and np.linalg.norm(np.asarray(sc_val)) > spin_system['tols']['inter_cutoff']:
                        rows_list.append(row)
                        cols_list.append(col)

            # Loop over significant couplings
            for idx in range(len(rows_list)):
                r, c = rows_list[idx], cols_list[idx]

                # Convert to rad/s and add to the total
                spin_system['inter']['coupling']['matrix'][r][c] = (
                    spin_system['inter']['coupling']['matrix'][r][c]
                    + 2 * np.pi * np.eye(3) * inter['coupling']['scalar'][r][c]
                )

    else:
        # Warn the user that couplings have not been found
        report(spin_system, 'WARNING - no couplings given, zeros assumed.')

    # Clean up the result
    for n in range(nspins):
        for k in range(nspins):
            # Re-check all coupling tensors for significance and relevance
            coupling_mat = spin_system['inter']['coupling']['matrix'][n][k]
            if (
                coupling_mat is None
                or
                # Spectral 2-norm criterion
                np.linalg.norm(np.asarray(coupling_mat), 2) < 2 * np.pi * spin_system['tols']['inter_cutoff']
                or spin_system['comp']['mults'][n] == 1
                or spin_system['comp']['mults'][k] == 1
            ):
                # Set irrelevant tensors to None
                spin_system['inter']['coupling']['matrix'][n][k] = None

    # Check for inter-subsystem couplings
    for n in range(len(spin_system['chem']['parts'])):
        for k in range(len(spin_system['chem']['parts'])):
            if n != k:
                part_n = spin_system['chem']['parts'][n]
                part_k = spin_system['chem']['parts'][k]
                has_coupling = False
                for sn in part_n:
                    for sk in part_k:
                        if spin_system['inter']['coupling']['matrix'][sn][sk] is not None:
                            has_coupling = True
                            break
                    if has_coupling:
                        break
                if has_coupling:
                    raise ValueError('couplings detected between spins in different chemical species.')

    # Report back to the user
    summary_couplings(spin_system, 'summary of coupling tensors and their anisotropies (Hz)')

    # Temperature
    if 'temperature' not in inter:
        # Default is room temperature
        spin_system['rlx']['temperature'] = 298

        # Print a warning to the user
        report(spin_system, 'WARNING - spin temperature not specified, assuming 298 Kelvin')

    else:
        # Absorb the temperature specified
        spin_system['rlx']['temperature'] = inter['temperature']

        # Report back to the user
        report(spin_system, 'spin temperature: ' + _temperature_text(spin_system['rlx']['temperature']) + ' Kelvin')

    # Relaxation superoperator
    if 'relaxation' in inter:
        spin_system['rlx']['theories'] = inter['relaxation']
        for n in range(len(spin_system['rlx']['theories'])):
            report(spin_system, 'relaxation theory ' + num2str(n + 1) + ': ' + spin_system['rlx']['theories'][n])
    else:
        spin_system['rlx']['theories'] = []
        report(spin_system, 'WARNING - no relaxation theory specified')

    # Rotational correlation times
    if 'tau_c' in inter:
        spin_system['rlx']['tau_c'] = inter['tau_c']
        for s in range(len(inter['tau_c'])):
            report(
                spin_system,
                'chemical subsystem '
                + num2str(s + 1)
                + ', rotational correlation time(s): '
                + num2str(spin_system['rlx']['tau_c'][s])
                + ' seconds',
            )
    else:
        spin_system['rlx']['tau_c'] = []

    # Nakajima-Zwanzig kernel evaluation point
    if 'nz_shift' in inter:
        spin_system['rlx']['nz_shift'] = inter['nz_shift']
        if isinstance(spin_system['rlx']['nz_shift'], str):
            report(spin_system, 'NZ kernel evaluation point: from radical pair kinetics')
        else:
            report(spin_system, 'NZ kernel evaluation point (Hz): ' + num2str(spin_system['rlx']['nz_shift']))

    # Nakajima-Zwanzig kernel form
    if 'nz_onshell' in inter:
        spin_system['rlx']['nz_onshell'] = inter['nz_onshell']
        if spin_system['rlx']['nz_onshell']:
            report(spin_system, 'NZ kernel form: on-shell, back-rotated')
        else:
            report(spin_system, 'NZ kernel form: off-shell, resolvent')

    # Terms to keep in the relaxation superoperator
    if spin_system['rlx']['theories']:
        spin_system['rlx']['keep'] = inter['rlx_keep']
        report(spin_system, 'terms to keep in the relaxation superoperator: ' + spin_system['rlx']['keep'])

    # The fate of the dynamic frequency shift
    if 'rlx_dfs' in inter:
        spin_system['rlx']['dfs'] = inter['rlx_dfs']
    else:
        spin_system['rlx']['dfs'] = 'ignore'
    if spin_system['rlx']['theories']:
        report(spin_system, 'action to take on dynamic frequency shifts: ' + spin_system['rlx']['dfs'])

    # SRFK correlation time
    if 'srfk_tau_c' in inter:
        spin_system['rlx']['srfk_tau_c'] = inter['srfk_tau_c']
    else:
        spin_system['rlx']['srfk_tau_c'] = []
    if 'SRFK' in spin_system['rlx']['theories']:
        for n in range(len(spin_system['rlx']['srfk_tau_c'])):
            report(spin_system, 'SRFK autocorrelation function component ' + num2str(n + 1) + ':')
            report(spin_system, '  component weight: ' + num2str(spin_system['rlx']['srfk_tau_c'][n][0]))
            report(spin_system, '  correlation time: ' + num2str(spin_system['rlx']['srfk_tau_c'][n][1]) + ' seconds')

    # SRFK modulation depths
    if 'srfk_mdepth' in inter:
        spin_system['rlx']['srfk_mdepth'] = inter['srfk_mdepth']
    else:
        spin_system['rlx']['srfk_mdepth'] = None
    if 'SRFK' in spin_system['rlx']['theories'] and spin_system['rlx']['srfk_mdepth'] is not None:
        for n in range(nspins):
            for k in range(nspins):
                if (
                    spin_system['rlx']['srfk_mdepth'][n][k] is not None
                    and len(str(spin_system['rlx']['srfk_mdepth'][n][k])) > 0
                ):
                    report(
                        spin_system,
                        'SRFK modulation depth for spins '
                        + num2str(n + 1)
                        + ','
                        + num2str(k + 1)
                        + ': '
                        + num2str(spin_system['rlx']['srfk_mdepth'][n][k])
                        + ' Hz',
                    )

    # SRSK sources
    if 'srsk_sources' in inter:
        spin_system['rlx']['srsk_sources'] = inter['srsk_sources']
    else:
        spin_system['rlx']['srsk_sources'] = None

    # Equilibrium state
    if spin_system['rlx']['theories']:
        # Absorb user setting
        spin_system['rlx']['equilibrium'] = inter['equilibrium']

        # Print back the notice
        report(spin_system, 'thermalisation method: ' + spin_system['rlx']['equilibrium'])

    # Global damping
    if 'damp_rate' in inter:
        spin_system['rlx']['damp_rate'] = inter['damp_rate']
        if np.isscalar(spin_system['rlx']['damp_rate']):
            damp_rate = spin_system['rlx']['damp_rate']
            report(spin_system, 'global damping rate (Hz): ' + f'{damp_rate:+5.3e}')  # type: ignore[str-bytes-safe]
        else:
            dr = spin_system['rlx']['damp_rate']
            report(
                spin_system, 'global damping tensor (Hz): ' + f'{dr[0, 0]:+5.3e}  {dr[0, 1]:+5.3e}  {dr[0, 2]:+5.3e}'
            )
            report(
                spin_system, '                            ' + f'{dr[1, 0]:+5.3e}  {dr[1, 1]:+5.3e}  {dr[1, 2]:+5.3e}'
            )
            report(
                spin_system, '                            ' + f'{dr[2, 0]:+5.3e}  {dr[2, 1]:+5.3e}  {dr[2, 2]:+5.3e}'
            )
    else:
        spin_system['rlx']['damp_rate'] = None

    # R1 rates for T1/T2 model
    if 'r1_rates' in inter:
        # Absorb into the data structure
        spin_system['rlx']['r1_rates'] = inter['r1_rates']

        # Report to the user
        report(spin_system, 'Extended T1/T2 model, summary of R1 relaxation rates:')
        for n in range(len(spin_system['rlx']['r1_rates'])):
            # Spin name and blanks of same size (1-based display)
            spin_name = num2str(n + 1) + ' (' + spin_system['comp']['isotopes'][n] + ')'
            eq_blanks = ' ' * len(spin_name)

            r1_val = spin_system['rlx']['r1_rates'][n]

            # Orientation-independent: scalar
            if isinstance(r1_val, (int, float, np.integer, np.floating)):
                # Just report the rate
                report(spin_system, '   ' + spin_name + ' R1 rate (Hz): ' + f'{r1_val:+5.3e}')

            # Orientation-dependent: matrix
            elif isinstance(r1_val, np.ndarray) and r1_val.shape == (3, 3):
                # Report the matrix
                report(
                    spin_system,
                    '   ' + spin_name + ' R1 tensor (Hz): ' + f'{r1_val[0, 0]:+5.3e}  {r1_val[0, 1]:+5.3e}  '
                    f'{r1_val[0, 2]:+5.3e}',
                )
                report(
                    spin_system,
                    '   ' + eq_blanks + '                 ' + f'{r1_val[1, 0]:+5.3e}  {r1_val[1, 1]:+5.3e}  '
                    f'{r1_val[1, 2]:+5.3e}',
                )
                report(
                    spin_system,
                    '   ' + eq_blanks + '                 ' + f'{r1_val[2, 0]:+5.3e}  {r1_val[2, 1]:+5.3e}  '
                    f'{r1_val[2, 2]:+5.3e}',
                )

            # Orientation-dependent: function handle (callable)
            elif callable(r1_val):
                # Report that the rate is a function handle
                report(spin_system, '   ' + spin_name + ' R1 rate (Hz): user-specified Euler angle function handle')

                # Return a few values for checking
                report(spin_system, '   ' + eq_blanks + 'alp=0,    bet=0,    gam=0   : ' + f'{r1_val(0, 0, 0):+5.3e}')
                report(
                    spin_system,
                    '   ' + eq_blanks + 'alp=pi/2, bet=0,    gam=0   : ' + f'{r1_val(np.pi / 2, 0, 0):+5.3e}',
                )
                report(
                    spin_system,
                    '   ' + eq_blanks + 'alp=0,    bet=pi/2, gam=0   : ' + f'{r1_val(0, np.pi / 2, 0):+5.3e}',
                )
                report(
                    spin_system,
                    '   ' + eq_blanks + 'alp=0,    bet=0,    gam=pi/2: ' + f'{r1_val(0, 0, np.pi / 2):+5.3e}',
                )
                report(
                    spin_system,
                    '   '
                    + eq_blanks
                    + 'alp=pi/6, bet=pi/6, gam=pi/6: '
                    + f'{r1_val(np.pi / 6, np.pi / 6, np.pi / 6):+5.3e}',
                )

            else:
                # Complain and bomb out
                raise ValueError('unknown R1 relaxation rate specification.')

    else:
        # Store a blank list
        spin_system['rlx']['r1_rates'] = []

    # R2 rates for T1/T2 model
    if 'r2_rates' in inter:
        # Absorb into the data structure
        spin_system['rlx']['r2_rates'] = inter['r2_rates']

        # Report to the user
        report(spin_system, 'Extended T1/T2 model, summary of R2 relaxation rates:')
        for n in range(len(spin_system['rlx']['r2_rates'])):
            # Spin name and blanks of same size (1-based display)
            spin_name = num2str(n + 1) + ' (' + spin_system['comp']['isotopes'][n] + ')'
            eq_blanks = ' ' * len(spin_name)

            r2_val = spin_system['rlx']['r2_rates'][n]

            # Orientation-independent: scalar
            if isinstance(r2_val, (int, float, np.integer, np.floating)):
                # Just report the rate
                report(spin_system, '   ' + spin_name + ' R2 rate (Hz): ' + f'{r2_val:+5.3e}')

            # Orientation-dependent: matrix
            elif isinstance(r2_val, np.ndarray) and r2_val.shape == (3, 3):
                # Report the matrix
                report(
                    spin_system,
                    '   ' + spin_name + ' R2 tensor (Hz): ' + f'{r2_val[0, 0]:+5.3e}  {r2_val[0, 1]:+5.3e}  '
                    f'{r2_val[0, 2]:+5.3e}',
                )
                report(
                    spin_system,
                    '   ' + eq_blanks + '                 ' + f'{r2_val[1, 0]:+5.3e}  {r2_val[1, 1]:+5.3e}  '
                    f'{r2_val[1, 2]:+5.3e}',
                )
                report(
                    spin_system,
                    '   ' + eq_blanks + '                 ' + f'{r2_val[2, 0]:+5.3e}  {r2_val[2, 1]:+5.3e}  '
                    f'{r2_val[2, 2]:+5.3e}',
                )

            # Orientation-dependent: function handle (callable)
            elif callable(r2_val):
                # Report that the rate is a function handle
                report(spin_system, '   ' + spin_name + ' R2 rate (Hz): user-specified Euler angle function handle')

                # Return a few values for checking
                report(spin_system, '   ' + eq_blanks + 'alp=0,    bet=0,    gam=0   : ' + f'{r2_val(0, 0, 0):+5.3e}')
                report(
                    spin_system,
                    '   ' + eq_blanks + 'alp=pi/2, bet=0,    gam=0   : ' + f'{r2_val(np.pi / 2, 0, 0):+5.3e}',
                )
                report(
                    spin_system,
                    '   ' + eq_blanks + 'alp=0,    bet=pi/2, gam=0   : ' + f'{r2_val(0, np.pi / 2, 0):+5.3e}',
                )
                report(
                    spin_system,
                    '   ' + eq_blanks + 'alp=0,    bet=0,    gam=pi/2: ' + f'{r2_val(0, 0, np.pi / 2):+5.3e}',
                )
                report(
                    spin_system,
                    '   '
                    + eq_blanks
                    + 'alp=pi/6, bet=pi/6, gam=pi/6: '
                    + f'{r2_val(np.pi / 6, np.pi / 6, np.pi / 6):+5.3e}',
                )

            else:
                # Complain and bomb out
                raise ValueError('unknown R2 relaxation rate specification.')

    else:
        # Store a blank list
        spin_system['rlx']['r2_rates'] = []

    # User-supplied R1 relaxation rates for Lindblad theory
    if 'lind_r1_rates' in inter:
        spin_system['rlx']['lind_r1_rates'] = inter['lind_r1_rates']
    else:
        spin_system['rlx']['lind_r1_rates'] = None

    # User-supplied R2 relaxation rates for Lindblad theory
    if 'lind_r2_rates' in inter:
        spin_system['rlx']['lind_r2_rates'] = inter['lind_r2_rates']
    else:
        spin_system['rlx']['lind_r2_rates'] = None

    # User-supplied Weizmann R1e relaxation rates
    if 'weiz_r1e' in inter:
        spin_system['rlx']['weiz_r1e'] = inter['weiz_r1e']
    else:
        spin_system['rlx']['weiz_r1e'] = None

    # User-supplied Nottingham R1e relaxation rates
    if 'nott_r1e' in inter:
        spin_system['rlx']['nott_r1e'] = inter['nott_r1e']
    else:
        spin_system['rlx']['nott_r1e'] = None

    # User-supplied Weizmann R1n relaxation rates
    if 'weiz_r1n' in inter:
        spin_system['rlx']['weiz_r1n'] = inter['weiz_r1n']
    else:
        spin_system['rlx']['weiz_r1n'] = None

    # User-supplied Nottingham R1n relaxation rates
    if 'nott_r1n' in inter:
        spin_system['rlx']['nott_r1n'] = inter['nott_r1n']
    else:
        spin_system['rlx']['nott_r1n'] = None

    # User-supplied Weizmann R1d relaxation rates
    if 'weiz_r1d' in inter:
        spin_system['rlx']['weiz_r1d'] = inter['weiz_r1d']
    else:
        spin_system['rlx']['weiz_r1d'] = None

    # User-supplied Weizmann R2e relaxation rates
    if 'weiz_r2e' in inter:
        spin_system['rlx']['weiz_r2e'] = inter['weiz_r2e']
    else:
        spin_system['rlx']['weiz_r2e'] = None

    # User-supplied Nottingham R2e relaxation rates
    if 'nott_r2e' in inter:
        spin_system['rlx']['nott_r2e'] = inter['nott_r2e']
    else:
        spin_system['rlx']['nott_r2e'] = None

    # User-supplied Weizmann R2n relaxation rates
    if 'weiz_r2n' in inter:
        spin_system['rlx']['weiz_r2n'] = inter['weiz_r2n']
    else:
        spin_system['rlx']['weiz_r2n'] = None

    # User-supplied Nottingham R2n relaxation rates
    if 'nott_r2n' in inter:
        spin_system['rlx']['nott_r2n'] = inter['nott_r2n']
    else:
        spin_system['rlx']['nott_r2n'] = None

    # User-supplied Weizmann R2d relaxation rates
    if 'weiz_r2d' in inter:
        spin_system['rlx']['weiz_r2d'] = inter['weiz_r2d']
    else:
        spin_system['rlx']['weiz_r2d'] = None

    # Report relaxation rates back to the user
    if 'lind_r1_rates' in inter and 'lind_r2_rates' in inter:
        summary_rlx_lindblad(spin_system, 'relaxation rates (Hz) for Lindblad theory')
    if 'nott_r1e' in inter and 'nott_r2e' in inter and 'nott_r1n' in inter and 'nott_r2n' in inter:
        summary_rlx_nott(spin_system)
    if (
        'weiz_r1e' in inter
        and 'weiz_r2e' in inter
        and 'weiz_r1n' in inter
        and 'weiz_r2n' in inter
        and 'weiz_r1d' in inter
        and 'weiz_r2d' in inter
    ):
        summary_rlx_weiz(spin_system)

    # Absorb radical recombination parameters
    if 'chem' in inter and 'rp_theory' in inter.get('chem', {}):
        # Absorb theory
        spin_system['chem']['rp_theory'] = inter['chem']['rp_theory']
        report(spin_system, 'radical recombination theory set to ' + spin_system['chem']['rp_theory'])

        # Absorb spins (convert to 0-based)
        spin_system['chem']['rp_electrons'] = [idx - 1 for idx in inter['chem']['rp_electrons']]
        report(
            spin_system,
            'recombining electrons at positions ' + num2str([idx + 1 for idx in spin_system['chem']['rp_electrons']]),
        )

        # Absorb rates
        spin_system['chem']['rp_rates'] = inter['chem']['rp_rates']
        report(spin_system, 'singlet recombination rate ' + num2str(spin_system['chem']['rp_rates'][0]) + ' Hz.')
        report(spin_system, 'triplet recombination rate ' + num2str(spin_system['chem']['rp_rates'][1]) + ' Hz.')

    else:
        spin_system['chem']['rp_theory'] = ''
        spin_system['chem']['rp_electrons'] = None
        spin_system['chem']['rp_rates'] = None

    # Apply interaction drops
    if 'ignore' in inter:
        for n in range(len(inter['ignore'])):
            # Convert to 0-based indices
            idx0 = inter['ignore'][n][0] - 1
            idx1 = inter['ignore'][n][1] - 1
            spin_system['inter']['coupling']['matrix'][idx0][idx1] = None
            spin_system['inter']['coupling']['matrix'][idx1][idx0] = None
            report(
                spin_system,
                'Interactions between spins '
                + int2str(inter['ignore'][n][0])
                + ' and '
                + int2str(inter['ignore'][n][1])
                + ' ignored on user request.',
            )

    # Report unrecognised interaction specifications
    # DIV: 69aea9deb7c2c5fdc1c3f6
    for name in sorted(set(inter) - _INTER_FIELDS):
        report(spin_system, 'WARNING - unrecognised interaction specification - ' + name)

    # Catch unparsed options
    # Remove known-parsed fields
    for field in [
        'isotopes',
        'magnet',
        'output',
        'scratch',
        'disable',
        'enable',
        'labels',
        'parallel',
        'parprops',
        'tols',
        'gpuids',
    ]:
        sys.pop(field, None)
    unparsed = list(sys.keys())
    if unparsed:
        for name in unparsed:
            report(spin_system, 'unrecognised option - ' + name)
        raise ValueError('unrecognised options in sys')

    return spin_system


def _grumble(sys: dict, inter: dict) -> None:
    """Input validation for create."""

    # Check the output switch
    if 'output' in sys:
        if not isinstance(sys['output'], str):
            raise ValueError("sys['output'] must be a character string.")

    # Check the scratch folder
    if 'scratch' in sys:
        if not isinstance(sys['scratch'], str):
            raise ValueError("sys['scratch'] must be a character string.")
        if not os.path.isdir(sys['scratch']):
            raise ValueError('the specified scratch directory does not exist.')

    # Check the disable switch
    if 'disable' in sys:
        if not isinstance(sys['disable'], list):
            raise ValueError("sys['disable'] must be a list of strings.")
        if not all(isinstance(s, str) for s in sys['disable']):
            raise ValueError("sys['disable'] must be a list of strings.")
        valid_disable = {
            'pt',
            'symmetry',
            'krylov',
            'clean-up',
            'hygiene',
            'dss',
            'expv',
            'trajlevel',
            'merge',
            'colorbar',
            'asyredf',
        }
        if not all(s in valid_disable for s in sys['disable']):
            raise ValueError("unrecognised switch in sys['disable'] field.")

    # Check the enable switch
    if 'enable' in sys:
        if not isinstance(sys['enable'], list):
            raise ValueError("sys['enable'] must be a list of strings.")
        if not all(isinstance(s, str) for s in sys['enable']):
            raise ValueError("sys['enable'] must be a list of strings.")
        valid_enable = {
            'zte',
            'gpu',
            'op_cache',
            'greedy',
            'paranoia',
            'sodd',
            'cowboy',
            'polyadic',
            'dafuq',
            'prop_cache',
            'ham_cache',
        }
        if not all(s in valid_enable for s in sys['enable']):
            raise ValueError("unrecognised switch in sys['enable'] field.")

    # Check the parallel profile
    # DIV: e07304b8cee976bd7669e5
    if 'parallel' in sys:
        if (not isinstance(sys['parallel'], (list, tuple))) or (len(sys['parallel']) != 2):
            raise ValueError("sys['parallel'] must be a list of two elements: a profile name and a number of workers.")
        if not isinstance(sys['parallel'][0], str):
            raise ValueError("the first element of sys['parallel'] must be a character string.")
        workers = sys['parallel'][1]
        if isinstance(workers, (int, np.integer)) and (not isinstance(workers, bool)):
            whole = True
        elif isinstance(workers, (float, np.floating)):
            whole = bool(np.isfinite(workers)) and float(workers).is_integer()
        else:
            whole = False
        if (not whole) or (workers < 1):
            raise ValueError("the second element of sys['parallel'] must be a positive integer.")

    # Check isotopes variable
    if 'isotopes' not in sys:
        raise ValueError("sys['isotopes'] subfield must be present.")
    elif len(sys['isotopes']) == 0:
        raise ValueError("sys['isotopes'] list cannot be empty.")
    elif not isinstance(sys['isotopes'], list):
        raise ValueError("sys['isotopes'] must be a list.")
    elif not all(isinstance(s, str) for s in sys['isotopes']):
        raise ValueError("all elements of sys['isotopes'] list must be character strings.")

    # Check labels variable
    if 'labels' in sys:
        if not isinstance(sys['labels'], list):
            raise ValueError("sys['labels'] must be a list.")
        elif len(sys['labels']) == 0:
            raise ValueError("sys['labels'] list cannot be empty.")
        elif not all(isinstance(s, str) for s in sys['labels']):
            raise ValueError("all elements of sys['labels'] list must be character strings.")
        elif len(sys['labels']) != len(sys['isotopes']):
            raise ValueError("the length of sys['labels'] must be the same as the length of sys['isotopes'].")

    # Check order matrices
    if 'order_matrix' in inter:
        # Make sure it is a list
        if not isinstance(inter['order_matrix'], list):
            raise ValueError("inter['order_matrix'] must be a list of 3x3 matrices.")

        # Check list elements
        for n in range(len(inter['order_matrix'])):
            om = inter['order_matrix'][n]

            # Make sure they are 3x3 matrices
            if not isinstance(om, np.ndarray) or om.shape != (3, 3) or not np.isreal(om).all():
                raise ValueError("elements of inter['order_matrix'] must be 3x3 matrices of real numbers.")

            # Make sure they are traceless
            if np.trace(om) > 10 * np.finfo(float).eps:
                raise ValueError("elements of inter['order_matrix'] must be traceless 3x3 matrices.")

            # Make sure they are symmetric
            if np.linalg.norm(om - om.T, 1) > 10 * np.finfo(float).eps:
                raise ValueError("elements of inter['order_matrix'] must be symmetric 3x3 matrices.")

        # Make sure it is consistent with chemistry
        if ('chem' not in inter) or ('parts' not in inter.get('chem', {})):
            if len(inter['order_matrix']) != 1:
                raise ValueError(
                    "the number of matrices in inter['order_matrix'] must match the number of chemical subsystems."
                )
        if (
            'chem' in inter
            and 'parts' in inter.get('chem', {})
            and len(inter['order_matrix']) != len(inter['chem']['parts'])
        ):
            raise ValueError(
                "the number of matrices in inter['order_matrix'] must match the number of chemical subsystems."
            )

    # Check magnet induction
    if 'magnet' not in sys:
        raise ValueError("magnet induction must be specified in sys['magnet'] variable.")
    else:
        if not isinstance(sys['magnet'], (int, float, np.integer, np.floating)) or not np.isreal(sys['magnet']):
            raise ValueError("sys['magnet'] must be a real number.")

    # Check Zeeman interactions
    if 'zeeman' in inter:
        # Check eigenvalues / Euler angles specification
        if 'eigs' in inter['zeeman']:
            # Check type
            if not isinstance(inter['zeeman']['eigs'], list):
                raise ValueError("inter['zeeman']['eigs'] must be a list of empty vectors or 1x3 vectors.")
            for item in inter['zeeman']['eigs']:
                if item is not None and not isinstance(item, (np.ndarray, list)):
                    raise ValueError("inter['zeeman']['eigs'] must be a list of empty vectors or 1x3 vectors.")

            # Check dimensions
            if len(inter['zeeman']['eigs']) != len(sys['isotopes']):
                raise ValueError("the number of elements in inter['zeeman']['eigs'] must match the number of spins.")

            # Make sure eulers exist
            if 'euler' not in inter['zeeman']:
                raise ValueError("inter['zeeman']['euler'] variable must be set together with inter['zeeman']['eigs'].")

            # Make sure eulers are lists
            if not isinstance(inter['zeeman']['euler'], list):
                raise ValueError("inter['zeeman']['euler'] must be a list of empty vectors or 1x3 vectors.")

            # Make sure eulers have the correct length
            if len(inter['zeeman']['eigs']) != len(inter['zeeman']['euler']):
                raise ValueError(
                    "inter['zeeman']['eigs'] and inter['zeeman']['euler'] variables must have the same dimension."
                )

            # Make sure all non-empty elements are real 1x3 vectors
            for n in range(len(sys['isotopes'])):
                # For eigenvalues
                eigs_n = inter['zeeman']['eigs'][n]
                if eigs_n is not None and len(eigs_n) > 0:
                    eigs_arr = np.asarray(eigs_n)
                    if eigs_arr.size != 3 or not np.isreal(eigs_arr).all():
                        raise ValueError("non-empty elements of inter['zeeman']['eigs'] must be real 1x3 vectors.")

                # For Euler angles
                euler_n = inter['zeeman']['euler'][n]
                if euler_n is not None and len(euler_n) > 0:
                    euler_arr = np.asarray(euler_n)
                    if euler_arr.size != 3 or not np.isreal(euler_arr).all():
                        raise ValueError("non-empty elements of inter['zeeman']['euler'] must be real 1x3 vectors.")

                # For simultaneity
                eigs_empty = eigs_n is None or len(eigs_n) == 0
                euler_empty = euler_n is None or len(euler_n) == 0
                if eigs_empty != euler_empty:
                    raise ValueError(
                        "inter['zeeman']['eigs'] and "
                        "inter['zeeman']['euler'] must have "
                        'identical non-empty cell patterns.'
                    )

        # Check matrix specification
        if 'matrix' in inter['zeeman']:
            # Check type
            if not isinstance(inter['zeeman']['matrix'], list):
                raise ValueError("inter['zeeman']['matrix'] must be a list of empty matrices or 3x3 matrices.")
            # Convert nested lists to arrays
            for idx, m in enumerate(inter['zeeman']['matrix']):
                if isinstance(m, list) and len(m) > 0:
                    inter['zeeman']['matrix'][idx] = np.asarray(m, dtype=float)
            if not all(
                isinstance(m, (np.ndarray, type(None))) or (isinstance(m, list) and len(m) == 0)
                for m in inter['zeeman']['matrix']
            ):
                raise ValueError("all elements of inter['zeeman']['matrix'] list must be numeric.")

            # Check length
            if len(inter['zeeman']['matrix']) != len(sys['isotopes']):
                raise ValueError(
                    "the number of elements in the inter['zeeman']['matrix'] array should match the number of spins."
                )

            # Make sure all non-empty elements are real 3x3 matrices
            for n in range(len(sys['isotopes'])):
                mat_n = inter['zeeman']['matrix'][n]
                if mat_n is not None and not (isinstance(mat_n, list) and len(mat_n) == 0):
                    if not isinstance(mat_n, np.ndarray) or mat_n.shape != (3, 3) or not np.isreal(mat_n).all():
                        raise ValueError("non-empty elements of inter['zeeman']['matrix'] must be real 3x3 matrices.")

        # Check scalars
        if 'scalar' in inter['zeeman']:
            # Check type
            if not isinstance(inter['zeeman']['scalar'], list):
                raise ValueError("inter['zeeman']['scalar'] must be a list of empty matrices or 1x1 matrices.")

            # Check length
            if len(inter['zeeman']['scalar']) != len(sys['isotopes']):
                raise ValueError(
                    "the number of elements in the inter['zeeman']['scalar'] array must match the number of spins."
                )

            # Make sure all non-empty elements are real numbers
            for n in range(len(sys['isotopes'])):
                sc_n = inter['zeeman']['scalar'][n]
                if sc_n is not None:
                    if not isinstance(sc_n, (int, float, np.integer, np.floating)) or not np.isreal(sc_n):
                        raise ValueError("non-empty elements of inter['zeeman']['scalar'] must be numbers.")

    # Check giant spin parameters
    if 'giant' in inter:
        # Check subfields
        if 'coeff' not in inter['giant']:
            raise ValueError("giant spin model coefficients must be supplied in inter['giant']['coeff'] list.")
        if 'euler' not in inter['giant']:
            raise ValueError("giant spin model Euler angles must be supplied in inter['giant']['euler'] list.")

        # Check the elements
        if len(inter['giant']['coeff']) != len(sys['isotopes']):
            raise ValueError("the number of elements inter['giant']['coeff'] must be equal to the number of spins.")
        if len(inter['giant']['euler']) != len(sys['isotopes']):
            raise ValueError("the number of elements inter['giant']['euler'] must be equal to the number of spins.")

        # Check the sub-elements
        for n in range(len(inter['giant']['coeff'])):
            # Enforce electrons
            if (
                sys['isotopes'][n][0] != 'E'
                and inter['giant']['coeff'][n] is not None
                and len(inter['giant']['coeff'][n]) > 0
            ):
                raise ValueError('giant spin model is only available for electron spins.')

            # Enforce Euler angles
            if inter['giant']['coeff'][n] is not None and inter['giant']['euler'][n] is not None:
                if len(inter['giant']['coeff'][n]) != len(inter['giant']['euler'][n]):
                    raise ValueError(
                        'each spherical rank in the giant spin '
                        'specification for spin ' + num2str(n + 1) + ' must have its Euler angles specified.'
                    )

            # Enforce sub-element numbers
            if inter['giant']['coeff'][n] is not None:
                for k in range(len(inter['giant']['coeff'][n])):
                    if len(inter['giant']['coeff'][n][k]) != 2 * (k + 1) + 1:
                        raise ValueError(
                            'rank ' + num2str(k + 1) + ' giant spin ST '
                            'coefficient specification for spin '
                            + num2str(n + 1)
                            + ' must be a vector with '
                            + num2str(2 * (k + 1) + 1)
                            + ' elements.'
                        )
                    if len(inter['giant']['euler'][n][k]) != 3:
                        raise ValueError(
                            'rank ' + num2str(k + 1) + ' giant spin ST '
                            'euler angle specification for spin '
                            + num2str(n + 1)
                            + ' must be a vector with three elements.'
                        )

    # Check coordinates
    if 'coordinates' in inter:
        # Check type
        if not isinstance(inter['coordinates'], list):
            raise ValueError("inter['coordinates'] must be a list of empty vectors or 1x3 vectors.")

        # Check size
        if len(inter['coordinates']) != len(sys['isotopes']):
            raise ValueError("the number of elements in inter['coordinates'] must match the number of spins.")

        # Check contents
        for n in range(len(sys['isotopes'])):
            # Make sure we have real 3-vectors (None and empty
            # arrays/lists are acceptable as "no coordinate")
            coord_n = inter['coordinates'][n]
            if coord_n is not None:
                coord_arr = np.asarray(coord_n)
                if coord_arr.size == 0:
                    continue
                if coord_arr.size != 3 or not np.isreal(coord_arr).all():
                    raise ValueError("non-empty elements of inter['coordinates'] must be real 1x3 vectors.")

    # Check periodic boundary conditions
    if 'pbc' in inter:
        # Check type
        if not isinstance(inter['pbc'], list):
            raise ValueError("inter['pbc'] must be a list of row vectors.")

        # Check element numbers
        if len(inter['pbc']) not in [0, 1, 2, 3]:
            raise ValueError("inter['pbc'] list must have zero, one, two or three row vectors as elements.")

        # Check vector dimensions
        for n in range(len(inter['pbc'])):
            pbc_arr = np.asarray(inter['pbc'][n])
            if pbc_arr.size != 3 or not np.isreal(pbc_arr).all():
                raise ValueError("all elements of inter['pbc'] list must be row vectors with three real elements.")

        # Check linear independence
        if len(inter['pbc']) == 2:
            mat = np.vstack([inter['pbc'][0], inter['pbc'][1]])
            if np.linalg.matrix_rank(mat, tol=1e-3) < 2:
                raise ValueError("the vectors supplied in inter['pbc'] must be linearly independent.")
        if len(inter['pbc']) == 3:
            mat = np.vstack([inter['pbc'][0], inter['pbc'][1], inter['pbc'][2]])
            if np.linalg.matrix_rank(mat, tol=1e-3) < 3:
                raise ValueError("the vectors supplied in inter['pbc'] must be linearly independent.")

    # Check couplings
    if 'coupling' in inter:
        niso = len(sys['isotopes'])

        # Check eigenvalues / Euler angles specification
        if 'eigs' in inter['coupling']:
            # Check type
            if not isinstance(inter['coupling']['eigs'], list):
                raise ValueError("inter['coupling']['eigs'] must be a list of empty vectors or 1x3 vectors.")

            # Check dimensions
            if len(inter['coupling']['eigs']) != niso:
                raise ValueError("both dimensions of inter['coupling']['eigs'] must match the number of spins.")
            for row in inter['coupling']['eigs']:
                if len(row) != niso:
                    raise ValueError("both dimensions of inter['coupling']['eigs'] must match the number of spins.")

            # Check quadratic couplings
            for n in range(niso):
                diag_eigs = inter['coupling']['eigs'][n][n]
                if diag_eigs is not None and len(diag_eigs) > 0:
                    eigs_arr = np.asarray(diag_eigs)
                    if np.linalg.norm(eigs_arr, 1) > 0:
                        mult_n, _, _ = spin(sys['isotopes'][n])
                        if mult_n < 3:
                            raise ValueError('quadratic couplings cannot be specified for spin-1/2 particles.')
                        if abs(np.sum(eigs_arr)) > 1e-6:
                            raise ValueError('quadratic couplings cannot have a non-zero trace.')

            # Make sure eulers exist
            if 'euler' not in inter['coupling']:
                raise ValueError(
                    "inter['coupling']['euler'] array must be set together with inter['coupling']['eigs']."
                )

            # Make sure eulers are lists
            if not isinstance(inter['coupling']['euler'], list):
                raise ValueError("inter['coupling']['euler'] must be a list of empty vectors or 1x3 vectors.")

            # Make sure eulers have the correct length
            if len(inter['coupling']['eigs']) != len(inter['coupling']['euler']):
                raise ValueError(
                    "inter['coupling']['eigs'] and inter['coupling']['euler'] arrays must have the same dimension."
                )

            # Make sure all non-empty elements are real 1x3 vectors
            for n in range(niso):
                for k in range(niso):
                    # For eigenvalues
                    eigs_nk = inter['coupling']['eigs'][n][k]
                    if eigs_nk is not None and len(eigs_nk) > 0:
                        eigs_arr = np.asarray(eigs_nk)
                        if eigs_arr.size != 3 or not np.isreal(eigs_arr).all():
                            raise ValueError(
                                "non-empty elements of inter['coupling']['eigs'] must be real 1x3 vectors."
                            )

                    # For Euler angles
                    euler_nk = inter['coupling']['euler'][n][k]
                    if euler_nk is not None and len(euler_nk) > 0:
                        euler_arr = np.asarray(euler_nk)
                        if euler_arr.size != 3 or not np.isreal(euler_arr).all():
                            raise ValueError(
                                "non-empty elements of inter['coupling']['euler'] must be real 1x3 vectors."
                            )

                    # For simultaneity
                    eigs_empty = eigs_nk is None or len(eigs_nk) == 0
                    euler_empty = euler_nk is None or len(euler_nk) == 0
                    if eigs_empty != euler_empty:
                        raise ValueError(
                            "inter['coupling']['eigs'] and "
                            "inter['coupling']['euler'] must have "
                            'identical non-empty cell patterns.'
                        )

        # Check matrix specification
        if 'matrix' in inter['coupling']:
            # Check type
            if not isinstance(inter['coupling']['matrix'], list):
                raise ValueError("inter['coupling']['matrix'] must be a list of empty matrices or 3x3 matrices.")

            # Check dimensions
            if len(inter['coupling']['matrix']) != niso:
                raise ValueError(
                    "both dimensions of inter['coupling']['matrix'] list should match the number of spins."
                )
            for row in inter['coupling']['matrix']:
                if len(row) != niso:
                    raise ValueError(
                        "both dimensions of inter['coupling']['matrix'] list should match the number of spins."
                    )

            # Check quadratic couplings
            for n in range(niso):
                diag_mat = inter['coupling']['matrix'][n][n]
                if diag_mat is not None:
                    mat_arr = np.asarray(diag_mat)
                    if np.linalg.norm(mat_arr, 1) > 0:
                        mult_n, _, _ = spin(sys['isotopes'][n])
                        if mult_n == 2:
                            raise ValueError('quadratic couplings cannot be specified for spin-1/2 particles.')
                        if abs(np.trace(mat_arr)) > 1e-6:
                            raise ValueError('quadratic couplings cannot have a non-zero trace.')

            # Make sure all non-empty elements are real 3x3 matrices
            for n in range(niso):
                for k in range(niso):
                    mat_nk = inter['coupling']['matrix'][n][k]
                    if mat_nk is not None:
                        mat_arr = np.asarray(mat_nk)
                        if mat_arr.shape != (3, 3) or not np.isreal(mat_arr).all():
                            raise ValueError(
                                "non-empty elements of inter['coupling']['matrix'] must be real 3x3 matrices."
                            )

        # Check scalars
        if 'scalar' in inter['coupling']:
            # Check type
            if not isinstance(inter['coupling']['scalar'], list):
                raise ValueError("inter['coupling']['scalar'] must be a list of empty matrices or 1x1 matrices.")

            # Check dimensions
            if len(inter['coupling']['scalar']) != niso:
                raise ValueError("both dimensions of inter['coupling']['scalar'] array must match the number of spins.")
            for row in inter['coupling']['scalar']:
                if len(row) != niso:
                    raise ValueError(
                        "both dimensions of inter['coupling']['scalar'] array must match the number of spins."
                    )

            # Make sure all non-empty elements are real numbers
            for n in range(niso):
                for k in range(niso):
                    sc_nk = inter['coupling']['scalar'][n][k]
                    if sc_nk is not None:
                        if not isinstance(sc_nk, (int, float, np.integer, np.floating)) or not np.isreal(sc_nk):
                            raise ValueError("non-empty elements of inter['coupling']['scalar'] must be real numbers.")

            # Disallow quadratic scalar couplings
            for n in range(niso):
                sc_nn = inter['coupling']['scalar'][n][n]
                if sc_nn is not None and abs(sc_nn) > 0:
                    raise ValueError('scalar couplings cannot be quadratic.')

    # Check temperature - negative and complex values allowed
    if 'temperature' in inter and inter['temperature'] is not None:
        # Check type and dimension
        if not isinstance(inter['temperature'], (int, float, complex, np.integer, np.floating, np.complexfloating)):
            raise ValueError("inter['temperature'] must be a number.")

    # Check relaxation theory
    if 'relaxation' in inter:
        # Check type
        if not isinstance(inter['relaxation'], list):
            raise ValueError("inter['relaxation'] must be a list of strings.")
        if not all(isinstance(s, str) for s in inter['relaxation']):
            raise ValueError("inter['relaxation'] must be a list of strings.")

        # Check relaxation theories
        valid_rlx = {
            'damp',
            't1_t2',
            'redfield',
            'lindblad',
            'nottingham',
            'weizmann',
            'SRFK',
            'SRSK',
            'naka-zwan',
        }
        if not all(s in valid_rlx for s in inter['relaxation']):
            raise ValueError('unrecognised relaxation theory specification.')

        # Refuse simultaneous Redfield and Nakajima-Zwanzig theories
        if 'redfield' in inter['relaxation'] and 'naka-zwan' in inter['relaxation']:
            raise ValueError('redfield and naka-zwan are alternative evaluations of the same kernel, specify one.')

        # Enforce term retention policy specification
        if 'rlx_keep' not in inter:
            raise ValueError(
                "relaxation superoperator term retention policy must be specified in inter['rlx_keep'] field."
            )

        # Enforce relaxation destination
        if 'equilibrium' not in inter:
            raise ValueError("relaxation destination must be specified in inter['equilibrium'] variable.")

        # Enforce correlation time with Redfield theory
        if 'redfield' in inter['relaxation'] and 'tau_c' not in inter:
            raise ValueError('correlation time(s) must be specified with Redfield theory.')

        # Enforce correlation time with Nakajima-Zwanzig theory
        if 'naka-zwan' in inter['relaxation'] and 'tau_c' not in inter:
            raise ValueError('correlation time(s) must be specified with Nakajima-Zwanzig theory.')

        # Enforce kernel evaluation point with Nakajima-Zwanzig theory
        if 'naka-zwan' in inter['relaxation'] and 'nz_shift' not in inter:
            raise ValueError(
                "kernel evaluation point must be specified in inter['nz_shift'] with Nakajima-Zwanzig theory."
            )

        # Enforce kernel form with Nakajima-Zwanzig theory
        if 'naka-zwan' in inter['relaxation'] and 'nz_onshell' not in inter:
            raise ValueError("kernel form must be specified in inter['nz_onshell'] with Nakajima-Zwanzig theory.")

        # Check the Nakajima-Zwanzig kernel evaluation point
        if 'nz_shift' in inter:
            if 'naka-zwan' not in inter['relaxation']:
                raise ValueError("inter['nz_shift'] requires naka-zwan relaxation theory.")
            if isinstance(inter['nz_shift'], str):
                if inter['nz_shift'] != 'chem':
                    raise ValueError("the only character value allowed in inter['nz_shift'] is 'chem'.")
                if 'chem' not in inter or 'rp_rates' not in inter['chem']:
                    raise ValueError("inter['nz_shift']='chem' requires radical pair kinetics in inter['chem'].")
            elif (
                not isinstance(inter['nz_shift'], (int, float, complex, np.integer, np.floating, np.complexfloating))
                or isinstance(inter['nz_shift'], bool)
                or not np.isfinite(inter['nz_shift'])
                or np.real(inter['nz_shift']) < 0
            ):
                raise ValueError("inter['nz_shift'] must be 'chem' or a finite scalar with a non-negative real part.")

        # Check the Nakajima-Zwanzig kernel form switch
        if 'nz_onshell' in inter:
            if 'naka-zwan' not in inter['relaxation']:
                raise ValueError("inter['nz_onshell'] requires naka-zwan relaxation theory.")
            if not isinstance(inter['nz_onshell'], (bool, np.bool_)):
                raise ValueError("inter['nz_onshell'] must be a logical scalar.")

        # Enforce damping rate with isotropic damping
        if 'damp' in inter['relaxation'] and 'damp_rate' not in inter:
            raise ValueError('damping rate or tensor must be specified with non-selective damping.')

        # Enforce R1 and R2 rates with T1,T2 approximation
        if 't1_t2' in inter['relaxation'] and ('r1_rates' not in inter or 'r2_rates' not in inter):
            raise ValueError('R1 and R2 rates must be specified with extended T1,T2 relaxation theory.')

        # Enforce R1 and R2 rates with Lindblad theory
        if 'lindblad' in inter['relaxation'] and ('lind_r1_rates' not in inter or 'lind_r2_rates' not in inter):
            raise ValueError('R1 and R2 rates must be specified with Lindblad relaxation theory.')

        # Enforce R1e, R2e, R1n and R2n rates with Nottingham DNP theory
        if 'nottingham' in inter['relaxation'] and (
            'nott_r1e' not in inter or 'nott_r2e' not in inter or 'nott_r1n' not in inter or 'nott_r2n' not in inter
        ):
            raise ValueError('R1e, R2e, R1n and R2n rates must be specified with Nottingham DNP relaxation theory.')

        # Enforce R1e, R2e, R1n and R2n rates with Weizmann DNP theory
        if 'weizmann' in inter['relaxation'] and (
            'weiz_r1e' not in inter or 'weiz_r2e' not in inter or 'weiz_r1n' not in inter or 'weiz_r2n' not in inter
        ):
            raise ValueError('R1e, R2e, R1n and R2n rates must be specified with Weizmann DNP relaxation theory.')

        # Enforce R1d and R2d with Weizmann DNP theory
        if 'weizmann' in inter['relaxation'] and ('weiz_r1d' not in inter or 'weiz_r2d' not in inter):
            raise ValueError('R1d and R2d rates must be specified with Weizmann DNP relaxation theory.')

        # Enforce two electrons with Nottingham DNP theory
        if 'nottingham' in inter['relaxation']:
            n_electrons = sum(1 for iso in sys['isotopes'] if iso == 'E')
            if n_electrons != 2:
                raise ValueError('Nottingham DNP relaxation theory requires two electrons.')

        # Enforce correlation time with SRFK
        if 'SRFK' in inter['relaxation'] and 'srfk_tau_c' not in inter:
            raise ValueError(
                "SRFK requires modulation correlation time to be specified in inter['srfk_tau_c'] variable."
            )

        # Enforce modulation depth with SRFK
        if 'SRFK' in inter['relaxation'] and 'srfk_mdepth' not in inter:
            raise ValueError("SRFK requires modulation depths to be specified in inter['srfk_mdepth'] variable.")

        # Insist on source list with SRSK
        if 'SRSK' in inter['relaxation'] and 'srsk_sources' not in inter:
            raise ValueError("SRSK requires source spin list in inter['srsk_sources'] variable.")

    # Check rotational correlation time
    if 'tau_c' in inter:
        if not isinstance(inter['tau_c'], list):
            raise ValueError(
                "inter['tau_c'] must be a list with the number of elements matching the number of chemical species."
            )

        # Inspect the elements
        for s in range(len(inter['tau_c'])):
            tc_s = inter['tau_c'][s]

            # Check type and dimension
            if not isinstance(tc_s, (list, np.ndarray)):
                tc_s = [tc_s]
            tc_arr = np.asarray(tc_s).flatten()
            if tc_arr.size > 3 or tc_arr.size == 0:
                raise ValueError("elements of inter['tau_c'] must be numeric vectors of size 1, 2 or 3.")

            # Check value
            if not np.isreal(tc_arr).all() or np.any(tc_arr < 0):
                raise ValueError("elements of inter['tau_c'] must be non-negative and real.")

            # Enforce a rotational kernel theory if tau_c is specified
            if 'relaxation' not in inter or not (
                'redfield' in inter['relaxation'] or 'naka-zwan' in inter['relaxation']
            ):
                raise ValueError("inter['tau_c'] requires Redfield or Nakajima-Zwanzig relaxation theory.")

        # Match the chemistry
        if 'chem' in inter and 'parts' in inter.get('chem', {}):
            if len(inter['chem']['parts']) != len(inter['tau_c']):
                raise ValueError("the number of elements in inter['tau_c'] must match the number of chemical species.")
        elif len(inter['tau_c']) != 1:
            raise ValueError(
                "a system with a single chemical species can only have one element in inter['tau_c'] list."
            )

    # Check SRFK correlation time
    if 'srfk_tau_c' in inter:
        # Check type and dimension
        if not isinstance(inter['srfk_tau_c'], list):
            raise ValueError("inter['srfk_tau_c'] must be a list of 2-element vectors.")
        for n in range(len(inter['srfk_tau_c'])):
            tc_n = np.asarray(inter['srfk_tau_c'][n])
            if not np.isreal(tc_n).all() or tc_n.size != 2:
                raise ValueError("inter['srfk_tau_c'] must be a list of 2-element vectors.")

        # Enforce SRFK theory if srfk_tau_c is specified
        if 'relaxation' not in inter or 'SRFK' not in inter['relaxation']:
            raise ValueError("inter['srfk_tau_c'] requires SRFK relaxation theory.")

    # Check term retention
    if 'rlx_keep' in inter:
        # Check type
        if not isinstance(inter['rlx_keep'], str):
            raise ValueError("inter['rlx_keep'] must be a string.")

        # Check contents
        if inter['rlx_keep'] not in {'diagonal', 'kite', 'secular', 'labframe'}:
            raise ValueError("allowed values for inter['rlx_keep'] are 'diagonal', 'kite', 'secular' and 'labframe'.")

    # Check dynamic frequency shift retention
    if 'rlx_dfs' in inter:
        # Check type
        if not isinstance(inter['rlx_dfs'], str):
            raise ValueError("inter['rlx_dfs'] must be a string.")

        # Check contents
        if inter['rlx_dfs'] not in {'keep', 'ignore'}:
            raise ValueError("allowed values for inter['rlx_dfs'] are 'keep' and 'ignore'.")

    # Check SRFK modulation depths
    if 'srfk_mdepth' in inter:
        niso = len(sys['isotopes'])

        # Check type
        if not isinstance(inter['srfk_mdepth'], list):
            raise ValueError("inter['srfk_mdepth'] must be a list of empty matrices or scalars.")

        # Check dimensions
        if len(inter['srfk_mdepth']) != niso:
            raise ValueError("both dimensions of inter['srfk_mdepth'] array should match the number of spins.")
        for row in inter['srfk_mdepth']:
            if len(row) != niso:
                raise ValueError("both dimensions of inter['srfk_mdepth'] array should match the number of spins.")

        # Make sure all non-empty elements are non-negative real numbers
        for n in range(niso):
            for k in range(niso):
                md_nk = inter['srfk_mdepth'][n][k]
                if md_nk is not None:
                    if not np.isreal(md_nk) or md_nk < 0:
                        raise ValueError(
                            "non-empty elements of inter['srfk_mdepth'] must be non-negative real numbers."
                        )

        # Disallow quadratic scalar couplings
        for n in range(niso):
            md_nn = inter['srfk_mdepth'][n][n]
            if md_nn is not None and abs(md_nn) > 0:
                raise ValueError('scalar couplings cannot be quadratic.')

        # Enforce SRFK if SRFK modulation depths are specified
        if 'relaxation' not in inter or 'SRFK' not in inter['relaxation']:
            raise ValueError("inter['srfk_mdepth'] requires SRFK relaxation theory.")

    # Check equilibrium switch
    if 'equilibrium' in inter:
        # Check type
        if not isinstance(inter['equilibrium'], str):
            raise ValueError("inter['equilibrium'] must be a string.")

        # Check contents
        if inter['equilibrium'] not in {'zero', 'IME', 'dibari'}:
            raise ValueError("allowed values for inter['equilibrium'] are 'zero', 'IME' and 'dibari'.")

        # Enforce temperature
        if inter['equilibrium'] in {'IME', 'dibari'} and 'temperature' not in inter:
            raise ValueError("inter['temperature'] is required when relaxation has a target.")

    # Check damping rate
    if 'damp_rate' in inter:
        # Enforce isotropic damping if damp_rate is specified
        if 'damp' not in inter.get('relaxation', []):
            raise ValueError("inter['damp_rate'] can only be specified with damp relaxation theory.")

        # Check type
        dr = inter['damp_rate']
        if not isinstance(dr, (int, float, np.integer, np.floating, np.ndarray)):
            raise ValueError("inter['damp_rate'] must be a real scalar or a 3x3 matrix.")
        if isinstance(dr, np.ndarray):
            if dr.shape != (3, 3) or not np.isreal(dr).all():
                raise ValueError("inter['damp_rate'] must be a real scalar or a 3x3 matrix.")
        elif not np.isreal(dr):
            raise ValueError("inter['damp_rate'] must be a real scalar or a 3x3 matrix.")

        # Check eigenvalues are non-negative
        if isinstance(dr, np.ndarray) and np.array_equal(dr, dr.T):
            eigvals = np.linalg.eigvalsh(dr)
        elif isinstance(dr, np.ndarray):
            eigvals = np.linalg.eigvals(dr).real
        else:
            eigvals = np.array([dr])
        if np.any(eigvals < 0):
            raise ValueError("inter['damp_rate'] must have non-negative eigenvalues.")

    # Check R1 rates for T1/T2
    if 'r1_rates' in inter:
        # Check type and count
        if not isinstance(inter['r1_rates'], list):
            raise ValueError("inter['r1_rates'] must be a list of scalars, or 3x3 matrices, or function handles.")
        if len(inter['r1_rates']) != len(sys['isotopes']):
            raise ValueError("element count in inter['r1_rates'] must match the number of spins.")

        # Check elements
        for n in range(len(inter['r1_rates'])):
            r1_n = inter['r1_rates'][n]

            # Check scalar relaxation rates
            if isinstance(r1_n, (int, float, np.integer, np.floating)):
                # Must be real numbers, negative values allowed
                # because rate subtraction scenarios can exist
                if not np.isreal(r1_n):
                    raise ValueError("scalars in inter['r1_rates'] must be real.")

            # Check 3x3 relaxation rate tensors
            elif isinstance(r1_n, np.ndarray) and r1_n.shape == (3, 3):
                # Must be real symmetric, negative definite allowed
                # because rate subtraction scenarios can exist
                if not np.isreal(r1_n).all():
                    raise ValueError("3x3 matrices in inter['r1_rates'] must be real.")
                if np.linalg.norm(r1_n - r1_n.T, 2) > 1e-6 * np.linalg.norm(r1_n, 2):
                    raise ValueError("3x3 matrices in inter['r1_rates'] must be symmetric.")

            # Check function handles
            elif callable(r1_n):
                # The function handles must be 2*pi periodic
                test_angles = [2 * np.pi * np.random.rand(), np.pi * np.random.rand(), 2 * np.pi * np.random.rand()]
                test_values = [
                    r1_n(test_angles[0], test_angles[1], test_angles[2]),
                    r1_n(test_angles[0] + 2 * np.pi, test_angles[1], test_angles[2]),
                    r1_n(test_angles[0], test_angles[1] + 2 * np.pi, test_angles[2]),
                    r1_n(test_angles[0], test_angles[1], test_angles[2] + 2 * np.pi),
                ]
                for i in range(3):
                    if abs(test_values[i] - test_values[i + 1]) > 1e-6 * (
                        abs(test_values[i]) + abs(test_values[i + 1])
                    ):
                        raise ValueError(
                            "function handles in inter['r1_rates'] must be 2*pi periodic in all arguments."
                        )

            else:
                # Complain and bomb out
                raise ValueError("inter['r1_rates'] must be a list of scalars, or 3x3 matrices, or function handles.")

        # Enforce T1,T2 theory if inter.r1_rates rates are specified
        if 't1_t2' not in inter.get('relaxation', []):
            raise ValueError("inter['r1_rates'] may only be specified with T1,T2 relaxation theory.")

    # Check R2 rates for T1/T2
    if 'r2_rates' in inter:
        # Check type and count
        if not isinstance(inter['r2_rates'], list):
            raise ValueError("inter['r2_rates'] must be a list of scalars, or 3x3 matrices, or function handles.")
        if len(inter['r2_rates']) != len(sys['isotopes']):
            raise ValueError("element count in inter['r2_rates'] must match the number of spins.")

        # Check elements
        for n in range(len(inter['r2_rates'])):
            r2_n = inter['r2_rates'][n]

            # Check scalar relaxation rates
            if isinstance(r2_n, (int, float, np.integer, np.floating)):
                # Must be real numbers, negative values allowed
                # because rate subtraction scenarios can exist
                if not np.isreal(r2_n):
                    raise ValueError("scalars in inter['r2_rates'] must be real.")

            # Check 3x3 relaxation rate tensors
            elif isinstance(r2_n, np.ndarray) and r2_n.shape == (3, 3):
                # Must be real symmetric, negative definite allowed
                # because rate subtraction scenarios can exist
                if not np.isreal(r2_n).all():
                    raise ValueError("3x3 matrices in inter['r2_rates'] must be real.")
                if np.linalg.norm(r2_n - r2_n.T, 2) > 1e-6 * np.linalg.norm(r2_n, 2):
                    raise ValueError("3x3 matrices in inter['r2_rates'] must be symmetric.")

            # Check function handles
            elif callable(r2_n):
                # The function handles must be 2*pi periodic
                test_angles = [2 * np.pi * np.random.rand(), np.pi * np.random.rand(), 2 * np.pi * np.random.rand()]
                test_values = [
                    r2_n(test_angles[0], test_angles[1], test_angles[2]),
                    r2_n(test_angles[0] + 2 * np.pi, test_angles[1], test_angles[2]),
                    r2_n(test_angles[0], test_angles[1] + 2 * np.pi, test_angles[2]),
                    r2_n(test_angles[0], test_angles[1], test_angles[2] + 2 * np.pi),
                ]
                for i in range(3):
                    if abs(test_values[i] - test_values[i + 1]) > 1e-6 * (
                        abs(test_values[i]) + abs(test_values[i + 1])
                    ):
                        raise ValueError(
                            "function handles in inter['r2_rates'] must be 2*pi periodic in all arguments."
                        )

            else:
                # Complain and bomb out
                raise ValueError("inter['r2_rates'] must be a list of scalars, or 3x3 matrices, or function handles.")

        # Enforce T1,T2 theory if inter.r2_rates rates are specified
        if 't1_t2' not in inter.get('relaxation', []):
            raise ValueError("inter['r2_rates'] may only be specified with T1,T2 relaxation theory.")

    # Check simultaneous presence of both Lindblad rate sets
    if ('lind_r1_rates' in inter) != ('lind_r2_rates' in inter):
        raise ValueError("inter['lind_r1_rates'] and inter['lind_r2_rates'] are required simultaneously.")

    # Check R1 rates for Lindblad
    if 'lind_r1_rates' in inter:
        # Check type and values
        lind_r1 = np.asarray(inter['lind_r1_rates'])
        if not np.isreal(lind_r1).all() or np.any(lind_r1 < 0):
            raise ValueError("inter['lind_r1_rates'] must be a vector of positive real numbers.")

        # Check dimension
        if lind_r1.size != len(sys['isotopes']):
            raise ValueError("the number of elements in inter['lind_r1_rates'] must be equal to the number of spins.")

        # Enforce Lindblad theory
        if 'lindblad' not in inter.get('relaxation', []):
            raise ValueError("inter['lind_r1_rates'] can only be specified with Lindblad relaxation theory.")

    # Check R2 rates for Lindblad
    if 'lind_r2_rates' in inter:
        # Check type and values
        lind_r2 = np.asarray(inter['lind_r2_rates'])
        if not np.isreal(lind_r2).all() or np.any(lind_r2 < 0):
            raise ValueError("inter['lind_r2_rates'] must be a vector of positive real numbers.")

        # Check dimension
        if lind_r2.size != len(sys['isotopes']):
            raise ValueError("the number of elements in inter['lind_r2_rates'] must be equal to the number of spins.")

        # Enforce Lindblad theory
        if 'lindblad' not in inter.get('relaxation', []):
            raise ValueError("inter['lind_r2_rates'] can only be specified with Lindblad relaxation theory.")

    # Check Lindblad relaxation rate sanity
    if 'lind_r1_rates' in inter and 'lind_r2_rates' in inter:
        if np.any(np.asarray(inter['lind_r2_rates']).ravel() < np.asarray(inter['lind_r1_rates']).ravel() / 2):
            raise ValueError('Lindblad relaxation theory forbids R2 < 0.5*R1 on thermodynamic grounds.')

    # Check simultaneous presence of both Weizmann DNP rates
    if ('weiz_r1e' in inter) != ('weiz_r2e' in inter):
        raise ValueError("inter['weiz_r1e'] and inter['weiz_r2e'] are required simultaneously.")

    # Check R1e rate for Weizmann DNP theory
    if 'weiz_r1e' in inter:
        _check_dnp_rate(inter, 'weiz_r1e', 'weizmann', sys)

    # Check R2e rate for Weizmann DNP theory
    if 'weiz_r2e' in inter:
        _check_dnp_rate(inter, 'weiz_r2e', 'weizmann', sys)

    # Check Weizmann relaxation rate sanity
    if 'weiz_r1e' in inter and 'weiz_r2e' in inter:
        if np.any(np.asarray(inter['weiz_r2e']).ravel() < np.asarray(inter['weiz_r1e']).ravel() / 2):
            raise ValueError('Weizmann DNP relaxation theory forbids R2e < 0.5*R1e on thermodynamic grounds.')

    # Check simultaneous presence of both Nottingham DNP rates
    if ('nott_r1e' in inter) != ('nott_r2e' in inter):
        raise ValueError("inter['nott_r1e'] and inter['nott_r2e'] are required simultaneously.")

    # Check R1e rate for Nottingham DNP theory
    if 'nott_r1e' in inter:
        _check_dnp_rate(inter, 'nott_r1e', 'nottingham', sys)

    # Check R2e rate for Nottingham DNP theory
    if 'nott_r2e' in inter:
        _check_dnp_rate(inter, 'nott_r2e', 'nottingham', sys)

    # Check Nottingham DNP relaxation rate sanity
    if 'nott_r1e' in inter and 'nott_r2e' in inter:
        if np.any(np.asarray(inter['nott_r2e']).ravel() < np.asarray(inter['nott_r1e']).ravel() / 2):
            raise ValueError('Nottingham DNP relaxation theory forbids R2e < 0.5*R1e on thermodynamic grounds.')

    # Check simultaneous presence of both Weizmann DNP rates
    if ('weiz_r1n' in inter) != ('weiz_r2n' in inter):
        raise ValueError("inter['weiz_r1n'] and inter['weiz_r2n'] are required simultaneously.")

    # Check R1n rate for Weizmann DNP theory
    if 'weiz_r1n' in inter:
        _check_dnp_rate(inter, 'weiz_r1n', 'weizmann', sys)

    # Check R2n rate for Weizmann DNP theory
    if 'weiz_r2n' in inter:
        _check_dnp_rate(inter, 'weiz_r2n', 'weizmann', sys)

    # Check Weizmann relaxation rate sanity
    if 'weiz_r1n' in inter and 'weiz_r2n' in inter:
        if np.any(np.asarray(inter['weiz_r2n']).ravel() < np.asarray(inter['weiz_r1n']).ravel() / 2):
            raise ValueError('Weizmann DNP relaxation theory forbids R2n < 0.5*R1n on thermodynamic grounds.')

    # Check simultaneous presence of both Nottingham DNP rates
    if ('nott_r1n' in inter) != ('nott_r2n' in inter):
        raise ValueError("inter['nott_r1n'] and inter['nott_r2n'] are required simultaneously.")

    # Check R1n rate for Nottingham DNP theory
    if 'nott_r1n' in inter:
        _check_dnp_rate(inter, 'nott_r1n', 'nottingham', sys)

    # Check R2n rate for Nottingham DNP theory
    if 'nott_r2n' in inter:
        _check_dnp_rate(inter, 'nott_r2n', 'nottingham', sys)

    # Check Nottingham DNP relaxation rate sanity
    if 'nott_r1n' in inter and 'nott_r2n' in inter:
        if np.any(np.asarray(inter['nott_r2n']).ravel() < np.asarray(inter['nott_r1n']).ravel() / 2):
            raise ValueError('Nottingham DNP relaxation theory forbids R2n < 0.5*R1n on thermodynamic grounds.')

    # Check simultaneous presence of both Weizmann DNP rates
    if ('weiz_r1d' in inter) != ('weiz_r2d' in inter):
        raise ValueError("inter['weiz_r1d'] and inter['weiz_r2d'] are required simultaneously.")

    # Check R1d rates for Weizmann DNP theory
    if 'weiz_r1d' in inter:
        _check_dnp_matrix_rate(inter, 'weiz_r1d', 'weizmann', sys)

    # Check R2d rates for Weizmann DNP theory
    if 'weiz_r2d' in inter:
        _check_dnp_matrix_rate(inter, 'weiz_r2d', 'weizmann', sys)

    # Check Weizmann relaxation rate sanity
    if 'weiz_r1d' in inter and 'weiz_r2d' in inter:
        if np.any(np.asarray(inter['weiz_r2d']).ravel() < np.asarray(inter['weiz_r1d']).ravel() / 2):
            raise ValueError('Weizmann DNP relaxation theory forbids R2d < 0.5*R1d on thermodynamic grounds.')

    # Check chemical kinetics
    if 'chem' in inter:
        niso = len(sys['isotopes'])

        # If rates are provided, insist on parts and concentrations
        if 'rates' in inter['chem'] and 'parts' not in inter['chem']:
            raise ValueError("subsystem identifiers (inter['chem']['parts']) must be provided.")
        elif 'rates' in inter['chem'] and 'concs' not in inter['chem']:
            raise ValueError("initial concentrations (inter['chem']['concs']) must be provided.")

        # Check chemical species specification
        if 'parts' in inter['chem']:
            # Basic type checks
            if not isinstance(inter['chem']['parts'], list):
                raise ValueError("inter['chem']['parts'] must be a list of vectors.")

            # Scalars, rows and columns are all vectors to the checks below
            # DIV: ccb7f53d8d7babd3453fa7
            inter['chem']['parts'] = [_part_vector(part) for part in inter['chem']['parts']]

            # Chemical subsystem specification
            for n in range(len(inter['chem']['parts'])):
                # Subsystem partitioning check
                for k in range(len(inter['chem']['parts'])):
                    if n != k:
                        set_n = set(inter['chem']['parts'][n])
                        set_k = set(inter['chem']['parts'][k])
                        if set_n & set_k:
                            raise ValueError(
                                'a given spin can only belong to one '
                                'chemical subsystem in '
                                "inter['chem']['parts'] variable."
                            )

                # Spin indexing check
                part_n = inter['chem']['parts'][n]
                if (
                    any(idx < 0 for idx in part_n)
                    or any(idx >= niso for idx in part_n)
                    or any(idx % 1 != 0 for idx in part_n)
                    or len(set(part_n)) != len(part_n)
                ):
                    raise ValueError(
                        "elements of inter['chem']['parts'] must be "
                        'vectors of unique non-negative integers not '
                        'exceeding the total number of spins minus one.'
                    )

                # If rates are given, insist on first order exchange
                if 'rates' in inter['chem']:
                    for k in range(len(inter['chem']['parts'])):
                        if len(inter['chem']['parts'][n]) != len(inter['chem']['parts'][k]):
                            raise ValueError(
                                'exchange mode: all chemical subsystems must have the same number of spins.'
                            )
                    for k in range(len(inter['chem']['parts'])):
                        for m in range(len(inter['chem']['parts'][n])):
                            # The m-th spins of the two subsystems must be the same isotope
                            idx_n = inter['chem']['parts'][n][m]
                            idx_k = inter['chem']['parts'][k][m]
                            if sys['isotopes'][idx_n] != sys['isotopes'][idx_k]:
                                raise ValueError(
                                    'exchange mode: isotope sequences in all chemical subsystems must be the same.'
                                )

        # Check reaction rate matrix
        if 'rates' in inter['chem']:
            rates = inter['chem']['rates']
            if not sps.issparse(rates):
                rates = np.asarray(rates)
                inter['chem']['rates'] = rates
            rates_are_real = np.isreal(rates.tocoo().data).all() if sps.issparse(rates) else np.isreal(rates).all()
            if not rates_are_real or rates.ndim != 2 or rates.shape[0] != rates.shape[1]:
                raise ValueError("inter['chem']['rates'] must be a real square matrix.")
            if rates.shape[0] != len(inter['chem']['parts']):
                raise ValueError(
                    "both dimensions of inter['chem']['rates'] "
                    'matrix must be equal to the number of chemical '
                    'subsystems.'
                )
            if sps.issparse(rates):
                column_sums = np.asarray(rates.sum(axis=0)).ravel()
                rates_one_norm = np.max(np.asarray(abs(rates).sum(axis=0)), initial=0.0)
            else:
                column_sums = np.sum(rates, axis=0)
                rates_one_norm = np.linalg.norm(rates, 1)
            if not np.all(np.abs(column_sums) <= 10 * np.finfo(float).eps * rates_one_norm):
                raise ValueError(
                    "inter['chem']['rates'] violates conservation of matter: column sums must be negligible."
                )

        # Check initial concentrations
        if 'concs' in inter['chem']:
            concs = np.asarray(inter['chem']['concs'])
            if not np.isreal(concs).all() or np.any(concs < 0):
                raise ValueError("inter['chem']['concs'] must be a vector of non-negative real numbers.")
            if concs.size != len(inter['chem']['parts']):
                raise ValueError(
                    'the number of initial concentrations must be equal to the number of chemical species.'
                )

        # Check flux specifications
        if 'flux_rate' in inter['chem'] and 'flux_type' not in inter['chem']:
            raise ValueError("flux type (inter['chem']['flux_type']) must be provided.")
        elif 'flux_type' in inter['chem'] and 'flux_rate' not in inter['chem']:
            raise ValueError("flux rates (inter['chem']['flux_rate']) must be provided.")

        # Check flux rate matrix
        if 'flux_rate' in inter['chem']:
            fr = inter['chem']['flux_rate']
            if not sps.issparse(fr):
                fr = np.asarray(fr)
                inter['chem']['flux_rate'] = fr
            flux_is_real = np.isreal(fr.tocoo().data).all() if sps.issparse(fr) else np.isreal(fr).all()
            if not flux_is_real or fr.ndim != 2 or fr.shape[0] != fr.shape[1]:
                raise ValueError("inter['chem']['flux_rate'] must be a real square matrix.")
            if fr.shape[0] != niso:
                raise ValueError(
                    "both dimensions of inter['chem']['flux_rate'] matrix must be equal to the number of spins."
                )

        # Check flux type
        if 'flux_type' in inter['chem']:
            if not isinstance(inter['chem']['flux_type'], str):
                raise ValueError("inter['chem']['flux_type'] must be a character string.")
            if inter['chem']['flux_type'] not in {'intermolecular', 'intramolecular'}:
                raise ValueError('incorrect flux type specification.')

        # Check radical pair kinetics
        if 'rp_theory' in inter['chem']:
            if not isinstance(inter['chem']['rp_theory'], str):
                raise ValueError("inter['chem']['rp_theory'] must be a string.")
            if inter['chem']['rp_theory'] not in {'haberkorn', 'jones-hore', 'exponential'}:
                raise ValueError(
                    "allowed values for inter['chem']['rp_theory'] are 'exponential', 'haberkorn' and 'jones-hore'."
                )
            if 'rp_electrons' not in inter['chem'] or 'rp_rates' not in inter['chem']:
                raise ValueError(
                    "inter['chem']['rp_electrons'] and "
                    "inter['chem']['rp_rates'] must be specified "
                    "alongside inter['chem']['rp_theory'] parameter."
                )

        if 'rp_electrons' in inter['chem']:
            if 'rp_theory' not in inter['chem'] or 'rp_rates' not in inter['chem']:
                raise ValueError(
                    "inter['chem']['rp_theory'] and "
                    "inter['chem']['rp_rates'] must be specified "
                    "alongside inter['chem']['rp_electrons'] parameter."
                )
            rp_e = np.asarray(inter['chem']['rp_electrons'])
            if rp_e.size != 2 or np.any(rp_e % 1 != 0) or np.any(rp_e < 1):
                raise ValueError("inter['chem']['rp_electrons'] must be a vector of two positive integers.")
            # Check that they refer to electrons (1-based)
            if np.any(rp_e > niso) or not all(sys['isotopes'][int(idx) - 1][0] == 'E' for idx in rp_e):
                raise ValueError(
                    "at least one of the elements of inter['chem']['rp_electrons'] does not refer to an electron."
                )

        if 'rp_rates' in inter['chem']:
            if 'rp_theory' not in inter['chem'] or 'rp_electrons' not in inter['chem']:
                raise ValueError(
                    "inter['chem']['rp_theory'] and "
                    "inter['chem']['rp_electrons'] must be specified "
                    "alongside inter['chem']['rp_rates'] parameter."
                )
            rp_r = np.asarray(inter['chem']['rp_rates'])
            if rp_r.size != 2 or not np.isreal(rp_r).all() or np.any(rp_r < 0):
                raise ValueError("inter['chem']['rp_rates'] must be a vector of two non-negative real numbers.")

    # Check bosonic mode parameters
    boson_mask = np.array([re.fullmatch(r'[CVT]\d+', name) is not None for name in sys['isotopes']])
    if 'modes' in inter:
        niso = len(sys['isotopes'])

        # Check type
        if not isinstance(inter['modes'], dict):
            # DIV: 62358d746fb8fdf1edf131
            raise ValueError("inter['modes'] must be a dict.")

        # Check the schema
        # KEEP: 79146047f990c46c5ae788
        odd_fields = sorted(set(inter['modes']) - _MODE_FIELDS)
        if odd_fields:
            raise ValueError('unrecognised inter.modes field: ' + odd_fields[0])

        # Check that there is something for the modes to describe
        if not np.any(boson_mask):
            raise ValueError("inter['modes'] is specified, but sys['isotopes'] contains no bosonic modes.")

        # Check that mode frequencies are present
        if 'frqs' not in inter['modes']:
            raise ValueError("inter['modes']['frqs'] must be specified when inter['modes'] is present.")

        # Check the per-particle scalar parameter lists
        scalar_flds = ['frqs', 'carriers', 'anharms', 'lifetimes', 'linewidths', 'qfactors', 't2_times']
        for fld_name in scalar_flds:
            if fld_name in inter['modes']:
                fld = inter['modes'][fld_name]

                # Check type and count
                if not isinstance(fld, list) or len(fld) != niso:
                    raise ValueError("inter['modes']['" + fld_name + "'] must be a list with one element per particle.")

                # Check the non-empty elements
                for n in range(niso):
                    if not _mode_empty(fld[n]):
                        # DIV: 03fd592dcc05c21489f810
                        if (
                            not isinstance(fld[n], (int, float, np.integer, np.floating))
                            or isinstance(fld[n], bool)
                            or not np.isfinite(fld[n])
                        ):
                            raise ValueError(
                                "non-empty elements of inter['modes']['" + fld_name + "'] must be real finite scalars."
                            )
                        if not boson_mask[n]:
                            raise ValueError(
                                "inter['modes']['"
                                + fld_name
                                + "'] is specified for particle "
                                + int2str(n + 1)
                                + ', which is not a bosonic mode.'
                            )

        # Check the per-mode parameter combinations
        for n in np.flatnonzero(boson_mask):
            # Check that the mode frequency is present
            if _mode_empty(inter['modes']['frqs'][n]):
                raise ValueError("inter['modes']['frqs'] must be specified for bosonic mode " + int2str(n + 1))

            # Check the rotating frame carrier
            carrier_n = None
            if 'carriers' in inter['modes'] and not _mode_empty(inter['modes']['carriers'][n]):
                carrier_n = inter['modes']['carriers'][n]
                if carrier_n <= 0:
                    raise ValueError(
                        "inter['modes']['carriers'] element for mode " + int2str(n + 1) + ' must be positive.'
                    )

            # Check the sign of the mode frequency
            if inter['modes']['frqs'][n] < 0 and sys['isotopes'][n][0] != 'T' and carrier_n is None:
                raise ValueError(
                    'negative frequency specified for bosonic mode '
                    + int2str(n + 1)
                    + ", declare inter['modes']['carriers'] to make it a detuning."
                )

            # Count the damping specifications
            damp_count = 0
            if 'lifetimes' in inter['modes'] and not _mode_empty(inter['modes']['lifetimes'][n]):
                if inter['modes']['lifetimes'][n] <= 0:
                    raise ValueError(
                        "inter['modes']['lifetimes'] element for mode " + int2str(n + 1) + ' must be positive.'
                    )
                damp_count = damp_count + 1

            if 'linewidths' in inter['modes'] and not _mode_empty(inter['modes']['linewidths'][n]):
                if inter['modes']['linewidths'][n] <= 0:
                    raise ValueError(
                        "inter['modes']['linewidths'] element for mode " + int2str(n + 1) + ' must be positive.'
                    )
                damp_count = damp_count + 1

            if 'qfactors' in inter['modes'] and not _mode_empty(inter['modes']['qfactors'][n]):
                if inter['modes']['qfactors'][n] <= 0:
                    raise ValueError(
                        "inter['modes']['qfactors'] element for mode " + int2str(n + 1) + ' must be positive.'
                    )
                if carrier_n is None and inter['modes']['frqs'][n] == 0:
                    raise ValueError(
                        "inter['modes']['qfactors'] for mode "
                        + int2str(n + 1)
                        + " needs a non-zero physical frequency, use inter['modes']['lifetimes'] "
                        "or inter['modes']['linewidths']."
                    )
                damp_count = damp_count + 1

            # Refuse more than one damping specification
            if damp_count > 1:
                raise ValueError('multiple damping specifications for bosonic mode ' + int2str(n + 1))

            # Check that a damped mode sits at a positive physical frequency
            if damp_count > 0 and carrier_n is not None and (carrier_n + inter['modes']['frqs'][n]) <= 0:
                raise ValueError(
                    'the physical frequency of damped bosonic mode '
                    + int2str(n + 1)
                    + " must be positive, check inter['modes']['carriers'] and inter['modes']['frqs']."
                )

            # Check the coherence time
            if 't2_times' in inter['modes'] and not _mode_empty(inter['modes']['t2_times'][n]):
                if inter['modes']['t2_times'][n] <= 0:
                    raise ValueError(
                        "inter['modes']['t2_times'] element for mode " + int2str(n + 1) + ' must be positive.'
                    )

        # Check the pairwise coupling arrays
        pair_flds = ['exchange', 'kerr', 'longitudinal', 'dispersive']
        for fld_name in pair_flds:
            if fld_name in inter['modes']:
                fld = inter['modes'][fld_name]

                # Check type and dimensions
                if (
                    not isinstance(fld, list)
                    or len(fld) != niso
                    or any(not isinstance(row, list) or len(row) != niso for row in fld)
                ):
                    raise ValueError(
                        "inter['modes']['" + fld_name + "'] must be a list with dimensions nspins x nspins."
                    )

                # Check the non-empty elements
                for n in range(niso):
                    for k in range(niso):
                        if not _mode_empty(fld[n][k]):
                            if (
                                not isinstance(fld[n][k], (int, float, np.integer, np.floating))
                                or isinstance(fld[n][k], bool)
                                or not np.isfinite(fld[n][k])
                            ):
                                raise ValueError(
                                    "non-empty elements of inter['modes']['"
                                    + fld_name
                                    + "'] must be real finite scalars."
                                )

                            # Longitudinal couplings may sit in either triangle, but not both
                            if fld_name == 'longitudinal':
                                if n == k:
                                    raise ValueError(
                                        "inter['modes']['longitudinal'] must not have entries on the main diagonal."
                                    )
                                if not _mode_empty(fld[k][n]):
                                    raise ValueError(
                                        "inter['modes']['longitudinal'] is declared for both {"
                                        + int2str(n + 1)
                                        + ','
                                        + int2str(k + 1)
                                        + '} and {'
                                        + int2str(k + 1)
                                        + ','
                                        + int2str(n + 1)
                                        + '}, which is ambiguous.'
                                    )

                            elif n >= k:
                                raise ValueError(
                                    "inter['modes']['" + fld_name + "'] must only have entries above the main diagonal."
                                )

                            # Check the bosonic partner counts
                            nbosons = int(boson_mask[n]) + int(boson_mask[k])
                            if fld_name == 'exchange' and nbosons == 0:
                                raise ValueError(
                                    "inter['modes']['exchange'] between particles "
                                    + int2str(n + 1)
                                    + ' and '
                                    + int2str(k + 1)
                                    + ": spin-spin couplings belong in inter['coupling']."
                                )
                            if fld_name == 'kerr' and nbosons != 2:
                                raise ValueError(
                                    "inter['modes']['kerr'] between particles "
                                    + int2str(n + 1)
                                    + ' and '
                                    + int2str(k + 1)
                                    + ' requires two bosonic modes.'
                                )
                            if fld_name == 'longitudinal' and nbosons == 0:
                                raise ValueError(
                                    "inter['modes']['longitudinal'] between particles "
                                    + int2str(n + 1)
                                    + ' and '
                                    + int2str(k + 1)
                                    + ' requires at least one bosonic mode.'
                                )
                            if fld_name == 'dispersive' and nbosons != 1:
                                raise ValueError(
                                    "inter['modes']['dispersive'] between particles "
                                    + int2str(n + 1)
                                    + ' and '
                                    + int2str(k + 1)
                                    + ' requires one spin and one bosonic mode; number-number couplings '
                                    "between modes belong in inter['modes']['kerr']."
                                )

        # Check the spin Hamiltonian modulation arrays
        deriv_flds = ['coupling_mod', 'zeeman_mod']
        for fld_name in deriv_flds:
            if fld_name in inter['modes']:
                fld = inter['modes'][fld_name]

                # Check type and dimensions
                if (
                    not isinstance(fld, list)
                    or len(fld) != niso
                    or any(not isinstance(row, list) or len(row) != niso for row in fld)
                ):
                    raise ValueError(
                        "inter['modes']['" + fld_name + "'] must be a list with dimensions nspins x nspins."
                    )

                # Check the non-empty entries
                for n in range(niso):
                    for k in range(niso):
                        if not _mode_empty(fld[n][k]):
                            if int(boson_mask[n]) + int(boson_mask[k]) != 2:
                                raise ValueError(
                                    "inter['modes']['"
                                    + fld_name
                                    + "'] entry {"
                                    + int2str(n + 1)
                                    + ','
                                    + int2str(k + 1)
                                    + '} requires two bosonic mode indices.'
                                )
                            if n > k:
                                raise ValueError(
                                    "inter['modes']['"
                                    + fld_name
                                    + "'] must only have entries on or above the main diagonal."
                                )
                            if not isinstance(fld[n][k], list) or len(fld[n][k]) > 2:
                                raise ValueError(
                                    "inter['modes']['"
                                    + fld_name
                                    + "'] entries must be lists with at most two derivative orders."
                                )
                            if len(fld[n][k]) >= 1 and not _mode_empty(fld[n][k][0]) and n != k:
                                raise ValueError(
                                    "first derivative in inter['modes']['"
                                    + fld_name
                                    + "'] entry {"
                                    + int2str(n + 1)
                                    + ','
                                    + int2str(k + 1)
                                    + '} requires a diagonal mode pair.'
                                )

                            # Check the derivative blocks of each order
                            for m2 in range(len(fld[n][k])):
                                block = fld[n][k][m2]
                                if _mode_empty(block):
                                    continue

                                if fld_name == 'coupling_mod':
                                    if (
                                        not isinstance(block, list)
                                        or len(block) != niso
                                        or any(not isinstance(row, list) or len(row) != niso for row in block)
                                    ):
                                        raise ValueError(
                                            'coupling derivative blocks must be lists with dimensions nspins x nspins.'
                                        )
                                    for p in range(niso):
                                        for q in range(niso):
                                            if not _mode_empty(block[p][q]):
                                                if boson_mask[p] or boson_mask[q]:
                                                    raise ValueError(
                                                        'coupling derivative tensors may only connect spin index pairs.'
                                                    )
                                                tens = np.asarray(block[p][q])
                                                if (
                                                    not np.issubdtype(tens.dtype, np.number)
                                                    or not np.all(np.isreal(tens))
                                                    or tens.shape != (3, 3)
                                                    or not np.all(np.isfinite(tens))
                                                ):
                                                    raise ValueError(
                                                        'coupling derivative tensors must be real finite 3x3 matrices.'
                                                    )

                                else:
                                    # DIV: 81e343d6f134148f256a90
                                    if not isinstance(block, list) or len(block) != niso:
                                        raise ValueError(
                                            'field derivative blocks must be flat lists with one element per particle.'
                                        )
                                    for p in range(niso):
                                        if not _mode_empty(block[p]):
                                            if boson_mask[p]:
                                                raise ValueError(
                                                    'field derivative vectors may only be specified for spins.'
                                                )
                                            vec = np.asarray(block[p])
                                            # KEEP: cc860a95511aae769b657a
                                            if (
                                                not np.issubdtype(vec.dtype, np.number)
                                                or not np.all(np.isreal(vec))
                                                or vec.shape != (1, 3)
                                                or not np.all(np.isfinite(vec))
                                            ):
                                                raise ValueError(
                                                    'field derivative vectors must be real finite 1x3 vectors.'
                                                )

    # Check that bosonic modes carry no spin interactions
    if np.any(boson_mask):
        niso = len(sys['isotopes'])
        zeeman_flds = ['eigs', 'euler', 'matrix', 'scalar']

        # Refuse Zeeman interactions on bosonic modes
        for fld_name in zeeman_flds:
            if 'zeeman' in inter and fld_name in inter['zeeman']:
                for n in np.flatnonzero(boson_mask):
                    if not _mode_empty(inter['zeeman'][fld_name][n]):
                        raise ValueError(
                            'Zeeman interactions cannot be specified for bosonic modes, particle ' + int2str(n + 1)
                        )

        # Refuse spin-spin couplings on bosonic modes
        for fld_name in zeeman_flds:
            if 'coupling' in inter and fld_name in inter['coupling']:
                for n in range(niso):
                    for k in range(niso):
                        if (boson_mask[n] or boson_mask[k]) and not _mode_empty(inter['coupling'][fld_name][n][k]):
                            raise ValueError(
                                'spin-spin couplings cannot be specified for bosonic modes, particle pair {'
                                + int2str(n + 1)
                                + ','
                                + int2str(k + 1)
                                + '}'
                            )

        # Refuse coordinates on bosonic modes
        if 'coordinates' in inter:
            for n in np.flatnonzero(boson_mask):
                if not _mode_empty(inter['coordinates'][n]):
                    raise ValueError('coordinates cannot be specified for bosonic modes, particle ' + int2str(n + 1))

        # Refuse non-zero T1,T2 relaxation rates on bosonic modes
        rate_flds = ['r1_rates', 'r2_rates']
        for fld_name in rate_flds:
            if fld_name in inter:
                for n in np.flatnonzero(boson_mask):
                    entry = inter[fld_name][n]
                    if (
                        not isinstance(entry, (int, float, np.integer, np.floating))
                        or isinstance(entry, bool)
                        or entry != 0
                    ):
                        raise ValueError(
                            "inter['"
                            + fld_name
                            + "'] must be zero for bosonic modes, particle "
                            + int2str(n + 1)
                            + "; use inter['modes'] damping instead."
                        )

        # Refuse non-zero Lindblad relaxation rates on bosonic modes
        rate_flds = ['lind_r1_rates', 'lind_r2_rates']
        for fld_name in rate_flds:
            if fld_name in inter and np.any(np.asarray(inter[fld_name]).ravel()[boson_mask] != 0):
                raise ValueError(
                    "inter['" + fld_name + "'] must be zero for bosonic modes; use inter['modes'] damping instead."
                )

    # Check the drop list
    if 'ignore' in inter:
        if not isinstance(inter['ignore'], list):
            raise ValueError("inter['ignore'] must be a list of two-element vectors.")
        for n in range(len(inter['ignore'])):
            ig_n = inter['ignore'][n]
            if not isinstance(ig_n, (list, np.ndarray)) or len(ig_n) != 2:
                raise ValueError("entries of inter['ignore'] list must be two-element vectors.")
            # 1-based indices from user
            if (
                not np.isreal(ig_n[0])
                or ig_n[0] < 1
                or ig_n[0] % 1 != 0
                or not np.isreal(ig_n[1])
                or ig_n[1] < 1
                or ig_n[1] % 1 != 0
            ):
                raise ValueError("elements of vectors in inter['ignore'] must be integers.")
            if ig_n[0] > len(sys['isotopes']) or ig_n[1] > len(sys['isotopes']):
                raise ValueError("an integer in inter['ignore'] exceeds the number of spins.")


def _check_dnp_rate(inter: dict, field_name: str, theory_name: str, sys: dict) -> None:
    """Helper for checking scalar DNP relaxation rates."""

    val = inter[field_name]

    # Check type and value
    if not isinstance(val, (int, float, np.integer, np.floating)) or val < 0 or not np.isreal(val):
        raise ValueError(f"inter['{field_name}'] must be a positive real number.")

    # Enforce the theory
    if theory_name not in inter.get('relaxation', []):
        raise ValueError(f"inter['{field_name}'] can only be specified with {theory_name} DNP relaxation theory.")


def _check_dnp_matrix_rate(inter: dict, field_name: str, theory_name: str, sys: dict) -> None:
    """Helper for checking matrix DNP relaxation rates."""

    val = np.asarray(inter[field_name])
    niso = len(sys['isotopes'])

    # Check type and values
    if not np.isreal(val).all() or np.any(val < 0):
        raise ValueError(f"inter['{field_name}'] must be a matrix of non-negative real numbers.")

    # Check dimension
    if val.shape != (niso, niso):
        raise ValueError(f"both dimensions of inter['{field_name}'] must be equal to the number of spins.")

    # Enforce the theory
    if theory_name not in inter.get('relaxation', []):
        raise ValueError(f"inter['{field_name}'] can only be specified with {theory_name} DNP relaxation theory.")


def _part_vector(part: object) -> object:
    """An element of inter['chem']['parts'], checked to be a vector and flattened."""

    # A ragged nesting has no shape, so it cannot be a vector
    try:
        part_arr = np.asarray(part)
    except ValueError:
        raise ValueError("inter['chem']['parts'] must be a list of vectors.") from None

    # A flat entry, or one that is not numeric, stays exactly as written
    if part_arr.ndim == 1 or not np.issubdtype(part_arr.dtype, np.number):
        return part

    # A scalar, a row and a column are vectors, and nothing else is
    if part_arr.ndim == 0 or (part_arr.ndim == 2 and 1 in part_arr.shape):
        return part_arr.ravel().tolist()

    raise ValueError("inter['chem']['parts'] must be a list of vectors.")


def _temperature_text(temperature: object) -> str:
    """num2str() of a temperature, with None giving the empty string."""

    return '' if temperature is None else num2str(temperature)


def _mode_empty(value: object) -> bool:
    """True for an empty element of an inter['modes'] list: None, an empty list or tuple, or an empty array."""

    # DIV: 781cdc5a2756925710bfc1
    if value is None:
        return True
    if isinstance(value, (list, tuple)):
        return len(value) == 0

    return bool(np.size(value) == 0)


def _find_nonempty(cells: list) -> tuple[list[int], list[int]]:
    """Row and column indices of the non-empty entries, in column-major order."""

    # DIV: 01a67097c55e7935251e27
    mask = np.array([[not _mode_empty(entry) for entry in row] for row in cells], dtype=bool)
    cols, rows = np.nonzero(mask.T)

    return [int(r) for r in rows], [int(c) for c in cols]


def _grow_orders(cells: list, row: int, col: int, order: int) -> list:
    """The list at cells[row][col], created if absent and padded with None to reach index order."""

    # DIV: 21a1a598df9a8debfd69c2
    target = cells[row][col]
    if target is None:
        target = []
        cells[row][col] = target
    while len(target) <= order:
        target.append(None)

    return target


# Those who beat their swords into plowshares will till
# the soil for those who did not.
#
# Benjamin Franklin
