"""
Parallelization test: multi-threaded evaluation of observables in Hilbert
space time propagation for pyrene radical spin system at low field. For
further information, see:

                  http://dx.doi.org/10.1063/1.3679656

Translated from parallelization_2.m

MATLAB implementation author(s):

    ledwards@cbs.mpg.de
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import os
import pathlib
import time

import numpy as np
import threadpoolctl

from spintropy import add_citation, assume, basis, create, evolution, hamiltonian, num2str, operator, orientation
from spintropy.demodata import demodata_path
from spintropy import gparse, g2spinach


@add_citation('Edwards2012', 'Parallel density matrix propagation')
def parallelization_2():
    """Parallelization benchmark: pyrene cation at low field."""

    # Read the spin system properties (vacuum DFT calculation)
    options = {'no_xyz': 1}
    std_sys = demodata_path('gaussian', 'standard_systems', 'pyrene_cation.log')
    sys, inter = g2spinach(gparse(std_sys), [['E', 'E'], ['H', '1H']], [0, 0], options)

    # Magnet field
    sys['magnet'] = 50e-6

    # Basis set
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Assumptions
    spin_system = assume(spin_system, 'labframe')

    # Hamiltonian operator
    H, Q = hamiltonian(spin_system, compute_aniso=True)
    H = H + orientation(Q, [np.pi / 3, np.pi / 4, np.pi / 5])

    # Initial state
    rho = operator(spin_system, 'Lz', 'E')

    # Smaller of the machine's physical cores and this process's assigned CPUs
    ncores_available = _numcores()

    # Core counts to test (filter by available cores)
    ncores_list = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
    ncores_list = [n for n in ncores_list if n <= ncores_available]

    # Parallel propagation benchmark, 200 steps
    for n in ncores_list:
        # Run the evolution on n threads and time it
        with threadpoolctl.threadpool_limits(limits=n):
            t0 = time.perf_counter()
            evolution(spin_system, H, rho, rho, 5e-9, 200, 'observable')
            elapsed = time.perf_counter() - t0

        # Report to the user
        print(num2str(n) + ' cores, execution time ' + num2str(elapsed) + ' seconds')


def _numcores() -> int:
    """The smaller of the machine's physical cores and the CPUs assigned to this process."""

    # Physical cores in the machine, one per distinct (socket, core) pair
    topology = pathlib.Path('/sys/devices/system/cpu').glob('cpu[0-9]*/topology')
    physical = {((cpu / 'physical_package_id').read_text(), (cpu / 'core_id').read_text()) for cpu in topology}
    if not physical:
        raise RuntimeError('parallelization_2: no CPU topology found under /sys/devices/system/cpu.')

    # Logical cores the operating system assigned to this process
    assigned = os.sched_getaffinity(0)

    return min(len(physical), len(assigned))


if __name__ == '__main__':
    parallelization_2()
