"""
Parallelization test: multi-threaded evaluation of observables in
Hilbert space time propagation.

For further information, see: http://dx.doi.org/10.1063/1.3679656

Spin system of 3-phenylmethylene-1H,3H-naphtho-[1,8-c,d]-pyran-1-one.
Source: Penchav, et al., Spec. Acta Part A, 78 (2011) 559-565.

Translated from parallelization_1.m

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

import threadpoolctl

from spintropy import add_citation, assume, basis, create, evolution, hamiltonian, num2str, operator


@add_citation('Edwards2012', 'Parallel density matrix propagation')
@add_citation('Penchev2011', 'Naphthopyranone NMR shift and coupling data')
def parallelization_1():
    """Parallelization benchmark: Hilbert space propagation with observables."""

    # Magnetic induction
    sys = {}
    sys['magnet'] = 14.095

    # Spin system
    sys['isotopes'] = ['1H', '1H', '1H', '1H', '1H', '1H', '1H', '1H', '1H', '1H', '1H', '1H']

    # Chemical shifts
    inter = {}
    inter['zeeman'] = {'scalar': [8.345, 7.741, 8.097, 8.354, 7.784, 8.330, 7.059, 7.941, 7.466, 7.326, 7.466, 7.941]}

    # Scalar couplings
    inter['coupling'] = {'scalar': [[None] * 12 for _ in range(12)]}
    inter['coupling']['scalar'][0][1] = 7.8
    inter['coupling']['scalar'][0][2] = 0.9
    inter['coupling']['scalar'][1][2] = 7.8
    inter['coupling']['scalar'][3][4] = 8.4
    inter['coupling']['scalar'][3][5] = 1.2
    inter['coupling']['scalar'][4][5] = 7.2
    inter['coupling']['scalar'][7][8] = 7.8
    inter['coupling']['scalar'][7][9] = 1.2
    inter['coupling']['scalar'][8][9] = 7.8
    inter['coupling']['scalar'][9][10] = 7.8
    inter['coupling']['scalar'][9][11] = 1.2
    inter['coupling']['scalar'][10][11] = 7.8

    # Basis set
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Assumptions
    spin_system = assume(spin_system, 'nmr')

    # Hamiltonian operator
    H, _ = hamiltonian(spin_system)

    # Initial state
    rho = operator(spin_system, 'Lx', 'all')

    # Smaller of the machine's physical cores and this process's assigned CPUs
    ncores_available = _numcores()

    # Core counts to test (filter by available cores)
    ncores_list = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
    ncores_list = [n for n in ncores_list if n <= ncores_available]

    # Parallel propagation benchmark, 1000 steps
    for n in ncores_list:
        # Run the evolution on n threads and time it
        with threadpoolctl.threadpool_limits(limits=n):
            t0 = time.perf_counter()
            evolution(spin_system, H, rho, rho, 1e-3, 1000, 'observable')
            elapsed = time.perf_counter() - t0

        # Report to the user
        print(num2str(n) + ' cores, execution time ' + num2str(elapsed) + ' seconds')


def _numcores() -> int:
    """The smaller of the machine's physical cores and the CPUs assigned to this process."""

    # Physical cores in the machine, one per distinct (socket, core) pair
    topology = pathlib.Path('/sys/devices/system/cpu').glob('cpu[0-9]*/topology')
    physical = {((cpu / 'physical_package_id').read_text(), (cpu / 'core_id').read_text()) for cpu in topology}
    if not physical:
        raise RuntimeError('parallelization_1: no CPU topology found under /sys/devices/system/cpu.')

    # Logical cores the operating system assigned to this process
    assigned = os.sched_getaffinity(0)

    return min(len(physical), len(assigned))


if __name__ == '__main__':
    parallelization_1()
