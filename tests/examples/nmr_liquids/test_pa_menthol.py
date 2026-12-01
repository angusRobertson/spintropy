"""Tests for examples/nmr_liquids/pa_menthol.py.

pa_menthol.m takes its whole spin system from ``load('menthol.mat','sys','inter')``.
In that file ``inter.zeeman.scalar`` is a 1x20 cell array of proton chemical
shifts in ppm, fourteen of them distinct because each of the three methyl
groups gives three equal ones, and ``inter.coupling.scalar`` is a 20x20 cell
array of J-couplings in Hz, with 28 nonzero entries, all above the diagonal.

Unpacking either cell array one level too deep reads only its first cell: all
twenty protons then get the first shift, 1.1301 ppm, no coupling reaches
create(), and the simulated spectrum is a single line.

Ground truth is MATLAB R2025b. MATLAB's own ``load`` of upstream's menthol.mat,
which is byte-identical to the shipped one, printed every shift and every
nonzero coupling with ``%.17g``, the class ``double`` for every cell of both
arrays, and::

    distinct shifts 14
    nonzero couplings 28, on or below the diagonal 0

Each value below is the shortest decimal that round-trips the printed double.

The tests run the example up to basis(), so that the real create() builds the
spin system, and check both what create() was handed and what it built.

Two tests check the loaded system against MATLAB results that do not come from
its load: the IK-2 coupling subgraphs its basis() reported, and the first moment
of the spectrum it simulated, which isotropic couplings cannot move.

Coverage: SCOPE31-PARTIAL -- the spin system handed to create() and the
symmetry groups handed to basis(). The simulation itself is covered only by the
corpus run.
"""

from __future__ import annotations

import copy

import matplotlib

matplotlib.use('Agg')

import numpy as np
import pytest

from spintropy.examples.nmr_liquids import pa_menthol as module

# MATLAB's sys.magnet, in Tesla
MATLAB_MAGNET = 11.745678818824477

# MATLAB's sys.labels, in spin order; every sys.isotopes cell is '1H'
# fmt: off
MATLAB_LABELS = ['H3', 'H4', 'H6', 'H7', 'H7', 'H7', 'H12', 'H9', 'H10', 'H10',
                 'H10', 'H11', 'H11', 'H11', 'H1eq', 'H1ax', 'H2ax', 'H2eq', 'H5ax', 'H5eq']
# fmt: on

# MATLAB's inter.zeeman.scalar, in ppm, in spin order
# fmt: off
MATLAB_SHIFTS = [1.1301, 3.4302, 1.4444, 0.9331, 0.9331, 0.9331, 1.3536, 2.1895, 0.8311, 0.8311,
                 0.8311, 0.9493, 0.9493, 0.9493, 1.6822, 0.863,  0.9933, 1.6293, 0.9535, 1.9844]
# fmt: on

# MATLAB's nonzero inter.coupling.scalar cells, in Hz, keyed by MATLAB's 1-based (row, column)
# fmt: off
MATLAB_COUPLINGS = {
    (1, 2):   9.9, (1, 8):   2.7, (1, 17):  12.8, (1, 18):   3.0, (2, 7):    4.8, (2, 19):  10.9, (2, 20):   4.5,
    (3, 4):   6.6, (3, 5):   6.6, (3, 6):    6.6, (3, 15):   3.0, (3, 16):  12.0, (3, 19):  12.0, (3, 20):   4.0,
    (8, 9):   7.0, (8, 10):  7.0, (8, 11):   7.0, (8, 12):   7.1, (8, 13):   7.1, (8, 14):   7.1, (15, 16): 12.8,
    (15, 17): 3.3, (15, 18): 3.2, (15, 20):  2.2, (16, 17): 12.0, (16, 18):  3.3, (17, 18): 13.0, (19, 20): 12.1,
}
# fmt: on

# pa_menthol.m's bas.sym_spins, 1-based: the three methyl groups
MATLAB_SYM_SPINS = [[4, 5, 6], [9, 10, 11], [12, 13, 14]]

# MATLAB R2025b's own basis() report for pa_menthol.m's system, built by its
# create() and basis() from its own load of menthol.mat
MATLAB_CONNECTIVITY_DENSITY_PERCENT = 19
MATLAB_COUPLING_SUBGRAPHS = 19
MATLAB_KEPT_SUBGRAPH_SIZES = {5: 4, 6: 1, 8: 2}

# Intensity-weighted mean frequency, in Hz, of the real part of the spectrum
# MATLAB R2025b's capture of pa_menthol.m, on the axis Spinach's
# ft_axis gives it: linspace(-sweep/2, sweep/2, zerofill+1), last point dropped, plus offset
MATLAB_SPECTRUM_CENTROID_HZ = 645.7946619424281

# pa_menthol.m's parameters.sweep and parameters.npoints
SWEEP_HZ = 2000
NPOINTS = 8192

# The spin count of menthol.mat
NSPINS = 20


class _StopAtBasis(Exception):
    """Raised by the basis() spy once the spin system and the basis set have been recorded."""


@pytest.fixture(scope='module')
def handed():
    """Run pa_menthol() up to basis(); return what create() was handed, what it built, and the basis set."""
    recorded: dict = {}
    real_create = module.create

    def spy_create(sys, inter):
        recorded['sys'] = copy.deepcopy(sys)
        recorded['inter'] = copy.deepcopy(inter)
        return real_create(sys, inter)

    def spy_basis(spin_system, bas):
        recorded['spin_system'] = spin_system
        recorded['bas'] = bas
        raise _StopAtBasis

    patch = pytest.MonkeyPatch()
    patch.setattr(module, 'create', spy_create)
    patch.setattr(module, 'basis', spy_basis)
    try:
        with pytest.raises(_StopAtBasis):
            module.pa_menthol()
    finally:
        patch.undo()
    return recorded


def test_the_system_is_menthol_as_matlab_loads_it(handed):
    """sys.magnet, sys.isotopes and sys.labels reach create() as MATLAB's load gives them."""
    sys = handed['sys']
    assert sys['magnet'] == MATLAB_MAGNET
    assert sys['isotopes'] == ['1H'] * NSPINS
    assert sys['labels'] == MATLAB_LABELS


def test_every_proton_gets_its_own_chemical_shift(handed):
    """inter.zeeman.scalar reaches create() as MATLAB's twenty shifts, fourteen of them distinct.

    The values are read from the file, not computed, so they must be equal, not close.
    """
    shifts = handed['inter']['zeeman']['scalar']
    assert shifts == MATLAB_SHIFTS
    assert len(set(shifts)) == 14


def test_all_28_couplings_reach_create(handed):
    """inter.coupling.scalar reaches create() as MATLAB's 20x20 array: the 28 couplings, and zeros elsewhere."""
    couplings = handed['inter']['coupling']['scalar']
    assert len(couplings) == NSPINS
    assert all(len(row) == NSPINS for row in couplings)
    nonzero = {
        (row + 1, col + 1): value
        for row, cells in enumerate(couplings)
        for col, value in enumerate(cells)
        if value != 0
    }
    assert nonzero == MATLAB_COUPLINGS


def test_every_cell_is_a_double_as_in_matlab(handed):
    """Every shift and coupling is a float, because every cell's class in MATLAB is double.

    The file stores the whole-number cells in eight bits: scipy's loadmat returns
    382 of the 400 coupling cells as uint8 unless it is asked for MATLAB's classes.
    """
    inter = handed['inter']
    assert all(isinstance(value, float) for value in inter['zeeman']['scalar'])
    assert all(isinstance(value, float) for row in inter['coupling']['scalar'] for value in row)


def test_create_absorbs_every_shift(handed):
    """create() turns each isotropic shift into (1+1e-6*shift)*basefrq*eye(3), as create.m does for nuclei."""
    spin_system = handed['spin_system']
    for n, shift in enumerate(MATLAB_SHIFTS):
        expected = (1 + 1e-6 * shift) * spin_system['inter']['basefrqs'][n] * np.eye(3)
        np.testing.assert_allclose(spin_system['inter']['zeeman']['matrix'][n], expected, rtol=1e-14, atol=0)


def test_create_keeps_exactly_the_28_couplings(handed):
    """create() keeps a coupling tensor 2*pi*J*eye(3) at each of the 28 pairs, and none anywhere else."""
    matrices = handed['spin_system']['inter']['coupling']['matrix']
    present = {(n + 1, k + 1) for n in range(NSPINS) for k in range(NSPINS) if matrices[n][k] is not None}
    assert present == set(MATLAB_COUPLINGS)
    for (row, col), j_hz in MATLAB_COUPLINGS.items():
        np.testing.assert_allclose(matrices[row - 1][col - 1], 2 * np.pi * j_hz * np.eye(3), rtol=1e-15, atol=0)


def test_each_symmetry_group_is_one_methyl(handed):
    """bas.sym_spins names MATLAB's three groups, 0-based, and each holds three protons of one label and one shift."""
    sym_spins = handed['bas']['sym_spins']
    assert sym_spins == [[k - 1 for k in group] for group in MATLAB_SYM_SPINS]
    shifts = handed['inter']['zeeman']['scalar']
    labels = handed['sys']['labels']
    for group in sym_spins:
        assert len({labels[k] for k in group}) == 1
        assert len({shifts[k] for k in group}) == 1


def test_the_coupling_graph_has_matlabs_ik2_subgraphs(handed):
    """The coupling graph of what create() built gives the IK-2 subgraphs MATLAB's basis() reported.

    basis.m's IK-2 branch is redone here by hand, not by calling basis(): a
    pair is connected when its isotropic coupling exceeds 2*pi*inter_cutoff,
    every spin is connected to itself, and the graph is made reciprocal. Each
    distinct row is one coupling subgraph, prox_level 1 adds every single spin,
    and enclosed subgraphs are dropped. MATLAB printed a connectivity density of
    19%, 19 coupling subgraphs, one chemical substance of 20 spins, and kept
    four subgraphs of 5 spins, one of 6 and two of 8. A spin system with no
    couplings gives 5%, 20 subgraphs, twenty substances and twenty kept single
    spins.
    """
    spin_system = handed['spin_system']
    matrices = spin_system['inter']['coupling']['matrix']
    cutoff = 2 * np.pi * spin_system['tols']['inter_cutoff']

    # Connectivity as basis.m builds it for bas.connectivity='scalar_couplings'
    connected = np.eye(NSPINS, dtype=bool)
    for n in range(NSPINS):
        for k in range(NSPINS):
            if matrices[n][k] is not None and abs(np.trace(matrices[n][k]) / 3) > cutoff:
                connected[n, k] = True
    connected = connected | connected.T
    assert 100 * np.count_nonzero(connected) / connected.size == MATLAB_CONNECTIVITY_DENSITY_PERCENT

    # One chemical substance: every spin is reachable from the first
    reached = {0}
    frontier = [0]
    while frontier:
        spin = frontier.pop()
        for neighbour in np.flatnonzero(connected[spin]):
            if int(neighbour) not in reached:
                reached.add(int(neighbour))
                frontier.append(int(neighbour))
    assert reached == set(range(NSPINS))

    # IK-2 coupling subgraphs are the distinct rows of the connectivity matrix
    coupling_subgraphs = {frozenset(np.flatnonzero(row).tolist()) for row in connected}
    assert len(coupling_subgraphs) == MATLAB_COUPLING_SUBGRAPHS

    # Proximity subgraphs at prox_level 1 are single spins; enclosed subgraphs are dropped
    candidates = coupling_subgraphs | {frozenset([n]) for n in range(NSPINS)}
    kept = [subgraph for subgraph in candidates if not any(subgraph < other for other in candidates)]
    kept_sizes: dict[int, int] = {}
    for subgraph in kept:
        kept_sizes[len(subgraph)] = kept_sizes.get(len(subgraph), 0) + 1
    assert kept_sizes == MATLAB_KEPT_SUBGRAPH_SIZES


def test_the_mean_shift_is_the_first_moment_of_matlabs_spectrum(handed):
    """The shifts handed to create() put the first moment of MATLAB's own spectrum where it is.

    Isotropic J-couplings commute with the total L+, so they move lines but not
    the intensity-weighted mean frequency of an L+ spectrum, which is the mean
    Larmor offset of the twenty protons. Of the three apodisation windows, gauss
    and bad-z1 are real and even and move nothing; bad-z2, (C(x)+iS(x))/x with
    x = sqrt(40*t/T), is 1 + i*(20*pi/3)*t/T to first order, which moves it by
    (10/3)*sweep/(npoints-1) Hz. A wrong mean shift of 0.0001 ppm moves the
    prediction by 0.05 Hz; every proton at 1.1301 ppm moves it by 80 Hz.
    """
    shifts = handed['inter']['zeeman']['scalar']
    proton_frequency_hz = abs(handed['spin_system']['inter']['basefrqs'][0]) / (2 * np.pi)
    window_shift_hz = (10 / 3) * SWEEP_HZ / (NPOINTS - 1)
    predicted_hz = 1e-6 * np.mean(shifts) * proton_frequency_hz + window_shift_hz
    assert abs(predicted_hz - MATLAB_SPECTRUM_CENTROID_HZ) < 0.05
