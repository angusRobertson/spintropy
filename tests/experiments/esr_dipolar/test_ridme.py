"""Tests for experiments/esr_dipolar/ridme.py.

ridme.m reads ``parameters.probe_spin`` as a spin number counted from one and
checks it with ``parameters.probe_spin<1``. ridme() counts spins from zero, as
``state`` and ``operator`` do and as its docstring says, so the first spin of the
system is ``probe_spin=0``, which a lower bound of one would refuse.

The claims pinned here:

- **The first spin can be probed.** The grumbler accepts ``probe_spin=0`` in every
  integer spelling, and refuses what is not a non-negative whole real scalar.
- **The index is the sequence's own, not a free label.** Two spins with their offsets
  exchanged, probed at indices 0 and 1 respectively, give the same answer to rounding,
  and the other probe on the same Hamiltonian does not. That identity holds under any
  relabelling of the two spins, swapped ones included.
- **Index n is the .m's spin n+1.** Each index gives the traces ridme.m gives for its spin on
  the same problem, which is what tells the two labels apart.

Coverage: the ``probe_spin`` clause and one run of the sequence on a two-proton system.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from _device_standin import device_step, install_device_backend, to_host
from spintropy import basis, create, operator, ridme, state
from spintropy.experiments.esr_dipolar.ridme import _grumble

DIM = 4


def _parameters(**overrides) -> dict:
    """Valid sequence parameters for a four-dimensional problem."""
    parameters = {
        'rho0': np.ones(DIM),
        'probe_spin': 0,
        'stepsize': 1e-9,
        'nsteps': [2, 3],
        'tmix': 1e-6,
    }
    parameters.update(overrides)
    return parameters


def _check(parameters: dict) -> None:
    """Call the grumbler on three zero matrices of the right size."""
    matrix = sps.csc_matrix((DIM, DIM))
    _grumble(parameters, matrix, matrix, matrix)


@pytest.mark.parametrize(
    'probe_spin',
    [
        pytest.param(0, id='int-zero'),
        pytest.param(1, id='int-one'),
        pytest.param(np.int64(0), id='numpy-int-zero'),
        pytest.param(0.0, id='float-zero'),
        pytest.param(np.array(0), id='zero-d-array'),
    ],
)
def test_the_first_spin_and_the_others_are_accepted(probe_spin):
    _check(_parameters(probe_spin=probe_spin))


@pytest.mark.parametrize(
    'probe_spin',
    [
        pytest.param(-1, id='negative'),
        pytest.param(0.5, id='fraction'),
        pytest.param(1j, id='complex'),
        pytest.param([0, 1], id='vector'),
        pytest.param('a', id='character'),
    ],
)
def test_what_is_not_a_non_negative_whole_real_scalar_is_refused(probe_spin):
    with pytest.raises(ValueError, match='probe_spin'):
        _check(_parameters(probe_spin=probe_spin))


def _two_protons() -> dict:
    """Two protons with no interactions of their own, in the spherical tensor basis."""
    sys = {'magnet': 14.1, 'isotopes': ['1H', '1H'], 'output': 'hush'}
    inter = {'zeeman': {'scalar': [0.0, 0.0]}, 'coupling': {'scalar': [[0.0, 0.0], [0.0, 0.0]]}}
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}
    return basis(create(sys, inter), bas)


def _liouvillian(spin_system: dict, offsets: tuple) -> sps.spmatrix:
    """Two offsets and a coupling, built from the operators of each spin by its own number."""
    lz = [operator(spin_system, ['Lz'], [n]) for n in (0, 1)]
    lzlz = operator(spin_system, ['Lz', 'Lz'], [0, 1])
    return 2 * np.pi * (offsets[0] * lz[0] + offsets[1] * lz[1] + 15.0 * lzlz)


def _answer(spin_system: dict, offsets: tuple, probe_spin: int) -> dict:
    """Run ridme with relaxation and kinetics absent."""
    H = _liouvillian(spin_system, offsets)
    zero = sps.csc_matrix(H.shape, dtype=complex)
    parameters = {
        'rho0': state(spin_system, 'Lz', '1H'),
        'probe_spin': probe_spin,
        'stepsize': 1e-4,
        'nsteps': [3, 4],
        'tmix': 1e-3,
    }
    return ridme(spin_system, parameters, H, zero, zero)


def _flatten(answer: dict) -> np.ndarray:
    """Every real and imaginary trace of the four phase-cycle terms, as one vector."""
    traces = [np.ravel(answer[key][part]) for key in sorted(answer) for part in ('real', 'imag')]
    return np.concatenate(traces)


def test_the_probe_index_picks_the_spin_it_names():
    spin_system = _two_protons()

    # The same physics with the two offsets exchanged and the probe index exchanged with them
    first = _flatten(_answer(spin_system, (300.0, -120.0), 0))
    exchanged = _flatten(_answer(spin_system, (-120.0, 300.0), 1))
    other = _flatten(_answer(spin_system, (300.0, -120.0), 1))

    # The traces carry signal, agree to rounding when the same spin is probed, and differ when it is not
    scale = np.max(np.abs(first))
    assert np.isfinite(scale) and scale > 0
    np.testing.assert_allclose(first, exchanged, rtol=0, atol=1e-10 * scale)
    assert np.max(np.abs(first - other)) > 1e-3 * scale


# ridme.m on this problem, MATLAB R2025b: the traces of parameters.probe_spin=1 and of parameters.probe_spin=2
# fmt: off
MATLAB_TRACES = {
    0: {
        'pxpxpx': {
            'real': [0.401013654851112, 0.453279368644237, 0.487894885387892, 0.5,
                     0.487894885387892, 0.453279368644237, 0.401013654851112, 0.338434261960082],
            'imag': [0.156185306451572, 0.118136404308856, 0.0635225524065731, 0.0,
                     -0.063522552406573, -0.118136404308856, -0.156185306451572, -0.172341404276506],
        },
        'pypypx': {
            'real': [0.253323318585057, 0.201057604791932, 0.166442088048277, 0.154336973436169,
                     0.166442088048278, 0.201057604791932, 0.253323318585057, 0.315902711476087],
            'imag': [-0.156185306451572, -0.118136404308856, -0.0635225524065729, 0.0,
                     0.0635225524065732, 0.118136404308856, 0.156185306451572, 0.172341404276506],
        },
    },
    1: {
        'pxpxpx': {
            'real': [0.456483370311845, 0.480471533535855, 0.495089545020575, 0.5,
                     0.495089545020574, 0.480471533535855, 0.456483370311845, 0.423678607719059],
            'imag': [-0.188570964692575, -0.128165909607296, -0.0648254418494741, 0.0,
                     0.064825441849474, 0.128165909607296, 0.188570964692575, 0.244658424790376],
        },
        'pypypx': {
            'real': [-0.320563060859915, -0.344551224083926, -0.359169235568644, -0.36407969054807,
                     -0.359169235568644, -0.344551224083925, -0.320563060859915, -0.287758298267129],
            'imag': [0.188570964692575, 0.128165909607296, 0.064825441849474, 0.0,
                     -0.0648254418494741, -0.128165909607296, -0.188570964692575, -0.244658424790376],
        },
    },
}
# fmt: on


@pytest.mark.parametrize('probe_spin', [0, 1])
def test_each_probe_index_gives_the_traces_matlab_gives_for_that_spin(probe_spin):
    """Index n here is ridme.m's spin n+1: the two spins differ, so a swapped label would show."""
    answer = _answer(_two_protons(), (300.0, -120.0), probe_spin)
    for key, parts in MATLAB_TRACES[probe_spin].items():
        for part, trace in parts.items():
            np.testing.assert_allclose(np.ravel(answer[key][part]), trace, rtol=0, atol=1e-11)


class TestTheRefocusAnswer:
    """Each of the four phase-cycle terms stores `evolution()`'s refocus answer into its stack by a slice store.
    `ridme.m` takes the answer as it comes; ridme() densifies a sparse one, which NumPy's slice store refuses, and
    under 'gpu' uploads it, since `step()` left the stack on the device and CuPy refuses a host array there."""

    def test_a_sparse_refocus_answer_gives_the_dense_answers_traces(self, monkeypatch):
        import spintropy.experiments.esr_dipolar.ridme as ridme_module

        dense = _flatten(_answer(_two_protons(), (300.0, -120.0), 0))
        host_evolution = ridme_module.evolution

        def sparse_refocus(spin_system, L, coil, rho, time_step, nsteps, output, *args):
            answer = host_evolution(spin_system, L, coil, rho, time_step, nsteps, output, *args)
            return sps.csc_matrix(answer) if output == 'refocus' else answer

        monkeypatch.setattr(ridme_module, 'evolution', sparse_refocus)
        assert np.array_equal(_flatten(_answer(_two_protons(), (300.0, -120.0), 0)), dense)

    def test_the_device_traces_are_the_host_traces(self, monkeypatch):
        import spintropy.experiments.esr_dipolar.ridme as ridme_module

        host = _flatten(_answer(_two_protons(), (300.0, -120.0), 0))
        install_device_backend(monkeypatch)
        monkeypatch.setattr(ridme_module, 'step', device_step(ridme_module.step))
        answer = _answer(_two_protons(), (300.0, -120.0), 0)
        device = np.concatenate(
            [np.ravel(to_host(answer[key][part])) for key in sorted(answer) for part in ('real', 'imag')]
        )
        assert np.array_equal(device, host)
