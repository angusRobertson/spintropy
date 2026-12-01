"""Tests for src/spintropy/experiments/nmr_liquids/clip_hsqc.py: the detection of the forward and backward stacks.

Under 'gpu', `step()` returns device arrays, as `step.m` returns gpuArrays, while `evolution()` gathers at entry and
`coherence()` keeps a state where it is. So the two coil stacks reach the detection on the device, after their last
pulses, and the four state stacks reach it on the host, after their refocusing. MATLAB computes the four products on
the GPU, moving the host operands there; clip_hsqc.py moves the four state stacks to the device, computes the products
there, and gathers the two fids as the answer leaves.

The system is rdc_twospin's C-H pair in a liquid crystal, at 8 x 8 points through `liquid()`, as the example calls
it. The device run is compared with the host run: the stand-in computes in NumPy, so both fids must be equal exactly.
"""

from __future__ import annotations

import numpy as np
import pytest

import spintropy.experiments.nmr_liquids.clip_hsqc as clip_module
from _device_standin import DeviceArray, device_step, install_device_backend
from spintropy import basis, clip_hsqc, create, liquid
from spintropy.kernel.backend import to_cpu as backend_to_cpu


@pytest.fixture(scope='module')
def problem():
    """rdc_twospin's spin system and parameters, at 8 x 8 points."""
    sys = {'magnet': 5.9, 'isotopes': ['1H', '13C'], 'output': 'hush'}
    inter = {
        'zeeman': {'scalar': [5.0, 65.0]},
        'coupling': {'scalar': [[None, 140], [None, None]]},
        'coordinates': [[0.0, 0.0, 0.0], [0.6, 0.7, 0.8]],
        'order_matrix': [np.diag([1e-3, 2e-3, -3e-3])],
    }
    spin_system = basis(create(sys, inter), {'formalism': 'sphten-liouv', 'approximation': 'none'})
    parameters = {
        'sweep': [3000, 1000],
        'offset': [4250, 1200],
        'npoints': [8, 8],
        'spins': ['13C', '1H'],
        'needs': ['rdc'],
        'J': 140,
    }
    return spin_system, parameters


def _fid(problem):
    """The two fids of one CLIP-HSQC run."""
    spin_system, parameters = problem
    return liquid(spin_system, clip_hsqc, dict(parameters), 'nmr')


def test_the_fids_have_the_shape_of_the_grid_and_carry_signal(problem):
    fid = _fid(problem)
    for key in ('pos', 'neg'):
        assert fid[key].shape == (8, 8)
        assert np.max(np.abs(fid[key])) > 0


class TestADeviceRun:
    def test_the_device_fids_are_the_host_fids_and_the_products_run_on_the_device(self, problem, monkeypatch):
        host = _fid(problem)
        install_device_backend(monkeypatch)
        monkeypatch.setattr(clip_module, 'step', device_step(clip_module.step))
        gathered = []
        host_to_cpu = backend_to_cpu

        def recording_to_cpu(value):
            gathered.append(value)
            return host_to_cpu(value)

        monkeypatch.setattr(clip_module, 'to_cpu', recording_to_cpu, raising=False)
        device = _fid(problem)
        for key in ('pos', 'neg'):
            assert type(device[key]) is np.ndarray
            assert np.array_equal(device[key], host[key])
        assert len(gathered) == 2 and all(isinstance(value, DeviceArray) for value in gathered)
