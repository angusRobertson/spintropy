"""Tests for experiments/cp_contact_hard.py: a single time slice given as a plain number.

MATLAB's scalar is a 1x1 row, so `cp_contact_hard.m` takes `time_steps=1e-5`:
its `isrow` is true, its `numel` is one, and the loop over the slices runs once.
cp_contact_hard must take that scalar too. The reference numbers below come from
running the `.m` on this same two-spin system under MATLAB R2025b.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from _device_standin import DeviceArray, device_step, install_device_backend
from spintropy import assume, basis, create, hamiltonian, operator, state
from spintropy.kernel.backend import to_cpu as backend_to_cpu
from spintropy.experiments.cp_contact_hard import cp_contact_hard

# What the .m returns for time_steps=1e-5 on the system below
MATLAB_CURVE = np.array([0.0, 1.1549982873254607e-06 + 9.6611464588822183e-09j])


@pytest.fixture(scope='module')
def problem():
    """A proton and a carbon under a two-channel spin-lock, with no relaxation or kinetics."""

    # Two coupled spins in the rotating frame
    sys_data = {'isotopes': ['1H', '13C'], 'magnet': 14.1, 'output': 'hush'}
    inter = {'zeeman': {'scalar': [1.0, 2.0]}, 'coupling': {'scalar': [[None, 140.0], [None, None]]}}
    spin_system = basis(create(sys_data, inter), {'formalism': 'sphten-liouv', 'approximation': 'none'})
    H, _ = hamiltonian(assume(spin_system, 'nmr'))
    zero = sps.csc_matrix(H.shape, dtype=complex)

    # One slice of spin-lock on each channel, and the excitation on the protons
    parameters = {
        'rho0': state(spin_system, 'Lz', '1H'),
        'coil': state(spin_system, 'L+', '13C'),
        'exc_opers': [operator(spin_system, 'Ly', '1H')],
        'irr_opers': [operator(spin_system, 'Lx', '1H'), operator(spin_system, 'Lx', '13C')],
        'irr_powers': np.array([[5e4], [4e4]]),
        'spc_dim': 1,
    }
    return spin_system, parameters, H, zero, zero


def _curve(problem, time_steps, **changes):
    """The contact curve for these time slices."""
    spin_system, parameters, H, R, K = problem
    return cp_contact_hard(spin_system, dict(parameters, time_steps=time_steps, **changes), H, R, K)


class TestASingleSlice:
    @pytest.mark.parametrize('spelling', [1e-5, np.float64(1e-5), np.asarray(1e-5)], ids=['float', 'numpy', '0-d'])
    def test_a_scalar_gives_what_the_m_gives(self, problem, spelling):
        curve = _curve(problem, spelling)
        assert curve.shape == (2,)
        np.testing.assert_allclose(curve, MATLAB_CURVE, rtol=1e-12, atol=1e-18)

    def test_a_scalar_equals_the_one_element_array_exactly(self, problem):
        assert np.array_equal(_curve(problem, 1e-5), _curve(problem, np.array([1e-5])))


class TestWhatWorkedBefore:
    def test_several_slices_keep_their_shape_and_their_first_point(self, problem):
        """Two slices give three points, and the first slice is the one-slice answer."""
        curve = _curve(problem, np.array([1e-5, 2e-5]), irr_powers=np.array([[5e4, 5e4], [4e4, 4e4]]))
        assert curve.shape == (3,)
        assert np.array_equal(curve[:2], _curve(problem, 1e-5))

    def test_a_list_of_slices_is_the_array(self, problem):
        powers = np.array([[5e4, 5e4], [4e4, 4e4]])
        by_list = _curve(problem, [1e-5, 2e-5], irr_powers=powers)
        assert np.array_equal(by_list, _curve(problem, np.array([1e-5, 2e-5]), irr_powers=powers))


class TestTheGrumbleDidNotMove:
    def test_a_scalar_against_two_columns_of_powers_is_refused(self, problem):
        with pytest.raises(ValueError, match='number of columns'):
            _curve(problem, 1e-5, irr_powers=np.array([[5e4, 5e4], [4e4, 4e4]]))

    def test_a_negative_scalar_is_refused(self, problem):
        with pytest.raises(ValueError, match='row vector of positive real numbers'):
            _curve(problem, -1e-5)

    def test_a_matrix_of_slices_is_refused(self, problem):
        with pytest.raises(ValueError, match='row vector of positive real numbers'):
            _curve(problem, np.array([[1e-5], [2e-5]]))


class TestADeviceState:
    """Under 'gpu', `step()` returns device arrays, so both detections meet a device state. cp_contact_hard moves the
    coil to the device once and gathers only the n_coils numbers of each detection. The stand-in computes in NumPy, so
    the curve must equal the host curve exactly."""

    def test_the_device_curve_is_the_host_curve_and_only_observables_are_gathered(self, problem, monkeypatch):
        import spintropy.experiments.cp_contact_hard as cp_module

        powers = np.array([[5e4, 5e4], [4e4, 4e4]])
        host_curve = _curve(problem, np.array([1e-5, 2e-5]), irr_powers=powers)
        install_device_backend(monkeypatch)
        monkeypatch.setattr(cp_module, 'step', device_step(cp_module.step))
        gathered = []
        host_to_cpu = backend_to_cpu

        def recording_to_cpu(value):
            gathered.append(value)
            return host_to_cpu(value)

        monkeypatch.setattr(cp_module, 'to_cpu', recording_to_cpu, raising=False)
        device_curve = _curve(problem, np.array([1e-5, 2e-5]), irr_powers=powers)
        assert type(device_curve) is np.ndarray
        assert np.array_equal(device_curve, host_curve)
        assert len(gathered) == 3
        assert all(isinstance(value, DeviceArray) and value.size == 1 for value in gathered)
