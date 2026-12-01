"""Tests for examples/singlet_states/s2m_example.py: the printed longitudinal magnetisation.

The .m prints `num2str(coil'*rho)`: about five significant digits, and the
imaginary part too when it is not zero. MATLAB R2025b, measured, prints
'Longitudinal magnetisation: 0.24075+8.0008e-17i' for this example, because
`coil'*rho` carries rounding noise in its imaginary part, so the text is the
real part to five digits followed by that noise. The simulation is replaced by
stand-ins that return known values and the printed line is read.

Coverage: PARTIAL -- the printed line only.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

import spintropy.examples.singlet_states.s2m_example as module
from _device_standin import DeviceArray, install_device_backend


def _printed_line(monkeypatch, capsys, value):
    """Run the example with `coil'*rho` equal to `value`, and return what it printed."""
    monkeypatch.setattr(module, 'create', lambda sys, inter: {})
    monkeypatch.setattr(module, 'basis', lambda spin_system, bas: spin_system)
    monkeypatch.setattr(module, 'assume', lambda spin_system, label: spin_system)
    monkeypatch.setattr(module, 'hamiltonian', lambda *args: (0, 0))
    monkeypatch.setattr(module, 'operator', lambda *args: 0)
    monkeypatch.setattr(module, 'state', lambda *args: np.ones((1, 1)))
    monkeypatch.setattr(module, 'singlet', lambda *args: 0)
    monkeypatch.setattr(module, 's2m', lambda *args: np.array([[value]]))
    monkeypatch.setattr(module, 'spinach_capture', lambda **outputs: None, raising=False)
    module.s2m_example()
    return capsys.readouterr().out


def test_a_real_magnetisation_is_printed_to_five_significant_digits(monkeypatch, capsys):
    printed = _printed_line(monkeypatch, capsys, 0.24075036496309293)
    assert printed == 'Longitudinal magnetisation: 0.24075\n'


def test_a_complex_magnetisation_is_printed_with_its_imaginary_part(monkeypatch, capsys):
    printed = _printed_line(monkeypatch, capsys, 0.24075036496309266 + 8.0007769248701101e-17j)
    assert printed == 'Longitudinal magnetisation: 0.24075+8.0008e-17i\n'


def test_a_device_state_prints_the_host_line_and_captures_the_host_coil(monkeypatch, capsys):
    """Under 'gpu' the sequence returns a device state, as `s2m.m` returns a gpuArray. The example moves the coil
    to the device, computes the overlap there, and gathers the one number it prints; the capture keeps the host coil,
    and the hook gathers the device state for itself."""
    host_line = _printed_line(monkeypatch, capsys, -0.24075036496309288)
    install_device_backend(monkeypatch)
    host_coil = sps.csc_matrix(np.ones((1, 1)))
    captured = {}
    monkeypatch.setattr(module, 'state', lambda *args: host_coil)
    monkeypatch.setattr(module, 'singlet', lambda *args: 0)
    monkeypatch.setattr(module, 's2m', lambda *args: DeviceArray(np.array([[-0.24075036496309288]])))
    monkeypatch.setattr(module, 'spinach_capture', lambda **outputs: captured.update(outputs), raising=False)
    module.s2m_example()
    assert capsys.readouterr().out == host_line
    assert captured['coil'] is host_coil
    assert isinstance(captured['rho'], DeviceArray)
