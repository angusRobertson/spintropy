"""Tests for examples/singlet_states/decoherence_bicyclopropylidene.py: the order of the printed rates.

MATLAB's `eigs(R-speye(size(R)),20,'SM')` returns its values in ascending
magnitude of the eigenvalue of `R - I`, measured in R2025b on three 256 by 256
test matrices. scipy's `eigs` with `return_eigenvectors=False` returns them in
descending magnitude, so the example sorts them. `eigs` is replaced by a stand-in
that returns the descending order, and the printed rates are read.

Coverage: PARTIAL -- the order of the printed eigenvalues.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

import spintropy.examples.singlet_states.decoherence_bicyclopropylidene as module

# Twenty eigenvalues of R, in descending magnitude of the eigenvalue of R - I, as scipy returns them
DESCENDING = -0.05 * np.arange(20, 0, -1)


def test_the_rates_are_printed_in_ascending_magnitude_of_the_shifted_eigenvalue(monkeypatch, capsys):
    monkeypatch.setattr(module, 'gparse', lambda path: None)
    monkeypatch.setattr(module, 'g2spinach', lambda *args: ({}, {}))
    monkeypatch.setattr(module, 'create', lambda sys, inter: {})
    monkeypatch.setattr(module, 'basis', lambda spin_system, bas: spin_system)
    monkeypatch.setattr(module, 'relaxation', lambda spin_system: sps.eye(3, format='csr'))
    monkeypatch.setattr(module, 'eigs', lambda matrix, k, which, return_eigenvectors: DESCENDING - 1)
    monkeypatch.setattr(module, 'spinach_capture', lambda **outputs: None, raising=False)
    module.decoherence_bicyclopropylidene()
    printed = capsys.readouterr().out
    assert printed.endswith(str(((DESCENDING - 1) + 1)[::-1]) + '\n')


def test_real_eigs_on_a_known_spectrum_lists_the_values_nearest_one_first(monkeypatch):
    # eigs(R-I,20,'SM')+1 orders by the distance from one, so 0.5 comes before the unit state's 0
    known = np.concatenate([[0.5], -0.1 * np.arange(44)])
    listed = []
    monkeypatch.setattr(module, 'gparse', lambda path: None)
    monkeypatch.setattr(module, 'g2spinach', lambda *args: ({}, {}))
    monkeypatch.setattr(module, 'create', lambda sys, inter: {})
    monkeypatch.setattr(module, 'basis', lambda spin_system, bas: spin_system)
    monkeypatch.setattr(module, 'relaxation', lambda spin_system: sps.diags(known, format='csr'))
    monkeypatch.setattr(module, 'print', lambda *args: listed.append(args[0]), raising=False)
    monkeypatch.setattr(module, 'spinach_capture', lambda **outputs: None, raising=False)
    module.decoherence_bicyclopropylidene()
    np.testing.assert_allclose(np.real(listed[-1]), known[:20], atol=1e-9)
