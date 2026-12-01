"""Parity test for experiments/spin_chem/rydmr.py.

Guards two things:

1. The sparse-Liouvillian path runs to completion. It calls
   ``spla.bicg(L, S, rtol=..., atol=0, maxiter=numel(S))``, as Spinach calls
   ``bicg(L, S, tol, numel(S))``; ``rtol`` is the keyword SciPy 1.14 and later
   accept.

2. The singlet yield reproduces MATLAB Spinach ``rydmr`` on a minimal
   radical pair (2 electrons + 1 proton, Earth field, single orientation).
   Reference committed under tests/reference_data/p0_reference.json,
   generated in MATLAB by the development tooling.

Coverage: SCOPE31-PARTIAL — this pins the sparse path and the yield on one
system. It is not full coverage of src/spintropy/experiments/spin_chem/rydmr.py.
"""

from __future__ import annotations

import numpy as np

from _reference import load_reference


def _build_minimal_rp():
    """Build the minimal radical-pair system and its H, R, K superoperators.

    Mirrors the MATLAB reference generator exactly (same isotopes, g-factors,
    symmetric hyperfine, kinetics, single [0,0,0] orientation).
    """
    from spintropy import create, basis, assume, hamiltonian, relaxation, kinetics, orientation

    sys = {'magnet': 50e-6, 'isotopes': ['E', 'E', '1H'], 'disable': ['zte'], 'output': 'hush'}
    inter: dict = {'zeeman': {'scalar': [2.0023, 2.0025, 0.0]}}
    # Isotropic hyperfine (Hz), symmetric matrix (both triangles set)
    inter['coupling'] = {'scalar': [[0.0, 0.0, 0.0], [0.0, 0.0, 2.8e7], [0.0, 2.8e7, 0.0]]}
    inter['chem'] = {'rp_theory': 'haberkorn', 'rp_electrons': [1, 2], 'rp_rates': [1e6, 1e6]}
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)
    spin_system = assume(spin_system, 'labframe')

    I, Q = hamiltonian(spin_system, compute_aniso=True)
    K = kinetics(spin_system)
    ori = [0.0, 0.0, 0.0]
    H = I + orientation(Q, ori)
    H = (H + H.conj().T) / 2
    R = relaxation(spin_system, ori)
    return spin_system, H, R, K


def test_rydmr_runs_and_matches_matlab():
    """rydmr completes on the sparse path and matches the MATLAB yield."""
    import scipy.sparse as sps
    from spintropy import rydmr

    spin_system, H, R, K = _build_minimal_rp()

    # Force the sparse Liouvillian of production runs, so the BiCG branch is exercised;
    # on this 64x64 system the kernel returns a dense H, which would take np.linalg.solve
    H, R, K = sps.csr_matrix(H), sps.csr_matrix(R), sps.csr_matrix(K)

    A = rydmr(spin_system, {'tol': 1e-2}, H, R, K)

    # Physical singlet yield
    assert np.isfinite(A)
    assert 0.0 <= A <= 1.0

    # Parity with MATLAB. Both solvers over-converge (BiCG residual ~1e-8
    # << tol=1e-2), so agreement is at machine level; 1e-6 is comfortable.
    ref_yield = load_reference('p0_reference')['rydmr']['yield']
    assert abs(A - ref_yield) < 1e-6, f'A={A!r} ref={ref_yield!r}'
