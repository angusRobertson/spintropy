"""Contract tests for src/spintropy/kernel/utilities/sphten2zeeman.py.

`sphten2zeeman` returns the matrix that maps a spherical tensor state vector into
the Zeeman product basis. It has `prod(mults**2)` rows -- one per Zeeman product
state -- and one column per basis state. Those two numbers are equal only when the
basis is complete, and a truncated basis is the normal case: that is what the
sphten-liouv formalism is for.

The shape contract is asserted here directly: a six-spin chain under IK-2 has a
correct result of shape (4096, 208), and a square-matrix assertion would refuse
it.

`_grumble` is the input check MATLAB actually has, and it is unconditional;
`test_a_zeeman_basis_is_refused` is the guard.

The tests run a four-spin chain rather than six: 112 states out of 256
truncates just as conclusively and costs 6 s instead of 65.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import basis, create, sphten2zeeman

N_SPINS = 4


@pytest.fixture(scope='module')
def chain():
    """A four-spin scalar-coupled chain: 256 Zeeman states, 112 under IK-2."""
    couplings = np.zeros((N_SPINS, N_SPINS))
    for n in range(N_SPINS - 1):
        couplings[n][n + 1] = 7.0
    return create(
        {'magnet': 14.1, 'isotopes': ['1H'] * N_SPINS},
        {'zeeman': {'scalar': [float(n) for n in range(N_SPINS)]}, 'coupling': {'scalar': couplings.tolist()}},
    )


def test_a_truncated_basis_gives_a_rectangular_projector(chain):
    """A correct result is rectangular, so an assertion that P is square would refuse it."""
    truncated = basis(
        chain,
        {'formalism': 'sphten-liouv', 'approximation': 'IK-2', 'connectivity': 'scalar_couplings', 'prox_level': 1},
    )
    n_basis = truncated['bas']['basis'].shape[0]
    assert n_basis < 4**N_SPINS, 'IK-2 did not truncate; the test proves nothing'
    projector = sphten2zeeman(truncated)
    assert projector.shape == (4**N_SPINS, n_basis)


def test_a_complete_basis_gives_a_square_projector(chain):
    """Square is the special case, not the contract."""
    complete = basis(chain, {'formalism': 'sphten-liouv', 'approximation': 'none'})
    assert complete['bas']['basis'].shape[0] == 4**N_SPINS
    assert sphten2zeeman(complete).shape == (4**N_SPINS, 4**N_SPINS)


def test_the_projector_is_sparse(chain):
    """A dense Zeeman-space array is quadratic in the state count; this must not be."""
    complete = basis(chain, {'formalism': 'sphten-liouv', 'approximation': 'none'})
    assert sps.issparse(sphten2zeeman(complete))


def test_a_zeeman_basis_is_refused(chain):
    """The input check MATLAB has, run on every call.

    sphten2zeeman.m's grumble rejects anything but sphten-liouv. Without it this
    call would return a (16, 4) matrix built from a basis the function cannot
    interpret -- no error, no warning, a wrong answer of the right type.
    """
    zeeman = basis(chain, {'formalism': 'zeeman-hilb', 'approximation': 'none'})
    with pytest.raises(ValueError, match='only available for sphten-liouv'):
        sphten2zeeman(zeeman)


def test_the_row_count_is_the_zeeman_dimension_not_the_basis_size():
    """Mixed multiplicities: prod(mults**2) is not a power of four."""
    system = create(
        {'magnet': 14.1, 'isotopes': ['1H', '14N']},
        {'zeeman': {'scalar': [1.0, 2.0]}, 'coupling': {'scalar': [[0.0, 5.0], [0.0, 0.0]]}},
    )
    complete = basis(system, {'formalism': 'sphten-liouv', 'approximation': 'none'})
    mults = np.asarray(complete['comp']['mults'])
    assert sphten2zeeman(complete).shape[0] == int(np.prod(mults**2)) == 36
