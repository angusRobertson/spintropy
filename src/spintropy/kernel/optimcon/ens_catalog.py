"""
Ensemble case catalog for optimal control problems. Enumerates the
Cartesian product of the state-target pairs, the drift generators,
the control power levels, the resonance offsets, the phase cycle
lines, and the distortion functions; then applies the ensemble
correlation filters and the ensemble budget. Each row of the cata-
log is one ensemble case to be simulated at each evaluation of the
control sequence fidelity.

Syntax:

             catalog, ens_sizes = ens_catalog(control)

Parameters:

   control    - control data structure produced by optimcon()

Outputs:

   catalog    - [n_cases x 6] array of ensemble indices; the col-
                umns index the state-target pair, the drift gene-
                rator, the power level, the offset combination,
                the phase cycle line, and the distortion function

   ens_sizes  - [1 x 6] array of the ensemble dimension sizes the
                catalog was built from, in the same column order

Translated from ens_catalog.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ens_catalog.m

"""

from __future__ import annotations

from typing import Any

import numpy as np


def ens_catalog(control: dict) -> tuple[np.ndarray, np.ndarray]:
    """Enumerate the ensemble cases of an optimal control problem.

    Parameters
    ----------
    control : dict
        Control data structure produced by `optimcon()`; the fields read
        are `rho_init`, `ndrifts`, `pwr_levels`, `offsets`, `phase_cycle`,
        `distortion`, `ens_corrs` and `budget`.

    Returns
    -------
    catalog : np.ndarray
        `[n_cases x 6]` int64 array of ONE-BASED ensemble indices, in the
        column order state pair, drift, power level, offset combination,
        phase cycle line, distortion function.
    ens_sizes : np.ndarray
        `[6]` int64 array of the ensemble dimension sizes the catalog was
        built from, in the same column order.
    """

    # Check consistency
    _grumble(control)

    # Get offset ensemble size
    off_ens_sizes = [np.size(off) for off in control['offsets']]
    if off_ens_sizes:
        n_offset_vals = int(np.prod(off_ens_sizes))
    else:
        n_offset_vals = 1

    # Extract ensemble grid dimensions
    n_state_pairs = len(control['rho_init'])
    n_ens_systems = int(control['ndrifts'])
    n_power_levls = int(np.size(control['pwr_levels']))
    n_phase_specs = int(np.shape(control['phase_cycle'])[0])
    # DIV: 27d6c25e17cb81acae6dd8
    n_distortions = _distortion_rows(control['distortion'])

    # Record the grid dimensions
    ens_sizes = np.array(
        [n_state_pairs, n_ens_systems, n_power_levls, n_offset_vals, n_phase_specs, n_distortions], dtype=np.int64
    )

    # Create a catalog of the ensemble
    catalog = np.arange(1, n_state_pairs + 1, dtype=np.int64).reshape(-1, 1)
    for n_dim in (n_ens_systems, n_power_levls, n_offset_vals, n_phase_specs, n_distortions):
        catalog = np.column_stack(
            [
                np.kron(np.ones((n_dim, 1), dtype=np.int64), catalog),
                np.kron(
                    np.arange(1, n_dim + 1, dtype=np.int64).reshape(-1, 1),
                    np.ones((catalog.shape[0], 1), dtype=np.int64),
                ),
            ]
        )

    # Ensemble correlation: own state pair for each member
    if 'rho_ens' in control['ens_corrs']:
        catalog = catalog[:, 1:]
        # KEEP: 67608ee850f434b4566897
        _, first_seen = np.unique(catalog, axis=0, return_index=True)
        catalog = catalog[np.sort(first_seen)]
        catalog = np.column_stack([np.arange(1, catalog.shape[0] + 1, dtype=np.int64), catalog])

    # Ensemble correlation: own state pair for each drift
    if 'rho_drift' in control['ens_corrs']:
        catalog = catalog[catalog[:, 0] == catalog[:, 1]]

    # Ensemble correlation: own control power for each drift
    if 'power_drift' in control['ens_corrs']:
        catalog = catalog[catalog[:, 2] == catalog[:, 1]]

    # Count the full ensemble size
    n_cases = catalog.shape[0]

    # Convert fractional budget into sample count
    ens_budget = control['budget']
    # DIV: 69167937b7a47595023177
    if np.isfinite(ens_budget) and ens_budget <= 1:
        n_draw = n_cases * ens_budget
        ens_budget = int(np.ceil(n_draw) if n_draw % 1 == 0.5 else np.round(n_draw))
        ens_budget = max(1, ens_budget)

    # Apply ensemble budget
    # DIV: 409bf241bbc9c545489be4
    if ens_budget < n_cases:
        # Draw a random subset of the ensemble from a reproducible stream
        rng = np.random.default_rng(5318008)
        catalog = catalog[rng.permutation(n_cases)[: int(ens_budget)], :]

    return catalog, ens_sizes


def _distortion_rows(distortion: Any) -> int:
    """Number of distortion chains in `control['distortion']`, for either shape `optimcon()` stores."""

    # A list of lists is an ensemble of chains, one row each
    if isinstance(distortion, list):
        if not distortion:
            return 0
        if isinstance(distortion[0], list):
            return len(distortion)
        return 1

    # Anything else is counted along its first dimension
    return int(np.shape(distortion)[0])


def _grumble(control: dict) -> None:
    """Consistency enforcement."""

    # A control structure is the only acceptable argument
    if not isinstance(control, dict):
        raise ValueError('control must be a data structure produced by optimcon.m')

    # Every field the catalog is built from must be present
    required = ('rho_init', 'ndrifts', 'pwr_levels', 'offsets', 'phase_cycle', 'distortion', 'ens_corrs', 'budget')
    if not all(name in control for name in required):
        raise ValueError('control must be a data structure produced by optimcon.m')
