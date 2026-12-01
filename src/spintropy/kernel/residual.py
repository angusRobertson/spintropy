"""
Sets up interaction tensors under partial ordering in a liquid
crystal with the user-supplied order matrix. All adjustable
parameters are set during the call to create() function. Syntax:

    spin_system = residual(spin_system)

Parameters:

    spin_system  -  the output of create() containing spin system
                    and interaction information, which must include
                    the order matrix

Outputs:

    spin_system  -  the same object with anisotropic parts of all
                    interaction tensors replaced with their partial
                    order residuals.

Note: this function is only applicable to weak residual order
      in high-field NMR spectroscopy.

Note: the function overwrites the interaction tensors supplied
      by the user. Relaxation superoperator, if required, must
      be computed before this function is called.

Note: this function is invoked automatically by liquid() context
      when parameters['needs'] list contains 'rdc'.

Translated from residual.m

MATLAB implementation author(s):

    ledwards@cbs.mpg.de
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=residual.m

"""

from __future__ import annotations

import numpy as np

from spintropy import report


def residual(spin_system: dict) -> dict:
    """Sets up interaction tensors under partial ordering in a liquid
    crystal with the user-supplied order matrix."""

    # Check consistency
    _grumble(spin_system)

    # Localise the tensor containers before writing into them
    spin_system = dict(spin_system)
    spin_system['inter'] = dict(spin_system['inter'])
    spin_system['inter']['zeeman'] = dict(spin_system['inter']['zeeman'])
    spin_system['inter']['zeeman']['matrix'] = list(spin_system['inter']['zeeman']['matrix'])
    spin_system['inter']['coupling'] = dict(spin_system['inter']['coupling'])
    spin_system['inter']['coupling']['matrix'] = [list(row) for row in spin_system['inter']['coupling']['matrix']]

    # Loop over chemical subsystems
    for s in range(len(spin_system['chem']['parts'])):
        # Process Zeeman interactions
        for n in spin_system['chem']['parts'][s]:
            # Process non-empty interaction tensors
            if spin_system['inter']['zeeman']['matrix'][n] is not None:
                # Obtain isotropic part
                iso = np.eye(3) * np.trace(spin_system['inter']['zeeman']['matrix'][n]) / 3

                # Calculate residual order
                extra_zz = np.trace(
                    spin_system['inter']['order_matrix'][s] @ (spin_system['inter']['zeeman']['matrix'][n] - iso)
                )

                # Update Zeeman tensor
                spin_system['inter']['zeeman']['matrix'][n] = iso + np.diag(
                    [-extra_zz / 3, -extra_zz / 3, 2 * extra_zz / 3]
                )

        # Process spin-spin couplings
        for n in spin_system['chem']['parts'][s]:
            for k in spin_system['chem']['parts'][s]:
                # Process non-empty interaction tensors
                if spin_system['inter']['coupling']['matrix'][n][k] is not None:
                    # Obtain isotropic part
                    iso = np.trace(spin_system['inter']['coupling']['matrix'][n][k]) * np.eye(3) / 3

                    # Calculate residual order
                    extra_zz = np.trace(
                        spin_system['inter']['order_matrix'][s]
                        @ (spin_system['inter']['coupling']['matrix'][n][k] - iso)
                    )

                    # Update coupling tensor
                    spin_system['inter']['coupling']['matrix'][n][k] = iso + np.diag(
                        [-extra_zz / 3, -extra_zz / 3, 2 * extra_zz / 3]
                    )

                # Drop the couplings that become insignificant after averaging
                if (
                    spin_system['inter']['coupling']['matrix'][n][k] is not None
                    and np.linalg.norm(spin_system['inter']['coupling']['matrix'][n][k], 2)
                    < 2 * np.pi * spin_system['tols']['inter_cutoff']
                ):
                    spin_system['inter']['coupling']['matrix'][n][k] = None

    # Report back to the user
    report(spin_system, 'interaction tensors have been replaced by their weak order residuals.')

    return spin_system


def _grumble(spin_system: dict) -> None:
    """Consistency enforcement for residual."""

    if (
        'order_matrix' not in spin_system.get('inter', {})
        or spin_system['inter']['order_matrix'] is None
        or len(spin_system['inter']['order_matrix']) == 0
    ):
        raise ValueError('order matrix information is missing from the spin_system structure.')


# If I'd observed all the rules, I'd never have got anywhere.
#
# Marilyn Monroe
