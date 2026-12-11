# pattern: Functional Core
"""LD-mismatch model for summary-statistics SuShiE.

An external LD panel rarely matches the GWAS sample exactly. The mismatch model treats each ancestry's
observed z scores as the in-sample signal plus isotropic noise with an ancestry-specific variance $v_a$,
$\\hat{z}_a \\sim N(R_a b_a, R_a + v_a I)$, following the latent z-score layer of RSparsePro
(Zhang et al., Nat Genet 2026). This module owns the argument contract and the diagnostics returned with
a fit.
"""

from collections.abc import Sequence
from typing import NamedTuple

import jax.numpy as jnp

from jax import Array


__all__ = [
    "LD_MISMATCH_MODES",
    "MismatchResult",
    "check_mismatch_args",
]

LD_MISMATCH_MODES = ("none", "fixed", "mle")


class MismatchResult(NamedTuple):
    """Define the class for the LD-mismatch diagnostics of a summary-statistics fit.

    Attributes:
        mode: The LD-mismatch mode used for the fit (``fixed`` or ``mle``).
        mismatch_var: The mismatch variance for each ancestry ($v_a$, length $k$).
        z_denoised: The inferred denoised z scores for each ancestry ($k \\times p$).

    """

    mode: str
    mismatch_var: Array
    z_denoised: Array


def check_mismatch_args(ld_mismatch: str, mismatch_var: Sequence[float] | None, n_pop: int) -> Array | None:
    """Validate the LD-mismatch arguments and return the mismatch variances as an array.

    In ``fixed`` mode the variances are used as given; in ``mle`` mode they are optional initial values.

    Args:
        ld_mismatch: The LD-mismatch mode, one of ``none``, ``fixed`` or ``mle``.
        mismatch_var: The mismatch variance for each ancestry, or ``None``.
        n_pop: The number of ancestries.

    Returns:
        `Array | None`: The mismatch variances ($k$), or ``None`` when none are given.

    """
    if ld_mismatch not in LD_MISMATCH_MODES:
        raise ValueError(
            f"The LD-mismatch mode ({ld_mismatch}) is invalid. Choose one of {', '.join(LD_MISMATCH_MODES)}."
        )

    if mismatch_var is None:
        if ld_mismatch == "fixed":
            raise ValueError("The 'fixed' LD-mismatch mode requires the mismatch variance for each ancestry.")
        return None

    if ld_mismatch == "none":
        raise ValueError("Mismatch variances are only used when an LD-mismatch mode ('fixed' or 'mle') is set.")

    if len(mismatch_var) != n_pop:
        raise ValueError(
            f"Number of specified mismatch variances ({len(mismatch_var)}) does not match ancestry number ({n_pop})."
        )

    mismatch_var_array = jnp.array([float(v) for v in mismatch_var])
    if jnp.any(mismatch_var_array <= 0):
        raise ValueError(f"The mismatch variances ({list(mismatch_var)}) must be positive.")

    return mismatch_var_array
