# pattern: Functional Core
"""LD-mismatch model for summary-statistics SuShiE.

An external LD panel rarely matches the GWAS sample exactly. The mismatch model treats each ancestry's
observed z scores as the in-sample signal plus isotropic noise with an ancestry-specific variance $v_a$,
$\\hat{z}_a \\sim N(R_a b_a, R_a + v_a I)$. The latent z-score layer comes from RSparsePro (Zhang et al.,
Nat Genet 2026); the fit is SuShiE's own variational scheme with an EM update of $v_a$, not RSparsePro's
fitting procedure. This module owns the argument contract, the latent-score updates and the diagnostics
returned with a fit.
"""

from collections.abc import Sequence
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp

from jax import Array

from . import log


__all__ = [
    "LD_MISMATCH_MODES",
    "LD_MISMATCH_ALIASES",
    "MISMATCH_VAR_BOUNDS",
    "MismatchResult",
    "EigenLD",
    "LatentStats",
    "resolve_mismatch_mode",
    "check_mismatch_args",
    "eigen_ld",
    "init_mismatch_var",
    "denoised_z",
    "ld_gram",
    "latent_stats",
    "em_update_mismatch_var",
]

LD_MISMATCH_MODES = ("none", "fixed", "estimate")

# accepted alternative names for the modes
LD_MISMATCH_ALIASES = {"mle": "estimate"}

# lower and upper bound for the estimated mismatch variance; the upper bound stops it absorbing real signal
MISMATCH_VAR_BOUNDS = (1e-4, 10.0)


class MismatchResult(NamedTuple):
    """Define the class for the LD-mismatch diagnostics of a summary-statistics fit.

    Attributes:
        mode: The LD-mismatch mode used for the fit (``fixed`` or ``estimate``).
        mismatch_var: The mismatch variance for each ancestry ($v_a$, length $k$).
        z_denoised: The inferred denoised z scores for each ancestry ($k \\times p$).

    """

    mode: str
    mismatch_var: Array
    z_denoised: Array


def resolve_mismatch_mode(ld_mismatch: str) -> str:
    """Return the canonical LD-mismatch mode, mapping aliases such as ``mle`` to ``estimate``.

    Args:
        ld_mismatch: The LD-mismatch mode or one of its aliases.

    Returns:
        `str`: The LD-mismatch mode, one of `LD_MISMATCH_MODES`.

    """
    mode = LD_MISMATCH_ALIASES.get(ld_mismatch, ld_mismatch)
    if mode not in LD_MISMATCH_MODES:
        raise ValueError(
            f"The LD-mismatch mode ({ld_mismatch}) is invalid. Choose one of {', '.join(LD_MISMATCH_MODES)}."
        )
    return mode


def check_mismatch_args(ld_mismatch: str, mismatch_var: Sequence[float] | None, n_pop: int) -> Array | None:
    """Validate the LD-mismatch arguments and return the mismatch variances as an array.

    The variances must be finite and positive. In ``fixed`` mode they are used as given; in ``estimate`` mode they
    are optional initial values, clipped to `MISMATCH_VAR_BOUNDS` with a warning.

    Args:
        ld_mismatch: The LD-mismatch mode, one of ``none``, ``fixed`` or ``estimate`` (``mle`` is an alias).
        mismatch_var: The mismatch variance for each ancestry, or ``None``.
        n_pop: The number of ancestries.

    Returns:
        `Array | None`: The mismatch variances ($k$), or ``None`` when none are given.

    """
    ld_mismatch = resolve_mismatch_mode(ld_mismatch)

    if mismatch_var is None:
        if ld_mismatch == "fixed":
            raise ValueError("The 'fixed' LD-mismatch mode requires the mismatch variance for each ancestry.")
        return None

    if ld_mismatch == "none":
        raise ValueError("Mismatch variances are only used when an LD-mismatch mode ('fixed' or 'estimate') is set.")

    if len(mismatch_var) != n_pop:
        raise ValueError(
            f"Number of specified mismatch variances ({len(mismatch_var)}) does not match ancestry number ({n_pop})."
        )

    mismatch_var_array = jnp.array([float(v) for v in mismatch_var])
    if not bool(jnp.all(jnp.isfinite(mismatch_var_array) & (mismatch_var_array > 0))):
        raise ValueError(f"The mismatch variances ({list(mismatch_var)}) must be finite and positive.")

    if ld_mismatch == "fixed":
        return mismatch_var_array

    lower, upper = MISMATCH_VAR_BOUNDS
    clipped = jnp.clip(mismatch_var_array, lower, upper)
    if not bool(jnp.all(clipped == mismatch_var_array)):
        log.logger.warning(
            f"The initial mismatch variances ({list(mismatch_var)}) lie outside [{lower}, {upper}]"
            + f" and are clipped to {[float(v) for v in clipped]}."
        )
    return clipped


class EigenLD(NamedTuple):
    """Define the class for the eigendecomposition of each ancestry's LD matrix.

    Attributes:
        values: The eigenvalues, with negative and numerically zero values set to zero ($k \\times p$).
        vectors: The eigenvectors as columns ($k \\times p \\times p$).
        min_value: The smallest eigenvalue before clipping ($k$).
        n_clipped: The number of negative eigenvalues clipped to zero ($k$).

    """

    values: Array
    vectors: Array
    min_value: Array
    n_clipped: Array


class LatentStats(NamedTuple):
    """Define the class for the latent-score sufficient statistics that change every iteration.

    Under $\\tilde{z} \\sim N(\\sqrt{n} R \\beta, R)$ with unit residual variance, these and the Gram
    matrix from `ld_gram` replace SuShiE's summary statistics for one effect sweep.

    Attributes:
        Xtys: $\\sqrt{n} \\tilde{z}$ for each ancestry ($k \\times p$).
        yty: $\\tilde{z}^\\top R^{+} \\tilde{z}$ for each ancestry ($k \\times 1$).

    """

    Xtys: Array
    yty: Array


@partial(jax.jit, static_argnames=("rel_tol",))
def eigen_ld(lds: Array, rel_tol: float = 1e-6) -> EigenLD:
    """Eigendecompose each ancestry's LD matrix and set its negative and numerically zero eigenvalues to zero.

    Reference panels often give LD matrices that are not positive semi-definite; clipping removes the
    directions with negative variance. Eigenvalues at or below ``rel_tol`` times the largest one are also set
    to zero, so the latent mean, the Gram matrix, the quadratic form and the EM step share one numerical rank.

    Args:
        lds: The LD matrices ($k \\times p \\times p$).
        rel_tol: Eigenvalues at or below this fraction of the largest one count as zero.

    Returns:
        `EigenLD`: The truncated eigenvalues, the eigenvectors and the clipping diagnostics.

    """
    values, vectors = jnp.linalg.eigh(lds)
    positive = values > rel_tol * jnp.max(values, axis=1, keepdims=True)
    return EigenLD(
        values=jnp.where(positive, values, 0.0),
        vectors=vectors,
        min_value=jnp.min(values, axis=1),
        n_clipped=jnp.sum(values < 0, axis=1),
    )


def init_mismatch_var(zs: Array, eig: EigenLD, default: float = 1e-2) -> Array:
    """Initial mismatch variance for each ancestry from the z-score mass outside the span of the LD.

    In directions where the LD has (numerically) zero variance, the model reduces to $w_i \\sim N(0, v)$,
    so the mean of $w_i^2$ there estimates $v$. Ancestries whose LD has no such directions start at
    ``default``. The result is clipped to `MISMATCH_VAR_BOUNDS`.

    Args:
        zs: The z scores ($k \\times p$).
        eig: The eigendecomposition of the LD matrices.
        default: The initial value for ancestries without zero-variance directions.

    Returns:
        `Array`: The initial mismatch variance for each ancestry ($k$).

    """
    w = jnp.einsum("kpi,kp->ki", eig.vectors, zs)
    null = eig.values == 0
    n_null = jnp.sum(null, axis=1)
    null_mean = jnp.sum(jnp.where(null, w**2, 0.0), axis=1) / jnp.maximum(n_null, 1)
    return jnp.clip(jnp.where(n_null > 0, null_mean, default), *MISMATCH_VAR_BOUNDS)


@jax.jit
def denoised_z(zs: Array, ns: Array, eig: EigenLD, mismatch_var: Array, post_mean: Array) -> Array:
    """Posterior mean of the latent in-sample z scores given the observed z scores and the fitted effects.

    With the z-scale effects $b = \\sqrt{n} E[\\beta]$, this is
    $\\tilde{z} = R b + R (R + vI)^{-1} (\\hat{z} - R b)$, computed in the eigenbasis as
    $\\lambda_i / (\\lambda_i + v) \\, w_i + \\lambda_i v / (\\lambda_i + v) \\, (U^\\top b)_i$.

    Args:
        zs: The z scores ($k \\times p$).
        ns: The sample size for each ancestry ($k \\times 1$).
        eig: The eigendecomposition of the LD matrices.
        mismatch_var: The mismatch variance for each ancestry ($k$).
        post_mean: The alpha-weighted posterior effect means ($L \\times p \\times k$).

    Returns:
        `Array`: The denoised z scores ($k \\times p$).

    """
    w = jnp.einsum("kpi,kp->ki", eig.vectors, zs)
    effect_proj = jnp.einsum("kpi,kp->ki", eig.vectors, jnp.sqrt(ns) * jnp.sum(post_mean, axis=0).T)
    var = mismatch_var[:, jnp.newaxis]
    denom = eig.values + var
    return jnp.einsum("kpi,ki->kp", eig.vectors, eig.values / denom * w + eig.values * var / denom * effect_proj)


@jax.jit
def ld_gram(ns: Array, eig: EigenLD) -> Array:
    """The Gram matrix $n R_{+}$ of the latent-score regression, from the truncated eigendecomposition.

    It depends on neither the latent z scores nor the mismatch variance, so a fit builds it once.

    Args:
        ns: The sample size for each ancestry ($k \\times 1$).
        eig: The eigendecomposition of the LD matrices.

    Returns:
        `Array`: $n R_{+}$ for each ancestry ($k \\times p \\times p$).

    """
    return ns[:, :, jnp.newaxis] * jnp.einsum("kpi,ki,kqi->kpq", eig.vectors, eig.values, eig.vectors)


@jax.jit
def latent_stats(z_latent: Array, ns: Array, eig: EigenLD) -> LatentStats:
    """Compute the latent-score sufficient statistics for one SuShiE effect sweep.

    The latent z scores lie in the span of the LD, so the pseudo-inverse of the truncated LD gives
    $y^\\top y$ and $X^\\top y$ reduces to $\\sqrt{n} \\tilde{z}$.

    Args:
        z_latent: The latent (denoised) z scores ($k \\times p$).
        ns: The sample size for each ancestry ($k \\times 1$).
        eig: The eigendecomposition of the LD matrices.

    Returns:
        `LatentStats`: The sufficient statistics for each ancestry.

    """
    w = jnp.einsum("kpi,kp->ki", eig.vectors, z_latent)
    positive = eig.values > 0
    yty = jnp.sum(jnp.where(positive, w**2 / jnp.where(positive, eig.values, 1.0), 0.0), axis=1, keepdims=True)
    return LatentStats(Xtys=jnp.sqrt(ns) * z_latent, yty=yty)


@jax.jit
def em_update_mismatch_var(zs: Array, z_latent: Array, eig: EigenLD, mismatch_var: Array) -> Array:
    """EM update of each ancestry's mismatch variance from the latent z-score posterior.

    With $q(z) = N(\\tilde{z}, S)$ and $S = R (I + R / v)^{-1}$, the M-step is
    $v \\leftarrow (\\lVert \\hat{z} - \\tilde{z} \\rVert^2 + \\operatorname{tr} S) / p$,
    where $\\operatorname{tr} S = \\sum_i \\lambda_i v / (\\lambda_i + v)$. The result is clipped to
    `MISMATCH_VAR_BOUNDS`.

    Args:
        zs: The observed z scores ($k \\times p$).
        z_latent: The posterior mean of the latent z scores ($k \\times p$).
        eig: The eigendecomposition of the LD matrices.
        mismatch_var: The current mismatch variance for each ancestry ($k$).

    Returns:
        `Array`: The updated mismatch variance for each ancestry ($k$).

    """
    var = mismatch_var[:, jnp.newaxis]
    trace = jnp.sum(eig.values * var / (eig.values + var), axis=1)
    updated = (jnp.sum((zs - z_latent) ** 2, axis=1) + trace) / zs.shape[1]
    return jnp.clip(updated, *MISMATCH_VAR_BOUNDS)
