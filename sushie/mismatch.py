# pattern: Functional Core
"""LD-mismatch model for summary-statistics SuShiE.

An external LD panel rarely matches the GWAS sample exactly. The mismatch model treats each ancestry's
observed z scores as the in-sample signal plus isotropic noise with an ancestry-specific variance $v_a$,
$\\hat{z}_a \\sim N(R_a b_a, R_a + v_a I)$, following the latent z-score layer of RSparsePro
(Zhang et al., Nat Genet 2026). This module owns the argument contract and the diagnostics returned with
a fit.
"""

from collections.abc import Sequence
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp

from jax import Array, lax

from . import log


__all__ = [
    "LD_MISMATCH_MODES",
    "MISMATCH_VAR_BOUNDS",
    "MismatchResult",
    "EigenLD",
    "CollapsedStats",
    "resolve_mode",
    "at_bounds",
    "check_mismatch_args",
    "eigen_ld",
    "collapsed_stats",
    "init_mismatch_var",
    "expected_residual_sq",
    "update_mismatch_var",
    "denoised_z",
]

LD_MISMATCH_MODES = ("none", "fixed", "estimate")

# earlier names accepted for the LD-mismatch modes
_MODE_ALIASES = {"mle": "estimate"}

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


def resolve_mode(ld_mismatch: str) -> str:
    """Map an accepted alias of an LD-mismatch mode (``mle`` for ``estimate``) to the mode's name.

    Args:
        ld_mismatch: The LD-mismatch mode or one of its aliases.

    Returns:
        `str`: The name of the mode; anything else is returned unchanged.

    """
    return _MODE_ALIASES.get(ld_mismatch, ld_mismatch)


def at_bounds(mismatch_var: Array, rel_tol: float = 1e-3) -> tuple[Array, Array]:
    """Flag the mismatch variances that lie at the lower or upper end of `MISMATCH_VAR_BOUNDS`.

    Args:
        mismatch_var: The mismatch variance for each ancestry ($k$).
        rel_tol: The relative distance from a bound within which a variance counts as at that bound.

    Returns:
        `tuple[Array, Array]`: Whether each variance is at the lower bound, and whether it is at the upper bound.

    """
    lower, upper = MISMATCH_VAR_BOUNDS
    return mismatch_var <= lower * (1 + rel_tol), mismatch_var >= upper * (1 - rel_tol)


def check_mismatch_args(ld_mismatch: str, mismatch_var: Sequence[float] | None, n_pop: int) -> tuple[str, Array | None]:
    """Validate the LD-mismatch arguments and return the mode and the mismatch variances as an array.

    In ``fixed`` mode the variances are used as given; in ``estimate`` mode they are optional initial values,
    clipped to `MISMATCH_VAR_BOUNDS`.

    Args:
        ld_mismatch: The LD-mismatch mode, one of ``none``, ``fixed`` or ``estimate`` (alias ``mle``).
        mismatch_var: The mismatch variance for each ancestry, or ``None``.
        n_pop: The number of ancestries.

    Returns:
        `tuple[str, Array | None]`: The name of the mode and the mismatch variances ($k$),
        or ``None`` when none are given.

    """
    ld_mismatch = resolve_mode(ld_mismatch)
    if ld_mismatch not in LD_MISMATCH_MODES:
        raise ValueError(
            f"The LD-mismatch mode ({ld_mismatch}) is invalid. Choose one of {', '.join(LD_MISMATCH_MODES)}."
        )

    if mismatch_var is None:
        if ld_mismatch == "fixed":
            raise ValueError("The 'fixed' LD-mismatch mode requires the mismatch variance for each ancestry.")
        return ld_mismatch, None

    if ld_mismatch == "none":
        raise ValueError("Mismatch variances are only used when an LD-mismatch mode ('fixed' or 'estimate') is set.")

    if len(mismatch_var) != n_pop:
        raise ValueError(
            f"Number of specified mismatch variances ({len(mismatch_var)}) does not match ancestry number ({n_pop})."
        )

    mismatch_var_array = jnp.array([float(v) for v in mismatch_var])
    if not bool(jnp.all(jnp.isfinite(mismatch_var_array) & (mismatch_var_array > 0))):
        raise ValueError(f"The mismatch variances ({list(mismatch_var)}) must be positive and finite.")

    lower, upper = MISMATCH_VAR_BOUNDS
    if ld_mismatch == "estimate" and bool(jnp.any((mismatch_var_array < lower) | (mismatch_var_array > upper))):
        log.logger.warning(
            f"The initial mismatch variances ({list(mismatch_var)}) lie outside the search interval"
            + f" [{lower}, {upper}] and are clipped to it."
        )
        mismatch_var_array = jnp.clip(mismatch_var_array, lower, upper)

    return ld_mismatch, mismatch_var_array


class EigenLD(NamedTuple):
    """Define the class for the eigendecomposition of each ancestry's LD matrix.

    Attributes:
        values: The eigenvalues, with negative values clipped to zero ($k \\times p$).
        vectors: The eigenvectors as columns ($k \\times p \\times p$).
        projected_z: The z scores in the eigenbasis, $w = U^\\top \\hat{z}$ ($k \\times p$).

    """

    values: Array
    vectors: Array
    projected_z: Array


class CollapsedStats(NamedTuple):
    """Define the class for the sufficient statistics of the collapsed LD-mismatch model.

    Under $\\hat{z} = \\sqrt{n} R \\beta + e$ with $e \\sim N(0, R + vI)$ and unit residual variance,
    these are the generalised least-squares counterparts of SuShiE's summary statistics.

    Attributes:
        Xtys: $\\sqrt{n} R (R + vI)^{-1} \\hat{z}$ for each ancestry ($k \\times p$).
        XtXs: $n R (R + vI)^{-1} R$ for each ancestry ($k \\times p \\times p$).
        yty: $\\hat{z}^\\top (R + vI)^{-1} \\hat{z}$ for each ancestry ($k \\times 1$).
        log_det: $\\log |R + vI|$ for each ancestry ($k \\times 1$).

    """

    Xtys: Array
    XtXs: Array
    yty: Array
    log_det: Array


@jax.jit
def eigen_ld(lds: Array, zs: Array) -> EigenLD:
    """Eigendecompose each ancestry's LD matrix, clip negative eigenvalues to zero and project the z scores.

    Reference panels often give LD matrices that are not positive semi-definite; clipping removes the
    directions with negative variance.

    Args:
        lds: The LD matrices ($k \\times p \\times p$).
        zs: The z scores ($k \\times p$).

    Returns:
        `EigenLD`: The clipped eigenvalues, the eigenvectors and the projected z scores.

    """
    values, vectors = jnp.linalg.eigh(lds)
    projected_z = jnp.einsum("kpi,kp->ki", vectors, zs)
    return EigenLD(values=jnp.clip(values, 0.0, None), vectors=vectors, projected_z=projected_z)


@jax.jit
def collapsed_stats(ns: Array, eig: EigenLD, mismatch_var: Array) -> CollapsedStats:
    """Compute the sufficient statistics of the collapsed LD-mismatch model.

    In the eigenbasis $R = U \\Lambda U^\\top$, with $w = U^\\top \\hat{z}$:

    1. $X^\\top y = \\sqrt{n}\\, U \\operatorname{diag}(\\lambda / (\\lambda + v))\\, w$.
    2. $X^\\top X = n\\, U \\operatorname{diag}(\\lambda^2 / (\\lambda + v))\\, U^\\top$.
    3. $y^\\top y = \\sum_i w_i^2 / (\\lambda_i + v)$ and $\\log|R + vI| = \\sum_i \\log(\\lambda_i + v)$.

    Directions with small $\\lambda$, where the z scores disagree with the LD, are shrunk the most.

    Args:
        ns: The sample size for each ancestry ($k \\times 1$).
        eig: The eigendecomposition of the LD matrices.
        mismatch_var: The mismatch variance for each ancestry ($k$).

    Returns:
        `CollapsedStats`: The sufficient statistics for each ancestry.

    """
    values = eig.values
    var = mismatch_var[:, jnp.newaxis]
    w = eig.projected_z
    Xtys = jnp.sqrt(ns) * jnp.einsum("kpi,ki->kp", eig.vectors, values / (values + var) * w)
    XtXs = ns[:, :, jnp.newaxis] * jnp.einsum("kpi,ki,kqi->kpq", eig.vectors, values**2 / (values + var), eig.vectors)
    yty = jnp.sum(w**2 / (values + var), axis=1, keepdims=True)
    log_det = jnp.sum(jnp.log(values + var), axis=1, keepdims=True)
    return CollapsedStats(Xtys=Xtys, XtXs=XtXs, yty=yty, log_det=log_det)


def init_mismatch_var(eig: EigenLD, rel_tol: float = 1e-6, default: float = 1e-2) -> Array:
    """Initial mismatch variance for each ancestry from the z-score mass outside the span of the LD.

    In directions where the LD has (numerically) zero variance, the model reduces to $w_i \\sim N(0, v)$,
    so the mean of $w_i^2$ there estimates $v$. Ancestries whose LD has no such directions start at
    ``default``. The result is clipped to `MISMATCH_VAR_BOUNDS`.

    Args:
        eig: The eigendecomposition of the LD matrices.
        rel_tol: Eigenvalues at or below this fraction of the largest one count as zero.
        default: The initial value for ancestries without zero-variance directions.

    Returns:
        `Array`: The initial mismatch variance for each ancestry ($k$).

    """
    w = eig.projected_z
    null = eig.values <= rel_tol * jnp.max(eig.values, axis=1, keepdims=True)
    n_null = jnp.sum(null, axis=1)
    null_mean = jnp.sum(jnp.where(null, w**2, 0.0), axis=1) / jnp.maximum(n_null, 1)
    return jnp.clip(jnp.where(n_null > 0, null_mean, default), *MISMATCH_VAR_BOUNDS)


@jax.jit
def expected_residual_sq(ns: Array, eig: EigenLD, post_mean: Array, post_mean_sq: Array) -> Array:
    """Expected squared residual of the z scores in each eigendirection under the variational posterior.

    With $m = U^\\top E[\\beta]$ and the posterior variance of $U^\\top \\beta$ summed over the independent
    single effects,
    $E_i = (w_i - \\sqrt{n} \\lambda_i m_i)^2 + n \\lambda_i^2 \\operatorname{Var}(U^\\top \\beta)_{ii}$.

    Args:
        ns: The sample size for each ancestry ($k \\times 1$).
        eig: The eigendecomposition of the LD matrices.
        post_mean: The alpha-weighted posterior effect means ($L \\times p \\times k$).
        post_mean_sq: The alpha-weighted posterior effect second moments ($L \\times p \\times k \\times k$).

    Returns:
        `Array`: The expected squared residual for each ancestry and eigendirection ($k \\times p$).

    """
    w = eig.projected_z
    mean_proj = jnp.einsum("kpi,kp->ki", eig.vectors, jnp.sum(post_mean, axis=0).T)
    second = jnp.diagonal(post_mean_sq, axis1=2, axis2=3)
    effect_proj = jnp.einsum("kpi,lpk->lki", eig.vectors, post_mean)
    proj_var = jnp.einsum("kpi,lpk->ki", eig.vectors**2, second) - jnp.sum(effect_proj**2, axis=0)
    return (w - jnp.sqrt(ns) * eig.values * mean_proj) ** 2 + ns * eig.values**2 * proj_var


@partial(jax.jit, static_argnames=("n_grid", "n_steps"))
def update_mismatch_var(
    mismatch_var: Array, eig: EigenLD, resid_sq: Array, n_grid: int = 25, n_steps: int = 40
) -> Array:
    """Update each ancestry's mismatch variance to increase the ELBO.

    The ELBO depends on $v$ only through
    $Q(v) = -\\tfrac{1}{2} \\sum_i [\\log(\\lambda_i + v) + E_i / (\\lambda_i + v)]$,
    which can have more than one local maximum.

    1. Evaluate $Q$ on a grid of ``n_grid`` points, uniform in $\\log v$ over `MISMATCH_VAR_BOUNDS`,
       and at the current $v$.
    2. Refine the best of these by golden-section search between its grid neighbours.
    3. Keep the current $v$ unless the result improves $Q$, so the ELBO never decreases.

    Args:
        mismatch_var: The current mismatch variance for each ancestry ($k$).
        eig: The eigendecomposition of the LD matrices.
        resid_sq: The expected squared residuals from `expected_residual_sq` ($k \\times p$).
        n_grid: The number of grid points.
        n_steps: The number of golden-section steps.

    Returns:
        `Array`: The updated mismatch variance for each ancestry ($k$).

    """

    def objective(log_var: Array) -> Array:
        total = eig.values + jnp.exp(log_var)[:, jnp.newaxis]
        return -0.5 * jnp.sum(jnp.log(total) + resid_sq / total, axis=1)

    log_lo, log_hi = jnp.log(MISMATCH_VAR_BOUNDS[0]), jnp.log(MISMATCH_VAR_BOUNDS[1])
    current = jnp.log(mismatch_var)
    grid = jnp.linspace(log_lo, log_hi, n_grid)
    # k x (n_grid + 1) candidates: the grid, then the current value
    points = jnp.concatenate([jnp.broadcast_to(grid, (mismatch_var.shape[0], n_grid)), current[:, None]], axis=1)
    values = jax.vmap(objective, in_axes=1, out_axes=1)(points)
    best = jnp.take_along_axis(points, jnp.argmax(values, axis=1)[:, None], axis=1)[:, 0]
    spacing = grid[1] - grid[0]

    ratio = (jnp.sqrt(5.0) - 1.0) / 2.0

    def step(_: int, bounds: tuple[Array, Array]) -> tuple[Array, Array]:
        lo, hi = bounds
        left = hi - ratio * (hi - lo)
        right = lo + ratio * (hi - lo)
        go_right = objective(left) < objective(right)
        return jnp.where(go_right, left, lo), jnp.where(go_right, hi, right)

    bracket = (jnp.maximum(best - spacing, log_lo), jnp.minimum(best + spacing, log_hi))
    lo, hi = lax.fori_loop(0, n_steps, step, bracket)
    refined = (lo + hi) / 2.0
    candidate = jnp.where(objective(refined) > objective(best), refined, best)
    return jnp.where(objective(candidate) > objective(current), jnp.exp(candidate), mismatch_var)


@jax.jit
def denoised_z(ns: Array, eig: EigenLD, mismatch_var: Array, post_mean: Array) -> Array:
    """Posterior mean of the latent in-sample z scores given the observed z scores and the fitted effects.

    With the z-scale effects $b = \\sqrt{n} E[\\beta]$, this is
    $\\tilde{z} = R b + R (R + vI)^{-1} (\\hat{z} - R b)$. In the eigenbasis this is
    $\\lambda / (\\lambda + v) \\cdot (w + v U^\\top b)$, which avoids subtracting from one.

    Args:
        ns: The sample size for each ancestry ($k \\times 1$).
        eig: The eigendecomposition of the LD matrices.
        mismatch_var: The mismatch variance for each ancestry ($k$).
        post_mean: The alpha-weighted posterior effect means ($L \\times p \\times k$).

    Returns:
        `Array`: The denoised z scores ($k \\times p$).

    """
    var = mismatch_var[:, jnp.newaxis]
    effect_proj = jnp.einsum("kpi,kp->ki", eig.vectors, jnp.sqrt(ns) * jnp.sum(post_mean, axis=0).T)
    latent = eig.values / (eig.values + var) * (eig.projected_z + var * effect_proj)
    return jnp.einsum("kpi,ki->kp", eig.vectors, latent)
