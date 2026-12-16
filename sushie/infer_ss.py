# pattern: Functional Core

import math

from collections.abc import Sequence
from typing import NamedTuple

import equinox as eqx
import jax.numpy as jnp

from jax import Array, lax
from jax.typing import ArrayLike

from . import infer, log, mismatch, utils


__all__ = [
    "infer_sushie_ss",
]


class _LResult_ss(NamedTuple):
    Xtys: Array
    XtXs: Array
    priors: infer.Prior
    posteriors: infer.Posterior
    prior_adjustor: infer._PriorAdjustor
    opt_v_func: infer._AbstractOptFunc


def infer_sushie_ss(
    lds: Sequence[ArrayLike],
    ns: ArrayLike,
    zs: Sequence[ArrayLike],
    L: int = 10,
    no_update: bool = False,
    pi: ArrayLike | None = None,
    resid_var: utils.ListFloatOrNone = None,
    effect_var: utils.ListFloatOrNone = None,
    rho: utils.ListFloatOrNone = None,
    max_iter: int = 500,
    min_tol: float = 1e-4,
    threshold: float = 0.95,
    purity: float = 0.5,
    purity_method: str = "weighted",
    max_select: int = 250,
    min_snps: int = 100,
    no_reorder: bool = False,
    seed: int = 12345,
    ld_mismatch: str = "none",
    mismatch_var: utils.ListFloatOrNone = None,
) -> infer.SushieResult:
    """The main inference function for running SuShiE.

    Args:
        lds: LD matrix for multiple ancestries.
        zs: molQTL scan z scores for multiple ancestries.
        ns: Sample size for each ancestry.
        L: Inferred number of eQTLs for the gene.
        no_update: Do not update the effect size prior. Default is to update.
        pi: The probability prior for one SNP to be causal ($\\pi$ in [model description](../model.md)).
            Default is $1$ over the number of SNPs by specifying it as ``None``.
        resid_var: Prior residual variance ($\\sigma^2_e$ in [model description](../model.md)).
            Default is $0.001$ by specifying it as ``None``.
        effect_var: Prior causal effect size variance ($\\sigma^2_{i,b}$ in [model description](../model.md)).
            Default is $0.001$ by specifying it as ``None``.
        rho: Prior effect size correlation ($\\rho$ in [model description](../model.md)).
            Default is $0.1$ by specifying it as ``None``.
        max_iter: The maximum iteration for optimization. Default is $500$.
        min_tol: The convergence tolerance. Default is $10^{-4}$.
        threshold: The credible set threshold. Default is $0.95$.
        purity: The minimum pairwise correlation across SNPs to be eligible as output credible set.
            Default is $0.5$.
        purity_method: The method to compute purity across ancestries. Default is ``weighted``.
        max_select: The maximum number of selected SNPs to compute purity. Default is $250$.
        min_snps: The minimum number of SNPs to fine-map. Default is $100$.
        no_reorder: Do not re-order single effects based on Frobenius norm of effect size covariance prior.
            Default is to re-order.
        seed: The randomization seed for selecting SNPs in the credible set to compute purity. Default is $12345$.
        ld_mismatch: The LD-mismatch model for out-of-sample LD (see [model description](../model.md)).
            ``none`` treats the LD matrices as exact, ``fixed`` uses the given mismatch variances,
            and ``estimate`` estimates them (``mle`` is accepted as an alias). Default is ``none``.
        mismatch_var: The mismatch variance for each ancestry ($v_a$). Required for ``fixed``,
            the initial value for ``estimate``. Default is ``None``.

    Returns:
        `SushieResult`: A SuShiE result object that contains prior (`Prior`),
        posterior (`Posterior`), ``cs``, ``pip``, ``elbo``, ``elbo_increase``,
        and the LD-mismatch diagnostics (`MismatchResult`) when an LD-mismatch mode is set.
        Under an LD-mismatch mode, ``elbo`` holds the effect-model objective at the latent mean,
        which is not a bound on the data likelihood (see [model description](../model.md#ld-mismatch)).

    Example:
        Basic usage with two-ancestry summary statistics:

        ```python
        import numpy as np
        from sushie.infer_ss import infer_sushie_ss

        # Generate example data for 2 ancestries, 500 SNPs
        n_snps = 500

        # LD matrices (correlation matrices)
        LD1 = np.eye(n_snps)  # Identity for simplicity
        LD2 = np.eye(n_snps)

        # Z-scores from GWAS
        z1 = np.random.randn(n_snps)
        z2 = np.random.randn(n_snps)

        # Sample sizes
        ns = np.array([1000, 1500])

        # Run SuShiE fine-mapping with summary statistics
        result = infer_sushie_ss(
            lds=[LD1, LD2],
            zs=[z1, z2],
            ns=ns,
            L=5,
        )

        # Access results
        print(result.pip_all)  # Posterior inclusion probabilities
        print(result.cs)       # Credible sets
        ```

    """
    ns = jnp.asarray(ns)
    if ns.ndim == 1:
        ns = ns[:, jnp.newaxis]
    elif ns.ndim != 2 or ns.shape[1] != 1:
        raise ValueError("Sample sizes must be a vector or a single-column matrix. Check your input.")
    if not bool(jnp.all(ns > 0)):
        raise ValueError("Sample sizes must be positive. Check your input.")

    lds = [jnp.asarray(ld) for ld in lds]
    pi_array = None if pi is None else jnp.asarray(pi)

    n_pop = ns.shape[0]

    if len(lds) != n_pop:
        raise ValueError(f"The number of LD matrices ({len(lds)}) does not match the number of ancestries ({n_pop}).")

    if not all(ld.shape == lds[0].shape for ld in lds):
        raise ValueError("LD matrices do not have the same shape. Check your input.")

    if lds[0].shape[0] != lds[0].shape[1]:
        raise ValueError("LD matrices are not square matrices. Check your input.")

    if zs is None:
        raise ValueError("Z scores are not provided. Check your input.")

    zs = [jnp.asarray(z) for z in zs]
    if len(zs) != n_pop:
        raise ValueError(f"The number of Z scores ({len(zs)}) does not match the number of ancestries ({n_pop}).")

    if not all(z.shape == zs[0].shape for z in zs):
        raise ValueError("Z scores across ancestries do not have the same shape. Check your input.")

    if zs[0].shape[0] != lds[0].shape[0]:
        raise ValueError("Z scores do not have the same number of SNPs as the LD matrices. Check your input.")

    if not all(bool(jnp.all(jnp.isfinite(z))) for z in zs):
        raise ValueError("Z scores must be finite. Check your input.")

    if L <= 0:
        raise ValueError(f"Inferred L ({L}) is invalid, choose a positive L.")

    if min_tol > 0.1:
        log.logger.warning(f"Minimum intolerance ({min_tol}) is greater than 0.1. Inference may not be accurate.")

    if not 0 < threshold < 1:
        raise ValueError(
            f"Credible set PIP threshold ({threshold}) must be greater than 0 and less than 1."
            + " Specify a valid value using '--threshold' for command-line usage"
            + " or 'threshold=' for in-Python function calls."
        )

    if not 0 < purity < 1:
        raise ValueError(
            f"Purity threshold ({purity}) must be greater than or equal to 0 and less than 1. "
            + " Specify a valid value using '--purity' for command-line usage"
            + " or 'purity=' for in-Python function calls."
        )

    if max_select <= 0:
        raise ValueError(
            "The maximum selected number of SNPs for purity must be greater than 0."
            + " Specify a valid value using '--max-select' for command-line usage"
            + " or 'max_select=' for in-Python function calls."
        )

    if min_snps <= 0:
        raise ValueError("The minimum number of SNPs to fine-map is invalid. Choose a positive integer.")

    n_snps = lds[0].shape[0]

    ld_mismatch = mismatch.resolve_mismatch_mode(ld_mismatch)
    mismatch_var_array = mismatch.check_mismatch_args(ld_mismatch, mismatch_var, n_pop)
    use_mismatch = ld_mismatch != "none"
    if use_mismatch and resid_var is not None:
        log.logger.warning(
            f"The residual variance is fixed at 1 under the '{ld_mismatch}' LD-mismatch mode."
            + " The specified residual prior will be ignored."
        )

    if pi_array is None:
        pi_array = jnp.ones(n_snps) / float(n_snps)
    else:
        if not (pi_array > 0).all():
            raise ValueError("Prior probability/weights must be all positive values.")

        if pi_array.shape[0] != lds[0].shape[1]:
            raise ValueError(
                f"Prior probability/weights ({pi_array.shape[0]}) does not match "
                + f"the number of SNPs ({lds[0].shape[1]})."
            )

        if jnp.sum(pi_array) != 1:
            log.logger.debug("Prior probability/weights sum is not equal to 1. Will normalize to sum to 1.")
            pi_array = pi_array.astype(float) / jnp.sum(pi_array)

    if resid_var is None:
        resid_var_array = jnp.ones(n_pop)
    else:
        if len(resid_var) != n_pop:
            raise ValueError(
                f"Number of specified residual prior ({len(resid_var)}) does not match ancestry number ({n_pop})."
            )
        resid_var_array = jnp.array([float(i) for i in resid_var])
        if jnp.any(resid_var_array <= 0):
            raise ValueError(f"The input of residual prior ({resid_var}) is invalid (<0). Check your input.")

    if min_snps < L:
        raise ValueError(
            f"The number of minimum common SNPs across ancestries ({min_snps}) is less than inferred L ({L})."
            + " Specify a larger value using '--min-snps' for command-line usage"
            + " or 'min_snps=' for in-Python function calls."
        )

    if n_snps < min_snps:
        raise ValueError(
            f"The number of common SNPs across ancestries ({n_snps}) is less than minimum common"
            + " number of SNPs (100) specified."
            + " Users can specify a smaller value using '--min-snps' for command-line usage"
            + " or 'min_snps=' for in-Python function calls."
        )

    param_effect_var = effect_var
    if effect_var is None:
        effect_var = [1e-3] * n_pop
    else:
        if len(effect_var) != n_pop:
            raise ValueError(
                f"Number of specified effect prior ({len(effect_var)}) does not match ancestry number ({n_pop})."
            )
        effect_var = [float(i) for i in effect_var]
        if jnp.any(jnp.array(effect_var) <= 0):
            raise ValueError(f"The effect size prior variance ({effect_var}) must be positive.")

    exp_num_rho = math.comb(n_pop, 2)
    param_rho = rho
    if rho is None:
        rho = [0.1] * exp_num_rho
    else:
        if n_pop == 1:
            log.logger.debug("Running single-ancestry SuShiE. The '--rho' parameter is specified but will be ignored.")

        if (len(rho) != exp_num_rho) and n_pop != 1:
            raise ValueError(
                f"Number of specified rho ({len(rho)}) does not match expected" + f" number {exp_num_rho}.",
            )
        rho = [float(i) for i in rho]
        # double-check the if it's invalid rho
        if jnp.any(jnp.abs(jnp.array(rho)) > 1):
            raise ValueError(f"Effect size prior correlation ({rho}) must be between -1 and 1 (inclusive).")

    effect_covar = jnp.diag(jnp.array(effect_var))
    ct = 0
    for col in range(n_pop):
        for row in range(1, n_pop):
            if col < row:
                _two_sd = jnp.sqrt(effect_var[row] * effect_var[col])
                effect_covar = effect_covar.at[row, col].set(rho[ct] * _two_sd)
                effect_covar = effect_covar.at[col, row].set(rho[ct] * _two_sd)
                ct += 1

    if no_update:
        # if we specify no_update and rho, we want to keep rho through iterations and update variance
        if param_effect_var is None and param_rho is not None and n_pop != 1:
            prior_adjustor = infer._PriorAdjustor(
                times=jnp.eye(n_pop),
                plus=effect_covar - jnp.diag(jnp.diag(effect_covar)),
            )

            log.logger.info("No updates on the prior effect correlation rho while updating prior effect variance.")
        # if we specify no_update and effect_covar, we want to keep variance through iterations, and update rho
        elif param_effect_var is not None and param_rho is None and n_pop != 1:
            prior_adjustor = infer._PriorAdjustor(
                times=jnp.ones((n_pop, n_pop)) - jnp.eye(n_pop),
                plus=effect_covar * jnp.eye(n_pop),
            )
            log.logger.info("No updates on the prior effect variance while updating prior effect correlation rho.")
        # if we (do not specify effect_covar and rho) or (specify both effect_covar and rho)
        # nothing is updated through iterations
        else:
            prior_adjustor = infer._PriorAdjustor(times=jnp.zeros((n_pop, n_pop)), plus=effect_covar)
            log.logger.info("No updates on the prior effect size variance/covariance matrix.")
    else:
        prior_adjustor = infer._PriorAdjustor(times=jnp.ones((n_pop, n_pop)), plus=jnp.zeros((n_pop, n_pop)))

    if use_mismatch:
        resid_var_array = jnp.ones(n_pop)

    priors = infer.Prior(
        pi=pi_array,
        resid_var=resid_var_array[:, jnp.newaxis],
        effect_covar=jnp.array([effect_covar] * L),
    )

    posteriors = infer.Posterior(
        alpha=jnp.zeros((L, n_snps)),
        post_mean=jnp.zeros((L, n_snps, n_pop)),
        post_mean_sq=jnp.zeros((L, n_snps, n_pop, n_pop)),
        weighted_sum_covar=jnp.zeros((L, n_pop, n_pop)),
        kl=jnp.zeros((L,)),
        log_bf=jnp.zeros((L, n_snps)),
    )

    opt_v_func = infer._EMOptFunc() if not no_update else infer._NoopOptFunc()

    # Stack once after validation so summary-stat kernels see canonical arrays.
    zs_array = jnp.stack(zs)
    lds_array = jnp.stack(lds)
    eig: mismatch.EigenLD | None = None
    mismatch_vars: Array | None = None
    if use_mismatch:
        if lds_array.dtype != jnp.float64 or zs_array.dtype != jnp.float64:
            log.logger.warning(
                "The LD-mismatch model is running in 32-bit precision, which can distort small LD eigenvalues."
                + " Enable 64-bit precision with 'jax.config.update(\"jax_enable_x64\", True)'."
            )
        eig = mismatch.eigen_ld(lds_array)
        for idx in range(n_pop):
            log.logger.info(
                f"Ancestry {idx + 1}: smallest LD eigenvalue {float(eig.min_value[idx]):.3g};"
                + f" {int(eig.n_clipped[idx])} negative eigenvalues clipped to zero by the LD-mismatch model."
            )
        mismatch_vars = mismatch.init_mismatch_var(zs_array, eig) if mismatch_var_array is None else mismatch_var_array

    if eig is not None and mismatch_vars is not None:
        priors, posteriors, elbo_tracker, elbo_increase, mismatch_vars = _fit_latent(
            zs_array,
            ns,
            eig,
            mismatch_vars,
            ld_mismatch == "estimate",
            priors,
            posteriors,
            prior_adjustor,
            opt_v_func,
            max_iter,
            min_tol,
        )
    else:
        sigma2 = ns / (ns + zs_array**2)
        Xtys = jnp.sqrt(ns) * jnp.sqrt(sigma2) * zs_array
        XtXs = ns[:, :, jnp.newaxis] * lds_array
        elbo_tracker = jnp.array([-jnp.inf])
        elbo_increase = True
        decimal_digit = len(str(min_tol)) - str(min_tol).find(".") - 1
        for o_iter in range(max_iter):
            log.logger.debug(f"Starting optimization iteration {o_iter + 1}.")
            prev_priors = priors
            prev_posteriors = posteriors

            priors, posteriors, elbo_cur = _update_effects_ss(
                Xtys,
                XtXs,
                ns,
                ns,
                priors,
                posteriors,
                prior_adjustor,
                opt_v_func,
                False,
            )
            elbo_last = elbo_tracker[o_iter]
            elbo_tracker = jnp.append(elbo_tracker, elbo_cur)
            elbo_increase = bool(jnp.logical_or(elbo_cur >= elbo_last, jnp.isclose(elbo_cur, elbo_last, atol=1e-8)))

            log.logger.debug(f"Iteration {o_iter + 1} finished.")

            if not elbo_increase:
                log.logger.warning(
                    f"Optimization finished after {o_iter + 1} iterations."
                    + f" ELBO decreased. Final ELBO score: {elbo_cur}. Return last iteration's results."
                    + " It can be precision issue,"
                    + " and adding 'import jax; jax.config.update('jax_enable_x64', True)' may fix it."
                    + " If this issue keeps rising for many genes, contact the developers."
                )
                priors = prev_priors
                posteriors = prev_posteriors
                break

            if jnp.abs(elbo_cur - elbo_last) < min_tol:
                log.logger.info(
                    f"Optimization concludes after {o_iter + 1} iterations."
                    + f" Final ELBO score: {elbo_cur:.{decimal_digit}f}."
                    + f" Reach minimum tolerance threshold {min_tol}.",
                )
                break

            if o_iter + 1 == max_iter:
                log.logger.info(
                    f"Optimization concludes after {o_iter + 1} iterations."
                    + f" Final ELBO score: {elbo_cur:.{decimal_digit}f}."
                    + f" Reach maximum iteration threshold {max_iter}.",
                )
                break

    l_order = jnp.arange(L)
    if not no_reorder:
        log.logger.debug("Reordering effects based on Frobenius norm of effect size covariance prior.")
        priors, posteriors, l_order = infer._reorder_l(priors, posteriors)

    log.logger.debug("Computing credible sets.")

    cs, full_alphas, pip_all, pip_cs = infer.make_cs(
        posteriors.alpha,
        posteriors.log_bf,
        ns,
        None,
        lds_array,
        threshold,
        purity,
        purity_method,
        max_select,
        seed,
    )

    mismatch_result = None
    if eig is not None and mismatch_vars is not None:
        upper = mismatch.MISMATCH_VAR_BOUNDS[1]
        if ld_mismatch == "estimate" and bool(jnp.any(mismatch_vars >= upper * (1 - 1e-3))):
            log.logger.warning(
                f"The estimated LD-mismatch variance reached its upper bound ({upper}) for at least one ancestry."
                + " The LD panel may not represent the GWAS sample at this locus."
            )
        mismatch_result = mismatch.MismatchResult(
            mode=ld_mismatch,
            mismatch_var=mismatch_vars,
            z_denoised=mismatch.denoised_z(zs_array, ns, eig, mismatch_vars, posteriors.post_mean),
        )

    log.logger.debug("Inference and credible set computation complete. Beginning to write results.")

    return infer.SushieResult(
        priors,
        posteriors,
        pip_all,
        pip_cs,
        cs,
        full_alphas,
        ns,
        elbo_tracker,
        elbo_increase,
        l_order,
        mismatch_result,
    )


def _fit_latent(
    zs: Array,
    ns: Array,
    eig: mismatch.EigenLD,
    mismatch_var: Array,
    estimate: bool,
    priors: infer.Prior,
    posteriors: infer.Posterior,
    prior_adjustor: infer._PriorAdjustor,
    opt_v_func: infer._AbstractOptFunc,
    max_iter: int,
    min_tol: float,
) -> tuple[infer.Prior, infer.Posterior, Array, bool, Array]:
    """Fit SuShiE under the latent z-score LD-mismatch model, with an EM update of the mismatch variance.

    Each iteration:

    1. Update the latent z scores to their posterior mean given the current effects.
    2. With ``estimate``, update the mismatch variances by the EM step.
    3. Run one SuShiE effect sweep on the latent z scores with unit residual variance.
    4. Stop once the effect assignments (alpha), the latent z scores and the mismatch variances have all
       settled: the largest change in alpha, the largest change in the latent z scores relative to their
       largest magnitude (floored at one), and for each mismatch variance the smaller of its change in log
       and its absolute change are each below ``min_tol``.

    The trace returned in place of the ELBO is the effect-model objective at the latent mean: the expected
    log-likelihood of $\\tilde{z} \\sim N(\\sqrt{n} R \\beta, R)$ with $\\tilde{z}$ held at its current
    posterior mean, minus the KL divergence of the effects. It leaves out the observation likelihood of
    $\\hat{z}$, the entropy and covariance of the latent z scores and the log-determinant of the LD, so it
    is not a bound on the likelihood of the data, it need not increase, and it does not decide convergence.
    """
    n_pop, n_snps = zs.shape
    n_obs = jnp.full((n_pop, 1), float(n_snps))
    XtXs = mismatch.ld_gram(ns, eig)
    elbo_tracker = jnp.array([-jnp.inf])
    prev_alpha = posteriors.alpha
    prev_latent = jnp.zeros_like(zs)
    for o_iter in range(max_iter):
        prev_var = mismatch_var
        z_latent = mismatch.denoised_z(zs, ns, eig, mismatch_var, posteriors.post_mean)
        if estimate:
            mismatch_var = mismatch.em_update_mismatch_var(zs, z_latent, eig, mismatch_var)
        Xtys, yty = mismatch.latent_stats(z_latent, ns, eig)
        priors, posteriors, objective = _update_effects_ss(
            Xtys,
            XtXs,
            yty,
            n_obs,
            priors,
            posteriors,
            prior_adjustor,
            opt_v_func,
            True,
        )
        elbo_tracker = jnp.append(elbo_tracker, objective)
        alpha_change = float(jnp.max(jnp.abs(posteriors.alpha - prev_alpha)))
        latent_change = float(jnp.max(jnp.abs(z_latent - prev_latent)) / jnp.maximum(jnp.max(jnp.abs(z_latent)), 1.0))
        # v has settled when either its log or its absolute value has stopped moving; the absolute test stops
        # the slow EM drift towards the lower bound, where changes below min_tol on the z-score scale are immaterial
        var_change = float(
            jnp.max(
                jnp.minimum(
                    jnp.abs(jnp.log(mismatch_var) - jnp.log(prev_var)),
                    jnp.abs(mismatch_var - prev_var),
                )
            )
        )
        prev_alpha = posteriors.alpha
        prev_latent = z_latent
        if o_iter > 0 and max(alpha_change, latent_change, var_change) < min_tol:
            log.logger.info(
                f"Optimization concludes after {o_iter + 1} iterations."
                + " The changes in alpha, the latent z scores and the mismatch variance"
                + f" are below the minimum tolerance threshold {min_tol}."
            )
            break
        if o_iter + 1 == max_iter:
            log.logger.warning(
                f"Optimization concludes after {o_iter + 1} iterations. Reach maximum iteration threshold {max_iter}"
                + " before alpha, the latent z scores and the mismatch variance settled."
            )

    elbo_increase = bool(jnp.all(jnp.diff(elbo_tracker[1:]) >= -1e-8))
    return priors, posteriors, elbo_tracker, elbo_increase, mismatch_var


@eqx.filter_jit
def _update_effects_ss(
    Xtys: Array,
    XtXs: Array,
    yty: Array,
    n_obs: Array,
    priors: infer.Prior,
    posteriors: infer.Posterior,
    prior_adjustor: infer._PriorAdjustor,
    opt_v_func: infer._AbstractOptFunc,
    fix_resid_var: bool,
) -> tuple[infer.Prior, infer.Posterior, Array]:
    l_dim, n_snps, n_pop = posteriors.post_mean.shape

    # reduce from lxpxk to pxk
    post_mean_lsum = jnp.sum(posteriors.post_mean, axis=0)

    residual = Xtys - jnp.einsum("kpq,kq->kp", XtXs, post_mean_lsum.T)

    init_l_result = _LResult_ss(
        Xtys=residual,
        XtXs=XtXs,
        priors=priors,
        posteriors=posteriors,
        prior_adjustor=prior_adjustor,
        opt_v_func=opt_v_func,
    )

    l_result = lax.fori_loop(0, l_dim, _update_l, init_l_result)

    _, _, priors, posteriors, _, _ = l_result

    # from lxpxk to kxpxl
    tr_b_s = posteriors.post_mean.T
    # from lxpxkxk to lxpxk (get the diagonal), then become kxpxl
    tr_bsq_s = jnp.diagonal(posteriors.post_mean_sq, axis1=2, axis2=3).T

    exp_ll = jnp.sum(_eloglike_ss(Xtys, XtXs, yty, n_obs, tr_b_s, tr_bsq_s, priors.resid_var))
    kl_divs = jnp.sum(posteriors.kl)
    elbo_score = exp_ll - kl_divs
    if not fix_resid_var:
        sigma2 = _erss_ss(Xtys, XtXs, yty, tr_b_s, tr_bsq_s)[:, jnp.newaxis] / n_obs
        priors = priors._replace(resid_var=sigma2)

    return priors, posteriors, elbo_score


def _update_l(l_iter: int, param: _LResult_ss) -> _LResult_ss:
    residual, XtXs, priors, posteriors, prior_adjustor, opt_v_func = param

    residual_l = residual + jnp.einsum("kpq,kq->kp", XtXs, posteriors.post_mean[l_iter].T)

    priors, posteriors = _ssr_ss(
        residual_l,
        XtXs,
        priors,
        posteriors,
        prior_adjustor,
        l_iter,
        opt_v_func,
    )

    residual = residual_l - jnp.einsum("kpq,kq->kp", XtXs, posteriors.post_mean[l_iter].T)

    update_param = param._replace(
        Xtys=residual,
        priors=priors,
        posteriors=posteriors,
    )

    return update_param


def _ssr_ss(
    Xtys: Array,
    XtXs: Array,
    priors: infer.Prior,
    posteriors: infer.Posterior,
    prior_adjustor: infer._PriorAdjustor,
    l_iter: int,
    opt_v_func: infer._AbstractOptFunc,
) -> tuple[infer.Prior, infer.Posterior]:

    n_pop, n_snps = Xtys.shape
    # Xtys is kxp, priors.resid_var is kx1, and the result is kxp, transpose is pxk
    rTZDinv = (Xtys / priors.resid_var).T

    # priors.resid_var is kx1, XtXs is kxpxp, and the result is kxp, and inverse is pxk
    inv_shat2 = (jnp.diagonal(XtXs, axis1=1, axis2=2) / priors.resid_var).T

    # expand it to diag matrix, so they're pxkxk
    inv_shat2 = jnp.eye(n_pop) * inv_shat2[:, jnp.newaxis]

    priors = opt_v_func(rTZDinv, inv_shat2, priors, posteriors, prior_adjustor, l_iter)

    _, posteriors = infer._compute_posterior(rTZDinv, inv_shat2, priors, posteriors, l_iter)

    return priors, posteriors


def _eloglike_ss(
    Xtys: Array,
    XtXs: Array,
    yty: Array,
    n_obs: Array,
    beta: Array,
    beta_sq: Array,
    sigma_sq: Array,
) -> Array:
    # n_obs is N (standard) or p (LD mismatch, where the LD log-determinant is left out)
    norm_term = -(0.5 * n_obs) * jnp.log(2 * jnp.pi * sigma_sq)
    quad_term = -(0.5 / sigma_sq) * _erss_ss(Xtys, XtXs, yty, beta, beta_sq)[:, jnp.newaxis]
    return norm_term + quad_term


def _erss_ss(Xtys: Array, XtXs: Array, yty: Array, beta: Array, beta_sq: Array) -> Array:

    # beta is kxpxl
    ebeta = jnp.sum(beta, axis=2)
    # y'y, k by 1: N for standardized phenotypes, z'R^+z for the latent z scores under LD mismatch
    term_1 = jnp.squeeze(yty)
    # -2 * E(beta)(Xty)
    # ebeta is kxp, and Xtys is kxp, multiply them still kxp, and sum over p, so it's k
    term_2 = -2 * jnp.sum(ebeta * Xtys, axis=1)
    # eb * XtXs * eb
    term_3 = jnp.einsum("kp,kpq,kq->k", ebeta, XtXs, ebeta)
    # beta was kxpxl, convert it to kxlxp
    tr_beta = jnp.transpose(beta, axes=(0, 2, 1))
    tr_beta_sq = jnp.transpose(beta_sq, axes=(0, 2, 1))

    term_4 = -1 * jnp.einsum("klp,kpq,klq->k", tr_beta, XtXs, tr_beta)
    term_5 = jnp.einsum("kp,klp->k", jnp.diagonal(XtXs, axis1=1, axis2=2), tr_beta_sq)

    return term_1 + term_2 + term_3 + term_4 + term_5
