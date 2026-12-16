import argparse
import json
import pathlib

import numpy as np
import polars as pl
import pytest

import jax
import jax.numpy as jnp

from sushie import cli, infer_ss, io, mismatch
from sushie.infer import SushieResult
from sushie.infer_ss import infer_sushie_ss
from sushie.mismatch import MismatchResult


jax.config.update("jax_enable_x64", True)


def _two_ancestry_inputs():
    lds = [jnp.eye(4), jnp.eye(4)]
    zs = [
        jnp.array([5.0, 0.2, -0.1, 0.0]),
        jnp.array([4.6, 0.1, -0.2, 0.0]),
    ]
    ns = jnp.array([200.0, 220.0])
    return lds, zs, ns


def _fit(**kwargs):
    lds, zs, ns = _two_ancestry_inputs()
    return infer_sushie_ss(lds=lds, zs=zs, ns=ns, L=1, min_snps=4, max_iter=5, no_update=True, **kwargs)


def test_default_fit_carries_no_mismatch_diagnostics():
    result = _fit()

    assert result.mismatch is None


def test_explicit_none_mode_reproduces_the_default_fit_exactly():
    default = _fit()
    explicit = _fit(ld_mismatch="none")

    assert jnp.array_equal(default.pip_all, explicit.pip_all)
    assert jnp.array_equal(default.elbo, explicit.elbo)
    assert explicit.mismatch is None


def test_result_still_builds_from_the_ten_positional_fields():
    result = _fit()
    rebuilt = SushieResult(*result[:10])

    assert rebuilt.mismatch is None


def test_mle_is_an_alias_for_the_estimate_mode():
    alias = _fit(ld_mismatch="mle")
    estimate = _fit(ld_mismatch="estimate")

    assert alias.mismatch is not None
    assert alias.mismatch.mode == "estimate"
    assert jnp.array_equal(alias.mismatch.mismatch_var, estimate.mismatch.mismatch_var)


def test_unknown_mismatch_mode_is_rejected():
    with pytest.raises(ValueError, match="LD-mismatch mode"):
        _fit(ld_mismatch="grid")


def test_fixed_mode_without_mismatch_variances_is_rejected():
    with pytest.raises(ValueError, match="requires the mismatch variance"):
        _fit(ld_mismatch="fixed")


def test_mismatch_variances_with_the_wrong_ancestry_count_are_rejected():
    with pytest.raises(ValueError, match="does not match ancestry number"):
        _fit(ld_mismatch="fixed", mismatch_var=[0.1])


@pytest.mark.parametrize("mode", ["fixed", "estimate"])
@pytest.mark.parametrize("bad", [0.0, -0.1, float("nan"), float("inf")])
def test_non_positive_or_non_finite_mismatch_variances_are_rejected(mode, bad):
    with pytest.raises(ValueError, match="must be positive and finite"):
        _fit(ld_mismatch=mode, mismatch_var=[0.1, bad])


@pytest.mark.parametrize(("initial", "clipped"), [(1e-9, 1e-4), (24.0, 10.0)])
def test_initial_variances_outside_the_search_interval_are_clipped(monkeypatch, initial, clipped):
    warnings = []
    monkeypatch.setattr(mismatch.log.logger, "warning", warnings.append)

    _, variances = mismatch.check_mismatch_args("estimate", [initial, 0.5], n_pop=2)

    assert variances is not None
    assert jnp.allclose(variances, jnp.array([clipped, 0.5]))
    assert len(warnings) == 1
    assert "outside the search interval [0.0001, 10.0] and are clipped" in warnings[0]


def test_fixed_variances_outside_the_search_interval_are_used_as_given():
    _, variances = mismatch.check_mismatch_args("fixed", [1e-9, 24.0], n_pop=2)

    assert variances is not None
    assert jnp.allclose(variances, jnp.array([1e-9, 24.0]))


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_non_finite_z_scores_are_rejected(bad):
    lds, zs, ns = _two_ancestry_inputs()
    zs[1] = zs[1].at[2].set(bad)

    with pytest.raises(ValueError, match="Z scores contain missing or infinite values"):
        infer_sushie_ss(lds=lds, zs=zs, ns=ns, L=1, min_snps=4)


@pytest.mark.parametrize("bad", [0.0, -10.0, float("nan")])
def test_non_positive_sample_sizes_are_rejected(bad):
    lds, zs, _ = _two_ancestry_inputs()

    with pytest.raises(ValueError, match="Sample sizes .* must be positive and finite"):
        infer_sushie_ss(lds=lds, zs=zs, ns=jnp.array([200.0, bad]), L=1, min_snps=4)


def test_mismatch_variances_without_a_mismatch_mode_are_rejected():
    with pytest.raises(ValueError, match="only used when"):
        _fit(mismatch_var=[0.1, 0.1])


def _ld_from_genotypes(n_ref, n_snps, decay, seed):
    """Correlation matrix of AR(1)-correlated genotypes for n_ref people (rank-deficient when n_ref < n_snps)."""
    key = jax.random.PRNGKey(seed)
    idx = jnp.arange(n_snps)
    target = decay ** jnp.abs(idx[:, None] - idx[None, :])
    X = jax.random.normal(key, (n_ref, n_snps)) @ jnp.linalg.cholesky(target).T
    X = (X - X.mean(0)) / X.std(0)
    return X.T @ X / n_ref


def _z_scores(ld, effect, n, noise_var, seed):
    """z = sqrt(n) R b + e with e ~ N(0, R + noise_var I): the collapsed LD-mismatch model."""
    key1, key2 = jax.random.split(jax.random.PRNGKey(seed))
    n_snps = ld.shape[0]
    values, vectors = jnp.linalg.eigh(ld)
    root = vectors * jnp.sqrt(jnp.clip(values, 0, None))
    signal = jnp.sqrt(n) * ld @ effect
    return signal + root @ jax.random.normal(key1, (n_snps,)) + jnp.sqrt(noise_var) * jax.random.normal(key2, (n_snps,))


@pytest.mark.parametrize(("n_ref", "noise_var"), [(40, 0.3), (400, 1e-3)])
def test_collapsed_statistics_equal_the_generalised_least_squares_statistics(n_ref, noise_var):
    ld = _ld_from_genotypes(n_ref=n_ref, n_snps=60, decay=0.8, seed=1)
    z = jax.random.normal(jax.random.PRNGKey(2), (60,))
    n = 500.0
    sigma = ld + noise_var * jnp.eye(60)

    stats = mismatch.collapsed_stats(jnp.array([[n]]), mismatch.eigen_ld(ld[None], z[None]), jnp.array([noise_var]))

    assert jnp.allclose(stats.Xtys[0], jnp.sqrt(n) * ld @ jnp.linalg.solve(sigma, z), atol=1e-8)
    assert jnp.allclose(stats.XtXs[0], n * ld @ jnp.linalg.solve(sigma, ld), atol=1e-8)
    assert jnp.allclose(stats.yty[0, 0], z @ jnp.linalg.solve(sigma, z), rtol=1e-8)
    assert jnp.allclose(stats.log_det[0, 0], jnp.linalg.slogdet(sigma)[1], rtol=1e-8)


def test_negative_ld_eigenvalues_are_clipped_to_zero():
    ld = jnp.array([[1.0, 1.02], [1.02, 1.0]])

    eig = mismatch.eigen_ld(ld[None], jnp.ones((1, 2)))

    assert jnp.all(eig.values >= 0)


def test_denoised_z_is_the_exact_conditional_mean_of_the_latent_z():
    ld = _ld_from_genotypes(n_ref=40, n_snps=30, decay=0.7, seed=3)
    z = jax.random.normal(jax.random.PRNGKey(4), (30,))
    effect = jnp.zeros(30).at[5].set(0.2)
    n, v = 400.0, 0.2
    post_mean = effect[None, :, None]

    denoised = mismatch.denoised_z(jnp.array([[n]]), mismatch.eigen_ld(ld[None], z[None]), jnp.array([v]), post_mean)

    b_z = jnp.sqrt(n) * effect
    expected = ld @ b_z + ld @ jnp.linalg.solve(ld + v * jnp.eye(30), z - ld @ b_z)
    assert jnp.allclose(denoised[0], expected, atol=1e-8)


def _variance_objective(var, eig, resid_sq):
    total = eig.values + var[:, None]
    return -0.5 * jnp.sum(jnp.log(total) + resid_sq / total, axis=1)


def test_variance_update_finds_the_better_of_two_local_maxima():
    # Q(v) has a local maximum near v = 0.0105 and the global one near v = 7.2
    eig = mismatch.EigenLD(values=jnp.array([[0.0, 2.0]]), vectors=jnp.eye(2)[None], projected_z=jnp.zeros((1, 2)))
    resid_sq = jnp.array([[0.01, 21.0]])

    updated = mismatch.update_mismatch_var(jnp.array([0.01]), eig, resid_sq)

    grid = jnp.exp(jnp.linspace(jnp.log(1e-4), jnp.log(10.0), 100_001))
    best = jnp.max(_variance_objective(grid, eig, jnp.broadcast_to(resid_sq, (grid.size, 2))))
    assert float(_variance_objective(updated, eig, resid_sq)[0]) > float(
        _variance_objective(jnp.array([0.0105]), eig, resid_sq)[0]
    )
    assert jnp.isclose(_variance_objective(updated, eig, resid_sq)[0], best, atol=1e-8)


@pytest.mark.parametrize(("resid_sq", "expected"), [(1e-8, 1e-4), (1e3, 10.0)])
def test_variance_update_stops_at_the_bounds(resid_sq, expected):
    eig = mismatch.EigenLD(values=jnp.zeros((1, 3)), vectors=jnp.eye(3)[None], projected_z=jnp.zeros((1, 3)))

    updated = mismatch.update_mismatch_var(jnp.array([1.0]), eig, jnp.full((1, 3), resid_sq))

    assert jnp.allclose(updated, expected, rtol=1e-6)


def test_variance_update_keeps_the_current_value_when_nothing_improves_on_it():
    eig = mismatch.EigenLD(values=jnp.zeros((1, 3)), vectors=jnp.eye(3)[None], projected_z=jnp.zeros((1, 3)))
    # with no LD variance Q is maximised exactly at the mean squared residual
    updated = mismatch.update_mismatch_var(jnp.array([0.37]), eig, jnp.full((1, 3), 0.37))

    assert updated[0] == 0.37


def test_denoised_z_keeps_precision_when_the_mismatch_variance_is_tiny():
    # with z = 0 and R = I the denoised z is v / (1 + v) * b, about 1 here
    v, b = 1e-10, 1e10
    eig = mismatch.eigen_ld(jnp.eye(3)[None], jnp.zeros((1, 3)))
    post_mean = jnp.zeros((1, 3, 1)).at[0, 0, 0].set(b)

    denoised = mismatch.denoised_z(jnp.array([[1.0]]), eig, jnp.array([v]), post_mean)

    assert jnp.allclose(denoised[0, 0], v * b / (1 + v), rtol=1e-12)


def test_statistics_are_not_rebuilt_when_the_variance_does_not_change(monkeypatch):
    calls = []
    real_stats = mismatch.collapsed_stats

    def stats(*args):
        calls.append(args)
        return real_stats(*args)

    monkeypatch.setattr(mismatch, "collapsed_stats", stats)
    monkeypatch.setattr(mismatch, "update_mismatch_var", lambda var, *_: var)
    result = _fit(ld_mismatch="estimate", min_tol=1e-12)

    assert result.elbo.shape[0] > 2
    assert len(calls) == 1


def test_mismatch_mode_warns_and_still_fits_in_float32(monkeypatch):
    warnings = []
    monkeypatch.setattr(infer_ss.log.logger, "warning", warnings.append)

    with jax.enable_x64(False):
        result = _fit(ld_mismatch="estimate")

    assert result.mismatch is not None
    assert result.mismatch.mismatch_var.dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(result.mismatch.z_denoised)))
    assert int(jnp.argmax(result.pip_all)) == 0
    assert any("runs in float32" in m for m in warnings)


def test_mismatch_mode_does_not_warn_in_float64(monkeypatch):
    warnings = []
    monkeypatch.setattr(infer_ss.log.logger, "warning", warnings.append)

    _fit(ld_mismatch="estimate")

    assert not any("runs in float" in m for m in warnings)


def _mismatched_fit(seed=5, **kwargs):
    ld = _ld_from_genotypes(n_ref=2000, n_snps=150, decay=0.6, seed=seed)
    effect = jnp.zeros(150).at[40].set(0.1)
    zs = [_z_scores(ld, effect, 5000.0, 0.5, z_seed) for z_seed in (seed + 1, seed + 2)]
    return infer_sushie_ss(lds=[ld, ld], zs=zs, ns=jnp.array([5000.0, 5000.0]), L=3, min_snps=100, **kwargs)


def test_estimate_mode_estimates_the_simulated_mismatch_variance():
    result = _mismatched_fit(ld_mismatch="estimate")

    assert result.mismatch is not None
    assert result.mismatch.mode == "estimate"
    assert result.mismatch.mismatch_var.shape == (2,)
    assert jnp.all((result.mismatch.mismatch_var > 0.3) & (result.mismatch.mismatch_var < 0.8))


def test_estimate_mode_keeps_the_elbo_non_decreasing():
    result = _mismatched_fit(ld_mismatch="estimate")

    assert result.elbo_increase
    assert jnp.all(jnp.diff(result.elbo[1:]) >= -1e-6)


@pytest.mark.parametrize("bad_elbo", [lambda e: e - 1.0, lambda e: e - 1e-6, lambda e: jnp.nan * e])
def test_a_rejected_sweep_returns_the_last_accepted_state(monkeypatch, bad_elbo):
    sweeps, variances = [], []
    real_sweep, real_update = infer_ss._update_effects_ss, mismatch.update_mismatch_var

    def sweep(*args):
        priors, posteriors, elbo = real_sweep(*args)
        if len(sweeps) == 2:
            # a third sweep that lowers the ELBO and scrambles the effects
            return priors, posteriors._replace(alpha=posteriors.alpha[:, ::-1]), bad_elbo(sweeps[-1][2])
        sweeps.append((priors, posteriors, elbo))
        return priors, posteriors, elbo

    def update(*args):
        variances.append(real_update(*args))
        return variances[-1]

    monkeypatch.setattr(infer_ss, "_update_effects_ss", sweep)
    monkeypatch.setattr(mismatch, "update_mismatch_var", update)
    result = _mismatched_fit(ld_mismatch="estimate", min_tol=1e-12, no_reorder=True)

    accepted_priors, accepted_posteriors, accepted_elbo = sweeps[-1]
    assert not result.elbo_increase
    assert result.elbo.shape == (3,)
    assert result.elbo[-1] == accepted_elbo
    assert jnp.array_equal(result.posteriors.alpha, accepted_posteriors.alpha)
    assert jnp.array_equal(result.priors.effect_covar, accepted_priors.effect_covar)
    # the second variance update was only used by the rejected sweep
    assert len(variances) == 2
    assert result.mismatch is not None
    assert jnp.array_equal(result.mismatch.mismatch_var, variances[0])


# float64 only: stored float32 traces are not reproducible across platforms (iteration counts differ by rounding);
# the float32 tolerance behaviour is checked directly in test_none_mode_keeps_the_original_tolerance_and_trace
@pytest.mark.parametrize(("precision", "seed"), [("float64", 5)])
def test_none_mode_reproduces_the_base_implementation(precision, seed):
    # reference fit recorded from upstream/main
    reference = json.loads((pathlib.Path(__file__).parent / "none_mode_reference.json").read_text())[precision]

    with jax.enable_x64(precision == "float64"):
        result = _mismatched_fit(seed=seed)

    tol = 1e-12 if precision == "float64" else 1e-6
    assert result.elbo.dtype == precision
    assert result.elbo_increase == reference["increase"]
    assert result.elbo.shape[0] - 1 == len(reference["elbo"])
    assert jnp.allclose(result.elbo[1:], jnp.array(reference["elbo"]), rtol=tol, atol=0)
    assert jnp.allclose(result.pip_all, jnp.array(reference["pip"]), rtol=0, atol=tol)


@pytest.mark.parametrize(("drop", "accepted"), [(1e-3, True), (1.0, False)])
def test_none_mode_keeps_the_original_tolerance_and_trace(monkeypatch, drop, accepted):
    sweeps = []
    real_sweep = infer_ss._update_effects_ss

    def sweep(*args):
        priors, posteriors, elbo = real_sweep(*args)
        if len(sweeps) == 2:
            # isclose's relative tolerance (1e-5 of an ELBO near -1.4e4) accepts a drop of 1e-3, not of 1
            elbo = sweeps[-1][2] - drop
            posteriors = posteriors._replace(alpha=posteriors.alpha[:, ::-1])
        sweeps.append((priors, posteriors, elbo))
        return priors, posteriors, elbo

    monkeypatch.setattr(infer_ss, "_update_effects_ss", sweep)
    result = _mismatched_fit(min_tol=1e-12, no_reorder=True)

    assert result.elbo_increase == accepted
    # the third ELBO is in the trace either way
    assert result.elbo[3] == sweeps[2][2]
    if not accepted:
        assert result.elbo.shape == (4,)
        assert jnp.array_equal(result.posteriors.alpha, sweeps[1][1].alpha)
    else:
        assert result.elbo.shape[0] > 4


def test_fixed_mode_reports_the_given_variances_and_denoised_z():
    result = _mismatched_fit(ld_mismatch="fixed", mismatch_var=[0.4, 0.6])

    assert result.mismatch is not None
    assert result.mismatch.mode == "fixed"
    assert jnp.allclose(result.mismatch.mismatch_var, jnp.array([0.4, 0.6]))
    assert result.mismatch.z_denoised.shape == (2, 150)


def test_mismatch_mode_keeps_the_residual_variance_at_one():
    result = _mismatched_fit(ld_mismatch="estimate")

    assert jnp.allclose(result.priors.resid_var, 1.0)


def test_mismatch_mode_finds_the_planted_causal_variant():
    result = _mismatched_fit(ld_mismatch="estimate")

    assert int(jnp.argmax(result.pip_all)) == 40
    assert result.cs.height > 0


def test_a_vanishing_fixed_variance_approaches_the_standard_fit():
    ld = _ld_from_genotypes(n_ref=2000, n_snps=120, decay=0.6, seed=8)
    effect = jnp.zeros(120).at[30].set(0.05)
    zs = [_z_scores(ld, effect, 20000.0, 0.0, seed) for seed in (9, 10)]
    ns = jnp.array([20000.0, 20000.0])

    standard = infer_sushie_ss(lds=[ld, ld], zs=zs, ns=ns, L=2, min_snps=100)
    robust = infer_sushie_ss(
        lds=[ld, ld], zs=zs, ns=ns, L=2, min_snps=100, ld_mismatch="fixed", mismatch_var=[1e-6, 1e-6]
    )

    assert jnp.allclose(robust.pip_all, standard.pip_all, atol=0.02)


def _summary_args(**overrides):
    args = {
        "gwas": ["eur.tsv", "afr.tsv"],
        "trait": "trait",
        "plink": None,
        "plink2": None,
        "plink2_dosage": None,
        "vcf": None,
        "bgen": None,
        "ld": ["eur.ld", "afr.ld"],
        "sample_size": [100, 120],
        "pi": "uniform",
        "seed": 1,
        "maf": 0.01,
        "meta": False,
        "mega": False,
        "her": False,
        "cv": False,
        "chrom": None,
        "start": None,
        "end": None,
        "gwas_sig": 1.0,
        "ld_adjust": 0.0,
        "ld_mismatch": "none",
        "mismatch_var": None,
    }
    args.update(overrides)
    return argparse.Namespace(**args)


def test_cli_parser_defaults_to_no_mismatch_model():
    args = cli.build_finemap_parser(argparse.ArgumentParser().add_subparsers()).parse_args(["--summary"])

    assert args.ld_mismatch == "none"
    assert args.mismatch_var is None


def test_cli_parser_reads_mode_and_per_ancestry_variances():
    parser = cli.build_finemap_parser(argparse.ArgumentParser().add_subparsers())
    args = parser.parse_args(["--summary", "--ld-mismatch", "fixed", "--mismatch-var", "0.1", "0.2"])

    assert args.ld_mismatch == "fixed"
    assert args.mismatch_var == [0.1, 0.2]


def test_cli_parser_accepts_mle_as_an_alias_for_estimate():
    parser = cli.build_finemap_parser(argparse.ArgumentParser().add_subparsers())

    assert parser.parse_args(["--summary", "--ld-mismatch", "mle"]).ld_mismatch == "estimate"
    assert parser.parse_args(["--summary", "--ld-mismatch", "estimate"]).ld_mismatch == "estimate"


def test_cli_parser_rejects_an_unknown_mismatch_mode():
    parser = cli.build_finemap_parser(argparse.ArgumentParser().add_subparsers())

    with pytest.raises(SystemExit):
        parser.parse_args(["--summary", "--ld-mismatch", "grid"])


def test_cli_check_rejects_fixed_mode_without_variances():
    with pytest.raises(ValueError, match="--mismatch-var"):
        cli.parameter_check_ss(_summary_args(ld_mismatch="fixed"))


def test_cli_check_rejects_variances_for_the_wrong_ancestry_count():
    with pytest.raises(ValueError, match="--mismatch-var"):
        cli.parameter_check_ss(_summary_args(ld_mismatch="fixed", mismatch_var=[0.1]))


def test_cli_check_accepts_mle_mode_without_variances():
    n_pop, *_ = cli.parameter_check_ss(_summary_args(ld_mismatch="estimate"))

    assert n_pop == 2


def test_cli_warns_once_about_clipped_initial_variances(monkeypatch):
    warnings = []
    monkeypatch.setattr(mismatch.log.logger, "warning", warnings.append)
    args = _summary_args(ld_mismatch="estimate", mismatch_var=[24.0, 0.5])

    cli.parameter_check_ss(args)
    _fit(ld_mismatch=args.ld_mismatch, mismatch_var=args.mismatch_var)

    assert args.mismatch_var == [10.0, 0.5]
    assert sum("clipped" in m for m in warnings) == 1


def test_mismatch_table_lists_each_ancestry_variance(tmp_path):
    result = _fit()._replace(
        mismatch=MismatchResult(
            mode="estimate",
            mismatch_var=jnp.array([0.05, 0.4]),
            z_denoised=jnp.zeros((2, 4)),
        )
    )

    table = io.output_mismatch([result], str(tmp_path / "out.sushie"), "trait", compress=False)

    assert table is not None
    assert table.to_dicts() == [
        {
            "trait": "trait",
            "ancestry": 1,
            "mode": "estimate",
            "mismatch_var": 0.05,
            "at_lower_bound": False,
            "at_upper_bound": False,
        },
        {
            "trait": "trait",
            "ancestry": 2,
            "mode": "estimate",
            "mismatch_var": 0.4,
            "at_lower_bound": False,
            "at_upper_bound": False,
        },
    ]
    assert pl.read_csv(tmp_path / "out.sushie.mismatch.tsv", separator="\t").height == 2


@pytest.mark.parametrize(("mode", "flagged"), [("estimate", True), ("fixed", False)])
def test_mismatch_table_flags_estimates_at_the_bounds(tmp_path, mode, flagged):
    result = _fit()._replace(
        mismatch=MismatchResult(mode=mode, mismatch_var=jnp.array([1e-4, 0.3, 10.0]), z_denoised=jnp.zeros((3, 4)))
    )

    table = io.output_mismatch([result], str(tmp_path / "out.sushie"), "trait", compress=False)

    assert table is not None
    assert table["at_lower_bound"].to_list() == [flagged, False, False]
    assert table["at_upper_bound"].to_list() == [False, False, flagged]
    written = pl.read_csv(tmp_path / "out.sushie.mismatch.tsv", separator="\t")
    assert written.columns[-2:] == ["at_lower_bound", "at_upper_bound"]


def test_meta_results_number_ancestries_by_their_position(tmp_path):
    per_ancestry = [
        _fit()._replace(mismatch=MismatchResult("fixed", jnp.array([v]), jnp.zeros((1, 4)))) for v in (0.1, 0.3)
    ]

    table = io.output_mismatch(per_ancestry, str(tmp_path / "out.meta"), "trait", compress=False)

    assert table is not None
    assert table["ancestry"].to_list() == [1, 2]
    assert table["mismatch_var"].to_list() == [0.1, 0.3]


def test_no_mismatch_table_is_written_without_a_mismatch_model(tmp_path):
    table = io.output_mismatch([_fit()], str(tmp_path / "out.sushie"), "trait", compress=False)

    assert table is None
    assert not (tmp_path / "out.sushie.mismatch.tsv").exists()


def test_estimate_mode_removes_the_spurious_signal_that_mismatch_noise_creates():
    standard = _mismatched_fit()
    robust = _mismatched_fit(ld_mismatch="estimate")
    non_causal = jnp.arange(150) != 40

    # variant 144 is unlinked to the causal variant 40 (AR(1) decay 0.6 over 104 positions)
    assert float(jnp.max(jnp.where(non_causal, standard.pip_all, 0.0))) > 0.5
    assert float(jnp.max(jnp.where(non_causal, robust.pip_all, 0.0))) < 0.1
    assert float(robust.pip_all[40]) > 0.95


_DATA = pathlib.Path(__file__).parent.parent / "data"


def _rank_deficient_ld_file(tmp_path):
    """Write a 40-person LD matrix over the example GWAS SNPs at full precision (rank 39 for 109 SNPs)."""
    snps = pl.read_csv(_DATA / "EUR.gwas", separator="\t")["snp"].to_list()
    ld = np.asarray(_ld_from_genotypes(n_ref=40, n_snps=len(snps), decay=0.8, seed=1))
    path = tmp_path / "EUR.ld"
    pl.DataFrame(ld, schema=snps).write_csv(path, separator="\t")
    return str(path)


def _cli_summary_args(*extra):
    parser = cli.build_finemap_parser(argparse.ArgumentParser().add_subparsers())
    return parser.parse_args(["--summary", "--sample-size", "500", *extra])


def _process_cli_summary(args):
    _, pi, geno_path, geno_func, ld_file = cli.parameter_check_ss(args)
    return cli.process_raw_ss(geno_path, geno_func, ld_file, pi, args)


def test_cli_rejects_rank_deficient_ld_without_a_mismatch_mode(tmp_path):
    args = _cli_summary_args("--gwas", str(_DATA / "EUR.gwas"), "--ld", _rank_deficient_ld_file(tmp_path))

    with pytest.raises(ValueError, match="not positive semi-definite"):
        _process_cli_summary(args)


def test_cli_keeps_rank_deficient_ld_at_full_precision_in_mismatch_mode(tmp_path, monkeypatch):
    messages = []
    monkeypatch.setattr(cli.log.logger, "info", messages.append)
    ld_path = _rank_deficient_ld_file(tmp_path)
    args = _cli_summary_args("--gwas", str(_DATA / "EUR.gwas"), "--ld", ld_path, "--ld-mismatch", "estimate")

    _, ss_data = _process_cli_summary(args)

    ld = np.asarray(ss_data.lds[0])
    # not rounded to 4 decimals, which would give it eigenvalues near -2e-4
    assert np.any(np.abs(ld * 1e4 - np.round(ld * 1e4)) > 1e-3)
    assert np.linalg.eigvalsh(ld)[0] > -1e-8
    assert any("smallest LD eigenvalue" in m and "clips" in m for m in messages)


def test_cli_rejects_ld_adjust_with_a_mismatch_mode():
    with pytest.raises(ValueError, match="--ld-adjust cannot be combined with an LD-mismatch mode"):
        cli.parameter_check_ss(_summary_args(ld_mismatch="estimate", ld_adjust=0.01))


@pytest.mark.parametrize("flags", [{"ld_mismatch": "estimate"}, {"ld_mismatch": "none", "mismatch_var": [0.1]}])
def test_cli_rejects_mismatch_flags_without_summary(flags):
    args = argparse.Namespace(pheno=["pheno.tsv"], **{"ld_mismatch": "none", "mismatch_var": None, **flags})

    with pytest.raises(ValueError, match="only available for summary-level fine-mapping"):
        cli.parameter_check(args)
