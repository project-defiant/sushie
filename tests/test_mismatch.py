import argparse

import polars as pl
import pytest

import jax
import jax.numpy as jnp

from sushie import cli, io, log, mismatch
from sushie.infer import SushieResult
from sushie.infer_ss import infer_sushie_ss
from sushie.mismatch import MismatchResult


jax.config.update("jax_enable_x64", True)


@pytest.fixture
def sushie_log(caplog, monkeypatch):
    """Capture sushie warnings; importing the CLI stops the sushie logger propagating to the root logger."""
    monkeypatch.setattr(log.logger, "propagate", True)
    with caplog.at_level("WARNING", logger="sushie"):
        yield caplog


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


def test_unknown_mismatch_mode_is_rejected():
    with pytest.raises(ValueError, match="LD-mismatch mode"):
        _fit(ld_mismatch="grid")


def test_fixed_mode_without_mismatch_variances_is_rejected():
    with pytest.raises(ValueError, match="requires the mismatch variance"):
        _fit(ld_mismatch="fixed")


def test_mismatch_variances_with_the_wrong_ancestry_count_are_rejected():
    with pytest.raises(ValueError, match="does not match ancestry number"):
        _fit(ld_mismatch="fixed", mismatch_var=[0.1])


def test_non_positive_mismatch_variances_are_rejected():
    with pytest.raises(ValueError, match="finite and positive"):
        _fit(ld_mismatch="estimate", mismatch_var=[0.1, 0.0])


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -0.1])
@pytest.mark.parametrize("mode", ["fixed", "estimate"])
def test_non_finite_or_negative_mismatch_variances_are_rejected(mode, bad):
    with pytest.raises(ValueError, match="finite and positive"):
        _fit(ld_mismatch=mode, mismatch_var=[0.1, bad])


def test_fixed_mode_uses_a_large_variance_as_given():
    result = _fit(ld_mismatch="fixed", mismatch_var=[24.0, 0.1])

    assert result.mismatch is not None
    assert jnp.allclose(result.mismatch.mismatch_var, jnp.array([24.0, 0.1]))


def test_estimate_mode_clips_out_of_range_initial_variances(sushie_log):
    lower, upper = mismatch.MISMATCH_VAR_BOUNDS

    clipped = mismatch.check_mismatch_args("estimate", [1e-9, 24.0], 2)

    assert clipped is not None
    assert jnp.allclose(clipped, jnp.array([lower, upper]))
    assert "initial mismatch variances" in sushie_log.text
    assert "clipped" in sushie_log.text


def test_estimate_mode_keeps_in_range_initial_variances_without_warning(sushie_log):
    values = mismatch.check_mismatch_args("estimate", [0.1, 2.0], 2)

    assert values is not None
    assert jnp.allclose(values, jnp.array([0.1, 2.0]))
    assert sushie_log.text == ""


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_non_finite_z_scores_are_rejected(bad):
    lds, zs, ns = _two_ancestry_inputs()
    zs[1] = zs[1].at[2].set(bad)

    with pytest.raises(ValueError, match="finite"):
        infer_sushie_ss(lds=lds, zs=zs, ns=ns, L=1, min_snps=4)


@pytest.mark.parametrize("bad", [0.0, -10.0, float("nan")])
def test_non_positive_sample_sizes_are_rejected(bad):
    lds, zs, _ = _two_ancestry_inputs()

    with pytest.raises(ValueError, match="Sample sizes"):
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


def test_negative_ld_eigenvalues_are_clipped_to_zero():
    ld = jnp.array([[1.0, 1.02], [1.02, 1.0]])

    eig = mismatch.eigen_ld(ld[None])

    assert jnp.all(eig.values >= 0)


def test_latent_statistics_regress_the_latent_z_on_the_clipped_ld():
    ld = _ld_from_genotypes(n_ref=40, n_snps=30, decay=0.7, seed=11)
    eig = mismatch.eigen_ld(ld[None])
    z_latent = ld @ jax.random.normal(jax.random.PRNGKey(12), (30,))
    n = 300.0

    stats = mismatch.latent_stats(z_latent[None], jnp.array([[n]]), eig)
    gram = mismatch.ld_gram(jnp.array([[n]]), eig)

    clipped = jnp.einsum("pi,i,qi->pq", eig.vectors[0], eig.values[0], eig.vectors[0])
    assert jnp.allclose(stats.Xtys[0], jnp.sqrt(n) * z_latent, atol=1e-8)
    assert jnp.allclose(gram[0], n * clipped, atol=1e-8)
    assert jnp.allclose(stats.yty[0, 0], z_latent @ jnp.linalg.pinv(clipped, hermitian=True) @ z_latent, rtol=1e-6)


def test_numerically_null_ld_eigenvalues_are_set_to_zero():
    vectors = jnp.linalg.qr(jax.random.normal(jax.random.PRNGKey(15), (4, 4)))[0]
    ld = vectors @ jnp.diag(jnp.array([2.0, 1.0, 0.5, 1e-9])) @ vectors.T

    eig = mismatch.eigen_ld(ld[None])

    # one rank convention: the 1e-9 direction is null for the mean, the Gram matrix and the quadratic form
    assert int(jnp.sum(eig.values[0] == 0)) == 1
    assert int(eig.n_clipped[0]) == 0


def test_the_latent_fit_builds_the_gram_matrix_once(monkeypatch):
    calls = []
    gram = mismatch.ld_gram
    monkeypatch.setattr(mismatch, "ld_gram", lambda *args: calls.append(1) or gram(*args))

    result = _fit(ld_mismatch="estimate")

    assert result.elbo.shape[0] - 1 == 5
    assert len(calls) == 1


def test_mismatch_fit_warns_in_32_bit_precision(sushie_log):
    lds, zs, ns = _two_ancestry_inputs()

    infer_sushie_ss(
        lds=[ld.astype(jnp.float32) for ld in lds],
        zs=[z.astype(jnp.float32) for z in zs],
        ns=ns,
        L=1,
        min_snps=4,
        max_iter=1,
        ld_mismatch="estimate",
    )

    assert "32-bit precision" in sushie_log.text


def test_em_step_sets_the_variance_to_the_expected_squared_noise():
    ld = _ld_from_genotypes(n_ref=40, n_snps=30, decay=0.7, seed=13)
    eig = mismatch.eigen_ld(ld[None])
    z = jax.random.normal(jax.random.PRNGKey(14), (30,))
    z_latent = 0.5 * z
    v = 0.2

    updated = mismatch.em_update_mismatch_var(z[None], z_latent[None], eig, jnp.array([v]))

    trace = jnp.sum(eig.values[0] * v / (eig.values[0] + v))
    assert jnp.allclose(updated[0], (jnp.sum((z - z_latent) ** 2) + trace) / 30)


def test_denoised_z_is_the_exact_conditional_mean_of_the_latent_z():
    ld = _ld_from_genotypes(n_ref=40, n_snps=30, decay=0.7, seed=3)
    z = jax.random.normal(jax.random.PRNGKey(4), (30,))
    effect = jnp.zeros(30).at[5].set(0.2)
    n, v = 400.0, 0.2
    post_mean = effect[None, :, None]

    denoised = mismatch.denoised_z(z[None], jnp.array([[n]]), mismatch.eigen_ld(ld[None]), jnp.array([v]), post_mean)

    b_z = jnp.sqrt(n) * effect
    expected = ld @ b_z + ld @ jnp.linalg.solve(ld + v * jnp.eye(30), z - ld @ b_z)
    assert jnp.allclose(denoised[0], expected, atol=1e-8)


def _mismatched_fit(**kwargs):
    ld = _ld_from_genotypes(n_ref=2000, n_snps=150, decay=0.6, seed=5)
    effect = jnp.zeros(150).at[40].set(0.1)
    zs = [_z_scores(ld, effect, 5000.0, 0.5, seed) for seed in (6, 7)]
    return infer_sushie_ss(lds=[ld, ld], zs=zs, ns=jnp.array([5000.0, 5000.0]), L=3, min_snps=100, **kwargs)


def test_estimate_mode_estimates_the_simulated_mismatch_variance():
    result = _mismatched_fit(ld_mismatch="estimate")

    assert result.mismatch is not None
    assert result.mismatch.mode == "estimate"
    assert result.mismatch.mismatch_var.shape == (2,)
    assert jnp.all((result.mismatch.mismatch_var > 0.3) & (result.mismatch.mismatch_var < 0.8))


def test_latent_mode_stops_when_the_fit_settles():
    result = _mismatched_fit(ld_mismatch="estimate", max_iter=500)

    # elbo holds the starting -inf plus one value per iteration
    assert result.elbo.shape[0] - 1 < 500


def _flat_fit(z_value, **kwargs):
    """One ancestry, identity LD and 100 equal z scores: alpha stays uniform by symmetry while v moves."""
    return infer_sushie_ss(
        lds=[jnp.eye(100)],
        zs=[jnp.full(100, z_value)],
        ns=jnp.array([1000.0]),
        L=1,
        no_update=True,
        min_snps=100,
        **kwargs,
    )


def test_estimate_mode_keeps_iterating_until_the_variance_settles():
    result = _flat_fit(2.0, ld_mismatch="estimate")

    assert result.mismatch is not None
    # alpha never moves here; stopping on alpha alone returned v = 0.0106 after two sweeps
    assert jnp.allclose(result.mismatch.mismatch_var[0], 2.99, rtol=0.02)


def test_estimate_mode_stops_once_the_shrinking_variance_is_immaterial():
    # with zero scores the EM step is v <- v / (1 + v): 1, 1/2, 1/3, ... towards the lower bound;
    # alpha alone stopped at v = 1/3, and log v alone would drift to max_iter
    result = _flat_fit(0.0, ld_mismatch="estimate", mismatch_var=[1.0])

    assert result.mismatch is not None
    assert 2 < result.elbo.shape[0] - 1 < 200
    assert float(result.mismatch.mismatch_var[0]) < 0.02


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


def test_mle_is_an_alias_for_the_estimate_mode():
    result = _fit(ld_mismatch="mle")

    assert result.mismatch is not None
    assert result.mismatch.mode == "estimate"


def test_cli_maps_the_mle_alias_to_the_estimate_mode():
    parser = cli.build_finemap_parser(argparse.ArgumentParser().add_subparsers())
    args = parser.parse_args(["--summary", "--ld-mismatch", "mle"])
    check_args = _summary_args(ld_mismatch=args.ld_mismatch)

    cli.parameter_check_ss(check_args)

    assert check_args.ld_mismatch == "estimate"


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


def test_cli_check_accepts_estimate_mode_without_variances():
    n_pop, *_ = cli.parameter_check_ss(_summary_args(ld_mismatch="estimate"))

    assert n_pop == 2


def test_cli_rejects_mismatch_flags_without_summary():
    args = argparse.Namespace(pheno=["pheno.tsv"], ld_mismatch="estimate", mismatch_var=None)

    with pytest.raises(ValueError, match="--summary"):
        cli.parameter_check(args)


def test_cli_rejects_ld_adjust_with_a_mismatch_mode():
    with pytest.raises(ValueError, match="--ld-adjust"):
        cli.parameter_check_ss(_summary_args(ld_mismatch="estimate", ld_adjust=0.01))


def _write_summary_inputs(tmp_path, ld):
    """One-ancestry GWAS and LD files for the CLI summary-statistics path."""
    n_snps = ld.shape[0]
    snps = [f"rs{idx}" for idx in range(n_snps)]
    pl.DataFrame(
        {
            "chrom": [1] * n_snps,
            "snp": snps,
            "pos": list(range(1, n_snps + 1)),
            "a1": ["A"] * n_snps,
            "a0": ["G"] * n_snps,
            "z": [float(v) for v in jax.random.normal(jax.random.PRNGKey(0), (n_snps,))],
        }
    ).write_csv(tmp_path / "eur.gwas", separator="\t")
    pl.DataFrame({snp: [float(v) for v in ld[:, idx]] for idx, snp in enumerate(snps)}).write_csv(
        tmp_path / "eur.ld", separator="\t", float_precision=17
    )


def _cli_summary_data(tmp_path, *flags):
    parser = cli.build_finemap_parser(argparse.ArgumentParser().add_subparsers())
    args = parser.parse_args(
        ["--summary", "--gwas", str(tmp_path / "eur.gwas"), "--ld", str(tmp_path / "eur.ld"), "--sample-size", "500"]
        + list(flags)
    )
    _, pi, geno_path, geno_func, ld_file = cli.parameter_check_ss(args)
    return cli.process_raw_ss(geno_path, geno_func, ld_file, pi, args)


def test_cli_mismatch_path_keeps_rank_deficient_ld_at_full_precision(tmp_path):
    ld = _ld_from_genotypes(n_ref=40, n_snps=60, decay=0.7, seed=21)
    _write_summary_inputs(tmp_path, ld)

    # rounding to four decimals makes this rank-deficient LD indefinite, so the standard path rejects it
    with pytest.raises(ValueError, match="positive semi-definite"):
        _cli_summary_data(tmp_path)

    _, data = _cli_summary_data(tmp_path, "--ld-mismatch", "estimate")

    assert jnp.allclose(data.lds[0], ld, rtol=0.0, atol=1e-12)


def test_mismatch_fit_logs_the_smallest_ld_eigenvalue(sushie_log):
    sushie_log.set_level("INFO", logger="sushie")
    ld = jnp.array([[1.0, 1.02], [1.02, 1.0]])

    infer_sushie_ss(
        lds=[ld], zs=[jnp.array([1.0, 1.0])], ns=jnp.array([100.0]), L=1, min_snps=2, ld_mismatch="estimate"
    )

    assert "smallest LD eigenvalue -0.02" in sushie_log.text
    assert "1 negative eigenvalues clipped" in sushie_log.text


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
        {"trait": "trait", "ancestry": 1, "mode": "estimate", "mismatch_var": 0.05},
        {"trait": "trait", "ancestry": 2, "mode": "estimate", "mismatch_var": 0.4},
    ]
    assert pl.read_csv(tmp_path / "out.sushie.mismatch.tsv", separator="\t").height == 2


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
