import argparse

import polars as pl
import pytest

import jax
import jax.numpy as jnp

from sushie import cli, io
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
    with pytest.raises(ValueError, match="must be positive"):
        _fit(ld_mismatch="mle", mismatch_var=[0.1, 0.0])


def test_mismatch_variances_without_a_mismatch_mode_are_rejected():
    with pytest.raises(ValueError, match="only used when"):
        _fit(mismatch_var=[0.1, 0.1])


@pytest.mark.parametrize(
    ("mode", "mismatch_var"),
    [("fixed", [0.1, 0.2]), ("mle", None), ("mle", [0.1, 0.2])],
)
def test_valid_mismatch_modes_are_not_implemented_on_the_interface_branch(mode, mismatch_var):
    with pytest.raises(NotImplementedError, match=mode):
        _fit(ld_mismatch=mode, mismatch_var=mismatch_var)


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
    n_pop, *_ = cli.parameter_check_ss(_summary_args(ld_mismatch="mle"))

    assert n_pop == 2


def test_mismatch_table_lists_each_ancestry_variance(tmp_path):
    result = _fit()._replace(
        mismatch=MismatchResult(
            mode="mle",
            mismatch_var=jnp.array([0.05, 0.4]),
            z_denoised=jnp.zeros((2, 4)),
        )
    )

    table = io.output_mismatch([result], str(tmp_path / "out.sushie"), "trait", compress=False)

    assert table is not None
    assert table.to_dicts() == [
        {"trait": "trait", "ancestry": 1, "mode": "mle", "mismatch_var": 0.05},
        {"trait": "trait", "ancestry": 2, "mode": "mle", "mismatch_var": 0.4},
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
