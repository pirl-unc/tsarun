"""Data contracts shared with OncoRef, Topiary, mhctools and tsamerge."""

import csv
import json
import math
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from tsarun import (
    CheckpointedPredictorRunner,
    ExperimentSpec,
    PatientCase,
    PrioritizationSpec,
    annotate_protein_synthesis,
    default_mhctools_scorer,
    evaluate_rna_gate,
    harmonize_rna_expression,
    load_oncoref_quantiles,
    load_tsv_records,
    plan_experiment,
    predictor_scores,
    write_tsv_records,
)
from tsarun.cli import main

PRAD = Path(__file__).parent / "data" / "oncoref_prad.tsv"
EXAMPLES = Path(__file__).parents[1] / "examples" / "colo829"


@pytest.mark.parametrize("proxy", [True, False])
def test_cohort_reader_matches_prad_export_and_filters_genes(monkeypatch, proxy):
    frame = pd.read_csv(PRAD, comment="#", sep="\t")
    if proxy:
        module = SimpleNamespace(cohort_expression_proxy=lambda cohort: frame)
    else:

        def percentiles(cohort, *, as_tpm, on_missing):
            assert cohort == "PRAD" and as_tpm and on_missing == "empty"
            return frame.rename(
                columns=lambda c: "Symbol" if c == "gene_symbol" else c.removeprefix("oncoref_")
            )

        module = SimpleNamespace(
            cohort_gene_percentiles=percentiles,
            cancer_reference_expression_source_metadata=lambda code: {"linear_tpm_comparable": True},
        )
    monkeypatch.setitem(sys.modules, "oncoref", module)
    genes = [" prame ", "TP53", "ABSENT"]
    direct = load_oncoref_quantiles("PRAD", iter(genes))
    assert direct == load_oncoref_quantiles("", genes, table_path=PRAD)
    assert set(direct) == {"PRAME", "TP53"}
    assert direct["PRAME"]["p80"] == pytest.approx(0.8700713)
    assert load_oncoref_quantiles("PRAD", []) == {}
    rows, _ = harmonize_rna_expression([{"gene": g} for g in direct], oncoref_quantiles=direct)
    assert {r["gene"]: evaluate_rna_gate(r, "oncoref_p80_2") for r in rows} == {"TP53": True, "PRAME": False}


def test_oncoref_unavailable_schema_and_zero_are_distinct(monkeypatch, tmp_path):
    frame = pd.DataFrame({"gene_symbol": ["PRAME", "TP53"], "oncoref_p80": [0.0, math.nan]})
    module = SimpleNamespace(cohort_expression_proxy=lambda cohort: frame)
    monkeypatch.setitem(sys.modules, "oncoref", module)
    table = tmp_path / "expression.tsv"
    frame.to_csv(table, sep="\t", index=False)
    assert (
        load_oncoref_quantiles("PRAD")
        == load_oncoref_quantiles("", table_path=table)
        == {"PRAME": {"p80": 0.0}}
    )
    frame = pd.DataFrame([{"Symbol": "PRAME", "expression": 0.1, "q3": 1.0}])
    frame.to_csv(table, sep="\t", index=False)
    for source in (None, table):
        with pytest.raises(ValueError, match="Incompatible OncoRef"):
            load_oncoref_quantiles("PRAD", table_path=source)
    frame = frame.iloc[:0]
    assert load_oncoref_quantiles("PRAD") == {}

    def unavailable(cohort):
        raise FileNotFoundError(cohort)

    module.cohort_expression_proxy = unavailable
    assert load_oncoref_quantiles("PRAD") == {}


def test_rna_counts_are_integral_and_use_short_read_depth_for_vaf():
    rows, _ = harmonize_rna_expression(
        [
            {"tpm": 4, "n_ilmn_alt_reads": 2, "n_tot_reads": 8, "n_lr_alt_reads": 3, "fusion_reads": 1},
            {"n_alt_reads": "2"},
        ]
    )
    assert rows[0]["rna_vaf"] == 0.25
    assert rows[0]["n_alt_reads"] == 6
    assert isinstance(rows[0]["n_alt_reads"], int)
    assert evaluate_rna_gate(rows[1], "patient_n_alt_reads_gt1")
    for value in (True, -1, 1.3, "invalid"):
        with pytest.raises(ValueError, match="integer"):
            harmonize_rna_expression([{"n_lr_alt_reads": value}])


@pytest.mark.parametrize(
    "key,column", [("pepsickle", "pepsickle_human_cterm"), ("netcleave_i", "netcleave_i")]
)
def test_default_cleavage_adapter_and_resume(monkeypatch, tmp_path, key, column):
    rows = [
        {"peptide": "VAELVHFLL", "n_flank": "LSRK", "c_flank": "LKYRAR"},
        {"peptide": "FRPHHLLV", "n_flank": "AAAA", "c_flank": "G"},
    ]

    def predict(peptides, *, n_flanks, c_flanks):
        assert n_flanks[0] == "LSRK" and c_flanks[0] == "LKYRAR"
        return [
            SimpleNamespace(peptide=p, cleavage=SimpleNamespace(score=0.7066) if len(c) >= 3 else None)
            for p, c in zip(peptides, c_flanks, strict=True)
        ]

    def model(**kwargs):
        assert kwargs == (
            {"human_only": True, "scoring": "cterm"} if key == "pepsickle" else {"mhc_class": "I"}
        )
        return SimpleNamespace(predict=predict)

    monkeypatch.setitem(sys.modules, "mhctools", SimpleNamespace(Pepsickle=model, NetCleave=model))
    monkeypatch.setitem(sys.modules, "torch", None)
    runner = CheckpointedPredictorRunner(tmp_path)
    write_tsv_records([{"peptide": "VAELVHFLL", column: math.nan}], tmp_path / f"{key}.tsv")
    for cached in (False, True):
        scores, resumed = runner.run_predictor(key, rows, [])
        assert resumed is cached
        assert scores["VAELVHFLL"][column] == 0.7066
        assert math.isnan(scores["FRPHHLLV"][column])


def test_mhctools_real_peptide_results_and_short_flanks(monkeypatch):
    pred = pytest.importorskip("mhctools.pred")
    rows = [{"peptide": "VAELVHFLL", "c_flank": "LKYRAR"}, {"peptide": "FRPHHLLV", "c_flank": "G"}]
    results = [
        pred.PeptideResult(
            preds=(pred.Prediction(kind=pred.Kind.proteasome_cleavage, peptide=row["peptide"], score=value),)
        )
        for row, value in zip(rows, [0.7066, None], strict=True)
    ]
    model = SimpleNamespace(predict=lambda peptides, **kwargs: results)
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "mhctools", SimpleNamespace(Pepsickle=lambda **kwargs: model))
    scores = default_mhctools_scorer("pepsickle", rows, [])
    assert scores["VAELVHFLL"]["pepsickle_human_cterm"] == 0.7066
    assert math.isnan(scores["FRPHHLLV"]["pepsickle_human_cterm"])
    assert math.isnan(predictor_scores("netcleave_i", pred.PeptideResult())["netcleave_i"])


def test_mhctools_ranks_scores_affinities_and_alleles_are_paired():
    pred = pytest.importorskip("mhctools.pred")
    a, b = "HLA-A*02:01", "HLA-B*08:01"
    result = pred.PeptideResult(
        preds=(
            pred.Prediction(kind=pred.Kind.pMHC_presentation, allele=a, score=0.8, percentile_rank=1.5),
            pred.Prediction(kind=pred.Kind.pMHC_presentation, allele=b, score=0.7, percentile_rank=0.25),
            pred.Prediction(kind=pred.Kind.pMHC_affinity, allele=a, score=0.9, value=25, percentile_rank=0.1),
            pred.Prediction(kind=pred.Kind.pMHC_affinity, allele=b, score=0.4, value=75, percentile_rank=1.2),
            pred.Prediction(kind=pred.Kind.antigen_processing, score=0.0),
        )
    )
    expected = {
        "mhcflurry_best_allele": b,
        "mhcflurry_pres": 0.7,
        "mhcflurry_pres_pr": 0.25,
        "mhcflurry_proc": 0.0,
        "mhcflurry_ba": 75,
        "mhcflurry_ba_pr": 1.2,
    }
    assert predictor_scores("mhcflurry", result) == expected
    assert predictor_scores("mhcflurry_no_flank", result) == {k + "_no_flank": v for k, v in expected.items()}
    assert predictor_scores("netmhcpan_el", result) == {"netmhcpan_el_pr": 0.25, "netmhcpan_el": 0.7}
    assert predictor_scores("netmhcpan_ba", result) == {"netmhcpan_ba": 25, "netmhcpan_ba_pr": 0.1}
    assert predictor_scores("mhcflurry_wt", result)["mhcflurry_wt_ba"] == 25
    assert predictor_scores("mixmhcpred", result) == {"mixmhcpred_score": 0.7, "mixmhcpred_pr": 0.25}


def test_translation_inputs_survive_planning_and_zero_flanks_are_explicit(tmp_path):
    prio = PrioritizationSpec(
        peptide_transcripts_tsv="mapping.tsv",
        transcript_tpm_tsv="tpm.tsv",
        transcript_translation_tsv="rates.tsv",
        translation_units="linear_translation_rate",
    )
    assert PrioritizationSpec.from_dict(prio.to_dict()) == prio
    assert "mhcflurry" in prio.tier_a_predictors
    assert "mhcflurry_no_flank" not in prio.tier_a_predictors
    case = PatientCase.from_file(EXAMPLES / "case_colo829_local.yaml")
    exp = ExperimentSpec.from_file(EXAMPLES / "experiment_colo829_decoupled.yaml")
    plan = plan_experiment(case, replace(exp, tsamerge_flank_length=0, prioritization=prio), out_dir=tmp_path)
    merge = plan.step_map()[plan.tsamerge_step_id]
    assert "--mhcflurry-no-flanks" in merge.command
    assert merge.command[merge.command.index("--flank-length") + 1] == "0"
    sweep = plan.step_map()["s4b_prioritize_colo829"]
    assert "mhcflurry_no_flank" in sweep.command[sweep.command.index("--tier-a") + 1].split(",")
    metadata = plan.to_tsamerge_manifest()["runs"][0]["metadata"]
    entry = next(csv.DictReader(plan.to_tsamerge_tsv().splitlines(), delimiter="\t"))
    assert metadata == json.loads(entry["metadata_json"])
    assert metadata["post_merge_translation_units"] == "linear_translation_rate"
    step = plan.step_map()["s4a_rna_harmonize_colo829"]
    assert step.command[step.command.index("--translation-units") + 1] == "linear_translation_rate"
    assert step.input_files["transcript_translation_tsv"] == "rates.tsv"
    assert step.input_files["peptide_transcripts_tsv"] == "mapping.tsv"
    with pytest.raises(ValueError, match="translation_units"):
        PrioritizationSpec(
            transcript_translation_tsv="rates.tsv", translation_units="linear_mean_ribosome_load"
        )


@pytest.mark.parametrize(
    "units,expected",
    [
        ("ln_translation_efficiency", math.e),
        ("log2_translation_efficiency", 2),
        ("linear_translation_rate", 1),
        ("ln_compositional_regression_residual", math.e),
        ("relative_translation_weight", 1),
    ],
)
def test_topiary_uses_explicit_units_and_preserves_proteomics(units, expected):
    pytest.importorskip("topiary", minversion="6.49.0")
    transcript = "ENST00000383303"
    row = annotate_protein_synthesis(
        [{"peptide": "FRPHHLLV", "protein_abundance": 0.0}],
        peptide_transcripts={"FRPHHLLV": [transcript]},
        transcript_translation={transcript: 1.0},
        translation_units=units,
        transcript_tpm=pd.DataFrame(
            {"transcript_id": [transcript], "transcript_tpm": [3.0], "alt_tpm": [0.25]}
        ),
    )[0]
    assert row["peptide_tpm"] == 3 and row["protein_abundance"] == 0
    assert row["translation_units"] == units
    if units in {"ln_compositional_regression_residual", "relative_translation_weight"}:
        assert row["relative_protein_synthesis_rate"] == pytest.approx(3 * expected)
        assert "protein_synthesis_rate" not in row and "alt_protein_synthesis_rate" not in row
    else:
        assert row["protein_synthesis_rate"] == pytest.approx(3 * expected)
        assert row["alt_protein_synthesis_rate"] == pytest.approx(0.25 * expected)
        assert "relative_protein_synthesis_rate" not in row


def test_rna_cli_without_transcript_rna_preserves_missing_rates(tmp_path):
    pytest.importorskip("topiary", minversion="6.49.0")
    candidates = write_tsv_records(
        [{"peptide": "FRPHHLLV", "transcript_id": "ENST00000383303", "protein_abundance": None}],
        tmp_path / "candidates.tsv",
    )
    rates = write_tsv_records(
        [{"transcript_id": "ENST00000383303", "log2_translation_efficiency": 1.0}],
        tmp_path / "rates.tsv",
    )
    assert (
        main(
            [
                "rna-harmonize",
                "--candidates",
                str(candidates),
                "-o",
                str(tmp_path),
                "--transcript-translation",
                str(rates),
                "--translation-units",
                "log2_translation_efficiency",
            ]
        )
        == 0
    )
    row = load_tsv_records(tmp_path / "candidates_rna_harmonized.tsv")[0]
    assert row["peptide_tpm"] == row["protein_synthesis_rate"] == row["protein_abundance"] == ""
    assert float(row["translation_rate"]) == 2.0


def test_default_mhcflurry_adapter_separates_flank_modes_and_wild_type(monkeypatch):
    calls = []
    row = {"peptide": "VAELVHFLL", "wt_peptide": "VAELVHFAL", "n_flank": "LSRK", "c_flank": "LKYRAR"}
    allele = "HLA-A*02:01"
    affinity = SimpleNamespace(value=75, percentile_rank=1.2)

    def predict(peptides, **kwargs):
        calls.append((peptides, kwargs))
        return [
            SimpleNamespace(
                peptide=peptides[0],
                best_presentation_by_rank=SimpleNamespace(allele=allele, score=0.8, percentile_rank=0.25),
                processing=SimpleNamespace(score=0.6),
                filter=lambda kind, allele: [affinity],
                best_by_value=lambda kind: affinity,
            )
        ]

    model = SimpleNamespace(predict=predict)
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "mhctools", SimpleNamespace(MHCflurry=lambda alleles: model))
    flanked = default_mhctools_scorer("mhcflurry", [row], [allele])[row["peptide"]]
    unflanked = default_mhctools_scorer("mhcflurry_no_flank", [row], [allele])[row["peptide"]]
    wt = default_mhctools_scorer("mhcflurry_wt", [row], [allele])[row["peptide"]]
    assert flanked["mhcflurry_pres_pr"] == 0.25
    assert unflanked["mhcflurry_pres_pr_no_flank"] == 0.25
    assert wt["mhcflurry_wt_ba"] == 75
    assert calls == [
        ([row["peptide"]], {"n_flanks": ["LSRK"], "c_flanks": ["LKYRAR"]}),
        ([row["peptide"]], {}),
        ([row["wt_peptide"]], {}),
    ]


def test_oncoref_unavailable_matrix_does_not_hide_incompatible_scale(monkeypatch):
    def lookup(cohort):
        if cohort == "MTC":
            raise ValueError("MTC lacks a comparable linear TPM source")
        raise ValueError("per-sample matrix isn't cached")

    monkeypatch.setitem(sys.modules, "oncoref", SimpleNamespace(cohort_expression_proxy=lookup))
    assert load_oncoref_quantiles("BRCA") == {}
    with pytest.raises(ValueError, match="linear TPM"):
        load_oncoref_quantiles("MTC")


def test_old_tables_cannot_silently_bypass_rna_and_rank_filters():
    from tsarun import score_and_prioritize_candidates

    with pytest.raises(ValueError, match="0.6 RNA columns"):
        harmonize_rna_expression([{"any_alt_reads": 5}])
    with pytest.raises(ValueError, match="0.6 predictor columns"):
        score_and_prioritize_candidates([{"mf_flank_pres_pct": 0.6}])
