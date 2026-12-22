"""Tests for decoupled sequence-vs-prioritization sweeps, RNA harmonization, checkpointed scoring, and greedy selection."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from tsarun.cli import main
from tsarun.planner import plan_experiment, validate_plan_provenance
from tsarun.prioritize import (
    CheckpointedPredictorRunner,
    build_prioritization_sweep_reports,
    filter_peptides_for_predictor,
    score_and_prioritize_candidates,
)
from tsarun.rna import (
    calibrate_rna_library,
    evaluate_rna_gate,
    extend_peptide_flanks_from_proteins,
    harmonize_rna_expression,
    parse_samtools_flagstat,
    write_tsv_records,
)
from tsarun.runners import write_script_bundle
from tsarun.schema import ExperimentSpec, PatientCase, PrioritizationSpec, SelectionSpec
from tsarun.select import SELECTION_STRATEGIES, select_panel, write_selected_panel

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def test_decoupled_experiment_spec_schema_and_validation() -> None:
    colo_exp = ExperimentSpec.from_file(EXAMPLES / "colo829/experiment_colo829_decoupled.yaml")
    assert colo_exp.benchmark_mode == "decoupled"
    assert colo_exp.topiary_output_mode == "fragments"
    assert colo_exp.tsamerge_keep_all_peptides is True
    assert colo_exp.tsamerge_flank_length == 15
    assert colo_exp.prioritization is not None
    assert colo_exp.prioritization.preset == "practical_100pct"
    assert colo_exp.prioritization.rna_gate == "patient_alt_tpm_025"
    assert colo_exp.prioritization.oncoref_quantile == "p80"
    assert colo_exp.prioritization.include_immunogenicity_tier is False
    assert colo_exp.selection is not None
    assert colo_exp.selection.strategy == "submodular_coverage"
    assert colo_exp.selection.budgets == (20, 50, 100)

    # Decoupled defaults automatically enable keep_all_peptides=True and flank_length=15
    auto_dec = ExperimentSpec.from_dict({"name": "auto", "benchmark": {"mode": "decoupled"}})
    assert auto_dec.tsamerge_keep_all_peptides is True
    assert auto_dec.tsamerge_flank_length == 15

    # Standard mode preserves legacy defaults
    std = ExperimentSpec.from_dict({"name": "std"})
    assert std.benchmark_mode == "standard"
    assert std.tsamerge_keep_all_peptides is False
    assert std.tsamerge_flank_length == 5

    # Fail loudly on invalid config values
    with pytest.raises(ValueError, match="benchmark_mode"):
        ExperimentSpec(benchmark_mode="bogus")
    with pytest.raises(ValueError, match="preset"):
        PrioritizationSpec(preset="invalid_preset")
    with pytest.raises(ValueError, match="rna_gate"):
        PrioritizationSpec(rna_gate="unknown_gate")
    with pytest.raises(ValueError, match="oncoref_quantile"):
        PrioritizationSpec(oncoref_quantile="p75")
    with pytest.raises(ValueError, match="strategy"):
        SelectionSpec(strategy="random_pick")
    with pytest.raises(ValueError, match="budgets"):
        SelectionSpec(budgets=(0,))


def test_rna_harmonization_pcr_duplicate_invariance_and_subclonal_lr_rescue() -> None:
    # COLO829-like low-duplicate library (72.5M pairs) vs HCC1395-like 76.4% PCR duplicate library (371.5M raw -> 87.7M dedup)
    fs_colo = parse_samtools_flagstat(
        "145000000 + 0 in total (QC-passed reads + QC-failed reads)\n"
        "145000000 + 0 primary\n"
        "0 + 0 duplicates\n"
        "145000000 + 0 mapped (100.00% : N/A)\n"
        "145000000 + 0 paired in sequencing\n"
        "144000000 + 0 properly paired (99.31% : N/A)\n"
    )
    fs_hcc = parse_samtools_flagstat(
        "743000000 + 0 in total (QC-passed reads + QC-failed reads)\n"
        "743000000 + 0 primary\n"
        "567600000 + 0 duplicates\n"
        "743000000 + 0 mapped (100.00% : N/A)\n"
        "743000000 + 0 paired in sequencing\n"
        "740000000 + 0 properly paired (99.60% : N/A)\n"
    )
    assert fs_colo.mapped_pairs == 72_500_000
    assert fs_colo.duplicate_rate == 0.0
    assert fs_hcc.mapped_pairs == 371_500_000
    assert abs(fs_hcc.duplicate_rate - 0.76393) < 0.001
    assert fs_hcc.dedup_pairs == 87_700_000

    # Same empirical reads/TPM (~9.5-9.9) despite 5.1x raw read-pair difference
    colo_loci = [
        {"mutation_id": "m1", "gene_tpm": 10.0, "ilmn_tot_reads": 99.0},
        {"mutation_id": "m2", "gene_tpm": 20.0, "ilmn_tot_reads": 198.0},
        {"mutation_id": "m3", "gene_tpm": 50.0, "ilmn_tot_reads": 496.0},
    ]
    hcc_loci = [
        {"mutation_id": "h1", "gene_tpm": 10.0, "ilmn_tot_reads": 94.5},
        {"mutation_id": "h2", "gene_tpm": 20.0, "ilmn_tot_reads": 189.0},
        {"mutation_id": "h3", "gene_tpm": 50.0, "ilmn_tot_reads": 472.5},
    ]
    cal_colo = calibrate_rna_library(colo_loci, sample_id="COLO829", flagstat=fs_colo)
    cal_hcc = calibrate_rna_library(hcc_loci, sample_id="HCC1395", flagstat=fs_hcc)
    assert abs(cal_colo.median_reads_per_tpm - 9.9) < 0.05
    assert abs(cal_hcc.median_reads_per_tpm - 9.45) < 0.05
    assert 0.19 <= cal_colo.alt_reads_gt1_equiv_alt_tpm <= 0.22
    assert 0.19 <= cal_hcc.alt_reads_gt1_equiv_alt_tpm <= 0.22

    # Realistic subclonal RING1 (3.4% RNA VAF, alt_TPM=0.35), PacBio-only STK3 frameshift (0 ILMN, 196 PB), and unexpressed decoy
    candidates = [
        {
            "peptide": "FRPHHLLV",
            "gene": "RING1",
            "mutation_id": "RING1_SNV",
            "protein_id": "P_RING1",
            "n_flank": "AAAAA",
            "c_flank": "CCCCC",
        },
        {
            "peptide": "STKTHREEFS",
            "gene": "STK3",
            "mutation_id": "STK3_FS",
            "protein_id": "P_STK3",
            "n_flank": "NNNNN",
            "c_flank": "DDDDD",
        },
        {
            "peptide": "SILENTPEP",
            "gene": "SILENT",
            "mutation_id": "SILENT_SNV",
            "protein_id": "P_SILENT",
            "n_flank": "QQQQQ",
            "c_flank": "EEEEE",
        },
    ]
    proteins = {
        "P_RING1": "MMMMMMMMMMAAAAAF" + "RPHHLLV" + "CCCCCTTTTTTTTTTTTTTT",  # exact 15-aa context around FRPHHLLV
        "P_STK3": "GGGGGGGGGGNNNNN" + "STKTHREEFS" + "DDDDDKKKKKKKKKKKKKKK",
    }
    extended = extend_peptide_flanks_from_proteins(candidates, proteins, flank_length=15)
    assert len(extended[0]["n_flank"]) == 15
    assert len(extended[0]["c_flank"]) == 15
    assert extended[0]["n_flank"].endswith("AAAAA")
    assert extended[0]["c_flank"].startswith("CCCCC")

    annotated, _cal = harmonize_rna_expression(
        candidates,
        sample_id="HCC1395",
        gene_tpm_by_gene={"RING1": 10.3, "STK3": 15.0, "SILENT": 0.05},
        ilmn_support={"RING1_SNV": (3.4, 100.0), "STK3_FS": (0.0, 0.0), "SILENT_SNV": (0.0, 10.0)},
        lr_support={"STK3_FS": 196.0},
        oncoref_quantiles={
            "RING1": {"p50": 14.0, "p80": 22.0},
            "STK3": {"p50": 11.9, "p80": 16.9},
            "SILENT": {"p50": 0.0, "p80": 0.1},
        },
        flagstat=fs_hcc,
        proteins_by_id=proteins,
        flank_length=15,
    )
    by_pep = {r["peptide"]: r for r in annotated}

    # RING1 subclonal hit: alt_TPM ~= 0.35 -> passes alt_TPM >= 0.25, fails >= 0.50
    assert abs(by_pep["FRPHHLLV"]["alt_tpm"] - 0.3502) < 0.01
    assert evaluate_rna_gate(by_pep["FRPHHLLV"], "patient_alt_tpm_025") is True
    assert evaluate_rna_gate(by_pep["FRPHHLLV"], "patient_alt_tpm_025", min_alt_tpm=0.50) is False

    # STK3 PacBio-only hit: 0 ILMN reads, rescued by 196 PacBio reads into alt_TPM and any_alt_reads!
    assert by_pep["STKTHREEFS"]["ilmn_alt_reads"] == 0.0
    assert by_pep["STKTHREEFS"]["lr_alt_reads"] == 196.0
    assert by_pep["STKTHREEFS"]["any_alt_reads"] == 196.0
    assert by_pep["STKTHREEFS"]["alt_tpm"] > 1.0
    assert evaluate_rna_gate(by_pep["STKTHREEFS"], "patient_alt_tpm_025") is True
    assert evaluate_rna_gate(by_pep["STKTHREEFS"], "patient_any_alt_gt1") is True

    # DNA-only OncoRef p80 >= 2.0 keeps both hits and drops SILENT
    assert evaluate_rna_gate(by_pep["FRPHHLLV"], "oncoref_p80_2") is True
    assert evaluate_rna_gate(by_pep["STKTHREEFS"], "oncoref_p80_2") is True
    assert evaluate_rna_gate(by_pep["SILENTPEP"], "oncoref_p80_2") is False
    assert evaluate_rna_gate(by_pep["SILENTPEP"], "patient_alt_tpm_025") is False


def test_two_tier_checkpointed_scorer_guards_flank_safety_and_resume(tmp_path: Path) -> None:
    alleles = ("HLA-A*01:01", "HLA-B*08:01", "HLA-C*03:04", "HLA-C*07:06")
    rows = [
        {
            "peptide": "FRPHHLLV",  # 8-mer, missing/short C-flank (len 1 -> flank-safe NaN!)
            "n_flank": "AAAAA",
            "c_flank": "G",
            "wt_peptide": "FRPHHLLA",
            "alt_tpm": 0.35,
            "gene_tpm": 10.3,
            "mutation_id": "RING1",
            "source_runs": "nextneopi,isovar",
        },
        {
            "peptide": "STRONGNINE",  # 10-mer, full 15-aa flanks
            "n_flank": "A" * 15,
            "c_flank": "C" * 15,
            "wt_peptide": "STRONGNINA",
            "alt_tpm": 4.2,
            "gene_tpm": 25.0,
            "mutation_id": "BRAF",
            "source_runs": "varcode,isovar",
        },
        {
            "peptide": "FIFTEENMERPEPTI",  # 15-mer (excluded from MixMHCpred <=14, DeepImmuno 9-10, Calis <=11)
            "n_flank": "A" * 15,
            "c_flank": "C" * 15,
            "wt_peptide": "",
            "alt_tpm": 2.0,
            "gene_tpm": 12.0,
            "mutation_id": "CDKN2A",
            "source_runs": "exacto",
        },
    ]

    # Verify predictor allele, length, WT, and flank-safe C-flank guards
    mix_rows, mix_alleles = filter_peptides_for_predictor(rows, "mixmhcpred", alleles)
    assert len(mix_rows) == 2  # excludes 15-mer
    assert "HLA-C*07:06" not in mix_alleles

    n4_rows, n4_alleles = filter_peptides_for_predictor(rows, "netmhc4", alleles)
    assert "HLA-C*03:04" not in n4_alleles
    assert "HLA-C*07:06" not in n4_alleles

    pep_rows, _ = filter_peptides_for_predictor(rows, "pepsickle", alleles)
    assert [r["peptide"] for r in pep_rows] == ["STRONGNINE", "FIFTEENMERPEPTI"]  # short c_flank excluded!

    nc_rows, _ = filter_peptides_for_predictor(rows, "netcleave_i", alleles)
    assert [r["peptide"] for r in nc_rows] == ["STRONGNINE", "FIFTEENMERPEPTI"]

    di_rows, _ = filter_peptides_for_predictor(rows, "deepimmuno", alleles)
    assert [r["peptide"] for r in di_rows] == ["STRONGNINE"]  # 9-10m only

    ng_rows, _ = filter_peptides_for_predictor(rows, "neoaggbm", alleles)
    assert [r["peptide"] for r in ng_rows] == ["FRPHHLLV", "STRONGNINE"]  # requires paired WT + 8-11m

    # Verify two-tier checkpointed runner + resume from cache without recomputing
    call_log: list[tuple[str, list[str]]] = []

    def fake_scorer(pred_name: str, elig: Any, _sup_alleles: Any) -> dict[str, dict[str, Any]]:
        peps = [r["peptide"] for r in elig]
        call_log.append((pred_name, peps))
        if pred_name == "mhcflurry_flank":
            return {
                "FRPHHLLV": {"mf_flank_pres_pct": 0.16, "mf_flank_proc": 0.8},
                "STRONGNINE": {"mf_flank_pres_pct": 0.40, "mf_flank_proc": 0.7},
                "FIFTEENMERPEPTI": {"mf_flank_pres_pct": 8.0, "mf_flank_proc": 0.2},  # fails <=3% screen!
            }
        if pred_name == "netmhcpan42_el":
            return {p: {"nmp42_el_pct": 0.5 if p != "FIFTEENMERPEPTI" else 9.0} for p in peps}
        if pred_name == "pepsickle":
            return {p: {"pepsickle_human_cterm": 0.7} for p in peps}
        if pred_name == "netcleave_i":
            return {p: {"netcleave_i_score": 0.65} for p in peps}
        if pred_name == "bigmhc_el":
            return {p: {"bigmhc_el_score": 0.92} for p in peps}
        if pred_name == "calis":
            return {p: {"calis_score": 0.1 if p == "FRPHHLLV" else 0.9} for p in peps}
        return {}

    runner = CheckpointedPredictorRunner(tmp_path / "ckpt", scorer_fn=fake_scorer)
    scored, st1 = runner.run_two_tier_sweep(
        rows,
        alleles,
        tier_a_predictors=("mhcflurry_flank", "netmhcpan42_el", "pepsickle", "calis"),
        tier_b_predictors=("netcleave_i",),
        heavy_predictors=("bigmhc_el",),
        tier_b_screen_pct=3.0,
        heavy_screen_pct=1.0,
    )
    assert all(v == "computed" for v in st1.values())
    # Tier-B & Heavy only received the <=3% / <=1% screened peptides (NOT FIFTEENMERPEPTI at 8.0%)
    by_call = dict(call_log)
    assert by_call["netcleave_i"] == ["STRONGNINE"]  # FRPHHLLV short c_flank excluded + FIFTEENMERPEPTI >3% excluded
    assert by_call["bigmhc_el"] == ["FRPHHLLV", "STRONGNINE"]

    by_pep = {r["peptide"]: r for r in scored}
    assert math.isnan(by_pep["FRPHHLLV"]["pepsickle_human_cterm"])  # short c_flank -> NaN, NEVER 0.0!

    # Second run resumes from checkpoints with 0 new scorer calls!
    call_log.clear()
    _scored2, st2 = runner.run_two_tier_sweep(
        rows,
        alleles,
        tier_a_predictors=("mhcflurry_flank", "netmhcpan42_el", "pepsickle", "calis"),
        tier_b_predictors=("netcleave_i",),
        heavy_predictors=("bigmhc_el",),
    )
    assert call_log == []
    assert all(v == "cached" for v in st2.values())

    # Flank-safe gating keeps FRPHHLLV (NaN cleavage treated as neutral!) AND immunogenicity never alters priority_score
    ranked_pres = score_and_prioritize_candidates(scored, preset="practical_100pct", include_immunogenicity_tier=False)
    ranked_imm = score_and_prioritize_candidates(scored, preset="practical_100pct", include_immunogenicity_tier=True)
    pres_map = {r["peptide"]: r for r in ranked_pres}
    imm_map = {r["peptide"]: r for r in ranked_imm}
    assert pres_map["FRPHHLLV"]["pass_practical_100pct"] is True
    assert "immunogenicity_score" not in pres_map["FRPHHLLV"]
    assert "immunogenicity_score" in imm_map["FRPHHLLV"]
    assert pres_map["FRPHHLLV"]["priority_score"] == imm_map["FRPHHLLV"]["priority_score"]
    assert pres_map["STRONGNINE"]["priority_score"] == imm_map["STRONGNINE"]["priority_score"]

    # Sweep report generation with MS truth
    reports = build_prioritization_sweep_reports(
        ranked_pres,
        ms_truth_peptides=["FRPHHLLV", "STRONGNINE"],
        out_dir=tmp_path / "reports",
    )
    assert (tmp_path / "reports/part1_sequence_identification.tsv").is_file()
    assert (tmp_path / "reports/part2_threshold_matrix.tsv").is_file()
    assert (tmp_path / "reports/part2_100pct_sensitivity.tsv").is_file()
    assert len(reports["part2_100pct_sensitivity.tsv"]) >= 2


def test_greedy_panel_selection_all_five_strategies_and_determinism(tmp_path: Path) -> None:
    alleles = ("HLA-A*01:01", "HLA-B*08:01", "HLA-C*03:04", "HLA-C*07:06")
    # Build realistic pool where top 8 scores come from 1 mutation on 1 allele (stress-testing diversity strategies!)
    pool: list[dict[str, Any]] = []
    for i in range(8):
        pool.append(
            {
                "peptide": f"DOMMUTPEP{i}",
                "mutation_id": "MUT_DOMINANT",
                "best_allele": "HLA-A*01:01",
                "variant_class": "SNV",
                "priority_score": 10.0 - 0.05 * i,
            }
        )
    # Diverse SNVs across all 4 alleles
    for j in range(12):
        pool.append(
            {
                "peptide": f"SNVPEP{j:02d}AA",
                "mutation_id": f"SNV_MUT_{j}",
                "best_allele": alleles[j % 4],
                "variant_class": "SNV",
                "priority_score": 8.0 - 0.1 * j,
            }
        )
    # Non-SNV frameshifts & fusions across alleles
    for k in range(6):
        pool.append(
            {
                "peptide": f"FSFUSPEP{k}A",
                "mutation_id": f"FS_MUT_{k}",
                "best_allele": alleles[k % 4],
                "variant_class": "frameshift" if k % 2 == 0 else "fusion",
                "priority_score": 7.5 - 0.1 * k,
            }
        )

    results = {}
    for strat in SELECTION_STRATEGIES:
        picked, sc = select_panel(
            pool,
            budget=12,
            strategy=strat,
            alleles=alleles,
            max_per_mutation=2,
            nonsnv_quota=0.25,
            ms_truth_peptides=["DOMMUTPEP0", "FSFUSPEP0A"],
        )
        assert len(picked) == 12
        # Determinism check: identical re-run gives exact same peptide order
        picked2, _sc2 = select_panel(pool, budget=12, strategy=strat, alleles=alleles, max_per_mutation=2, nonsnv_quota=0.25)
        assert [r["peptide"] for r in picked] == [r["peptide"] for r in picked2]
        results[strat] = (picked, sc)

    # 1. global_topk over-concentrates on MUT_DOMINANT (8 peptides from 1 mutation!)
    _, sc_top = results["global_topk"]
    assert sc_top.unique_mutations == 5

    # 2. mut_cap strictly limits every mutation to <= 2 peptides
    picked_mc, sc_mc = results["mut_cap"]
    mut_cnts: dict[str, int] = {}
    for r in picked_mc:
        mut_cnts[r["mutation_id"]] = mut_cnts.get(r["mutation_id"], 0) + 1
    assert max(mut_cnts.values()) <= 2
    assert sc_mc.unique_mutations > sc_top.unique_mutations

    # 3. allele_round_robin achieves balanced representation across all 4 HLA alleles
    _, sc_rr = results["allele_round_robin"]
    assert sc_rr.min_peptides_per_allele == 3
    assert sc_rr.allele_entropy_bits == pytest.approx(2.0, abs=1e-4)

    # 4. class_stratified satisfies 25% non-SNV quota (3/12 non-SNV)
    _, sc_cs = results["class_stratified"]
    assert sc_cs.nonsnv_count >= 3
    assert sc_cs.nonsnv_fraction >= 0.25

    # 5. submodular_coverage beats global_topk on unique mutations, HLA balance, and non-SNV diversity
    picked_sub, sc_sub = results["submodular_coverage"]
    assert sc_sub.unique_mutations >= 10
    assert sc_sub.min_peptides_per_allele >= 2
    assert sc_sub.allele_entropy_bits > sc_top.allele_entropy_bits
    assert sc_sub.nonsnv_count >= 2
    assert sc_sub.ms_hits_recovered == 2

    # Clean FASTA headers (no spaces or parentheses)
    tsv_p, fa_p, sc_p = write_selected_panel(picked_sub, sc_sub, tmp_path / "panels", prefix="test_k12")
    assert tsv_p.is_file() and fa_p.is_file() and sc_p.is_file()
    for line in fa_p.read_text(encoding="utf-8").splitlines():
        if line.startswith(">"):
            assert " " not in line and "(" not in line and ")" not in line


def test_decoupled_cli_and_colo829_hcc1395_end_to_end_integration(tmp_path: Path) -> None:
    # 1. Plan both COLO829 and HCC1395 decoupled benchmarks cleanly without breaking existing workflows
    for name, case_rel, exp_rel in (
        ("COLO829", "colo829/case_colo829_local.yaml", "colo829/experiment_colo829_decoupled.yaml"),
        ("HCC1395", "hcc1395/case_hcc1395_local.yaml", "hcc1395/experiment_hcc1395_decoupled.yaml"),
    ):
        case = PatientCase.from_file(EXAMPLES / case_rel)
        exp = ExperimentSpec.from_file(EXAMPLES / exp_rel)
        out_dir = tmp_path / name.lower()
        plan = plan_experiment(case, exp, out_dir=out_dir)
        assert validate_plan_provenance(plan, case) == []

        # Decoupled mode strips baked-in RNA cutoffs from runs.json so Stage-4a/4b applies them uniformly
        for run in plan.tsa_runs:
            assert run.min_rna_depth is None
            assert run.min_rna_vaf is None
            assert run.min_gene_expression is None

        by_id = plan.step_map()
        tsm_step = by_id[plan.tsamerge_step_id]
        assert "--keep-all-peptides" in tsm_step.shell_command
        assert "--mhcflurry-use-flanks" in tsm_step.shell_command

        rna_sid = f"s4a_rna_harmonize_{name.lower()}"
        prio_sid = f"s4b_prioritize_{name.lower()}"
        sel_sid = f"s4c_select_{name.lower()}"
        assert rna_sid in by_id and by_id[rna_sid].depends_on == (plan.tsamerge_step_id,)
        assert prio_sid in by_id and by_id[prio_sid].depends_on == (rna_sid,)
        assert sel_sid in by_id and by_id[sel_sid].depends_on == (prio_sid,)

        summary = write_script_bundle(plan, out_dir=out_dir, case=case)
        assert summary.ok
        assert Path(summary.runs_json).is_file()

    # 2. Execute live CLI rna-harmonize -> prioritize (--skip-scoring) -> select on cached candidate TSV
    work = tmp_path / "live_cli"
    cand_tsv = write_tsv_records(
        [
            {
                "peptide": "FRPHHLLV",
                "gene": "RING1",
                "mutation_id": "RING1_p.R10L",
                "variant_class": "SNV",
                "best_allele": "HLA-B*08:01",
                "protein_id": "P1",
                "n_flank": "AAAAA",
                "c_flank": "CCCCC",
                "gene_tpm": 10.3,
                "ilmn_alt_reads": 3.4,
                "ilmn_tot_reads": 100.0,
                "mf_flank_pres_pct": 0.16,
                "nmp42_el_pct": 0.45,
                "source_runs": "isovar_ilmn,lens",
            },
            {
                "peptide": "STKTHREEFS",
                "gene": "STK3",
                "mutation_id": "STK3_fs",
                "variant_class": "frameshift",
                "best_allele": "HLA-A*01:01",
                "protein_id": "P2",
                "n_flank": "NNNNN",
                "c_flank": "DDDDD",
                "gene_tpm": 15.0,
                "ilmn_alt_reads": 0.0,
                "ilmn_tot_reads": 0.0,
                "lr_alt_reads": 196.0,
                "mf_flank_pres_pct": 0.22,
                "nmp42_el_pct": 0.80,
                "source_runs": "exacto_pacbio",
            },
        ],
        work / "COLO829_clean_peptides.tsv",
    )
    prot_tsv = write_tsv_records(
        [
            {"protein_id": "P1", "sequence": "TTTTTTTTTTAAAAAFRPHHLLVCCCCCGGGGGGGGGG"},
            {"protein_id": "P2", "sequence": "MMMMMMMMMMNNNNNSTKTHREEFSDDDDDKKKKKKKKKK"},
        ],
        work / "COLO829_clean_proteins.tsv",
    )
    truth_txt = work / "ms_truth.txt"
    truth_txt.write_text("FRPHHLLV\nSTKTHREEFS\n", encoding="utf-8")

    assert (
        main(
            [
                "rna-harmonize",
                "--candidates",
                str(cand_tsv),
                "--proteins",
                str(prot_tsv),
                "--sample-id",
                "COLO829",
                "--flank-length",
                "15",
                "-o",
                str(work / "rna"),
                "--json",
            ]
        )
        == 0
    )
    assert (work / "rna/rna_library_calibration.json").is_file()

    assert (
        main(
            [
                "prioritize",
                "--candidates",
                str(work / "rna/COLO829_rna_harmonized.tsv"),
                "--sample-id",
                "COLO829",
                "--preset",
                "practical_100pct",
                "--rna-gate",
                "patient_alt_tpm_025",
                "--skip-scoring",
                "--ms-truth",
                str(truth_txt),
                "-o",
                str(work / "prio"),
                "--json",
            ]
        )
        == 0
    )
    assert (work / "prio/part1_sequence_identification.tsv").is_file()
    assert (work / "prio/part2_threshold_matrix.tsv").is_file()
    assert (work / "prio/part2_100pct_sensitivity.tsv").is_file()

    assert (
        main(
            [
                "select",
                "--candidates",
                str(work / "prio/COLO829_prioritized.tsv"),
                "--strategy",
                "submodular_coverage",
                "--budgets",
                "2",
                "--alleles",
                "HLA-A*01:01,HLA-B*08:01",
                "--ms-truth",
                str(truth_txt),
                "-o",
                str(work / "sel"),
                "--json",
            ]
        )
        == 0
    )
    sc = json.loads((work / "sel/panel_submodular_coverage_K2_scorecard.json").read_text(encoding="utf-8"))
    assert sc["n_selected"] == 2
    assert sc["unique_mutations"] == 2
    assert sc["ms_hits_recovered"] == 2
