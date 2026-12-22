"""Tests for cached-output discovery, pipeline/version sniffing, and --reuse-cache integration."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from tsarun.cli import main
from tsarun.planner import plan_experiment
from tsarun.schema import ExperimentSpec, PatientCase
from tsarun.sniff import sniff_cached_outputs, sniff_file


def test_sniff_directory_and_file_level_versions_and_schemas(tmp_path: Path) -> None:
    root = tmp_path / "cached_pipelines"
    root.mkdir()

    # 1. nf-core/epitopeprediction directory with exact software_mqc_versions.yml
    nf_ep = root / "nfcore_epitopeprediction"
    (nf_ep / "pipeline_info").mkdir(parents=True)
    (nf_ep / "epytope").mkdir(parents=True)
    (nf_ep / "pipeline_info" / "nf_core_epitopeprediction_software_mqc_versions.yml").write_text(
        "EPYTOPE_VARIANT_PREDICTION:\n  epytope: 3.3.1\nWorkflow:\n  nf-core/epitopeprediction: v3.1.1-g48f2eaa\n  Nextflow: 25.10.4\n",
        encoding="utf-8",
    )
    (nf_ep / "COLO829_nfcore_epitopeprediction.tsv").write_text("sequence\tallele\nGLATEKSRW\tA*01:01\n", encoding="utf-8")
    (nf_ep / "epytope" / "COLO829.fasta").write_text(">p1\nGLATEKSRWSG\n", encoding="utf-8")

    # 2. nextNEOpi directory with Documentation/pipeline_report.txt + logs/.nextflow.log
    nnp = root / "nextneopi" / "COLO829"
    (nnp / "Documentation").mkdir(parents=True)
    (nnp / "logs").mkdir(parents=True)
    (nnp / "Documentation" / "pipeline_report.txt").write_text(
        " - Pipeline Name: icbi/nextNEOpi\n - Pipeline Version: 1.0\n",
        encoding="utf-8",
    )
    (nnp / "logs" / ".nextflow.log").write_text(
        "Dec-09 INFO nextflow.cli.CmdRun - N E X T F L O W  ~  version 22.10.8\n"
        "Dec-09 INFO nextflow.cli.CmdRun - Launching `/work/nextNEOpi.nf` [run] DSL1 - revision: 3121f618db\n",
        encoding="utf-8",
    )

    # 3. ScanNeo2 directory with .snakemake/log
    scn = root / "scanneo2" / "COLO829_full_rna"
    (scn / "prioritization" / "custom").mkdir(parents=True)
    (scn / ".snakemake" / "log").mkdir(parents=True)
    (scn / ".snakemake" / "log" / "run.snakemake.log").write_text("Running snakemake v8.14.0\n", encoding="utf-8")
    (scn / "prioritization" / "custom" / "custom_mhc-I_neoepitopes.txt").write_text(
        "mt_epitope_seq\tvar_type\tsource\nGLATEKSRW\tSNV\tcustom\n",
        encoding="utf-8",
    )

    # 4. Vaxrank directory with run_summary.txt + manifest.json + peptides CSV
    vax = root / "vaxrank" / "COLO829"
    (vax / "peptide").mkdir(parents=True)
    (vax / "peptide" / "manifest.json").write_text("[]\n", encoding="utf-8")
    (vax / "run_summary.txt").write_text(
        "Vaxrank run summary\npatient=COLO829, reference=GRCh38, annotation=ensembl:115\n",
        encoding="utf-8",
    )
    (vax / "COLO829_vaxrank_peptides.csv").write_text("gene,peptide,mutant_protein_sequence\nBRAF,GLATEKSRW,GLATEKSRWSG\n", encoding="utf-8")

    # 5. Standalone LENS >=1.9, Exacto, pVACseq >=4.0 (auto-paired FASTA), Isovar v1 vs v2, Topiary v6 gzipped predictions
    (root / "COLO829.lens.base_report.tsv").write_text(
        "candidate_id\tpeptide\tpep_context\tantigen_source\terv_orf_id\nC1\tGLATEKSRW\tGLATEKSRWSG\tSNV\tNA\n",
        encoding="utf-8",
    )
    (root / "COLO829_antigen_prediction_proteoform_list.tsv").write_text(
        "proteoform_id\tamino_acid_sequence\tis_mutant_proteoform\thas_somatic_dna_variant\tmutant_amino_acid_segments\n"
        "1\tGLATEKSRWSG\ttrue\ttrue\t5:5\n",
        encoding="utf-8",
    )
    (root / "COLO829.full_proteins.fasta").write_text(">MT.1\nGLATEKSRWSG\n", encoding="utf-8")
    (root / "COLO829.MHC_I.all_epitopes.tsv").write_text(
        "Chromosome\tHGVSp\tHLA Allele\tPeptide Length\tMT Epitope Seq\tMANE Select\tTranscript CDS Flags\n"
        "chr7\tp.V600E\tHLA-A*01:01\t9\tGLATEKSRW\tTrue\tNone\n",
        encoding="utf-8",
    )
    (root / "COLO829_isovar_v1107.csv").write_text(
        "variant,overlapping_gene_names,num_total_reads,num_alt_reads\nchr7:140753336,BRAF,20,10\n",
        encoding="utf-8",
    )
    (root / "COLO829_isovar_v2.csv").write_text(
        "variant,amino_acids,mutation_start_idx,num_supporting_reads\nchr7:140753336,GLATEKSRWSG,5,10\n",
        encoding="utf-8",
    )
    with gzip.open(root / "COLO829_topiary_predictions.csv.gz", "wt", encoding="utf-8") as fh:
        fh.write(
            "sample_name,peptide,fragment_id,prediction_method_name,predictor_version,allele,percentile_rank,measurement_context,software_version,weights_sha256\n"
            "COLO829,GLATEKSRW,f1,mhcflurry,2.5.45+release-2.3.0,HLA-A*01:01,0.4,{},2.5.45,abc\n"
        )

    # 6. SMaHT truthset VCF vs DeepSomatic VCF
    (root / "COLO829_somatic_pass.vep.vcf").write_text(
        '##fileformat=VCFv4.2\n##FILTER=<ID=PASS,Description="SMaHT COLO829 PASS">\n'
        '##INFO=<ID=CSQ,Number=.,Type=String,Description="Format: Allele">\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n',
        encoding="utf-8",
    )
    (root / "COLO829_deepsomatic.vcf").write_text(
        "##fileformat=VCFv4.2\n##source=DeepSomatic_1.8.0\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n",
        encoding="utf-8",
    )

    rep = sniff_cached_outputs(root, sample_id="COLO829")
    by_pid: dict[str, list[object]] = {}
    for a in rep.artifacts:
        by_pid.setdefault(a.pipeline_id, []).append(a)

    # Verify exact versions & schema inferences
    nf_hit = next(a for a in rep.artifacts if a.pipeline_id == "nf-core/epitopeprediction")
    assert nf_hit.pipeline_version == "v3.1.1-g48f2eaa"
    assert nf_hit.version_confidence == "exact"
    assert nf_hit.engine_version == "Nextflow 25.10.4"
    assert nf_hit.tool_versions["epytope"] == "3.3.1"
    assert nf_hit.metadata_file.endswith("COLO829.fasta")

    nnp_hit = next(a for a in rep.artifacts if a.pipeline_id == "nextneopi")
    assert nnp_hit.pipeline_version == "1.0 (rev 3121f618db)"
    assert nnp_hit.version_confidence == "exact"
    assert nnp_hit.engine_version == "Nextflow 22.10.8"

    scn_hit = next(a for a in rep.artifacts if a.pipeline_id == "scanneo2")
    assert scn_hit.engine_version == "Snakemake 8.14.0"

    vax_hit = next(a for a in rep.artifacts if a.pipeline_id == "vaxrank")
    assert vax_hit.path.endswith("COLO829_vaxrank_peptides.csv")
    assert vax_hit.pipeline_version.startswith(">=3.0")
    assert vax_hit.tool_versions["ensembl"] == "115"

    lens_hit = next(a for a in rep.artifacts if a.pipeline_id == "lens")
    assert ">=1.9" in lens_hit.pipeline_version
    assert lens_hit.version_confidence == "inferred_schema"

    pvac_hit = next(a for a in rep.artifacts if a.pipeline_id == "pvactools")
    assert ">=4.0" in pvac_hit.pipeline_version
    assert pvac_hit.path.endswith("COLO829.full_proteins.fasta")
    assert pvac_hit.metadata_file.endswith("COLO829.MHC_I.all_epitopes.tsv")

    iso_hits = [a for a in rep.artifacts if a.pipeline_id == "isovar"]
    assert {a.pipeline_version for a in iso_hits} == {"1.10.7", ">=2.0 (v2 protein-sequences schema)"}

    top_hit = next(a for a in rep.artifacts if a.pipeline_id == "topiary")
    assert top_hit.pipeline_version == ">=6.0 (v6 prediction schema)"
    assert top_hit.tool_versions["mhcflurry"] == "2.5.45+release-2.3.0"

    truth_vcf = next(a for a in rep.artifacts if a.path.endswith("COLO829_somatic_pass.vep.vcf"))
    assert truth_vcf.data_source == "SMaHT_DAC_truthset"
    assert truth_vcf.artifact_role == "vep_vcf"

    ds_vcf = next(a for a in rep.artifacts if a.path.endswith("COLO829_deepsomatic.vcf"))
    # Single-caller DeepSomatic VCF without wrapper logs must NOT guess a single wrapper workflow!
    assert ds_vcf.pipeline_id == "unknown"
    assert ds_vcf.pipeline_version == "deepsomatic 1.8.0"
    assert ds_vcf.version_confidence == "exact"
    assert {"magnetar", "nf-core/pacsomatic", "hifi-somatic-wdl", "nexus-lr"} <= set(ds_vcf.candidate_pipelines)
    assert any(w.code == "AMBIGUOUS_WRAPPER_PIPELINE" and "deepsomatic 1.8.0" in w.message for w in rep.sanity_warnings)
    # Duplicate Isovar versions in same dir emit DUPLICATE_PIPELINE_OUTPUT sanity warning
    assert any(w.code == "DUPLICATE_PIPELINE_OUTPUT" and "isovar" in w.message for w in rep.sanity_warnings)

    # Verify PatientCase.from_cached_dir + planner propagation of pipeline_version into tsamerge runs.json!
    case = PatientCase.from_cached_dir(root, sample_id="COLO829", cancer_type="SKCM")
    assert len(case.precomputed_tsa) >= 9
    plan = plan_experiment(case, ExperimentSpec(name="cached_only", include_precomputed_tsa=True), out_dir=tmp_path / "out")
    manifest = plan.to_tsamerge_manifest()
    by_fmt = {r["format"]: r for r in manifest["runs"]}
    assert by_fmt["nfcore_epitopeprediction"]["metadata"]["pipeline_version"] == "v3.1.1-g48f2eaa"
    assert by_fmt["nextneopi"]["metadata"]["pipeline_version"] == "1.0 (rev 3121f618db)"

    # Verify CLI `tsarun sniff --write-case` and `tsarun plan --reuse-cache`
    written_case = tmp_path / "discovered_case.yaml"
    assert main(["sniff", str(root), "--sample-id", "COLO829", "--write-case", str(written_case), "--format", "markdown"]) == 0
    assert written_case.is_file()

    base_case_path = tmp_path / "base_case.yaml"
    base_case_path.write_text("sample_id: COLO829\ncancer_type: SKCM\n", encoding="utf-8")
    plan_out = tmp_path / "reuse_out"
    assert main(["plan", "--case", str(base_case_path), "--reuse-cache", str(root), "-o", str(plan_out)]) == 0
    reused_manifest = json.loads((plan_out / "COLO829_tsamerge_runs.json").read_text(encoding="utf-8"))
    assert len(reused_manifest["runs"]) >= 9


def test_sniff_topiary_exact_header_and_tsamerge_bundle(tmp_path: Path) -> None:
    frag = tmp_path / "S1_topiary_fragments.tsv"
    frag.write_text(
        "#format=topiary_protein_fragment\n"
        "#topiary_version=6.28.2\n"
        "#orf_method=varcode+oncoref\n"
        "#data_source=SMaHT_DAC_truthset\n"
        "fragment_id\tsource_type\tsequence\tannotations\n"
        "f1\tvariant:varcode+oncoref\tGLATEKSRWSG\t{}\n",
        encoding="utf-8",
    )
    hit = sniff_file(frag)
    assert hit is not None
    assert hit.pipeline_id == "topiary"
    assert hit.pipeline_version == "6.28.2"
    assert hit.version_confidence == "exact"
    assert hit.orf_method == "varcode+oncoref"
    assert hit.data_source == "SMaHT_DAC_truthset"

    bundle = tmp_path / "tsamerge_out"
    bundle.mkdir()
    (bundle / "S1_runs.json").write_text('{"runs": []}\n', encoding="utf-8")
    (bundle / "S1_clean_peptides.tsv").write_text("peptide\nGLATEKSRW\n", encoding="utf-8")
    (bundle / "README.md").write_text("Generated by tsamerge v0.6.14\n", encoding="utf-8")
    b_rep = sniff_cached_outputs(bundle)
    assert len(b_rep.artifacts) == 1
    assert b_rep.artifacts[0].pipeline_id == "tsamerge"
    assert b_rep.artifacts[0].pipeline_version == "0.6.14"
    assert b_rep.artifacts[0].version_confidence == "exact"


def test_sniff_fragpipe_mhcquant_neofuse_and_immunopeptidomics_builders(tmp_path: Path) -> None:
    from tsarun.builders import build_immunopeptidomics_command
    from tsarun.catalog import get_pipeline

    # 1. FragPipe run dir with exact log versions + peptide.tsv
    fp_dir = tmp_path / "COLO829_fragpipe"
    (fp_dir / "COLO829").mkdir(parents=True)
    (fp_dir / "log_2026-12-21.txt").write_text(
        "FragPipe version 23.0\nMSFragger version 4.2\nIonQuant version 1.11.9\n",
        encoding="utf-8",
    )
    (fp_dir / "COLO829" / "peptide.tsv").write_text(
        "Peptide\tAssigned Modifications\tProbability\tSpectral Count\nGLATEKSRW\t\t0.99\t4\n",
        encoding="utf-8",
    )
    fp_rep = sniff_cached_outputs(fp_dir)
    assert len(fp_rep.artifacts) == 1
    assert fp_rep.artifacts[0].pipeline_id == "fragpipe"
    assert fp_rep.artifacts[0].artifact_role == "ms_results"
    assert fp_rep.artifacts[0].pipeline_version == "23.0"
    assert fp_rep.artifacts[0].tool_versions["MSFragger"] == "4.2"

    # 2. nf-core/mhcquant run dir
    mq_dir = tmp_path / "COLO829_mhcquant"
    (mq_dir / "pipeline_info").mkdir(parents=True)
    (mq_dir / "pipeline_info" / "nf_core_mhcquant_software_mqc_versions.yml").write_text(
        "COMET:\n  comet: 2024.01\nWorkflow:\n  nf-core/mhcquant: 3.3.0\n  Nextflow: 25.10.4\n",
        encoding="utf-8",
    )
    mq_rep = sniff_cached_outputs(mq_dir)
    assert mq_rep.artifacts[0].pipeline_id == "nf-core/mhcquant"
    assert mq_rep.artifacts[0].artifact_role == "ms_results"
    assert mq_rep.artifacts[0].pipeline_version == "3.3.0"

    # 3. Standalone NeoFuse TSV
    nf_tsv = tmp_path / "COLO829_neofuse_filtered.tsv"
    nf_tsv.write_text("Fusion\tFusion_Peptide\tIC50\nBCR--ABL1\tSSKALQRPV\t18.2\n", encoding="utf-8")
    nf_hit = sniff_file(nf_tsv)
    assert nf_hit is not None
    assert nf_hit.pipeline_id == "neofuse"
    assert nf_hit.orf_method == "NeoFuse"

    # 4. Immunopeptidomics builders for nf-core/mhcquant and headless FragPipe
    case = PatientCase(sample_id="COLO829")
    cmd_mq = build_immunopeptidomics_command(
        get_pipeline("nf-core/mhcquant"),
        step_id="s5_mhcquant_colo829",
        case=case,
        custom_fasta="/bundle/COLO829_clean_nonredundant_proteins.fasta",
        ms_files=["/ms/rep1.mzML", "/ms/rep2.mzML"],
        out_dir=tmp_path,
    )
    assert "nf-core/mhcquant" in cmd_mq.command
    assert "--fasta" in cmd_mq.command
    assert any(k.endswith("_mhcquant.tsv") for k in cmd_mq.generated_files)

    cmd_fp = build_immunopeptidomics_command(
        get_pipeline("fragpipe"),
        step_id="s5_fragpipe_colo829",
        case=case,
        custom_fasta="/bundle/COLO829_clean_nonredundant_proteins.fasta",
        ms_files=["/ms/rep1.mzML"],
        out_dir=tmp_path,
        profile="local",
    )
    assert "--headless" in cmd_fp.command
    assert any(k.endswith(".fp-manifest") for k in cmd_fp.generated_files)


def test_adversarial_provenance_sanity_checks_and_stale_cache_invalidation(tmp_path: Path) -> None:
    import pytest

    from tsarun.planner import ExecutionPlan, PlannedStep, PlannedTSARun, validate_plan_provenance
    from tsarun.runners import execute_local

    # 1. Word-boundary sequencing check: 'Protein_start' / 'western' in VCF must NOT falsely tag ILMN
    vcf_wb = tmp_path / "S1_somatic.vcf"
    vcf_wb.write_text(
        '##fileformat=VCFv4.2\n##INFO=<ID=CSQ,Number=.,Type=String,Description="Protein_start|western">\n'
        "##source=PURPLE_4.0.1\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n",
        encoding="utf-8",
    )
    hit_wb = sniff_file(vcf_wb)
    assert hit_wb is not None
    assert hit_wb.sequencing == ()
    assert hit_wb.pipeline_id == "nf-core/oncoanalyser"
    assert hit_wb.pipeline_version == "purple 4.0.1"

    # 2. Mixed-sample directory guard + header-only / truncated artifact + sequencing conflict warnings
    mixed_dir = tmp_path / "mixed"
    mixed_dir.mkdir()
    (mixed_dir / "COLO829.lens.base_report.tsv").write_text(
        "candidate_id\tpeptide\tpep_context\tantigen_source\nC1\tGLATEKSRW\tGLATEKSRWSG\tSNV\n",
        encoding="utf-8",
    )
    (mixed_dir / "HCC1395.lens.base_report.tsv").write_text(
        "candidate_id\tpeptide\tpep_context\tantigen_source\n",  # header only -> 0 rows!
        encoding="utf-8",
    )
    (mixed_dir / "COLO829_pacbio.lens.base_report.tsv").write_text(
        "candidate_id\tpeptide\tpep_context\tantigen_source\nC1\tGLATEKSRW\tGLATEKSRWSG\tSNV\n",
        encoding="utf-8",
    )
    m_rep = sniff_cached_outputs(mixed_dir)
    codes = {w.code for w in m_rep.sanity_warnings}
    assert "MULTI_SAMPLE_MIXED" in codes
    assert "EMPTY_OR_TRUNCATED_ARTIFACT" in codes
    assert "SEQUENCING_CONFLICT" in codes  # PacBio on ILMN-only LENS!
    # Must refuse silently mixing COLO829 + HCC1395 when sample_id is omitted
    with pytest.raises(ValueError, match="Multiple distinct samples detected"):
        m_rep.to_patient_case()
    # Explicit sample_id succeeds cleanly
    colo_case = m_rep.to_patient_case(sample_id="COLO829")
    assert colo_case.sample_id == "COLO829"

    # 3. validate_plan_provenance catches duplicate files, invalid run_id, and contradictory expression_source
    bad_plan = ExecutionPlan(
        sample_id="S1",
        experiment_name="bad",
        out_dir=str(tmp_path),
        steps=(),
        tsa_runs=(
            PlannedTSARun(
                run_id="bad=id",
                sample_id="S1",
                step_id="",
                timepoints=("T0",),
                sequencing=("ILMN",),
                genomics="precomputed",
                orf_method="varcode",
                epitope_method="Topiary",
                format="topiary_fragments",
                file="/x/a.tsv",
                expression_source="patient_rna",
                precomputed=True,
                metadata={"source_kind": "truthset"},
            ),
            PlannedTSARun(
                run_id="dup_file_run",
                sample_id="S1",
                step_id="",
                timepoints=("T0",),
                sequencing=("ILMN",),
                genomics="",
                orf_method="varcode+oncoref",
                epitope_method="Topiary",
                format="topiary_fragments",
                file="/x/a.tsv",
                precomputed=True,
            ),
        ),
    )
    p_issues = validate_plan_provenance(bad_plan)
    assert any("Invalid run_id" in i for i in p_issues)
    assert any("Duplicate input file" in i for i in p_issues)
    assert any("bogus 'precomputed'" in i for i in p_issues)
    assert any("DNA-only orf_method='varcode'" in i for i in p_issues)
    assert any("without cancer_type" in i for i in p_issues)

    # 4. Stale resume cache invalidation when command OR local input file changes!
    in_file = tmp_path / "input.vcf"
    in_file.write_text("v1\n", encoding="utf-8")
    out_file = tmp_path / "run_cache_test" / "out.tsv"

    def _make_plan(cmd_tag: str) -> ExecutionPlan:
        st = PlannedStep(
            step_id="s_cache_step",
            stage="epitope",
            pipeline_id="topiary",
            display_name="Topiary",
            engine="python",
            timepoints=("T0",),
            sequencing=("ILMN",),
            depends_on=(),
            command=("bash", "-c", cmd_tag),
            shell_command=f"mkdir -p {out_file.parent} && printf '{cmd_tag}\\n' > {out_file}",
            input_files={"somatic_vcf": str(in_file)},
            outputs={"tsa_output": str(out_file)},
        )
        return ExecutionPlan("S1", "cache_test", str(tmp_path / "run_cache_test"), (st,), ())

    run1 = execute_local(_make_plan("run_v1"), out_dir=tmp_path / "run_cache_test", resume=True, quiet=True)
    assert run1.receipts[0].status == "succeeded"
    assert (tmp_path / "run_cache_test" / "logs" / "s_cache_step.fingerprint.json").is_file()

    # Same command & unchanged input -> cache hit!
    run2 = execute_local(_make_plan("run_v1"), out_dir=tmp_path / "run_cache_test", resume=True, quiet=True)
    assert run2.receipts[0].status == "skipped_existing"

    # Mutated command -> stale cache MUST invalidate and re-run!
    run3 = execute_local(_make_plan("run_v2"), out_dir=tmp_path / "run_cache_test", resume=True, quiet=True)
    assert run3.receipts[0].status == "succeeded"
    assert out_file.read_text(encoding="utf-8").strip() == "run_v2"

    # Mutated input file size -> stale cache MUST invalidate and re-run!
    in_file.write_text("v2_longer_input_content\n", encoding="utf-8")
    run4 = execute_local(_make_plan("run_v2"), out_dir=tmp_path / "run_cache_test", resume=True, quiet=True)
    assert run4.receipts[0].status == "succeeded"


def test_prep_sanitize_lens_and_stamp_provenance_header_exact_sniff(tmp_path: Path) -> None:
    import gzip

    from tsarun.prep import sanitize_lens_for_topiary, stamp_provenance_header

    # 1. sanitize_lens_for_topiary renames colliding Topiary columns losslessly
    raw_lens = tmp_path / "COLO829.lens.base_report.tsv"
    raw_lens.write_text(
        "candidate_id\tpeptide\tallele\tpep_context\tantigen_source\toffset\n"
        "CAND_0\tGLATEKSRW\tHLA-A*01:01\tKKGLATEKSRWSG\tSNV\t0\n",
        encoding="utf-8",
    )
    san_lens = tmp_path / "sanitized.tsv"
    n_rows, renamed = sanitize_lens_for_topiary(raw_lens, san_lens)
    assert n_rows == 1
    assert "candidate_id->lens_candidate_id" in renamed
    assert "offset->lens_offset" in renamed
    san_lines = san_lens.read_text(encoding="utf-8").splitlines()
    assert san_lines[0].startswith("lens_candidate_id\tpeptide\tallele\t")
    assert "lens_offset" in san_lines[0].split("\t")
    # Sniffer still recognizes sanitized LENS as >=1.9
    hit_san = sniff_file(san_lens)
    assert hit_san is not None
    assert hit_san.pipeline_id == "lens"
    assert ">=1.9" in hit_san.pipeline_version

    # 2. stamp_provenance_header upgrades Topiary fragments & gzipped predictions to exact version sniffing
    frag = tmp_path / "COLO829_topiary_fragments.tsv"
    frag.write_text(
        "fragment_id\tsource_type\tsequence\tannotations\tsample_name\n"
        "f1\tvariant:snv\tGLATEKSRW\t{}\tCOLO829\n",
        encoding="utf-8",
    )
    hit_before = sniff_file(frag)
    assert hit_before is not None
    assert hit_before.version_confidence == "inferred_schema"

    added = stamp_provenance_header(
        frag,
        {
            "topiary_version": "6.29.0",
            "format": "topiary_protein_fragment",
            "orf_method": "isovar",
            "epitope_method": "Topiary",
            "data_source": "SMaHT_DAC_truthset",
            "sequencing": "ILMN",
            "timepoints": "T0",
        },
    )
    assert any(x == "topiary_version=6.29.0" for x in added)
    # Re-stamping the same keys is idempotent (0 new lines)
    assert stamp_provenance_header(frag, {"topiary_version": "6.29.0", "orf_method": "isovar"}) == []

    hit_after = sniff_file(frag)
    assert hit_after is not None
    assert hit_after.pipeline_id == "topiary"
    assert hit_after.pipeline_version == "6.29.0"
    assert hit_after.version_confidence == "exact"
    assert hit_after.orf_method == "isovar"
    assert hit_after.data_source == "SMaHT_DAC_truthset"

    # Gzipped Topiary predictions CSV round-trip
    pred_gz = tmp_path / "COLO829_topiary_predictions.csv.gz"
    with gzip.open(pred_gz, "wt", encoding="utf-8") as fh:
        fh.write("peptide,allele,percentile_rank,prediction_method_name,predictor_version\n")
        fh.write("GLATEKSRW,HLA-A*01:01,0.5,mhcflurry,2.5.45\n")
    added_gz = stamp_provenance_header(pred_gz, {"topiary_version": "6.29.0", "orf_method": "varcode"})
    assert any(x == "topiary_version=6.29.0" for x in added_gz)
    hit_pred = sniff_file(pred_gz)
    assert hit_pred is not None
    assert hit_pred.pipeline_id == "topiary"
    assert hit_pred.pipeline_version == "6.29.0"
    assert hit_pred.version_confidence == "exact"
    assert hit_pred.tool_versions["mhcflurry"] == "2.5.45"


def test_sniff_exacto_read_ids_and_unknown_seq_question_mark(tmp_path: Path) -> None:
    # 1. Exacto PacBio Revio DNA + PacBio Sequel / CASTLE Iso-Seq RNA
    ex_pb = tmp_path / "HCC1395_antigen_prediction_proteoform_list.tsv"
    ex_pb.write_text(
        "proteoform_id\tamino_acid_sequence\tis_mutant_proteoform\thas_somatic_dna_variant\t"
        "mutant_amino_acid_segments\tdna_variant_read_names\tassembled_transcript_read_names\n"
        "1\tGLATEKSRWSG\ttrue\ttrue\t5:5\tm84039_230412_183900_s2/123475712/ccs\tSRR40571719.10100053\n",
        encoding="utf-8",
    )
    hit_pb = sniff_file(ex_pb)
    assert hit_pb is not None
    assert hit_pb.pipeline_id == "exacto"
    assert hit_pb.sequencing == ("PacBio",)
    assert any("dna_variant_read_names -> PacBio" in e for e in hit_pb.evidence)
    assert any("assembled_transcript_read_names -> PacBio" in e for e in hit_pb.evidence)

    # 2. Exacto ONT UUID read IDs
    ex_ont = tmp_path / "S2_antigen_prediction_proteoform_list.tsv"
    ex_ont.write_text(
        "proteoform_id\tamino_acid_sequence\tis_mutant_proteoform\tdna_variant_read_names\tassembled_transcript_read_names\n"
        "1\tGLATEKSRWSG\ttrue\t\t550e8400-e29b-41d4-a716-446655440000\n",
        encoding="utf-8",
    )
    hit_ont = sniff_file(ex_ont)
    assert hit_ont is not None
    assert hit_ont.sequencing == ("ONT",)

    # 3. Exacto hybrid (Illumina CASAVA DNA + PacBio Sequel CCS RNA)
    ex_hyb = tmp_path / "S3_antigen_prediction_proteoform_list.tsv"
    ex_hyb.write_text(
        "proteoform_id\tamino_acid_sequence\tis_mutant_proteoform\tdna_variant_read_names\tassembled_transcript_read_names\n"
        "1\tGLATEKSRWSG\ttrue\tLH00123:45:22ABCDLT3:1:1101:1234:5678\tm54119_190203_061153/52888291/ccs\n",
        encoding="utf-8",
    )
    hit_hyb = sniff_file(ex_hyb)
    assert hit_hyb is not None
    assert hit_hyb.sequencing == ("ILMN", "PacBio")

    # 4. Filename implies ILMN while read IDs prove PacBio -> prefers PacBio & warns SEQUENCING_CONFLICT
    conflict_dir = tmp_path / "conflict"
    conflict_dir.mkdir()
    ex_bad = conflict_dir / "COLO829_ilmn_antigen_prediction_proteoform_list.tsv"
    ex_bad.write_text(
        "proteoform_id\tamino_acid_sequence\tis_mutant_proteoform\tdna_variant_read_names\tassembled_transcript_read_names\n"
        "1\tGLATEKSRWSG\ttrue\tm84039_230312_025934_s1/107218282/ccs\tm54026_190120_000756/11600191/ccs\n",
        encoding="utf-8",
    )
    rep_conf = sniff_cached_outputs(conflict_dir)
    assert rep_conf.artifacts[0].sequencing == ("PacBio",)
    assert any(w.code == "SEQUENCING_CONFLICT" and "Exacto read-ID columns" in w.message for w in rep_conf.sanity_warnings)

    # 5. Headerless LENS TSV must NOT fabricate ILMN and renders '?' in markdown table
    lens_dir = tmp_path / "lens_only"
    lens_dir.mkdir()
    (lens_dir / "COLO829.lens.base_report.tsv").write_text(
        "candidate_id\tpeptide\tpep_context\tantigen_source\nC1\tGLATEKSRW\tGLATEKSRWSG\tSNV\n",
        encoding="utf-8",
    )
    rep_lens = sniff_cached_outputs(lens_dir)
    assert rep_lens.artifacts[0].sequencing == ()
    assert "| ? | `COLO829.lens.base_report.tsv` |" in rep_lens.to_markdown()
