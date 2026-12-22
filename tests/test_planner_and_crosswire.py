"""Tests for DAG planning, cross-wiring, deduplication, hybrid BAM merging, and multi-timepoint T0/T1/T0+T1 logic."""

from __future__ import annotations

from pathlib import Path

from tsarun.planner import plan_experiment
from tsarun.schema import ExperimentSpec, PatientCase, TrackSpec

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def test_full_example_cross_wire_and_pruning_audit(tmp_path: Path) -> None:
    case = PatientCase.from_file(EXAMPLES / "patient_longitudinal_multimodal.yaml")
    exp = ExperimentSpec.from_file(EXAMPLES / "experiment_cross_wire.yaml")
    plan = plan_experiment(case, exp, out_dir=tmp_path)

    # Topological ordering succeeds with zero cycles and puts tsamerge last
    topo = plan.topological_steps()
    assert topo[-1].stage == "tsamerge"
    pos = {s.step_id: idx for idx, s in enumerate(topo)}
    for step in topo:
        for dep in step.depends_on:
            assert pos[dep] < pos[step.step_id], f"{dep} must precede {step.step_id}"

    # Stage-1 Magnetar (ILMN, T0) runs ONCE even though varcode, varcode+oncoref, isovar, exacto all depend on it
    mag_ilmn_t0_steps = [
        s for s in topo if s.pipeline_id == "magnetar" and s.timepoints == ("T0",) and s.sequencing == ("ILMN",)
    ]
    assert len(mag_ilmn_t0_steps) == 1

    # Native LENS runs without Topiary (genomics=immunoNX, orf=LENS, epitope=LENS)
    lens_native = [r for r in plan.tsa_runs if r.orf_method == "LENS" and r.epitope_method == "LENS"]
    assert len(lens_native) == 2  # T0 and T1 ILMN (T0+T1 is skipped because LENS isn't natively multi-timepoint)
    assert all(r.genomics == "immunoNX" and r.format == "lens_report" for r in lens_native)

    # Optional explicit LENS -> Topiary rescoring track also exists and reuses the single LENS T0 step!
    lens_topiary = [r for r in plan.tsa_runs if r.run_id == "lens_ilmn_rescored_topiary_t0"]
    assert len(lens_topiary) == 1
    assert lens_topiary[0].epitope_method == "Topiary"
    lens_s1_t0 = [s for s in topo if s.pipeline_id == "lens" and s.timepoints == ("T0",)]
    assert len(lens_s1_t0) == 1

    # Explicit Exacto direct -> tsamerge track bypasses Topiary cleanly
    exacto_direct = [r for r in plan.tsa_runs if r.run_id == "mag_pacbio_exacto_direct_t0"]
    assert len(exacto_direct) == 1
    assert exacto_direct[0].orf_method == "Exacto"
    assert exacto_direct[0].epitope_method == "tsamerge"
    assert exacto_direct[0].format == "exacto_tsv"

    # Explicit immunoNX -> pVACtools runs without Topiary
    pvac_runs = [r for r in plan.tsa_runs if r.run_id == "immunonx_ilmn_pvactools_t0"]
    assert len(pvac_runs) == 1
    assert pvac_runs[0].epitope_method == "pVACtools"
    assert pvac_runs[0].format == "pvacseq"

    # Hybrid ILMN+PacBio Magnetar runs at T0, T1, and joint T0+T1!
    hyb_t0t1 = [
        r
        for r in plan.tsa_runs
        if r.genomics == "Magnetar"
        and r.sequencing == ("ILMN", "PacBio")
        and r.timepoints == ("T0", "T1")
    ]
    assert {r.orf_method for r in hyb_t0t1} == {"varcode", "varcode+oncoref", "isovar", "Exacto"}

    # PacBio nf-core/pacsomatic works on PacBio T0/T1/T0+T1 (using joint VCF merge for T0+T1)
    # and is explicitly logged in `plan.skipped` for ILMN and ONT
    pac_runs = [r for r in plan.tsa_runs if r.genomics == "nf-core/pacsomatic"]
    assert len(pac_runs) > 0
    assert all(r.sequencing == ("PacBio",) for r in pac_runs)
    assert any(r.timepoints == ("T0", "T1") for r in pac_runs)
    assert any(
        sk.genomics == "nf-core/pacsomatic" and sk.sequencing == ("ILMN",)
        for sk in plan.skipped
    )

    # ONT wf-somatic-variation + auto-inserted wf-transcriptomes companion feeds isovar & Exacto at T0!
    ont_runs = [r for r in plan.tsa_runs if r.genomics == "wf-somatic-variation"]
    assert {r.orf_method for r in ont_runs} == {"varcode", "varcode+oncoref", "isovar", "Exacto"}
    assert any(s.pipeline_id == "wf-transcriptomes" for s in topo)


def test_topiary_three_orf_modes_and_exacto_cross_wiring(tmp_path: Path) -> None:
    case = PatientCase.from_dict(
        {
            "sample_id": "S1",
            "cancer_type": "LUAD",
            "hla_alleles": ["HLA-A*02:01", "HLA-B*07:02"],
            "timepoints": {
                "T0": {
                    "artifacts": [
                        {
                            "genomics_pipeline": "Magnetar",
                            "sequencing": ["ILMN", "PacBio"],
                            "somatic_vcf": "/pre/somatic.vcf.gz",
                            "germline_vcf": "/pre/germline.vcf.gz",
                            "sv_vcf": "/pre/sv.vcf.gz",
                            "tumor_rna_bam": "/pre/hybrid_rna.bam",
                            "fusions_tsv": "/pre/fusions.tsv",
                        }
                    ]
                }
            },
        }
    )
    exp = ExperimentSpec(
        name="topiary_modes",
        tracks=(
            TrackSpec(genomics="magnetar", orf_method="varcode", epitope_method="topiary", sequencing=("ILMN", "PacBio"), timepoints=("T0",)),
            TrackSpec(genomics="magnetar", orf_method="varcode+oncoref", epitope_method="topiary", sequencing=("ILMN", "PacBio"), timepoints=("T0",)),
            TrackSpec(genomics="magnetar", orf_method="isovar", epitope_method="topiary", sequencing=("ILMN", "PacBio"), timepoints=("T0",)),
            TrackSpec(genomics="magnetar", orf_method="exacto", epitope_method="topiary", sequencing=("ILMN", "PacBio"), timepoints=("T0",)),
        ),
    )
    plan = plan_experiment(case, exp, out_dir=tmp_path)

    # Because Magnetar artifacts were already materialized on PatientCase, zero Stage-1 Magnetar step is scheduled!
    assert not any(s.pipeline_id == "magnetar" for s in plan.steps)

    # varcode, varcode+oncoref, isovar run directly via Topiary (1 step each); Exacto has Stage-2 -> Stage-3 Topiary
    step_by_id = plan.step_map()
    by_orf = {r.orf_method: step_by_id[r.step_id] for r in plan.tsa_runs}
    assert set(by_orf) == {"varcode", "varcode+oncoref", "isovar", "Exacto"}

    assert "--all-isoforms" not in by_orf["varcode"].command
    assert "--cancer-type" not in by_orf["varcode"].command
    assert "--bam" not in by_orf["varcode"].command

    assert "--cancer-type" in by_orf["varcode+oncoref"].command
    assert "LUAD" in by_orf["varcode+oncoref"].command

    assert "--bam" in by_orf["isovar"].command
    assert "/pre/hybrid_rna.bam" in by_orf["isovar"].command
    assert "--fusions" in by_orf["isovar"].command

    assert "--external-input" in by_orf["Exacto"].command
    assert len(by_orf["Exacto"].depends_on) == 1
    exacto_s2 = step_by_id[by_orf["Exacto"].depends_on[0]]
    assert exacto_s2.pipeline_id == "exacto"
    assert "integrate-vars" in exacto_s2.shell_command


def test_missing_cancer_type_prunes_varcode_oncoref_explicitly(tmp_path: Path) -> None:
    case = PatientCase.from_dict(
        {
            "sample_id": "NO_CANCER_TYPE",
            "timepoints": {
                "T0": {
                    "artifacts": [
                        {
                            "genomics_pipeline": "Magnetar",
                            "sequencing": ["ILMN"],
                            "somatic_vcf": "/pre/somatic.vcf.gz",
                        }
                    ]
                }
            },
        }
    )
    exp = ExperimentSpec(
        genomics=("magnetar",),
        orf_methods=("varcode", "varcode+oncoref"),
        epitope_methods=("topiary",),
    )
    plan = plan_experiment(case, exp, out_dir=tmp_path)
    assert [r.orf_method for r in plan.tsa_runs] == ["varcode"]
    assert len(plan.skipped) == 1
    assert plan.skipped[0].orf_method == "varcode+oncoref"
    assert "cancer_type" in plan.skipped[0].reason


def test_smaht_dac_cwl_truthset_data_source_and_pirl_benchmarks_loader(tmp_path: Path) -> None:
    # 1. Stage-1 SMaHT-DAC CWL across hybrid ILMN+PacBio + auto-inserted smaht-dac-rna for unaligned PacBio RNA
    case_cwl = PatientCase.from_dict(
        {
            "sample_id": "COLO_CWL",
            "cancer_type": "SKCM",
            "genome_fasta": "/ref/GRCh38.fa",
            "annotation_gtf": "/ref/gencode.gtf",
            "hla_alleles": ["HLA-A*01:01"],
            "normal_datasets": [
                {"sequencing": "ILMN", "role": "normal_dna", "data_source": "SMaHT_WGS", "bam": "/data/norm_ilmn.bam"},
                {"sequencing": "PacBio", "role": "normal_dna", "data_source": "SMaHT_WGS", "bam": "/data/norm_pb.bam"},
            ],
            "timepoints": {
                "T0": {
                    "datasets": [
                        {"sequencing": "ILMN", "role": "tumor_dna", "data_source": "SMaHT_WGS", "bam": "/data/tum_ilmn.bam"},
                        {"sequencing": "PacBio", "role": "tumor_dna", "data_source": "SMaHT_WGS", "bam": "/data/tum_pb.bam"},
                        {"sequencing": "PacBio", "role": "tumor_rna", "assay": "Kinnex", "data_source": "SMaHT_UW_Kinnex", "reads_1": "/data/kinnex_flnc.fastq.gz"},
                    ]
                }
            },
        }
    )
    exp_cwl = ExperimentSpec(
        tracks=(
            TrackSpec(genomics="smaht-dac", orf_method="varcode", epitope_method="topiary", sequencing=("ILMN", "PacBio"), timepoints=("T0",)),
            TrackSpec(genomics="smaht-dac", orf_method="isovar", epitope_method="topiary", sequencing=("PacBio",), timepoints=("T0",)),
        ),
        run_tsamerge=False,
    )
    plan_cwl = plan_experiment(case_cwl, exp_cwl, out_dir=tmp_path / "cwl")
    s1_hyb = [s for s in plan_cwl.steps if s.pipeline_id == "smaht-dac" and s.sequencing == ("ILMN", "PacBio")]
    assert len(s1_hyb) == 1
    assert s1_hyb[0].engine == "cwl"
    assert "cwltool" in s1_hyb[0].required_binaries
    assert "tier_filter_variants_SR_PB_ONT_v2.cwl" in s1_hyb[0].command
    assert any(k.endswith("_smaht_dac_inputs.json") for k in s1_hyb[0].generated_files)

    # Unaligned PacBio Kinnex RNA auto-inserts smaht-dac-rna CWL!
    s1_rna = [s for s in plan_cwl.steps if s.pipeline_id == "smaht-dac-rna"]
    assert len(s1_rna) == 1
    assert "pacbio_kinnex_isoseq_pigeon.cwl" in s1_rna[0].command

    # 2. Truthset-only track separates data_source from genomics (genomics stays "")
    case_truth = PatientCase.from_dict(
        {
            "sample_id": "COLO_TRUTH",
            "cancer_type": "SKCM",
            "hla_alleles": ["HLA-A*01:01"],
            "timepoints": {
                "T0": {
                    "artifacts": [
                        {
                            "data_source": "SMaHT_DAC_truthset",
                            "source_kind": "truthset",
                            "genomics_pipeline": "",
                            "sequencing": ["ILMN"],
                            "somatic_vcf": "/truth/COLO829_somatic_pass.vep.vcf",
                        }
                    ]
                }
            },
        }
    )
    exp_truth = ExperimentSpec(
        tracks=(
            TrackSpec(
                data_source="SMaHT_DAC_truthset",
                genomics="",
                orf_method="varcode",
                epitope_method="topiary",
                sequencing=("ILMN",),
                timepoints=("T0",),
            ),
        ),
        run_tsamerge=False,
    )
    plan_truth = plan_experiment(case_truth, exp_truth, out_dir=tmp_path / "truth")
    assert len(plan_truth.tsa_runs) == 1
    run_t = plan_truth.tsa_runs[0]
    assert run_t.data_source == "SMaHT_DAC_truthset"
    assert run_t.genomics == ""
    assert run_t.metadata["source_kind"] == "truthset"

    # 3. PatientCase.from_pirl_benchmarks_sample() parses sample.json + companion manifest.tsv
    bench_dir = tmp_path / "pirl_bench" / "COLO829"
    bench_dir.mkdir(parents=True)
    (bench_dir / "sample.json").write_text(
        '{"sample_id": "COLO829", "reference_build": "GRCh38", '
        '"disease": "Cutaneous malignant melanoma", '
        '"hla_class_i": {"germline_all": ["HLA-A*01:01", "HLA-B*15:01"], "tumor_active": ["HLA-A*01:01"]}}',
        encoding="utf-8",
    )
    (bench_dir / "manifest.tsv").write_text(
        "uri\n"
        "gs://pirl-omics-benchmarks/samples/COLO829/aligned/GRCh38/rna/tumor_ilmn_star/SRR8615617.cram\n"
        "gs://pirl-omics-benchmarks/samples/COLO829/aligned/GRCh38/rna/tumor_pacbio_kinnex/flnc.bam\n"
        "gs://pirl-omics-benchmarks/samples/COLO829/variants/GRCh38/somatic_snv_indel/COLO829_somatic_pass.vep.vcf\n",
        encoding="utf-8",
    )
    bench_case = PatientCase.from_pirl_benchmarks_sample(bench_dir / "sample.json", hla_mode="tumor_active")
    assert bench_case.sample_id == "COLO829"
    assert bench_case.cancer_type == "SKCM"
    assert bench_case.hla_alleles == ("HLA-A*01:01",)
    assert bench_case.available_sequencing_for(("T0",)) == ("ILMN", "PacBio")
    art = bench_case.find_materialized_artifacts(("T0",), ("ILMN",), data_source="pirl_omics_benchmarks")
    assert art is not None and art.somatic_vcf.endswith("COLO829_somatic_pass.vep.vcf")


def test_lens_sanitization_provenance_stamping_and_stage5_verify_ms(tmp_path: Path) -> None:
    from tsarun.planner import validate_plan_provenance

    # 1. LENS -> Topiary auto-inserts sanitize-lens-for-topiary, routes to mhcflurry-affinity, stamps headers,
    #    and Stage-5 runs fragpipe -> tsamerge verify-ms + compare-runs attribution with --strict-provenance!
    case = PatientCase.from_dict(
        {
            "sample_id": "PT_MS",
            "cancer_type": "SKCM",
            "hla_alleles": ["HLA-A*01:01"],
            "ms_raw_files": ["/ms/PT_MS_rep1.mzML", "/ms/PT_MS_rep2.mzML"],
            "timepoints": {
                "T0": {
                    "artifacts": [
                        {
                            "data_source": "ENA_PRJNA1134786",
                            "source_kind": "pipeline_output",
                            "genomics_pipeline": "immunoNX",
                            "sequencing": ["ILMN"],
                            "lens_report": "/data/PT_MS.lens.base_report.tsv",
                        }
                    ]
                }
            },
        }
    )
    exp = ExperimentSpec.from_dict(
        {
            "name": "lens_and_ms",
            "profile": "local",
            "tsamerge": {"strict_provenance": True},
            "immunopeptidomics": {
                "ms_search_pipeline": "fragpipe",
                "run_verify_ms": True,
            },
            "tracks": [
                {
                    "run_id": "lens_topiary_t0",
                    "data_source": "ENA_PRJNA1134786",
                    "genomics": "immunoNX",
                    "orf_method": "lens",
                    "epitope_method": "topiary",
                    "sequencing": ["ILMN"],
                    "timepoints": ["T0"],
                    "mhc_predictor": "mhcflurry",
                }
            ],
        }
    )
    plan = plan_experiment(case, exp, out_dir=tmp_path / "run_ms")
    assert validate_plan_provenance(plan, case) == []

    # Auto-inserted LENS sanitization step precedes Topiary
    prep_steps = [s for s in plan.steps if s.pipeline_id == "sanitize-lens-for-topiary"]
    assert len(prep_steps) == 1
    top_steps = [s for s in plan.steps if s.pipeline_id == "topiary"]
    assert len(top_steps) == 1
    assert prep_steps[0].step_id in top_steps[0].depends_on
    assert "lens_sanitized_for_topiary.tsv" in top_steps[0].shell_command
    assert "--predictor mhcflurry-affinity" in top_steps[0].shell_command
    assert "stamp-provenance-header" in top_steps[0].shell_command
    assert "--tool-version topiary" in top_steps[0].shell_command
    assert "data_source=ENA_PRJNA1134786" in top_steps[0].shell_command
    assert "genomics_pipeline=immunoNX" in top_steps[0].shell_command
    assert plan.tsa_runs[0].metadata["mhc_predictor"] == "mhcflurry-affinity"

    # Stage-4 tsamerge includes --strict-provenance
    merge_step = plan.step_map()[plan.tsamerge_step_id]
    assert "--strict-provenance" in merge_step.command

    # Stage-5a FragPipe depends on tsamerge; Stage-5b verify-ms depends on both tsamerge & FragPipe
    ms_steps = [s for s in plan.steps if s.pipeline_id == "fragpipe"]
    assert len(ms_steps) == 1
    assert ms_steps[0].stage == "immunopeptidomics"
    assert ms_steps[0].depends_on == (plan.tsamerge_step_id,)

    verify_steps = [s for s in plan.steps if s.pipeline_id == "tsamerge-verify-ms"]
    assert len(verify_steps) == 1
    assert set(verify_steps[0].depends_on) == {plan.tsamerge_step_id, ms_steps[0].step_id}
    assert "tsamerge verify-ms" in verify_steps[0].shell_command
    assert "tsamerge compare-runs" in verify_steps[0].shell_command
    assert ms_steps[0].outputs["ms_peptides_tsv"] in verify_steps[0].shell_command

    # 2. Precomputed ms_results without ms_search_pipeline wires verify-ms directly after tsamerge
    case_pre_ms = PatientCase.from_dict(
        {
            "sample_id": "PT_PRE_MS",
            "hla_alleles": ["HLA-A*01:01"],
            "ms_results": "/ms/Biognosys Results.xlsx",
            "ms_sheet": "Peptide Intensities",
            "timepoints": {
                "T0": {
                    "artifacts": [
                        {
                            "data_source": "SMaHT_DAC_truthset",
                            "source_kind": "truthset",
                            "genomics_pipeline": "",
                            "sequencing": ["ILMN"],
                            "somatic_vcf": "/data/somatic.vcf",
                        }
                    ]
                }
            },
        }
    )
    exp_pre_ms = ExperimentSpec(
        tracks=(
            TrackSpec(
                data_source="SMaHT_DAC_truthset",
                orf_method="varcode",
                epitope_method="topiary",
                sequencing=("ILMN",),
                timepoints=("T0",),
            ),
        ),
        run_verify_ms=True,
    )
    plan_pre = plan_experiment(case_pre_ms, exp_pre_ms, out_dir=tmp_path / "run_pre_ms")
    assert validate_plan_provenance(plan_pre, case_pre_ms) == []
    v_steps = [s for s in plan_pre.steps if s.pipeline_id == "tsamerge-verify-ms"]
    assert len(v_steps) == 1
    assert v_steps[0].depends_on == (plan_pre.tsamerge_step_id,)
    assert "'/ms/Biognosys Results.xlsx'" in v_steps[0].shell_command
    assert "--sheet 'Peptide Intensities'" in v_steps[0].shell_command

    # 3. run_verify_ms=True with neither ms_results nor ms_raw_files is explicitly audited as skipped
    case_no_ms = PatientCase.from_dict({**case_pre_ms.to_dict(), "ms_results": "", "ms_sheet": ""})
    plan_no_ms = plan_experiment(case_no_ms, exp_pre_ms, out_dir=tmp_path / "run_no_ms")
    assert any(sk.epitope_method == "tsamerge-verify-ms" for sk in plan_no_ms.skipped)


def test_colo829_and_hcc1395_examples_plan_cleanly(tmp_path: Path) -> None:
    from tsarun.planner import validate_plan_provenance

    repo_root = Path(__file__).resolve().parents[1]
    for sample_dir, case_fn, exp_fn, min_runs in (
        ("colo829", "case_colo829_local.yaml", "experiment_colo829_local.yaml", 17),
        ("hcc1395", "case_hcc1395_local.yaml", "experiment_hcc1395_local.yaml", 19),
    ):
        case = PatientCase.from_file(repo_root / "examples" / sample_dir / case_fn)
        exp = ExperimentSpec.from_file(repo_root / "examples" / sample_dir / exp_fn)
        plan = plan_experiment(case, exp, out_dir=tmp_path / sample_dir)
        assert len(plan.tsa_runs) >= min_runs
        assert validate_plan_provenance(plan, case) == []
        assert any(s.pipeline_id == "sanitize-lens-for-topiary" for s in plan.steps)
        assert any(s.pipeline_id == "tsamerge-verify-ms" for s in plan.steps)
        assert "--strict-provenance" in plan.step_map()[plan.tsamerge_step_id].command


def test_varcode_single_isoform_default_and_oncoref_min_gene_expression(tmp_path: Path) -> None:
    case = PatientCase.from_dict(
        {
            "sample_id": "PT_ISO",
            "cancer_type": "SKCM",
            "hla_alleles": ["HLA-A*01:01"],
            "timepoints": {
                "T0": {
                    "artifacts": [
                        {
                            "data_source": "SMaHT_DAC_truthset",
                            "source_kind": "truthset",
                            "genomics_pipeline": "",
                            "sequencing": ["ILMN"],
                            "somatic_vcf": "/data/somatic.vcf",
                        }
                    ]
                }
            },
        }
    )
    exp = ExperimentSpec(
        tracks=(
            TrackSpec(run_id="vc_default", data_source="SMaHT_DAC_truthset", orf_method="varcode", epitope_method="topiary", sequencing=("ILMN",), timepoints=("T0",)),
            TrackSpec(run_id="vc_all", data_source="SMaHT_DAC_truthset", orf_method="varcode", epitope_method="topiary", sequencing=("ILMN",), timepoints=("T0",), params={"all_isoforms": True}),
            TrackSpec(run_id="oc_default", data_source="SMaHT_DAC_truthset", orf_method="varcode+oncoref", epitope_method="topiary", sequencing=("ILMN",), timepoints=("T0",)),
            TrackSpec(run_id="oc_5tpm", data_source="SMaHT_DAC_truthset", orf_method="varcode+oncoref", epitope_method="topiary", sequencing=("ILMN",), timepoints=("T0",), params={"min_gene_expression": 5.0}),
            TrackSpec(run_id="oc_unfiltered", data_source="SMaHT_DAC_truthset", orf_method="varcode+oncoref", epitope_method="topiary", sequencing=("ILMN",), timepoints=("T0",), params={"min_gene_expression": None}),
        ),
        run_tsamerge=False,
    )
    plan = plan_experiment(case, exp, out_dir=tmp_path)
    runs_by_id = {r.run_id: r for r in plan.tsa_runs}
    steps = plan.step_map()

    # varcode defaults to single highest-priority isoform (no --all-isoforms), opt-in enables it
    assert "--all-isoforms" not in steps[runs_by_id["vc_default"].step_id].command
    assert "--all-isoforms" in steps[runs_by_id["vc_all"].step_id].command
    assert runs_by_id["vc_default"].min_gene_expression is None

    # varcode+oncoref defaults to min_gene_expression=1.0 TPM, overridable to 5.0 or None
    assert runs_by_id["oc_default"].min_gene_expression == 1.0
    assert runs_by_id["oc_5tpm"].min_gene_expression == 5.0
    assert runs_by_id["oc_unfiltered"].min_gene_expression is None
    manifest = plan.to_tsamerge_manifest()
    m_by_id = {r["run_id"]: r for r in manifest["runs"]}
    assert m_by_id["oc_default"]["min_gene_expression"] == 1.0
    assert m_by_id["oc_5tpm"]["min_gene_expression"] == 5.0
    assert "min_gene_expression" not in m_by_id["oc_unfiltered"]


def test_topiary_output_modes_and_tsamerge_keep_all_peptides(tmp_path: Path) -> None:
    case = PatientCase.from_dict(
        {
            "sample_id": "PT_MODES",
            "cancer_type": "SKCM",
            "hla_alleles": ["HLA-A*01:01"],
            "timepoints": {
                "T0": {
                    "artifacts": [
                        {
                            "data_source": "SMaHT_DAC_truthset",
                            "source_kind": "truthset",
                            "genomics_pipeline": "",
                            "sequencing": ["ILMN"],
                            "somatic_vcf": "/data/somatic.vcf",
                            "lens_report": "/data/lens.tsv",
                        }
                    ]
                }
            },
        }
    )

    # 1. fragments_only mode skips redundant Stage-3 MHC predictor & emits epitope_method=tsamerge
    exp_frag_only = ExperimentSpec.from_dict(
        {
            "name": "frag_only",
            "topiary": {"output_mode": "fragments_only"},
            "tracks": [
                {
                    "run_id": "vc_frag_only",
                    "data_source": "SMaHT_DAC_truthset",
                    "orf_method": "varcode",
                    "epitope_method": "topiary",
                    "sequencing": ["ILMN"],
                    "timepoints": ["T0"],
                },
                {
                    "run_id": "lens_frag_only",
                    "data_source": "SMaHT_DAC_truthset",
                    "orf_method": "lens",
                    "epitope_method": "topiary",
                    "sequencing": ["ILMN"],
                    "timepoints": ["T0"],
                },
            ],
        }
    )
    plan_fo = plan_experiment(case, exp_frag_only, out_dir=tmp_path / "fo")
    fo_runs = {r.run_id: r for r in plan_fo.tsa_runs}
    fo_steps = plan_fo.step_map()
    assert "--predictor" not in fo_steps[fo_runs["vc_frag_only"].step_id].command
    assert "--output-csv" not in fo_steps[fo_runs["vc_frag_only"].step_id].command
    assert fo_runs["vc_frag_only"].format == "topiary_fragments"
    assert fo_runs["vc_frag_only"].epitope_method == "tsamerge"
    assert "epitope_method=tsamerge" in fo_steps[fo_runs["vc_frag_only"].step_id].shell_command
    assert "--external-policy" in fo_steps[fo_runs["lens_frag_only"].step_id].command
    assert "keep" in fo_steps[fo_runs["lens_frag_only"].step_id].command
    assert "--predictor" not in fo_steps[fo_runs["lens_frag_only"].step_id].command

    # 2. predictions mode feeds topiary_predictions CSV.gz + keep_all_peptides preserves per-pipeline selections
    exp_preds = ExperimentSpec.from_dict(
        {
            "name": "head_to_head",
            "topiary": {"output_mode": "predictions"},
            "tsamerge": {"keep_all_peptides": True, "strict_provenance": True},
            "tracks": [
                {
                    "run_id": "vc_preds",
                    "data_source": "SMaHT_DAC_truthset",
                    "orf_method": "varcode",
                    "epitope_method": "topiary",
                    "sequencing": ["ILMN"],
                    "timepoints": ["T0"],
                }
            ],
        }
    )
    plan_pr = plan_experiment(case, exp_preds, out_dir=tmp_path / "pr")
    pr_run = plan_pr.tsa_runs[0]
    pr_step = plan_pr.step_map()[pr_run.step_id]
    assert pr_run.format == "topiary_predictions"
    assert pr_run.file.endswith("_topiary_predictions.csv.gz")
    assert pr_run.epitope_method == "Topiary"
    assert "--predictor" in pr_step.command
    merge_step = plan_pr.step_map()[plan_pr.tsamerge_step_id]
    assert "--keep-all-peptides" in merge_step.command
    assert f"run_{pr_run.run_id}" in merge_step.input_files
