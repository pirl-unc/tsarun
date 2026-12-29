"""Tests for unified SiteConfig profiles, cloud engine adapters, controller/worker dispatch, and GCS staging."""

from __future__ import annotations

import ast
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

from tsarun.catalog import get_pipeline
from tsarun.cli import main
from tsarun.planner import plan_experiment, validate_plan_provenance
from tsarun.preflight import check_gcp_credentials_project, run_preflight
from tsarun.runners import execute_runplz, render_runplz_app, write_script_bundle
from tsarun.schedule import build_compute_schedule
from tsarun.schema import ExperimentSpec, PatientCase, TrackSpec
from tsarun.site import (
    DEFAULT_EXPERIMENTS_BUCKET,
    DEFAULT_GCP_CPU_IMAGE_FAMILY,
    DEFAULT_GCP_CPU_IMAGE_PROJECT,
    DEFAULT_GCP_GPU_IMAGE_FAMILY,
    DEFAULT_GCP_GPU_IMAGE_PROJECT,
    EXPERIMENT_FOLDER_RE,
    VALID_RUNPLZ_TARGETS,
    SiteConfig,
    classify_execution_scope,
    format_experiment_folder,
    index_sidecar_uris,
    parse_gcs_bucket_root,
    publish_experiment_metadata,
    render_cromwell_gcp_batch_config,
    render_experiment_yaml,
    render_nextflow_gcp_batch_config,
    render_nextflow_slurm_config,
)

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def test_site_config_loading_validation_and_case_enrichment() -> None:
    gcp = SiteConfig.from_file(EXAMPLES / "sites/gcp.yaml")
    assert gcp.provider == "gcp"
    assert gcp.project == "lccc-rubinsteyn-vincent-labs"
    assert gcp.region == "us-east1"
    assert gcp.zone == "us-east1-b"
    assert gcp.fallback_zones == ("us-east1-c", "us-east1-d")
    assert gcp.effective_nextflow_executor() == "google-batch"
    assert gcp.effective_wdl_executor() == "cromwell-gcpbatch"
    assert gcp.effective_runplz_target() == "gcp"
    assert gcp.effective_container_profile() == "docker"
    assert gcp.effective_compute_target() == "gcp-g2-l4"

    longleaf = SiteConfig.from_file(EXAMPLES / "sites/longleaf.yaml")
    assert longleaf.provider == "slurm"
    assert longleaf.effective_nextflow_executor() == "slurm"
    assert longleaf.effective_wdl_executor() == "miniwdl"
    assert longleaf.effective_snakemake_executor() == "slurm"
    assert longleaf.effective_container_profile() == "singularity"

    local = SiteConfig.from_file(EXAMPLES / "sites/local.yaml")
    assert local.provider == "local"
    assert local.effective_nextflow_executor() == "local"
    assert local.effective_wdl_executor() == "miniwdl"

    assert SiteConfig.for_name_or_path("local").provider == "local"
    assert SiteConfig.for_name_or_path("slurm").provider == "slurm"
    with pytest.raises(FileNotFoundError):
        SiteConfig.for_name_or_path("nonexistent_site_profile.yaml")

    # Fail-loud validation on invalid GCP configs
    with pytest.raises(ValueError, match="project"):
        SiteConfig(provider="gcp", region="us-east1", work_bucket="gs://b")
    with pytest.raises(ValueError, match="region"):
        SiteConfig(provider="gcp", project="p", work_bucket="gs://b")
    with pytest.raises(ValueError, match="work_bucket"):
        SiteConfig(provider="gcp", project="p", region="us-east1")
    with pytest.raises(ValueError, match="gs://"):
        SiteConfig(provider="gcp", project="p", region="us-east1", work_bucket="/local/path")
    with pytest.raises(ValueError, match="match site region"):
        SiteConfig(
            provider="gcp",
            project="p",
            zone="us-east1-b",
            fallback_zones=("us-central1-a",),
            work_bucket="gs://b",
        )
    with pytest.raises(ValueError, match="provider"):
        SiteConfig(provider="azure")

    # enrich_case fills blank references without overriding explicit case values
    case = PatientCase.from_file(EXAMPLES / "colo829/case_colo829_gcp.yaml")
    assert case.genome_fasta == ""
    enriched = gcp.enrich_case(case)
    assert enriched.genome_fasta == gcp.references.grch38_fasta
    assert enriched.annotation_gtf == gcp.references.grch38_gtf
    assert enriched.cram_reference == gcp.references.grch38_fasta

    explicit = PatientCase(sample_id="X", genome_fasta="/custom/ref.fa")
    assert gcp.enrich_case(explicit).genome_fasta == "/custom/ref.fa"


def test_shared_nextflow_gcp_batch_and_slurm_configs(tmp_path: Path) -> None:
    gcp = SiteConfig.from_file(EXAMPLES / "sites/gcp.yaml")
    longleaf = SiteConfig.from_file(EXAMPLES / "sites/longleaf.yaml")
    case = PatientCase.from_file(EXAMPLES / "colo829/case_colo829_gcp.yaml")

    nf_gcp = render_nextflow_gcp_batch_config(gcp, sample_id="COLO829", experiment_name="exp1")
    assert "executor = 'google-batch'" in nf_gcp
    assert "workDir = 'gs://igi-sbx-984037-workflows/tsarun/nextflow-work/COLO829/exp1'" in nf_gcp
    assert "project = 'lccc-rubinsteyn-vincent-labs'" in nf_gcp
    assert "location = 'us-east1'" in nf_gcp
    assert "spot = true" in nf_gcp
    assert "serviceAccountEmail = 'tsarun-runner@lccc-rubinsteyn-vincent-labs.iam.gserviceaccount.com'" in nf_gcp

    nf_slurm = render_nextflow_slurm_config(longleaf)
    assert "executor = 'slurm'" in nf_slurm
    assert "apptainer {" in nf_slurm
    assert "queue = 'general'" in nf_slurm

    exp = ExperimentSpec(
        name="nf_shared_gcp",
        tracks=(
            TrackSpec(genomics="nf-core/sarek", orf_method="varcode", epitope_method="topiary", sequencing=("ILMN",)),
            TrackSpec(genomics="nf-core/oncoanalyser", sequencing=("ILMN",)),
            TrackSpec(genomics="nextneopi", sequencing=("ILMN",)),
            TrackSpec(genomics="nexus-sr", orf_method="exacto", epitope_method="topiary", sequencing=("ILMN",)),
            TrackSpec(genomics="lens", sequencing=("ILMN",)),
        ),
        include_precomputed_tsa=False,
    )
    plan = plan_experiment(case, exp, out_dir=tmp_path, site=gcp)
    bundle = write_script_bundle(plan, out_dir=tmp_path, case=case, site=gcp)
    assert (tmp_path / "configs/gcp_batch.nextflow.config").is_file()
    assert Path(bundle.site_json).is_file()

    by_pid = {s.pipeline_id: s for s in plan.steps}
    for nf_pid in ("nf-core/sarek", "nf-core/oncoanalyser", "nextneopi", "nexus-sr"):
        step = by_pid[nf_pid]
        assert step.execution_scope == "controller"
        assert "configs/gcp_batch.nextflow.config" in step.shell_command
        assert "-profile docker" in step.shell_command
    assert "--vep_cache gs://pirl-omics-refs/vep_cache/115_GRCh38" in by_pid["nf-core/sarek"].shell_command
    assert "--ref_data_hmf_data_path gs://pirl-omics-refs/hmf_pipeline_resources/v3.0.1" in by_pid["nf-core/oncoanalyser"].shell_command

    # LENS/RAFT injects shared GCP Batch config via .nextflow.config includeConfig AND -n flag
    lens_step = by_pid["lens"]
    assert lens_step.execution_scope == "controller"
    raft_nf_files = [v for k, v in lens_step.generated_files.items() if k.endswith("raft_nextflow.config")]
    assert len(raft_nf_files) == 1
    assert "includeConfig" in raft_nf_files[0]
    assert "gcp_batch.nextflow.config" in raft_nf_files[0]

    # Longleaf Slurm plan emits configs/slurm.nextflow.config
    slurm_dir = tmp_path / "slurm_out"
    slurm_plan = plan_experiment(case, exp, out_dir=slurm_dir, site=longleaf)
    write_script_bundle(slurm_plan, out_dir=slurm_dir, site=longleaf)
    assert (slurm_dir / "configs/slurm.nextflow.config").is_file()
    slurm_sarek = {s.pipeline_id: s for s in slurm_plan.steps}["nf-core/sarek"]
    assert "configs/slurm.nextflow.config" in slurm_sarek.shell_command
    assert "-profile singularity" in slurm_sarek.shell_command


def test_nexus_sr_lr_and_nexus_exacto_pairing(tmp_path: Path) -> None:
    gcp = SiteConfig.from_file(EXAMPLES / "sites/gcp.yaml")
    case = PatientCase.from_file(EXAMPLES / "colo829/case_colo829_gcp.yaml")

    assert get_pipeline("nexus-exacto").id == "nexus-exacto"
    assert get_pipeline("peptide_prediction_exacto").id == "nexus-exacto"

    exp = ExperimentSpec(
        name="nexus_exacto_matrix",
        tracks=(
            TrackSpec(genomics="nexus-sr", orf_method="exacto", epitope_method="topiary", sequencing=("ILMN",)),
            TrackSpec(genomics="nexus-lr", orf_method="exacto", epitope_method="topiary", sequencing=("PacBio",)),
            TrackSpec(genomics="nexus-exacto", sequencing=("PacBio",)),
            TrackSpec(genomics="nexus-exacto", epitope_method="topiary", sequencing=("PacBio",)),
        ),
        include_precomputed_tsa=False,
    )
    plan = plan_experiment(case, exp, out_dir=tmp_path, site=gcp)
    assert validate_plan_provenance(plan, case) == []
    write_script_bundle(plan, out_dir=tmp_path, case=case, site=gcp)

    by_id = plan.step_map()
    sr_step = by_id["s1_nexus_sr_t0_ilmn"]
    assert "nexus run --nf-workflow variant_calling_short-read-dna-somatic.nf" in sr_step.shell_command
    assert "isoform_characterization_short-read.nf" in sr_step.shell_command
    assert "-params-file" in sr_step.shell_command
    sr_tsv = next(v for k, v in sr_step.generated_files.items() if k.endswith("_nexus_samples.tsv"))
    assert "normal_sample_id\tsex" in sr_tsv.splitlines()[0]

    lr_step = by_id["s1_nexus_lr_t0_pacbio"]
    assert "nexus run --nf-workflow variant_calling_long-read-dna-somatic.nf" in lr_step.shell_command
    assert "isoform_characterization_long-read.nf" in lr_step.shell_command
    lr_params = yaml.safe_load(
        next(v for k, v in lr_step.generated_files.items() if k.endswith("_nexus_dna_params.yaml"))
    )
    assert lr_params["methods"] == "clairs,deepsomatic,severus"
    assert lr_params["reference_genome_fasta_file"] == gcp.references.grch38_fasta

    # Chained Stage-2 exacto downstream of both nexus-sr and nexus-lr
    assert "s2_nexus_exacto_t0_ilmn" in by_id
    assert "s2_nexus_exacto_t0_pacbio" in by_id
    assert by_id["s2_nexus_exacto_t0_ilmn"].depends_on == ("s1_nexus_sr_t0_ilmn",)
    assert by_id["s2_nexus_exacto_t0_pacbio"].depends_on == ("s1_nexus_lr_t0_pacbio",)
    exacto_s2 = by_id["s2_nexus_exacto_t0_pacbio"]
    assert "exacto call-rna-transcript-vars" in exacto_s2.shell_command
    assert "exacto integrate-vars" in exacto_s2.shell_command
    assert "docker run" not in exacto_s2.shell_command  # avoids Docker-in-Docker on remote worker

    # Native nexus-exacto Nextflow subworkflow feeds both direct tsamerge and Topiary
    nx_ex = by_id["s1_nexus_exacto_t0_pacbio"]
    assert nx_ex.execution_scope == "controller"
    assert "peptide_prediction_exacto.nf" in nx_ex.shell_command
    ex_params = yaml.safe_load(
        next(v for k, v in nx_ex.generated_files.items() if k.endswith("_nexus_exacto_params.yaml"))
    )
    assert ex_params["reference_proteome_fasta_file"] == gcp.references.proteome_fasta
    assert ex_params["exacto"]["call_somatic_dna_vars_extra_args"] == "--preset pb"

    formats = {(r.genomics, r.orf_method, r.epitope_method): r.format for r in plan.tsa_runs}
    assert formats[("Nexus-Exacto", "Exacto", "tsamerge")] == "exacto_tsv"
    assert formats[("Nexus-Exacto", "Exacto", "Topiary")] == "topiary_fragments"

    # Direct Nextflow launcher override (bypassing `nexus run` wrapper)
    direct_exp = ExperimentSpec(
        name="nexus_direct_nf",
        tracks=(
            TrackSpec(
                genomics="nexus-lr",
                orf_method="varcode",
                epitope_method="topiary",
                sequencing=("PacBio",),
                params={"launcher": "nextflow"},
            ),
        ),
        include_precomputed_tsa=False,
    )
    direct_plan = plan_experiment(case, direct_exp, out_dir=tmp_path / "direct_nf", site=gcp)
    direct_lr = direct_plan.step_map()["s1_nexus_lr_t0_pacbio"]
    assert "nextflow run variant_calling_long-read-dna-somatic.nf" in direct_lr.shell_command
    assert "configs/gcp_batch.nextflow.config" in direct_lr.shell_command


def test_lens_raft_cli_and_manifest_schema(tmp_path: Path) -> None:
    gcp = SiteConfig.from_file(EXAMPLES / "sites/gcp.yaml")
    case = PatientCase.from_file(EXAMPLES / "colo829/case_colo829_gcp.yaml")
    exp = ExperimentSpec(
        name="lens_raft_test",
        tracks=(TrackSpec(genomics="lens", sequencing=("ILMN",)),),
        include_precomputed_tsa=False,
    )
    plan = plan_experiment(case, exp, out_dir=tmp_path, site=gcp)
    lens_step = plan.step_map()["s1_lens_t0_ilmn"]

    assert "raft.py init-project -p s1_lens_t0_ilmn" in lens_step.shell_command
    assert "raft.py load-manifest -p s1_lens_t0_ilmn -c s1_lens_t0_ilmn_lens_manifest.csv" in lens_step.shell_command
    assert f"raft.py load-reference -p s1_lens_t0_ilmn -f {gcp.references.lens_refs}" in lens_step.shell_command
    assert "raft.py load-module -p s1_lens_t0_ilmn -m lens" in lens_step.shell_command
    assert "raft.py run-workflow -p s1_lens_t0_ilmn -w main -n" in lens_step.shell_command

    csv_txt = lens_step.generated_files["configs/s1_lens_t0_ilmn_lens_manifest.csv"]
    assert csv_txt.splitlines()[0] == "Sample_ID,Patient_ID,File_Prefix,Dataset,Treatment,Sample_Type,Sequencing_Method,Tissue"
    raft_cfg = json.loads(lens_step.generated_files["configs/s1_lens_t0_ilmn_raft.cfg"])
    assert raft_cfg["filesystem"]["references"] == gcp.references.lens_refs
    assert "nextflow_modules" in raft_cfg["nextflow_repos"]


def test_magnetar_and_openvax_manifest_schema_and_controller_dispatch(tmp_path: Path) -> None:
    gcp = SiteConfig.from_file(EXAMPLES / "sites/gcp.yaml")
    case = PatientCase.from_file(EXAMPLES / "colo829/case_colo829_gcp.yaml")
    exp = ExperimentSpec(
        name="mag_ovx_gcp",
        tracks=(
            TrackSpec(genomics="magnetar", orf_method="varcode", epitope_method="topiary", sequencing=("ILMN", "PacBio")),
            TrackSpec(genomics="openvax", sequencing=("ILMN",)),
        ),
        include_precomputed_tsa=False,
    )
    plan = plan_experiment(case, exp, out_dir=tmp_path, site=gcp)
    bundle = write_script_bundle(plan, out_dir=tmp_path, case=case, site=gcp)

    mag_step = plan.step_map()["s1_magnetar_t0_ilmn_pacbio"]
    ovx_step = plan.step_map()["s1_openvax_t0_ilmn"]
    assert mag_step.execution_scope == "controller"
    assert ovx_step.execution_scope == "controller"

    # Verify exact magnetar.patient_manifest.v1 schema
    mag_manifest = yaml.safe_load(mag_step.generated_files["configs/s1_magnetar_t0_ilmn_pacbio_magnetar.yaml"])
    assert mag_manifest["patient"]["id"] == "COLO829"
    assert mag_manifest["patient"]["cancer_type"] == "SKCM"
    assert mag_manifest["patient"]["hla"] == list(case.hla_alleles)
    assert mag_manifest["reference"]["build"] == "GRCh38"
    assert mag_manifest["reference"]["genome"] == gcp.references.grch38_fasta
    assert mag_manifest["reference"]["gtf"] == gcp.references.grch38_gtf
    assert len(mag_manifest["samples"]) == 6
    platforms = {s["platform"] for s in mag_manifest["samples"]}
    assays = {s["assay"] for s in mag_manifest["samples"]}
    assert platforms == {"illumina", "pacbio_hifi"}
    assert assays == {"wgs", "bulk_rna"}

    prof = yaml.safe_load(mag_step.generated_files["configs/s1_magnetar_t0_ilmn_pacbio_magnetar_profile.yaml"])
    assert prof["backend"] == "gcp"
    assert prof["gcp_project"] == gcp.project
    assert prof["gcp_zone"] == gcp.zone
    assert prof["gpu_model"] == "L4"

    assert "magnetar run --manifest" in mag_step.shell_command
    assert "--backend gcp" in mag_step.shell_command
    assert "--gpu --gpu-type L4" in mag_step.shell_command
    assert "openvax run --manifest" in ovx_step.shell_command
    assert "--profile" in ovx_step.shell_command

    # Ensure controller steps are NOT decorated with @app.function in runplz_app.py
    rp_src = Path(bundle.runplz_script).read_text(encoding="utf-8")
    tree = ast.parse(rp_src)
    funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    assert "controller_step_s1_magnetar_t0_ilmn_pacbio" in funcs
    assert funcs["controller_step_s1_magnetar_t0_ilmn_pacbio"].decorator_list == []
    assert "controller_step_s1_openvax_t0_ilmn" in funcs
    assert funcs["controller_step_s1_openvax_t0_ilmn"].decorator_list == []
    assert "step_s3_magnetar_varcode_topiary_t0_ilmn_pacbio" in funcs
    assert len(funcs["step_s3_magnetar_varcode_topiary_t0_ilmn_pacbio"].decorator_list) == 1


def test_wdl_cromwell_gcpbatch_and_miniwdl_fallback(tmp_path: Path) -> None:
    gcp = SiteConfig.from_file(EXAMPLES / "sites/gcp.yaml")
    gcp_miniwdl = SiteConfig(
        name="gcp-miniwdl",
        provider="gcp",
        project="lccc-rubinsteyn-vincent-labs",
        zone="us-east1-b",
        work_bucket="gs://pirl-tsarun-work",
        results_bucket="gs://pirl-tsarun-results",
        wdl_executor="miniwdl",
    )
    case = PatientCase.from_file(EXAMPLES / "colo829/case_colo829_gcp.yaml")

    hocon = render_cromwell_gcp_batch_config(gcp, sample_id="COLO829", experiment_name="wdl_test")
    assert 'default = "GCPBATCH"' in hocon
    assert "cromwell.backend.google.batch.GcpBatchBackendLifecycleActorFactory" in hocon
    assert 'project = "lccc-rubinsteyn-vincent-labs"' in hocon
    assert 'location = "us-east1"' in hocon
    assert "preemptible = 2" in hocon

    exp = ExperimentSpec(
        name="wdl_test",
        tracks=(
            TrackSpec(genomics="immunonx", orf_method="varcode", epitope_method="topiary", sequencing=("ILMN",)),
            TrackSpec(genomics="gatk4-mutect2-wdl", orf_method="varcode", epitope_method="topiary", sequencing=("ILMN",)),
            TrackSpec(genomics="hifi-somatic-wdl", orf_method="varcode", epitope_method="topiary", sequencing=("PacBio",)),
        ),
        include_precomputed_tsa=False,
    )
    plan_cb = plan_experiment(case, exp, out_dir=tmp_path / "cb", site=gcp)
    write_script_bundle(plan_cb, out_dir=tmp_path / "cb", site=gcp)
    assert (tmp_path / "cb/configs/cromwell_gcp_batch.conf").is_file()
    for pid in ("immunonx", "gatk4-mutect2-wdl", "hifi-somatic-wdl"):
        step = {s.pipeline_id: s for s in plan_cb.steps}[pid]
        assert step.execution_scope == "controller"
        assert "cromwell -Dconfig.file=" in step.shell_command
        assert "cromwell_gcp_batch.conf" in step.shell_command

    plan_mw = plan_experiment(case, exp, out_dir=tmp_path / "mw", site=gcp_miniwdl)
    for pid in ("immunonx", "gatk4-mutect2-wdl", "hifi-somatic-wdl"):
        step = {s.pipeline_id: s for s in plan_mw.steps}[pid]
        assert step.execution_scope == "worker"
        assert "miniwdl run " in step.shell_command


def test_controller_vs_worker_dispatch_across_all_runplz_targets(tmp_path: Path) -> None:
    gcp = SiteConfig.from_file(EXAMPLES / "sites/gcp.yaml")
    case = PatientCase.from_file(EXAMPLES / "colo829/case_colo829_gcp.yaml")
    exp = ExperimentSpec(
        name="dispatch_test",
        tracks=(
            TrackSpec(genomics="magnetar", orf_method="varcode", epitope_method="topiary", sequencing=("ILMN",)),
            TrackSpec(genomics="smaht-dac", orf_method="varcode", epitope_method="topiary", sequencing=("PacBio",)),
        ),
        include_precomputed_tsa=False,
    )
    plan = plan_experiment(case, exp, out_dir=tmp_path, site=gcp)
    assert classify_execution_scope("runplz", "magnetar", gcp) == "controller"
    assert classify_execution_scope("cwl", "smaht-dac", gcp) == "worker"
    assert classify_execution_scope("python", "topiary", gcp) == "worker"

    expected_cfg = {
        "gcp": "GcpConfig(",
        "slurm": "SlurmConfig(",
        "aws": "AwsConfig(",
        "brev": "BrevConfig(",
        "modal": "ModalConfig(",
        "colab": "ColabConfig(",
        "ssh": "SshConfig(",
        "local": 'App("tsarun-COLO829-dispatch_test")',
    }
    sched = build_compute_schedule(plan, target="gcp-g2-l4", max_parallel=4)
    for target in VALID_RUNPLZ_TARGETS:
        src = render_runplz_app(plan, sched, site=gcp if target == "gcp" else None, target_backend=target)
        compile(src, f"runplz_app_{target}.py", "exec")
        assert expected_cfg[target] in src
        assert "def controller_step_s1_magnetar_t0_ilmn()" in src
        assert "def step_s1_smaht_dac_t0_pacbio()" in src

    rp_summary = execute_runplz(plan, out_dir=tmp_path / "rp_gcp", case=case, site=gcp, submit=False)
    assert rp_summary.ok
    assert rp_summary.backend == "runplz:gcp"
    assert "runplz gcp " in rp_summary.receipts[0].command

    with pytest.raises(ValueError, match="Unsupported runplz target"):
        execute_runplz(plan, out_dir=tmp_path / "bad", target_backend="k8s", submit=False)


def test_gcs_cross_stage_staging_sidecars_and_preflight_scope(tmp_path: Path) -> None:
    gcp = SiteConfig.from_file(EXAMPLES / "sites/gcp.yaml")
    case = PatientCase.from_file(EXAMPLES / "colo829/case_colo829_gcp.yaml")

    assert index_sidecar_uris("gs://b/sample.bam") == ("gs://b/sample.bam.bai",)
    assert index_sidecar_uris("gs://b/sample.vcf.gz") == ("gs://b/sample.vcf.gz.tbi", "gs://b/sample.vcf.gz.csi")
    assert index_sidecar_uris("gs://b/GRCh38.fa") == ("gs://b/GRCh38.fa.fai",)

    exp = ExperimentSpec(
        name="gcs_staging_test",
        tracks=(
            TrackSpec(genomics="smaht-dac", orf_method="varcode", epitope_method="topiary", sequencing=("PacBio",)),
            TrackSpec(genomics="magnetar", orf_method="varcode", epitope_method="topiary", sequencing=("ILMN",)),
        ),
        include_precomputed_tsa=False,
    )
    plan = plan_experiment(case, exp, out_dir=tmp_path, site=gcp)
    by_id = plan.step_map()

    # Worker step with direct gs:// inputs localizes BAMs, .bai sidecars, reference FASTA, and rewrites CWL JSON
    assert EXPERIMENT_FOLDER_RE.match(plan.experiment_folder)
    assert plan.experiment_folder.endswith("-colo829-gcs-staging-test")
    exp_gcs_prefix = f"gs://tsamerge-experiments-us-east1/{plan.experiment_folder}"

    cwl_step = by_id["s1_smaht_dac_t0_pacbio"]
    assert cwl_step.execution_scope == "worker"
    assert "_tsarun_gcs cp" in cwl_step.shell_command
    assert ".bam.bai" in cwl_step.shell_command
    assert "GRCh38.d1.vd1.fa.fai" in cwl_step.shell_command
    assert f"{exp_gcs_prefix}/steps/s1_smaht_dac_t0_pacbio/" in cwl_step.shell_command
    assert cwl_step.remote_outputs["somatic_vcf"].startswith(f"{exp_gcs_prefix}/steps/s1_smaht_dac_t0_pacbio/")

    # Controller step does NOT localize direct gs:// inputs onto controller disk, only publishes curated outputs
    mag_step = by_id["s1_magnetar_t0_ilmn"]
    assert mag_step.execution_scope == "controller"
    assert 'mkdir -p "${TSARUN_STEP_STAGE}/inputs"' not in mag_step.shell_command
    assert "Publish curated outputs to GCS results_bucket" in mag_step.shell_command

    # Downstream worker step fetches upstream curated VCF from GCS, exports PYENSEMBL_CACHE_DIR, and uses portable python3
    top_step = by_id["s3_magnetar_varcode_topiary_t0_ilmn"]
    assert top_step.execution_scope == "worker"
    assert "export PYENSEMBL_CACHE_DIR=/refs/pyensembl" in top_step.shell_command
    assert f"{exp_gcs_prefix}/steps/s1_magnetar_t0_ilmn/COLO829_T0_ILMN.somatic.vcf.gz" in top_step.shell_command
    assert "python3 -m tsarun.prep stamp-provenance-header" in top_step.shell_command

    # Preflight on backend="runplz" delegates worker-only binaries instead of failing locally
    pf = run_preflight(plan, case, backend="runplz", site=gcp)
    assert any(c.name == "site_profile" and c.status == "ok" for c in pf.checks)
    cwl_checks = [c for c in pf.checks if c.name == "cwltool"]
    assert len(cwl_checks) == 1
    assert cwl_checks[0].status == "ok"


def test_colo829_gcp_end_to_end_dry_run_cli(tmp_path: Path) -> None:
    out_dir = tmp_path / "colo829_gcp_bundle"
    rc_plan = main(
        [
            "plan",
            "--case",
            str(EXAMPLES / "colo829/case_colo829_gcp.yaml"),
            "--experiment",
            str(EXAMPLES / "colo829/experiment_colo829_cloud.yaml"),
            "--site",
            str(EXAMPLES / "sites/gcp.yaml"),
            "-o",
            str(out_dir),
        ]
    )
    assert rc_plan == 0
    assert (out_dir / "site.json").is_file()
    assert (out_dir / "configs/gcp_batch.nextflow.config").is_file()
    assert (out_dir / "configs/cromwell_gcp_batch.conf").is_file()
    assert (out_dir / "COLO829_tsamerge_runs.json").is_file()
    assert (out_dir / "COLO829_tsamerge_runs.tsv").is_file()

    plan_doc = json.loads((out_dir / "plan.json").read_text(encoding="utf-8"))
    assert plan_doc["site"]["name"] == "gcp-pirl"
    assert len(plan_doc["tsa_runs"]) >= 40
    scopes = {s["execution_scope"] for s in plan_doc["steps"]}
    assert scopes == {"controller", "worker"}

    dag_md = (out_dir / "dag.md").read_text(encoding="utf-8")
    assert "Steps & Dispatch Scope" in dag_md
    assert "gcp-pirl" in dag_md

    rp_dir = tmp_path / "colo829_gcp_runplz"
    rc_run = main(
        [
            "run",
            "--case",
            str(EXAMPLES / "colo829/case_colo829_gcp.yaml"),
            "--experiment",
            str(EXAMPLES / "colo829/experiment_colo829_cloud.yaml"),
            "--site",
            str(EXAMPLES / "sites/gcp.yaml"),
            "--backend",
            "runplz",
            "-o",
            str(rp_dir),
            "--json",
        ]
    )
    assert rc_run == 0
    rp_src = (rp_dir / "runplz_app.py").read_text(encoding="utf-8")
    compile(rp_src, str(rp_dir / "runplz_app.py"), "exec")
    assert "GcpConfig(" in rp_src
    assert "ghcr.io/pirl-unc/tsarun-runner:latest" in rp_src

    rc_sched = main(
        [
            "schedule",
            "--case",
            str(EXAMPLES / "colo829/case_colo829_gcp.yaml"),
            "--experiment",
            str(EXAMPLES / "colo829/experiment_colo829_cloud.yaml"),
            "--site",
            str(EXAMPLES / "sites/gcp.yaml"),
            "--budget-usd",
            "500.0",
            "-o",
            str(out_dir),
            "--json",
        ]
    )
    assert rc_sched == 0

    rc_pf = main(
        [
            "preflight",
            "--case",
            str(EXAMPLES / "colo829/case_colo829_gcp.yaml"),
            "--experiment",
            str(EXAMPLES / "colo829/experiment_colo829_cloud.yaml"),
            "--site",
            str(EXAMPLES / "sites/gcp.yaml"),
            "--backend",
            "runplz",
            "-o",
            str(out_dir),
            "--json",
        ]
    )
    assert rc_pf == 0


def test_gcp_boot_image_defaults_snap_gcloud_and_credentials_preflight(tmp_path: Path) -> None:
    # CPU GCP site defaults to Ubuntu 24.04 LTS (never deprecated common-cu123-py310)
    cpu_site = SiteConfig(
        name="gcp-cpu-private",
        provider="gcp",
        project="lccc-rubinsteyn-vincent-labs",
        zone="us-east1-b",
        work_bucket="gs://igi-sbx-984037-workflows",
        results_bucket="gs://igi-sbx-984037-results",
        no_address=True,
        iap_tunnel=True,
        use_docker=False,
    )
    assert cpu_site.effective_image_family() == DEFAULT_GCP_CPU_IMAGE_FAMILY
    assert cpu_site.effective_image_project() == DEFAULT_GCP_CPU_IMAGE_PROJECT
    assert cpu_site.use_docker is False
    cpu_dict = cpu_site.to_dict()
    assert cpu_dict["image_family"] == DEFAULT_GCP_CPU_IMAGE_FAMILY
    assert cpu_dict["image_project"] == DEFAULT_GCP_CPU_IMAGE_PROJECT
    assert cpu_dict["use_docker"] is False

    # GPU GCP site defaults to Ubuntu accelerator image family
    gpu_site = SiteConfig.from_file(EXAMPLES / "sites/gcp.yaml")
    assert gpu_site.effective_image_family() == DEFAULT_GCP_GPU_IMAGE_FAMILY
    assert gpu_site.effective_image_project() == DEFAULT_GCP_GPU_IMAGE_PROJECT
    assert gpu_site.use_docker is True

    # Explicit override survives from_dict -> to_dict -> render_runplz_app
    custom_site = SiteConfig.from_dict(
        {
            "name": "gcp-custom",
            "provider": "gcp",
            "project": "lccc-rubinsteyn-vincent-labs",
            "zone": "us-east1-b",
            "work_bucket": "gs://igi-sbx-984037-workflows",
            "results_bucket": "gs://igi-sbx-984037-results",
            "image_family": "my-custom-family",
            "image_project": "my-custom-project",
            "use_docker": False,
        }
    )
    case = PatientCase.from_file(EXAMPLES / "colo829/case_colo829_gcp.yaml")
    exp = ExperimentSpec(
        name="img_check",
        tracks=(TrackSpec(genomics="smaht-dac", orf_method="varcode", epitope_method="topiary", sequencing=("PacBio",)),),
        include_precomputed_tsa=False,
    )
    plan = plan_experiment(case, exp, out_dir=tmp_path / "custom", site=custom_site)
    sched = build_compute_schedule(plan, target="gcp-c3-standard-16", max_parallel=2)
    rp_src = render_runplz_app(plan, sched, site=custom_site, target_backend="gcp")
    compile(rp_src, "runplz_app_custom.py", "exec")
    assert "image_family='my-custom-family'" in rp_src
    assert "image_project='my-custom-project'" in rp_src
    assert "use_docker=False" in rp_src

    # Ubuntu GCE snap gcloud fallback is emitted inside unified _tsarun_gcs
    cwl_step = plan.step_map()["s1_smaht_dac_t0_pacbio"]
    assert "elif [ -x /snap/bin/gcloud ]; then" in cwl_step.shell_command
    assert '/snap/bin/gcloud storage "$sub" "$@"' in cwl_step.shell_command

    # GOOGLE_APPLICATION_CREDENTIALS project-mismatch detection
    wrong_sa = tmp_path / "wrong_project.json"
    wrong_sa.write_text(json.dumps({"type": "service_account", "project_id": "other-project-123"}), encoding="utf-8")
    right_sa = tmp_path / "right_project.json"
    right_sa.write_text(json.dumps({"type": "service_account", "project_id": "lccc-rubinsteyn-vincent-labs"}), encoding="utf-8")

    assert check_gcp_credentials_project(cpu_site, env={}) is None
    warn_item = check_gcp_credentials_project(
        cpu_site, backend="script", env={"GOOGLE_APPLICATION_CREDENTIALS": str(wrong_sa)}
    )
    assert warn_item is not None
    assert warn_item.status == "warning"
    assert "other-project-123" in warn_item.detail
    assert "lccc-rubinsteyn-vincent-labs" in warn_item.detail

    blocker_item = check_gcp_credentials_project(
        cpu_site, backend="local", env={"GOOGLE_APPLICATION_CREDENTIALS": str(wrong_sa)}
    )
    assert blocker_item is not None
    assert blocker_item.status == "blocker"

    ok_item = check_gcp_credentials_project(
        cpu_site, backend="local", env={"GOOGLE_APPLICATION_CREDENTIALS": str(right_sa)}
    )
    assert ok_item is not None
    assert ok_item.status == "ok"

    missing_item = check_gcp_credentials_project(
        cpu_site, backend="local", env={"GOOGLE_APPLICATION_CREDENTIALS": str(tmp_path / "nope.json")}
    )
    assert missing_item is not None
    assert missing_item.status == "warning"


def test_real_lccc_gcp_manifests_and_magnetar_private_vpc_passthrough(tmp_path: Path) -> None:
    from tsarun.site import build_magnetar_runtime_profile

    lccc = SiteConfig.from_file(EXAMPLES / "sites/gcp_lccc.yaml")
    assert lccc.provider == "gcp"
    assert lccc.project == "lccc-rubinsteyn-vincent-labs"
    assert lccc.no_address is True
    assert lccc.iap_tunnel is True
    assert lccc.use_docker is False
    assert lccc.effective_wdl_executor() == "miniwdl"

    prof = build_magnetar_runtime_profile(lccc)
    assert prof["gcp_project"] == "lccc-rubinsteyn-vincent-labs"
    assert prof["gcp_zone"] == "us-east1-b"
    assert prof["gcp_network"] == lccc.network
    assert prof["gcp_subnet"] == lccc.subnet
    assert prof["gcp_no_address"] is True
    assert prof["gcp_iap_tunnel"] is True
    assert prof["gcp_service_account"] == lccc.service_account
    assert prof["gcp_scopes"] == "storage-rw"
    assert prof["gcp_spot"] is True
    assert prof["gcp_spot_fallback_to_on_demand"] is True
    assert prof["gcp_fallback_zones"] == ["us-east1-c", "us-east1-d"]

    # Zero placeholder URIs in site or real COLO829 / HCC1395 LCCC manifests
    for rel in (
        "sites/gcp_lccc.yaml",
        "colo829/case_colo829_gcp_lccc.yaml",
        "hcc1395/case_hcc1395_gcp_lccc.yaml",
    ):
        txt = (EXAMPLES / rel).read_text(encoding="utf-8")
        assert "pirl-omics-" not in txt
        assert "pirl-tsarun-" not in txt

    # Both COLO829 and HCC1395 real-GCS manifests plan cleanly and generate valid thin runplz_app.py
    hcc_case = PatientCase.from_file(EXAMPLES / "hcc1395/case_hcc1395_gcp_lccc.yaml")
    hcc_exp = ExperimentSpec.from_file(EXAMPLES / "hcc1395/experiment_hcc1395_cloud.yaml")
    hcc_plan = plan_experiment(hcc_case, hcc_exp, out_dir=tmp_path / "hcc", site=lccc)
    assert validate_plan_provenance(hcc_plan, hcc_case) == []
    assert len(hcc_plan.steps) >= 10
    hcc_bundle = write_script_bundle(hcc_plan, out_dir=tmp_path / "hcc", case=hcc_case, site=lccc)
    hcc_rp = Path(hcc_bundle.runplz_script).read_text(encoding="utf-8")
    compile(hcc_rp, "hcc_runplz_app.py", "exec")
    assert "from tsarun.runners import run_cloud_dag" in hcc_rp
    assert "no_address=True" in hcc_rp
    assert "iap_tunnel=True" in hcc_rp
    assert "use_docker=False" in hcc_rp

    colo_case = PatientCase.from_file(EXAMPLES / "colo829/case_colo829_gcp_lccc.yaml")
    colo_exp = ExperimentSpec.from_file(EXAMPLES / "colo829/experiment_colo829_cloud.yaml")
    colo_plan = plan_experiment(colo_case, colo_exp, out_dir=tmp_path / "colo", site=lccc)
    assert validate_plan_provenance(colo_plan, colo_case) == []
    assert len(colo_plan.steps) >= 5
    colo_bundle = write_script_bundle(colo_plan, out_dir=tmp_path / "colo", case=colo_case, site=lccc)
    compile(Path(colo_bundle.runplz_script).read_text(encoding="utf-8"), "colo_runplz_app.py", "exec")


def test_unified_tsamerge_experiments_bucket_timestamp_and_metadata(tmp_path: Path) -> None:
    import shutil

    from tsarun.site import build_magnetar_runtime_profile

    # Both GCP site profiles target gs://tsamerge-experiments-us-east1 and keep transient scratch in work_bucket
    for site_rel in ("sites/gcp.yaml", "sites/gcp_lccc.yaml"):
        site = SiteConfig.from_file(EXAMPLES / site_rel)
        assert site.results_bucket == DEFAULT_EXPERIMENTS_BUCKET
        assert site.work_bucket == "gs://igi-sbx-984037-workflows/tsarun"
        prof = build_magnetar_runtime_profile(site)
        assert prof["handoff_root"] == "gs://igi-sbx-984037-workflows/tsarun/magnetar-handoff"

    assert parse_gcs_bucket_root("gs://tsamerge-experiments-us-east1/nested/sub") == DEFAULT_EXPERIMENTS_BUCKET

    # Canonical UTC timestamp naming + idempotent preservation of an existing timestamped folder for resume
    est = timezone(timedelta(hours=-5))
    ts = datetime(2026, 12, 29, 13, 30, 45, tzinfo=est)
    folder = format_experiment_folder("COLO829", "gcp_smoke", timestamp=ts)
    assert folder == "2026-12-29-18h30m45s-colo829-gcp-smoke"
    assert format_experiment_folder("COLO829", "gcp_smoke", experiment_folder=folder) == folder
    assert format_experiment_folder("COLO829", folder) == folder

    # Planning pins one shared UTC folder across every step and supports CLI --experiment-folder resume
    lccc = SiteConfig.from_file(EXAMPLES / "sites/gcp_lccc.yaml")
    out_dir = tmp_path / "pinned_run"
    rc = main(
        [
            "plan",
            "--case",
            str(EXAMPLES / "colo829/case_colo829_gcp_lccc.yaml"),
            "--site",
            str(EXAMPLES / "sites/gcp_lccc.yaml"),
            "--name",
            "gcp_smoke",
            "--experiment-folder",
            folder,
            "--timepoints",
            "T0",
            "--sequencing",
            "ILMN",
            "--genomics",
            "magnetar",
            "--orf",
            "varcode",
            "--epitope",
            "topiary",
            "-o",
            str(out_dir),
        ]
    )
    assert rc == 0
    assert (out_dir / "EXPERIMENT.yaml").is_file()
    exp_doc = yaml.safe_load((out_dir / "EXPERIMENT.yaml").read_text(encoding="utf-8"))
    assert exp_doc["schema"] == "tsamerge.experiment.v1"
    assert exp_doc["folder"] == folder
    assert exp_doc["uri"] == f"{DEFAULT_EXPERIMENTS_BUCKET}/{folder}/"
    assert exp_doc["sample_id"] == "COLO829"
    assert exp_doc["timestamp_utc"] == "2026-12-29T18:30:45Z"

    plan_doc = json.loads((out_dir / "plan.json").read_text(encoding="utf-8"))
    assert plan_doc["experiment_folder"] == folder
    for st in plan_doc["steps"]:
        for remote_uri in st["remote_outputs"].values():
            assert remote_uri.startswith(f"{DEFAULT_EXPERIMENTS_BUCKET}/{folder}/steps/{st['step_id']}/")

    rp_src = (out_dir / "runplz_app.py").read_text(encoding="utf-8")
    assert f"'folder': {folder!r}" in rp_src
    assert f"'results_bucket': {DEFAULT_EXPERIMENTS_BUCKET!r}" in rp_src

    # Verify publish_experiment_metadata uploads EXPERIMENT.yaml + summaries and triggers reindex
    gcs_root = tmp_path / "fake_gcs"
    calls: list[list[str]] = []

    def fake_gcloud(args):
        cmd = list(args)
        calls.append(cmd)
        sub = cmd[0]
        if sub == "cp":
            dst_uri = cmd[-1]
            dst_dir = gcs_root / dst_uri[5:].lstrip("/")
            dst_dir.mkdir(parents=True, exist_ok=True)
            for src in cmd[1:-1]:
                sp = Path(src)
                shutil.copy2(sp, dst_dir / sp.name)
            return ""
        if sub == "cat":
            p = gcs_root / cmd[1][5:].lstrip("/")
            if not p.is_file():
                raise RuntimeError(f"not found: {cmd[1]}")
            return p.read_text(encoding="utf-8")
        if sub == "ls":
            recursive = "-r" in cmd
            target = cmd[-1]
            p = gcs_root / target[5:].lstrip("/")
            if not p.exists():
                raise RuntimeError(f"missing: {target}")
            if not recursive:
                base = target.rstrip("/") + "/"
                return "\n".join(
                    f"{base}{c.name}/" if c.is_dir() else f"{base}{c.name}" for c in sorted(p.iterdir())
                ) + "\n"
            files = sorted(f for f in p.rglob("*") if f.is_file())
            total = sum(f.stat().st_size for f in files)
            return f"TOTAL: {len(files)} objects, {total} bytes\n"
        raise RuntimeError(f"unsupported fake cmd: {cmd}")

    local_yaml, remote_yaml, reindexed = publish_experiment_metadata(
        out_dir,
        folder=folder,
        sample_id="COLO829",
        experiment_name="gcp_smoke",
        site=lccc,
        backend="runplz:gcp",
        note="Verified smoke run",
        upload=True,
        reindex=True,
        runner=fake_gcloud,
    )
    assert local_yaml.is_file()
    assert remote_yaml == f"{DEFAULT_EXPERIMENTS_BUCKET}/{folder}/EXPERIMENT.yaml"
    uploaded_yaml = gcs_root / "tsamerge-experiments-us-east1" / folder / "EXPERIMENT.yaml"
    assert uploaded_yaml.is_file()
    assert "Verified smoke run" in uploaded_yaml.read_text(encoding="utf-8")
    assert any(c[0] == "cp" for c in calls)
    if reindexed:
        assert (gcs_root / "tsamerge-experiments-us-east1" / "INDEX.yaml").is_file()
        assert folder in (gcs_root / "tsamerge-experiments-us-east1" / "INDEX.yaml").read_text(encoding="utf-8")

    # Standalone render_experiment_yaml round-trips cleanly via yaml.safe_load
    raw_yaml = render_experiment_yaml(
        folder=folder,
        uri=f"{DEFAULT_EXPERIMENTS_BUCKET}/{folder}/",
        sample_id="COLO829",
        experiment_name="gcp_smoke",
        backend="local",
        note="Unit check",
    )
    parsed = yaml.safe_load(raw_yaml)
    assert parsed["folder"] == folder
    assert parsed["note"] == "Unit check"
