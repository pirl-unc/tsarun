"""Tests for compute scheduling, budget guardrails, preflight QC, live monitoring, failure forensics, and prep."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tsarun.cli import main
from tsarun.monitor import RunMonitor, render_dashboard_html
from tsarun.planner import ExecutionPlan, PlannedStep, PlannedTSARun, plan_experiment
from tsarun.preflight import check_local_input_file, run_doctor, run_preflight
from tsarun.prep import filter_canonical_csq
from tsarun.report import audit_artifact, build_run_report, diagnose_failure, render_report_markdown
from tsarun.runners import execute_local, write_script_bundle
from tsarun.schedule import build_compute_schedule
from tsarun.schema import ExperimentSpec, PatientCase, TrackSpec

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def test_compute_schedule_waves_critical_path_and_budget(tmp_path: Path) -> None:
    case = PatientCase.from_file(EXAMPLES / "patient_longitudinal_multimodal.yaml")
    exp = ExperimentSpec.from_file(EXAMPLES / "colo829/experiment_colo829_cloud.yaml")
    plan = plan_experiment(case, exp, out_dir=tmp_path)

    sched = build_compute_schedule(plan, target="gcp-c3-standard-16", max_parallel=6, budget_usd=500.0)
    assert len(sched.waves) >= 2
    assert len(sched.critical_path) >= 2
    assert sched.serial_duration_s >= sched.scheduled_wall_clock_s > 0
    assert sched.parallel_speedup >= 1.0
    assert sched.budget.estimated_usd > 0
    assert sched.budget.over_budget is False
    assert sched.budget.upper_bound_usd >= sched.budget.estimated_usd

    md = sched.to_markdown()
    assert "## Wave Schedule" in md
    assert "Critical Path" in md

    # Tight budget triggers over_budget flag and blocks execute_local
    tight = build_compute_schedule(plan, target="gcp-c3-standard-16", max_parallel=6, budget_usd=0.01)
    assert tight.budget.over_budget is True
    with pytest.raises(RuntimeError, match="exceeds budget cap"):
        execute_local(plan, out_dir=tmp_path, target="gcp-c3-standard-16", budget_usd=0.01, quiet=True)


def test_preflight_checks_missing_empty_and_bgzf_truncation(tmp_path: Path) -> None:
    missing = check_local_input_file("missing_vcf", str(tmp_path / "nope.vcf"))
    assert missing[0].status == "blocker"

    empty = tmp_path / "empty.vcf"
    empty.write_text("", encoding="utf-8")
    empty_res = check_local_input_file("empty_vcf", str(empty))
    assert empty_res[0].status == "blocker"
    assert "0 bytes" in empty_res[0].detail

    # Fake gzipped BAM missing the 28-byte BGZF EOF block + missing .bai
    trunc_bam = tmp_path / "trunc.bam"
    trunc_bam.write_bytes(b"\x1f\x8b" + b"\x00" * 64)
    bam_res = check_local_input_file("trunc_bam", str(trunc_bam))
    assert any("BGZF EOF" in c.detail and c.status == "warning" for c in bam_res)
    assert any(c.kind == "index_file" and c.status == "warning" for c in bam_res)

    # Doctor succeeds cleanly without hanging
    doc = run_doctor(binaries=("python3", "definitely_not_a_real_binary_xyz"))
    assert any(c.name == "python3" and c.status == "ok" for c in doc.checks)
    assert any(c.name == "definitely_not_a_real_binary_xyz" and c.status == "warning" for c in doc.checks)


def test_canonical_csq_filter_and_nfcore_ep_prep_step(tmp_path: Path) -> None:
    vcf_in = tmp_path / "in.vep.vcf"
    vcf_in.write_text(
        "##fileformat=VCFv4.2\n"
        '##INFO=<ID=CSQ,Number=.,Type=String,Description="Format: Allele|Consequence|IMPACT|SYMBOL|Gene|Feature_type|Feature|BIOTYPE|CANONICAL|MANE_SELECT">\n'
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "chr7\t140753336\t.\tA\tT\t.\tPASS\tCSQ=T|missense_variant|MODERATE|BRAF|ENSG1|Transcript|ENST1|protein_coding|YES|NM_004333,T|missense_variant|MODERATE|BRAF|ENSG1|Transcript|ENST2|protein_coding||\n"
        "chr1\t1000\t.\tC\tG\t.\tPASS\tCSQ=G|intron_variant|MODIFIER|GENE2|ENSG2|Transcript|ENST3|protein_coding|YES|\n",
        encoding="utf-8",
    )
    vcf_out = tmp_path / "canon.vep.vcf"
    kept = filter_canonical_csq(vcf_in, vcf_out)
    assert kept == 1
    out_txt = vcf_out.read_text(encoding="utf-8")
    assert "ENST1" in out_txt
    assert "ENST2" not in out_txt
    assert "ENST3" not in out_txt

    # Verify planner auto-inserts canonical CSQ prep before nf-core/epitopeprediction
    case = PatientCase.from_dict(
        {
            "sample_id": "S_EP",
            "hla_alleles": ["HLA-A*01:01"],
            "timepoints": {
                "T0": {
                    "artifacts": [
                        {
                            "genomics_pipeline": "SMaHT",
                            "sequencing": ["ILMN"],
                            "vep_vcf": str(vcf_in),
                            "somatic_vcf": str(vcf_in),
                        }
                    ]
                }
            },
        }
    )
    exp = ExperimentSpec(
        tracks=(TrackSpec(genomics="SMaHT", epitope_method="nf-core/epitopeprediction", sequencing=("ILMN",), timepoints=("T0",)),),
        run_tsamerge=False,
    )
    plan = plan_experiment(case, exp, out_dir=tmp_path)
    assert [s.pipeline_id for s in plan.topological_steps()] == ["canonical-csq-filter", "nf-core/epitopeprediction"]


def test_parallel_execution_live_monitor_failure_forensics_and_partial_merge(tmp_path: Path) -> None:
    good_out = tmp_path / "good_out.tsv"
    bad_out = tmp_path / "bad_out.tsv"
    merge_out = tmp_path / "merged.tsv"
    missing_in = tmp_path / "does_not_exist.vcf"

    s_good = PlannedStep(
        step_id="step_good",
        stage="epitope",
        pipeline_id="topiary",
        display_name="Topiary (varcode)",
        engine="python",
        timepoints=("T0",),
        sequencing=("ILMN",),
        depends_on=(),
        command=("bash", "-c", "ok"),
        shell_command=f"printf 'col1\\tcol2\\nval1\\tval2\\n' > {good_out}",
        outputs={"tsa_output": str(good_out)},
    )
    s_bad_py = PlannedStep(
        step_id="step_bad_py",
        stage="epitope",
        pipeline_id="topiary",
        display_name="Topiary (broken)",
        engine="python",
        timepoints=("T0",),
        sequencing=("PacBio",),
        depends_on=(),
        command=("python3", "-c", "raise ValueError('bad contig chrUn')"),
        shell_command="python3 -c \"raise ValueError('bad contig chrUn')\"",
        input_files={"somatic_vcf": str(missing_in)},
        outputs={"tsa_output": str(bad_out)},
    )
    s_blocked = PlannedStep(
        step_id="step_downstream_of_bad",
        stage="epitope",
        pipeline_id="neofox",
        display_name="NeoFox",
        engine="docker",
        timepoints=("T0",),
        sequencing=("PacBio",),
        depends_on=("step_bad_py",),
        command=("echo", "should_not_run"),
        shell_command="echo should_not_run",
        outputs={"tsa_output": str(tmp_path / "neofox.tsv")},
    )
    s_merge = PlannedStep(
        step_id="s4_tsamerge_demo",
        stage="tsamerge",
        pipeline_id="tsamerge",
        display_name="tsamerge",
        engine="python",
        timepoints=("T0",),
        sequencing=("ILMN", "PacBio"),
        depends_on=("step_good", "step_bad_py"),
        command=("bash", "-c", "merge"),
        shell_command=f"cp {good_out} {merge_out}",
        outputs={"clean_peptides_tsv": str(merge_out)},
    )
    plan = ExecutionPlan(
        sample_id="DEMO_FAIL",
        experiment_name="forensics_test",
        out_dir=str(tmp_path),
        steps=(s_good, s_bad_py, s_blocked, s_merge),
        tsa_runs=(
            PlannedTSARun(
                run_id="good_run",
                sample_id="DEMO_FAIL",
                step_id="step_good",
                timepoints=("T0",),
                sequencing=("ILMN",),
                genomics="SMaHT",
                orf_method="varcode",
                epitope_method="Topiary",
                format="topiary_fragments",
                file=str(good_out),
            ),
            PlannedTSARun(
                run_id="bad_run",
                sample_id="DEMO_FAIL",
                step_id="step_bad_py",
                timepoints=("T0",),
                sequencing=("PacBio",),
                genomics="SMaHT",
                orf_method="isovar",
                epitope_method="Topiary",
                format="topiary_fragments",
                file=str(bad_out),
            ),
        ),
        tsamerge_step_id="s4_tsamerge_demo",
    )

    summary = execute_local(
        plan,
        out_dir=tmp_path,
        max_parallel=2,
        continue_on_error=True,
        allow_partial_merge=True,
        quiet=True,
    )

    assert not summary.ok  # partial failure is honestly reported as not fully ok
    by_sid = {r.step_id: r for r in summary.receipts}
    assert by_sid["step_good"].status == "succeeded"
    assert by_sid["step_bad_py"].status == "failed"
    assert by_sid["step_downstream_of_bad"].status == "blocked"
    assert by_sid["s4_tsamerge_demo"].status == "succeeded"  # partial merge succeeded!

    # Live monitoring artifacts exist and reflect final state
    status = json.loads(Path(summary.status_json).read_text(encoding="utf-8"))
    assert status["state"] == "partial_failure"
    assert status["counts"]["succeeded"] == 2
    assert status["counts"]["failed"] == 1
    assert status["counts"]["blocked"] == 1
    assert (tmp_path / "events.jsonl").is_file()
    html = Path(summary.dashboard_html).read_text(encoding="utf-8")
    assert "Failures &amp; Blocked Steps" in html

    # Partial merge manifest contains ONLY good_run, and audit records excluded bad_run
    runs_manifest = json.loads(Path(summary.runs_json).read_text(encoding="utf-8"))
    assert [r["run_id"] for r in runs_manifest["runs"]] == ["good_run"]
    pm_audit = json.loads((tmp_path / "partial_merge_audit.json").read_text(encoding="utf-8"))
    assert pm_audit["excluded_failed_runs"] == ["bad_run"]

    # Deep forensic QC report diagnoses step_bad_py & step_downstream_of_bad + audits good_out
    rep_doc = json.loads(Path(summary.report_json).read_text(encoding="utf-8"))
    assert rep_doc["overall_status"] == "partial_failure"
    fail_by_id = {f["step_id"]: f for f in rep_doc["failures"]}
    assert "step_bad_py" in fail_by_id
    assert fail_by_id["step_bad_py"]["category"] == "MISSING_INPUT_FILE"
    assert "step_downstream_of_bad" in fail_by_id["step_bad_py"]["blocked_downstream_steps"]
    assert "bad_run" in fail_by_id["step_bad_py"]["affected_tsa_runs"]
    assert fail_by_id["step_downstream_of_bad"]["category"] == "UPSTREAM_BLOCKED"

    # Artifact QC verified row count and SHA-256 on good_out
    qc_by_owner = {(a["owner"], a["artifact_key"]): a for a in rep_doc["artifact_qc"]}
    assert qc_by_owner[("step_good", "tsa_output")]["record_count"] == 1
    assert len(qc_by_owner[("step_good", "tsa_output")]["sha256"]) == 64

    # Markdown report & CLI monitor/report commands work cleanly
    rep_md = Path(summary.report_md).read_text(encoding="utf-8")
    assert "Deep Failure Forensics" in rep_md
    assert "Materialized Artifact QC" in rep_md
    assert main(["monitor", str(tmp_path), "--json"]) == 0
    assert main(["report", str(tmp_path)]) == 0


def test_failure_classifier_categories(tmp_path: Path) -> None:
    step = PlannedStep(
        step_id="s_test",
        stage="epitope",
        pipeline_id="topiary",
        display_name="Topiary",
        engine="python",
        timepoints=("T0",),
        sequencing=("ILMN",),
        depends_on=(),
        command=("topiary", "--bad-flag"),
        shell_command="topiary --bad-flag",
        required_binaries=("topiary",),
    )
    plan = ExecutionPlan("S", "E", str(tmp_path), (step,), ())

    # OOM
    err_oom = tmp_path / "oom.err"
    err_oom.write_text("Killed\n", encoding="utf-8")
    d_oom = diagnose_failure(step, plan=plan, status="failed", returncode=137, stdout_log="", stderr_log=str(err_oom))
    assert d_oom.category == "OOM_KILLED"
    assert d_oom.signal_name == "SIGKILL"

    # Missing binary
    err_bin = tmp_path / "bin.err"
    err_bin.write_text("bash: exacto: command not found\n", encoding="utf-8")
    d_bin = diagnose_failure(step, plan=plan, status="failed", returncode=127, stdout_log="", stderr_log=str(err_bin))
    assert d_bin.category == "MISSING_BINARY"

    # Python exception
    err_py = tmp_path / "py.err"
    err_py.write_text("Traceback (most recent call last):\n  File 'x.py', line 1\nKeyError: 'chrM'\n", encoding="utf-8")
    d_py = diagnose_failure(step, plan=plan, status="failed", returncode=1, stdout_log="", stderr_log=str(err_py))
    assert d_py.category == "PYTHON_EXCEPTION"
    assert "KeyError" in d_py.summary

    # Disk full
    err_disk = tmp_path / "disk.err"
    err_disk.write_text("OSError: [Errno 28] No space left on device\n", encoding="utf-8")
    d_disk = diagnose_failure(step, plan=plan, status="failed", returncode=1, stdout_log="", stderr_log=str(err_disk))
    assert d_disk.category == "DISK_FULL"

    # Input schema mismatch (with macOS /usr/bin/time -l footer stripped cleanly!)
    err_schema = tmp_path / "schema.err"
    err_schema.write_text(
        "topiary: error: Occurrence input contains prediction columns: ['candidate_id']\n"
        "       15.70 real        11.24 user         1.09 sys\n"
        "           881034680  peak memory footprint\n",
        encoding="utf-8",
    )
    d_schema = diagnose_failure(step, plan=plan, status="failed", returncode=1, stdout_log="", stderr_log=str(err_schema))
    assert d_schema.category == "INPUT_SCHEMA_ERROR"
    assert "candidate_id" in d_schema.summary
    assert all("peak memory footprint" not in ln for ln in d_schema.error_excerpt)


def test_colo829_local_example_plans_and_schedules_cleanly(tmp_path: Path) -> None:
    case = PatientCase.from_file(EXAMPLES / "colo829/case_colo829_local.yaml")
    exp = ExperimentSpec.from_file(EXAMPLES / "colo829/experiment_colo829_local.yaml")
    plan = plan_experiment(case, exp, out_dir=tmp_path)

    # 7 fresh tracks + 10 precomputed COLO829 external runs = 17 runs into tsamerge!
    assert len(plan.tsa_runs) == 17
    assert sum(1 for r in plan.tsa_runs if r.precomputed) == 10
    assert sum(1 for r in plan.tsa_runs if not r.precomputed) == 7
    by_rid = {r.run_id: r for r in plan.tsa_runs}
    assert by_rid["smaht_ilmn_varcode_topiary_t0"].data_source == "SMaHT_DAC_truthset"
    assert by_rid["smaht_ilmn_varcode_topiary_t0"].genomics == ""
    assert by_rid["smaht_pacbio_isovar_topiary_t0"].data_source == "SMaHT_DAC_truthset+SMaHT_UW_Kinnex"
    assert by_rid["smaht_pacbio_isovar_topiary_t0"].genomics == "SMaHT-DAC"
    assert by_rid["lens_ilmn_rescored_topiary_t0"].genomics == "immunoNX"

    # Also verify hybrid ILMN+PacBio track automatically inserts samtools merge prep step
    # and combines data_sources across truthset + CCLE ILMN + SMaHT UW Kinnex!
    hyb_exp = ExperimentSpec(
        tracks=(
            TrackSpec(
                data_source="",
                genomics="",
                orf_method="isovar",
                epitope_method="topiary",
                sequencing=("ILMN", "PacBio"),
                timepoints=("T0",),
            ),
        ),
        include_precomputed_tsa=False,
    )
    hyb_plan = plan_experiment(case, hyb_exp, out_dir=tmp_path)
    assert any(s.pipeline_id == "samtools-merge" for s in hyb_plan.steps)
    assert hyb_plan.tsa_runs[0].data_source == "SMaHT_DAC_truthset+CCLE_SRR8615617+SMaHT_UW_Kinnex"
    assert hyb_plan.tsa_runs[0].genomics == ""
    # Schedule & bundle emit cleanly
    summary = write_script_bundle(plan, out_dir=tmp_path, case=case, target="local", max_parallel=3)
    assert Path(summary.compute_plan_md).is_file()
    assert Path(summary.dashboard_html).is_file()
    assert Path(summary.preflight_json).is_file()
    pf = run_preflight(plan, case, backend="script")
    assert isinstance(pf.to_dict(), dict)

    # Smoke test RunMonitor & render helpers directly
    sched = build_compute_schedule(plan, target="local", max_parallel=3)
    mon = RunMonitor(plan, sched, tmp_path, quiet=True)
    snap = mon.write_initial_planned()
    assert "tsarun Live Console" in render_dashboard_html(snap)
    rep = build_run_report(plan=plan, schedule=sched, backend="script", step_receipts=[], elapsed_s=0.0)
    assert "tsarun Execution & QC Report" in render_report_markdown(rep)
    assert audit_artifact("x", "y", str(tmp_path / "missing")).status == "missing"
