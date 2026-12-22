"""Tests for script bundle emission, local DAG execution/resume, runplz generation, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

from tsarun.cli import main
from tsarun.planner import ExecutionPlan, PlannedStep, PlannedTSARun, plan_experiment
from tsarun.runners import execute_local, execute_runplz, write_script_bundle
from tsarun.schema import ExperimentSpec, PatientCase

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def test_script_bundle_and_runplz_generation(tmp_path: Path) -> None:
    case = PatientCase.from_file(EXAMPLES / "patient_longitudinal_multimodal.yaml")
    exp = ExperimentSpec.from_file(EXAMPLES / "experiment_cross_wire.yaml")
    plan = plan_experiment(case, exp, out_dir=tmp_path)

    summary = write_script_bundle(plan, out_dir=tmp_path)
    assert summary.ok
    assert Path(summary.plan_json).exists()
    assert Path(summary.dag_md).exists()
    assert Path(summary.master_script).exists()
    assert Path(summary.runplz_script).exists()
    assert Path(summary.runs_json).exists()
    assert Path(summary.runs_tsv).exists()

    # Check generated upstream pipeline configs/samplesheets exist
    configs = list((tmp_path / "configs").iterdir())
    names = {c.name for c in configs}
    assert any("magnetar.yaml" in n for n in names)
    assert any("lens_manifest.csv" in n for n in names)
    assert any("raft.cfg" in n for n in names)
    assert any("raft_nextflow.config" in n for n in names)
    assert any("nextneopi.csv" in n for n in names)
    assert any("oncoanalyser.csv" in n for n in names)
    assert any("pacsomatic.csv" in n for n in names)
    assert any("immunonx_inputs.json" in n for n in names)

    # Check Mermaid DAG and runplz app are syntactically valid Python
    dag_text = Path(summary.dag_md).read_text(encoding="utf-8")
    assert "```mermaid" in dag_text
    assert "Skipped Combinations" in dag_text

    runplz_code = Path(summary.runplz_script).read_text(encoding="utf-8")
    compile(runplz_code, summary.runplz_script, "exec")
    assert "@app.function(" in runplz_code
    assert "@app.local_entrypoint()" in runplz_code

    # Dry-run runplz backend without --submit does not execute external binaries
    rp = execute_runplz(plan, out_dir=tmp_path, target_backend="slurm", submit=False)
    assert rp.ok
    assert rp.backend == "runplz:slurm"
    assert rp.receipts[0].status == "planned"


def test_local_runner_executes_topologically_and_resumes(tmp_path: Path) -> None:
    out1 = tmp_path / "stage1.txt"
    out2 = tmp_path / "stage2.txt"
    step1 = PlannedStep(
        step_id="s1",
        stage="genomics",
        pipeline_id="mock-genomics",
        display_name="MockGenomics",
        engine="python",
        timepoints=("T0",),
        sequencing=("ILMN",),
        depends_on=(),
        command=("bash", "-c", f"echo hello > {out1}"),
        shell_command=f"echo hello > {out1}",
        outputs={"somatic_vcf": str(out1)},
    )
    step2 = PlannedStep(
        step_id="s2",
        stage="epitope",
        pipeline_id="mock-epitope",
        display_name="MockEpitope",
        engine="python",
        timepoints=("T0",),
        sequencing=("ILMN",),
        depends_on=("s1",),
        command=("bash", "-c", f"cat {out1} > {out2}"),
        shell_command=f"cat {out1} > {out2}",
        outputs={"tsa_output": str(out2)},
    )
    plan = ExecutionPlan(
        sample_id="DEMO",
        experiment_name="local_test",
        out_dir=str(tmp_path),
        steps=(step2, step1),  # deliberately reversed to verify topological sort
        tsa_runs=(
            PlannedTSARun(
                run_id="mock_t0",
                sample_id="DEMO",
                step_id="s2",
                timepoints=("T0",),
                sequencing=("ILMN",),
                genomics="Magnetar",
                orf_method="varcode",
                epitope_method="Topiary",
                format="topiary_fragments",
                file=str(out2),
            ),
        ),
    )

    first = execute_local(plan, out_dir=tmp_path, resume=True)
    assert first.ok
    assert [r.step_id for r in first.receipts] == ["s1", "s2"]
    assert [r.status for r in first.receipts] == ["succeeded", "succeeded"]
    assert out2.read_text(encoding="utf-8").strip() == "hello"

    # Re-running with resume=True skips both materialized steps
    second = execute_local(plan, out_dir=tmp_path, resume=True)
    assert second.ok
    assert [r.status for r in second.receipts] == ["skipped_existing", "skipped_existing"]


def test_cli_catalog_describe_and_plan(tmp_path: Path, capsys: object) -> None:
    assert main(["catalog", "--long-read", "--format", "json"]) == 0
    assert main(["catalog", "--engine", "nextflow", "--format", "markdown"]) == 0
    assert main(["describe", "magnetar", "--json"]) == 0

    out_dir = tmp_path / "cli_out"
    rc = main(
        [
            "plan",
            "--case",
            str(EXAMPLES / "patient_longitudinal_multimodal.yaml"),
            "--timepoints",
            "T0",
            "--sequencing",
            "ILMN",
            "--sequencing",
            "PacBio",
            "--genomics",
            "magnetar",
            "--genomics",
            "nf-core/pacsomatic",
            "--orf",
            "varcode",
            "--orf",
            "varcode+oncoref",
            "--epitope",
            "topiary",
            "--native-tsa",
            "lens",
            "-o",
            str(out_dir),
            "--json",
        ]
    )
    assert rc == 0
    manifest = json.loads((out_dir / "PT01_tsamerge_runs.json").read_text(encoding="utf-8"))
    assert manifest["sample_id"] == "PT01"
    assert len(manifest["runs"]) >= 7
