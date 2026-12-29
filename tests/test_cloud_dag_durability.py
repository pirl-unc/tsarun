"""Tests for cloud DAG durability, atomic GCS _SUCCESS resume, typed runplz retries, and Nextflow/Cromwell caching (#11)."""

from __future__ import annotations

import importlib.util
import json
import os
import stat
import subprocess
import sys
import types
from pathlib import Path

import pytest

from tsarun.builders import nextflow_site_args
from tsarun.catalog import ResourceSpec
from tsarun.planner import ExecutionPlan, PlannedStep, plan_experiment
from tsarun.runners import execute_runplz, render_runplz_app
from tsarun.schedule import build_compute_schedule
from tsarun.schema import ExperimentSpec, PatientCase, TrackSpec
from tsarun.site import (
    SiteConfig,
    render_cromwell_gcp_batch_config,
    render_nextflow_gcp_batch_config,
    wrap_shell_with_gcs_staging,
)

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_site_config_resilience_fields_and_executors(tmp_path: Path) -> None:
    gcp = SiteConfig.from_file(EXAMPLES / "sites/gcp.yaml")
    assert gcp.spot is True
    assert gcp.spot_fallback_to_on_demand is True
    assert gcp.nextflow_resume is True
    assert gcp.cromwell_call_caching is True

    d = gcp.to_dict()
    assert d["spot_fallback_to_on_demand"] is True
    assert d["nextflow_resume"] is True
    assert d["cromwell_call_caching"] is True
    assert SiteConfig.from_dict(d).spot_fallback_to_on_demand is True

    with pytest.raises(ValueError, match="spot_fallback_to_on_demand=True requires spot=True"):
        SiteConfig(
            provider="gcp",
            project="proj",
            zone="us-east1-b",
            work_bucket="gs://w",
            spot=False,
            spot_fallback_to_on_demand=True,
        )

    nf_cfg = render_nextflow_gcp_batch_config(gcp, sample_id="COLO829", experiment_name="exp1")
    assert "maxSpotAttempts = 2" in nf_cfg
    nf_args, _ = nextflow_site_args(gcp, tmp_path, sample_id="COLO829", experiment_name="exp1")
    assert "-resume" in nf_args

    cr_cfg = render_cromwell_gcp_batch_config(gcp, sample_id="COLO829", experiment_name="exp1")
    assert "call-caching {" in cr_cfg
    assert "enabled = true" in cr_cfg

    # Verify Nextflow controller step gets .nextflow/cache GCS sync wrapper
    case = PatientCase.from_file(EXAMPLES / "colo829/case_colo829_gcp.yaml")
    exp = ExperimentSpec(
        name="nf_cache_test",
        tracks=(TrackSpec(genomics="nf-core/sarek", orf_method="varcode", epitope_method="topiary", sequencing=("ILMN",)),),
        include_precomputed_tsa=False,
    )
    plan = plan_experiment(case, exp, out_dir=tmp_path, site=gcp)
    sarek = {s.pipeline_id: s for s in plan.steps}["nf-core/sarek"]
    assert "NXF_CACHE_DIR" in sarek.shell_command
    assert "trap _tsarun_sync_nf_cache EXIT" in sarek.shell_command
    assert sarek.command_sha256


def _install_fake_gcloud(bin_dir: Path, gcs_root: Path) -> None:
    """Create a hermetic fake `gcloud` CLI implementing `gcloud storage {cp,cat,ls}` against `gcs_root`."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    gcs_root.mkdir(parents=True, exist_ok=True)
    script = bin_dir / "gcloud"
    script.write_text(
        f"""#!{sys.executable}
import os, pathlib, shutil, sys

ROOT = pathlib.Path({str(gcs_root)!r})

def to_local(uri: str) -> pathlib.Path:
    assert uri.startswith("gs://"), uri
    return ROOT / uri[5:]

args = sys.argv[1:]
if len(args) < 2 or args[0] != "storage":
    sys.exit(2)
verb = args[1]
rest = [a for a in args[2:] if not a.startswith("-")]
if verb == "cp":
    src, dst = rest[0], rest[1]
    sp = to_local(src) if src.startswith("gs://") else pathlib.Path(src)
    dp = to_local(dst) if dst.startswith("gs://") else pathlib.Path(dst)
    if not sp.exists():
        sys.exit(1)
    dp.parent.mkdir(parents=True, exist_ok=True)
    if sp.is_dir():
        if dp.exists():
            shutil.rmtree(dp)
        shutil.copytree(sp, dp)
    else:
        shutil.copy2(sp, dp)
    sys.exit(0)
if verb == "cat":
    p = to_local(rest[0])
    if not p.is_file():
        sys.exit(1)
    sys.stdout.write(p.read_text(encoding="utf-8"))
    sys.exit(0)
if verb == "ls":
    p = to_local(rest[0])
    sys.exit(0 if p.exists() else 1)
sys.exit(2)
""",
        encoding="utf-8",
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)


def test_atomic_gcs_success_marker_and_shell_resume_roundtrip(tmp_path: Path) -> None:
    bin_dir = tmp_path / "fake_bin"
    gcs_root = tmp_path / "fake_gcs"
    _install_fake_gcloud(bin_dir, gcs_root)

    count_file = tmp_path / "exec_count.txt"
    out_file = tmp_path / "step_out" / "result.tsv"
    marker_uri = "gs://test-bucket/COLO829/exp/steps/s1/_SUCCESS.json"
    remote_out = "gs://test-bucket/COLO829/exp/steps/s1/result.tsv"

    raw_cmd = (
        f"mkdir -p {out_file.parent} && "
        f"echo ran >> {count_file} && "
        f"printf 'peptide\\tscore\\nSIINFEKL\\t0.5\\n' > {out_file}"
    )
    wrapped, _ = wrap_shell_with_gcs_staging(
        raw_cmd,
        input_files={},
        upstream_remote_by_local_path={},
        local_outputs={"out": str(out_file)},
        remote_outputs={"out": remote_out},
        step_id="s1",
        success_marker_uri=marker_uri,
        command_sha256="sha-v1",
        enable_gcs_resume=True,
    )

    env = dict(os.environ)
    env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
    env["TSARUN_STAGE_DIR"] = str(tmp_path / "stage")

    # 1st run executes, publishes output + atomic _SUCCESS.json
    r1 = subprocess.run(["bash", "-euo", "pipefail", "-c", wrapped], env=env, capture_output=True, text=True)
    assert r1.returncode == 0, r1.stderr
    assert len(count_file.read_text().splitlines()) == 1
    marker_local = gcs_root / "test-bucket/COLO829/exp/steps/s1/_SUCCESS.json"
    assert marker_local.is_file()
    marker_doc = json.loads(marker_local.read_text(encoding="utf-8"))
    assert marker_doc["schema"] == "tsarun.gcs_step_success.v1"
    assert marker_doc["command_sha256"] == "sha-v1"
    assert marker_doc["outputs"][0]["remote_uri"] == remote_out
    assert marker_doc["outputs"][0]["size_bytes"] > 0
    assert len(marker_doc["outputs"][0]["sha256"]) == 64

    # 2nd run skips completely via GCS cache hit
    r2 = subprocess.run(["bash", "-euo", "pipefail", "-c", wrapped], env=env, capture_output=True, text=True)
    assert r2.returncode == 0
    assert "GCS cache hit for s1" in r2.stdout
    assert len(count_file.read_text().splitlines()) == 1

    # TSARUN_NO_RESUME=1 forces re-execution
    env_no_resume = {**env, "TSARUN_NO_RESUME": "1"}
    r3 = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", wrapped], env=env_no_resume, capture_output=True, text=True
    )
    assert r3.returncode == 0
    assert len(count_file.read_text().splitlines()) == 2

    # Stale command_sha256 invalidates cache and re-runs
    wrapped_v2, _ = wrap_shell_with_gcs_staging(
        raw_cmd,
        input_files={},
        upstream_remote_by_local_path={},
        local_outputs={"out": str(out_file)},
        remote_outputs={"out": remote_out},
        step_id="s1",
        success_marker_uri=marker_uri,
        command_sha256="sha-v2",
        enable_gcs_resume=True,
    )
    r4 = subprocess.run(["bash", "-euo", "pipefail", "-c", wrapped_v2], env=env, capture_output=True, text=True)
    assert r4.returncode == 0
    assert len(count_file.read_text().splitlines()) == 3
    assert json.loads(marker_local.read_text(encoding="utf-8"))["command_sha256"] == "sha-v2"


def test_generated_runplz_app_typed_errors_gcs_resume_and_partial_merge(tmp_path: Path, monkeypatch) -> None:
    bin_dir = tmp_path / "fake_bin"
    gcs_root = tmp_path / "fake_gcs"
    _install_fake_gcloud(bin_dir, gcs_root)

    site = SiteConfig(
        name="gcp-test",
        provider="gcp",
        project="proj",
        zone="us-east1-b",
        work_bucket="gs://work-b",
        results_bucket="gs://res-b",
        spot=True,
        spot_fallback_to_on_demand=True,
        max_parallel=4,
    )

    # Pre-seed GCS _SUCCESS.json + output for step_cached so controller skips spawning it
    exp_folder = "2026-12-29-18h00m00s-colo829-dur"
    cached_remote = f"gs://res-b/{exp_folder}/steps/s1_cached/out.tsv"
    cached_marker = gcs_root / f"res-b/{exp_folder}/steps/s1_cached/_SUCCESS.json"
    cached_file = gcs_root / f"res-b/{exp_folder}/steps/s1_cached/out.tsv"
    cached_file.parent.mkdir(parents=True, exist_ok=True)
    cached_file.write_text("ok\n", encoding="utf-8")
    cached_marker.write_text(
        json.dumps(
            {
                "schema": "tsarun.gcs_step_success.v1",
                "step_id": "s1_cached",
                "command_sha256": "sha-cached",
            }
        ),
        encoding="utf-8",
    )

    steps = (
        PlannedStep(
            step_id="s1_cached",
            stage="orf",
            pipeline_id="isovar",
            display_name="Cached step",
            engine="python",
            timepoints=("T0",),
            sequencing=("ILMN",),
            depends_on=(),
            command=("echo", "should-not-run"),
            shell_command="exit 99",
            outputs={"out": str(tmp_path / "cached.tsv")},
            remote_outputs={"out": cached_remote},
            resources=ResourceSpec(cpus=4, memory_gb=16, disk_gb=250),
            execution_scope="worker",
            command_sha256="sha-cached",
        ),
        PlannedStep(
            step_id="s1_oom_fail",
            stage="orf",
            pipeline_id="exacto",
            display_name="OOM failing step",
            engine="python",
            timepoints=("T0",),
            sequencing=("ILMN",),
            depends_on=(),
            command=("bash", "-c", "exit 137"),
            shell_command="echo 'Out of memory' >&2; exit 137",
            outputs={"out": str(tmp_path / "oom.tsv")},
            resources=ResourceSpec(cpus=4, memory_gb=16, disk_gb=100),
            execution_scope="worker",
            command_sha256="sha-oom",
        ),
        PlannedStep(
            step_id="s2_blocked",
            stage="epitope",
            pipeline_id="topiary",
            display_name="Dependent of failing step",
            engine="python",
            timepoints=("T0",),
            sequencing=("ILMN",),
            depends_on=("s1_oom_fail",),
            command=("echo", "blocked"),
            shell_command="echo blocked",
            outputs={"out": str(tmp_path / "blocked.tsv")},
            execution_scope="worker",
            command_sha256="sha-blocked",
        ),
        PlannedStep(
            step_id="s4_tsamerge",
            stage="tsamerge",
            pipeline_id="tsamerge",
            display_name="Partial merge",
            engine="python",
            timepoints=("T0",),
            sequencing=("ILMN",),
            depends_on=("s1_cached", "s1_oom_fail"),
            command=("echo", "merged"),
            shell_command="echo merged",
            outputs={"out": str(tmp_path / "merged.tsv")},
            execution_scope="worker",
            command_sha256="sha-merge",
        ),
    )
    plan = ExecutionPlan(
        sample_id="COLO829",
        experiment_name="dur",
        out_dir=str(tmp_path),
        steps=steps,
        tsa_runs=(),
        skipped=(),
        tsamerge_step_id="s4_tsamerge",
        experiment_folder=exp_folder,
    )
    sched = build_compute_schedule(plan, target="gcp-c3-standard-16", max_parallel=4)
    receipts_path = tmp_path / "cloud_step_receipts.json"
    src = render_runplz_app(
        plan,
        sched,
        site=site,
        target_backend="gcp",
        resume=True,
        continue_on_error=True,
        allow_partial_merge=True,
        max_parallel=4,
        receipts_path=str(receipts_path),
    )
    assert "spot_fallback_to_on_demand=True" in src
    assert "disk_multiplier=2.0" in src
    assert "local_nvme_gb=250" in src

    # Install a minimal in-process stub `runplz` module to execute generated runplz_app.py end-to-end
    class _FakeOomError(RuntimeError):
        def __init__(self, msg: str, exit_code: int = 137):
            super().__init__(msg)
            self.exit_code = exit_code

    class _FakeDiskFullError(RuntimeError):
        def __init__(self, msg: str, exit_code: int = 1):
            super().__init__(msg)
            self.exit_code = exit_code

    def _fake_classify(msg: str, *, exit_code: int | None = None, stderr: str = "", **_kw):
        if exit_code == 137 or "out of memory" in stderr.lower():
            return _FakeOomError(msg, exit_code=exit_code or 137)
        if "no space left on device" in stderr.lower():
            return _FakeDiskFullError(msg, exit_code=exit_code or 1)
        return RuntimeError(msg)

    class _StubHandle:
        def __init__(self, fn):
            self._fn = fn
            self._future = None

        def run(self):
            return self._fn()

    class _StubWrapped:
        def __init__(self, fn):
            self._fn = fn

        def __call__(self):
            return self._fn()

        def spawn(self):
            return _StubHandle(self._fn)

    class _StubApp:
        def __init__(self, *_a, **_kw):
            pass

        def function(self, **_kw):
            return lambda fn: _StubWrapped(fn)

        def local_entrypoint(self):
            return lambda fn: fn

    fake_runplz = types.ModuleType("runplz")
    fake_runplz.App = _StubApp  # type: ignore[attr-defined]
    fake_runplz.GcpConfig = lambda **_kw: _kw  # type: ignore[attr-defined]
    fake_runplz.Image = types.SimpleNamespace(from_registry=lambda ref: ref)  # type: ignore[attr-defined]
    fake_runplz.Retries = lambda **_kw: _kw  # type: ignore[attr-defined]
    fake_runplz.gather = lambda handles: [h.run() for h in handles]  # type: ignore[attr-defined]
    fake_errors = types.ModuleType("runplz.errors")
    fake_errors.classify_failure = _fake_classify  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "runplz", fake_runplz)
    monkeypatch.setitem(sys.modules, "runplz.errors", fake_errors)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ.get('PATH', '')}")

    app_file = tmp_path / "runplz_app.py"
    app_file.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("generated_runplz_dur_test", app_file)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Worker OOM failure raises classified OutOfMemoryError (no swallowed exit code!)
    with pytest.raises(_FakeOomError):
        mod.step_s1_oom_fail()

    # Worker ENOSPC raises DiskFullError
    with pytest.raises(_FakeDiskFullError):
        mod._run_step_shell("disk_step", "echo 'No space left on device' >&2; exit 1", raise_classified=True)

    # Full DAG run: s1_cached skips via GCS cache, s1_oom_fail fails, s2_blocked is blocked, s4_tsamerge runs!
    with pytest.raises(RuntimeError, match="failed/blocked"):
        mod.main()

    recs = json.loads(receipts_path.read_text(encoding="utf-8"))
    assert recs["s1_cached"]["status"] == "cached"
    assert recs["s1_oom_fail"]["status"] == "failed"
    assert "_FakeOomError" in recs["s1_oom_fail"]["message"]
    assert recs["s2_blocked"]["status"] == "blocked"
    assert recs["s4_tsamerge"]["status"] == "succeeded"


def test_execute_runplz_submit_replays_receipts_and_writes_reports(tmp_path: Path, monkeypatch) -> None:
    step = PlannedStep(
        step_id="s1_ok",
        stage="orf",
        pipeline_id="isovar",
        display_name="OK step",
        engine="python",
        timepoints=("T0",),
        sequencing=("ILMN",),
        depends_on=(),
        command=("echo", "ok"),
        shell_command="echo ok",
        outputs={"out": str(tmp_path / "ok.tsv")},
        execution_scope="worker",
    )
    plan = ExecutionPlan(
        sample_id="COLO829",
        experiment_name="report_replay",
        out_dir=str(tmp_path),
        steps=(step,),
        tsa_runs=(),
        skipped=(),
    )

    def fake_run(cmd, **_kw):
        (tmp_path / "cloud_step_receipts.json").write_text(
            json.dumps(
                {
                    "s1_ok": {
                        "step_id": "s1_ok",
                        "scope": "worker",
                        "status": "cached",
                        "returncode": 0,
                        "duration_sec": 0.0,
                        "message": "GCS _SUCCESS.json verified",
                    }
                }
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    monkeypatch.setattr("tsarun.runners.subprocess.run", fake_run)
    summary = execute_runplz(plan, out_dir=tmp_path, target_backend="gcp", submit=True, quiet=True)
    assert summary.ok
    assert summary.receipts[0].step_id == "s1_ok"
    assert summary.receipts[0].status == "cached"
    assert Path(summary.report_md).is_file()
    assert Path(summary.report_json).is_file()
    assert Path(summary.report_html).is_file()
    assert (tmp_path / "execution_state.json").is_file()
