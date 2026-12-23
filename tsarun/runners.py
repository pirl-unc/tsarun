"""Execution backends for ``tsarun``: script bundle, parallel local DAG runner with live monitoring & QC, and ``runplz``."""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .monitor import RunMonitor
from .planner import ExecutionPlan, PlannedStep
from .preflight import PreflightReport, run_preflight
from .report import RunReport, build_run_report, write_run_report
from .schedule import ComputeSchedule, build_compute_schedule, format_short_schedule_banner
from .schema import PatientCase
from .site import VALID_RUNPLZ_TARGETS, SiteConfig


@dataclass(frozen=True)
class StepReceipt:
    """Execution outcome receipt recorded per DAG node."""

    step_id: str
    status: str  # planned, skipped_existing, succeeded, failed, blocked
    returncode: int = 0
    duration_sec: float = 0.0
    command: str = ""
    message: str = ""
    stdout_log: str = ""
    stderr_log: str = ""
    peak_rss_mb: float | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "step_id": self.step_id,
            "status": self.status,
            "returncode": self.returncode,
            "duration_sec": round(self.duration_sec, 3),
            "command": self.command,
            "message": self.message,
        }
        if self.stdout_log:
            out["stdout_log"] = self.stdout_log
        if self.stderr_log:
            out["stderr_log"] = self.stderr_log
        if self.peak_rss_mb is not None:
            out["peak_rss_mb"] = round(self.peak_rss_mb, 1)
        return out


@dataclass(frozen=True)
class ExecutionSummary:
    """Top-level result returned by any execution backend."""

    backend: str
    out_dir: str
    plan_json: str
    runs_json: str
    runs_tsv: str
    dag_md: str
    master_script: str
    runplz_script: str = ""
    compute_plan_json: str = ""
    compute_plan_md: str = ""
    preflight_json: str = ""
    dashboard_html: str = ""
    status_json: str = ""
    report_md: str = ""
    report_json: str = ""
    report_html: str = ""
    site_json: str = ""
    receipts: tuple[StepReceipt, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        return all(r.status not in {"failed", "blocked"} for r in self.receipts)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "backend": self.backend,
            "ok": self.ok,
            "out_dir": self.out_dir,
            "plan_json": self.plan_json,
            "runs_json": self.runs_json,
            "runs_tsv": self.runs_tsv,
            "dag_md": self.dag_md,
            "master_script": self.master_script,
            "runplz_script": self.runplz_script,
            "compute_plan_json": self.compute_plan_json,
            "compute_plan_md": self.compute_plan_md,
            "preflight_json": self.preflight_json,
            "dashboard_html": self.dashboard_html,
            "status_json": self.status_json,
            "report_md": self.report_md,
            "report_json": self.report_json,
            "report_html": self.report_html,
            "receipts": [r.to_dict() for r in self.receipts],
        }
        if self.site_json:
            out["site_json"] = self.site_json
        return out


def _render_runplz_backend_config(site: SiteConfig | None, target_backend: str) -> tuple[list[str], list[str]]:
    """Build ``runplz`` config imports and ``App(...)`` keyword arguments for a target backend."""
    imports: list[str] = []
    app_kwargs: list[str] = []
    eff = target_backend.strip().lower()

    if eff == "gcp" or (site is not None and site.provider == "gcp" and eff in {"", "gcp"}):
        imports.append("GcpConfig")
        gcp_args: list[str] = []
        if site is not None:
            if site.project:
                gcp_args.append(f"project={site.project!r}")
            if site.zone:
                gcp_args.append(f"zone={site.zone!r}")
            if site.machine_type:
                gcp_args.append(f"machine_type={site.machine_type!r}")
            img_family = site.effective_image_family()
            if img_family:
                gcp_args.append(f"image_family={img_family!r}")
            img_project = site.effective_image_project()
            if img_project:
                gcp_args.append(f"image_project={img_project!r}")
            gcp_args.append(f"use_docker={bool(site.use_docker)!r}")
            if site.boot_disk_gb:
                gcp_args.append(f"boot_disk_gb={site.boot_disk_gb}")
            if site.network:
                gcp_args.append(f"network={site.network!r}")
            if site.subnet:
                gcp_args.append(f"subnet={site.subnet!r}")
            if site.no_address:
                gcp_args.append("no_address=True")
            if site.iap_tunnel:
                gcp_args.append("iap_tunnel=True")
            if site.service_account:
                gcp_args.append(f"service_account={site.service_account!r}")
            if site.scopes:
                gcp_args.append(f"scopes={site.scopes!r}")
            gcp_args.append(f"spot={bool(site.spot)!r}")
            if site.spot and site.spot_fallback_to_on_demand:
                gcp_args.append("spot_fallback_to_on_demand=True")
            if site.fallback_zones:
                gcp_args.append(f"fallback_zones={site.fallback_zones!r}")
        app_kwargs.append(f"gcp_config=GcpConfig({', '.join(gcp_args)})")
    elif eff == "slurm" or (site is not None and site.provider == "slurm" and eff in {"", "slurm"}):
        imports.append("SlurmConfig")
        slurm_args: list[str] = []
        if site is not None:
            if site.slurm_host:
                slurm_args.append(f"host={site.slurm_host!r}")
            if site.slurm_partition:
                slurm_args.append(f"partition={site.slurm_partition!r}")
            if site.slurm_gpu_partition:
                slurm_args.append(f"gpu_partition={site.slurm_gpu_partition!r}")
            if site.slurm_account:
                slurm_args.append(f"account={site.slurm_account!r}")
            if site.slurm_runtime:
                slurm_args.append(f"runtime={site.slurm_runtime!r}")
            if site.slurm_sif_cache:
                slurm_args.append(f"sif_cache_dir={site.slurm_sif_cache!r}")
            if site.scratch_dir:
                slurm_args.append(f"work_dir={site.scratch_dir!r}")
        app_kwargs.append(f"slurm_config=SlurmConfig({', '.join(slurm_args)})")
    elif eff == "aws":
        imports.append("AwsConfig")
        aws_args: list[str] = []
        if site is not None:
            if site.aws_region:
                aws_args.append(f"region={site.aws_region!r}")
            if site.aws_key_name:
                aws_args.append(f"key_name={site.aws_key_name!r}")
            if site.boot_disk_gb:
                aws_args.append(f"volume_gb={site.boot_disk_gb}")
            aws_args.append(f"spot={bool(site.spot)!r}")
        app_kwargs.append(f"aws_config=AwsConfig({', '.join(aws_args)})")
    elif eff == "brev":
        imports.append("BrevConfig")
        app_kwargs.append("brev_config=BrevConfig(auto_create_instances=True)")
    elif eff == "modal":
        imports.append("ModalConfig")
        app_kwargs.append("modal_config=ModalConfig()")
    elif eff == "colab":
        imports.append("ColabConfig")
        app_kwargs.append("colab_config=ColabConfig(high_mem=True)")
    elif eff == "ssh":
        imports.append("SshConfig")
        app_kwargs.append("ssh_config=SshConfig()")

    return imports, app_kwargs


def render_runplz_app(
    plan: ExecutionPlan,
    schedule: ComputeSchedule,
    *,
    site: SiteConfig | None = None,
    target_backend: str = "",
    resume: bool = True,
    continue_on_error: bool = True,
    allow_partial_merge: bool = False,
    max_parallel: int | None = None,
    receipts_path: str = "",
) -> str:
    """Generate a durable, dependency-driven ``runplz`` Python DAG module.

    Worker-scoped steps (Tier-A Python, container, CWL, local Snakemake/miniwdl) are decorated
    with ``@app.function(...)`` using typed ``Retries(...)`` escalation (RAM, disk, timeout, and
    Spot -> on-demand fallback) and raise classified ``runplz.errors`` exceptions on failure.
    Controller-scoped steps (Magnetar/OpenVax, Nextflow ``google-batch``/``slurm``, Cromwell
    ``GCPBATCH``, Snakemake ``googlebatch``/``slurm``) execute directly on the controller host
    without container double-wrapping.

    The generated ``main()`` executes steps in dependency-driven order (without rigid wave
    barriers), skips steps whose atomic GCS ``_SUCCESS.json`` marker matches ``command_sha256``
    before provisioning a VM, isolates per-step failures under ``continue_on_error`` /
    ``allow_partial_merge``, and writes live step receipts to ``receipts_path``.
    """
    eff_target = (
        target_backend or (site.effective_runplz_target() if site is not None else "") or "local"
    ).strip().lower()
    cfg_imports, app_kwargs = _render_runplz_backend_config(site, eff_target)
    runplz_imports = sorted({"App", "Image", "Retries", "gather", *cfg_imports})
    topo = plan.topological_steps()
    eff_max_p = max(1, int(max_parallel or (site.max_parallel if site and site.max_parallel else 4)))
    nvme_capable = eff_target in {"gcp", "aws", "slurm"}

    app_args = [f'"tsarun-{plan.sample_id}-{plan.experiment_name}"', *app_kwargs]
    lines = [
        '"""Auto-generated durable runplz DAG module for tsarun execution plan (scope-aware, GCS-resumable)."""',
        "",
        "from __future__ import annotations",
        "",
        "import concurrent.futures",
        "import json",
        "import os",
        "import pathlib",
        "import shutil",
        "import subprocess",
        "import sys",
        "import time",
        "",
        f"from runplz import {', '.join(runplz_imports)}",
        "",
        f"app = App({', '.join(app_args)})",
        "",
        "",
        "def _run_step_shell(step_id: str, script: str, *, raise_classified: bool) -> dict[str, object]:",
        "    t0 = time.monotonic()",
        '    env = dict(os.environ)',
        '    if not RESUME:',
        '        env["TSARUN_NO_RESUME"] = "1"',
        "    proc = subprocess.run(",
        '        ["bash", "-euo", "pipefail", "-c", script],',
        "        stderr=subprocess.PIPE,",
        "        text=True,",
        "        env=env,",
        "        check=False,",
        "    )",
        "    elapsed = round(time.monotonic() - t0, 3)",
        '    stderr_text = proc.stderr or ""',
        "    if stderr_text:",
        "        sys.stderr.write(stderr_text)",
        "        sys.stderr.flush()",
        '    stderr_tail = stderr_text[-4096:]',
        "    if proc.returncode != 0 and raise_classified:",
        "        msg = f'Step {step_id} failed with exit code {proc.returncode}'",
        "        try:",
        "            from runplz.errors import classify_failure",
        "            raise classify_failure(msg, exit_code=proc.returncode, stderr=stderr_tail)",
        "        except ImportError:",
        "            raise RuntimeError(f'{msg}: {stderr_tail[-400:]}')",
        "    return {",
        '        "step_id": step_id,',
        '        "returncode": proc.returncode,',
        '        "duration_sec": elapsed,',
        '        "message": stderr_tail.strip().splitlines()[-1][:240] if (proc.returncode != 0 and stderr_tail.strip()) else "",',
        "    }",
        "",
        "",
        "def _gcs_cli() -> list[str] | None:",
        '    if shutil.which("gcloud"):',
        '        return ["gcloud", "storage"]',
        '    if pathlib.Path("/snap/bin/gcloud").is_file():',
        '        return ["/snap/bin/gcloud", "storage"]',
        '    if shutil.which("gsutil"):',
        '        return ["gsutil"]',
        "    return None",
        "",
        "",
        "def _check_gcs_step_complete(step_id: str, marker_uri: str, expected_sha: str, remote_uris: list[str]) -> bool:",
        "    if not marker_uri or not remote_uris:",
        "        return False",
        "    cli = _gcs_cli()",
        "    if cli is None:",
        "        return False",
        '    cat_res = subprocess.run([*cli, "cat", marker_uri], capture_output=True, text=True, check=False)',
        "    if cat_res.returncode != 0 or not cat_res.stdout.strip():",
        "        return False",
        "    try:",
        "        doc = json.loads(cat_res.stdout)",
        "    except ValueError:",
        "        return False",
        '    if doc.get("schema") != "tsarun.gcs_step_success.v1" or doc.get("step_id") != step_id:',
        "        return False",
        '    if expected_sha and doc.get("command_sha256") != expected_sha:',
        "        return False",
        "    for uri in remote_uris:",
        '        ls_res = subprocess.run([*cli, "ls", uri], capture_output=True, text=True, check=False)',
        "        if ls_res.returncode != 0:",
        "            return False",
        "    return True",
        "",
        "",
        "def _write_receipts(path_str: str, receipts: dict[str, dict[str, object]]) -> None:",
        "    if not path_str:",
        "        return",
        "    p = pathlib.Path(path_str)",
        "    p.parent.mkdir(parents=True, exist_ok=True)",
        '    tmp = p.with_suffix(p.suffix + ".tmp")',
        '    tmp.write_text(json.dumps(receipts, indent=2, sort_keys=True) + "\\n", encoding="utf-8")',
        "    tmp.replace(p)",
        "",
    ]

    default_worker_image = site.effective_runner_image() if site is not None else "ubuntu:22.04"
    max_retries = 2 if (site is not None and site.spot) else 1

    step_meta: dict[str, dict[str, object]] = {}
    for step in topo:
        marker_uri = (
            site.step_success_marker_uri(plan.sample_id, plan.experiment_name, step.step_id)
            if (site is not None and step.remote_outputs)
            else ""
        )
        step_meta[step.step_id] = {
            "scope": step.execution_scope,
            "depends_on": list(step.depends_on),
            "marker_uri": marker_uri,
            "command_sha256": step.command_sha256,
            "remote_outputs": sorted(set(step.remote_outputs.values())),
        }

        if step.execution_scope == "controller":
            fn_name = f"controller_step_{step.step_id}"
            lines.extend(
                [
                    f"# Controller-dispatched step ({step.pipeline_id} / engine={step.engine}):",
                    "# Launches its own remote cloud/cluster jobs directly from the controller.",
                    f"def {fn_name}() -> dict[str, object]:",
                    f"    script = {step.shell_command!r}",
                    f'    res = _run_step_shell({step.step_id!r}, script, raise_classified=False)',
                    '    res["scope"] = "controller"',
                    "    return res",
                    "",
                ]
            )
            continue

        fn_name = f"step_{step.step_id}"
        if step.container_image and "/" in step.container_image:
            img = f'Image.from_registry("{step.container_image}")'
        else:
            img = f'Image.from_registry("{default_worker_image}")'
        max_mem = max(step.resources.memory_gb * 4, 64)
        max_disk = max(step.resources.disk_gb * 4, 500)
        retries_expr = (
            f"Retries(max_retries={max_retries}, memory_multiplier=2.0, max_memory={max_mem}, "
            f"disk_multiplier=2.0, max_disk={max_disk}, timeout_multiplier=1.5)"
        )
        fn_args = [
            f"image={img}",
            f"min_cpu={step.resources.cpus}",
            f"min_memory={step.resources.memory_gb}",
            f"min_disk={step.resources.disk_gb}",
            f"retries={retries_expr}",
        ]
        if nvme_capable and step.resources.disk_gb >= 200:
            fn_args.append(f"local_nvme_gb={step.resources.disk_gb}")
        if step.resources.gpu:
            fn_args.append(f'gpu="{step.resources.gpu}"')
        if step.env:
            fn_args.append(f"env={dict(step.env)!r}")
        lines.extend(
            [
                f"# Worker-dispatched step ({step.pipeline_id} / engine={step.engine})",
                f"@app.function({', '.join(fn_args)})",
                f"def {fn_name}() -> dict[str, object]:",
                f"    script = {step.shell_command!r}",
                f'    res = _run_step_shell({step.step_id!r}, script, raise_classified=True)',
                '    res["scope"] = "worker"',
                "    return res",
                "",
            ]
        )

    fn_registry_entries = ", ".join(
        f"{s.step_id!r}: {'controller_step_' if s.execution_scope == 'controller' else 'step_'}{s.step_id}"
        for s in topo
    )
    lines.extend(
        [
            f"RESUME = {bool(resume)!r}",
            f"CONTINUE_ON_ERROR = {bool(continue_on_error)!r}",
            f"ALLOW_PARTIAL_MERGE = {bool(allow_partial_merge)!r}",
            f"MAX_PARALLEL = {eff_max_p}",
            f"TSAMERGE_STEP_ID = {plan.tsamerge_step_id!r}",
            f"RECEIPTS_PATH = {receipts_path!r}",
            f"STEP_ORDER = {[s.step_id for s in topo]!r}",
            f"STEP_META = {step_meta!r}",
            f"STEP_FUNCS = {{{fn_registry_entries}}}",
            "",
            "",
            "@app.local_entrypoint()",
            "def main() -> None:",
            "    # Dependency-driven DAG dispatcher with GCS _SUCCESS.json resume and failure isolation",
            "    if not STEP_ORDER:",
            "        return",
            "    receipts: dict[str, dict[str, object]] = {}",
            "    succeeded: set[str] = set()",
            "    failed: set[str] = set()",
            "    pending: list[str] = list(STEP_ORDER)",
            "    in_flight: dict[str, tuple[str, object, float]] = {}",
            "    halted = False",
            "    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_PARALLEL) as ctrl_pool:",
            "        while pending or in_flight:",
            "            made_progress = True",
            "            while made_progress and not halted:",
            "                made_progress = False",
            "                for sid in list(pending):",
            "                    meta = STEP_META[sid]",
            '                    deps = list(meta["depends_on"])',
            "                    failed_deps = [d for d in deps if d in failed]",
            "                    if failed_deps:",
            "                        if ALLOW_PARTIAL_MERGE and sid == TSAMERGE_STEP_ID:",
            "                            unsettled = [d for d in deps if d in STEP_META and d not in succeeded and d not in failed]",
            "                            if unsettled:",
            "                                continue",
            "                        else:",
            "                            pending.remove(sid)",
            "                            failed.add(sid)",
            "                            receipts[sid] = {",
            '                                "step_id": sid,',
            '                                "scope": meta["scope"],',
            '                                "status": "blocked",',
            '                                "returncode": None,',
            '                                "duration_sec": 0.0,',
            '                                "message": f"Blocked by failed dependency: {failed_deps[0]}",',
            "                            }",
            "                            _write_receipts(RECEIPTS_PATH, receipts)",
            "                            made_progress = True",
            "                            continue",
            "                    unmet = [d for d in deps if d in STEP_META and d not in succeeded and not (ALLOW_PARTIAL_MERGE and sid == TSAMERGE_STEP_ID and d in failed)]",
            "                    if unmet:",
            "                        continue",
            "                    if len(in_flight) >= MAX_PARALLEL:",
            "                        break",
            "                    pending.remove(sid)",
            "                    if RESUME and _check_gcs_step_complete(",
            "                        sid,",
            '                        str(meta["marker_uri"]),',
            '                        str(meta["command_sha256"]),',
            '                        list(meta["remote_outputs"]),',
            "                    ):",
            "                        succeeded.add(sid)",
            "                        receipts[sid] = {",
            '                            "step_id": sid,',
            '                            "scope": meta["scope"],',
            '                            "status": "cached",',
            '                            "returncode": 0,',
            '                            "duration_sec": 0.0,',
            '                            "message": f"GCS _SUCCESS.json verified ({meta[\'marker_uri\']})",',
            "                        }",
            "                        _write_receipts(RECEIPTS_PATH, receipts)",
            "                        made_progress = True",
            "                        continue",
            "                    fn = STEP_FUNCS[sid]",
            '                    if meta["scope"] == "controller":',
            '                        in_flight[sid] = ("controller", ctrl_pool.submit(fn), time.monotonic())',
            "                    else:",
            '                        in_flight[sid] = ("worker", fn.spawn(), time.monotonic())',
            "                    made_progress = True",
            "            if not in_flight:",
            "                break",
            "            done_sids: list[str] = []",
            "            for sid, (kind, handle, _started) in list(in_flight.items()):",
            '                if kind == "controller" and handle.done():',
            "                    done_sids.append(sid)",
            '                elif kind == "worker":',
            '                    raw_fut = getattr(handle, "_future", None)',
            "                    if raw_fut is None or raw_fut.done():",
            "                        done_sids.append(sid)",
            "            if not done_sids:",
            "                time.sleep(0.5)",
            "                continue",
            "            for sid in done_sids:",
            "                kind, handle, started = in_flight.pop(sid)",
            "                elapsed = round(time.monotonic() - started, 3)",
            "                try:",
            '                    res = handle.result() if kind == "controller" else gather([handle])[0]',
            "                    rc = int(res.get('returncode', 0)) if isinstance(res, dict) else 0",
            '                    msg = str(res.get("message", "")) if isinstance(res, dict) else ""',
            "                    dur = float(res.get('duration_sec', elapsed)) if isinstance(res, dict) else elapsed",
            "                except Exception as exc:",
            "                    rc = int(getattr(exc, 'exit_code', None) or 1)",
            '                    msg = f"{type(exc).__name__}: {exc}"',
            "                    dur = elapsed",
            "                if rc == 0:",
            "                    succeeded.add(sid)",
            "                    receipts[sid] = {",
            '                        "step_id": sid,',
            '                        "scope": kind,',
            '                        "status": "succeeded",',
            '                        "returncode": 0,',
            '                        "duration_sec": dur,',
            '                        "message": msg,',
            "                    }",
            "                else:",
            "                    failed.add(sid)",
            "                    receipts[sid] = {",
            '                        "step_id": sid,',
            '                        "scope": kind,',
            '                        "status": "failed",',
            '                        "returncode": rc,',
            '                        "duration_sec": dur,',
            '                        "message": msg,',
            "                    }",
            "                    if not CONTINUE_ON_ERROR:",
            "                        halted = True",
            "                _write_receipts(RECEIPTS_PATH, receipts)",
            "    if failed:",
            '        raise RuntimeError(f"tsarun cloud DAG finished with {len(failed)} failed/blocked step(s): {sorted(failed)}")',
            "",
        ]
    )
    return "\n".join(lines)


_render_runplz_app = render_runplz_app


def write_script_bundle(
    plan: ExecutionPlan,
    *,
    out_dir: str | Path | None = None,
    case: PatientCase | None = None,
    target: str = "local",
    max_parallel: int = 2,
    budget_usd: float | None = None,
    site: SiteConfig | None = None,
    runplz_target: str = "",
    resume: bool = True,
    continue_on_error: bool = True,
    allow_partial_merge: bool = False,
) -> ExecutionSummary:
    """Materialize a complete, auditable, runnable bundle without executing heavy tools.

    Writes ``plan.json``, ``dag.md``, ``compute_plan.json``, ``COMPUTE_PLAN.md``,
    ``site.json`` (if ``site`` provided), ``preflight.json`` (if ``case`` provided),
    initial ``status.json`` + ``dashboard.html``, ``configs/*``, ``scripts/*``,
    ``run_all.sh``, ``runplz_app.py``, and ``tsamerge`` manifests.
    """
    target_dir = Path(out_dir) if out_dir is not None else Path(plan.out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    configs_dir = target_dir / "configs"
    scripts_dir = target_dir / "scripts"
    logs_dir = target_dir / "logs"
    configs_dir.mkdir(parents=True, exist_ok=True)
    scripts_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    schedule = build_compute_schedule(
        plan,
        target=target,
        max_parallel=max_parallel,
        budget_usd=budget_usd,
    )

    site_json_path = ""
    if site is not None:
        s_path = target_dir / "site.json"
        s_path.write_text(json.dumps(site.to_dict(), indent=2) + "\n", encoding="utf-8")
        site_json_path = str(s_path)

    preflight_json_path = ""
    if case is not None:
        pf = run_preflight(plan, case, backend="script", site=site)
        pf_path = target_dir / "preflight.json"
        pf_path.write_text(json.dumps(pf.to_dict(), indent=2) + "\n", encoding="utf-8")
        preflight_json_path = str(pf_path)

    for step in plan.topological_steps():
        for rel_path, content in step.generated_files.items():
            cfg_file = target_dir / rel_path
            cfg_file.parent.mkdir(parents=True, exist_ok=True)
            cfg_file.write_text(content, encoding="utf-8")

    master_lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "",
        f"# Master tsarun topological launcher for {plan.sample_id} ({plan.experiment_name})",
        f'ROOT_DIR="{target_dir}"',
        "",
    ]
    receipts: list[StepReceipt] = []
    for idx, step in enumerate(plan.topological_steps(), 1):
        script_path = scripts_dir / f"{idx:02d}_{step.step_id}.sh"
        body = [
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            f"# Step {idx}: {step.step_id} ({step.stage} / {step.pipeline_id} / engine={step.engine} / scope={step.execution_scope})",
            f"# Depends on: {', '.join(step.depends_on) or 'none'}",
        ]
        if step.remote_outputs:
            body.append(f"# Remote outputs: {len(step.remote_outputs)} artifact(s) -> {next(iter(step.remote_outputs.values()))}")
        body.extend(["", step.shell_command, ""])
        script_path.write_text("\n".join(body), encoding="utf-8")
        script_path.chmod(0o755)
        master_lines.append(f'echo "[tsarun {idx}/{len(plan.steps)}] {step.step_id} ({step.display_name})"')
        master_lines.append(f"bash {shlex.quote(str(script_path))}")
        receipts.append(StepReceipt(step_id=step.step_id, status="planned", command=step.shell_command))

    master_script = target_dir / "run_all.sh"
    master_script.write_text("\n".join(master_lines) + "\n", encoding="utf-8")
    master_script.chmod(0o755)

    runs_json = target_dir / f"{plan.sample_id}_tsamerge_runs.json"
    runs_tsv = target_dir / f"{plan.sample_id}_tsamerge_runs.tsv"
    runs_json.write_text(
        json.dumps(plan.to_tsamerge_manifest(relative_to=target_dir), indent=2) + "\n",
        encoding="utf-8",
    )
    runs_tsv.write_text(plan.to_tsamerge_tsv(relative_to=target_dir), encoding="utf-8")

    plan_json = target_dir / "plan.json"
    plan_json.write_text(json.dumps(plan.to_dict(), indent=2) + "\n", encoding="utf-8")

    cp_json = target_dir / "compute_plan.json"
    cp_md = target_dir / "COMPUTE_PLAN.md"
    cp_json.write_text(json.dumps(schedule.to_dict(), indent=2) + "\n", encoding="utf-8")
    cp_md.write_text(schedule.to_markdown(), encoding="utf-8")

    dag_lines = [
        f"# tsarun Execution Plan — {plan.sample_id} ({plan.experiment_name})",
        "",
        f"- **Steps:** {len(plan.steps)} ({len(schedule.waves)} waves, est. wall-clock `{schedule.scheduled_wall_clock_s:.0f}s`)",
        f"- **Materialized TSA Runs (for `tsamerge`):** {len(plan.tsa_runs)}",
        f"- **Skipped / Pruned Combinations:** {len(plan.skipped)}",
        f"- **Estimated Cost (`{schedule.target}`):** `${schedule.budget.estimated_usd:.2f}`",
    ]
    if site is not None:
        dag_lines.append(
            f"- **Site Profile:** `{site.name}` (`{site.provider}`, nextflow=`{site.effective_nextflow_executor()}`, "
            f"wdl=`{site.effective_wdl_executor()}`, runplz=`{site.effective_runplz_target()}`)"
        )
    dag_lines.extend(
        [
            "",
            "## DAG",
            "",
            "```mermaid",
            plan.to_mermaid_dag().rstrip("\n"),
            "```",
            "",
            "## Steps & Dispatch Scope",
            "",
            "| Step | Stage | Engine | Scope | Remote Output Prefix |",
            "|---|---|---|---|---|",
        ]
    )
    for step in plan.topological_steps():
        first_remote = next(iter(step.remote_outputs.values()), "")
        remote_prefix = first_remote.rsplit("/", 1)[0] if "/" in first_remote else "-"
        dag_lines.append(
            f"| `{step.step_id}` | {step.stage} | `{step.engine}` | `{step.execution_scope}` | `{remote_prefix}` |"
        )
    dag_lines.extend(
        [
            "",
            "## TSA Runs Emitted to `tsamerge`",
            "",
            "| `run_id` | Timepoints | Sequencing | Data Source | Genomics | ORF Method | Epitope Method | Format | Origin |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for run in plan.tsa_runs:
        dag_lines.append(
            f"| `{run.run_id}` | {'+'.join(run.timepoints) or '-'} | {'+'.join(run.sequencing) or '-'} "
            f"| {run.data_source or '-'} | {run.genomics or '-'} | {run.orf_method or '-'} | {run.epitope_method or '-'} | `{run.format}` "
            f"| {'precomputed' if run.precomputed else 'fresh'} |"
        )
    if plan.skipped:
        dag_lines.extend(
            [
                "",
                "## Skipped Combinations (Audit Log)",
                "",
                "| Timepoints | Sequencing | Genomics | ORF | Epitope | Reason |",
                "|---|---|---|---|---|---|",
            ]
        )
        for sk in plan.skipped:
            dag_lines.append(
                f"| {'+'.join(sk.timepoints) or '-'} | {'+'.join(sk.sequencing) or '-'} "
                f"| {sk.genomics or '-'} | {sk.orf_method or '-'} | {sk.epitope_method or '-'} | {sk.reason} |"
            )

    dag_md = target_dir / "dag.md"
    dag_md.write_text("\n".join(dag_lines) + "\n", encoding="utf-8")

    runplz_script = target_dir / "runplz_app.py"
    receipts_json_path = str(target_dir / "cloud_step_receipts.json")
    runplz_script.write_text(
        render_runplz_app(
            plan,
            schedule,
            site=site,
            target_backend=runplz_target,
            resume=resume,
            continue_on_error=continue_on_error,
            allow_partial_merge=allow_partial_merge,
            max_parallel=max_parallel,
            receipts_path=receipts_json_path,
        ),
        encoding="utf-8",
    )

    monitor = RunMonitor(plan, schedule, target_dir, quiet=True)
    monitor.write_initial_planned()

    return ExecutionSummary(
        backend="script",
        out_dir=str(target_dir),
        plan_json=str(plan_json),
        runs_json=str(runs_json),
        runs_tsv=str(runs_tsv),
        dag_md=str(dag_md),
        master_script=str(master_script),
        runplz_script=str(runplz_script),
        compute_plan_json=str(cp_json),
        compute_plan_md=str(cp_md),
        preflight_json=preflight_json_path,
        dashboard_html=str(monitor.dashboard_path),
        status_json=str(monitor.status_path),
        site_json=site_json_path,
        receipts=tuple(receipts),
    )


def _step_outputs_exist(step: PlannedStep) -> bool:
    if not step.outputs:
        return False
    for p_str in step.outputs.values():
        p = Path(p_str)
        if not p.exists():
            return False
        if p.is_file() and p.stat().st_size == 0:
            return False
    return True


def _compute_step_fingerprint(step: PlannedStep) -> dict[str, Any]:
    """Compute a deterministic provenance fingerprint over step command, generated configs, and local inputs."""
    h = hashlib.sha256()
    h.update(step.shell_command.encode("utf-8"))
    for k in sorted(step.generated_files):
        h.update(b"\x00")
        h.update(k.encode("utf-8"))
        h.update(b"\x00")
        h.update(step.generated_files[k].encode("utf-8"))
    input_stats: dict[str, dict[str, int]] = {}
    for k in sorted(step.input_files):
        p_str = step.input_files[k]
        p = Path(p_str)
        if p.exists() and p.is_file():
            st = p.stat()
            input_stats[p_str] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns}
    return {
        "schema": "tsarun.step_fingerprint.v1",
        "step_id": step.step_id,
        "pipeline_id": step.pipeline_id,
        "command_sha256": h.hexdigest(),
        "inputs": input_stats,
    }


def _write_step_fingerprint(step: PlannedStep, logs_dir: Path) -> None:
    fp_path = logs_dir / f"{step.step_id}.fingerprint.json"
    try:
        fp_path.write_text(json.dumps(_compute_step_fingerprint(step), indent=2) + "\n", encoding="utf-8")
    except OSError:
        pass


def _can_reuse_cached_step(step: PlannedStep, logs_dir: Path) -> tuple[bool, str]:
    """Verify cached outputs are both materialized AND provenance-fresh (matching command, configs, and inputs)."""
    if not _step_outputs_exist(step):
        return False, "missing outputs"
    fp_path = logs_dir / f"{step.step_id}.fingerprint.json"
    cur = _compute_step_fingerprint(step)
    if fp_path.is_file():
        try:
            prev = json.loads(fp_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False, "unreadable fingerprint sidecar"
        if prev.get("command_sha256") != cur["command_sha256"]:
            return False, "stale cache: command or generated config changed"
        prev_inputs = prev.get("inputs") or {}
        for p_str, cur_stat in cur["inputs"].items():
            old_stat = prev_inputs.get(p_str)
            if old_stat != cur_stat:
                return False, f"stale cache: input file changed ({Path(p_str).name})"
        return True, "Outputs materialized & fingerprint verified"

    # Legacy/pre-existing output without fingerprint sidecar: verify outputs are no older than local inputs
    out_mtimes = [Path(p).stat().st_mtime_ns for p in step.outputs.values() if Path(p).is_file()]
    in_mtimes = [v["mtime_ns"] for v in cur["inputs"].values()]
    if out_mtimes and in_mtimes and min(out_mtimes) < max(in_mtimes):
        return False, "stale cache: local input newer than existing output"
    return True, "Outputs already materialized"


def _tail_nonempty_line(path: Path) -> str:
    if not path.is_file():
        return ""
    try:
        from .report import _strip_time_l_lines

        raw = path.read_text(encoding="utf-8", errors="replace").splitlines()
        cleaned = [ln.strip() for ln in _strip_time_l_lines(raw) if ln.strip()]
        return cleaned[-1][:180] if cleaned else ""
    except OSError:
        return ""


def _parse_peak_rss_mb(stderr_text: str) -> float | None:
    """Extract peak RSS (MB) from macOS `/usr/bin/time -l` or Linux `/usr/bin/time -v` if present."""
    for line in stderr_text.splitlines():
        low = line.lower().strip()
        if "maximum resident set size" in low:
            nums = [tok for tok in low.replace(":", " ").split() if tok.isdigit()]
            if nums:
                val = float(nums[0])
                # macOS reports bytes; Linux reports KiB
                return round(val / (1024 * 1024), 1) if sys.platform == "darwin" else round(val / 1024.0, 1)
    return None


def _run_single_step(
    step: PlannedStep,
    *,
    logs_dir: Path,
    monitor: RunMonitor,
) -> StepReceipt:
    stdout_path = logs_dir / f"{step.step_id}.stdout.log"
    stderr_path = logs_dir / f"{step.step_id}.stderr.log"
    monitor.update_step(step.step_id, "running", message=f"Launching {step.display_name}")

    t0 = time.monotonic()
    cmd = ["bash", "-euo", "pipefail", "-c", step.shell_command]
    # Use /usr/bin/time -l on macOS if present so we record real Peak RSS per step
    use_time = sys.platform == "darwin" and Path("/usr/bin/time").is_file()
    exec_cmd = ["/usr/bin/time", "-l", *cmd] if use_time else cmd

    with stdout_path.open("w", encoding="utf-8") as fout, stderr_path.open("w", encoding="utf-8") as ferr:
        proc = subprocess.Popen(exec_cmd, stdout=fout, stderr=ferr, text=True)
        last_heartbeat = t0
        while True:
            rc = proc.poll()
            if rc is not None:
                break
            now = time.monotonic()
            if now - last_heartbeat >= 5.0:
                tail = _tail_nonempty_line(stderr_path) or _tail_nonempty_line(stdout_path)
                monitor.update_step(step.step_id, "running", last_log_line=tail)
                last_heartbeat = now
            time.sleep(0.2)

    elapsed = time.monotonic() - t0
    stderr_txt = stderr_path.read_text(encoding="utf-8", errors="replace") if stderr_path.is_file() else ""
    peak_rss = _parse_peak_rss_mb(stderr_txt)
    last_line = _tail_nonempty_line(stderr_path) or _tail_nonempty_line(stdout_path)

    if proc.returncode == 0:
        _write_step_fingerprint(step, logs_dir)
        monitor.update_step(
            step.step_id,
            "succeeded",
            returncode=0,
            duration_s=elapsed,
            peak_rss_mb=peak_rss,
            last_log_line=last_line,
        )
        return StepReceipt(
            step_id=step.step_id,
            status="succeeded",
            returncode=0,
            duration_sec=elapsed,
            command=step.shell_command,
            stdout_log=str(stdout_path),
            stderr_log=str(stderr_path),
            peak_rss_mb=peak_rss,
        )

    msg = last_line or f"Exited with code {proc.returncode}"
    monitor.update_step(
        step.step_id,
        "failed",
        returncode=proc.returncode,
        duration_s=elapsed,
        peak_rss_mb=peak_rss,
        message=msg,
        last_log_line=last_line,
    )
    return StepReceipt(
        step_id=step.step_id,
        status="failed",
        returncode=proc.returncode,
        duration_sec=elapsed,
        command=step.shell_command,
        message=msg,
        stdout_log=str(stdout_path),
        stderr_log=str(stderr_path),
        peak_rss_mb=peak_rss,
    )


def execute_local(
    plan: ExecutionPlan,
    *,
    out_dir: str | Path | None = None,
    case: PatientCase | None = None,
    target: str = "local",
    max_parallel: int = 2,
    budget_usd: float | None = None,
    resume: bool = True,
    continue_on_error: bool = True,
    allow_partial_merge: bool = False,
    quiet: bool = False,
    site: SiteConfig | None = None,
) -> ExecutionSummary:
    """Execute planned DAG locally with wave concurrency, live monitoring, and full forensic QC report."""
    bundle = write_script_bundle(
        plan,
        out_dir=out_dir,
        case=case,
        target=target,
        max_parallel=max_parallel,
        budget_usd=budget_usd,
        site=site,
    )
    target_dir = Path(bundle.out_dir)
    logs_dir = target_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    schedule = build_compute_schedule(
        plan,
        target=target,
        max_parallel=max_parallel,
        budget_usd=budget_usd,
    )
    pf: PreflightReport | None = None
    if case is not None:
        pf = run_preflight(plan, case, backend="local", site=site)
        pf_path = target_dir / "preflight.json"
        pf_path.write_text(json.dumps(pf.to_dict(), indent=2) + "\n", encoding="utf-8")

    if not quiet:
        print(format_short_schedule_banner(schedule), file=sys.stderr, flush=True)

    if schedule.budget.over_budget:
        raise RuntimeError(
            f"Planned estimated spend (${schedule.budget.estimated_usd:.2f}) exceeds budget cap "
            f"(${schedule.budget.budget_usd:.2f}). Raise --budget-usd or prune tracks."
        )

    monitor = RunMonitor(plan, schedule, target_dir, quiet=quiet)
    monitor.start_run(message=f"Executing {len(plan.steps)} steps (max_parallel={max_parallel})")
    t_run_start = time.monotonic()

    topo = plan.topological_steps()
    by_id = {s.step_id: s for s in topo}
    receipts_by_id: dict[str, StepReceipt] = {}
    succeeded_steps: set[str] = set()
    executed_steps: set[str] = set()
    failed_steps: set[str] = set()
    pending: set[str] = set(by_id.keys())
    in_flight: dict[concurrent.futures.Future[StepReceipt], PlannedStep] = {}
    partial_merge_note = ""
    halted = False

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, max_parallel)) as pool:
        while pending or in_flight:
            # 1. Propagate blocked status & schedule newly ready steps
            made_progress = True
            while made_progress and not halted:
                made_progress = False
                for sid in list(pending):
                    step = by_id[sid]
                    failed_deps = [d for d in step.depends_on if d in failed_steps]
                    if failed_deps:
                        # Optional partial merge: allow tsamerge to run on all materialized passing runs!
                        if allow_partial_merge and sid == plan.tsamerge_step_id:
                            # Wait until all non-failed deps are settled
                            unsettled = [d for d in step.depends_on if d in by_id and d not in succeeded_steps and d not in failed_steps]
                            if unsettled:
                                continue
                            valid_runs = [
                                r
                                for r in plan.tsa_runs
                                if (r.precomputed and Path(r.file).exists())
                                or (r.step_id in succeeded_steps and Path(r.file).exists())
                            ]
                            excluded_runs = [r.run_id for r in plan.tsa_runs if r not in valid_runs]
                            if valid_runs:
                                allowed_ids = {r.run_id for r in valid_runs}
                                Path(bundle.runs_json).write_text(
                                    json.dumps(
                                        plan.to_tsamerge_manifest(relative_to=target_dir, allowed_run_ids=allowed_ids),
                                        indent=2,
                                    )
                                    + "\n",
                                    encoding="utf-8",
                                )
                                Path(bundle.runs_tsv).write_text(
                                    plan.to_tsamerge_tsv(relative_to=target_dir, allowed_run_ids=allowed_ids),
                                    encoding="utf-8",
                                )
                                audit_doc = {
                                    "included_runs": sorted(allowed_ids),
                                    "excluded_failed_runs": excluded_runs,
                                    "failed_upstream_steps": failed_deps,
                                }
                                (target_dir / "partial_merge_audit.json").write_text(
                                    json.dumps(audit_doc, indent=2) + "\n",
                                    encoding="utf-8",
                                )
                                partial_merge_note = (
                                    f"Merged {len(valid_runs)}/{len(plan.tsa_runs)} materialized runs; "
                                    f"excluded {len(excluded_runs)} failed run(s): {', '.join(excluded_runs)}"
                                )
                                # Fall through to submit tsamerge!
                            else:
                                pending.remove(sid)
                                failed_steps.add(sid)
                                msg = f"Upstream dependencies failed ({', '.join(failed_deps)}); 0 valid runs for partial merge"
                                monitor.update_step(sid, "blocked", returncode=-1, message=msg)
                                receipts_by_id[sid] = StepReceipt(
                                    step_id=sid, status="blocked", returncode=-1, command=step.shell_command, message=msg
                                )
                                made_progress = True
                                continue
                        else:
                            pending.remove(sid)
                            failed_steps.add(sid)
                            msg = f"Blocked by failed upstream step(s): {', '.join(failed_deps)}"
                            monitor.update_step(sid, "blocked", returncode=-1, message=msg)
                            receipts_by_id[sid] = StepReceipt(
                                step_id=sid, status="blocked", returncode=-1, command=step.shell_command, message=msg
                            )
                            made_progress = True
                            continue

                    # Check if all non-failed deps are satisfied
                    deps_ready = all(
                        d in succeeded_steps or (allow_partial_merge and sid == plan.tsamerge_step_id and d in failed_steps)
                        for d in step.depends_on
                        if d in by_id
                    )
                    if not deps_ready:
                        continue

                    # Check provenance-safe resume cache before taking a worker slot
                    # (never reuse cache if any upstream dependency freshly re-executed in this run)
                    upstream_reran = any(d in executed_steps for d in step.depends_on)
                    if resume and not upstream_reran:
                        can_reuse, cache_reason = _can_reuse_cached_step(step, logs_dir)
                        if can_reuse:
                            pending.remove(sid)
                            succeeded_steps.add(sid)
                            monitor.update_step(sid, "cached", returncode=0, duration_s=0.0, message=cache_reason)
                            receipts_by_id[sid] = StepReceipt(
                                step_id=sid,
                                status="skipped_existing",
                                returncode=0,
                                command=step.shell_command,
                                message=cache_reason,
                            )
                            made_progress = True
                            continue

                    if len(in_flight) < max(1, max_parallel):
                        pending.remove(sid)
                        fut = pool.submit(_run_single_step, step, logs_dir=logs_dir, monitor=monitor)
                        in_flight[fut] = step
                        made_progress = True

            if not in_flight:
                if halted and pending:
                    for sid in list(pending):
                        pending.remove(sid)
                        step = by_id[sid]
                        msg = "Stopped after upstream failure (continue_on_error=False)"
                        monitor.update_step(sid, "blocked", returncode=-1, message=msg)
                        receipts_by_id[sid] = StepReceipt(
                            step_id=sid, status="blocked", returncode=-1, command=step.shell_command, message=msg
                        )
                break

            done_futs, _ = concurrent.futures.wait(
                in_flight.keys(),
                return_when=concurrent.futures.FIRST_COMPLETED,
            )
            for fut in done_futs:
                step = in_flight.pop(fut)
                rec = fut.result()
                receipts_by_id[step.step_id] = rec
                if rec.status in {"succeeded", "skipped_existing"}:
                    succeeded_steps.add(step.step_id)
                    if rec.status == "succeeded":
                        executed_steps.add(step.step_id)
                else:
                    failed_steps.add(step.step_id)
                    if not continue_on_error:
                        halted = True

    total_elapsed = time.monotonic() - t_run_start
    monitor.finish_run()

    ordered_receipts = tuple(receipts_by_id[s.step_id] for s in topo if s.step_id in receipts_by_id)
    report: RunReport = build_run_report(
        plan=plan,
        schedule=schedule,
        backend="local",
        step_receipts=[r.to_dict() for r in ordered_receipts],
        elapsed_s=total_elapsed,
        preflight=pf,
        partial_merge_note=partial_merge_note,
    )
    rep_json, rep_md, rep_html = write_run_report(report, target_dir)

    summary = ExecutionSummary(
        backend="local",
        out_dir=bundle.out_dir,
        plan_json=bundle.plan_json,
        runs_json=bundle.runs_json,
        runs_tsv=bundle.runs_tsv,
        dag_md=bundle.dag_md,
        master_script=bundle.master_script,
        runplz_script=bundle.runplz_script,
        compute_plan_json=bundle.compute_plan_json,
        compute_plan_md=bundle.compute_plan_md,
        preflight_json=str(target_dir / "preflight.json") if pf is not None else bundle.preflight_json,
        dashboard_html=str(monitor.dashboard_path),
        status_json=str(monitor.status_path),
        report_md=str(rep_md),
        report_json=str(rep_json),
        report_html=str(rep_html),
        site_json=bundle.site_json,
        receipts=ordered_receipts,
    )
    (target_dir / "execution_state.json").write_text(json.dumps(summary.to_dict(), indent=2) + "\n", encoding="utf-8")
    return summary


def execute_runplz(
    plan: ExecutionPlan,
    *,
    out_dir: str | Path | None = None,
    case: PatientCase | None = None,
    target_backend: str = "",
    budget_usd: float | None = None,
    submit: bool = False,
    site: SiteConfig | None = None,
    resume: bool = True,
    continue_on_error: bool = True,
    allow_partial_merge: bool = False,
    max_parallel: int | None = None,
    quiet: bool = False,
) -> ExecutionSummary:
    """Emit a durable, dependency-driven ``runplz`` DAG bundle and optionally dispatch it."""
    eff_target = (
        target_backend or (site.effective_runplz_target() if site is not None else "slurm")
    ).strip().lower()
    if eff_target not in VALID_RUNPLZ_TARGETS:
        raise ValueError(
            f"Unsupported runplz target {eff_target!r}; expected one of {VALID_RUNPLZ_TARGETS}"
        )
    if site is not None and eff_target == site.effective_runplz_target():
        target_alias = site.effective_compute_target()
    else:
        target_alias = {
            "colab": "colab-highmem",
            "gcp": "gcp-c3-standard-16",
            "aws": "aws-c7i-4xlarge",
            "modal": "modal-cpu-8",
            "brev": "brev-l4",
            "ssh": "local",
        }.get(eff_target, eff_target)
    eff_max_p = max_parallel or (site.max_parallel if (site is not None and site.max_parallel is not None) else 8)
    bundle = write_script_bundle(
        plan,
        out_dir=out_dir,
        case=case,
        target=target_alias,
        max_parallel=eff_max_p,
        budget_usd=budget_usd,
        site=site,
        runplz_target=eff_target,
        resume=resume,
        continue_on_error=continue_on_error,
        allow_partial_merge=allow_partial_merge,
    )
    target_dir = Path(bundle.out_dir)
    pf: PreflightReport | None = None
    if case is not None:
        pf = run_preflight(plan, case, backend="runplz", site=site)
        pf_path = target_dir / "preflight.json"
        pf_path.write_text(json.dumps(pf.to_dict(), indent=2) + "\n", encoding="utf-8")

    cmd = ["runplz", eff_target, bundle.runplz_script]
    if not submit:
        receipt = StepReceipt(
            step_id="runplz_dispatch",
            status="planned",
            command=shlex.join(cmd),
            message=f"Generated {bundle.runplz_script}; pass --submit to launch on runplz ({eff_target})",
        )
        return ExecutionSummary(
            backend=f"runplz:{eff_target}",
            out_dir=bundle.out_dir,
            plan_json=bundle.plan_json,
            runs_json=bundle.runs_json,
            runs_tsv=bundle.runs_tsv,
            dag_md=bundle.dag_md,
            master_script=bundle.master_script,
            runplz_script=bundle.runplz_script,
            compute_plan_json=bundle.compute_plan_json,
            compute_plan_md=bundle.compute_plan_md,
            preflight_json=bundle.preflight_json,
            dashboard_html=bundle.dashboard_html,
            status_json=bundle.status_json,
            site_json=bundle.site_json,
            receipts=(receipt,),
        )

    schedule = build_compute_schedule(
        plan,
        target=target_alias,
        max_parallel=eff_max_p,
        budget_usd=budget_usd,
    )
    monitor = RunMonitor(plan, schedule, target_dir, quiet=quiet)
    monitor.start_run(message=f"Dispatching {len(plan.steps)} steps on runplz:{eff_target}")
    receipts_file = target_dir / "cloud_step_receipts.json"
    if receipts_file.exists():
        receipts_file.unlink()

    t0 = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    elapsed = time.monotonic() - t0

    step_receipts: list[StepReceipt] = []
    if receipts_file.is_file():
        try:
            raw_map = json.loads(receipts_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raw_map = {}
        if isinstance(raw_map, dict) and raw_map:
            for step in plan.topological_steps():
                rec = raw_map.get(step.step_id)
                if not isinstance(rec, dict):
                    continue
                st = str(rec.get("status") or "failed")
                rc = rec.get("returncode")
                dur = float(rec.get("duration_sec") or 0.0)
                msg = str(rec.get("message") or "")
                rc_int = rc if isinstance(rc, int) else (-1 if st in {"blocked", "failed"} else 0)
                monitor.update_step(
                    step.step_id,
                    st,
                    returncode=rc_int,
                    duration_s=dur,
                    message=msg,
                )
                step_receipts.append(
                    StepReceipt(
                        step_id=step.step_id,
                        status=st,
                        returncode=rc_int,
                        duration_sec=dur,
                        command=step.shell_command,
                        message=msg,
                    )
                )

    if not step_receipts:
        step_receipts.append(
            StepReceipt(
                step_id="runplz_dispatch",
                status="succeeded" if proc.returncode == 0 else "failed",
                returncode=proc.returncode,
                duration_sec=elapsed,
                command=shlex.join(cmd),
                message=(proc.stderr or proc.stdout or "").strip()[-400:],
            )
        )

    monitor.finish_run()
    report: RunReport = build_run_report(
        plan=plan,
        schedule=schedule,
        backend=f"runplz:{eff_target}",
        step_receipts=[r.to_dict() for r in step_receipts],
        elapsed_s=elapsed,
        preflight=pf,
    )
    rep_json, rep_md, rep_html = write_run_report(report, target_dir)
    summary = ExecutionSummary(
        backend=f"runplz:{eff_target}",
        out_dir=bundle.out_dir,
        plan_json=bundle.plan_json,
        runs_json=bundle.runs_json,
        runs_tsv=bundle.runs_tsv,
        dag_md=bundle.dag_md,
        master_script=bundle.master_script,
        runplz_script=bundle.runplz_script,
        compute_plan_json=bundle.compute_plan_json,
        compute_plan_md=bundle.compute_plan_md,
        preflight_json=bundle.preflight_json,
        dashboard_html=str(monitor.dashboard_path),
        status_json=str(monitor.status_path),
        report_md=str(rep_md),
        report_json=str(rep_json),
        report_html=str(rep_html),
        site_json=bundle.site_json,
        receipts=tuple(step_receipts),
    )
    (target_dir / "execution_state.json").write_text(
        json.dumps(summary.to_dict(), indent=2) + "\n", encoding="utf-8"
    )
    return summary
