"""Execution backends for ``tsarun``: script bundle, parallel local DAG runner with live monitoring & QC, and ``runplz``."""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import logging
import shlex
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from .monitor import RunMonitor
from .planner import ExecutionPlan, PlannedStep
from .preflight import PreflightReport, run_preflight
from .report import RunReport, build_run_report, write_run_report
from .schedule import ComputeSchedule, build_compute_schedule, format_short_schedule_banner
from .schema import PatientCase
from .site import (
    VALID_RUNPLZ_TARGETS,
    SiteConfig,
    format_experiment_folder,
    publish_experiment_metadata,
    reindex_experiments_bucket,
    run_gcloud_storage,
)

logger = logging.getLogger(__name__)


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
    experiment_folder: str = ""
    experiment_yaml: str = ""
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
        if self.experiment_folder:
            out["experiment_folder"] = self.experiment_folder
        if self.experiment_yaml:
            out["experiment_yaml"] = self.experiment_yaml
        return out


def _fmt_kwargs(opts: Mapping[str, Any]) -> str:
    return ", ".join(f"{k}={v!r}" for k, v in opts.items() if v is not None)


def _render_runplz_backend_config(site: SiteConfig | None, target_backend: str) -> tuple[list[str], list[str]]:
    """Build ``runplz`` config imports and ``App(...)`` keyword arguments for a target backend."""
    eff = target_backend.strip().lower()
    if eff == "gcp" or (site is not None and site.provider == "gcp" and eff in {"", "gcp"}):
        opts: dict[str, Any] = {}
        if site is not None:
            opts = {
                "project": site.project or None,
                "zone": site.zone or None,
                "machine_type": site.machine_type or None,
                "image_family": site.effective_image_family() or None,
                "image_project": site.effective_image_project() or None,
                "use_docker": bool(site.use_docker),
                "boot_disk_gb": site.boot_disk_gb or None,
                "network": site.network or None,
                "subnet": site.subnet or None,
                "no_address": True if site.no_address else None,
                "iap_tunnel": True if site.iap_tunnel else None,
                "service_account": site.service_account or None,
                "scopes": site.scopes or None,
                "spot": bool(site.spot),
                "spot_fallback_to_on_demand": True if (site.spot and site.spot_fallback_to_on_demand) else None,
                "fallback_zones": site.fallback_zones or None,
            }
        return ["GcpConfig"], [f"gcp_config=GcpConfig({_fmt_kwargs(opts)})"]
    if eff == "slurm" or (site is not None and site.provider == "slurm" and eff in {"", "slurm"}):
        opts = {} if site is None else {
            "host": site.slurm_host or None,
            "partition": site.slurm_partition or None,
            "gpu_partition": site.slurm_gpu_partition or None,
            "account": site.slurm_account or None,
            "runtime": site.slurm_runtime or None,
            "sif_cache_dir": site.slurm_sif_cache or None,
            "work_dir": site.scratch_dir or None,
        }
        return ["SlurmConfig"], [f"slurm_config=SlurmConfig({_fmt_kwargs(opts)})"]
    if eff == "aws":
        opts = {} if site is None else {
            "region": site.aws_region or None,
            "key_name": site.aws_key_name or None,
            "volume_gb": site.boot_disk_gb or None,
            "spot": bool(site.spot),
        }
        return ["AwsConfig"], [f"aws_config=AwsConfig({_fmt_kwargs(opts)})"]
    simple = {
        "brev": ("BrevConfig", "brev_config=BrevConfig(auto_create_instances=True)"),
        "modal": ("ModalConfig", "modal_config=ModalConfig()"),
        "colab": ("ColabConfig", "colab_config=ColabConfig(high_mem=True)"),
        "ssh": ("SshConfig", "ssh_config=SshConfig()"),
    }
    if eff in simple:
        cls_name, kw = simple[eff]
        return [cls_name], [kw]
    return [], []


def check_gcs_step_complete(
    step_id: str,
    marker_uri: str,
    expected_sha: str,
    remote_uris: Sequence[str],
) -> bool:
    """Return ``True`` when a step's atomic GCS ``_SUCCESS.json`` and outputs are intact."""
    if not marker_uri or not remote_uris:
        return False
    cli = (
        ["gcloud", "storage"] if shutil.which("gcloud")
        else ["/snap/bin/gcloud", "storage"] if Path("/snap/bin/gcloud").is_file()
        else ["gsutil"] if shutil.which("gsutil")
        else None
    )
    if cli is None:
        return False
    cat_res = subprocess.run([*cli, "cat", marker_uri], capture_output=True, text=True, check=False)
    if cat_res.returncode != 0 or not cat_res.stdout.strip():
        return False
    try:
        doc = json.loads(cat_res.stdout)
    except ValueError:
        return False
    if doc.get("schema") != "tsarun.gcs_step_success.v1" or doc.get("step_id") != step_id:
        return False
    if expected_sha and doc.get("command_sha256") != expected_sha:
        return False
    return all(
        subprocess.run([*cli, "ls", uri], capture_output=True, text=True, check=False).returncode == 0
        for uri in remote_uris
    )


def run_dag_steps(
    step_ids: Sequence[str],
    depends_on: Mapping[str, Sequence[str]],
    *,
    submit_step: Callable[[str], Any],
    is_done: Callable[[Any], bool],
    collect_result: Callable[[str, Any, float], StepReceipt],
    check_cache: Callable[[str, bool], tuple[bool, str, str]] | None = None,
    on_partial_merge: Callable[[str, list[str], set[str]], tuple[bool, str]] | None = None,
    on_receipt: Callable[[StepReceipt], None] | None = None,
    command_for: Callable[[str], str] | None = None,
    max_parallel: int = 4,
    continue_on_error: bool = True,
    allow_partial_merge: bool = False,
    tsamerge_step_id: str = "",
    poll_interval_s: float = 0.2,
) -> tuple[dict[str, StepReceipt], set[str], set[str]]:
    """Run the unified dependency-driven DAG scheduler shared by local and cloud backends.

    Returns ``(receipts_by_id, succeeded_step_ids, failed_or_blocked_step_ids)``.
    """
    step_set = set(step_ids)
    pending, succeeded, executed, failed = list(step_ids), set[str](), set[str](), set[str]()
    receipts: dict[str, StepReceipt] = {}
    in_flight: dict[str, tuple[Any, float]] = {}
    limit = max(1, int(max_parallel))
    halted = False

    def record(rec: StepReceipt) -> None:
        receipts[rec.step_id] = rec
        if on_receipt is not None:
            on_receipt(rec)

    def cmd_of(sid: str) -> str:
        return command_for(sid) if command_for is not None else ""

    def block(sid: str, message: str) -> None:
        pending.remove(sid)
        failed.add(sid)
        record(StepReceipt(step_id=sid, status="blocked", returncode=-1, command=cmd_of(sid), message=message))

    while pending or in_flight:
        made_progress = True
        while made_progress and not halted:
            made_progress = False
            for sid in list(pending):
                deps = [d for d in depends_on.get(sid, ()) if d in step_set]
                failed_deps = [d for d in deps if d in failed]
                is_pm = allow_partial_merge and sid == tsamerge_step_id
                if failed_deps:
                    if is_pm:
                        if any(d not in succeeded and d not in failed for d in deps):
                            continue
                        if on_partial_merge is not None:
                            can_merge, block_msg = on_partial_merge(sid, failed_deps, succeeded)
                            if not can_merge:
                                block(sid, block_msg)
                                made_progress = True
                                continue
                    else:
                        block(sid, f"Blocked by failed upstream step(s): {', '.join(failed_deps)}")
                        made_progress = True
                        continue

                if any(d not in succeeded and not (is_pm and d in failed) for d in deps):
                    continue

                if check_cache is not None:
                    hit, cache_status, cache_msg = check_cache(sid, any(d in executed for d in deps))
                    if hit:
                        pending.remove(sid)
                        succeeded.add(sid)
                        record(StepReceipt(step_id=sid, status=cache_status, returncode=0, command=cmd_of(sid), message=cache_msg))
                        made_progress = True
                        continue

                if len(in_flight) >= limit:
                    continue
                pending.remove(sid)
                in_flight[sid] = (submit_step(sid), time.monotonic())
                made_progress = True

        if not in_flight:
            if halted:
                for sid in list(pending):
                    block(sid, "Stopped after upstream failure (continue_on_error=False)")
            break

        if all(isinstance(h, concurrent.futures.Future) for h, _ in in_flight.values()):
            done_futs, _ = concurrent.futures.wait(
                [h for h, _ in in_flight.values()], return_when=concurrent.futures.FIRST_COMPLETED
            )
            done_sids = [sid for sid, (h, _) in in_flight.items() if h in done_futs]
        else:
            done_sids = [sid for sid, (h, _) in in_flight.items() if is_done(h)]
            if not done_sids:
                time.sleep(poll_interval_s)
                continue

        for sid in done_sids:
            handle, started = in_flight.pop(sid)
            rec = collect_result(sid, handle, round(time.monotonic() - started, 3))
            record(rec)
            if rec.status in {"succeeded", "skipped_existing", "cached"}:
                succeeded.add(sid)
                if rec.status == "succeeded":
                    executed.add(sid)
            else:
                failed.add(sid)
                if not continue_on_error:
                    halted = True

    return receipts, succeeded, failed


def run_cloud_dag(
    step_order: Sequence[str],
    step_meta: Mapping[str, Mapping[str, Any]],
    step_funcs: Mapping[str, Any],
    *,
    gather_fn: Callable[[list[Any]], list[Any]],
    resume: bool = True,
    continue_on_error: bool = True,
    allow_partial_merge: bool = False,
    max_parallel: int = 4,
    tsamerge_step_id: str = "",
    receipts_path: str = "",
    experiment_metadata: Mapping[str, str] | None = None,
    reindex_on_complete: bool = True,
) -> dict[str, dict[str, Any]]:
    """Execute a generated ``runplz`` DAG via :func:`run_dag_steps` with GCS resume and live receipts."""
    if not step_order:
        return {}
    raw_receipts: dict[str, dict[str, Any]] = {}
    depends_on = {sid: tuple(step_meta[sid].get("depends_on") or ()) for sid in step_order}

    def persist(rec: StepReceipt) -> None:
        raw_receipts[rec.step_id] = {
            "step_id": rec.step_id,
            "scope": str(step_meta[rec.step_id].get("scope") or "worker"),
            "status": rec.status,
            "returncode": None if rec.status == "blocked" else rec.returncode,
            "duration_sec": rec.duration_sec,
            "message": rec.message,
        }
        if receipts_path:
            p = Path(receipts_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(p.suffix + ".tmp")
            tmp.write_text(json.dumps(raw_receipts, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            tmp.replace(p)

    def check_gcs_cache(sid: str, upstream_reran: bool) -> tuple[bool, str, str]:
        if not resume or upstream_reran:
            return False, "", ""
        meta = step_meta[sid]
        marker = str(meta.get("marker_uri") or "")
        ok = check_gcs_step_complete(
            sid, marker, str(meta.get("command_sha256") or ""), list(meta.get("remote_outputs") or ())
        )
        return (True, "cached", f"GCS _SUCCESS.json verified ({marker})") if ok else (False, "", "")

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(max_parallel))) as ctrl_pool:
        def submit_one(sid: str) -> tuple[str, Any]:
            fn = step_funcs[sid]
            if str(step_meta[sid].get("scope") or "worker") == "controller":
                return "controller", ctrl_pool.submit(fn)
            return "worker", fn.spawn()

        def handle_done(tagged: tuple[str, Any]) -> bool:
            kind, handle = tagged
            raw = handle if kind == "controller" else getattr(handle, "_future", None)
            return raw is None or bool(raw.done())

        def collect_one(sid: str, tagged: tuple[str, Any], elapsed: float) -> StepReceipt:
            kind, handle = tagged
            try:
                res = handle.result() if kind == "controller" else gather_fn([handle])[0]
                rc = int(res.get("returncode", 0)) if isinstance(res, dict) else 0
                msg = str(res.get("message", "")) if isinstance(res, dict) else ""
                dur = float(res.get("duration_sec", elapsed)) if isinstance(res, dict) else elapsed
            except Exception as exc:
                rc = int(getattr(exc, "exit_code", None) or 1)
                msg, dur = f"{type(exc).__name__}: {exc}", elapsed
            return StepReceipt(step_id=sid, status="succeeded" if rc == 0 else "failed", returncode=rc, duration_sec=dur, message=msg)

        _, _, failed = run_dag_steps(
            step_order,
            depends_on,
            submit_step=submit_one,
            is_done=handle_done,
            collect_result=collect_one,
            check_cache=check_gcs_cache,
            on_receipt=persist,
            max_parallel=max_parallel,
            continue_on_error=continue_on_error,
            allow_partial_merge=allow_partial_merge,
            tsamerge_step_id=tsamerge_step_id,
            poll_interval_s=0.5,
        )

    if experiment_metadata:
        results_bucket = str(experiment_metadata.get("results_bucket") or "").strip().rstrip("/")
        exp_folder = str(experiment_metadata.get("folder") or "").strip().strip("/")
        exp_yaml_path = str(experiment_metadata.get("experiment_yaml") or "").strip()
        region = str(experiment_metadata.get("region") or "US-EAST1").strip().upper()
        if results_bucket and exp_folder:
            if exp_yaml_path and Path(exp_yaml_path).is_file():
                try:
                    run_gcloud_storage(["cp", exp_yaml_path, f"{results_bucket}/{exp_folder}/EXPERIMENT.yaml"])
                except RuntimeError as exc:
                    logger.warning("Failed to upload EXPERIMENT.yaml to %s/%s/: %s", results_bucket, exp_folder, exc)
            if reindex_on_complete:
                try:
                    reindex_experiments_bucket(results_bucket, region=region)
                except RuntimeError as exc:
                    logger.warning("Failed to reindex experiments bucket %s: %s", results_bucket, exc)

    if failed:
        raise RuntimeError(f"tsarun cloud DAG finished with {len(failed)} failed/blocked step(s): {sorted(failed)}")
    return raw_receipts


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
    """Generate a thin declarative ``runplz`` DAG module backed by :func:`run_cloud_dag`.

    Worker-scoped steps (Tier-A Python, container, CWL, local Snakemake/miniwdl) are decorated
    with ``@app.function(...)`` using typed ``Retries(...)`` escalation and a tiny self-contained
    ``_run_step_shell`` helper (stdlib + ``runplz.errors`` only, so arbitrary third-party images
    do not need ``tsarun`` installed). Controller ``main()`` delegates scheduling, GCS resume,
    failure isolation, and receipt persistence to :func:`run_cloud_dag`.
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
        '"""Auto-generated thin runplz DAG manifest delegating orchestration to tsarun.runners.run_cloud_dag."""',
        "",
        "from __future__ import annotations",
        "",
        "import os",
        "import subprocess",
        "import sys",
        "import time",
        "",
        f"from runplz import {', '.join(runplz_imports)}",
        "",
        f"app = App({', '.join(app_args)})",
        f"RESUME = {bool(resume)!r}",
        "",
        "",
        "def _run_step_shell(step_id: str, script: str, *, raise_classified: bool) -> dict[str, object]:",
        "    t0 = time.monotonic()",
        "    env = dict(os.environ)",
        '    if not RESUME:',
        '        env["TSARUN_NO_RESUME"] = "1"',
        '    proc = subprocess.run(["bash", "-euo", "pipefail", "-c", script], stderr=subprocess.PIPE, text=True, env=env, check=False)',
        '    stderr_text = proc.stderr or ""',
        "    if stderr_text:",
        "        sys.stderr.write(stderr_text)",
        "        sys.stderr.flush()",
        "    tail = stderr_text[-4096:]",
        "    if proc.returncode != 0 and raise_classified:",
        '        msg = f"Step {step_id} failed with exit code {proc.returncode}"',
        "        try:",
        "            from runplz.errors import classify_failure",
        "            raise classify_failure(msg, exit_code=proc.returncode, stderr=tail)",
        "        except ImportError:",
        '            raise RuntimeError(f"{msg}: {tail[-400:]}")',
        '    return {"step_id": step_id, "returncode": proc.returncode, "duration_sec": round(time.monotonic() - t0, 3), "message": tail.strip().splitlines()[-1][:240] if (proc.returncode != 0 and tail.strip()) else ""}',
        "",
    ]

    default_worker_image = site.effective_runner_image() if site is not None else "ubuntu:22.04"
    max_retries = 2 if (site is not None and site.spot) else 1

    exp_folder = plan.experiment_folder or format_experiment_folder(plan.sample_id, plan.experiment_name)
    step_meta: dict[str, dict[str, object]] = {}
    for step in topo:
        marker_uri = (
            site.step_success_marker_uri(
                plan.sample_id,
                plan.experiment_name,
                step.step_id,
                experiment_folder=exp_folder,
            )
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
                    f"def {fn_name}() -> dict[str, object]:",
                    f"    return _run_step_shell({step.step_id!r}, {step.shell_command!r}, raise_classified=False)",
                    "",
                ]
            )
            continue

        fn_name = f"step_{step.step_id}"
        img_ref = step.container_image if (step.container_image and "/" in step.container_image) else default_worker_image
        max_mem = max(step.resources.memory_gb * 4, 64)
        max_disk = max(step.resources.disk_gb * 4, 500)
        retries_expr = (
            f"Retries(max_retries={max_retries}, memory_multiplier=2.0, max_memory={max_mem}, "
            f"disk_multiplier=2.0, max_disk={max_disk}, timeout_multiplier=1.5)"
        )
        fn_args = [
            f'image=Image.from_registry("{img_ref}")',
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
                f"@app.function({', '.join(fn_args)})",
                f"def {fn_name}() -> dict[str, object]:",
                f"    return _run_step_shell({step.step_id!r}, {step.shell_command!r}, raise_classified=True)",
                "",
            ]
        )

    fn_registry_entries = ", ".join(
        f"{s.step_id!r}: {'controller_step_' if s.execution_scope == 'controller' else 'step_'}{s.step_id}"
        for s in topo
    )
    exp_meta_payload: dict[str, str] = {}
    if site is not None and site.results_bucket:
        exp_yaml_local = str(Path(receipts_path).parent / "EXPERIMENT.yaml") if receipts_path else ""
        exp_meta_payload = {
            "folder": exp_folder,
            "sample_id": plan.sample_id,
            "experiment_name": plan.experiment_name,
            "results_bucket": site.results_bucket,
            "region": (site.region or "US-EAST1").upper(),
            "experiment_yaml": exp_yaml_local,
        }

    lines.extend(
        [
            f"STEP_ORDER = {[s.step_id for s in topo]!r}",
            f"STEP_META = {step_meta!r}",
            f"STEP_FUNCS = {{{fn_registry_entries}}}",
            f"EXPERIMENT_METADATA = {exp_meta_payload!r}",
            "",
            "",
            "@app.local_entrypoint()",
            "def main() -> None:",
            "    from tsarun.runners import run_cloud_dag",
            "    run_cloud_dag(",
            "        STEP_ORDER,",
            "        STEP_META,",
            "        STEP_FUNCS,",
            "        gather_fn=gather,",
            "        resume=RESUME,",
            f"        continue_on_error={bool(continue_on_error)!r},",
            f"        allow_partial_merge={bool(allow_partial_merge)!r},",
            f"        max_parallel={eff_max_p},",
            f"        tsamerge_step_id={plan.tsamerge_step_id!r},",
            f"        receipts_path={receipts_path!r},",
            "        experiment_metadata=EXPERIMENT_METADATA or None,",
            "    )",
            "",
        ]
    )
    return "\n".join(lines)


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

    exp_folder = plan.experiment_folder or format_experiment_folder(plan.sample_id, plan.experiment_name)
    dag_lines = [
        f"# tsarun Execution Plan — {plan.sample_id} ({plan.experiment_name})",
        "",
        f"- **Experiment Folder:** `{exp_folder}`",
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

    from . import __version__ as tsarun_ver

    exp_yaml_path, _, _ = publish_experiment_metadata(
        target_dir,
        folder=exp_folder,
        sample_id=plan.sample_id,
        experiment_name=plan.experiment_name,
        site=site,
        backend=f"runplz:{runplz_target}" if runplz_target else "script",
        command="tsarun plan",
        tsarun_version=tsarun_ver,
        upload=False,
        reindex=False,
    )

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
        experiment_folder=exp_folder,
        experiment_yaml=str(exp_yaml_path),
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


def finalize_execution_summary(
    *,
    backend: str,
    plan: ExecutionPlan,
    schedule: ComputeSchedule,
    bundle: ExecutionSummary,
    monitor: RunMonitor,
    target_dir: Path,
    receipts: Sequence[StepReceipt],
    elapsed_s: float,
    preflight: PreflightReport | None = None,
    partial_merge_note: str = "",
    site: SiteConfig | None = None,
    publish_gcs_metadata: bool = True,
) -> ExecutionSummary:
    """Finish monitoring, write JSON/Markdown/HTML reports, ``execution_state.json``, and ``EXPERIMENT.yaml``."""
    monitor.finish_run()
    ordered = tuple(receipts)
    report: RunReport = build_run_report(
        plan=plan,
        schedule=schedule,
        backend=backend,
        step_receipts=[r.to_dict() for r in ordered],
        elapsed_s=elapsed_s,
        preflight=preflight,
        partial_merge_note=partial_merge_note,
    )
    rep_json, rep_md, rep_html = write_run_report(report, target_dir)
    exp_folder = (
        plan.experiment_folder
        or bundle.experiment_folder
        or format_experiment_folder(plan.sample_id, plan.experiment_name)
    )
    summary = replace(
        bundle,
        backend=backend,
        preflight_json=str(target_dir / "preflight.json") if preflight is not None else bundle.preflight_json,
        dashboard_html=str(monitor.dashboard_path),
        status_json=str(monitor.status_path),
        report_md=str(rep_md),
        report_json=str(rep_json),
        report_html=str(rep_html),
        experiment_folder=exp_folder,
        receipts=ordered,
    )
    (target_dir / "execution_state.json").write_text(
        json.dumps(summary.to_dict(), indent=2) + "\n", encoding="utf-8"
    )

    from . import __version__ as tsarun_ver

    n_ok = sum(1 for r in ordered if r.status in {"succeeded", "skipped_existing", "cached"})
    note = (
        f"{plan.sample_id} {plan.experiment_name} via tsarun {tsarun_ver} "
        f"(backend={backend}, {n_ok}/{len(ordered)} steps succeeded)"
    )
    if partial_merge_note:
        note = f"{note}; {partial_merge_note}"
    should_upload = bool(publish_gcs_metadata and site is not None and site.results_bucket)
    try:
        exp_yaml_path, _, _ = publish_experiment_metadata(
            target_dir,
            folder=exp_folder,
            sample_id=plan.sample_id,
            experiment_name=plan.experiment_name,
            site=site,
            backend=backend,
            command=f"tsarun run --backend {backend}",
            note=note,
            tsarun_version=tsarun_ver,
            upload=should_upload,
            reindex=should_upload,
        )
    except RuntimeError as exc:
        logger.warning("Failed to publish/reindex GCS experiment metadata for %s: %s", exp_folder, exc)
        exp_yaml_path = target_dir / "EXPERIMENT.yaml"

    summary = replace(summary, experiment_yaml=str(exp_yaml_path))
    (target_dir / "execution_state.json").write_text(
        json.dumps(summary.to_dict(), indent=2) + "\n", encoding="utf-8"
    )
    return summary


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
    """Execute planned DAG locally via :func:`run_dag_steps`, with live monitoring and QC report."""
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
        (target_dir / "preflight.json").write_text(json.dumps(pf.to_dict(), indent=2) + "\n", encoding="utf-8")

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
    partial_merge_note = ""

    def prepare_partial_merge(sid: str, failed_deps: list[str], succeeded_steps: set[str]) -> tuple[bool, str]:
        nonlocal partial_merge_note
        valid_runs = [
            r
            for r in plan.tsa_runs
            if (r.precomputed and Path(r.file).exists())
            or (r.step_id in succeeded_steps and Path(r.file).exists())
        ]
        if not valid_runs:
            return False, f"Upstream dependencies failed ({', '.join(failed_deps)}); 0 valid runs for partial merge"
        excluded_runs = [r.run_id for r in plan.tsa_runs if r not in valid_runs]
        allowed_ids = {r.run_id for r in valid_runs}
        Path(bundle.runs_json).write_text(
            json.dumps(plan.to_tsamerge_manifest(relative_to=target_dir, allowed_run_ids=allowed_ids), indent=2)
            + "\n",
            encoding="utf-8",
        )
        Path(bundle.runs_tsv).write_text(
            plan.to_tsamerge_tsv(relative_to=target_dir, allowed_run_ids=allowed_ids),
            encoding="utf-8",
        )
        (target_dir / "partial_merge_audit.json").write_text(
            json.dumps(
                {
                    "included_runs": sorted(allowed_ids),
                    "excluded_failed_runs": excluded_runs,
                    "failed_upstream_steps": failed_deps,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        partial_merge_note = (
            f"Merged {len(valid_runs)}/{len(plan.tsa_runs)} materialized runs; "
            f"excluded {len(excluded_runs)} failed run(s): {', '.join(excluded_runs)}"
        )
        return True, ""

    def check_local_cache(sid: str, upstream_reran: bool) -> tuple[bool, str, str]:
        if not resume or upstream_reran:
            return False, "", ""
        can_reuse, reason = _can_reuse_cached_step(by_id[sid], logs_dir)
        return (True, "skipped_existing", reason) if can_reuse else (False, "", "")

    def notify_monitor(rec: StepReceipt) -> None:
        if rec.status == "skipped_existing":
            monitor.update_step(rec.step_id, "cached", returncode=0, duration_s=0.0, message=rec.message)
        elif rec.status == "blocked":
            monitor.update_step(rec.step_id, "blocked", returncode=-1, message=rec.message)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, max_parallel)) as pool:
        receipts_by_id, _, _ = run_dag_steps(
            [s.step_id for s in topo],
            {s.step_id: s.depends_on for s in topo},
            submit_step=lambda sid: pool.submit(_run_single_step, by_id[sid], logs_dir=logs_dir, monitor=monitor),
            is_done=lambda fut: bool(fut.done()),
            collect_result=lambda _sid, fut, _elapsed: fut.result(),
            check_cache=check_local_cache,
            on_partial_merge=prepare_partial_merge,
            on_receipt=notify_monitor,
            command_for=lambda sid: by_id[sid].shell_command,
            max_parallel=max_parallel,
            continue_on_error=continue_on_error,
            allow_partial_merge=allow_partial_merge,
            tsamerge_step_id=plan.tsamerge_step_id,
        )

    return finalize_execution_summary(
        backend="local",
        plan=plan,
        schedule=schedule,
        bundle=bundle,
        monitor=monitor,
        target_dir=target_dir,
        receipts=[receipts_by_id[s.step_id] for s in topo if s.step_id in receipts_by_id],
        elapsed_s=time.monotonic() - t_run_start,
        preflight=pf,
        partial_merge_note=partial_merge_note,
        site=site,
    )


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
        return replace(bundle, backend=f"runplz:{eff_target}", receipts=(receipt,))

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

    return finalize_execution_summary(
        backend=f"runplz:{eff_target}",
        plan=plan,
        schedule=schedule,
        bundle=bundle,
        monitor=monitor,
        target_dir=target_dir,
        receipts=step_receipts,
        elapsed_s=elapsed,
        preflight=pf,
        site=site,
    )
