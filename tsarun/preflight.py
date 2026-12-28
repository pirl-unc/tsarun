"""Environment readiness (``tsarun doctor``) and preflight input integrity QC (``tsarun preflight``).

Modeled after ``magnetar doctor`` and ``magnetar preflight``:
- Probes required binaries per planned DAG step (with non-hanging timeouts on ``docker info``).
- Inspects installed Python package versions (``topiary``, ``isovar``, ``varcode``, ``oncoref``,
  ``vaxrank``, ``tsamerge``, ``mhcflurry``, ``runplz``).
- Audits every declared local input file for existence, non-zero byte size, gzip/BGZF EOF block
  completeness (catches truncated BAMs/bgzipped VCFs before wasting compute), and BAM/CRAM indexes.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .planner import ExecutionPlan, validate_plan_provenance
from .schema import PatientCase
from .site import SiteConfig

_BGZF_EOF_BLOCK = bytes.fromhex(
    "1f8b08040000000000ff0600424302001b0003000000000000000000"
)
_GZIP_MAGIC = b"\x1f\x8b"
_CRAM_MAGIC = b"CRAM"

_CORE_PYTHON_PACKAGES: tuple[str, ...] = (
    "tsamerge",
    "topiary",
    "isovar",
    "varcode",
    "oncoref",
    "vaxrank",
    "mhcflurry",
    "mhctools",
    "orfdata",
    "runplz",
)

_CORE_BINARIES: tuple[str, ...] = (
    "topiary",
    "isovar",
    "vaxrank",
    "tsamerge",
    "samtools",
    "bcftools",
    "nextflow",
    "snakemake",
    "docker",
    "singularity",
    "apptainer",
    "miniwdl",
    "cromwell",
    "cwltool",
    "toil-cwl-runner",
    "raft.py",
    "raft",
    "nexus",
    "exacto",
    "fragpipe",
    "magnetar",
    "openvax",
    "runplz",
    "gcloud",
    "gsutil",
)


@dataclass(frozen=True)
class CheckItem:
    """Single preflight or environment probe result."""

    name: str
    kind: str  # binary, docker_daemon, python_pkg, input_file, index_file
    status: str  # ok, warning, blocker
    detail: str
    path: str = ""
    size_bytes: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PreflightReport:
    """Structured output of ``tsarun doctor`` or ``tsarun preflight``."""

    python_version: str
    backend: str
    ready: bool
    checks: tuple[CheckItem, ...] = field(default_factory=tuple)
    python_packages: tuple[CheckItem, ...] = field(default_factory=tuple)
    warnings: tuple[str, ...] = field(default_factory=tuple)
    blockers: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "tsarun.preflight_report.v1",
            "python_version": self.python_version,
            "backend": self.backend,
            "ready": self.ready,
            "blocker_count": len(self.blockers),
            "warning_count": len(self.warnings),
            "checks": [c.to_dict() for c in self.checks],
            "python_packages": [p.to_dict() for p in self.python_packages],
            "warnings": list(self.warnings),
            "blockers": list(self.blockers),
        }


def _is_remote_uri(path: str) -> bool:
    return "://" in path and path.split("://", 1)[0].lower() in {"gs", "s3", "r2", "http", "https", "ftp"}


def _probe_docker_daemon(timeout_s: float = 3.0) -> CheckItem:
    docker_bin = shutil.which("docker")
    if not docker_bin:
        return CheckItem(name="docker_daemon", kind="docker_daemon", status="warning", detail="docker CLI not on PATH")
    try:
        proc = subprocess.run(
            [docker_bin, "info", "--format", "{{.ServerVersion}}"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return CheckItem(
            name="docker_daemon",
            kind="docker_daemon",
            status="warning",
            detail=f"docker info timed out after {timeout_s:.0f}s (daemon likely stopped)",
            path=docker_bin,
        )
    except OSError as exc:
        return CheckItem(name="docker_daemon", kind="docker_daemon", status="warning", detail=str(exc), path=docker_bin)
    if proc.returncode == 0 and proc.stdout.strip():
        return CheckItem(
            name="docker_daemon",
            kind="docker_daemon",
            status="ok",
            detail=f"Docker daemon running (server {proc.stdout.strip()})",
            path=docker_bin,
        )
    err = (proc.stderr or proc.stdout or "daemon unreachable").strip().splitlines()[0]
    return CheckItem(name="docker_daemon", kind="docker_daemon", status="warning", detail=err, path=docker_bin)


def _probe_python_packages() -> tuple[CheckItem, ...]:
    items: list[CheckItem] = []
    for pkg in _CORE_PYTHON_PACKAGES:
        try:
            ver = importlib.metadata.version(pkg)
            items.append(CheckItem(name=pkg, kind="python_pkg", status="ok", detail=f"installed ({ver})"))
        except importlib.metadata.PackageNotFoundError:
            items.append(CheckItem(name=pkg, kind="python_pkg", status="warning", detail="not installed"))
    return tuple(items)


def check_local_input_file(label: str, path_str: str) -> list[CheckItem]:
    """Audit a local input path for existence, non-empty size, BGZF/CRAM magic, and BAM/CRAM index."""
    if _is_remote_uri(path_str):
        return [CheckItem(name=label, kind="input_file", status="ok", detail="remote URI (validated at staging)", path=path_str)]

    p = Path(path_str)
    try:
        exists = p.exists()
    except OSError as exc:
        return [CheckItem(name=label, kind="input_file", status="blocker", detail=f"Inaccessible: {exc}", path=path_str)]
    if not exists:
        return [CheckItem(name=label, kind="input_file", status="blocker", detail="File or directory does not exist", path=path_str)]

    if p.is_dir():
        n_entries = sum(1 for _ in p.iterdir())
        if n_entries == 0:
            return [CheckItem(name=label, kind="input_file", status="warning", detail="Directory exists but is empty", path=path_str)]
        return [CheckItem(name=label, kind="input_file", status="ok", detail=f"Directory exists ({n_entries} entries)", path=path_str)]

    size = p.stat().st_size
    if size == 0:
        return [CheckItem(name=label, kind="input_file", status="blocker", detail="File exists but is 0 bytes", path=path_str, size_bytes=0)]

    items: list[CheckItem] = []
    suffix = p.suffix.lower()
    detail = f"OK ({size:,} bytes)"
    status = "ok"

    try:
        with p.open("rb") as fh:
            head = fh.read(16)
            if suffix in {".bam", ".gz"} and head[:2] == _GZIP_MAGIC:
                if size >= 28:
                    fh.seek(-28, os.SEEK_END)
                    tail = fh.read(28)
                    # Only BAM files strictly mandate BGZF EOF; .vcf.gz may be regular gzip or BGZF
                    if suffix == ".bam" and tail != _BGZF_EOF_BLOCK:
                        status = "warning"
                        detail = f"BAM missing standard 28-byte BGZF EOF block ({size:,} bytes; possible truncation)"
                    elif tail == _BGZF_EOF_BLOCK:
                        detail = f"OK BGZF verified ({size:,} bytes)"
            elif suffix == ".cram" and head[:4] != _CRAM_MAGIC:
                status = "blocker"
                detail = f"CRAM magic header invalid ({head[:4]!r})"
    except OSError as exc:
        return [CheckItem(name=label, kind="input_file", status="blocker", detail=f"Unreadable: {exc}", path=path_str, size_bytes=size)]

    items.append(CheckItem(name=label, kind="input_file", status=status, detail=detail, path=path_str, size_bytes=size))

    # Index check for BAM / CRAM
    if suffix == ".bam":
        has_idx = Path(f"{path_str}.bai").exists() or p.with_suffix(".bai").exists()
        if not has_idx:
            items.append(
                CheckItem(
                    name=f"{label}.bai",
                    kind="index_file",
                    status="warning",
                    detail="Missing .bai index alongside BAM (Isovar/Topiary indexed queries require .bai)",
                    path=f"{path_str}.bai",
                )
            )
    elif suffix == ".cram":
        has_idx = Path(f"{path_str}.crai").exists() or p.with_suffix(".crai").exists()
        if not has_idx:
            items.append(
                CheckItem(
                    name=f"{label}.crai",
                    kind="index_file",
                    status="warning",
                    detail="Missing .crai index alongside CRAM",
                    path=f"{path_str}.crai",
                )
            )
    return items


def run_doctor(binaries: Sequence[str] | None = None) -> PreflightReport:
    """Inspect local environment readiness across core bioinformatics/orchestration tools."""
    target_bins = tuple(binaries) if binaries is not None else _CORE_BINARIES
    checks: list[CheckItem] = []
    warnings: list[str] = []

    for b in target_bins:
        resolved = shutil.which(b)
        if resolved:
            checks.append(CheckItem(name=b, kind="binary", status="ok", detail="found on PATH", path=resolved))
        else:
            checks.append(CheckItem(name=b, kind="binary", status="warning", detail="not found on PATH"))
            warnings.append(f"Binary {b!r} not found on PATH")

    if "docker" in target_bins:
        dk = _probe_docker_daemon()
        checks.append(dk)
        if dk.status != "ok":
            warnings.append(f"Docker daemon: {dk.detail}")

    py_pkgs = _probe_python_packages()
    try:
        free_gb = shutil.disk_usage(Path.cwd()).free / (1024**3)
        status = "ok" if free_gb >= 5.0 else "warning"
        checks.append(CheckItem(name="disk_free", kind="disk", status=status, detail=f"{free_gb:.1f} GiB free on {Path.cwd()}"))
        if status != "ok":
            warnings.append(f"Low free disk space ({free_gb:.1f} GiB free)")
    except OSError:
        pass
    return PreflightReport(
        python_version=sys.version.split()[0],
        backend="doctor",
        ready=True,
        checks=tuple(checks),
        python_packages=py_pkgs,
        warnings=tuple(warnings),
        blockers=(),
    )


def check_gcp_credentials_project(
    site: SiteConfig,
    *,
    backend: str = "script",
    env: Mapping[str, str] | None = None,
) -> CheckItem | None:
    """Verify ``GOOGLE_APPLICATION_CREDENTIALS`` does not target a different GCP project.

    A stale service-account JSON exported in ``GOOGLE_APPLICATION_CREDENTIALS`` overrides
    active ``gcloud`` Application Default Credentials and causes Nextflow ``google-batch``
    or Cromwell ``GCPBATCH`` runs to fail with a project-mismatch error.

    Parameters
    ----------
    site : SiteConfig
        Active site configuration.
    backend : str, optional
        Execution backend (``"script"``, ``"local"``, ``"runplz"``). A project mismatch is
        a blocker on ``"local"`` and a warning on non-executing or remote backends.
    env : Mapping[str, str] or None, optional
        Environment mapping to inspect (defaults to ``os.environ``).

    Returns
    -------
    CheckItem or None
        Structured preflight check result, or ``None`` when ``site`` is not GCP or
        ``GOOGLE_APPLICATION_CREDENTIALS`` is unset.
    """
    if site.provider != "gcp":
        return None
    env_map = env if env is not None else os.environ
    cred_path_str = str(env_map.get("GOOGLE_APPLICATION_CREDENTIALS") or "").strip()
    if not cred_path_str:
        return None
    cred_path = Path(cred_path_str)
    if not cred_path.is_file():
        return CheckItem(
            name="gcp_credentials",
            kind="credentials",
            status="warning",
            detail=(
                f"GOOGLE_APPLICATION_CREDENTIALS points to missing file {cred_path_str!r}; "
                "unset it to fall back to active gcloud ADC"
            ),
            path=cred_path_str,
        )
    try:
        payload = json.loads(cred_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return CheckItem(
            name="gcp_credentials",
            kind="credentials",
            status="warning",
            detail=f"GOOGLE_APPLICATION_CREDENTIALS is unreadable or invalid JSON ({exc})",
            path=cred_path_str,
        )
    cred_project = str(
        payload.get("project_id") or payload.get("quota_project_id") or ""
    ).strip() if isinstance(payload, dict) else ""
    if cred_project and cred_project != site.project:
        sev = "blocker" if backend == "local" else "warning"
        return CheckItem(
            name="gcp_credentials",
            kind="credentials",
            status=sev,
            detail=(
                f"GOOGLE_APPLICATION_CREDENTIALS targets project {cred_project!r}, "
                f"which differs from site.project {site.project!r}; "
                "unset GOOGLE_APPLICATION_CREDENTIALS to use active gcloud ADC"
            ),
            path=cred_path_str,
        )
    return CheckItem(
        name="gcp_credentials",
        kind="credentials",
        status="ok",
        detail=f"GOOGLE_APPLICATION_CREDENTIALS compatible with project {site.project!r}",
        path=cred_path_str,
    )


def run_preflight(
    plan: ExecutionPlan,
    case: PatientCase,
    *,
    backend: str = "local",
    site: SiteConfig | None = None,
) -> PreflightReport:
    """Validate binaries, site cloud prerequisites, and input files required by :class:`ExecutionPlan`."""
    checks: list[CheckItem] = []
    warnings: list[str] = []
    blockers: list[str] = []

    if site is not None:
        checks.append(
            CheckItem(
                name="site_profile",
                kind="site",
                status="ok",
                detail=(
                    f"{site.name} (provider={site.provider}, nextflow={site.effective_nextflow_executor()}, "
                    f"wdl={site.effective_wdl_executor()}, runplz={site.effective_runplz_target()})"
                ),
            )
        )
        if site.provider == "gcp":
            gcloud_bin = shutil.which("gcloud")
            gsutil_bin = shutil.which("gsutil")
            if gcloud_bin or gsutil_bin:
                checks.append(
                    CheckItem(
                        name="gcs_cli",
                        kind="binary",
                        status="ok",
                        detail="GCS staging CLI available",
                        path=gcloud_bin or gsutil_bin or "",
                    )
                )
            else:
                sev_gcs = "blocker" if backend == "local" else "warning"
                msg_gcs = "GCP site requires 'gcloud' or 'gsutil' on PATH for GCS artifact staging"
                checks.append(CheckItem(name="gcs_cli", kind="binary", status=sev_gcs, detail=msg_gcs))
                if sev_gcs == "blocker":
                    blockers.append(msg_gcs)
                else:
                    warnings.append(msg_gcs)
            if not site.results_bucket:
                msg_rb = "GCP site has no results_bucket configured; cross-stage GCS output publication is disabled"
                checks.append(CheckItem(name="results_bucket", kind="site", status="warning", detail=msg_rb))
                warnings.append(msg_rb)
            cred_check = check_gcp_credentials_project(site, backend=backend)
            if cred_check is not None:
                checks.append(cred_check)
                if cred_check.status == "blocker":
                    blockers.append(cred_check.detail)
                elif cred_check.status == "warning":
                    warnings.append(cred_check.detail)

    # 1. Required executables across planned steps (distinguishing controller vs worker steps on runplz)
    req_bins_all: dict[str, list[str]] = {}
    req_bins_ctrl: dict[str, list[str]] = {}
    req_bins_worker: dict[str, list[str]] = {}
    for step in plan.topological_steps():
        for b in step.required_binaries:
            req_bins_all.setdefault(b, []).append(step.step_id)
            if step.execution_scope == "controller":
                req_bins_ctrl.setdefault(b, []).append(step.step_id)
            else:
                req_bins_worker.setdefault(b, []).append(step.step_id)

    for b, step_ids in sorted(req_bins_all.items()):
        resolved = shutil.which(b)
        if resolved:
            checks.append(
                CheckItem(
                    name=b,
                    kind="binary",
                    status="ok",
                    detail=f"found (used by {len(step_ids)} step(s))",
                    path=resolved,
                )
            )
        elif backend == "runplz" and b not in req_bins_ctrl and b in req_bins_worker:
            checks.append(
                CheckItem(
                    name=b,
                    kind="binary",
                    status="ok",
                    detail=f"delegated to remote worker container ({len(req_bins_worker[b])} worker step(s))",
                )
            )
        else:
            sev = "blocker" if backend == "local" else "warning"
            scope_hint = "controller step(s)" if (backend == "runplz" and b in req_bins_ctrl) else "step(s)"
            msg = f"Missing binary {b!r} required by {scope_hint}: {', '.join(step_ids[:4])}"
            checks.append(CheckItem(name=b, kind="binary", status=sev, detail=msg))
            if sev == "blocker":
                blockers.append(msg)
            else:
                warnings.append(msg)

    if backend == "runplz":
        rp = shutil.which("runplz")
        if rp:
            checks.append(CheckItem(name="runplz", kind="binary", status="ok", detail="found on PATH", path=rp))
        else:
            msg_rp = "Missing 'runplz' CLI required to dispatch runplz_app.py"
            checks.append(CheckItem(name="runplz", kind="binary", status="warning", detail=msg_rp))
            warnings.append(msg_rp)

    if "docker" in req_bins_all:
        dk = _probe_docker_daemon()
        if backend == "local" and dk.status != "ok":
            dk = CheckItem(name=dk.name, kind=dk.kind, status="blocker", detail=dk.detail, path=dk.path)
            blockers.append(f"Docker required locally but unavailable: {dk.detail}")
        elif dk.status != "ok" and (backend != "runplz" or "docker" in req_bins_ctrl):
            warnings.append(f"Docker daemon: {dk.detail}")
        checks.append(dk)

    # 2. Check every declared local input file actually referenced by steps or precomputed TSA runs
    #    (skip outputs generated dynamically by upstream steps inside plan.out_dir)
    produced_paths: set[str] = set()
    for step in plan.steps:
        produced_paths.update(step.outputs.values())
        for rel in step.generated_files:
            produced_paths.add(str(Path(plan.out_dir) / rel))
    produced_paths.add(str(Path(plan.out_dir) / f"{plan.sample_id}_tsamerge_runs.json"))

    seen_paths: set[str] = set()
    files_to_check: list[tuple[str, str]] = []
    for step in plan.topological_steps():
        for k, v in step.input_files.items():
            if v and v not in produced_paths and v not in seen_paths:
                seen_paths.add(v)
                files_to_check.append((f"{step.step_id}:{k}", v))
    for run in plan.tsa_runs:
        if run.precomputed and run.file not in seen_paths:
            seen_paths.add(run.file)
            files_to_check.append((f"precomputed:{run.run_id}", run.file))
        if run.precomputed and run.metadata_file and run.metadata_file not in seen_paths:
            seen_paths.add(run.metadata_file)
            files_to_check.append((f"precomputed:{run.run_id}:metadata", run.metadata_file))
    if case.germline_cache_fasta and case.germline_cache_fasta not in seen_paths:
        seen_paths.add(case.germline_cache_fasta)
        files_to_check.append(("case:germline_cache_fasta", case.germline_cache_fasta))

    for label, fpath in files_to_check:
        for item in check_local_input_file(label, fpath):
            checks.append(item)
            if item.status == "blocker":
                blockers.append(f"{item.name}: {item.detail} ({item.path})")
            elif item.status == "warning":
                warnings.append(f"{item.name}: {item.detail} ({item.path})")

    py_pkgs = _probe_python_packages()

    # Verify installed tsamerge supports canonical predictor columns (>= 0.6.17) when a tsamerge step is planned
    if plan.tsamerge_step_id and backend == "local":
        try:
            ver_s = importlib.metadata.version("tsamerge")
            parts = tuple(int(tok) for tok in ver_s.split(".")[:3] if tok.isdigit())
            if parts < (0, 6, 17):
                msg = f"Installed tsamerge=={ver_s} lacks canonical score columns (requires >= 0.6.17)"
                checks.append(CheckItem(name="tsamerge_version", kind="python_pkg", status="blocker", detail=msg))
                blockers.append(msg)
        except importlib.metadata.PackageNotFoundError:
            pass

    # 3. Free disk space check on output directory filesystem
    out_probe = Path(plan.out_dir)
    while not out_probe.exists() and out_probe.parent != out_probe:
        out_probe = out_probe.parent
    try:
        usage = shutil.disk_usage(out_probe)
        free_gb = usage.free / (1024**3)
        if free_gb < 0.5:
            msg = f"Critically low free disk space on {out_probe}: {free_gb:.2f} GiB free"
            checks.append(CheckItem(name="disk_free", kind="disk", status="blocker", detail=msg, path=str(out_probe)))
            blockers.append(msg)
        elif free_gb < 5.0:
            msg = f"Low free disk space on {out_probe}: {free_gb:.2f} GiB free (avoid large BAM copies/merges locally)"
            checks.append(CheckItem(name="disk_free", kind="disk", status="warning", detail=msg, path=str(out_probe)))
            warnings.append(msg)
        else:
            checks.append(
                CheckItem(
                    name="disk_free",
                    kind="disk",
                    status="ok",
                    detail=f"{free_gb:.1f} GiB free on {out_probe}",
                    path=str(out_probe),
                )
            )
    except OSError:
        pass

    # 4. Formal plan provenance & DAG invariant audit
    prov_issues = validate_plan_provenance(plan, case)
    if prov_issues:
        for issue in prov_issues:
            checks.append(CheckItem(name="provenance_invariant", kind="provenance", status="blocker", detail=issue))
            blockers.append(f"Provenance invariant failed: {issue}")
    else:
        checks.append(
            CheckItem(
                name="provenance_invariant",
                kind="provenance",
                status="ok",
                detail=f"All {len(plan.tsa_runs)} planned run(s) passed DAG & provenance sanity checks",
            )
        )

    return PreflightReport(
        python_version=sys.version.split()[0],
        backend=backend,
        ready=len(blockers) == 0,
        checks=tuple(checks),
        python_packages=py_pkgs,
        warnings=tuple(warnings),
        blockers=tuple(blockers),
    )
