"""End-of-run comprehensive report with deep failure forensics and materialized artifact QC.

Produces:
- ``run_report.json`` (structured forensic & QC telemetry)
- ``RUN_REPORT.md`` (complete Markdown engineering report)
- ``RUN_REPORT.html`` (clean standalone HTML summary)

For every failed or blocked step, automatically diagnoses root cause (OOM/SIGKILL, missing binary,
container daemon error, missing/truncated input, CLI usage mismatch, Python traceback, Nextflow/Snakemake
process error, timeout, permission error), audits upstream inputs at failure time, computes downstream
DAG & ``tsamerge`` blast radius, and provides concrete remediation steps.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from typing import Any

from .planner import ExecutionPlan, PlannedStep
from .preflight import PreflightReport, check_local_input_file
from .schedule import ComputeSchedule

_TRACEBACK_EXC_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception|Exit|Interrupt)):(.*)$")
_NF_PROC_RE = re.compile(r"Error executing process\s*>\s*'([^']+)'")
_SMK_RULE_RE = re.compile(r"Error in rule\s+([A-Za-z0-9_.-]+):")


@dataclass(frozen=True)
class ArtifactQC:
    """Materialized output artifact integrity and record-count QC."""

    owner: str  # step_id or precomputed:run_id
    artifact_key: str
    path: str
    exists: bool
    is_dir: bool = False
    size_bytes: int = 0
    non_empty: bool = False
    record_count: int | None = None
    record_unit: str = ""
    sha256: str = ""
    status: str = "ok"  # ok, warning, missing
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FailureDiagnosis:
    """Deep forensic analysis for one failed or blocked DAG step."""

    step_id: str
    pipeline_id: str
    stage: str
    status: str  # failed, blocked
    returncode: int
    signal_name: str
    category: str  # OOM_KILLED, MISSING_BINARY, CONTAINER_RUNTIME_ERROR, MISSING_INPUT_FILE, CLI_USAGE_ERROR, PYTHON_EXCEPTION, WORKFLOW_ENGINE_FAILURE, PERMISSION_ERROR, TIMEOUT, UPSTREAM_BLOCKED, UNKNOWN_NONZERO_EXIT
    summary: str
    command: str
    stdout_log: str
    stderr_log: str
    error_excerpt: tuple[str, ...] = ()
    input_qc: tuple[dict[str, Any], ...] = ()
    blocked_downstream_steps: tuple[str, ...] = ()
    affected_tsa_runs: tuple[str, ...] = ()
    remediation: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "pipeline_id": self.pipeline_id,
            "stage": self.stage,
            "status": self.status,
            "returncode": self.returncode,
            "signal_name": self.signal_name,
            "category": self.category,
            "summary": self.summary,
            "command": self.command,
            "stdout_log": self.stdout_log,
            "stderr_log": self.stderr_log,
            "error_excerpt": list(self.error_excerpt),
            "input_qc": list(self.input_qc),
            "blocked_downstream_steps": list(self.blocked_downstream_steps),
            "affected_tsa_runs": list(self.affected_tsa_runs),
            "remediation": list(self.remediation),
        }


@dataclass(frozen=True)
class RunReport:
    """Complete post-execution audit report."""

    sample_id: str
    experiment_name: str
    backend: str
    overall_status: str
    generated_at: str
    elapsed_s: float
    scheduled_wall_clock_s: float
    actual_usd: float
    estimated_usd: float
    budget_usd: float | None
    step_counts: dict[str, int]
    step_results: tuple[dict[str, Any], ...]
    failures: tuple[FailureDiagnosis, ...]
    artifact_qc: tuple[ArtifactQC, ...]
    skipped_combinations: tuple[dict[str, Any], ...]
    preflight: dict[str, Any] | None = None
    partial_merge_note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "tsarun.run_report.v1",
            "sample_id": self.sample_id,
            "experiment_name": self.experiment_name,
            "backend": self.backend,
            "overall_status": self.overall_status,
            "generated_at": self.generated_at,
            "elapsed_s": self.elapsed_s,
            "scheduled_wall_clock_s": self.scheduled_wall_clock_s,
            "actual_usd": self.actual_usd,
            "estimated_usd": self.estimated_usd,
            "budget_usd": self.budget_usd,
            "step_counts": dict(self.step_counts),
            "step_results": list(self.step_results),
            "failures": [f.to_dict() for f in self.failures],
            "artifact_qc": [a.to_dict() for a in self.artifact_qc],
            "skipped_combinations": list(self.skipped_combinations),
            "preflight": self.preflight,
            "partial_merge_note": self.partial_merge_note,
        }


def _sha256_file(path: Path, *, max_bytes: int = 100 * 1024 * 1024) -> str:
    size = path.stat().st_size
    if size > max_bytes:
        return f"skipped_large_file({size:,}B)"
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _count_records(path: Path) -> tuple[int | None, str]:
    suffix = path.suffix.lower()
    if suffix in {".fa", ".fasta", ".faa"}:
        n = sum(1 for line in path.open("r", encoding="utf-8", errors="replace") if line.startswith(">"))
        return n, "sequences"
    if suffix in {".tsv", ".csv", ".txt"}:
        n = 0
        header_seen = False
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if not line.strip() or line.startswith("#"):
                    continue
                if not header_seen:
                    header_seen = True
                    continue
                n += 1
        return n, "rows"
    if suffix == ".vcf":
        n = sum(1 for line in path.open("r", encoding="utf-8", errors="replace") if line.strip() and not line.startswith("#"))
        return n, "variants"
    return None, ""


def audit_artifact(owner: str, key: str, path_str: str) -> ArtifactQC:
    """Inspect a materialized file/directory for existence, size, record count, and SHA-256."""
    p = Path(path_str)
    if not p.exists():
        return ArtifactQC(
            owner=owner,
            artifact_key=key,
            path=path_str,
            exists=False,
            status="missing",
            note="Expected output not materialized",
        )
    if p.is_dir():
        entries = list(p.iterdir())
        return ArtifactQC(
            owner=owner,
            artifact_key=key,
            path=path_str,
            exists=True,
            is_dir=True,
            non_empty=len(entries) > 0,
            record_count=len(entries),
            record_unit="files",
            status="ok" if entries else "warning",
            note="" if entries else "Directory exists but is empty",
        )
    size = p.stat().st_size
    if size == 0:
        return ArtifactQC(
            owner=owner,
            artifact_key=key,
            path=path_str,
            exists=True,
            size_bytes=0,
            non_empty=False,
            sha256=_sha256_file(p),
            status="warning",
            note="File exists but is 0 bytes (empty output)",
        )
    rec_count, rec_unit = _count_records(p)
    sha = _sha256_file(p)
    status = "ok"
    note = ""
    if rec_count == 0 and rec_unit in {"rows", "sequences", "variants"}:
        status = "warning"
        note = f"Header-only / 0 {rec_unit}"
    return ArtifactQC(
        owner=owner,
        artifact_key=key,
        path=path_str,
        exists=True,
        size_bytes=size,
        non_empty=True,
        record_count=rec_count,
        record_unit=rec_unit,
        sha256=sha,
        status=status,
        note=note,
    )


_TIME_L_MARKERS: tuple[str, ...] = (
    "maximum resident set size",
    "average shared memory size",
    "average unshared data size",
    "average unshared stack size",
    "page reclaims",
    "page faults",
    "block input operations",
    "block output operations",
    "messages sent",
    "messages received",
    "signals received",
    "voluntary context switches",
    "involuntary context switches",
    "instructions retired",
    "cycles elapsed",
    "peak memory footprint",
)


def _strip_time_l_lines(lines: list[str]) -> list[str]:
    out: list[str] = []
    for ln in lines:
        low = ln.strip().lower()
        if not low:
            continue
        if any(m in low for m in _TIME_L_MARKERS):
            continue
        if re.match(r"^\d+(\.\d+)?\s+real\s+\d+(\.\d+)?\s+user\s+\d+(\.\d+)?\s+sys$", low):
            continue
        if re.match(r"^\d+\s+swaps$", low):
            continue
        out.append(ln)
    return out


def _extract_error_excerpt(stderr_text: str, stdout_text: str, *, max_lines: int = 20) -> tuple[str, ...]:
    err_lines = _strip_time_l_lines(stderr_text.splitlines()) if stderr_text.strip() else []
    out_lines = stdout_text.splitlines()[-40:] if stdout_text.strip() else []
    combined = err_lines + out_lines
    if not combined:
        return ()
    # Prefer Traceback block or explicit error lines
    tb_idx = [i for i, line in enumerate(combined) if "Traceback (most recent call last):" in line]
    if tb_idx:
        return tuple(combined[tb_idx[-1] : tb_idx[-1] + max_lines])
    err_idx = [
        i
        for i, line in enumerate(combined)
        if any(tok in line.lower() for tok in ("error:", "fatal", "exception", "killed", "oom", "not found", "permission denied", "no such file", "no space left"))
    ]
    if err_idx:
        start = max(0, err_idx[-1] - 4)
        return tuple(combined[start : start + max_lines])
    return tuple(combined[-max_lines:])


def diagnose_failure(
    step: PlannedStep,
    *,
    plan: ExecutionPlan,
    status: str,
    returncode: int,
    stdout_log: str,
    stderr_log: str,
    fallback_message: str = "",
) -> FailureDiagnosis:
    """Perform deep root-cause classification, input QC, and blast-radius analysis on a failed/blocked step."""
    downstream = tuple(plan.downstream_dependents(step.step_id))
    affected_step_set = {step.step_id, *downstream}
    affected_runs = tuple(r.run_id for r in plan.tsa_runs if r.step_id in affected_step_set)

    if status == "blocked":
        return FailureDiagnosis(
            step_id=step.step_id,
            pipeline_id=step.pipeline_id,
            stage=step.stage,
            status="blocked",
            returncode=returncode,
            signal_name="",
            category="UPSTREAM_BLOCKED",
            summary=fallback_message or "Blocked because an upstream DAG dependency failed",
            command=step.shell_command,
            stdout_log=stdout_log,
            stderr_log=stderr_log,
            blocked_downstream_steps=downstream,
            affected_tsa_runs=affected_runs,
            remediation=(
                "Resolve the upstream failure first, then re-run `tsarun run ... --backend local` (completed steps resume automatically).",
            ),
        )

    stderr_text = Path(stderr_log).read_text(encoding="utf-8", errors="replace") if stderr_log and Path(stderr_log).is_file() else ""
    stdout_text = Path(stdout_log).read_text(encoding="utf-8", errors="replace") if stdout_log and Path(stdout_log).is_file() else ""
    merged_text = (stderr_text + "\n" + stdout_text + "\n" + fallback_message).strip()
    low = merged_text.lower()

    # Input QC at time of failure
    input_qc_rows: list[dict[str, Any]] = []
    missing_inputs: list[str] = []
    for k, fpath in step.input_files.items():
        for chk in check_local_input_file(k, fpath):
            input_qc_rows.append(chk.to_dict())
            if chk.status == "blocker":
                missing_inputs.append(f"{k} ({fpath})")

    sig_name = ""
    if returncode > 128:
        sig_num = returncode - 128
        sig_map = {9: "SIGKILL", 11: "SIGSEGV", 15: "SIGTERM", 6: "SIGABRT"}
        sig_name = sig_map.get(sig_num, f"SIG{sig_num}")
    elif returncode < 0:
        sig_num = -returncode
        sig_map = {9: "SIGKILL", 11: "SIGSEGV", 15: "SIGTERM", 6: "SIGABRT"}
        sig_name = sig_map.get(sig_num, f"SIG{sig_num}")

    # Root-cause classification
    category = "UNKNOWN_NONZERO_EXIT"
    summary = f"Exited with code {returncode}" + (f" ({sig_name})" if sig_name else "")
    remediation: list[str] = []

    if any(k in low for k in ("no space left on device", "enospc", "disk quota exceeded")):
        category = "DISK_FULL"
        summary = "Disk space exhausted while writing step outputs"
        remediation = [
            "Free local disk space (check `df -h`) or set `-o` to a volume with sufficient space.",
            "Avoid local BAM merges when free disk is < 2x input BAM size; run large multi-modal tracks via `--backend runplz`.",
        ]
    elif returncode in {137, -9} or any(k in low for k in ("out of memory", "memoryerror", "oom-kill", "std::bad_alloc", "cannot allocate memory")):
        category = "OOM_KILLED"
        summary = f"Process terminated by OOM / SIGKILL (exit {returncode})"
        remediation = [
            "Lower `--max-parallel` to reduce concurrent host RAM pressure.",
            f"Run `{step.pipeline_id}` on a larger RAM host via `--backend runplz --target colab-highmem` or `gcp-c3-standard-16`.",
        ]
    elif returncode == 127 or "command not found" in low:
        category = "MISSING_BINARY"
        summary = f"Required executable not found on PATH (exit {returncode})"
        remediation = [
            f"Run `tsarun doctor` to inspect missing tools ({', '.join(step.required_binaries) or step.engine}).",
            "Install the missing CLI into the active virtualenv/PATH or run via `--backend runplz` with container image.",
        ]
    elif any(k in low for k in ("cannot connect to the docker daemon", "is the docker daemon running", "singularity: command not found", "failed to mount", "pulltimeout")):
        category = "CONTAINER_RUNTIME_ERROR"
        summary = "Container runtime (Docker/Singularity) is stopped, missing, or failed to pull/mount image"
        remediation = [
            "Start Docker Desktop (or ensure `singularity`/`apptainer` is available on Linux/HPC).",
            "For rootless Singularity on Linux/Colab, verify `--userns` and container bind mounts.",
        ]
    elif missing_inputs or any(k in low for k in ("filenotfounderror", "no such file or directory")):
        category = "MISSING_INPUT_FILE"
        summary = (
            f"Missing/empty required input(s): {', '.join(missing_inputs)}"
            if missing_inputs
            else "Missing input file or reference path referenced during execution"
        )
        remediation = [
            "Run `tsarun preflight --case ... --experiment ...` to pinpoint missing or 0-byte input paths.",
            "Verify Ensembl / PyEnsembl / MHCflurry local reference caches are downloaded.",
        ]
    elif any(k in low for k in ("contains prediction columns", "invalid column", "missing required column", "topiary: error:")):
        err_lines = _strip_time_l_lines(stderr_text.splitlines())
        first_err = next((ln.strip() for ln in err_lines if "error:" in ln.lower()), summary)
        category = "INPUT_SCHEMA_ERROR"
        summary = first_err[:220]
        remediation = [
            "Inspect input file columns/format expected by the downstream adapter (e.g. LENS version headers for `topiary --external-input`).",
            "Alternatively ingest the native report directly into `tsamerge` (`format: lens_report`) without routing through Topiary.",
        ]
    elif returncode == 2 or "unrecognized arguments" in low or "usage:" in low and "error:" in low:
        category = "CLI_USAGE_ERROR"
        summary = f"CLI argument or flag mismatch in `{step.pipeline_id}` (exit {returncode})"
        remediation = [
            f"Run `{step.command[0]} --help` to verify installed tool version flags against `tsarun/builders.py`.",
        ]
    elif "permission denied" in low or returncode == 126:
        category = "PERMISSION_ERROR"
        summary = "Filesystem or executable permission denied"
        remediation = ["Verify read/write permissions on input files, output directory, and executable bits (`chmod +x`)."]
    elif _NF_PROC_RE.search(merged_text) or _SMK_RULE_RE.search(merged_text):
        m_nf = _NF_PROC_RE.search(merged_text)
        m_smk = _SMK_RULE_RE.search(merged_text)
        failing_unit = m_nf.group(1) if m_nf else (m_smk.group(1) if m_smk else step.pipeline_id)
        category = "WORKFLOW_ENGINE_FAILURE"
        summary = f"Workflow engine ({step.engine}) failed inside process/rule `{failing_unit}`"
        remediation = [
            f"Inspect `{stderr_log}` and Nextflow/Snakemake workdir `.command.err` for `{failing_unit}`.",
            "Re-run with `-resume` / `--rerun-incomplete` after fixing the failing rule.",
        ]
    else:
        # Check for Python exception line
        exc_match = None
        for line in reversed(merged_text.splitlines()):
            m = _TRACEBACK_EXC_RE.match(line.strip())
            if m:
                exc_match = f"{m.group(1)}:{m.group(2).strip()}"
                break
        if exc_match:
            category = "PYTHON_EXCEPTION"
            summary = f"Python exception: {exc_match[:180]}"
            remediation = [
                f"Inspect full traceback in `{stderr_log}`.",
                "Verify reference data (e.g. `pyensembl install --release 115 --species human`) and input schema compatibility.",
            ]
        else:
            remediation = [f"Inspect `{stderr_log}` and `{stdout_log}` for complete diagnostic output."]

    excerpt = _extract_error_excerpt(stderr_text, stdout_text)
    return FailureDiagnosis(
        step_id=step.step_id,
        pipeline_id=step.pipeline_id,
        stage=step.stage,
        status="failed",
        returncode=returncode,
        signal_name=sig_name,
        category=category,
        summary=summary,
        command=step.shell_command,
        stdout_log=stdout_log,
        stderr_log=stderr_log,
        error_excerpt=excerpt,
        input_qc=tuple(input_qc_rows),
        blocked_downstream_steps=downstream,
        affected_tsa_runs=affected_runs,
        remediation=tuple(remediation),
    )


def build_run_report(
    *,
    plan: ExecutionPlan,
    schedule: ComputeSchedule,
    backend: str,
    step_receipts: Sequence[Mapping[str, Any]],
    elapsed_s: float,
    preflight: PreflightReport | None = None,
    partial_merge_note: str = "",
) -> RunReport:
    """Compile the complete post-execution forensic & artifact QC report."""
    sched_map = schedule.step_map()
    receipt_by_id = {str(r["step_id"]): dict(r) for r in step_receipts}

    counts = {"succeeded": 0, "cached": 0, "failed": 0, "blocked": 0, "planned": 0}
    step_rows: list[dict[str, Any]] = []
    failures: list[FailureDiagnosis] = []
    artifact_qcs: list[ArtifactQC] = []
    actual_usd = 0.0

    for step in plan.topological_steps():
        rec = receipt_by_id.get(step.step_id, {"step_id": step.step_id, "status": "planned", "returncode": 0, "duration_sec": 0.0})
        st = str(rec.get("status") or "planned")
        norm_st = "cached" if st == "skipped_existing" else st
        counts[norm_st] = counts.get(norm_st, 0) + 1
        dur = float(rec.get("duration_sec") or 0.0)
        sc = sched_map[step.step_id]
        step_usd = round(sc.hourly_usd * (dur / 3600.0), 4)
        actual_usd += step_usd

        step_rows.append(
            {
                "wave": sc.wave,
                "step_id": step.step_id,
                "stage": step.stage,
                "pipeline_id": step.pipeline_id,
                "display_name": step.display_name,
                "engine": step.engine,
                "timepoints": "+".join(step.timepoints),
                "sequencing": "+".join(step.sequencing),
                "status": norm_st,
                "returncode": int(rec.get("returncode") or 0),
                "estimated_s": sc.estimated_duration_s,
                "actual_s": round(dur, 2),
                "peak_rss_mb": rec.get("peak_rss_mb"),
                "actual_usd": step_usd,
                "stdout_log": rec.get("stdout_log", ""),
                "stderr_log": rec.get("stderr_log", ""),
                "message": rec.get("message", ""),
            }
        )

        if norm_st in {"failed", "blocked"}:
            failures.append(
                diagnose_failure(
                    step,
                    plan=plan,
                    status=norm_st,
                    returncode=int(rec.get("returncode") or -1),
                    stdout_log=str(rec.get("stdout_log") or ""),
                    stderr_log=str(rec.get("stderr_log") or ""),
                    fallback_message=str(rec.get("message") or ""),
                )
            )

        if norm_st in {"succeeded", "cached"}:
            for akey, apath in step.outputs.items():
                artifact_qcs.append(audit_artifact(step.step_id, akey, apath))

    # Also QC precomputed TSA inputs registered directly into tsamerge
    for run in plan.tsa_runs:
        if run.precomputed:
            artifact_qcs.append(audit_artifact(f"precomputed:{run.run_id}", "tsa_output", run.file))

    if counts["failed"] > 0:
        overall = "partial_failure" if (counts["succeeded"] + counts["cached"]) > 0 else "failed"
    elif counts["succeeded"] + counts["cached"] > 0:
        overall = "succeeded"
    else:
        overall = "planned"

    return RunReport(
        sample_id=plan.sample_id,
        experiment_name=plan.experiment_name,
        backend=backend,
        overall_status=overall,
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        elapsed_s=round(elapsed_s, 2),
        scheduled_wall_clock_s=schedule.scheduled_wall_clock_s,
        actual_usd=round(actual_usd, 3),
        estimated_usd=schedule.budget.estimated_usd,
        budget_usd=schedule.budget.budget_usd,
        step_counts=counts,
        step_results=tuple(step_rows),
        failures=tuple(failures),
        artifact_qc=tuple(artifact_qcs),
        skipped_combinations=tuple(sk.to_dict() for sk in plan.skipped),
        preflight=preflight.to_dict() if preflight is not None else None,
        partial_merge_note=partial_merge_note,
    )


def render_report_markdown(report: RunReport) -> str:
    """Render ``RUN_REPORT.md`` with executive summary, step table, deep failure forensics, and artifact QC."""
    lines = [
        f"# tsarun Execution & QC Report — {report.sample_id} ({report.experiment_name})",
        "",
        f"- **Overall Status:** `{report.overall_status.upper()}`",
        f"- **Backend:** `{report.backend}` | **Generated:** `{report.generated_at}`",
        f"- **Steps:** succeeded={report.step_counts.get('succeeded', 0)}, cached={report.step_counts.get('cached', 0)}, "
        f"failed={report.step_counts.get('failed', 0)}, blocked={report.step_counts.get('blocked', 0)}",
        f"- **Wall-Clock:** `{report.elapsed_s:.1f}s` actual vs `{report.scheduled_wall_clock_s:.1f}s` planned",
        f"- **Spend:** `${report.actual_usd:.3f}` actual vs `${report.estimated_usd:.2f}` estimated"
        + (f" (budget cap `${report.budget_usd:.2f}`)" if report.budget_usd is not None else ""),
    ]
    if report.partial_merge_note:
        lines.append(f"- **Partial Merge Audit:** {report.partial_merge_note}")

    lines.extend(
        [
            "",
            "## 1. Per-Step Execution Summary",
            "",
            "| Wave | Step | Pipeline | Timepoints | Sequencing | Status | Exit | Est (s) | Actual (s) | Peak RSS (MB) |",
            "|---:|---|---|---|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in report.step_results:
        rss = f"{row['peak_rss_mb']:.1f}" if isinstance(row.get("peak_rss_mb"), (int, float)) else "-"
        lines.append(
            f"| {row['wave']} | `{row['step_id']}` | {row['display_name']} | {row['timepoints'] or '-'} "
            f"| {row['sequencing'] or '-'} | `{row['status']}` | {row['returncode']} "
            f"| {row['estimated_s']:.1f} | {row['actual_s']:.2f} | {rss} |"
        )

    lines.append("")
    if report.failures:
        lines.append(f"## 2. Deep Failure Forensics & Root-Cause QC ({len(report.failures)} issue(s))")
        lines.append("")
        for f in report.failures:
            lines.extend(
                [
                    f"### `{f.step_id}` — `{f.category}` ({f.status.upper()})",
                    "",
                    f"- **Pipeline / Stage:** `{f.pipeline_id}` (`{f.stage}`)",
                    f"- **Exit Code:** `{f.returncode}`" + (f" (`{f.signal_name}`)" if f.signal_name else ""),
                    f"- **Diagnosis:** {f.summary}",
                    f"- **Downstream Blocked Steps:** {', '.join(f'`{s}`' for s in f.blocked_downstream_steps) or 'none'}",
                    f"- **Affected `tsamerge` Runs:** {', '.join(f'`{r}`' for r in f.affected_tsa_runs) or 'none'}",
                    f"- **Logs:** stdout=`{f.stdout_log or '-'}`, stderr=`{f.stderr_log or '-'}`",
                    "- **Command:**",
                    "  ```bash",
                    *(f"  {cmd_line}" for cmd_line in f.command.splitlines()),
                    "  ```",
                ]
            )
            if f.input_qc:
                lines.append("- **Input Artifact QC at Failure Time:**")
                for iqc in f.input_qc:
                    lines.append(f"  - `{iqc['name']}`: `{iqc['status']}` — {iqc['detail']} (`{iqc['path']}`)")
            if f.error_excerpt:
                lines.append("- **Extracted Error Excerpt:**")
                lines.append("  ```text")
                for ex_line in f.error_excerpt:
                    lines.append(f"  {ex_line}")
                lines.append("  ```")
            if f.remediation:
                lines.append("- **Recommended Remediation:**")
                for rem in f.remediation:
                    lines.append(f"  - {rem}")
            lines.append("")
    else:
        lines.extend(["## 2. Failure Forensics & Root-Cause QC", "", "Zero step failures or blocked nodes.", ""])

    lines.extend(
        [
            "## 3. Materialized Artifact QC",
            "",
            "| Owner | Artifact | Status | Size (bytes) | Records | SHA-256 (prefix) | Note |",
            "|---|---|---|---:|---:|---|---|",
        ]
    )
    for a in report.artifact_qc:
        rec_s = f"{a.record_count:,} {a.record_unit}" if a.record_count is not None else "-"
        sha_s = a.sha256[:12] if a.sha256 and not a.sha256.startswith("skipped") else (a.sha256 or "-")
        lines.append(
            f"| `{a.owner}` | `{a.artifact_key}` | `{a.status}` | {a.size_bytes:,} | {rec_s} | `{sha_s}` | {a.note or '-'} |"
        )

    if report.skipped_combinations:
        lines.extend(
            [
                "",
                f"## 4. Pruned / Skipped Combinations ({len(report.skipped_combinations)})",
                "",
                "| Timepoints | Sequencing | Genomics | ORF | Epitope | Reason |",
                "|---|---|---|---|---|---|",
            ]
        )
        for sk in report.skipped_combinations:
            lines.append(
                f"| {'+'.join(sk['timepoints']) or '-'} | {'+'.join(sk['sequencing']) or '-'} "
                f"| {sk['genomics'] or '-'} | {sk['orf_method'] or '-'} | {sk['epitope_method'] or '-'} | {sk['reason']} |"
            )

    if report.preflight:
        pf = report.preflight
        lines.extend(
            [
                "",
                "## 5. Preflight Readiness Snapshot",
                "",
                f"- **Python:** `{pf.get('python_version')}` | **Ready:** `{pf.get('ready')}` | "
                f"**Blockers:** `{pf.get('blocker_count', 0)}` | **Warnings:** `{pf.get('warning_count', 0)}`",
            ]
        )
        for b in pf.get("blockers") or ():
            lines.append(f"  - BLOCKER: {b}")
        for w in (pf.get("warnings") or ())[:15]:
            lines.append(f"  - WARNING: {w}")

    return "\n".join(lines) + "\n"


def render_report_html(report: RunReport) -> str:
    """Render a clean standalone HTML report wrapping the structured execution & forensic QC data."""
    md = render_report_markdown(report)
    status_cls = "ok" if report.overall_status == "succeeded" else "issue"
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        f"<title>tsarun Report — {escape(report.sample_id)}</title>"
        "<style>body{font:14px/1.5 -apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;max-width:1280px;margin:2rem auto;padding:0 1.5rem;color:#183c56}"
        "pre{background:#f5f8fb;border:1px solid #d4e2ec;border-radius:8px;padding:1.2rem;overflow:auto;white-space:pre-wrap}"
        ".ok{color:#107369}.issue{color:#9c4515}</style></head><body>"
        f"<h1 class='{status_cls}'>tsarun Run Report — {escape(report.sample_id)} ({escape(report.overall_status.upper())})</h1>"
        f"<pre>{escape(md)}</pre></body></html>\n"
    )


def write_run_report(report: RunReport, out_dir: str | Path) -> tuple[Path, Path, Path]:
    """Write ``run_report.json``, ``RUN_REPORT.md``, and ``RUN_REPORT.html`` into ``out_dir``."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    json_path = target / "run_report.json"
    md_path = target / "RUN_REPORT.md"
    html_path = target / "RUN_REPORT.html"
    json_path.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_report_markdown(report), encoding="utf-8")
    html_path.write_text(render_report_html(report), encoding="utf-8")
    return json_path, md_path, html_path
