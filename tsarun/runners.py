"""Execution backends for ``tsarun``: safe script bundle emission, local DAG runner, and ``runplz`` cloud/HPC generator."""

from __future__ import annotations

import json
import shlex
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .planner import ExecutionPlan, PlannedStep


@dataclass(frozen=True)
class StepReceipt:
    """Execution outcome receipt recorded per DAG node."""

    step_id: str
    status: str  # planned, skipped_existing, succeeded, failed
    returncode: int = 0
    duration_sec: float = 0.0
    command: str = ""
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "status": self.status,
            "returncode": self.returncode,
            "duration_sec": round(self.duration_sec, 3),
            "command": self.command,
            "message": self.message,
        }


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
    receipts: tuple[StepReceipt, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        return all(r.status != "failed" for r in self.receipts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "ok": self.ok,
            "out_dir": self.out_dir,
            "plan_json": self.plan_json,
            "runs_json": self.runs_json,
            "runs_tsv": self.runs_tsv,
            "dag_md": self.dag_md,
            "master_script": self.master_script,
            "runplz_script": self.runplz_script,
            "receipts": [r.to_dict() for r in self.receipts],
        }


def _render_runplz_app(plan: ExecutionPlan) -> str:
    """Generate a ready-to-run ``runplz`` Python job module executing every DAG step on local/Slurm/cloud backends."""
    lines = [
        '"""Auto-generated runplz job module for tsarun execution plan."""',
        "",
        "from __future__ import annotations",
        "",
        "import os",
        "import subprocess",
        "from pathlib import Path",
        "",
        "from runplz import App, Image",
        "",
        f'app = App("tsarun-{plan.sample_id}-{plan.experiment_name}")',
        "",
    ]
    for step in plan.topological_steps():
        fn_name = f"step_{step.step_id}"
        img = (
            f'Image.from_registry("{step.container_image}")'
            if step.container_image and "/" in step.container_image
            else 'Image.from_registry("ubuntu:22.04")'
        )
        gpu_arg = f', gpu="{step.resources.gpu}"' if step.resources.gpu else ""
        lines.extend(
            [
                f"@app.function(image={img}, min_cpu={step.resources.cpus}, min_memory={step.resources.memory_gb}, min_disk={step.resources.disk_gb}{gpu_arg})",
                f"def {fn_name}() -> dict[str, object]:",
                f"    script = {step.shell_command!r}",
                '    proc = subprocess.run(["bash", "-euo", "pipefail", "-c", script], check=False)',
                f'    return {{"step_id": {step.step_id!r}, "returncode": proc.returncode}}',
                "",
            ]
        )

    lines.extend(
        [
            "@app.local_entrypoint()",
            "def main() -> None:",
            "    # Executes planned stages in topological order; customize with .spawn()/gather() for parallel waves.",
        ]
    )
    for step in plan.topological_steps():
        lines.append(f'    res = step_{step.step_id}.remote()')
        lines.append(f'    print({step.step_id!r}, res)')
    lines.append("")
    return "\n".join(lines)


def write_script_bundle(plan: ExecutionPlan, *, out_dir: str | Path | None = None) -> ExecutionSummary:
    """Materialize a complete, auditable, runnable bundle without executing heavy bioinformatics tools.

    Writes:
    - ``plan.json`` (full compiled DAG + skipped audit records)
    - ``dag.md`` (human-readable summary + Mermaid flowchart + skipped table)
    - ``configs/*`` (all Nextflow/Snakemake/WDL/RAFT/Magnetar samplesheets & configs)
    - ``scripts/<step_id>.sh`` (one executable script per DAG step)
    - ``run_all.sh`` (topological master launcher)
    - ``runplz_app.py`` (``runplz`` remote/Slurm/GCP/AWS/Modal/Brev/Colab job wrapper)
    - ``<sample>_tsamerge_runs.json`` & ``<sample>_tsamerge_runs.tsv`` (``tsamerge merge --runs`` manifests)
    """
    target = Path(out_dir) if out_dir is not None else Path(plan.out_dir)
    target.mkdir(parents=True, exist_ok=True)
    configs_dir = target / "configs"
    scripts_dir = target / "scripts"
    configs_dir.mkdir(parents=True, exist_ok=True)
    scripts_dir.mkdir(parents=True, exist_ok=True)

    # 1. Write all generated pipeline configs/samplesheets
    for step in plan.topological_steps():
        for rel_path, content in step.generated_files.items():
            cfg_file = target / rel_path
            cfg_file.parent.mkdir(parents=True, exist_ok=True)
            cfg_file.write_text(content, encoding="utf-8")

    # 2. Write per-step executable scripts and master launcher
    master_lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "",
        f"# Master tsarun topological launcher for {plan.sample_id} ({plan.experiment_name})",
        f'ROOT_DIR="{target}"',
        "",
    ]
    receipts: list[StepReceipt] = []
    for idx, step in enumerate(plan.topological_steps(), 1):
        script_path = scripts_dir / f"{idx:02d}_{step.step_id}.sh"
        body = [
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            f"# Step {idx}: {step.step_id} ({step.stage} / {step.pipeline_id} / engine={step.engine})",
            f"# Depends on: {', '.join(step.depends_on) or 'none'}",
            "",
            step.shell_command,
            "",
        ]
        script_path.write_text("\n".join(body), encoding="utf-8")
        script_path.chmod(0o755)
        master_lines.append(f'echo "[tsarun {idx}/{len(plan.steps)}] {step.step_id} ({step.display_name})"')
        master_lines.append(f"bash {shlex.quote(str(script_path))}")
        receipts.append(StepReceipt(step_id=step.step_id, status="planned", command=step.shell_command))

    master_script = target / "run_all.sh"
    master_script.write_text("\n".join(master_lines) + "\n", encoding="utf-8")
    master_script.chmod(0o755)

    # 3. Write tsamerge manifests (JSON + TSV)
    runs_json = target / f"{plan.sample_id}_tsamerge_runs.json"
    runs_tsv = target / f"{plan.sample_id}_tsamerge_runs.tsv"
    runs_json.write_text(
        json.dumps(plan.to_tsamerge_manifest(relative_to=target), indent=2) + "\n",
        encoding="utf-8",
    )
    runs_tsv.write_text(plan.to_tsamerge_tsv(relative_to=target), encoding="utf-8")

    # 4. Write plan.json, dag.md, and runplz_app.py
    plan_json = target / "plan.json"
    plan_json.write_text(json.dumps(plan.to_dict(), indent=2) + "\n", encoding="utf-8")

    dag_lines = [
        f"# tsarun Execution Plan — {plan.sample_id} ({plan.experiment_name})",
        "",
        f"- **Steps:** {len(plan.steps)}",
        f"- **Materialized TSA Runs (for `tsamerge`):** {len(plan.tsa_runs)}",
        f"- **Skipped / Pruned Combinations:** {len(plan.skipped)}",
        "",
        "## DAG",
        "",
        "```mermaid",
        plan.to_mermaid_dag().rstrip("\n"),
        "```",
        "",
        "## TSA Runs Emitted to `tsamerge`",
        "",
        "| `run_id` | Timepoints | Sequencing | Genomics | ORF Method | Epitope Method | Format |",
        "|---|---|---|---|---|---|---|",
    ]
    for run in plan.tsa_runs:
        dag_lines.append(
            f"| `{run.run_id}` | {'+'.join(run.timepoints) or '-'} | {'+'.join(run.sequencing) or '-'} "
            f"| {run.genomics or '-'} | {run.orf_method or '-'} | {run.epitope_method or '-'} | `{run.format}` |"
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

    dag_md = target / "dag.md"
    dag_md.write_text("\n".join(dag_lines) + "\n", encoding="utf-8")

    runplz_script = target / "runplz_app.py"
    runplz_script.write_text(_render_runplz_app(plan), encoding="utf-8")

    return ExecutionSummary(
        backend="script",
        out_dir=str(target),
        plan_json=str(plan_json),
        runs_json=str(runs_json),
        runs_tsv=str(runs_tsv),
        dag_md=str(dag_md),
        master_script=str(master_script),
        runplz_script=str(runplz_script),
        receipts=tuple(receipts),
    )


def _step_outputs_exist(step: PlannedStep) -> bool:
    if not step.outputs:
        return False
    return all(Path(p).exists() for p in step.outputs.values())


def execute_local(
    plan: ExecutionPlan,
    *,
    out_dir: str | Path | None = None,
    resume: bool = True,
    stop_on_error: bool = True,
) -> ExecutionSummary:
    """Materialize the script bundle and execute planned steps locally in topological order."""
    bundle = write_script_bundle(plan, out_dir=out_dir)
    target = Path(bundle.out_dir)
    receipts: list[StepReceipt] = []
    failed_steps: set[str] = set()

    for step in plan.topological_steps():
        if any(dep in failed_steps for dep in step.depends_on):
            receipts.append(
                StepReceipt(
                    step_id=step.step_id,
                    status="failed",
                    returncode=-1,
                    command=step.shell_command,
                    message="Upstream dependency failed",
                )
            )
            failed_steps.add(step.step_id)
            continue

        if resume and _step_outputs_exist(step):
            receipts.append(
                StepReceipt(
                    step_id=step.step_id,
                    status="skipped_existing",
                    returncode=0,
                    command=step.shell_command,
                    message="All expected outputs already exist",
                )
            )
            continue

        t0 = time.monotonic()
        proc = subprocess.run(
            ["bash", "-euo", "pipefail", "-c", step.shell_command],
            capture_output=True,
            text=True,
            check=False,
        )
        elapsed = time.monotonic() - t0
        if proc.returncode == 0:
            receipts.append(
                StepReceipt(
                    step_id=step.step_id,
                    status="succeeded",
                    returncode=0,
                    duration_sec=elapsed,
                    command=step.shell_command,
                )
            )
        else:
            msg = (proc.stderr or proc.stdout or "").strip()[-400:]
            receipts.append(
                StepReceipt(
                    step_id=step.step_id,
                    status="failed",
                    returncode=proc.returncode,
                    duration_sec=elapsed,
                    command=step.shell_command,
                    message=msg,
                )
            )
            failed_steps.add(step.step_id)
            if stop_on_error:
                break

    state_file = target / "execution_state.json"
    summary = ExecutionSummary(
        backend="local",
        out_dir=bundle.out_dir,
        plan_json=bundle.plan_json,
        runs_json=bundle.runs_json,
        runs_tsv=bundle.runs_tsv,
        dag_md=bundle.dag_md,
        master_script=bundle.master_script,
        runplz_script=bundle.runplz_script,
        receipts=tuple(receipts),
    )
    state_file.write_text(json.dumps(summary.to_dict(), indent=2) + "\n", encoding="utf-8")
    return summary


def execute_runplz(
    plan: ExecutionPlan,
    *,
    out_dir: str | Path | None = None,
    target_backend: str = "slurm",
    submit: bool = False,
) -> ExecutionSummary:
    """Emit a ``runplz`` job bundle and optionally dispatch it via ``runplz <target_backend> runplz_app.py``."""
    bundle = write_script_bundle(plan, out_dir=out_dir)
    cmd = ["runplz", target_backend, bundle.runplz_script]
    if not submit:
        receipt = StepReceipt(
            step_id="runplz_dispatch",
            status="planned",
            command=shlex.join(cmd),
            message=f"Generated {bundle.runplz_script}; pass --submit to launch on runplz ({target_backend})",
        )
        return ExecutionSummary(
            backend=f"runplz:{target_backend}",
            out_dir=bundle.out_dir,
            plan_json=bundle.plan_json,
            runs_json=bundle.runs_json,
            runs_tsv=bundle.runs_tsv,
            dag_md=bundle.dag_md,
            master_script=bundle.master_script,
            runplz_script=bundle.runplz_script,
            receipts=(receipt,),
        )

    t0 = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    elapsed = time.monotonic() - t0
    receipt = StepReceipt(
        step_id="runplz_dispatch",
        status="succeeded" if proc.returncode == 0 else "failed",
        returncode=proc.returncode,
        duration_sec=elapsed,
        command=shlex.join(cmd),
        message=(proc.stderr or proc.stdout or "").strip()[-400:],
    )
    return ExecutionSummary(
        backend=f"runplz:{target_backend}",
        out_dir=bundle.out_dir,
        plan_json=bundle.plan_json,
        runs_json=bundle.runs_json,
        runs_tsv=bundle.runs_tsv,
        dag_md=bundle.dag_md,
        master_script=bundle.master_script,
        runplz_script=bundle.runplz_script,
        receipts=(receipt,),
    )
