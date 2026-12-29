"""DAG planner and cross-wiring engine translating a case + experiment into runnable steps and a ``tsamerge`` manifest."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import shlex
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any

from .builders import (
    BuiltCommand,
    build_canonical_csq_prep_step,
    build_immunopeptidomics_command,
    build_merge_bam_step,
    build_merge_vcf_step,
    build_prioritize_command,
    build_rna_harmonize_command,
    build_sanitize_lens_prep_step,
    build_select_command,
    build_stage1_command,
    build_stage2_orf_command,
    build_stage3_epitope_command,
    build_tsamerge_command,
    build_verify_ms_command,
    format_run_id,
)
from .catalog import (
    PipelineSpec,
    ResourceSpec,
    get_pipeline,
    resolve_pipeline_for_sequencing,
)
from .schema import (
    ExperimentSpec,
    PatientCase,
    PrecomputedTSARun,
    TrackSpec,
    classify_sequencing_modality,
    format_plus,
    normalize_data_source,
    normalize_sequencing,
    normalize_timepoints,
)
from .site import (
    SiteConfig,
    classify_execution_scope,
    format_experiment_folder,
    is_gcs_uri,
    plan_step_remote_outputs,
    wrap_shell_with_gcs_staging,
)

TSAMERGE_MANIFEST_FIELDS: tuple[str, ...] = (
    "run_id",
    "sample_id",
    "timepoints",
    "sequencing",
    "data_source",
    "genomics",
    "orf_method",
    "epitope_method",
    "format",
    "file",
    "metadata_file",
    "cancer_type",
    "expression_source",
    "min_rna_depth",
    "min_rna_vaf",
    "min_gene_expression",
    "include_unfiltered",
    "metadata_json",
)


@dataclass(frozen=True)
class PlannedStep:
    """One deduplicated executable node in the topological workflow DAG."""

    step_id: str
    stage: str  # prep, genomics, orf, epitope, end_to_end, tsamerge
    pipeline_id: str
    display_name: str
    engine: str
    timepoints: tuple[str, ...]
    sequencing: tuple[str, ...]
    depends_on: tuple[str, ...]
    command: tuple[str, ...]
    shell_command: str
    input_files: dict[str, str] = field(default_factory=dict)
    outputs: dict[str, str] = field(default_factory=dict)
    generated_files: dict[str, str] = field(default_factory=dict)
    required_binaries: tuple[str, ...] = ()
    resources: ResourceSpec = ResourceSpec()
    container_image: str = ""
    repo_url: str = ""
    notes: str = ""
    execution_scope: str = "worker"  # controller or worker
    remote_outputs: dict[str, str] = field(default_factory=dict)
    env: dict[str, str] = field(default_factory=dict)
    command_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "step_id": self.step_id,
            "stage": self.stage,
            "pipeline_id": self.pipeline_id,
            "display_name": self.display_name,
            "engine": self.engine,
            "execution_scope": self.execution_scope,
            "timepoints": list(self.timepoints),
            "sequencing": list(self.sequencing),
            "depends_on": list(self.depends_on),
            "command": list(self.command),
            "shell_command": self.shell_command,
            "input_files": dict(self.input_files),
            "outputs": dict(self.outputs),
            "remote_outputs": dict(self.remote_outputs),
            "generated_files": sorted(self.generated_files.keys()),
            "required_binaries": list(self.required_binaries),
            "resources": self.resources.to_dict(),
            "container_image": self.container_image,
            "repo_url": self.repo_url,
            "notes": self.notes,
        }
        if self.env:
            out["env"] = dict(self.env)
        if self.command_sha256:
            out["command_sha256"] = self.command_sha256
        return out


@dataclass(frozen=True)
class PlannedTSARun:
    """One materialized TSA run entry emitted into ``tsamerge`` ``runs.json`` / ``runs.tsv``."""

    run_id: str
    sample_id: str
    step_id: str
    timepoints: tuple[str, ...]
    sequencing: tuple[str, ...]
    genomics: str
    orf_method: str
    epitope_method: str
    format: str
    file: str
    data_source: str = ""
    metadata_file: str = ""
    cancer_type: str = ""
    expression_source: str = ""
    min_rna_depth: float | None = None
    min_rna_vaf: float | None = None
    min_gene_expression: float | None = None
    include_unfiltered: bool | None = None
    precomputed: bool = False
    metadata: dict[str, str] = field(default_factory=dict)

    def to_tsamerge_entry(self, *, relative_to: Path | None = None) -> dict[str, Any]:
        def _rel(path_str: str) -> str:
            if not path_str or relative_to is None:
                return path_str
            try:
                return str(Path(path_str).relative_to(relative_to))
            except ValueError:
                return path_str

        entry: dict[str, Any] = {
            "run_id": self.run_id,
            "sample_id": self.sample_id,
            "timepoints": list(self.timepoints),
            "sequencing": list(self.sequencing),
            "data_source": self.data_source,
            "genomics": self.genomics,
            "orf_method": self.orf_method,
            "epitope_method": self.epitope_method,
            "format": self.format,
            "file": _rel(self.file),
        }
        if self.metadata_file:
            entry["metadata_file"] = _rel(self.metadata_file)
        if self.cancer_type:
            entry["cancer_type"] = self.cancer_type
        if self.expression_source:
            entry["expression_source"] = self.expression_source
        if self.min_rna_depth is not None:
            entry["min_rna_depth"] = self.min_rna_depth
        if self.min_rna_vaf is not None:
            entry["min_rna_vaf"] = self.min_rna_vaf
        if self.min_gene_expression is not None:
            entry["min_gene_expression"] = self.min_gene_expression
        if self.include_unfiltered is not None:
            entry["include_unfiltered"] = self.include_unfiltered
        if self.metadata:
            entry["metadata"] = dict(self.metadata)
        return entry

    def to_tsamerge_tsv_row(self, *, relative_to: Path | None = None) -> dict[str, str]:
        entry = self.to_tsamerge_entry(relative_to=relative_to)
        return {
            "run_id": self.run_id,
            "sample_id": self.sample_id,
            "timepoints": format_plus(self.timepoints),
            "sequencing": format_plus(self.sequencing),
            "data_source": self.data_source,
            "genomics": self.genomics,
            "orf_method": self.orf_method,
            "epitope_method": self.epitope_method,
            "format": self.format,
            "file": str(entry["file"]),
            "metadata_file": str(entry.get("metadata_file", "")),
            "cancer_type": self.cancer_type,
            "expression_source": self.expression_source,
            "min_rna_depth": "" if self.min_rna_depth is None else str(self.min_rna_depth),
            "min_rna_vaf": "" if self.min_rna_vaf is None else str(self.min_rna_vaf),
            "min_gene_expression": "" if self.min_gene_expression is None else str(self.min_gene_expression),
            "include_unfiltered": (
                ""
                if self.include_unfiltered is None
                else ("true" if self.include_unfiltered else "false")
            ),
            "metadata_json": json.dumps(self.metadata, sort_keys=True) if self.metadata else "",
        }


@dataclass(frozen=True)
class SkippedPlanItem:
    """Explicit audit record for a requested combination pruned during planning."""

    timepoints: tuple[str, ...]
    sequencing: tuple[str, ...]
    genomics: str
    orf_method: str
    epitope_method: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "timepoints": list(self.timepoints),
            "sequencing": list(self.sequencing),
            "genomics": self.genomics,
            "orf_method": self.orf_method,
            "epitope_method": self.epitope_method,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ExecutionPlan:
    """Complete compiled DAG, skipped-combination audit log, and ``tsamerge`` manifest."""

    sample_id: str
    experiment_name: str
    out_dir: str
    steps: tuple[PlannedStep, ...]
    tsa_runs: tuple[PlannedTSARun, ...]
    skipped: tuple[SkippedPlanItem, ...] = ()
    tsamerge_step_id: str = ""
    site: dict[str, Any] = field(default_factory=dict)
    experiment_folder: str = ""

    def step_map(self) -> dict[str, PlannedStep]:
        return {s.step_id: s for s in self.steps}

    def topological_steps(self) -> list[PlannedStep]:
        """Return steps in validated topological execution order."""
        by_id = self.step_map()
        visited: set[str] = set()
        visiting: set[str] = set()
        ordered: list[PlannedStep] = []

        def _visit(sid: str) -> None:
            if sid in visited:
                return
            if sid in visiting:
                raise ValueError(f"Cycle detected in execution DAG involving {sid!r}")
            visiting.add(sid)
            step = by_id[sid]
            for dep in step.depends_on:
                if dep in by_id:
                    _visit(dep)
            visiting.remove(sid)
            visited.add(sid)
            ordered.append(step)

        for step in self.steps:
            _visit(step.step_id)
        return ordered

    def downstream_dependents(self, step_id: str) -> list[str]:
        """Return all transitive downstream steps that depend on ``step_id``."""
        children: dict[str, list[str]] = {s.step_id: [] for s in self.steps}
        for step in self.steps:
            for dep in step.depends_on:
                if dep in children:
                    children[dep].append(step.step_id)
        seen: list[str] = []
        stack = list(children.get(step_id, ()))
        while stack:
            cur = stack.pop(0)
            if cur not in seen:
                seen.append(cur)
                stack.extend(children.get(cur, ()))
        return seen

    def to_tsamerge_manifest(
        self,
        *,
        relative_to: Path | None = None,
        allowed_run_ids: Collection[str] | None = None,
    ) -> dict[str, Any]:
        """Return JSON-serializable manifest matching ``tsamerge.adapters.load_runs_manifest``."""
        runs = [
            r
            for r in self.tsa_runs
            if allowed_run_ids is None or r.run_id in allowed_run_ids
        ]
        return {
            "sample_id": self.sample_id,
            "runs": [r.to_tsamerge_entry(relative_to=relative_to) for r in runs],
        }

    def to_tsamerge_tsv(
        self,
        *,
        relative_to: Path | None = None,
        allowed_run_ids: Collection[str] | None = None,
    ) -> str:
        """Render ``runs.tsv`` matching ``tsamerge.adapters.load_runs_manifest``."""
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(TSAMERGE_MANIFEST_FIELDS), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for run in self.tsa_runs:
            if allowed_run_ids is not None and run.run_id not in allowed_run_ids:
                continue
            writer.writerow(run.to_tsamerge_tsv_row(relative_to=relative_to))
        return buf.getvalue()

    def to_mermaid_dag(self) -> str:
        """Render a GitHub-flavored Mermaid flowchart of the compiled DAG."""
        lines = ["flowchart TD"]
        for step in self.topological_steps():
            seq_s = format_plus(step.sequencing) or "all"
            tp_s = format_plus(step.timepoints) or "all"
            label = f"{step.display_name} [{step.stage}] ({seq_s}, {tp_s})"
            safe_id = step.step_id.replace("-", "_").replace("/", "_")
            lines.append(f'    {safe_id}["{label}"]')
        for step in self.topological_steps():
            safe_id = step.step_id.replace("-", "_").replace("/", "_")
            for dep in step.depends_on:
                safe_dep = dep.replace("-", "_").replace("/", "_")
                lines.append(f"    {safe_dep} --> {safe_id}")
        return "\n".join(lines) + "\n"

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "sample_id": self.sample_id,
            "experiment_name": self.experiment_name,
            "out_dir": self.out_dir,
            "steps": [s.to_dict() for s in self.topological_steps()],
            "tsa_runs": [r.to_tsamerge_entry() for r in self.tsa_runs],
            "skipped": [sk.to_dict() for sk in self.skipped],
            "tsamerge_step_id": self.tsamerge_step_id,
        }
        if self.site:
            out["site"] = dict(self.site)
        if self.experiment_folder:
            out["experiment_folder"] = self.experiment_folder
        return out


def _slug(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in text.lower()).strip("_")


def _check_case_inputs_for_stage1(
    spec: PipelineSpec,
    case: PatientCase,
    timepoints: Sequence[str],
    sequencing: Sequence[str],
) -> tuple[bool, str]:
    ok_seq, reason_seq = spec.supports_sequencing_set(sequencing)
    if not ok_seq:
        return False, reason_seq

    avail = set(case.available_sequencing_for(timepoints))
    missing_tech = [s for s in sequencing if s not in avail]
    if missing_tech:
        return (
            False,
            f"Case {case.sample_id} has no {'+'.join(missing_tech)} data at {format_plus(timepoints)}",
        )

    for req_role in spec.required_inputs:
        if req_role in {"tumor_dna", "normal_dna", "tumor_rna", "normal_rna"}:
            if not case.datasets_for(timepoints, req_role, sequencing):
                return (
                    False,
                    f"{spec.id} requires {req_role} for {format_plus(sequencing)} at {format_plus(timepoints)}",
                )
    return True, ""


def _infer_expression_source(orf_method: str, cancer_type: str) -> str:
    low = orf_method.strip().lower()
    if low in {
        "isovar",
        "exacto",
        "lens",
        "hmftools-neo",
        "scanneo2",
        "snaf",
        "pvacfuse",
        "pvacsplice",
        "neofuse",
        "ipepgen",
    }:
        return "patient_rna"
    if low in {"varcode+oncoref", "oncoref"}:
        return f"oncoref:{cancer_type}" if cancer_type else "oncoref"
    return "none"


class _PlanBuilder:
    """Stateful internal compiler ensuring step deduplication and strict skip auditing."""

    def __init__(
        self,
        case: PatientCase,
        experiment: ExperimentSpec,
        out_dir: Path,
        *,
        site: SiteConfig | None = None,
        experiment_folder: str = "",
        run_timestamp: datetime | None = None,
    ) -> None:
        self.site = site
        self.case = site.enrich_case(case) if site is not None else case
        self.experiment = experiment
        self.out_dir = out_dir
        self.experiment_folder = format_experiment_folder(
            self.case.sample_id,
            self.experiment.name,
            timestamp=run_timestamp,
            experiment_folder=experiment_folder,
        )
        self.steps: dict[str, PlannedStep] = {}
        self.remote_by_local_path: dict[str, str] = {}
        self.tsa_runs: list[PlannedTSARun] = []
        self.seen_run_ids: set[str] = set()
        self.skipped: list[SkippedPlanItem] = []

    def _add_step(self, step: PlannedStep, *, wdl_runner: str = "") -> PlannedStep:
        if step.step_id in self.steps:
            return self.steps[step.step_id]

        scope = classify_execution_scope(step.engine, step.pipeline_id, self.site, wdl_runner=wdl_runner)
        remote_outs: dict[str, str] = {}
        if self.site is not None:
            remote_outs = plan_step_remote_outputs(
                step.outputs,
                self.site,
                sample_id=self.case.sample_id,
                experiment_name=self.experiment.name,
                step_id=step.step_id,
                experiment_folder=self.experiment_folder,
            )

        shell_cmd = step.shell_command
        if step.env:
            exports = "\n".join(f"export {k}={shlex.quote(v)}" for k, v in sorted(step.env.items()))
            shell_cmd = f"{exports}\n{shell_cmd}"

        eff_inputs = dict(step.input_files)
        if self.site is not None and scope == "worker":
            for ref_key, ref_val in (
                ("genome_fasta", self.case.genome_fasta),
                ("annotation_gtf", self.case.annotation_gtf),
                ("cram_reference", self.case.cram_reference),
                ("germline_vcf", self.case.germline_vcf),
            ):
                if (
                    ref_val
                    and is_gcs_uri(ref_val)
                    and ref_key not in eff_inputs
                    and (
                        ref_val in shell_cmd
                        or any(ref_val in txt for txt in step.generated_files.values())
                    )
                ):
                    eff_inputs[ref_key] = ref_val

        fp_hasher = hashlib.sha256()
        fp_hasher.update(shell_cmd.encode("utf-8"))
        for gk in sorted(step.generated_files):
            fp_hasher.update(b"\x00")
            fp_hasher.update(gk.encode("utf-8"))
            fp_hasher.update(b"\x00")
            fp_hasher.update(step.generated_files[gk].encode("utf-8"))
        cmd_sha = fp_hasher.hexdigest()

        if self.site is not None:
            marker_uri = self.site.step_success_marker_uri(
                self.case.sample_id,
                self.experiment.name,
                step.step_id,
                experiment_folder=self.experiment_folder,
            )
            nf_cache_uri = (
                self.site.nextflow_cache_gcs_uri(self.case.sample_id, self.experiment.name)
                if (
                    scope == "controller"
                    and step.engine in {"nextflow", "raft"}
                    and self.site.effective_nextflow_executor() == "google-batch"
                    and self.site.nextflow_resume
                )
                else ""
            )
            shell_cmd, _staged = wrap_shell_with_gcs_staging(
                shell_cmd,
                input_files=eff_inputs,
                upstream_remote_by_local_path=self.remote_by_local_path,
                local_outputs=step.outputs,
                remote_outputs=remote_outs,
                step_id=step.step_id,
                localize_direct_gcs=(scope == "worker"),
                generated_files=step.generated_files,
                bundle_dir=self.out_dir,
                success_marker_uri=marker_uri,
                command_sha256=cmd_sha,
                enable_gcs_resume=True,
                nextflow_cache_gcs_uri=nf_cache_uri,
            )

        final_step = PlannedStep(
            step_id=step.step_id,
            stage=step.stage,
            pipeline_id=step.pipeline_id,
            display_name=step.display_name,
            engine=step.engine,
            timepoints=step.timepoints,
            sequencing=step.sequencing,
            depends_on=step.depends_on,
            command=step.command,
            shell_command=shell_cmd,
            input_files=eff_inputs,
            outputs=step.outputs,
            generated_files=step.generated_files,
            required_binaries=step.required_binaries,
            resources=step.resources,
            container_image=step.container_image,
            repo_url=step.repo_url,
            notes=step.notes,
            execution_scope=scope,
            remote_outputs=remote_outs,
            env=step.env,
            command_sha256=cmd_sha,
        )
        self.steps[step.step_id] = final_step
        for out_key, local_path in final_step.outputs.items():
            r_uri = remote_outs.get(out_key)
            if local_path and r_uri:
                self.remote_by_local_path[local_path] = r_uri
        return final_step

    def _register_run(self, run: PlannedTSARun) -> None:
        rid = run.run_id
        if rid in self.seen_run_ids:
            idx = 2
            while f"{rid}_{idx}" in self.seen_run_ids:
                idx += 1
            run = PlannedTSARun(
                run_id=f"{rid}_{idx}",
                sample_id=run.sample_id,
                step_id=run.step_id,
                timepoints=run.timepoints,
                sequencing=run.sequencing,
                data_source=run.data_source,
                genomics=run.genomics,
                orf_method=run.orf_method,
                epitope_method=run.epitope_method,
                format=run.format,
                file=run.file,
                metadata_file=run.metadata_file,
                cancer_type=run.cancer_type,
                expression_source=run.expression_source,
                min_rna_depth=run.min_rna_depth,
                min_rna_vaf=run.min_rna_vaf,
                min_gene_expression=run.min_gene_expression,
                include_unfiltered=run.include_unfiltered,
                precomputed=run.precomputed,
                metadata=run.metadata,
            )
        prio = self.experiment.prioritization
        if self.experiment.run_tsamerge and prio and prio.translation_units:
            # The post-merge step consumes these settings. SourceRun's columns stay unchanged.
            run = replace(run, metadata={**run.metadata, "post_merge_translation_units": prio.translation_units})
        self.seen_run_ids.add(run.run_id)
        self.tsa_runs.append(run)

    def _skip(
        self,
        *,
        tps: tuple[str, ...],
        seq: tuple[str, ...],
        genomics: str,
        orf_method: str,
        epitope_method: str,
        reason: str,
    ) -> None:
        self.skipped.append(
            SkippedPlanItem(
                timepoints=tps,
                sequencing=seq,
                genomics=genomics,
                orf_method=orf_method,
                epitope_method=epitope_method,
                reason=reason,
            )
        )

    def _ensure_rna_bam(
        self,
        *,
        tps: tuple[str, ...],
        seq: tuple[str, ...],
        artifacts: dict[str, str],
        deps: list[str],
        profile: str,
    ) -> tuple[str | None, list[str], str]:
        if artifacts.get("tumor_rna_bam"):
            return artifacts["tumor_rna_bam"], deps, ""

        rna_datasets = self.case.datasets_for(tps, "tumor_rna", seq)
        if not rna_datasets:
            return None, deps, f"No tumor_rna dataset available for {format_plus(seq)} at {format_plus(tps)}"

        bam_paths: list[str] = []
        new_deps = list(deps)
        for ds in rna_datasets:
            if ds.bam or ds.cram:
                bam_paths.append(ds.bam or ds.cram)
            elif ds.sequencing == "ILMN":
                rna_spec = get_pipeline("nf-core/rnaseq")
                sid = _slug(f"s1_rnaseq_{format_plus(tps)}_{ds.sequencing}")
                built = build_stage1_command(
                    rna_spec,
                    step_id=sid,
                    case=self.case,
                    timepoints=tps,
                    sequencing=(ds.sequencing,),
                    out_dir=self.out_dir,
                    profile=profile,
                    site=self.site,
                    experiment_name=self.experiment.name,
                )
                step = self._add_step(
                    PlannedStep(
                        step_id=sid,
                        stage="genomics",
                        pipeline_id=rna_spec.id,
                        display_name=rna_spec.display_name,
                        engine=rna_spec.engine,
                        timepoints=tps,
                        sequencing=(ds.sequencing,),
                        depends_on=(),
                        command=built.command,
                        shell_command=built.shell_command,
                        input_files={k: v for k, v in (("reads_1", ds.reads_1), ("reads_2", ds.reads_2)) if v},
                        outputs=built.outputs,
                        generated_files=built.generated_files,
                        required_binaries=built.required_binaries,
                        resources=rna_spec.resources,
                        container_image=rna_spec.container_image,
                        repo_url=rna_spec.repo_url,
                        notes="Companion RNA alignment inserted automatically for RNA-aware ORF/epitope step.",
                        env=built.env,
                    )
                )
                new_deps.append(step.step_id)
                bam_paths.append(step.outputs["tumor_rna_bam"])
            elif ds.sequencing == "ONT":
                rna_spec = get_pipeline("wf-transcriptomes")
                sid = _slug(f"s1_wf_transcriptomes_{format_plus(tps)}_{ds.sequencing}")
                built = build_stage1_command(
                    rna_spec,
                    step_id=sid,
                    case=self.case,
                    timepoints=tps,
                    sequencing=(ds.sequencing,),
                    out_dir=self.out_dir,
                    profile=profile,
                    site=self.site,
                    experiment_name=self.experiment.name,
                )
                step = self._add_step(
                    PlannedStep(
                        step_id=sid,
                        stage="genomics",
                        pipeline_id=rna_spec.id,
                        display_name=rna_spec.display_name,
                        engine=rna_spec.engine,
                        timepoints=tps,
                        sequencing=(ds.sequencing,),
                        depends_on=(),
                        command=built.command,
                        shell_command=built.shell_command,
                        input_files={"reads_1": ds.reads_1} if ds.reads_1 else {},
                        outputs=built.outputs,
                        generated_files=built.generated_files,
                        required_binaries=built.required_binaries,
                        resources=rna_spec.resources,
                        container_image=rna_spec.container_image,
                        repo_url=rna_spec.repo_url,
                        notes="Companion ONT transcriptome alignment inserted automatically.",
                        env=built.env,
                    )
                )
                new_deps.append(step.step_id)
                bam_paths.append(step.outputs["tumor_rna_bam"])
            elif ds.sequencing == "PacBio":
                rna_spec = get_pipeline("smaht-dac-rna")
                sid = _slug(f"s1_smaht_dac_rna_{format_plus(tps)}_{ds.sequencing}")
                built = build_stage1_command(
                    rna_spec,
                    step_id=sid,
                    case=self.case,
                    timepoints=tps,
                    sequencing=(ds.sequencing,),
                    out_dir=self.out_dir,
                    profile=profile,
                    site=self.site,
                    experiment_name=self.experiment.name,
                )
                step = self._add_step(
                    PlannedStep(
                        step_id=sid,
                        stage="genomics",
                        pipeline_id=rna_spec.id,
                        display_name=rna_spec.display_name,
                        engine=rna_spec.engine,
                        timepoints=tps,
                        sequencing=(ds.sequencing,),
                        depends_on=(),
                        command=built.command,
                        shell_command=built.shell_command,
                        input_files={"reads_1": ds.reads_1} if ds.reads_1 else {},
                        outputs=built.outputs,
                        generated_files=built.generated_files,
                        required_binaries=built.required_binaries,
                        resources=rna_spec.resources,
                        container_image=rna_spec.container_image,
                        repo_url=rna_spec.repo_url,
                        notes="Companion SMaHT DAC PacBio Kinnex RNA CWL alignment inserted automatically.",
                        env=built.env,
                    )
                )
                new_deps.append(step.step_id)
                bam_paths.append(step.outputs["tumor_rna_bam"])
            else:
                return (
                    None,
                    deps,
                    f"Unaligned {ds.sequencing} tumor_rna requires a BAM or multi-modality aligner (e.g. magnetar / nexus-lr)",
                )

        if len(bam_paths) == 1:
            return bam_paths[0], new_deps, ""

        merge_sid = _slug(f"prep_merge_rna_{format_plus(tps)}_{format_plus(seq)}")
        built_merge = build_merge_bam_step(step_id=merge_sid, input_bams=bam_paths, out_dir=self.out_dir)
        merge_step = self._add_step(
            PlannedStep(
                step_id=merge_sid,
                stage="prep",
                pipeline_id="samtools-merge",
                display_name="samtools merge RNA",
                engine="python",
                timepoints=tps,
                sequencing=seq,
                depends_on=tuple(dict.fromkeys(new_deps)),
                command=built_merge.command,
                shell_command=built_merge.shell_command,
                input_files={f"bam_{i}": p for i, p in enumerate(bam_paths, 1)},
                outputs=built_merge.outputs,
                required_binaries=built_merge.required_binaries,
                resources=ResourceSpec(cpus=8, memory_gb=16, disk_gb=80),
                notes="Merge multi-modality or multi-timepoint tumor RNA BAMs for joint RNA-aware ORF reconstruction.",
            )
        )
        return merge_step.outputs["tumor_rna_bam"], [merge_step.step_id], ""

    def _dataset_data_source(self, tps: tuple[str, ...], seq: tuple[str, ...]) -> str:
        sources: list[str] = []
        for role in ("tumor_dna", "normal_dna", "tumor_rna", "normal_rna"):
            for ds in self.case.datasets_for(tps, role, seq):
                if ds.data_source:
                    sources.append(ds.data_source)
        return normalize_data_source("+".join(sources)) if sources else ""

    def _ensure_stage1(
        self,
        *,
        genomics_name: str,
        data_source: str,
        tps: tuple[str, ...],
        seq: tuple[str, ...],
        profile: str,
        params: dict[str, Any],
        allow_joint_merge: bool,
    ) -> tuple[dict[str, str] | None, list[str], str, str, str, PipelineSpec | None, str]:
        if genomics_name.lower() in {"", "precomputed", "existing", "artifacts"}:
            pre = self.case.find_materialized_artifacts(tps, seq, data_source=data_source)
            if pre is None:
                return (
                    None,
                    [],
                    "",
                    data_source,
                    "",
                    None,
                    f"No pre-materialized artifacts found for {format_plus(seq)} at {format_plus(tps)}",
                )
            resolved_src = normalize_data_source(data_source or pre.data_source)
            gen_disp = pre.genomics_pipeline if (pre.genomics_pipeline or resolved_src) else "precomputed"
            return pre.as_artifact_map(), [], gen_disp, resolved_src, pre.source_kind, None, ""

        # Check if case has pre-materialized artifacts matching the requested genomics label directly
        direct_pre = self.case.find_materialized_artifacts(
            tps, seq, genomics_pipeline=genomics_name, data_source=data_source
        )
        try:
            spec: PipelineSpec | None = resolve_pipeline_for_sequencing(genomics_name, seq)
        except KeyError:
            spec = None
        if direct_pre is not None:
            disp = spec.display_name if spec is not None else (direct_pre.genomics_pipeline or genomics_name)
            resolved_src = normalize_data_source(data_source or direct_pre.data_source)
            return direct_pre.as_artifact_map(), [], disp, resolved_src, direct_pre.source_kind, spec, ""
        if spec is None:
            return (
                None,
                [],
                genomics_name,
                data_source,
                "",
                None,
                f"Unknown genomics pipeline {genomics_name!r} and no matching pre-materialized artifacts",
            )

        pre_match = self.case.find_materialized_artifacts(
            tps, seq, genomics_pipeline=spec.display_name, data_source=data_source
        )
        if pre_match is None:
            pre_match = self.case.find_materialized_artifacts(
                tps, seq, genomics_pipeline=spec.id, data_source=data_source
            )
        if pre_match is not None:
            resolved_src = normalize_data_source(data_source or pre_match.data_source)
            return pre_match.as_artifact_map(), [], spec.display_name, resolved_src, pre_match.source_kind, spec, ""

        if len(tps) > 1 and not spec.supports_multi_timepoint:
            if not allow_joint_merge:
                return (
                    None,
                    [],
                    spec.display_name,
                    data_source,
                    "",
                    spec,
                    f"{spec.id} does not natively support joint multi-timepoint ({format_plus(tps)}) runs",
                )
            sub_deps: list[str] = []
            somatic_vcfs: list[str] = []
            rna_bams: list[str] = []
            merged_arts: dict[str, str] = {}
            sub_sources: list[str] = []
            for single_tp in tps:
                sub_arts, deps_i, _, sub_src_i, _, _, err_i = self._ensure_stage1(
                    genomics_name=genomics_name,
                    data_source=data_source,
                    tps=(single_tp,),
                    seq=seq,
                    profile=profile,
                    params=params,
                    allow_joint_merge=False,
                )
                if err_i or sub_arts is None:
                    return None, [], spec.display_name, data_source, "", spec, err_i
                if sub_src_i:
                    sub_sources.append(sub_src_i)
                sub_deps.extend(deps_i)
                if sub_arts.get("somatic_vcf"):
                    somatic_vcfs.append(sub_arts["somatic_vcf"])
                if sub_arts.get("tumor_rna_bam"):
                    rna_bams.append(sub_arts["tumor_rna_bam"])
                for keep_k in ("germline_vcf", "hla_file"):
                    if sub_arts.get(keep_k) and keep_k not in merged_arts:
                        merged_arts[keep_k] = sub_arts[keep_k]

            joint_deps: list[str] = []
            if somatic_vcfs:
                vcf_sid = _slug(f"prep_joint_vcf_{spec.id}_{format_plus(tps)}_{format_plus(seq)}")
                built_vcf = build_merge_vcf_step(
                    step_id=vcf_sid,
                    input_vcfs=somatic_vcfs,
                    out_dir=self.out_dir,
                    artifact_key="somatic_vcf",
                )
                vcf_step = self._add_step(
                    PlannedStep(
                        step_id=vcf_sid,
                        stage="prep",
                        pipeline_id="bcftools-concat",
                        display_name="bcftools joint VCF",
                        engine="python",
                        timepoints=tps,
                        sequencing=seq,
                        depends_on=tuple(dict.fromkeys(sub_deps)),
                        command=built_vcf.command,
                        shell_command=built_vcf.shell_command,
                        input_files={f"vcf_{i}": p for i, p in enumerate(somatic_vcfs, 1)},
                        outputs=built_vcf.outputs,
                        required_binaries=built_vcf.required_binaries,
                        resources=ResourceSpec(cpus=4, memory_gb=16, disk_gb=50),
                        notes=f"Combine per-timepoint {spec.display_name} somatic VCFs across {format_plus(tps)}.",
                    )
                )
                merged_arts["somatic_vcf"] = vcf_step.outputs["somatic_vcf"]
                joint_deps.append(vcf_step.step_id)
            if rna_bams:
                bam_sid = _slug(f"prep_joint_rna_{spec.id}_{format_plus(tps)}_{format_plus(seq)}")
                built_bam = build_merge_bam_step(step_id=bam_sid, input_bams=rna_bams, out_dir=self.out_dir)
                bam_step = self._add_step(
                    PlannedStep(
                        step_id=bam_sid,
                        stage="prep",
                        pipeline_id="samtools-merge",
                        display_name="samtools joint RNA",
                        engine="python",
                        timepoints=tps,
                        sequencing=seq,
                        depends_on=tuple(dict.fromkeys(sub_deps)),
                        command=built_bam.command,
                        shell_command=built_bam.shell_command,
                        input_files={f"bam_{i}": p for i, p in enumerate(rna_bams, 1)},
                        outputs=built_bam.outputs,
                        required_binaries=built_bam.required_binaries,
                        resources=ResourceSpec(cpus=8, memory_gb=16, disk_gb=100),
                        notes=f"Merge per-timepoint {spec.display_name} RNA BAMs across {format_plus(tps)}.",
                    )
                )
                merged_arts["tumor_rna_bam"] = bam_step.outputs["tumor_rna_bam"]
                joint_deps.append(bam_step.step_id)
            joint_src = normalize_data_source(data_source or "+".join(sub_sources))
            return merged_arts, joint_deps, spec.display_name, joint_src, "pipeline_output", spec, ""

        ok, err = _check_case_inputs_for_stage1(spec, self.case, tps, seq)
        if not ok:
            return None, [], spec.display_name, data_source, "", spec, err

        sid = _slug(f"s1_{spec.id}_{format_plus(tps)}_{format_plus(seq)}")
        built = build_stage1_command(
            spec,
            step_id=sid,
            case=self.case,
            timepoints=tps,
            sequencing=seq,
            out_dir=self.out_dir,
            profile=profile,
            params=params,
            site=self.site,
            experiment_name=self.experiment.name,
        )
        in_files: dict[str, str] = {}
        for role in ("tumor_dna", "normal_dna", "tumor_rna", "normal_rna"):
            for idx, ds in enumerate(self.case.datasets_for(tps, role, seq), 1):
                if ds.primary_path:
                    in_files[f"{role}_{ds.sequencing}_{idx}"] = ds.primary_path
        stage_name = "end_to_end" if spec.category == "tsa_end_to_end" else "genomics"
        step = self._add_step(
            PlannedStep(
                step_id=sid,
                stage=stage_name,
                pipeline_id=spec.id,
                display_name=spec.display_name,
                engine=spec.engine,
                timepoints=tps,
                sequencing=seq,
                depends_on=(),
                command=built.command,
                shell_command=built.shell_command,
                input_files=in_files,
                outputs=built.outputs,
                generated_files=built.generated_files,
                required_binaries=built.required_binaries,
                resources=spec.resources,
                container_image=spec.container_image,
                repo_url=spec.repo_url,
                notes=spec.notes,
                env=built.env,
            ),
            wdl_runner=str(params.get("wdl_runner") or ""),
        )
        resolved_src = normalize_data_source(data_source or self._dataset_data_source(tps, seq))
        return dict(step.outputs), [step.step_id], spec.display_name, resolved_src, "pipeline_output", spec, ""

    def plan_track(self, track: TrackSpec) -> None:
        tps = track.timepoints or self.case.sorted_timepoints()[:1] or ("T0",)
        seq = track.sequencing or self.case.available_sequencing_for(tps)
        profile = track.profile or self.experiment.profile
        mhc_pred = track.mhc_predictor or self.experiment.mhc_predictor
        cancer_type = track.cancer_type or self.case.cancer_type

        gen_raw = track.genomics.strip()
        src_raw = track.data_source.strip()
        orf_raw = track.orf_method.strip()
        epi_raw = track.epitope_method.strip()

        # Case A: Native end-to-end TSA pipeline
        is_native_epitope = epi_raw.lower() in {"", "native"} and not orf_raw
        if gen_raw and is_native_epitope:
            spec = resolve_pipeline_for_sequencing(gen_raw, seq)
            if spec.has_native_epitopes and "genomics" in spec.stages:
                arts, deps, _, resolved_src, src_kind, _, err = self._ensure_stage1(
                    genomics_name=gen_raw,
                    data_source=src_raw,
                    tps=tps,
                    seq=seq,
                    profile=profile,
                    params=track.params,
                    allow_joint_merge=False,
                )
                if err or arts is None:
                    self._skip(
                        tps=tps,
                        seq=seq,
                        genomics=spec.display_name,
                        orf_method=spec.default_orf_method,
                        epitope_method=spec.default_epitope_method,
                        reason=err,
                    )
                    return
                gen_label = spec.default_upstream_genomics or spec.display_name
                run_id = track.run_id or format_run_id(
                    genomics=gen_label,
                    data_source=resolved_src,
                    orf_method=spec.default_orf_method,
                    epitope_method=spec.default_epitope_method,
                    sequencing=seq,
                    timepoints=tps,
                )
                if spec.tsamerge_format and arts.get("tsa_output"):
                    meta_a = {"pipeline_id": spec.id, "engine": spec.engine}
                    eff_kind = track.source_kind or src_kind
                    if eff_kind:
                        meta_a["source_kind"] = eff_kind
                    self._register_run(
                        PlannedTSARun(
                            run_id=run_id,
                            sample_id=self.case.sample_id,
                            step_id=deps[0] if deps else "",
                            timepoints=tps,
                            sequencing=seq,
                            data_source=resolved_src,
                            genomics=gen_label,
                            orf_method=spec.default_orf_method,
                            epitope_method=spec.default_epitope_method,
                            format=spec.tsamerge_format,
                            file=arts["tsa_output"],
                            metadata_file=arts.get("metadata_file", ""),
                            cancer_type=cancer_type,
                            expression_source=_infer_expression_source(spec.default_orf_method, cancer_type),
                            metadata=meta_a,
                        )
                    )
                return

        # Case B: Composable Stage 1 -> Stage 2 -> Stage 3
        allow_joint_merge = True
        if gen_raw:
            try:
                tmp_spec = resolve_pipeline_for_sequencing(gen_raw, seq)
                if tmp_spec.has_native_epitopes and orf_raw.lower() in {"lens", "hmftools-neo"}:
                    allow_joint_merge = False
            except KeyError:
                pass

        arts, deps, gen_display, resolved_src, src_kind, gen_spec, err = self._ensure_stage1(
            genomics_name=gen_raw,
            data_source=src_raw,
            tps=tps,
            seq=seq,
            profile=profile,
            params=track.params,
            allow_joint_merge=allow_joint_merge,
        )
        if err or arts is None:
            self._skip(
                tps=tps,
                seq=seq,
                genomics=gen_display or gen_raw or src_raw,
                orf_method=orf_raw,
                epitope_method=epi_raw,
                reason=err,
            )
            return

        working_arts = dict(arts)
        working_deps = list(deps)
        if gen_spec is not None and gen_spec.id == "lens" and gen_spec.default_upstream_genomics:
            gen_display = gen_spec.default_upstream_genomics
        origin_slug = gen_display or resolved_src or "source"
        eff_source_kind = track.source_kind or src_kind

        orf_spec: PipelineSpec | None = None
        if orf_raw and orf_raw.lower() not in {"native", "none"}:
            orf_spec = get_pipeline(orf_raw)
            ok_orf_seq, orf_seq_err = orf_spec.supports_sequencing_set(seq)
            if not ok_orf_seq:
                self._skip(
                    tps=tps,
                    seq=seq,
                    genomics=gen_display,
                    orf_method=orf_spec.display_name,
                    epitope_method=epi_raw,
                    reason=orf_seq_err,
                )
                return
        elif gen_spec is not None and gen_spec.id == "nexus-exacto" and working_arts.get("exacto_tsv"):
            orf_spec = get_pipeline("exacto")

        epi_spec: PipelineSpec | None = None
        if epi_raw and epi_raw.lower() not in {"native", "tsamerge", "none"}:
            epi_spec = get_pipeline(epi_raw)
            ok_epi_seq, epi_seq_err = epi_spec.supports_sequencing_set(seq)
            if not ok_epi_seq:
                self._skip(
                    tps=tps,
                    seq=seq,
                    genomics=gen_display,
                    orf_method=orf_spec.display_name if orf_spec else orf_raw,
                    epitope_method=epi_spec.display_name,
                    reason=epi_seq_err,
                )
                return

        # Wire external report directly from precomputed_tsa if e.g. LENS -> Topiary or Exacto -> Topiary
        if orf_spec is not None and orf_spec.id in {"lens", "exacto", "pvactools"} and not (
            working_arts.get("lens_report") or working_arts.get("exacto_tsv") or working_arts.get("pvacseq_tsv")
        ):
            for pre in self.case.precomputed_tsa:
                if orf_spec.id == "lens" and pre.format in {"lens", "lens_report"}:
                    working_arts["lens_report"] = pre.file
                    break
                if orf_spec.id == "exacto" and pre.format in {"exacto_tsv", "exacto_proteoform_tsv"}:
                    working_arts["exacto_tsv"] = pre.file
                    break
                if orf_spec.id == "pvactools" and pre.metadata_file:
                    working_arts["pvacseq_tsv"] = pre.metadata_file
                    break

        needs_rna = (
            (orf_spec is not None and "tumor_rna_bam" in orf_spec.required_inputs and not working_arts.get("exacto_tsv"))
            or (epi_spec is not None and "tumor_rna_bam" in epi_spec.required_inputs)
        )
        if needs_rna:
            rna_bam, working_deps, rna_err = self._ensure_rna_bam(
                tps=tps,
                seq=seq,
                artifacts=working_arts,
                deps=working_deps,
                profile=profile,
            )
            if rna_err or not rna_bam:
                self._skip(
                    tps=tps,
                    seq=seq,
                    genomics=gen_display,
                    orf_method=orf_spec.display_name if orf_spec else orf_raw,
                    epitope_method=epi_spec.display_name if epi_spec else epi_raw,
                    reason=rna_err,
                )
                return
            working_arts["tumor_rna_bam"] = rna_bam
            if not src_raw:
                rna_srcs = [ds.data_source for ds in self.case.datasets_for(tps, "tumor_rna", seq) if ds.data_source]
                if rna_srcs:
                    resolved_src = normalize_data_source("+".join([p for p in (resolved_src, *rna_srcs) if p]))

        if orf_spec is not None and "somatic_vcf" in orf_spec.required_inputs and not working_arts.get("somatic_vcf"):
            self._skip(
                tps=tps,
                seq=seq,
                genomics=gen_display,
                orf_method=orf_spec.display_name,
                epitope_method=epi_spec.display_name if epi_spec else epi_raw,
                reason=f"{orf_spec.id} requires somatic_vcf, which {gen_display} did not materialize",
            )
            return
        if orf_spec is not None and orf_spec.id == "varcode+oncoref" and not cancer_type:
            self._skip(
                tps=tps,
                seq=seq,
                genomics=gen_display,
                orf_method=orf_spec.display_name,
                epitope_method=epi_spec.display_name if epi_spec else epi_raw,
                reason="varcode+oncoref requires cancer_type on PatientCase or TrackSpec",
            )
            return

        topiary_direct_orfs = {"varcode", "varcode+oncoref", "isovar"}
        skip_separate_stage2 = (
            epi_spec is not None
            and orf_spec is not None
            and (
                (epi_spec.id == "topiary" and orf_spec.id in topiary_direct_orfs)
                or (epi_spec.id == "vaxrank" and orf_spec.id == "isovar")
            )
        )
        stage1_already_made_orf = (
            orf_spec is not None
            and (
                (gen_spec is not None and orf_spec.id == gen_spec.id and bool(working_arts.get("tsa_output")))
                or (orf_spec.id == "lens" and bool(working_arts.get("lens_report")))
                or (orf_spec.id == "exacto" and bool(working_arts.get("exacto_tsv")))
            )
        )

        stage2_step: PlannedStep | None = None
        if orf_spec is not None and not skip_separate_stage2 and not stage1_already_made_orf:
            if orf_spec.id in {"varcode", "varcode+oncoref", "isovar", "exacto", "mopepgen", "ipepgen"}:
                s2_id = _slug(f"s2_{origin_slug}_{orf_spec.id}_{format_plus(tps)}_{format_plus(seq)}")
                built2: BuiltCommand = build_stage2_orf_command(
                    orf_spec,
                    step_id=s2_id,
                    case=self.case,
                    timepoints=tps,
                    sequencing=seq,
                    artifacts=working_arts,
                    out_dir=self.out_dir,
                    profile=profile,
                    cancer_type=cancer_type,
                    params=track.params,
                    site=self.site,
                    experiment_name=self.experiment.name,
                )
                s2_inputs = {
                    k: v
                    for k, v in working_arts.items()
                    if k in {"somatic_vcf", "germline_vcf", "sv_vcf", "tumor_rna_bam"} and v
                }
                stage2_step = self._add_step(
                    PlannedStep(
                        step_id=s2_id,
                        stage="orf",
                        pipeline_id=orf_spec.id,
                        display_name=orf_spec.display_name,
                        engine=orf_spec.engine,
                        timepoints=tps,
                        sequencing=seq,
                        depends_on=tuple(dict.fromkeys(working_deps)),
                        command=built2.command,
                        shell_command=built2.shell_command,
                        input_files=s2_inputs,
                        outputs=built2.outputs,
                        generated_files=built2.generated_files,
                        required_binaries=built2.required_binaries,
                        resources=orf_spec.resources,
                        container_image=orf_spec.container_image,
                        repo_url=orf_spec.repo_url,
                        notes=orf_spec.notes,
                        env=built2.env,
                    )
                )
                working_arts.update(stage2_step.outputs)
                working_deps = [stage2_step.step_id]

        if epi_spec is None:
            direct_s1_orf = (
                gen_spec is not None
                and "orf" in gen_spec.stages
                and bool(gen_spec.tsamerge_format)
                and bool(working_arts.get("tsa_output"))
                and bool(working_deps)
            )
            if (stage2_step is None or orf_spec is None) and not direct_s1_orf:
                self._skip(
                    tps=tps,
                    seq=seq,
                    genomics=gen_display,
                    orf_method=orf_raw,
                    epitope_method=epi_raw,
                    reason="Track requires either an epitope_method, an ORF method with tsamerge output, or a native TSA pipeline",
                )
                return
            epi_label = "tsamerge" if epi_raw.lower() in {"", "tsamerge"} else epi_raw
            eff_orf_spec = orf_spec if orf_spec is not None else gen_spec
            assert eff_orf_spec is not None
            eff_orf_name = eff_orf_spec.default_orf_method if (direct_s1_orf and stage2_step is None and gen_spec is not None and gen_spec.default_orf_method) else eff_orf_spec.display_name
            eff_step_id = stage2_step.step_id if stage2_step is not None else working_deps[0]
            run_id = track.run_id or format_run_id(
                genomics=gen_display,
                data_source=resolved_src,
                orf_method=eff_orf_name,
                epitope_method=epi_label,
                sequencing=seq,
                timepoints=tps,
            )
            tsa_fmt = "isovar_csv" if eff_orf_spec.id == "isovar" else eff_orf_spec.tsamerge_format
            if tsa_fmt and working_arts.get("tsa_output"):
                meta_s2 = {"pipeline_id": eff_orf_spec.id, "engine": eff_orf_spec.engine}
                if eff_source_kind:
                    meta_s2["source_kind"] = eff_source_kind
                self._register_run(
                    PlannedTSARun(
                        run_id=run_id,
                        sample_id=self.case.sample_id,
                        step_id=eff_step_id,
                        timepoints=tps,
                        sequencing=seq,
                        data_source=resolved_src,
                        genomics=gen_display,
                        orf_method=eff_orf_name,
                        epitope_method=epi_label,
                        format=tsa_fmt,
                        file=working_arts["tsa_output"],
                        cancer_type=cancer_type if eff_orf_spec.id == "varcode+oncoref" else "",
                        expression_source=_infer_expression_source(eff_orf_name, cancer_type),
                        metadata=meta_s2,
                    )
                )
            return

        if "somatic_vcf" in epi_spec.required_inputs and not working_arts.get("somatic_vcf"):
            self._skip(
                tps=tps,
                seq=seq,
                genomics=gen_display,
                orf_method=orf_spec.display_name if orf_spec else orf_raw,
                epitope_method=epi_spec.display_name,
                reason=f"{epi_spec.id} requires somatic_vcf, which {gen_display} did not materialize",
            )
            return
        if "vep_vcf" in epi_spec.required_inputs and not (working_arts.get("vep_vcf") or working_arts.get("somatic_vcf")):
            self._skip(
                tps=tps,
                seq=seq,
                genomics=gen_display,
                orf_method=orf_spec.display_name if orf_spec else orf_raw,
                epitope_method=epi_spec.display_name,
                reason=f"{epi_spec.id} requires a VEP/somatic VCF",
            )
            return

        # Automatically pre-filter VEP VCF to canonical/MANE coding CSQ entries for nf-core/epitopeprediction
        if epi_spec.id == "nf-core/epitopeprediction" and not working_arts.get("canon_vep_vcf"):
            src_vcf = working_arts.get("vep_vcf") or working_arts.get("somatic_vcf", "")
            if src_vcf:
                prep_sid = _slug(f"prep_canon_csq_{origin_slug}_{format_plus(tps)}_{format_plus(seq)}")
                built_prep = build_canonical_csq_prep_step(
                    step_id=prep_sid, input_vcf=src_vcf, out_dir=self.out_dir, site=self.site
                )
                prep_step = self._add_step(
                    PlannedStep(
                        step_id=prep_sid,
                        stage="prep",
                        pipeline_id="canonical-csq-filter",
                        display_name="Canonical CSQ filter",
                        engine="python",
                        timepoints=tps,
                        sequencing=seq,
                        depends_on=tuple(dict.fromkeys(working_deps)),
                        command=built_prep.command,
                        shell_command=built_prep.shell_command,
                        input_files={"vep_vcf": src_vcf},
                        outputs=built_prep.outputs,
                        required_binaries=built_prep.required_binaries,
                        resources=ResourceSpec(cpus=2, memory_gb=4, disk_gb=5),
                        notes="Pre-filter VEP CSQ to canonical/MANE protein-coding entries for epytope.",
                    )
                )
                working_arts["canon_vep_vcf"] = prep_step.outputs["canon_vep_vcf"]
                working_deps = [prep_step.step_id]

        # Automatically sanitize LENS v1.9+ reserved occurrence columns (e.g. candidate_id) before Topiary
        if (
            epi_spec.id == "topiary"
            and orf_spec is not None
            and orf_spec.id == "lens"
            and working_arts.get("lens_report")
            and not working_arts.get("sanitized_lens_report")
        ):
            src_lens = working_arts["lens_report"]
            prep_sid = _slug(f"prep_sanitize_lens_{origin_slug}_{format_plus(tps)}_{format_plus(seq)}")
            built_lens_prep = build_sanitize_lens_prep_step(
                step_id=prep_sid,
                input_lens=src_lens,
                out_dir=self.out_dir,
                site=self.site,
            )
            lens_prep_step = self._add_step(
                PlannedStep(
                    step_id=prep_sid,
                    stage="prep",
                    pipeline_id="sanitize-lens-for-topiary",
                    display_name="Sanitize LENS for Topiary",
                    engine="python",
                    timepoints=tps,
                    sequencing=seq,
                    depends_on=tuple(dict.fromkeys(working_deps)),
                    command=built_lens_prep.command,
                    shell_command=built_lens_prep.shell_command,
                    input_files={"lens_report": src_lens},
                    outputs=built_lens_prep.outputs,
                    required_binaries=built_lens_prep.required_binaries,
                    resources=ResourceSpec(cpus=1, memory_gb=2, disk_gb=2),
                    notes="Losslessly rename Topiary-reserved columns (e.g. candidate_id -> lens_candidate_id) in LENS v1.9+ reports.",
                )
            )
            working_arts["sanitized_lens_report"] = lens_prep_step.outputs["sanitized_lens_report"]
            working_deps = [lens_prep_step.step_id]

        orf_label = (
            orf_spec.display_name
            if orf_spec is not None
            else (epi_spec.default_orf_method or orf_raw or "varcode")
        )
        eff_topiary_mode = (
            str(track.params.get("output_mode") or self.experiment.topiary_output_mode or "fragments").strip().lower()
            if epi_spec.id == "topiary"
            else "fragments"
        )
        s3_id = _slug(f"s3_{origin_slug}_{orf_label}_{epi_spec.id}_{format_plus(tps)}_{format_plus(seq)}")
        if track.run_id and s3_id in self.steps:
            s3_id = _slug(f"s3_{track.run_id}")
        built3 = build_stage3_epitope_command(
            epi_spec,
            step_id=s3_id,
            case=self.case,
            timepoints=tps,
            sequencing=seq,
            artifacts=working_arts,
            out_dir=self.out_dir,
            orf_method=orf_label,
            mhc_predictor=mhc_pred,
            topiary_output_mode=eff_topiary_mode,
            cancer_type=cancer_type,
            data_source=resolved_src,
            genomics=gen_display,
            profile=profile,
            params=track.params,
            site=self.site,
            experiment_name=self.experiment.name,
        )
        s3_inputs = {
            k: v
            for k, v in working_arts.items()
            if k in {"somatic_vcf", "vep_vcf", "canon_vep_vcf", "germline_vcf", "sv_vcf", "tumor_rna_bam", "lens_report", "sanitized_lens_report", "exacto_tsv", "pvacseq_tsv", "orf_fragments"}
            and v
        }
        stage3_step = self._add_step(
            PlannedStep(
                step_id=s3_id,
                stage="epitope",
                pipeline_id=epi_spec.id,
                display_name=f"{epi_spec.display_name} ({orf_label})" if epi_spec.id == "topiary" else epi_spec.display_name,
                engine=epi_spec.engine,
                timepoints=tps,
                sequencing=seq,
                depends_on=tuple(dict.fromkeys(working_deps)),
                command=built3.command,
                shell_command=built3.shell_command,
                input_files=s3_inputs,
                outputs=built3.outputs,
                generated_files=built3.generated_files,
                required_binaries=built3.required_binaries,
                resources=epi_spec.resources,
                container_image=epi_spec.container_image,
                repo_url=epi_spec.repo_url,
                notes=epi_spec.notes,
                env=built3.env,
            )
        )
        eff_epi_display = (
            "tsamerge"
            if (epi_spec.id == "topiary" and eff_topiary_mode == "fragments_only")
            else epi_spec.display_name
        )
        eff_tsa_fmt = (
            "topiary_predictions"
            if (epi_spec.id == "topiary" and eff_topiary_mode == "predictions")
            else epi_spec.tsamerge_format
        )
        run_id = track.run_id or format_run_id(
            genomics=gen_display,
            data_source=resolved_src,
            orf_method=orf_label,
            epitope_method=eff_epi_display,
            sequencing=seq,
            timepoints=tps,
        )
        if eff_tsa_fmt and stage3_step.outputs.get("tsa_output"):
            meta: dict[str, str] = {"pipeline_id": epi_spec.id, "engine": epi_spec.engine}
            if eff_source_kind:
                meta["source_kind"] = eff_source_kind
            if epi_spec.id == "topiary":
                meta["topiary_output_mode"] = eff_topiary_mode
                if eff_topiary_mode != "fragments_only":
                    eff_meta_pred = mhc_pred
                    if (
                        orf_label.strip().lower() == "lens"
                        and str(track.params.get("external_policy") or "rescore") == "rescore"
                        and mhc_pred.strip().lower() == "mhcflurry"
                        and not track.params.get("allow_flank_predictor")
                    ):
                        eff_meta_pred = "mhcflurry-affinity"
                    meta["mhc_predictor"] = eff_meta_pred
            if classify_sequencing_modality(seq) != "unspecified":
                meta["sequencing_modality"] = classify_sequencing_modality(seq)
            min_gene_expr: float | None = None
            if epi_spec.id == "topiary":
                if "min_gene_expression" in track.params:
                    raw_mge = track.params["min_gene_expression"]
                    if raw_mge is not None and raw_mge is not False and str(raw_mge).strip() != "":
                        min_gene_expr = float(raw_mge)
                elif orf_label.lower() == "varcode+oncoref":
                    min_gene_expr = 1.0
            if self.experiment.benchmark_mode == "decoupled" and min_gene_expr is not None:
                meta["deferred_min_gene_expression"] = str(min_gene_expr)
                min_gene_expr = None
            self._register_run(
                PlannedTSARun(
                    run_id=run_id,
                    sample_id=self.case.sample_id,
                    step_id=stage3_step.step_id,
                    timepoints=tps,
                    sequencing=seq,
                    data_source=resolved_src,
                    genomics=gen_display,
                    orf_method=orf_label,
                    epitope_method=eff_epi_display,
                    format=eff_tsa_fmt,
                    file=stage3_step.outputs["tsa_output"],
                    metadata_file=stage3_step.outputs.get("metadata_file", ""),
                    cancer_type=cancer_type if orf_label.lower() == "varcode+oncoref" else "",
                    expression_source=_infer_expression_source(orf_label, cancer_type),
                    min_gene_expression=min_gene_expr,
                    metadata=meta,
                )
            )

    def _register_precomputed_tsa(self, pre: PrecomputedTSARun) -> None:
        meta = {**pre.metadata, "origin": "precomputed_tsa"}
        if pre.source_kind:
            meta["source_kind"] = pre.source_kind
        if pre.pipeline_version:
            meta["pipeline_version"] = pre.pipeline_version
        min_rna_depth = pre.min_rna_depth
        min_rna_vaf = pre.min_rna_vaf
        min_gene_expression = pre.min_gene_expression
        include_unfiltered = pre.include_unfiltered
        if self.experiment.benchmark_mode == "decoupled":
            if min_rna_depth is not None:
                meta["deferred_min_rna_depth"] = str(min_rna_depth)
                min_rna_depth = None
            if min_rna_vaf is not None:
                meta["deferred_min_rna_vaf"] = str(min_rna_vaf)
                min_rna_vaf = None
            if min_gene_expression is not None:
                meta["deferred_min_gene_expression"] = str(min_gene_expression)
                min_gene_expression = None
            if include_unfiltered is None:
                include_unfiltered = True
        self._register_run(
            PlannedTSARun(
                run_id=pre.run_id,
                sample_id=self.case.sample_id,
                step_id="",
                timepoints=pre.timepoints,
                sequencing=pre.sequencing,
                data_source=pre.data_source,
                genomics=pre.genomics,
                orf_method=pre.orf_method,
                epitope_method=pre.epitope_method,
                format=pre.format,
                file=pre.file,
                metadata_file=pre.metadata_file,
                cancer_type=pre.cancer_type,
                expression_source=pre.expression_source or _infer_expression_source(pre.orf_method, pre.cancer_type),
                min_rna_depth=min_rna_depth,
                min_rna_vaf=min_rna_vaf,
                min_gene_expression=min_gene_expression,
                include_unfiltered=include_unfiltered,
                precomputed=True,
                metadata=meta,
            )
        )

    def build(self) -> ExecutionPlan:
        # 1. Expand matrix specifications
        tp_groups = self.experiment.timepoint_groups or tuple((tp,) for tp in self.case.sorted_timepoints())
        if not tp_groups:
            tp_groups = (("T0",),)

        for tps in tp_groups:
            seq_groups = self.experiment.sequencing_groups
            if not seq_groups:
                avail = self.case.available_sequencing_for(tps)
                seq_groups = tuple((s,) for s in avail) if avail else ((),)

            for seq in seq_groups:
                for native_name in self.experiment.native_tsa_pipelines:
                    self.plan_track(
                        TrackSpec(
                            genomics=native_name,
                            timepoints=tps,
                            sequencing=seq,
                            mhc_predictor=self.experiment.mhc_predictor,
                            profile=self.experiment.profile,
                        )
                    )
                    if self.experiment.rescore_native_with_topiary:
                        native_spec = resolve_pipeline_for_sequencing(native_name, seq)
                        if native_spec.can_feed_topiary:
                            self.plan_track(
                                TrackSpec(
                                    genomics=native_name,
                                    orf_method=native_spec.id if native_spec.id == "lens" else native_spec.default_orf_method,
                                    epitope_method="topiary",
                                    timepoints=tps,
                                    sequencing=seq,
                                    mhc_predictor=self.experiment.mhc_predictor,
                                    profile=self.experiment.profile,
                                )
                            )

                orfs = self.experiment.orf_methods or ("",)
                epis = self.experiment.epitope_methods or ("",)
                for gen_name in self.experiment.genomics:
                    for orf_name in orfs:
                        for epi_name in epis:
                            self.plan_track(
                                TrackSpec(
                                    genomics=gen_name,
                                    orf_method=orf_name,
                                    epitope_method=epi_name,
                                    timepoints=tps,
                                    sequencing=seq,
                                    mhc_predictor=self.experiment.mhc_predictor,
                                    profile=self.experiment.profile,
                                )
                            )

        # 2. Plan explicit tracks
        for track in self.experiment.tracks:
            self.plan_track(track)

        # 3. Import pre-materialized TSA pipeline outputs (e.g. Exacto, LENS, pVACseq, ScanNeo2, nextNEOpi)
        if self.experiment.include_precomputed_tsa:
            for pre in self.case.precomputed_tsa:
                self._register_precomputed_tsa(pre)

        # 4. Stage-4 tsamerge finalization step
        tsamerge_sid = ""
        if self.experiment.run_tsamerge and self.tsa_runs:
            runs_json = self.out_dir / f"{self.case.sample_id}_tsamerge_runs.json"
            built_merge = build_tsamerge_command(
                case=self.case,
                experiment=self.experiment,
                runs_json_path=runs_json,
                out_dir=self.out_dir,
                site=self.site,
            )
            tsamerge_sid = _slug(f"s4_tsamerge_{self.case.sample_id}")
            dep_ids = tuple(dict.fromkeys(r.step_id for r in self.tsa_runs if r.step_id))
            merge_inputs = {"runs_json": str(runs_json)}
            if self.case.germline_vcf:
                merge_inputs["germline_vcf"] = self.case.germline_vcf
            for r in self.tsa_runs:
                if r.precomputed:
                    merge_inputs[f"pre_{r.run_id}"] = r.file
                else:
                    merge_inputs[f"run_{r.run_id}"] = r.file
            self._add_step(
                PlannedStep(
                    step_id=tsamerge_sid,
                    stage="tsamerge",
                    pipeline_id="tsamerge",
                    display_name="tsamerge",
                    engine="python",
                    timepoints=normalize_timepoints(tp for r in self.tsa_runs for tp in r.timepoints),
                    sequencing=normalize_sequencing(sq for r in self.tsa_runs for sq in r.sequencing),
                    depends_on=dep_ids,
                    command=built_merge.command,
                    shell_command=built_merge.shell_command,
                    input_files=merge_inputs,
                    outputs=built_merge.outputs,
                    required_binaries=built_merge.required_binaries,
                    resources=ResourceSpec(cpus=8, memory_gb=32, disk_gb=50),
                    repo_url="https://github.com/pirl-unc/tsamerge",
                    notes="Stage-4 harmonization, WT subtraction, germline marking, MHC rescoring, and relational provenance export.",
                    env=built_merge.env,
                )
            )

        # 4a/4b/4c. Decoupled RNA harmonization, multi-predictor prioritization sweep, and greedy panel selection
        rna_step: PlannedStep | None = None
        prio_step: PlannedStep | None = None
        if tsamerge_sid and (self.experiment.benchmark_mode == "decoupled" or self.experiment.prioritization is not None):
            merge_outs = self.steps[tsamerge_sid].outputs
            rna_sid = _slug(f"s4a_rna_harmonize_{self.case.sample_id}")
            built_rna = build_rna_harmonize_command(
                case=self.case,
                candidates_tsv=merge_outs["clean_peptides_tsv"],
                proteins_tsv=merge_outs["clean_proteins_tsv"],
                out_dir=self.out_dir,
                flank_length=self.experiment.tsamerge_flank_length,
                prioritization=self.experiment.prioritization,
                site=self.site,
            )
            rna_step = self._add_step(
                PlannedStep(
                    step_id=rna_sid,
                    stage="prioritize",
                    pipeline_id="tsarun-rna-harmonize",
                    display_name="tsarun rna-harmonize",
                    engine="python",
                    timepoints=self.steps[tsamerge_sid].timepoints,
                    sequencing=self.steps[tsamerge_sid].sequencing,
                    depends_on=(tsamerge_sid,),
                    command=built_rna.command,
                    shell_command=built_rna.shell_command,
                    input_files={
                        "candidates_tsv": merge_outs["clean_peptides_tsv"],
                        "proteins_tsv": merge_outs["clean_proteins_tsv"],
                        **(self.experiment.prioritization.rna_input_files() if self.experiment.prioritization else {}),
                    },
                    outputs=built_rna.outputs,
                    required_binaries=built_rna.required_binaries,
                    resources=ResourceSpec(cpus=2, memory_gb=8, disk_gb=10),
                    notes="Calibrate RNA read depth, annotate alt_tpm and OncoRef quantiles, and extract peptide flanks.",
                )
            )

        if tsamerge_sid and self.experiment.prioritization is not None:
            prio_in_tsv = (
                rna_step.outputs["rna_harmonized_tsv"]
                if rna_step is not None
                else self.steps[tsamerge_sid].outputs["clean_peptides_tsv"]
            )
            prio_dep = rna_step.step_id if rna_step is not None else tsamerge_sid
            prio_sid = _slug(f"s4b_prioritize_{self.case.sample_id}")
            prioritization = self.experiment.prioritization
            if self.experiment.tsamerge_flank_length == 0:
                prioritization = replace(
                    prioritization,
                    tier_a_predictors=tuple(dict.fromkeys(
                        "mhcflurry_no_flank" if name == "mhcflurry" else name
                        for name in prioritization.tier_a_predictors
                    )),
                )
            built_prio = build_prioritize_command(
                case=self.case,
                candidates_tsv=prio_in_tsv,
                prioritization=prioritization,
                out_dir=self.out_dir,
                site=self.site,
            )
            prio_step = self._add_step(
                PlannedStep(
                    step_id=prio_sid,
                    stage="prioritize",
                    pipeline_id="tsarun-prioritize",
                    display_name="tsarun prioritize",
                    engine="python",
                    timepoints=self.steps[tsamerge_sid].timepoints,
                    sequencing=self.steps[tsamerge_sid].sequencing,
                    depends_on=(prio_dep,),
                    command=built_prio.command,
                    shell_command=built_prio.shell_command,
                    input_files={"candidates_tsv": prio_in_tsv},
                    outputs=built_prio.outputs,
                    required_binaries=built_prio.required_binaries,
                    resources=ResourceSpec(cpus=8, memory_gb=32, disk_gb=30),
                    notes="Stage-4b two-tier checkpointed mhctools scoring and decoupled prioritization sweep.",
                )
            )

        if self.experiment.selection is not None and (prio_step is not None or tsamerge_sid):
            sel_src_step = prio_step if prio_step is not None else self.steps[tsamerge_sid]
            sel_in_tsv = (
                prio_step.outputs["prioritized_tsv"]
                if prio_step is not None
                else self.steps[tsamerge_sid].outputs["clean_peptides_tsv"]
            )
            sel_sid = _slug(f"s4c_select_{self.case.sample_id}")
            built_sel = build_select_command(
                case=self.case,
                candidates_tsv=sel_in_tsv,
                selection=self.experiment.selection,
                out_dir=self.out_dir,
                ms_truth_file=self.experiment.prioritization.ms_truth_file if self.experiment.prioritization else "",
                site=self.site,
            )
            self._add_step(
                PlannedStep(
                    step_id=sel_sid,
                    stage="select",
                    pipeline_id="tsarun-select",
                    display_name=f"tsarun select ({self.experiment.selection.strategy})",
                    engine="python",
                    timepoints=sel_src_step.timepoints,
                    sequencing=sel_src_step.sequencing,
                    depends_on=(sel_src_step.step_id,),
                    command=built_sel.command,
                    shell_command=built_sel.shell_command,
                    input_files={"candidates_tsv": sel_in_tsv},
                    outputs=built_sel.outputs,
                    required_binaries=built_sel.required_binaries,
                    resources=ResourceSpec(cpus=2, memory_gb=8, disk_gb=5),
                    notes="Stage-4c deterministic greedy vaccine panel selection and diversity scorecard export.",
                )
            )

        # 5. Stage-5 Immunopeptidomics MS Search & post-MS mutant verification / run attribution
        ms_search_step: PlannedStep | None = None
        if self.experiment.ms_search_pipeline:
            if not tsamerge_sid:
                self._skip(
                    tps=(),
                    seq=(),
                    genomics="",
                    orf_method="",
                    epitope_method=self.experiment.ms_search_pipeline,
                    reason="Stage-5 MS search requires a Stage-4 tsamerge custom proteome FASTA",
                )
            elif not self.case.ms_raw_files:
                self._skip(
                    tps=(),
                    seq=(),
                    genomics="",
                    orf_method="",
                    epitope_method=self.experiment.ms_search_pipeline,
                    reason="Stage-5 MS search requires PatientCase.ms_raw_files (.mzML/.raw/.d)",
                )
            else:
                ms_spec = get_pipeline(self.experiment.ms_search_pipeline)
                merge_outputs = self.steps[tsamerge_sid].outputs
                ms_sid = _slug(f"s5_{ms_spec.id}_{self.case.sample_id}")
                built_ms = build_immunopeptidomics_command(
                    ms_spec,
                    step_id=ms_sid,
                    case=self.case,
                    custom_fasta=merge_outputs["clean_proteins_fasta"],
                    ms_files=self.case.ms_raw_files,
                    out_dir=self.out_dir,
                    profile=self.experiment.profile,
                    params=self.experiment.ms_search_params,
                    site=self.site,
                    experiment_name=self.experiment.name,
                )
                ms_inputs = {
                    "custom_fasta": merge_outputs["clean_proteins_fasta"],
                    **{f"ms_raw_{i}": p for i, p in enumerate(self.case.ms_raw_files, 1)},
                }
                ms_search_step = self._add_step(
                    PlannedStep(
                        step_id=ms_sid,
                        stage="immunopeptidomics",
                        pipeline_id=ms_spec.id,
                        display_name=ms_spec.display_name,
                        engine=ms_spec.engine,
                        timepoints=self.steps[tsamerge_sid].timepoints,
                        sequencing=self.steps[tsamerge_sid].sequencing,
                        depends_on=(tsamerge_sid,),
                        command=built_ms.command,
                        shell_command=built_ms.shell_command,
                        input_files=ms_inputs,
                        outputs=built_ms.outputs,
                        generated_files=built_ms.generated_files,
                        required_binaries=built_ms.required_binaries,
                        resources=ms_spec.resources,
                        container_image=ms_spec.container_image,
                        repo_url=ms_spec.repo_url,
                        notes="Stage-5 HLA ligandome MS search against the tsamerge custom non-redundant proteome FASTA.",
                        env=built_ms.env,
                    )
                )

        if self.experiment.run_verify_ms:
            ms_input = (
                ms_search_step.outputs.get("ms_peptides_tsv", "")
                if ms_search_step is not None
                else self.case.ms_results
            )
            if not tsamerge_sid:
                self._skip(
                    tps=(),
                    seq=(),
                    genomics="",
                    orf_method="",
                    epitope_method="tsamerge-verify-ms",
                    reason="Stage-5 tsamerge verify-ms requires a Stage-4 tsamerge step",
                )
            elif not ms_input:
                self._skip(
                    tps=(),
                    seq=(),
                    genomics="",
                    orf_method="",
                    epitope_method="tsamerge-verify-ms",
                    reason="run_verify_ms=True requires PatientCase.ms_results or Stage-5 ms_search_pipeline + ms_raw_files",
                )
            else:
                merge_outputs = self.steps[tsamerge_sid].outputs
                verify_sid = _slug(f"s5_verify_ms_{self.case.sample_id}")
                built_verify = build_verify_ms_command(
                    case=self.case,
                    tsamerge_outputs=merge_outputs,
                    ms_results_path=ms_input,
                    out_dir=self.out_dir,
                    ms_sheet="" if ms_search_step is not None else self.case.ms_sheet,
                    exact_il=self.experiment.verify_ms_exact_il,
                    site=self.site,
                )
                verify_deps = (
                    (tsamerge_sid, ms_search_step.step_id)
                    if ms_search_step is not None
                    else (tsamerge_sid,)
                )
                self._add_step(
                    PlannedStep(
                        step_id=verify_sid,
                        stage="immunopeptidomics",
                        pipeline_id="tsamerge-verify-ms",
                        display_name="tsamerge verify-ms + attribution",
                        engine="python",
                        timepoints=self.steps[tsamerge_sid].timepoints,
                        sequencing=self.steps[tsamerge_sid].sequencing,
                        depends_on=verify_deps,
                        command=built_verify.command,
                        shell_command=built_verify.shell_command,
                        input_files={
                            "candidates": merge_outputs["clean_peptides_tsv"],
                            "runs_tsv": merge_outputs["runs_tsv"],
                            "ms_results": ms_input,
                        },
                        outputs=built_verify.outputs,
                        required_binaries=built_verify.required_binaries,
                        resources=ResourceSpec(cpus=4, memory_gb=16, disk_gb=10),
                        repo_url="https://github.com/pirl-unc/tsamerge",
                        notes="Stage-5 post-MS mutant-spanning QC, WT isoform artifact filtering, and MS hit attribution back to upstream tsamerge runs.",
                        env=built_verify.env,
                    )
                )

        return ExecutionPlan(
            sample_id=self.case.sample_id,
            experiment_name=self.experiment.name,
            out_dir=str(self.out_dir),
            steps=tuple(self.steps.values()),
            tsa_runs=tuple(self.tsa_runs),
            skipped=tuple(self.skipped),
            tsamerge_step_id=tsamerge_sid,
            site=self.site.to_dict() if self.site is not None else {},
            experiment_folder=self.experiment_folder,
        )


def plan_experiment(
    case: PatientCase,
    experiment: ExperimentSpec,
    *,
    out_dir: str | Path = "./tsarun_out",
    site: SiteConfig | None = None,
    experiment_folder: str = "",
    run_timestamp: datetime | None = None,
) -> ExecutionPlan:
    """Compile a :class:`PatientCase` and :class:`ExperimentSpec` into a deduplicated DAG :class:`ExecutionPlan`."""
    return _PlanBuilder(
        case,
        experiment,
        Path(out_dir),
        site=site,
        experiment_folder=experiment_folder,
        run_timestamp=run_timestamp,
    ).build()


def validate_plan_provenance(plan: ExecutionPlan, case: PatientCase | None = None) -> list[str]:
    """Audit provenance & DAG invariants on a compiled :class:`ExecutionPlan` before execution.

    Returns a list of human-readable provenance/DAG invariant violations (empty when airtight).
    """
    issues: list[str] = []
    step_by_id = plan.step_map()

    # 1. Acyclic DAG + valid depends_on references
    try:
        plan.topological_steps()
    except ValueError as exc:
        issues.append(str(exc))

    for step in plan.steps:
        for dep in step.depends_on:
            if dep not in step_by_id:
                issues.append(f"Step {step.step_id!r} depends on missing step {dep!r}")

    # 2. PlannedTSARun uniqueness, ID validity, step linkage, and semantic consistency
    seen_rids: set[str] = set()
    seen_sources: dict[tuple[str, str, str], str] = {}
    dna_only_orfs = {"varcode", "epytope", "varlociraptor"}
    rna_inherent_orfs = {"isovar", "exacto", "lens", "pvacfuse", "pvacsplice", "neofuse", "snaf", "scanneo2", "ipepgen"}

    for run in plan.tsa_runs:
        if not run.run_id or any(ch in run.run_id for ch in (",", ";", "=", " ", "\t")):
            issues.append(f"Invalid run_id {run.run_id!r} (must be non-empty and free of ',', ';', '=', whitespace)")
        if run.run_id in seen_rids:
            issues.append(f"Duplicate PlannedTSARun.run_id: {run.run_id!r}")
        seen_rids.add(run.run_id)

        if not run.timepoints:
            issues.append(f"Run {run.run_id!r} has empty timepoints")
        if not run.file or not run.format:
            issues.append(f"Run {run.run_id!r} requires non-empty file and format")

        src_key = (run.file, run.format, run.metadata_file)
        if src_key in seen_sources:
            issues.append(
                f"Duplicate input file/format mapped to multiple runs: {seen_sources[src_key]!r} and {run.run_id!r} -> {run.file}"
            )
        else:
            seen_sources[src_key] = run.run_id

        if not run.precomputed:
            if not run.step_id or run.step_id not in step_by_id:
                issues.append(f"Fresh run {run.run_id!r} references missing producing step {run.step_id!r}")
            else:
                prod = step_by_id[run.step_id]
                if run.file not in set(prod.outputs.values()):
                    issues.append(
                        f"Fresh run {run.run_id!r} file {run.file!r} is not a declared output of step {prod.step_id!r}"
                    )
                if prod.timepoints and run.timepoints != prod.timepoints:
                    issues.append(
                        f"Run {run.run_id!r} timepoints {run.timepoints} disagree with step {prod.step_id!r} {prod.timepoints}"
                    )
                if prod.sequencing and run.sequencing != prod.sequencing:
                    issues.append(
                        f"Run {run.run_id!r} sequencing {run.sequencing} disagrees with step {prod.step_id!r} {prod.sequencing}"
                    )

        # Semantic provenance sanity checks
        if run.metadata.get("source_kind") == "truthset" and run.genomics.lower() == "precomputed":
            issues.append(f"Truthset run {run.run_id!r} should leave genomics='' rather than bogus 'precomputed'")

        orf_low = run.orf_method.strip().lower()
        expr_low = run.expression_source.strip().lower()
        if orf_low == "varcode+oncoref" and not run.cancer_type:
            issues.append(f"Run {run.run_id!r} uses varcode+oncoref without cancer_type")
        if orf_low in dna_only_orfs and expr_low == "patient_rna":
            issues.append(f"Run {run.run_id!r} has DNA-only orf_method={run.orf_method!r} with expression_source='patient_rna'")
        if orf_low in rna_inherent_orfs and expr_low in {"none", "dna_only"}:
            issues.append(f"Run {run.run_id!r} has RNA-backed orf_method={run.orf_method!r} with expression_source={expr_low!r}")

    if case is not None and plan.sample_id != case.sample_id:
        issues.append(f"Plan sample_id {plan.sample_id!r} disagrees with case.sample_id {case.sample_id!r}")

    return issues
