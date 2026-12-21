"""DAG planner and cross-wiring engine translating a case + experiment into runnable steps and a ``tsamerge`` manifest."""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .builders import (
    BuiltCommand,
    build_merge_bam_step,
    build_merge_vcf_step,
    build_stage1_command,
    build_stage2_orf_command,
    build_stage3_epitope_command,
    build_tsamerge_command,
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
    TrackSpec,
    classify_sequencing_modality,
    format_plus,
    normalize_sequencing,
    normalize_timepoints,
)

TSAMERGE_MANIFEST_FIELDS: tuple[str, ...] = (
    "run_id",
    "sample_id",
    "timepoints",
    "sequencing",
    "genomics",
    "orf_method",
    "epitope_method",
    "format",
    "file",
    "metadata_file",
    "cancer_type",
    "expression_source",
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
    outputs: dict[str, str] = field(default_factory=dict)
    generated_files: dict[str, str] = field(default_factory=dict)
    resources: ResourceSpec = ResourceSpec()
    container_image: str = ""
    repo_url: str = ""
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "stage": self.stage,
            "pipeline_id": self.pipeline_id,
            "display_name": self.display_name,
            "engine": self.engine,
            "timepoints": list(self.timepoints),
            "sequencing": list(self.sequencing),
            "depends_on": list(self.depends_on),
            "command": list(self.command),
            "shell_command": self.shell_command,
            "outputs": dict(self.outputs),
            "generated_files": sorted(self.generated_files.keys()),
            "resources": self.resources.to_dict(),
            "container_image": self.container_image,
            "repo_url": self.repo_url,
            "notes": self.notes,
        }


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
    metadata_file: str = ""
    cancer_type: str = ""
    expression_source: str = ""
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
            "genomics": self.genomics,
            "orf_method": self.orf_method,
            "epitope_method": self.epitope_method,
            "format": self.format,
            "file": str(entry["file"]),
            "metadata_file": str(entry.get("metadata_file", "")),
            "cancer_type": self.cancer_type,
            "expression_source": self.expression_source,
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

    def to_tsamerge_manifest(self, *, relative_to: Path | None = None) -> dict[str, Any]:
        """Return JSON-serializable manifest matching ``tsamerge.adapters.load_runs_manifest``."""
        return {
            "sample_id": self.sample_id,
            "runs": [r.to_tsamerge_entry(relative_to=relative_to) for r in self.tsa_runs],
        }

    def to_tsamerge_tsv(self, *, relative_to: Path | None = None) -> str:
        """Render ``runs.tsv`` matching ``tsamerge.adapters.load_runs_manifest``."""
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(TSAMERGE_MANIFEST_FIELDS), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for run in self.tsa_runs:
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
        return {
            "sample_id": self.sample_id,
            "experiment_name": self.experiment_name,
            "out_dir": self.out_dir,
            "steps": [s.to_dict() for s in self.topological_steps()],
            "tsa_runs": [r.to_tsamerge_entry() for r in self.tsa_runs],
            "skipped": [sk.to_dict() for sk in self.skipped],
            "tsamerge_step_id": self.tsamerge_step_id,
        }


def _slug(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in text.lower()).strip("_")


def _check_case_inputs_for_stage1(
    spec: PipelineSpec,
    case: PatientCase,
    timepoints: Sequence[str],
    sequencing: Sequence[str],
) -> tuple[bool, str]:
    """Validate that ``case`` has required sequencing streams (or pre-materialized artifacts) for ``spec``."""
    ok_seq, reason_seq = spec.supports_sequencing_set(sequencing)
    if not ok_seq:
        return False, reason_seq

    # Verify every requested sequencing technology is actually present for at least one dataset at these timepoints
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
    if low in {"isovar", "exacto", "lens", "hmftools-neo", "scanneo2", "snaf"}:
        return "patient_rna"
    if low in {"varcode+oncoref", "oncoref"}:
        return f"oncoref:{cancer_type}" if cancer_type else "oncoref"
    return "none"


class _PlanBuilder:
    """Stateful internal compiler ensuring step deduplication and strict skip auditing."""

    def __init__(self, case: PatientCase, experiment: ExperimentSpec, out_dir: Path) -> None:
        self.case = case
        self.experiment = experiment
        self.out_dir = out_dir
        self.steps: dict[str, PlannedStep] = {}
        self.tsa_runs: list[PlannedTSARun] = []
        self.seen_run_ids: set[str] = set()
        self.skipped: list[SkippedPlanItem] = []

    def _add_step(self, step: PlannedStep) -> PlannedStep:
        if step.step_id not in self.steps:
            self.steps[step.step_id] = step
        return self.steps[step.step_id]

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
                genomics=run.genomics,
                orf_method=run.orf_method,
                epitope_method=run.epitope_method,
                format=run.format,
                file=run.file,
                metadata_file=run.metadata_file,
                cancer_type=run.cancer_type,
                expression_source=run.expression_source,
                metadata=run.metadata,
            )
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
        """Ensure a materialized ``tumor_rna_bam`` exists (reusing Stage-1, existing BAM, companion RNA aligner, or ``samtools merge``)."""
        if artifacts.get("tumor_rna_bam"):
            return artifacts["tumor_rna_bam"], deps, ""

        rna_datasets = self.case.datasets_for(tps, "tumor_rna", seq)
        if not rna_datasets:
            return None, deps, f"No tumor_rna dataset available for {format_plus(seq)} at {format_plus(tps)}"

        bam_paths: list[str] = []
        new_deps = list(deps)
        for ds in rna_datasets:
            if ds.bam:
                bam_paths.append(ds.bam)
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
                        outputs=built.outputs,
                        generated_files=built.generated_files,
                        resources=rna_spec.resources,
                        container_image=rna_spec.container_image,
                        repo_url=rna_spec.repo_url,
                        notes="Companion RNA alignment inserted automatically for RNA-aware ORF/epitope step.",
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
                        outputs=built.outputs,
                        generated_files=built.generated_files,
                        resources=rna_spec.resources,
                        container_image=rna_spec.container_image,
                        repo_url=rna_spec.repo_url,
                        notes="Companion ONT transcriptome alignment inserted automatically.",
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
                outputs=built_merge.outputs,
                resources=ResourceSpec(cpus=8, memory_gb=16, disk_gb=80),
                notes="Merge multi-modality or multi-timepoint tumor RNA BAMs for joint RNA-aware ORF reconstruction.",
            )
        )
        return merge_step.outputs["tumor_rna_bam"], [merge_step.step_id], ""

    def _ensure_stage1(
        self,
        *,
        genomics_name: str,
        tps: tuple[str, ...],
        seq: tuple[str, ...],
        profile: str,
        params: dict[str, Any],
        allow_joint_merge: bool,
    ) -> tuple[dict[str, str] | None, list[str], str, PipelineSpec | None, str]:
        """Materialize (or reuse precomputed) Stage-1 genomics artifacts.

        Returns ``(artifacts_map, dep_step_ids, genomics_display_name, spec_or_none, error_reason)``.
        """
        # 1. Precomputed / pre-materialized artifacts already on PatientCase
        if genomics_name.lower() in {"", "precomputed", "existing", "artifacts"}:
            pre = self.case.find_materialized_artifacts(tps, seq)
            if pre is None:
                return None, [], "", None, f"No pre-materialized artifacts found for {format_plus(seq)} at {format_plus(tps)}"
            return pre.as_artifact_map(), [], pre.genomics_pipeline or "precomputed", None, ""

        spec = resolve_pipeline_for_sequencing(genomics_name, seq)

        # Check if case already has pre-materialized artifacts specifically for this genomics pipeline
        pre_match = self.case.find_materialized_artifacts(tps, seq, genomics_pipeline=spec.display_name)
        if pre_match is None:
            pre_match = self.case.find_materialized_artifacts(tps, seq, genomics_pipeline=spec.id)
        if pre_match is not None:
            return pre_match.as_artifact_map(), [], spec.display_name, spec, ""

        # 2. Multi-timepoint joint handling
        if len(tps) > 1 and not spec.supports_multi_timepoint:
            if not allow_joint_merge:
                return (
                    None,
                    [],
                    spec.display_name,
                    spec,
                    f"{spec.id} does not natively support joint multi-timepoint ({format_plus(tps)}) runs",
                )
            # Run Stage 1 per timepoint and merge somatic VCFs (+ RNA BAMs if present)
            sub_deps: list[str] = []
            somatic_vcfs: list[str] = []
            rna_bams: list[str] = []
            merged_arts: dict[str, str] = {}
            for single_tp in tps:
                sub_arts, deps_i, _, _, err_i = self._ensure_stage1(
                    genomics_name=genomics_name,
                    tps=(single_tp,),
                    seq=seq,
                    profile=profile,
                    params=params,
                    allow_joint_merge=False,
                )
                if err_i or sub_arts is None:
                    return None, [], spec.display_name, spec, err_i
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
                        outputs=built_vcf.outputs,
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
                        outputs=built_bam.outputs,
                        resources=ResourceSpec(cpus=8, memory_gb=16, disk_gb=100),
                        notes=f"Merge per-timepoint {spec.display_name} RNA BAMs across {format_plus(tps)}.",
                    )
                )
                merged_arts["tumor_rna_bam"] = bam_step.outputs["tumor_rna_bam"]
                joint_deps.append(bam_step.step_id)
            return merged_arts, joint_deps, spec.display_name, spec, ""

        # 3. Normal single-step Stage-1 validation & scheduling
        ok, err = _check_case_inputs_for_stage1(spec, self.case, tps, seq)
        if not ok:
            return None, [], spec.display_name, spec, err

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
        )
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
                outputs=built.outputs,
                generated_files=built.generated_files,
                resources=spec.resources,
                container_image=spec.container_image,
                repo_url=spec.repo_url,
                notes=spec.notes,
            )
        )
        return dict(step.outputs), [step.step_id], spec.display_name, spec, ""

    def plan_track(self, track: TrackSpec) -> None:
        tps = track.timepoints or self.case.sorted_timepoints()[:1] or ("T0",)
        seq = track.sequencing or self.case.available_sequencing_for(tps)
        profile = track.profile or self.experiment.profile
        mhc_pred = track.mhc_predictor or self.experiment.mhc_predictor
        cancer_type = track.cancer_type or self.case.cancer_type

        gen_raw = track.genomics.strip()
        orf_raw = track.orf_method.strip()
        epi_raw = track.epitope_method.strip()

        # Case A: Native end-to-end TSA pipeline (e.g. LENS native, nextNEOpi, nf-core/oncoanalyser, OpenVax)
        is_native_epitope = epi_raw.lower() in {"", "native"} and not orf_raw
        if gen_raw and is_native_epitope:
            spec = resolve_pipeline_for_sequencing(gen_raw, seq)
            if spec.has_native_epitopes and "genomics" in spec.stages:
                arts, deps, _, _, err = self._ensure_stage1(
                    genomics_name=gen_raw,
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
                    orf_method=spec.default_orf_method,
                    epitope_method=spec.default_epitope_method,
                    sequencing=seq,
                    timepoints=tps,
                )
                if spec.tsamerge_format and arts.get("tsa_output"):
                    self._register_run(
                        PlannedTSARun(
                            run_id=run_id,
                            sample_id=self.case.sample_id,
                            step_id=deps[0] if deps else "",
                            timepoints=tps,
                            sequencing=seq,
                            genomics=gen_label,
                            orf_method=spec.default_orf_method,
                            epitope_method=spec.default_epitope_method,
                            format=spec.tsamerge_format,
                            file=arts["tsa_output"],
                            metadata_file=arts.get("metadata_file", ""),
                            cancer_type=cancer_type,
                            expression_source=_infer_expression_source(spec.default_orf_method, cancer_type),
                            metadata={"pipeline_id": spec.id, "engine": spec.engine},
                        )
                    )
                return

        # Case B: Composable Stage 1 -> Stage 2 (ORF) -> Stage 3 (Epitope)
        # Step 1: Materialize Stage-1 genomics artifacts
        allow_joint_merge = not (
            gen_raw
            and resolve_pipeline_for_sequencing(gen_raw, seq).has_native_epitopes
            and orf_raw.lower() in {"lens", "hmftools-neo"}
        )
        arts, deps, gen_display, gen_spec, err = self._ensure_stage1(
            genomics_name=gen_raw,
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
                genomics=gen_display or gen_raw,
                orf_method=orf_raw,
                epitope_method=epi_raw,
                reason=err,
            )
            return

        working_arts = dict(arts)
        working_deps = list(deps)
        if gen_spec is not None and gen_spec.id == "lens" and gen_spec.default_upstream_genomics:
            gen_display = gen_spec.default_upstream_genomics

        # Step 2: Resolve ORF & Epitope specs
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

        # Determine if RNA BAM is needed and wire it (existing BAM, companion aligner, or hybrid merge)
        needs_rna = (
            (orf_spec is not None and "tumor_rna_bam" in orf_spec.required_inputs)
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

        # Check required somatic_vcf / vep_vcf / cancer_type inputs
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

        # Decide whether Topiary orchestrates Stage-2 directly (varcode, varcode+oncoref, isovar)
        # or sits downstream of an explicit Stage-2 step (exacto, mopepgen, lens, pvactools)
        topiary_direct_orfs = {"varcode", "varcode+oncoref", "isovar"}
        skip_separate_stage2 = (
            epi_spec is not None
            and epi_spec.id == "topiary"
            and orf_spec is not None
            and orf_spec.id in topiary_direct_orfs
        )

        # Also skip separate Stage-2 if Stage-1 already produced the exact external report (e.g. LENS -> Topiary)
        stage1_already_made_orf = (
            orf_spec is not None
            and gen_spec is not None
            and orf_spec.id == gen_spec.id
            and bool(working_arts.get("tsa_output"))
        )

        stage2_step: PlannedStep | None = None
        if orf_spec is not None and not skip_separate_stage2 and not stage1_already_made_orf:
            # Guard: only build Stage-2 for actual Stage-2 ORF tools
            if orf_spec.id in {"varcode", "varcode+oncoref", "isovar", "exacto", "mopepgen", "ipepgen"}:
                s2_id = _slug(f"s2_{gen_display}_{orf_spec.id}_{format_plus(tps)}_{format_plus(seq)}")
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
                )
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
                        outputs=built2.outputs,
                        generated_files=built2.generated_files,
                        resources=orf_spec.resources,
                        container_image=orf_spec.container_image,
                        repo_url=orf_spec.repo_url,
                        notes=orf_spec.notes,
                    )
                )
                working_arts.update(stage2_step.outputs)
                working_deps = [stage2_step.step_id]

        # Step 3: If no Stage-3 epitope selector (e.g. Exacto -> tsamerge, Isovar -> tsamerge, iPepGen -> tsamerge)
        if epi_spec is None:
            if stage2_step is None or orf_spec is None:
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
            run_id = track.run_id or format_run_id(
                genomics=gen_display,
                orf_method=orf_spec.display_name,
                epitope_method=epi_label,
                sequencing=seq,
                timepoints=tps,
            )
            if orf_spec.tsamerge_format and working_arts.get("tsa_output"):
                self._register_run(
                    PlannedTSARun(
                        run_id=run_id,
                        sample_id=self.case.sample_id,
                        step_id=stage2_step.step_id,
                        timepoints=tps,
                        sequencing=seq,
                        genomics=gen_display,
                        orf_method=orf_spec.display_name,
                        epitope_method=epi_label,
                        format=orf_spec.tsamerge_format,
                        file=working_arts["tsa_output"],
                        cancer_type=cancer_type if orf_spec.id == "varcode+oncoref" else "",
                        expression_source=_infer_expression_source(orf_spec.display_name, cancer_type),
                        metadata={"pipeline_id": orf_spec.id, "engine": orf_spec.engine},
                    )
                )
            return

        # Step 3b: Schedule Stage-3 epitope selection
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

        orf_label = (
            orf_spec.display_name
            if orf_spec is not None
            else (epi_spec.default_orf_method or orf_raw or "varcode")
        )
        s3_id = _slug(f"s3_{gen_display}_{orf_label}_{epi_spec.id}_{format_plus(tps)}_{format_plus(seq)}")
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
            cancer_type=cancer_type,
            profile=profile,
            params=track.params,
        )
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
                outputs=built3.outputs,
                generated_files=built3.generated_files,
                resources=epi_spec.resources,
                container_image=epi_spec.container_image,
                repo_url=epi_spec.repo_url,
                notes=epi_spec.notes,
            )
        )
        run_id = track.run_id or format_run_id(
            genomics=gen_display,
            orf_method=orf_label,
            epitope_method=epi_spec.display_name,
            sequencing=seq,
            timepoints=tps,
        )
        if epi_spec.tsamerge_format and stage3_step.outputs.get("tsa_output"):
            meta: dict[str, str] = {"pipeline_id": epi_spec.id, "engine": epi_spec.engine}
            if epi_spec.id == "topiary":
                meta["mhc_predictor"] = mhc_pred
            if classify_sequencing_modality(seq) != "unspecified":
                meta["sequencing_modality"] = classify_sequencing_modality(seq)
            self._register_run(
                PlannedTSARun(
                    run_id=run_id,
                    sample_id=self.case.sample_id,
                    step_id=stage3_step.step_id,
                    timepoints=tps,
                    sequencing=seq,
                    genomics=gen_display,
                    orf_method=orf_label,
                    epitope_method=epi_spec.display_name,
                    format=epi_spec.tsamerge_format,
                    file=stage3_step.outputs["tsa_output"],
                    metadata_file=stage3_step.outputs.get("metadata_file", ""),
                    cancer_type=cancer_type if orf_label.lower() == "varcode+oncoref" else "",
                    expression_source=_infer_expression_source(orf_label, cancer_type),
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
                # 1a. Native end-to-end TSA pipelines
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

                # 1b. Cross-wired Genomics x ORF x Epitope matrix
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

        # 3. Stage-4 tsamerge finalization step
        tsamerge_sid = ""
        if self.experiment.run_tsamerge and self.tsa_runs:
            runs_json = self.out_dir / f"{self.case.sample_id}_tsamerge_runs.json"
            built_merge = build_tsamerge_command(
                case=self.case,
                runs_json_path=runs_json,
                out_dir=self.out_dir,
                preset=self.experiment.tsamerge_preset,
                extra_args=self.experiment.tsamerge_extra_args,
            )
            tsamerge_sid = _slug(f"s4_tsamerge_{self.case.sample_id}")
            dep_ids = tuple(dict.fromkeys(r.step_id for r in self.tsa_runs if r.step_id))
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
                    outputs=built_merge.outputs,
                    resources=ResourceSpec(cpus=8, memory_gb=32, disk_gb=50),
                    repo_url="https://github.com/pirl-unc/tsamerge",
                    notes="Stage-4 harmonization, WT subtraction, MHC rescoring, and relational provenance export.",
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
        )


def plan_experiment(
    case: PatientCase,
    experiment: ExperimentSpec,
    *,
    out_dir: str | Path = "./tsarun_out",
) -> ExecutionPlan:
    """Compile a :class:`PatientCase` and :class:`ExperimentSpec` into a deduplicated DAG :class:`ExecutionPlan`."""
    return _PlanBuilder(case, experiment, Path(out_dir)).build()
