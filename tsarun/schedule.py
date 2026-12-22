"""Compute plan, DAG wave scheduler, critical path analysis, and cost/budget estimator for ``tsarun``.

Inspired by ``magnetar``'s speed-plan & budget tracking:
- Assigns every DAG node to a topological wave and simulates concurrency-bounded start/end windows.
- Computes critical path (longest dependency chain), slack per step, serial vs parallel wall-clock
  runtime, peak CPU/RAM/GPU demand per wave, and itemized dollar cost vs an optional ``budget_usd`` cap.
- Emits both machine-readable ``compute_plan.json`` and human-readable ``COMPUTE_PLAN.md``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .planner import ExecutionPlan, PlannedStep
from .schema import format_plus


@dataclass(frozen=True)
class ComputeTarget:
    """Hardware profile and hourly billing rate for a target compute backend."""

    id: str
    provider: str  # local, slurm, colab, gcp, aws, modal, brev
    vcpus: int
    memory_gb: int
    gpu: str = ""
    hourly_usd: float = 0.0
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


COMPUTE_TARGETS: dict[str, ComputeTarget] = {
    "local": ComputeTarget("local", "local", vcpus=12, memory_gb=32, hourly_usd=0.0, notes="Local workstation (no cloud spend)"),
    "slurm": ComputeTarget("slurm", "slurm", vcpus=16, memory_gb=64, hourly_usd=0.0, notes="Institutional HPC Slurm allocation"),
    "colab-highmem": ComputeTarget(
        "colab-highmem", "colab", vcpus=8, memory_gb=51, hourly_usd=0.18,
        notes="Colab CPU High-RAM (24h window, no GPU idle reaper; ideal for nextNEOpi / ScanNeo2)",
    ),
    "gcp-c3-standard-16": ComputeTarget("gcp-c3-standard-16", "gcp", vcpus=16, memory_gb=64, hourly_usd=0.79),
    "gcp-g2-l4": ComputeTarget("gcp-g2-l4", "gcp", vcpus=16, memory_gb=64, gpu="L4", hourly_usd=1.52),
    "gcp-a3-h100": ComputeTarget("gcp-a3-h100", "gcp", vcpus=26, memory_gb=234, gpu="H100", hourly_usd=11.06),
    "aws-c7i-4xlarge": ComputeTarget("aws-c7i-4xlarge", "aws", vcpus=16, memory_gb=32, hourly_usd=0.71),
    "modal-cpu-8": ComputeTarget("modal-cpu-8", "modal", vcpus=8, memory_gb=32, hourly_usd=0.38),
    "brev-l4": ComputeTarget("brev-l4", "brev", vcpus=8, memory_gb=32, gpu="L4", hourly_usd=1.10),
}

# Empirically calibrated baseline step durations (seconds) from real COLO829 / HCC1395 runs
_DEFAULT_STEP_DURATION_S: dict[str, float] = {
    "canonical-csq-filter": 3.0,
    "sanitize-lens-for-topiary": 3.0,
    "samtools-merge": 25.0,
    "bcftools-concat": 10.0,
    "varcode": 25.0,
    "varcode+oncoref": 35.0,
    "isovar": 90.0,
    "topiary": 75.0,
    "vaxrank": 120.0,
    "exacto": 1800.0,
    "mopepgen": 300.0,
    "ipepgen": 180.0,
    "pvactools": 1200.0,
    "nf-core/epitopeprediction": 900.0,
    "scanneo2": 5400.0,
    "snaf": 1800.0,
    "mupexi": 300.0,
    "neopredpipe": 300.0,
    "neofox": 300.0,
    "magnetar": 3420.0,
    "smaht-dac": 7200.0,
    "smaht-dac-rna": 3600.0,
    "openvax": 3600.0,
    "nexus-sr": 7200.0,
    "nexus-lr": 7200.0,
    "nexus-exacto": 7200.0,
    "immunonx": 10800.0,
    "nf-core/sarek": 7200.0,
    "nf-core/rnaseq": 3600.0,
    "nf-core/rnafusion": 3600.0,
    "nf-core/rnasplice": 3600.0,
    "nf-core/rnavar": 5400.0,
    "nf-core/viralrecon": 2400.0,
    "gatk4-mutect2-wdl": 5400.0,
    "neofuse": 3600.0,
    "integrate-neo": 1800.0,
    "seq2neo": 10800.0,
    "progeo-neo": 14400.0,
    "nf-core/mhcquant": 7200.0,
    "fragpipe": 5400.0,
    "nf-core/pacsomatic": 7200.0,
    "lrsomatic": 7200.0,
    "wf-somatic-variation": 5400.0,
    "wf-transcriptomes": 3600.0,
    "hifi-somatic-wdl": 7200.0,
    "varlociraptor": 5400.0,
    "pacbio-variants": 5400.0,
    "lens": 14400.0,
    "nextneopi": 28800.0,
    "nf-core/oncoanalyser": 10800.0,
    "nf-neoant": 14400.0,
    "neoqual-nf": 1800.0,
    "neodisc": 10800.0,
    "ptuneos": 7200.0,
    "egg": 7200.0,
    "dna-seq-neoantigen-prediction": 5400.0,
    "tsamerge": 120.0,
    "tsamerge-verify-ms": 30.0,
}


def _estimate_step_duration_s(step: PlannedStep) -> float:
    base = _DEFAULT_STEP_DURATION_S.get(step.pipeline_id, 600.0)
    # Scale Topiary/Isovar estimates sensibly by RNA BAM size when local file exists
    if step.pipeline_id in {"topiary", "isovar", "vaxrank"}:
        rna_path = step.input_files.get("tumor_rna_bam", "")
        if rna_path and Path(rna_path).is_file():
            mb = Path(rna_path).stat().st_size / (1024 * 1024)
            if mb > 2000:
                base = max(base, 1200.0)
            elif mb > 200:
                base = max(base, 360.0)
            elif mb < 30:
                base = min(base, 90.0)
        elif step.pipeline_id == "topiary" and "varcode" in step.display_name.lower():
            base = 40.0
        elif step.pipeline_id == "topiary" and "lens" in step.display_name.lower():
            base = 35.0
    if step.pipeline_id == "samtools-merge":
        total_mb = sum(
            Path(p).stat().st_size / (1024 * 1024)
            for p in step.input_files.values()
            if p and Path(p).is_file()
        )
        if total_mb > 0:
            base = max(15.0, min(600.0, total_mb * 0.08))
    return round(base, 1)


def _select_target_for_step(step: PlannedStep, default_target: str) -> ComputeTarget:
    if default_target in COMPUTE_TARGETS:
        chosen = COMPUTE_TARGETS[default_target]
        # Auto-upgrade GPU steps only when using cloud targets (not local/slurm)
        if chosen.provider == "gcp" and step.resources.gpu and not chosen.gpu:
            return COMPUTE_TARGETS["gcp-g2-l4"]
        return chosen
    if step.resources.gpu:
        return COMPUTE_TARGETS["gcp-g2-l4"]
    if step.pipeline_id in {"nextneopi", "scanneo2"}:
        return COMPUTE_TARGETS["colab-highmem"]
    return COMPUTE_TARGETS["local"]


@dataclass(frozen=True)
class ScheduledStep:
    """One DAG step enriched with wave assignment, critical path metrics, timing, and cost estimate."""

    step_id: str
    stage: str
    pipeline_id: str
    display_name: str
    engine: str
    wave: int
    depends_on: tuple[str, ...]
    target_id: str
    cpus: int
    memory_gb: int
    gpu: str
    estimated_duration_s: float
    earliest_start_s: float
    earliest_finish_s: float
    scheduled_start_s: float
    scheduled_end_s: float
    slack_s: float
    is_critical_path: bool
    hourly_usd: float
    estimated_usd: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class WaveSummary:
    """Aggregated schedule & resource envelope for one parallel execution wave."""

    wave: int
    step_ids: tuple[str, ...]
    scheduled_start_s: float
    scheduled_end_s: float
    wall_clock_s: float
    peak_cpus: int
    peak_memory_gb: int
    estimated_usd: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "wave": self.wave,
            "step_ids": list(self.step_ids),
            "scheduled_start_s": self.scheduled_start_s,
            "scheduled_end_s": self.scheduled_end_s,
            "wall_clock_s": self.wall_clock_s,
            "peak_cpus": self.peak_cpus,
            "peak_memory_gb": self.peak_memory_gb,
            "estimated_usd": self.estimated_usd,
        }


@dataclass(frozen=True)
class BudgetSummary:
    """Cost and budget guardrail summary for the entire compute plan."""

    target: str
    estimated_usd: float
    upper_bound_usd: float
    budget_usd: float | None
    over_budget: bool
    budget_utilization_pct: float | None
    cost_by_stage_usd: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ComputeSchedule:
    """Complete wave-scheduled compute plan with critical path, timeline, and budget."""

    sample_id: str
    experiment_name: str
    target: str
    max_parallel: int
    steps: tuple[ScheduledStep, ...]
    waves: tuple[WaveSummary, ...]
    critical_path: tuple[str, ...]
    serial_duration_s: float
    unbounded_wall_clock_s: float
    scheduled_wall_clock_s: float
    parallel_speedup: float
    budget: BudgetSummary

    def step_map(self) -> dict[str, ScheduledStep]:
        return {s.step_id: s for s in self.steps}

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "tsarun.compute_schedule.v1",
            "sample_id": self.sample_id,
            "experiment_name": self.experiment_name,
            "target": self.target,
            "max_parallel": self.max_parallel,
            "serial_duration_s": self.serial_duration_s,
            "unbounded_wall_clock_s": self.unbounded_wall_clock_s,
            "scheduled_wall_clock_s": self.scheduled_wall_clock_s,
            "parallel_speedup": self.parallel_speedup,
            "critical_path": list(self.critical_path),
            "budget": self.budget.to_dict(),
            "waves": [w.to_dict() for w in self.waves],
            "steps": [s.to_dict() for s in self.steps],
        }

    def to_markdown(self) -> str:
        """Render a crisp Magnetar-style Markdown compute plan, wave schedule, and budget report."""
        def _fmt_dur(sec: float) -> str:
            s = max(0, round(sec))
            h, rem = divmod(s, 3600)
            m, sc = divmod(rem, 60)
            return f"{h}h {m:02d}m {sc:02d}s" if h else (f"{m}m {sc:02d}s" if m else f"{sc}s")

        budget_line = (
            f"${self.budget.estimated_usd:.2f} est. (upper ${self.budget.upper_bound_usd:.2f}) / "
            f"cap ${self.budget.budget_usd:.2f} ({self.budget.budget_utilization_pct:.1f}%)"
            if self.budget.budget_usd is not None and self.budget.budget_utilization_pct is not None
            else f"${self.budget.estimated_usd:.2f} est. (upper ${self.budget.upper_bound_usd:.2f}, no cap set)"
        )
        lines = [
            f"# tsarun Compute Plan — {self.sample_id} ({self.experiment_name})",
            "",
            f"- **Compute Target:** `{self.target}` (max parallel workers: `{self.max_parallel}`)",
            f"- **Scheduled Wall-Clock:** `{_fmt_dur(self.scheduled_wall_clock_s)}` "
            f"(serial `{_fmt_dur(self.serial_duration_s)}`, speedup `{self.parallel_speedup:.2f}×`)",
            f"- **Critical Path ({len(self.critical_path)} steps):** `{' -> '.join(self.critical_path) or '-'}`",
            f"- **Budget:** {budget_line}" + (" — **OVER BUDGET WARNING**" if self.budget.over_budget else ""),
            "",
            "## Wave Schedule",
            "",
            "| Wave | Steps | Start -> End | Wall-Clock | Peak CPU | Peak RAM | Est. Cost |",
            "|---:|---|---|---:|---:|---:|---:|",
        ]
        for w in self.waves:
            lines.append(
                f"| {w.wave} | {', '.join(f'`{sid}`' for sid in w.step_ids)} "
                f"| {_fmt_dur(w.scheduled_start_s)} -> {_fmt_dur(w.scheduled_end_s)} "
                f"| {_fmt_dur(w.wall_clock_s)} | {w.peak_cpus} | {w.peak_memory_gb} GB | ${w.estimated_usd:.2f} |"
            )

        lines.extend(
            [
                "",
                "## Step-by-Step Schedule & Resource Budget",
                "",
                "| Wave | Step | Pipeline | Target | Est. Dur | Scheduled Window | Slack | Critical | Est. USD |",
                "|---:|---|---|---|---:|---|---:|:---:|---:|",
            ]
        )
        for st in self.steps:
            lines.append(
                f"| {st.wave} | `{st.step_id}` | {st.display_name} | `{st.target_id}` "
                f"| {_fmt_dur(st.estimated_duration_s)} "
                f"| {_fmt_dur(st.scheduled_start_s)} -> {_fmt_dur(st.scheduled_end_s)} "
                f"| {_fmt_dur(st.slack_s)} | {'YES' if st.is_critical_path else ''} | ${st.estimated_usd:.3f} |"
            )

        if self.budget.cost_by_stage_usd:
            lines.extend(["", "## Cost Breakdown by Stage", "", "| Stage | Est. USD |", "|---|---:|"])
            for stg, usd in sorted(self.budget.cost_by_stage_usd.items()):
                lines.append(f"| `{stg}` | ${usd:.3f} |")
        return "\n".join(lines) + "\n"


def build_compute_schedule(
    plan: ExecutionPlan,
    *,
    target: str = "local",
    max_parallel: int = 2,
    budget_usd: float | None = None,
    duration_overrides: Mapping[str, float] | None = None,
) -> ComputeSchedule:
    """Compile a wave schedule, critical path, and budget estimate for ``plan``."""
    topo = plan.topological_steps()
    by_id = {s.step_id: s for s in topo}
    overrides = dict(duration_overrides or {})
    max_p = max(1, int(max_parallel))

    # 1. Wave leveling & earliest-start / earliest-finish (unbounded parallelism)
    wave_of: dict[str, int] = {}
    dur_of: dict[str, float] = {}
    es_of: dict[str, float] = {}
    ef_of: dict[str, float] = {}

    for step in topo:
        deps = [d for d in step.depends_on if d in by_id]
        wave_of[step.step_id] = max((wave_of[d] + 1 for d in deps), default=0)
        d_s = float(overrides.get(step.step_id, _estimate_step_duration_s(step)))
        dur_of[step.step_id] = max(1.0, d_s)
        es = max((ef_of[d] for d in deps), default=0.0)
        es_of[step.step_id] = es
        ef_of[step.step_id] = es + dur_of[step.step_id]

    unbounded_wall = max(ef_of.values(), default=0.0)

    # 2. Backward pass: latest-start / latest-finish -> slack & critical path
    children: dict[str, list[str]] = {s.step_id: [] for s in topo}
    for step in topo:
        for d in step.depends_on:
            if d in children:
                children[d].append(step.step_id)

    lf_of: dict[str, float] = {}
    ls_of: dict[str, float] = {}
    for step in reversed(topo):
        sid = step.step_id
        lf = min((ls_of[c] for c in children[sid]), default=unbounded_wall)
        lf_of[sid] = lf
        ls_of[sid] = lf - dur_of[sid]

    critical_ids = [s.step_id for s in topo if abs(ls_of[s.step_id] - es_of[s.step_id]) < 1e-6]

    # 3. Concurrency-bounded list scheduling (longest-duration-first within ready set)
    worker_free_at: list[float] = [0.0] * max_p
    sched_start: dict[str, float] = {}
    sched_end: dict[str, float] = {}
    remaining = set(by_id.keys())

    while remaining:
        ready = [
            sid
            for sid in remaining
            if all(d in sched_end for d in by_id[sid].depends_on if d in by_id)
        ]
        ready.sort(key=lambda sid: (wave_of[sid], -dur_of[sid], sid))
        # Pick ready task that can start earliest given dependencies and worker slots
        worker_free_at.sort()
        chosen_sid = min(
            ready,
            key=lambda sid: (
                max(
                    worker_free_at[0],
                    max((sched_end[d] for d in by_id[sid].depends_on if d in by_id), default=0.0),
                ),
                -dur_of[sid],
                sid,
            ),
        )
        dep_ready = max((sched_end[d] for d in by_id[chosen_sid].depends_on if d in by_id), default=0.0)
        start_t = max(worker_free_at[0], dep_ready)
        end_t = start_t + dur_of[chosen_sid]
        worker_free_at[0] = end_t
        sched_start[chosen_sid] = round(start_t, 1)
        sched_end[chosen_sid] = round(end_t, 1)
        remaining.remove(chosen_sid)

    scheduled_wall = max(sched_end.values(), default=0.0)
    serial_total = sum(dur_of.values())
    speedup = round(serial_total / scheduled_wall, 2) if scheduled_wall > 0 else 1.0

    # 4. Build ScheduledStep list & cost breakdown
    sched_steps: list[ScheduledStep] = []
    cost_by_stage: dict[str, float] = {}
    total_usd = 0.0
    for step in topo:
        sid = step.step_id
        ct = _select_target_for_step(step, target)
        est_usd = round(ct.hourly_usd * (dur_of[sid] / 3600.0), 4)
        total_usd += est_usd
        cost_by_stage[step.stage] = round(cost_by_stage.get(step.stage, 0.0) + est_usd, 4)
        sched_steps.append(
            ScheduledStep(
                step_id=sid,
                stage=step.stage,
                pipeline_id=step.pipeline_id,
                display_name=step.display_name,
                engine=step.engine,
                wave=wave_of[sid],
                depends_on=step.depends_on,
                target_id=ct.id,
                cpus=step.resources.cpus,
                memory_gb=step.resources.memory_gb,
                gpu=step.resources.gpu or ct.gpu,
                estimated_duration_s=dur_of[sid],
                earliest_start_s=round(es_of[sid], 1),
                earliest_finish_s=round(ef_of[sid], 1),
                scheduled_start_s=sched_start[sid],
                scheduled_end_s=sched_end[sid],
                slack_s=round(max(0.0, ls_of[sid] - es_of[sid]), 1),
                is_critical_path=sid in critical_ids,
                hourly_usd=ct.hourly_usd,
                estimated_usd=est_usd,
            )
        )

    # 5. Wave summaries
    waves_grouped: dict[int, list[ScheduledStep]] = {}
    for st in sched_steps:
        waves_grouped.setdefault(st.wave, []).append(st)
    wave_summaries: list[WaveSummary] = []
    for w_idx in sorted(waves_grouped):
        grp = waves_grouped[w_idx]
        w_start = min(s.scheduled_start_s for s in grp)
        w_end = max(s.scheduled_end_s for s in grp)
        concurrent_slice = grp[:max_p]
        wave_summaries.append(
            WaveSummary(
                wave=w_idx,
                step_ids=tuple(s.step_id for s in grp),
                scheduled_start_s=round(w_start, 1),
                scheduled_end_s=round(w_end, 1),
                wall_clock_s=round(w_end - w_start, 1),
                peak_cpus=sum(s.cpus for s in concurrent_slice),
                peak_memory_gb=sum(s.memory_gb for s in concurrent_slice),
                estimated_usd=round(sum(s.estimated_usd for s in grp), 4),
            )
        )

    est_round = round(total_usd, 2)
    upper_round = round(total_usd * 1.25, 2)
    over_budget = budget_usd is not None and est_round > budget_usd
    util_pct = round(est_round / budget_usd * 100.0, 1) if (budget_usd is not None and budget_usd > 0) else None
    budget = BudgetSummary(
        target=target,
        estimated_usd=est_round,
        upper_bound_usd=upper_round,
        budget_usd=budget_usd,
        over_budget=over_budget,
        budget_utilization_pct=util_pct,
        cost_by_stage_usd=cost_by_stage,
    )

    return ComputeSchedule(
        sample_id=plan.sample_id,
        experiment_name=plan.experiment_name,
        target=target,
        max_parallel=max_p,
        steps=tuple(sched_steps),
        waves=tuple(wave_summaries),
        critical_path=tuple(critical_ids),
        serial_duration_s=round(serial_total, 1),
        unbounded_wall_clock_s=round(unbounded_wall, 1),
        scheduled_wall_clock_s=round(scheduled_wall, 1),
        parallel_speedup=speedup,
        budget=budget,
    )


def format_short_schedule_banner(schedule: ComputeSchedule) -> str:
    """Compact one-screen summary printed at run kickoff."""
    def _dur(sec: float) -> str:
        s = max(0, round(sec))
        m, sc = divmod(s, 60)
        h, m = divmod(m, 60)
        return f"{h}h{m:02d}m" if h else (f"{m}m{sc:02d}s" if m else f"{sc}s")

    lines = [
        f"=== Compute Plan: {schedule.sample_id} ({schedule.experiment_name}) ===",
        f"Target: {schedule.target} | Max Parallel: {schedule.max_parallel} | Waves: {len(schedule.waves)} | Steps: {len(schedule.steps)}",
        f"Wall-Clock Est: {_dur(schedule.scheduled_wall_clock_s)} (serial {_dur(schedule.serial_duration_s)}, {schedule.parallel_speedup:.2f}x) | "
        f"Budget: ${schedule.budget.estimated_usd:.2f}"
        + (f" / ${schedule.budget.budget_usd:.2f} cap" if schedule.budget.budget_usd is not None else " (local/uncapped)"),
        f"Critical Path: {format_plus(schedule.critical_path).replace('+', ' -> ') or '-'}",
    ]
    return "\n".join(lines)
