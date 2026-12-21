"""Command-line interface for ``tsarun``."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from . import __version__
from .catalog import PipelineSpec, get_pipeline, list_pipelines
from .planner import plan_experiment
from .runners import execute_local, execute_runplz, write_script_bundle
from .schema import ExperimentSpec, PatientCase, normalize_sequencing, normalize_timepoints


def _format_catalog_table(specs: Sequence[PipelineSpec]) -> str:
    headers = ("ID", "Category", "Stages", "Engine", "Sequencing", "Hybrid", "NativeEpi", "tsamerge")
    rows = [
        (
            s.id,
            s.category,
            ",".join(s.stages),
            s.engine,
            "/".join(s.supported_sequencing),
            "yes" if s.supports_hybrid else "no",
            "yes" if s.has_native_epitopes else "no",
            s.tsamerge_format or "-",
        )
        for s in specs
    ]
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)] if rows else [len(h) for h in headers]
    sep = "  "
    out = [
        sep.join(h.ljust(widths[i]) for i, h in enumerate(headers)),
        sep.join("-" * widths[i] for i in range(len(headers))),
    ]
    for row in rows:
        out.append(sep.join(row[i].ljust(widths[i]) for i in range(len(headers))))
    return "\n".join(out)


def _format_catalog_markdown(specs: Sequence[PipelineSpec]) -> str:
    lines = [
        "| Pipeline | Category | Stages | Engine | Sequencing | Hybrid | Multi-TP | Native Epitopes | `tsamerge` Format | Repo |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in specs:
        lines.append(
            f"| `{s.id}` | {s.category} | {', '.join(s.stages)} | `{s.engine}` "
            f"| {'/'.join(s.supported_sequencing)} | {'yes' if s.supports_hybrid else 'no'} "
            f"| {'yes' if s.supports_multi_timepoint else 'no'} "
            f"| {'yes' if s.has_native_epitopes else 'no'} "
            f"| `{s.tsamerge_format}` | {s.repo_url} |"
            if s.tsamerge_format
            else f"| `{s.id}` | {s.category} | {', '.join(s.stages)} | `{s.engine}` "
            f"| {'/'.join(s.supported_sequencing)} | {'yes' if s.supports_hybrid else 'no'} "
            f"| {'yes' if s.supports_multi_timepoint else 'no'} "
            f"| {'yes' if s.has_native_epitopes else 'no'} "
            f"| - | {s.repo_url} |"
        )
    return "\n".join(lines)


def _experiment_from_args(args: argparse.Namespace) -> ExperimentSpec:
    if args.experiment:
        return ExperimentSpec.from_file(args.experiment)
    tp_groups = tuple(normalize_timepoints(x) for x in (args.timepoints or ()))
    seq_groups = tuple(normalize_sequencing(x) for x in (args.sequencing or ()))
    return ExperimentSpec(
        name=args.name or "cli",
        timepoint_groups=tp_groups,
        sequencing_groups=seq_groups,
        genomics=tuple(args.genomics or ()),
        orf_methods=tuple(args.orf or ()),
        epitope_methods=tuple(args.epitope or ()),
        native_tsa_pipelines=tuple(args.native_tsa or ()),
        rescore_native_with_topiary=bool(args.rescore_native_with_topiary),
        mhc_predictor=args.mhc_predictor,
        profile=args.profile,
        run_tsamerge=not args.no_tsamerge,
    )


def _cmd_catalog(args: argparse.Namespace) -> int:
    specs = list_pipelines(
        stage=args.stage,
        engine=args.engine,
        category=args.category,
        sequencing=args.sequencing,
        long_read_only=args.long_read,
        short_read_only=args.short_read,
        hybrid_only=args.hybrid,
        native_epitopes_only=args.native_epitopes,
        multi_timepoint_only=args.multi_timepoint,
    )
    if args.format == "json":
        print(json.dumps([s.to_dict() for s in specs], indent=2))
    elif args.format == "markdown":
        print(_format_catalog_markdown(specs))
    else:
        print(_format_catalog_table(specs))
        print(f"\nTotal: {len(specs)} pipelines")
    return 0


def _cmd_describe(args: argparse.Namespace) -> int:
    spec = get_pipeline(args.pipeline)
    if args.json:
        print(json.dumps(spec.to_dict(), indent=2))
        return 0
    print(f"{spec.display_name} ({spec.id})")
    print(f"  Category:          {spec.category}")
    print(f"  Stages:            {', '.join(spec.stages)}")
    print(f"  Engine:            {spec.engine}")
    print(f"  Repository:        {spec.repo_url}")
    if spec.container_image:
        print(f"  Container:         {spec.container_image}")
    print(f"  Sequencing:        {'/'.join(spec.supported_sequencing)} (hybrid={spec.supports_hybrid}, multi-timepoint={spec.supports_multi_timepoint})")
    print(f"  Required inputs:   {', '.join(spec.required_inputs) or 'none'}")
    print(f"  Produced outputs:  {', '.join(spec.produced_artifacts) or 'none'}")
    print(f"  Native epitopes:   {spec.has_native_epitopes} | Can feed Topiary: {spec.can_feed_topiary}")
    print(f"  tsamerge format:   {spec.tsamerge_format or '-'}")
    print(f"  Resources:         {spec.resources.cpus} CPU, {spec.resources.memory_gb} GB RAM, {spec.resources.disk_gb} GB disk" + (f", GPU={spec.resources.gpu}" if spec.resources.gpu else ""))
    print(f"  Summary:           {spec.summary}")
    if spec.notes:
        print(f"  Notes:             {spec.notes}")
    return 0


def _cmd_plan_or_run(args: argparse.Namespace, *, execute: bool) -> int:
    case = PatientCase.from_file(args.case)
    experiment = _experiment_from_args(args)
    out_dir = Path(args.output_dir)
    plan = plan_experiment(case, experiment, out_dir=out_dir)

    if not execute or args.backend == "script":
        summary = write_script_bundle(plan, out_dir=out_dir)
    elif args.backend == "local":
        summary = execute_local(plan, out_dir=out_dir, resume=not args.no_resume)
    elif args.backend == "runplz":
        summary = execute_runplz(
            plan,
            out_dir=out_dir,
            target_backend=args.runplz_target,
            submit=args.submit,
        )
    else:
        raise ValueError(f"Unknown backend {args.backend!r}")

    if args.json:
        print(json.dumps({"plan": plan.to_dict(), "execution": summary.to_dict()}, indent=2))
    else:
        print(f"Sample:        {plan.sample_id} ({plan.experiment_name})")
        print(f"Backend:       {summary.backend}")
        print(f"DAG steps:     {len(plan.steps)}")
        print(f"TSA runs:      {len(plan.tsa_runs)}")
        print(f"Skipped:       {len(plan.skipped)}")
        print(f"Plan JSON:     {summary.plan_json}")
        print(f"DAG Markdown:  {summary.dag_md}")
        print(f"Master script: {summary.master_script}")
        print(f"runplz app:    {summary.runplz_script}")
        print(f"tsamerge JSON: {summary.runs_json}")
        print(f"tsamerge TSV:  {summary.runs_tsv}")
    return 0 if summary.ok else 1


def _add_plan_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--case", required=True, help="Patient/case manifest YAML or JSON")
    p.add_argument("--experiment", help="Experiment YAML/JSON (optional if passing inline flags)")
    p.add_argument("-o", "--output-dir", default="./tsarun_out", help="Output bundle directory")
    p.add_argument("--name", default="", help="Experiment name when using inline flags")
    p.add_argument("--timepoints", action="append", help="Timepoint group (repeatable, e.g. T0, T1, T0+T1)")
    p.add_argument("--sequencing", action="append", help="Sequencing group (repeatable, e.g. ILMN, PacBio, ILMN+PacBio)")
    p.add_argument("--genomics", action="append", help="Stage-1 genomics pipeline ID (repeatable)")
    p.add_argument("--orf", action="append", help="Stage-2 ORF/proteoform method (repeatable)")
    p.add_argument("--epitope", action="append", help="Stage-3 epitope selection method (repeatable)")
    p.add_argument("--native-tsa", action="append", help="Native end-to-end TSA pipeline ID (repeatable)")
    p.add_argument("--rescore-native-with-topiary", action="store_true", help="Also schedule Topiary rescoring over native TSA reports")
    p.add_argument("--mhc-predictor", default="mhcflurry", help="Default MHC predictor for Topiary/Vaxrank")
    p.add_argument("--profile", default="singularity", help="Container/workflow profile (singularity, docker, conda)")
    p.add_argument("--no-tsamerge", action="store_true", help="Omit final Stage-4 tsamerge step")
    p.add_argument("--json", action="store_true", help="Print JSON output")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tsarun",
        description="Meta-orchestrator and upstream pipeline catalog for short-read, long-read, and hybrid cancer genomics & TSA pipelines feeding tsamerge.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_cat = sub.add_parser("catalog", help="List and filter registered upstream genomics & TSA pipelines")
    p_cat.add_argument("--stage", choices=("genomics", "orf", "epitope"), help="Filter by stage")
    p_cat.add_argument("--engine", help="Filter by workflow engine (nextflow, snakemake, wdl, docker, python, runplz, raft)")
    p_cat.add_argument("--category", help="Filter by category (cancer_genomics, orf_proteoform, epitope_selection, tsa_end_to_end, immunogenicity)")
    p_cat.add_argument("--sequencing", help="Filter by sequencing modality (ILMN, PacBio, ONT, ILMN+PacBio, ILMN+ONT)")
    p_cat.add_argument("--long-read", action="store_true", help="Only pipelines supporting PacBio or ONT")
    p_cat.add_argument("--short-read", action="store_true", help="Only pipelines supporting Illumina (ILMN)")
    p_cat.add_argument("--hybrid", action="store_true", help="Only pipelines supporting hybrid short+long read inputs")
    p_cat.add_argument("--native-epitopes", action="store_true", help="Only pipelines producing epitopes without Topiary")
    p_cat.add_argument("--multi-timepoint", action="store_true", help="Only pipelines with native multi-timepoint support")
    p_cat.add_argument("--format", choices=("table", "json", "markdown"), default="table")

    p_desc = sub.add_parser("describe", help="Show full details for one registered pipeline")
    p_desc.add_argument("pipeline", help="Pipeline ID or alias (e.g. magnetar, lens, nf-core/pacsomatic, exacto)")
    p_desc.add_argument("--json", action="store_true")

    p_plan = sub.add_parser("plan", help="Compile a DAG execution plan, scripts, configs, and tsamerge runs manifest")
    _add_plan_args(p_plan)
    p_plan.set_defaults(backend="script")

    p_run = sub.add_parser("run", help="Plan and optionally execute a workflow bundle (default safe backend: script)")
    _add_plan_args(p_run)
    p_run.add_argument("--backend", choices=("script", "local", "runplz"), default="script")
    p_run.add_argument("--no-resume", action="store_true", help="Re-run steps even if outputs already exist (local backend)")
    p_run.add_argument("--runplz-target", default="slurm", help="runplz backend target (local, slurm, gcp, aws, modal, brev, colab, ssh)")
    p_run.add_argument("--submit", action="store_true", help="Actually invoke `runplz <target> runplz_app.py`")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "catalog":
        return _cmd_catalog(args)
    if args.command == "describe":
        return _cmd_describe(args)
    if args.command == "plan":
        return _cmd_plan_or_run(args, execute=False)
    if args.command == "run":
        return _cmd_plan_or_run(args, execute=True)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
