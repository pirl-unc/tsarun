"""Command-line interface for ``tsarun``."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import yaml

from . import __version__
from .catalog import PipelineSpec, get_pipeline, list_pipelines
from .monitor import serve_dashboard
from .planner import plan_experiment
from .preflight import run_doctor, run_preflight
from .prioritize import (
    PRIORITIZATION_PRESETS,
    CheckpointedPredictorRunner,
    build_prioritization_sweep_reports,
    score_and_prioritize_candidates,
)
from .rna import (
    RNA_FILTER_PRESETS,
    TRANSLATION_UNITS,
    VALID_ONCOREF_QUANTILES,
    load_tsv_records,
    run_rna_harmonization,
    write_tsv_records,
)
from .runners import execute_local, execute_runplz, write_script_bundle
from .schedule import COMPUTE_TARGETS, build_compute_schedule
from .schema import ExperimentSpec, PatientCase, normalize_sequencing, normalize_timepoints
from .select import SELECTION_STRATEGIES, run_panel_selection
from .site import VALID_RUNPLZ_TARGETS, SiteConfig
from .sniff import sniff_cached_outputs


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
        fmt_cell = f"`{s.tsamerge_format}`" if s.tsamerge_format else "-"
        lines.append(
            f"| `{s.id}` | {s.category} | {', '.join(s.stages)} | `{s.engine}` "
            f"| {'/'.join(s.supported_sequencing)} | {'yes' if s.supports_hybrid else 'no'} "
            f"| {'yes' if s.supports_multi_timepoint else 'no'} "
            f"| {'yes' if s.has_native_epitopes else 'no'} "
            f"| {fmt_cell} | {s.repo_url} |"
        )
    return "\n".join(lines)


def _experiment_from_args(args: argparse.Namespace, *, site: SiteConfig | None = None) -> ExperimentSpec:
    if args.experiment:
        return ExperimentSpec.from_file(args.experiment)
    tp_groups = tuple(normalize_timepoints(x) for x in (args.timepoints or ()))
    seq_groups = tuple(normalize_sequencing(x) for x in (args.sequencing or ()))
    eff_profile = args.profile or (site.effective_container_profile() if site is not None else "singularity")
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
        profile=eff_profile,
        run_tsamerge=not args.no_tsamerge,
    )


def _load_site_from_args(args: argparse.Namespace) -> SiteConfig | None:
    site_spec = getattr(args, "site", None)
    if not site_spec:
        return None
    return SiteConfig.for_name_or_path(site_spec)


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


def _cmd_doctor(args: argparse.Namespace) -> int:
    report = run_doctor()
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
        return 0
    print(f"tsarun doctor (Python {report.python_version})")
    print("\nBinaries & Runtimes:")
    for c in report.checks:
        tag = "OK" if c.status == "ok" else c.status.upper()
        loc = f" ({c.path})" if c.path else ""
        print(f"  [{tag:7s}] {c.name:<20s} {c.detail}{loc}")
    print("\nPython Packages:")
    for p in report.python_packages:
        tag = "OK" if p.status == "ok" else "MISSING"
        print(f"  [{tag:7s}] {p.name:<20s} {p.detail}")
    return 0


def _load_case_from_args(args: argparse.Namespace) -> PatientCase:
    case = PatientCase.from_file(args.case)
    for cache_dir in getattr(args, "reuse_cache", None) or ():
        case = case.with_cached_outputs(cache_dir)
    return case


def _cmd_preflight(args: argparse.Namespace) -> int:
    site = _load_site_from_args(args)
    case = _load_case_from_args(args)
    experiment = _experiment_from_args(args, site=site)
    plan = plan_experiment(
        case,
        experiment,
        out_dir=Path(args.output_dir),
        site=site,
        experiment_folder=getattr(args, "experiment_folder", ""),
    )
    pf = run_preflight(plan, case, backend=args.backend, site=site)
    if args.json:
        print(json.dumps(pf.to_dict(), indent=2))
    else:
        site_tag = f", site={site.name}" if site is not None else ""
        print(f"tsarun preflight — {case.sample_id} ({experiment.name}) [backend={args.backend}{site_tag}]")
        print(f"Ready: {pf.ready} | Blockers: {len(pf.blockers)} | Warnings: {len(pf.warnings)}")
        for c in pf.checks:
            if c.status != "ok" or args.verbose:
                print(f"  [{c.status.upper():7s}] {c.name}: {c.detail}" + (f" ({c.path})" if c.path else ""))
    return 0 if pf.ready else 1


def _cmd_schedule(args: argparse.Namespace) -> int:
    site = _load_site_from_args(args)
    case = _load_case_from_args(args)
    experiment = _experiment_from_args(args, site=site)
    plan = plan_experiment(
        case,
        experiment,
        out_dir=Path(args.output_dir),
        site=site,
        experiment_folder=getattr(args, "experiment_folder", ""),
    )
    target = args.target or (site.effective_compute_target() if site is not None else experiment.compute_target)
    max_p = (
        args.max_parallel
        if args.max_parallel is not None
        else (site.max_parallel if site is not None and site.max_parallel is not None else experiment.max_parallel)
    )
    budget = (
        args.budget_usd
        if args.budget_usd is not None
        else (experiment.budget_usd if experiment.budget_usd is not None else (site.budget_usd if site else None))
    )
    sched = build_compute_schedule(plan, target=target, max_parallel=max_p, budget_usd=budget)
    if args.json:
        print(json.dumps(sched.to_dict(), indent=2))
    else:
        print(sched.to_markdown())
    return 0 if not sched.budget.over_budget else 1


def _cmd_plan_or_run(args: argparse.Namespace, *, execute: bool) -> int:
    site = _load_site_from_args(args)
    case = _load_case_from_args(args)
    experiment = _experiment_from_args(args, site=site)
    out_dir = Path(args.output_dir)
    plan = plan_experiment(
        case,
        experiment,
        out_dir=out_dir,
        site=site,
        experiment_folder=getattr(args, "experiment_folder", ""),
    )

    target = getattr(args, "target", None) or (
        site.effective_compute_target() if site is not None else experiment.compute_target
    )
    max_p = getattr(args, "max_parallel", None)
    eff_max_p = (
        max_p
        if max_p is not None
        else (site.max_parallel if site is not None and site.max_parallel is not None else experiment.max_parallel)
    )
    budget = getattr(args, "budget_usd", None)
    eff_budget = (
        budget
        if budget is not None
        else (experiment.budget_usd if experiment.budget_usd is not None else (site.budget_usd if site else None))
    )

    if not execute or args.backend == "script":
        summary = write_script_bundle(
            plan,
            out_dir=out_dir,
            case=case,
            target=target,
            max_parallel=eff_max_p,
            budget_usd=eff_budget,
            site=site,
        )
    elif args.backend == "local":
        summary = execute_local(
            plan,
            out_dir=out_dir,
            case=case,
            target=target,
            max_parallel=eff_max_p,
            budget_usd=eff_budget,
            resume=not args.no_resume,
            continue_on_error=not args.fail_fast if hasattr(args, "fail_fast") else experiment.continue_on_error,
            allow_partial_merge=bool(getattr(args, "allow_partial_merge", False) or experiment.allow_partial_merge),
            quiet=bool(getattr(args, "quiet", False)),
            site=site,
        )
    elif args.backend == "runplz":
        eff_runplz = getattr(args, "runplz_target", None) or (
            site.effective_runplz_target() if site is not None else "slurm"
        )
        summary = execute_runplz(
            plan,
            out_dir=out_dir,
            case=case,
            target_backend=eff_runplz,
            budget_usd=eff_budget,
            submit=args.submit,
            site=site,
            resume=not args.no_resume,
            continue_on_error=not args.fail_fast if hasattr(args, "fail_fast") else experiment.continue_on_error,
            allow_partial_merge=bool(getattr(args, "allow_partial_merge", False) or experiment.allow_partial_merge),
            max_parallel=eff_max_p,
            quiet=bool(getattr(args, "quiet", False)),
        )
    else:
        raise ValueError(f"Unknown backend {args.backend!r}")

    if args.json:
        print(json.dumps({"plan": plan.to_dict(), "execution": summary.to_dict()}, indent=2))
    else:
        print(f"Sample:        {plan.sample_id} ({plan.experiment_name})")
        if plan.experiment_folder:
            print(f"Folder:        {plan.experiment_folder}")
        if site is not None:
            print(f"Site Profile:  {site.name} ({site.provider})")
        print(f"Backend:       {summary.backend} (ok={summary.ok})")
        print(f"DAG steps:     {len(plan.steps)}")
        print(f"TSA runs:      {len(plan.tsa_runs)}")
        print(f"Skipped:       {len(plan.skipped)}")
        print(f"Compute Plan:  {summary.compute_plan_md}")
        print(f"Live Console:  {summary.dashboard_html}")
        print(f"DAG Markdown:  {summary.dag_md}")
        print(f"tsamerge JSON: {summary.runs_json}")
        if summary.report_md:
            print(f"Run Report:    {summary.report_md}")
    return 0 if summary.ok else 1


def _cmd_monitor(args: argparse.Namespace) -> int:
    root = Path(args.out_dir)
    if args.serve:
        serve_dashboard(root, host=args.host, port=args.port)
        return 0
    status_path = root / "status.json"
    if not status_path.is_file():
        print(f"No status.json found in {root}", file=sys.stderr)
        return 1
    data = json.loads(status_path.read_text(encoding="utf-8"))
    if args.json:
        print(json.dumps(data, indent=2))
        return 0
    c = data.get("counts") or {}
    b = data.get("budget") or {}
    print(f"tsarun status — {data.get('sample_id')} ({data.get('experiment_name')}): {str(data.get('state')).upper()}")
    print(
        f"Progress: {data.get('percent_complete', 0):.1f}% "
        f"(ok={c.get('succeeded', 0)}, cached={c.get('cached', 0)}, running={c.get('running', 0)}, "
        f"pending={c.get('pending', 0)}, failed={c.get('failed', 0)}, blocked={c.get('blocked', 0)})"
    )
    print(
        f"Elapsed: {data.get('elapsed_s', 0):.1f}s | ETA: {data.get('eta_s', 0):.1f}s | "
        f"Spend: ${b.get('actual_usd', 0):.3f} (est ${b.get('estimated_usd', 0):.2f})"
    )
    print(f"Dashboard HTML: {root / 'dashboard.html'}")
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    root = Path(args.out_dir)
    target = root / ("run_report.json" if args.json else "RUN_REPORT.md")
    if not target.is_file():
        print(f"No report found at {target}", file=sys.stderr)
        return 1
    print(target.read_text(encoding="utf-8"))
    return 0


def _cmd_sniff(args: argparse.Namespace) -> int:
    rep = sniff_cached_outputs(args.path, max_depth=args.max_depth, sample_id=args.sample_id or "")
    if args.write_case:
        case = rep.to_patient_case(
            sample_id=args.sample_id or "",
            cancer_type=args.cancer_type or "",
            timepoint=args.timepoint or "T0",
        )
        out_p = Path(args.write_case)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        if out_p.suffix.lower() == ".json":
            out_p.write_text(json.dumps(case.to_dict(), indent=2) + "\n", encoding="utf-8")
        else:
            out_p.write_text(yaml.safe_dump(case.to_dict(), sort_keys=False), encoding="utf-8")

    if args.format == "json" or args.json:
        print(json.dumps(rep.to_dict(), indent=2))
    elif args.format == "markdown":
        print(rep.to_markdown())
    else:
        headers = ("Pipeline", "Version", "Conf", "Engine", "Role/Format", "Sample", "Path")
        rows = [
            (
                a.pipeline_id,
                a.pipeline_version or "-",
                a.version_confidence,
                a.engine_version or "-",
                f"{a.artifact_role}:{a.tsamerge_format}" if a.tsamerge_format else a.artifact_role,
                a.sample_id or "-",
                Path(a.path).name,
            )
            for a in rep.artifacts
        ]
        widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)] if rows else [len(h) for h in headers]
        sep = "  "
        print(sep.join(h.ljust(widths[i]) for i, h in enumerate(headers)))
        print(sep.join("-" * widths[i] for i in range(len(headers))))
        for row in rows:
            print(sep.join(row[i].ljust(widths[i]) for i in range(len(headers))))
        print(
            f"\nIdentified: {len(rep.artifacts)} artifact(s) | Sanity warnings: {len(rep.sanity_warnings)} | "
            f"Unrecognized: {len(rep.unrecognized_files)}"
        )
        for w in rep.sanity_warnings:
            print(f"  [{w.severity.upper():7s}] {w.code}: {w.message} ({Path(w.path).name})")
        if args.write_case:
            print(f"Wrote discovered PatientCase manifest -> {args.write_case}")
    return 0


def _load_truth_peptides(path: str | None) -> list[str] | None:
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"MS truth file not found: {p}")
    lines = [ln.strip() for ln in p.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip() and not ln.startswith("#")]
    if not lines:
        return []
    if "\t" in lines[0] or "," in lines[0]:
        recs = load_tsv_records(p)
        return [
            str(r.get("peptide") or r.get("sequence") or "").strip().upper()
            for r in recs
            if str(r.get("peptide") or r.get("sequence") or "").strip()
        ]
    return [ln.split()[0].upper() for ln in lines if ln.upper() != "PEPTIDE"]


def _cmd_rna_harmonize(args: argparse.Namespace) -> int:
    out_tsv, cal_json, cal = run_rna_harmonization(
        args.candidates,
        args.output_dir,
        sample_id=args.sample_id or "",
        cancer_type=args.cancer_type or "",
        gene_tpm_tsv=args.gene_tpm or None,
        oncoref_tsv=args.oncoref_tsv or None,
        peptide_transcripts_tsv=args.peptide_transcripts,
        transcript_tpm_tsv=args.transcript_tpm,
        transcript_translation_tsv=args.transcript_translation,
        translation_units=args.translation_units,
        flagstat_path=args.flagstat or None,
        proteins_tsv=args.proteins or None,
        flank_length=args.flank_length,
    )
    payload = {
        "harmonized_tsv": str(out_tsv),
        "calibration_json": str(cal_json),
        "calibration": cal.to_dict(),
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"Harmonized TSV:   {out_tsv}")
        print(f"Calibration JSON: {cal_json}")
        print(
            f"Loci calibrated:  {cal.n_calibrated_loci} | "
            f"median_reads_per_tpm={cal.to_dict()['median_reads_per_tpm']} | "
            f"alt_reads>1 equiv alt_tpm={cal.to_dict()['alt_reads_gt1_equiv_alt_tpm']}"
        )
    return 0


def _cmd_prioritize(args: argparse.Namespace) -> int:
    rows = load_tsv_records(args.candidates)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sample_id = args.sample_id or Path(args.candidates).name.split(".")[0]
    alleles = [tok.strip() for tok in (args.alleles or "").split(",") if tok.strip()]

    predictor_status: dict[str, str] = {}
    if not args.skip_scoring:
        tier_a = [t.strip() for t in (args.tier_a or "").split(",") if t.strip()]
        tier_b = [t.strip() for t in (args.tier_b or "").split(",") if t.strip()]
        heavy = [t.strip() for t in (args.heavy or "").split(",") if t.strip()]
        if tier_a or tier_b or heavy:
            cache_dir = Path(args.cache_dir) if args.cache_dir else (out_dir / "predictor_cache")
            runner = CheckpointedPredictorRunner(cache_dir, min_cleavage_c_flank=args.min_cleavage_c_flank)
            rows, predictor_status = runner.run_two_tier_sweep(
                rows,
                alleles,
                tier_a_predictors=tier_a,
                tier_b_predictors=tier_b,
                heavy_predictors=heavy,
                tier_b_screen_pct=args.tier_b_screen_pct,
                heavy_screen_pct=args.heavy_screen_pct,
            )

    ranked = score_and_prioritize_candidates(
        rows,
        preset=args.preset,
        rna_gate=args.rna_gate,
        min_alt_tpm=args.min_alt_tpm,
        min_gene_tpm=args.min_gene_tpm,
        oncoref_quantile=args.oncoref_quantile,
        oncoref_min_tpm=args.oncoref_min_tpm,
        include_immunogenicity_tier=bool(args.include_immunogenicity_tier),
    )
    out_tsv = write_tsv_records(ranked, out_dir / f"{sample_id}_prioritized.tsv")
    ms_truth = _load_truth_peptides(args.ms_truth)
    reports = build_prioritization_sweep_reports(ranked, ms_truth_peptides=ms_truth, out_dir=out_dir)

    summary = {
        "sample_id": sample_id,
        "n_candidates": len(ranked),
        "n_pass_rna_gate": sum(1 for r in ranked if r.get("pass_rna_gate")),
        "n_pass_practical_100pct": sum(1 for r in ranked if r.get("pass_practical_100pct")),
        "prioritized_tsv": str(out_tsv),
        "predictor_status": predictor_status,
        "reports": sorted(k for k, v in reports.items() if v),
    }
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"Prioritized TSV:  {out_tsv} ({len(ranked)} candidates)")
        print(f"Pass RNA gate:    {summary['n_pass_rna_gate']}")
        print(f"Pass practical:   {summary['n_pass_practical_100pct']}")
        print(f"Sweep reports:    {', '.join(summary['reports'])}")
    return 0


def _cmd_select(args: argparse.Namespace) -> int:
    budgets = [int(tok.strip()) for tok in args.budgets.split(",") if tok.strip()]
    alleles = [tok.strip() for tok in (args.alleles or "").split(",") if tok.strip()]
    ms_truth = _load_truth_peptides(args.ms_truth)
    results = run_panel_selection(
        args.candidates,
        args.output_dir,
        budgets=budgets,
        strategy=args.strategy,
        alleles=alleles,
        per_allele_tsv=args.per_allele_scores or None,
        score_column=args.score_column,
        max_per_mutation=args.max_per_mutation,
        nonsnv_quota=args.nonsnv_quota,
        ms_truth_peptides=ms_truth,
    )
    payload = {
        str(k): {
            "tsv": str(tsv_p),
            "fasta": str(fa_p),
            "scorecard_json": str(sc_p),
            "scorecard": sc.to_dict(),
        }
        for k, (tsv_p, fa_p, sc_p, sc) in results.items()
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        for k, (tsv_p, fa_p, _sc_p, sc) in results.items():
            print(
                f"K={k} [{sc.strategy}]: {sc.n_selected} peptides, {sc.unique_mutations} unique muts, "
                f"H_HLA={sc.allele_entropy_bits:.2f} bits (min {sc.min_peptides_per_allele}/allele), "
                f"non-SNV={sc.nonsnv_fraction:.1%} -> {tsv_p} / {fa_p}"
            )
    return 0


def _add_plan_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--case", required=True, help="Patient/case manifest YAML or JSON")
    p.add_argument("--experiment", help="Experiment YAML/JSON (optional if passing inline flags)")
    p.add_argument(
        "--site",
        help="Unified execution site profile YAML/JSON (e.g. examples/sites/gcp.yaml) or shorthand (local, slurm)",
    )
    p.add_argument(
        "--reuse-cache",
        action="append",
        help="Directory of cached pipeline outputs to sniff and attach as precomputed_tsa (repeatable)",
    )
    p.add_argument("-o", "--output-dir", default="./tsarun_out", help="Output bundle directory")
    p.add_argument("--name", default="", help="Experiment name when using inline flags")
    p.add_argument(
        "--experiment-folder",
        default="",
        help="Optional explicit UTC folder name (YYYY-MM-DD-HHhMMmSSs-<slug>) to pin or resume GCS outputs",
    )
    p.add_argument("--timepoints", action="append", help="Timepoint group (repeatable, e.g. T0, T1, T0+T1)")
    p.add_argument("--sequencing", action="append", help="Sequencing group (repeatable, e.g. ILMN, PacBio, ILMN+PacBio)")
    p.add_argument("--genomics", action="append", help="Stage-1 genomics pipeline ID (repeatable)")
    p.add_argument("--orf", action="append", help="Stage-2 ORF/proteoform method (repeatable)")
    p.add_argument("--epitope", action="append", help="Stage-3 epitope selection method (repeatable)")
    p.add_argument("--native-tsa", action="append", help="Native end-to-end TSA pipeline ID (repeatable)")
    p.add_argument("--rescore-native-with-topiary", action="store_true", help="Also schedule Topiary rescoring over native TSA reports")
    p.add_argument("--mhc-predictor", default="mhcflurry", help="Default MHC predictor for Topiary/Vaxrank")
    p.add_argument("--profile", default=None, help="Container/workflow profile (singularity, docker, conda)")
    p.add_argument("--target", choices=sorted(COMPUTE_TARGETS.keys()), help="Compute target profile for scheduling & cost")
    p.add_argument("--max-parallel", type=int, help="Max concurrent steps per wave")
    p.add_argument("--budget-usd", type=float, help="Hard upper spend budget in USD")
    p.add_argument("--no-tsamerge", action="store_true", help="Omit final Stage-4 tsamerge step")
    p.add_argument("--json", action="store_true", help="Print JSON output")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tsarun",
        description="Meta-orchestrator, compute scheduler, live monitor, and upstream pipeline catalog feeding tsamerge.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_cat = sub.add_parser("catalog", help="List and filter registered upstream genomics & TSA pipelines")
    p_cat.add_argument("--stage", choices=("genomics", "orf", "epitope", "immunopeptidomics"))
    p_cat.add_argument("--engine")
    p_cat.add_argument("--category")
    p_cat.add_argument("--sequencing")
    p_cat.add_argument("--long-read", action="store_true")
    p_cat.add_argument("--short-read", action="store_true")
    p_cat.add_argument("--hybrid", action="store_true")
    p_cat.add_argument("--native-epitopes", action="store_true")
    p_cat.add_argument("--multi-timepoint", action="store_true")
    p_cat.add_argument("--format", choices=("table", "json", "markdown"), default="table")

    p_desc = sub.add_parser("describe", help="Show full details for one registered pipeline")
    p_desc.add_argument("pipeline")
    p_desc.add_argument("--json", action="store_true")

    p_doc = sub.add_parser("doctor", help="Check local bioinformatics binaries, Docker daemon, and Python packages")
    p_doc.add_argument("--json", action="store_true")

    p_pre = sub.add_parser("preflight", help="Audit inputs (existence, BGZF EOF, indexes) and required binaries before kickoff")
    _add_plan_args(p_pre)
    p_pre.add_argument("--backend", choices=("local", "script", "runplz"), default="local")
    p_pre.add_argument("-v", "--verbose", action="store_true")

    p_sched = sub.add_parser("schedule", help="Compute DAG wave schedule, critical path, and dollar budget estimate")
    _add_plan_args(p_sched)

    p_plan = sub.add_parser("plan", help="Compile a DAG execution plan, compute schedule, configs, and tsamerge manifest")
    _add_plan_args(p_plan)
    p_plan.set_defaults(backend="script")

    p_run = sub.add_parser("run", help="Plan and execute a workflow bundle with live monitoring and end-of-run QC report")
    _add_plan_args(p_run)
    p_run.add_argument("--backend", choices=("script", "local", "runplz"), default="script")
    p_run.add_argument("--no-resume", action="store_true", help="Re-run steps even if outputs already exist")
    p_run.add_argument("--fail-fast", action="store_true", help="Stop scheduling new steps on first failure")
    p_run.add_argument("--allow-partial-merge", action="store_true", help="Run tsamerge on succeeded tracks even if some tracks fail")
    p_run.add_argument("--quiet", action="store_true", help="Suppress live stderr progress stream")
    p_run.add_argument(
        "--runplz-target",
        choices=VALID_RUNPLZ_TARGETS,
        default=None,
        help="runplz target (local, slurm, gcp, aws, modal, brev, colab, ssh; defaults to --site or slurm)",
    )
    p_run.add_argument("--submit", action="store_true", help="Actually dispatch `runplz <target> runplz_app.py`")

    p_mon = sub.add_parser("monitor", help="Inspect live status.json or serve live HTML dashboard")
    p_mon.add_argument("out_dir")
    p_mon.add_argument("--serve", action="store_true", help="Serve dashboard.html and /status.json over local HTTP")
    p_mon.add_argument("--host", default="127.0.0.1")
    p_mon.add_argument("--port", type=int, default=8765)
    p_mon.add_argument("--json", action="store_true")

    p_rep = sub.add_parser("report", help="Print the end-of-run execution & failure forensic QC report")
    p_rep.add_argument("out_dir")
    p_rep.add_argument("--json", action="store_true")

    p_sniff = sub.add_parser(
        "sniff",
        help="Discover cached/generated pipeline outputs and sniff which pipeline & version produced them",
    )
    p_sniff.add_argument("path", help="File or directory tree containing cached pipeline outputs")
    p_sniff.add_argument("--sample-id", default="", help="Optional sample filter (e.g. COLO829)")
    p_sniff.add_argument("--cancer-type", default="", help="Cancer type to stamp if using --write-case")
    p_sniff.add_argument("--timepoint", default="T0", help="Default timepoint for discovered outputs (default: T0)")
    p_sniff.add_argument("--max-depth", type=int, default=5, help="Max directory recursion depth (default: 5)")
    p_sniff.add_argument("--write-case", default="", help="Optional YAML/JSON path to write a reusable PatientCase manifest")
    p_sniff.add_argument("--format", choices=("table", "markdown", "json"), default="table")
    p_sniff.add_argument("--json", action="store_true", help="Alias for --format json")

    p_rna = sub.add_parser(
        "rna-harmonize",
        help="Calibrate empirical RNA reads/TPM, annotate alt_tpm & OncoRef quantiles, and extend flanks",
    )
    p_rna.add_argument("--candidates", required=True, help="Unfiltered candidate peptides TSV(.gz)")
    p_rna.add_argument("-o", "--output-dir", required=True, help="Output directory")
    p_rna.add_argument("--sample-id", default="", help="Sample identifier prefix")
    p_rna.add_argument("--cancer-type", default="", help="Cancer type code for OncoRef reference quantiles")
    p_rna.add_argument("--gene-tpm", default="", help="Optional bulk gene TPM TSV")
    p_rna.add_argument("--oncoref-tsv", default="", help="Local gene_symbol and oncoref_p50/p60/p80/p90 TSV")
    p_rna.add_argument("--peptide-transcripts", help="Peptide/transcript_id TSV (defaults to candidates)")
    p_rna.add_argument("--transcript-tpm", help="Transcript TPM TSV with optional alt_tpm for allele-specific rates")
    p_rna.add_argument("--transcript-translation", help="Transcript translation TSV for Topiary 6.49+")
    p_rna.add_argument("--translation-units", choices=TRANSLATION_UNITS, help="Scale of transcript translation estimates")
    p_rna.add_argument("--flagstat", default="", help="Optional samtools flagstat QC output")
    p_rna.add_argument("--proteins", default="", help="Optional clean_proteins.tsv for 15-aa flank extension")
    p_rna.add_argument("--flank-length", type=int, default=15, help="Target N/C flank length (default: 15)")
    p_rna.add_argument("--json", action="store_true")

    p_prio = sub.add_parser(
        "prioritize",
        help="Run two-tier checkpointed mhctools scoring and decoupled prioritization sweep",
    )
    p_prio.add_argument("--candidates", required=True, help="Harmonized candidate peptides TSV(.gz)")
    p_prio.add_argument("-o", "--output-dir", required=True, help="Output directory")
    p_prio.add_argument("--sample-id", default="", help="Sample identifier prefix")
    p_prio.add_argument("--alleles", default="", help="Comma-separated patient MHC alleles")
    p_prio.add_argument("--preset", choices=PRIORITIZATION_PRESETS, default="practical_100pct")
    p_prio.add_argument("--rna-gate", choices=RNA_FILTER_PRESETS, default="patient_alt_tpm_025")
    p_prio.add_argument("--min-alt-tpm", type=float, default=0.25)
    p_prio.add_argument("--min-gene-tpm", type=float, default=0.0)
    p_prio.add_argument("--oncoref-quantile", choices=VALID_ONCOREF_QUANTILES, default="p80")
    p_prio.add_argument("--oncoref-min-tpm", type=float, default=2.0)
    p_prio.add_argument("--tier-a", default="", help="Comma-separated Tier-A predictors to score")
    p_prio.add_argument("--tier-b", default="", help="Comma-separated Tier-B predictors to score")
    p_prio.add_argument("--heavy", default="", help="Comma-separated heavy neural predictors to score")
    p_prio.add_argument("--tier-b-screen-pct", type=float, default=3.0)
    p_prio.add_argument("--heavy-screen-pct", type=float, default=1.0)
    p_prio.add_argument("--min-cleavage-c-flank", type=int, default=3)
    p_prio.add_argument("--include-immunogenicity-tier", action="store_true")
    p_prio.add_argument("--skip-scoring", action="store_true", help="Rank pre-scored candidate table directly")
    p_prio.add_argument("--cache-dir", default="", help="Per-predictor checkpoint cache directory")
    p_prio.add_argument("--ms-truth", default="", help="Optional MS-verified truth peptide list/TSV")
    p_prio.add_argument("--json", action="store_true")

    p_sel = sub.add_parser(
        "select",
        help="Select fixed-budget neoantigen panel(s) using greedy coverage strategies",
    )
    p_sel.add_argument("--candidates", required=True, help="Prioritized candidate peptides TSV(.gz)")
    p_sel.add_argument("-o", "--output-dir", required=True, help="Output directory")
    p_sel.add_argument("--strategy", choices=SELECTION_STRATEGIES, default="submodular_coverage")
    p_sel.add_argument("--budgets", default="50", help="Comma-separated panel budgets K (e.g. 20,50,100)")
    p_sel.add_argument("--alleles", default="", help="Comma-separated patient MHC alleles")
    p_sel.add_argument("--per-allele-scores", default="", help="Optional peptide x allele score TSV")
    p_sel.add_argument("--score-column", default="priority_score")
    p_sel.add_argument("--max-per-mutation", type=int, default=2)
    p_sel.add_argument("--nonsnv-quota", type=float, default=0.25)
    p_sel.add_argument("--ms-truth", default="", help="Optional MS-verified truth peptide list/TSV")
    p_sel.add_argument("--json", action="store_true")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "catalog":
        return _cmd_catalog(args)
    if args.command == "describe":
        return _cmd_describe(args)
    if args.command == "doctor":
        return _cmd_doctor(args)
    if args.command == "preflight":
        return _cmd_preflight(args)
    if args.command == "schedule":
        return _cmd_schedule(args)
    if args.command == "plan":
        return _cmd_plan_or_run(args, execute=False)
    if args.command == "run":
        return _cmd_plan_or_run(args, execute=True)
    if args.command == "monitor":
        return _cmd_monitor(args)
    if args.command == "report":
        return _cmd_report(args)
    if args.command == "sniff":
        return _cmd_sniff(args)
    if args.command == "rna-harmonize":
        return _cmd_rna_harmonize(args)
    if args.command == "prioritize":
        return _cmd_prioritize(args)
    if args.command == "select":
        return _cmd_select(args)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
