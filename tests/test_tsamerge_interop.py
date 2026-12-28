"""End-to-end schema & live interoperability tests between tsarun manifests and tsamerge."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

from tsarun.planner import TSAMERGE_MANIFEST_FIELDS, plan_experiment
from tsarun.runners import write_script_bundle
from tsarun.schema import ExperimentSpec, PatientCase, PrioritizationSpec, TrackSpec


def _write_topiary_fragment_tsv(
    path: Path,
    *,
    gene: str,
    seq: str,
    orf_mode: str,
    gene_expression: str = "42.5",
    include_unexpressed: bool = False,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        f"#orf_method={orf_mode}",
        "#epitope_method=Topiary",
        "fragment_id\tsource_type\tsequence\tgene\teffect\tgene_expression\ttarget_intervals",
        f"frag_1\tvariant:snv\t{seq}\t{gene}\tp.V600E\t{gene_expression}\t[[5, 6]]",
    ]
    if include_unexpressed:
        rows.append("frag_0\tvariant:snv\tMAAAAKLLVVVVPP\tOR2T1\tp.A10V\t0.0\t[[4, 5]]")
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def _write_exacto_tsv(path: Path, *, gene: str, seq: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "proteoform_id\tgene_name\tsequence\tvariant_type\n"
        f"EX_1\t{gene}\t{seq}\tsnv\n",
        encoding="utf-8",
    )


def test_tsarun_manifest_schema_and_live_tsamerge_roundtrip(tmp_path: Path) -> None:
    case = PatientCase.from_dict(
        {
            "sample_id": "PT_INTEROP",
            "cancer_type": "SKCM",
            "hla_alleles": ["HLA-A*02:01"],
            "timepoints": {
                "T0": {
                    "artifacts": [
                        {
                            "genomics_pipeline": "Magnetar",
                            "data_source": "SMaHT_WGS+SMaHT_UW_Kinnex",
                            "source_kind": "pipeline_output",
                            "sequencing": ["ILMN", "PacBio"],
                            "somatic_vcf": "/data/t0.vcf.gz",
                            "tumor_rna_bam": "/data/t0_hybrid.bam",
                        },
                        {
                            "genomics_pipeline": "",
                            "data_source": "SMaHT_DAC_truthset",
                            "source_kind": "truthset",
                            "sequencing": ["ILMN"],
                            "somatic_vcf": "/data/t0_truthset.vcf.gz",
                        },
                    ]
                },
                "T1": {
                    "artifacts": [
                        {
                            "genomics_pipeline": "Magnetar",
                            "sequencing": ["ILMN", "PacBio"],
                            "somatic_vcf": "/data/t1.vcf.gz",
                            "tumor_rna_bam": "/data/t1_hybrid.bam",
                        }
                    ]
                },
            },
        }
    )
    exp = ExperimentSpec(
        name="interop",
        prioritization=PrioritizationSpec(
            transcript_translation_tsv="translation.tsv", translation_units="ln_compositional_regression_residual",
        ),
        tracks=(
            TrackSpec(run_id="truth_ilmn_varcode_t0", data_source="SMaHT_DAC_truthset", genomics="", orf_method="varcode", epitope_method="topiary", sequencing=("ILMN",), timepoints=("T0",)),
            TrackSpec(run_id="mag_hyb_varcode_t0", genomics="magnetar", orf_method="varcode", epitope_method="topiary", sequencing=("ILMN", "PacBio"), timepoints=("T0",)),
            TrackSpec(run_id="mag_hyb_oncoref_t0", genomics="magnetar", orf_method="varcode+oncoref", epitope_method="topiary", sequencing=("ILMN", "PacBio"), timepoints=("T0",)),
            TrackSpec(run_id="mag_hyb_isovar_t0", genomics="magnetar", orf_method="isovar", epitope_method="topiary", sequencing=("ILMN", "PacBio"), timepoints=("T0",)),
            TrackSpec(run_id="mag_hyb_exacto_t1", genomics="magnetar", orf_method="exacto", epitope_method="tsamerge", sequencing=("ILMN", "PacBio"), timepoints=("T1",)),
        ),
    )

    plan = plan_experiment(case, exp, out_dir=tmp_path)
    summary = write_script_bundle(plan, out_dir=tmp_path)

    # Validate JSON & TSV structure unconditionally
    manifest_json = json.loads(Path(summary.runs_json).read_text(encoding="utf-8"))
    assert manifest_json["sample_id"] == "PT_INTEROP"
    assert [r["run_id"] for r in manifest_json["runs"]] == [
        "truth_ilmn_varcode_t0",
        "mag_hyb_varcode_t0",
        "mag_hyb_oncoref_t0",
        "mag_hyb_isovar_t0",
        "mag_hyb_exacto_t1",
    ]
    assert manifest_json["runs"][0]["data_source"] == "SMaHT_DAC_truthset"
    assert manifest_json["runs"][0]["genomics"] == ""
    with Path(summary.runs_tsv).open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        assert tuple(reader.fieldnames or ()) == TSAMERGE_MANIFEST_FIELDS
        tsv_rows = list(reader)
    assert len(tsv_rows) == 5
    assert tsv_rows[0]["data_source"] == "SMaHT_DAC_truthset"
    assert tsv_rows[0]["genomics"] == ""
    assert tsv_rows[2]["cancer_type"] == "SKCM"
    assert tsv_rows[2]["expression_source"] == "oncoref:SKCM"
    assert tsv_rows[2]["min_gene_expression"] == "1.0"
    assert tsv_rows[4]["sequencing"] == "ILMN+PacBio"
    assert tsv_rows[4]["timepoints"] == "T1"

    # Populate synthetic materialized outputs matching the planned paths and verify live tsamerge ingestion
    # when sibling tsamerge checkout (or installed tsamerge) is available.
    sibling_tsamerge = Path(__file__).resolve().parent.parent.parent / "tsamerge"
    if sibling_tsamerge.is_dir() and str(sibling_tsamerge) not in sys.path:
        sys.path.insert(0, str(sibling_tsamerge))

    try:
        from tsamerge import load_runs_manifest, merge_sources  # type: ignore[import-not-found]
    except ImportError:
        return

    for run in plan.tsa_runs:
        fpath = Path(run.file)
        if run.format == "topiary_fragments":
            gene, seq = ("NRAS", "TAGQEEYSAMRDQYMRTG") if run.run_id == "truth_ilmn_varcode_t0" else ("BRAF", "IGDFGLATEKSRWSGSHQ")
            _write_topiary_fragment_tsv(
                fpath,
                gene=gene,
                seq=seq,
                orf_mode=run.orf_method,
                include_unexpressed=(run.orf_method.lower() == "varcode+oncoref"),
            )
        elif run.format == "exacto_tsv":
            _write_exacto_tsv(fpath, gene="TP53", seq="MCNSSCMGGMNRRPILTI")

    recs_json, runs_json = load_runs_manifest(summary.runs_json)
    recs_tsv, runs_tsv = load_runs_manifest(summary.runs_tsv)
    assert len(runs_json) == 5
    assert len(runs_tsv) == 5
    for run in [*runs_json, *runs_tsv]:
        assert run.metadata["post_merge_translation_units"] == "ln_compositional_regression_residual"
    assert len(recs_json) == 5
    assert [r.run_id for r in runs_json] == [r.run_id for r in runs_tsv]

    merged = merge_sources(recs_json, sample_id="PT_INTEROP", runs=runs_json)
    iso_t0_rna = merged.isolate_runs(timepoints=["T0"], orf_methods=["isovar"])
    assert len(iso_t0_rna.proteins) == 1
    iso_t1 = merged.isolate_runs(timepoints=["T1"], orf_methods=["Exacto"])
    assert len(iso_t1.proteins) == 1
    iso_truth = merged.isolate_runs(data_sources=["SMaHT_DAC_truthset"])
    assert [p.genes for p in iso_truth.proteins] == [("NRAS",)]
    cmp_rep = merged.compare_runs()
    assert "SMaHT_DAC_truthset" in cmp_rep.by_data_source
