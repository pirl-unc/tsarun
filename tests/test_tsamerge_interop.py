"""End-to-end schema & live interoperability tests between tsarun manifests and tsamerge."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

from tsarun.planner import TSAMERGE_MANIFEST_FIELDS, plan_experiment
from tsarun.runners import write_script_bundle
from tsarun.schema import ExperimentSpec, PatientCase, TrackSpec


def _write_topiary_fragment_tsv(path: Path, *, gene: str, seq: str, orf_mode: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"#orf_method={orf_mode}\n"
        f"#epitope_method=Topiary\n"
        "fragment_id\tsource_type\tsequence\tgene\teffect\tsomatic_intervals\n"
        f"frag_1\tvariant\t{seq}\t{gene}\tp.V600E\t5:6\n",
        encoding="utf-8",
    )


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
                            "sequencing": ["ILMN", "PacBio"],
                            "somatic_vcf": "/data/t0.vcf.gz",
                            "tumor_rna_bam": "/data/t0_hybrid.bam",
                        }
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
        tracks=(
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
        "mag_hyb_varcode_t0",
        "mag_hyb_oncoref_t0",
        "mag_hyb_isovar_t0",
        "mag_hyb_exacto_t1",
    ]
    with Path(summary.runs_tsv).open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        assert tuple(reader.fieldnames or ()) == TSAMERGE_MANIFEST_FIELDS
        tsv_rows = list(reader)
    assert len(tsv_rows) == 4
    assert tsv_rows[1]["cancer_type"] == "SKCM"
    assert tsv_rows[1]["expression_source"] == "oncoref:SKCM"
    assert tsv_rows[3]["sequencing"] == "ILMN+PacBio"
    assert tsv_rows[3]["timepoints"] == "T1"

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
            _write_topiary_fragment_tsv(fpath, gene="BRAF", seq="IGDFGLATEKSRWSGSHQ", orf_mode=run.orf_method)
        elif run.format == "exacto_tsv":
            _write_exacto_tsv(fpath, gene="TP53", seq="MCNSSCMGGMNRRPILTI")

    recs_json, runs_json = load_runs_manifest(summary.runs_json)
    recs_tsv, runs_tsv = load_runs_manifest(summary.runs_tsv)
    assert len(runs_json) == 4
    assert len(runs_tsv) == 4
    assert len(recs_json) == 4
    assert [r.run_id for r in runs_json] == [r.run_id for r in runs_tsv]

    merged = merge_sources(recs_json, sample_id="PT_INTEROP", runs=runs_json)
    iso_t0_rna = merged.isolate_runs(timepoints=["T0"], orf_methods=["isovar"])
    assert len(iso_t0_rna.proteins) == 1
    iso_t1 = merged.isolate_runs(timepoints=["T1"], orf_methods=["Exacto"])
    assert len(iso_t1.proteins) == 1
