"""Tests for DAG planning, cross-wiring, deduplication, hybrid BAM merging, and multi-timepoint T0/T1/T0+T1 logic."""

from __future__ import annotations

from pathlib import Path

from tsarun.planner import plan_experiment
from tsarun.schema import ExperimentSpec, PatientCase, TrackSpec

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def test_full_example_cross_wire_and_pruning_audit(tmp_path: Path) -> None:
    case = PatientCase.from_file(EXAMPLES / "patient_longitudinal_multimodal.yaml")
    exp = ExperimentSpec.from_file(EXAMPLES / "experiment_cross_wire.yaml")
    plan = plan_experiment(case, exp, out_dir=tmp_path)

    # Topological ordering succeeds with zero cycles and puts tsamerge last
    topo = plan.topological_steps()
    assert topo[-1].stage == "tsamerge"
    pos = {s.step_id: idx for idx, s in enumerate(topo)}
    for step in topo:
        for dep in step.depends_on:
            assert pos[dep] < pos[step.step_id], f"{dep} must precede {step.step_id}"

    # Stage-1 Magnetar (ILMN, T0) runs ONCE even though varcode, varcode+oncoref, isovar, exacto all depend on it
    mag_ilmn_t0_steps = [
        s for s in topo if s.pipeline_id == "magnetar" and s.timepoints == ("T0",) and s.sequencing == ("ILMN",)
    ]
    assert len(mag_ilmn_t0_steps) == 1

    # Native LENS runs without Topiary (genomics=immunoNX, orf=LENS, epitope=LENS)
    lens_native = [r for r in plan.tsa_runs if r.orf_method == "LENS" and r.epitope_method == "LENS"]
    assert len(lens_native) == 2  # T0 and T1 ILMN (T0+T1 is skipped because LENS isn't natively multi-timepoint)
    assert all(r.genomics == "immunoNX" and r.format == "lens_report" for r in lens_native)

    # Optional explicit LENS -> Topiary rescoring track also exists and reuses the single LENS T0 step!
    lens_topiary = [r for r in plan.tsa_runs if r.run_id == "lens_ilmn_rescored_topiary_t0"]
    assert len(lens_topiary) == 1
    assert lens_topiary[0].epitope_method == "Topiary"
    lens_s1_t0 = [s for s in topo if s.pipeline_id == "lens" and s.timepoints == ("T0",)]
    assert len(lens_s1_t0) == 1

    # Explicit Exacto direct -> tsamerge track bypasses Topiary cleanly
    exacto_direct = [r for r in plan.tsa_runs if r.run_id == "mag_pacbio_exacto_direct_t0"]
    assert len(exacto_direct) == 1
    assert exacto_direct[0].orf_method == "Exacto"
    assert exacto_direct[0].epitope_method == "tsamerge"
    assert exacto_direct[0].format == "exacto_tsv"

    # Explicit immunoNX -> pVACtools runs without Topiary
    pvac_runs = [r for r in plan.tsa_runs if r.run_id == "immunonx_ilmn_pvactools_t0"]
    assert len(pvac_runs) == 1
    assert pvac_runs[0].epitope_method == "pVACtools"
    assert pvac_runs[0].format == "pvacseq"

    # Hybrid ILMN+PacBio Magnetar runs at T0, T1, and joint T0+T1!
    hyb_t0t1 = [
        r
        for r in plan.tsa_runs
        if r.genomics == "Magnetar"
        and r.sequencing == ("ILMN", "PacBio")
        and r.timepoints == ("T0", "T1")
    ]
    assert {r.orf_method for r in hyb_t0t1} == {"varcode", "varcode+oncoref", "isovar", "Exacto"}

    # PacBio nf-core/pacsomatic works on PacBio T0/T1/T0+T1 (using joint VCF merge for T0+T1)
    # and is explicitly logged in `plan.skipped` for ILMN and ONT
    pac_runs = [r for r in plan.tsa_runs if r.genomics == "nf-core/pacsomatic"]
    assert len(pac_runs) > 0
    assert all(r.sequencing == ("PacBio",) for r in pac_runs)
    assert any(r.timepoints == ("T0", "T1") for r in pac_runs)
    assert any(
        sk.genomics == "nf-core/pacsomatic" and sk.sequencing == ("ILMN",)
        for sk in plan.skipped
    )

    # ONT wf-somatic-variation + auto-inserted wf-transcriptomes companion feeds isovar & Exacto at T0!
    ont_runs = [r for r in plan.tsa_runs if r.genomics == "wf-somatic-variation"]
    assert {r.orf_method for r in ont_runs} == {"varcode", "varcode+oncoref", "isovar", "Exacto"}
    assert any(s.pipeline_id == "wf-transcriptomes" for s in topo)


def test_topiary_three_orf_modes_and_exacto_cross_wiring(tmp_path: Path) -> None:
    case = PatientCase.from_dict(
        {
            "sample_id": "S1",
            "cancer_type": "LUAD",
            "hla_alleles": ["HLA-A*02:01", "HLA-B*07:02"],
            "timepoints": {
                "T0": {
                    "artifacts": [
                        {
                            "genomics_pipeline": "Magnetar",
                            "sequencing": ["ILMN", "PacBio"],
                            "somatic_vcf": "/pre/somatic.vcf.gz",
                            "germline_vcf": "/pre/germline.vcf.gz",
                            "sv_vcf": "/pre/sv.vcf.gz",
                            "tumor_rna_bam": "/pre/hybrid_rna.bam",
                            "fusions_tsv": "/pre/fusions.tsv",
                        }
                    ]
                }
            },
        }
    )
    exp = ExperimentSpec(
        name="topiary_modes",
        tracks=(
            TrackSpec(genomics="magnetar", orf_method="varcode", epitope_method="topiary", sequencing=("ILMN", "PacBio"), timepoints=("T0",)),
            TrackSpec(genomics="magnetar", orf_method="varcode+oncoref", epitope_method="topiary", sequencing=("ILMN", "PacBio"), timepoints=("T0",)),
            TrackSpec(genomics="magnetar", orf_method="isovar", epitope_method="topiary", sequencing=("ILMN", "PacBio"), timepoints=("T0",)),
            TrackSpec(genomics="magnetar", orf_method="exacto", epitope_method="topiary", sequencing=("ILMN", "PacBio"), timepoints=("T0",)),
        ),
    )
    plan = plan_experiment(case, exp, out_dir=tmp_path)

    # Because Magnetar artifacts were already materialized on PatientCase, zero Stage-1 Magnetar step is scheduled!
    assert not any(s.pipeline_id == "magnetar" for s in plan.steps)

    # varcode, varcode+oncoref, isovar run directly via Topiary (1 step each); Exacto has Stage-2 -> Stage-3 Topiary
    step_by_id = plan.step_map()
    by_orf = {r.orf_method: step_by_id[r.step_id] for r in plan.tsa_runs}
    assert set(by_orf) == {"varcode", "varcode+oncoref", "isovar", "Exacto"}

    assert "--all-isoforms" in by_orf["varcode"].command
    assert "--cancer-type" not in by_orf["varcode"].command
    assert "--bam" not in by_orf["varcode"].command

    assert "--cancer-type" in by_orf["varcode+oncoref"].command
    assert "LUAD" in by_orf["varcode+oncoref"].command

    assert "--bam" in by_orf["isovar"].command
    assert "/pre/hybrid_rna.bam" in by_orf["isovar"].command
    assert "--fusions" in by_orf["isovar"].command

    assert "--external-input" in by_orf["Exacto"].command
    assert len(by_orf["Exacto"].depends_on) == 1
    exacto_s2 = step_by_id[by_orf["Exacto"].depends_on[0]]
    assert exacto_s2.pipeline_id == "exacto"
    assert "integrate-vars" in exacto_s2.shell_command


def test_missing_cancer_type_prunes_varcode_oncoref_explicitly(tmp_path: Path) -> None:
    case = PatientCase.from_dict(
        {
            "sample_id": "NO_CANCER_TYPE",
            "timepoints": {
                "T0": {
                    "artifacts": [
                        {
                            "genomics_pipeline": "Magnetar",
                            "sequencing": ["ILMN"],
                            "somatic_vcf": "/pre/somatic.vcf.gz",
                        }
                    ]
                }
            },
        }
    )
    exp = ExperimentSpec(
        genomics=("magnetar",),
        orf_methods=("varcode", "varcode+oncoref"),
        epitope_methods=("topiary",),
    )
    plan = plan_experiment(case, exp, out_dir=tmp_path)
    assert [r.orf_method for r in plan.tsa_runs] == ["varcode"]
    assert len(plan.skipped) == 1
    assert plan.skipped[0].orf_method == "varcode+oncoref"
    assert "cancer_type" in plan.skipped[0].reason
