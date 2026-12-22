"""Tests for the tsarun upstream pipeline catalog and filtering API."""

from __future__ import annotations

import pytest

from tsarun.catalog import (
    PIPELINE_CATALOG,
    get_pipeline,
    list_pipelines,
    resolve_pipeline_for_sequencing,
    resolve_pipeline_id,
)


def test_catalog_covers_all_major_engines_and_modalities() -> None:
    assert len(PIPELINE_CATALOG) >= 51
    engines = {spec.engine for spec in PIPELINE_CATALOG.values()}
    assert {"nextflow", "snakemake", "wdl", "cwl", "docker", "python", "runplz", "raft"} <= engines

    long_read_genomics = list_pipelines(stage="genomics", long_read_only=True)
    lr_ids = {s.id for s in long_read_genomics}
    assert {
        "magnetar",
        "smaht-dac",
        "smaht-dac-rna",
        "nexus-lr",
        "nf-core/pacsomatic",
        "lrsomatic",
        "wf-somatic-variation",
        "wf-transcriptomes",
        "hifi-somatic-wdl",
        "pacbio-variants",
    } <= lr_ids

    hybrid_specs = list_pipelines(hybrid_only=True)
    hybrid_ids = {s.id for s in hybrid_specs}
    assert {"magnetar", "smaht-dac", "openvax", "varcode", "varcode+oncoref", "isovar", "exacto", "topiary"} <= hybrid_ids

    cwl_ids = {s.id for s in list_pipelines(engine="cwl")}
    assert {"smaht-dac", "smaht-dac-rna"} <= cwl_ids

    ms_ids = {s.id for s in list_pipelines(stage="immunopeptidomics")}
    assert {"nf-core/mhcquant", "fragpipe", "progeo-neo"} <= ms_ids

    native_tsa = list_pipelines(native_epitopes_only=True)
    native_ids = {s.id for s in native_tsa}
    assert {
        "lens",
        "nextneopi",
        "nf-core/oncoanalyser",
        "pvactools",
        "scanneo2",
        "snaf",
        "vaxrank",
        "neofuse",
        "integrate-neo",
        "seq2neo",
        "progeo-neo",
    } <= native_ids


def test_modality_aware_nexus_resolution() -> None:
    sr = resolve_pipeline_for_sequencing("nexus", ["ILMN"])
    lr_pb = resolve_pipeline_for_sequencing("nexus", ["PacBio"])
    lr_ont = resolve_pipeline_for_sequencing("nexus", ["ONT"])
    assert sr.id == "nexus-sr"
    assert lr_pb.id == "nexus-lr"
    assert lr_ont.id == "nexus-lr"
    assert sr.display_name == "Nexus"
    assert lr_pb.display_name == "Nexus"


def test_sequencing_compatibility_checks() -> None:
    pacsomatic = get_pipeline("nf-core/pacsomatic")
    assert pacsomatic.supports_sequencing_set(["PacBio"])[0] is True
    assert pacsomatic.supports_sequencing_set(["ILMN"])[0] is False
    assert pacsomatic.supports_sequencing_set(["ONT"])[0] is False

    lrsomatic = get_pipeline("lrsomatic")
    assert lrsomatic.supports_sequencing_set(["PacBio"])[0] is True
    assert lrsomatic.supports_sequencing_set(["ONT"])[0] is True
    assert lrsomatic.supports_sequencing_set(["ILMN", "PacBio"])[0] is False

    magnetar = get_pipeline("magnetar")
    assert magnetar.supports_sequencing_set(["ILMN", "PacBio"])[0] is True
    assert magnetar.supports_sequencing_set(["ILMN", "ONT"])[0] is True

    smaht = get_pipeline("smaht-dac")
    assert smaht.engine == "cwl"
    assert smaht.supports_sequencing_set(["ILMN"])[0] is True
    assert smaht.supports_sequencing_set(["PacBio"])[0] is True
    assert smaht.supports_sequencing_set(["ONT"])[0] is True
    assert smaht.supports_sequencing_set(["ILMN", "PacBio", "ONT"])[0] is True

    smaht_rna = get_pipeline("smaht-dac-rna")
    assert smaht_rna.engine == "cwl"
    assert smaht_rna.supports_sequencing_set(["ILMN"])[0] is True
    assert smaht_rna.supports_sequencing_set(["PacBio"])[0] is True
    assert smaht_rna.supports_sequencing_set(["ONT"])[0] is False
    assert smaht_rna.supports_sequencing_set(["ILMN", "PacBio"])[0] is False


def test_alias_and_unknown_pipeline_resolution() -> None:
    assert resolve_pipeline_id("oncoanalyser") == "nf-core/oncoanalyser"
    assert resolve_pipeline_id("pacsomatic") == "nf-core/pacsomatic"
    assert resolve_pipeline_id("immuno_nx") == "immunonx"
    assert resolve_pipeline_id("varcode_oncoref") == "varcode+oncoref"
    assert resolve_pipeline_id("smaht") == "smaht-dac"
    assert resolve_pipeline_id("smaht-dac/rnaseq-pipelines") == "smaht-dac-rna"
    assert resolve_pipeline_id("rnavar") == "nf-core/rnavar"
    assert resolve_pipeline_id("viralrecon") == "nf-core/viralrecon"
    assert resolve_pipeline_id("mutect2-wdl") == "gatk4-mutect2-wdl"
    assert resolve_pipeline_id("mhcquant") == "nf-core/mhcquant"
    assert resolve_pipeline_id("msfragger") == "fragpipe"
    assert resolve_pipeline_id("progeo-neo2") == "progeo-neo"
    with pytest.raises(KeyError, match="Unknown pipeline"):
        get_pipeline("nonexistent-pipeline")
