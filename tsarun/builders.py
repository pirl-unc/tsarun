"""Command and samplesheet/config builders for every cataloged upstream pipeline.

Verified against live installations of ``isovar 2.23+``, ``topiary 6.28+``,
``vaxrank 3.142+``, and ``tsamerge 0.6.14+``, and incorporating hardened production
settings for ``nextNEOpi v1.5.0``, ``ScanNeo2``, ``nf-core/epitopeprediction v3.1.1``,
``nf-core/oncoanalyser v3.0.1``, ``LENS``/``RAFT``, ``Magnetar``, and ``Nexus``.
"""

from __future__ import annotations

import json
import shlex
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .catalog import PipelineSpec
from .schema import ExperimentSpec, PatientCase, SequencingDataset, format_plus


@dataclass(frozen=True)
class BuiltCommand:
    """Concrete invocation, generated config files, and expected materialized outputs."""

    command: tuple[str, ...]
    outputs: dict[str, str] = field(default_factory=dict)
    generated_files: dict[str, str] = field(default_factory=dict)
    shell_lines: tuple[str, ...] = ()
    env: dict[str, str] = field(default_factory=dict)
    required_binaries: tuple[str, ...] = ()

    @property
    def shell_command(self) -> str:
        if self.shell_lines:
            return "\n".join(self.shell_lines)
        return shlex.join(self.command)


def _pick_dataset(datasets: Sequence[SequencingDataset]) -> SequencingDataset | None:
    return datasets[0] if datasets else None


def _hla_csv(case: PatientCase, artifacts: Mapping[str, str]) -> str:
    if case.hla_alleles:
        return ",".join(case.hla_alleles)
    if artifacts.get("hla_file"):
        return f"$(tr '\\n' ',' < {shlex.quote(artifacts['hla_file'])} | sed 's/,$//')"
    return "HLA-A*02:01"


def _hla_list(case: PatientCase) -> list[str]:
    return list(case.hla_alleles) if case.hla_alleles else ["HLA-A*02:01"]


def _hla_semicolon(case: PatientCase) -> str:
    # nf-core/epitopeprediction accepts A*01:01;B*08:01 or HLA-A*01:01;...
    if not case.hla_alleles:
        return "A*02:01"
    return ";".join(a.replace("HLA-", "") for a in case.hla_alleles)


def _step_label(case: PatientCase, timepoints: Sequence[str], sequencing: Sequence[str]) -> str:
    parts = [case.sample_id]
    if timepoints:
        parts.append("_".join(timepoints))
    if sequencing:
        parts.append("_".join(sequencing))
    return "_".join(parts)


def _sv_vcfs_from_artifacts(artifacts: Mapping[str, str]) -> list[str]:
    raw = artifacts.get("sv_vcfs", "")
    if raw:
        return [p for p in raw.split(";") if p]
    if artifacts.get("sv_vcf"):
        return [artifacts["sv_vcf"]]
    return []


def build_merge_bam_step(
    *,
    step_id: str,
    input_bams: Sequence[str],
    out_dir: Path,
    cpus: int = 8,
) -> BuiltCommand:
    """Build a ``samtools merge`` + ``samtools index`` helper step for hybrid/joint RNA BAMs."""
    step_out = out_dir / "prep" / step_id
    merged_bam = str(step_out / "merged_tumor_rna.bam")
    merge_cmd = ["samtools", "merge", "-@", str(cpus), "-f", merged_bam, *input_bams]
    index_cmd = ["samtools", "index", "-@", str(cpus), merged_bam]
    return BuiltCommand(
        command=tuple(merge_cmd),
        shell_lines=(
            f"mkdir -p {shlex.quote(str(step_out))}",
            shlex.join(merge_cmd),
            shlex.join(index_cmd),
        ),
        outputs={"tumor_rna_bam": merged_bam, "tumor_rna_bai": f"{merged_bam}.bai"},
        required_binaries=("samtools",),
    )


def build_merge_vcf_step(
    *,
    step_id: str,
    input_vcfs: Sequence[str],
    out_dir: Path,
    artifact_key: str = "somatic_vcf",
) -> BuiltCommand:
    """Build a ``bcftools concat`` / merge helper step for joint multi-timepoint VCFs."""
    step_out = out_dir / "prep" / step_id
    merged_vcf = str(step_out / f"joint_{artifact_key}.vcf.gz")
    cmd = ["bcftools", "concat", "--allow-overlaps", "--rm-dups", "all", "-O", "z", "-o", merged_vcf, *input_vcfs]
    idx_cmd = ["tabix", "-p", "vcf", merged_vcf]
    return BuiltCommand(
        command=tuple(cmd),
        shell_lines=(
            f"mkdir -p {shlex.quote(str(step_out))}",
            shlex.join(cmd),
            shlex.join(idx_cmd),
        ),
        outputs={artifact_key: merged_vcf},
        required_binaries=("bcftools", "tabix"),
    )


def build_canonical_csq_prep_step(
    *,
    step_id: str,
    input_vcf: str,
    out_dir: Path,
) -> BuiltCommand:
    """Build canonical/MANE coding CSQ VCF pre-filter step for ``nf-core/epitopeprediction``."""
    step_out = out_dir / "prep" / step_id
    canon_vcf = str(step_out / "somatic_canonical_coding.vep.vcf")
    cmd = [
        sys.executable,
        "-m",
        "tsarun.prep",
        "filter-canonical-csq",
        "--input",
        input_vcf,
        "--output",
        canon_vcf,
    ]
    return BuiltCommand(
        command=tuple(cmd),
        shell_lines=(f"mkdir -p {shlex.quote(str(step_out))}", shlex.join(cmd)),
        outputs={"canon_vep_vcf": canon_vcf},
        required_binaries=(),
    )


def build_sanitize_lens_prep_step(
    *,
    step_id: str,
    input_lens: str,
    out_dir: Path,
) -> BuiltCommand:
    """Build LENS v1.9+ column sanitization step for ``topiary --external-input``."""
    step_out = out_dir / "prep" / step_id
    sanitized_tsv = str(step_out / "lens_sanitized_for_topiary.tsv")
    cmd = [
        sys.executable,
        "-m",
        "tsarun.prep",
        "sanitize-lens-for-topiary",
        "--input",
        input_lens,
        "--output",
        sanitized_tsv,
    ]
    return BuiltCommand(
        command=tuple(cmd),
        shell_lines=(f"mkdir -p {shlex.quote(str(step_out))}", shlex.join(cmd)),
        outputs={"sanitized_lens_report": sanitized_tsv},
        required_binaries=(),
    )


def build_stage1_command(
    spec: PipelineSpec,
    *,
    step_id: str,
    case: PatientCase,
    timepoints: Sequence[str],
    sequencing: Sequence[str],
    out_dir: Path,
    profile: str = "singularity",
    params: Mapping[str, Any] | None = None,
) -> BuiltCommand:
    """Build concrete Stage-1 (genomics or end-to-end) invocation, configs, and expected outputs."""
    extra = dict(params or {})
    step_out = out_dir / "runs" / step_id
    cfg_dir = out_dir / "configs"
    label = _step_label(case, timepoints, sequencing)

    tumor_dna = case.datasets_for(timepoints, "tumor_dna", sequencing)
    normal_dna = case.datasets_for(timepoints, "normal_dna", sequencing)
    tumor_rna = case.datasets_for(timepoints, "tumor_rna", sequencing)
    normal_rna = case.datasets_for(timepoints, "normal_rna", sequencing)

    td0 = _pick_dataset(tumor_dna)
    nd0 = _pick_dataset(normal_dna)
    tr0 = _pick_dataset(tumor_rna)

    pid = spec.id

    # --- Magnetar (multi-modality ILMN/PacBio/ONT/hybrid via runplz) ---
    if pid == "magnetar":
        manifest_path = cfg_dir / f"{step_id}_magnetar.yaml"
        manifest_obj: dict[str, Any] = {
            "patient_id": case.sample_id,
            "sample_label": label,
            "genome": case.genome,
            "timepoints": list(timepoints),
            "sequencing": list(sequencing),
            "tumor_dna": [d.to_dict() for d in tumor_dna],
            "normal_dna": [d.to_dict() for d in normal_dna],
            "tumor_rna": [d.to_dict() for d in tumor_rna],
        }
        if normal_rna:
            manifest_obj["normal_rna"] = [d.to_dict() for d in normal_rna]
        if case.cancer_type:
            manifest_obj["cancer_type"] = case.cancer_type
        cmd = ["magnetar", "run", "--manifest", str(manifest_path), "-o", str(step_out)]
        if extra.get("gpu", True):
            cmd.append("--gpu")
        outputs = {
            "somatic_vcf": str(step_out / "variants" / f"{label}.somatic.vcf.gz"),
            "germline_vcf": str(step_out / "variants" / f"{label}.germline.vcf.gz"),
            "sv_vcf": str(step_out / "variants" / f"{label}.sv.vcf.gz"),
            "tumor_dna_bam": str(step_out / "alignments" / f"{label}.tumor.dna.bam"),
            "hla_file": str(step_out / "hla" / f"{label}.hla.txt"),
            "expression_tsv": str(step_out / "rna" / f"{label}.expression.tsv"),
        }
        if tumor_rna:
            outputs["tumor_rna_bam"] = str(step_out / "alignments" / f"{label}.tumor.rna.bam")
            outputs["fusions_tsv"] = str(step_out / "rna" / f"{label}.fusions.tsv")
        return BuiltCommand(
            command=tuple(cmd),
            outputs=outputs,
            generated_files={f"configs/{manifest_path.name}": yaml.safe_dump(manifest_obj, sort_keys=False)},
            required_binaries=("magnetar",),
        )

    # --- NIH SMaHT DAC CWL Somatic/Mosaic Calling & Cross-Tech Consensus ---
    if pid == "smaht-dac":
        inputs_path = cfg_dir / f"{step_id}_smaht_dac_inputs.json"
        has_short = "ILMN" in sequencing
        has_long = bool(set(sequencing) & {"PacBio", "ONT"})
        default_wf = (
            "tier_filter_variants_SR_PB_ONT_v2.cwl"
            if (has_short and has_long)
            else ("longcallD.cwl" if has_long else "strelka2_region.cwl")
        )
        cwl_workflow = str(extra.get("cwl_workflow") or default_wf)
        cwl_runner = str(extra.get("cwl_runner") or "cwltool")
        cwl_inputs: dict[str, Any] = {
            "sample_id": label,
            "sequencing": list(sequencing),
            "reference_fasta": {"class": "File", "path": case.genome_fasta or f"{case.genome}.fa"},
            "tumor_dna_inputs": [
                {"class": "File", "path": d.primary_path} for d in tumor_dna if d.primary_path
            ],
            "normal_dna_inputs": [
                {"class": "File", "path": d.primary_path} for d in normal_dna if d.primary_path
            ],
            "output_prefix": label,
        }
        cmd = [cwl_runner]
        if cwl_runner == "cwltool":
            if profile == "singularity":
                cmd.append("--singularity")
            cmd.extend(["--outdir", str(step_out)])
        else:
            cmd.extend(["--outdir", str(step_out)])
        cmd.extend([cwl_workflow, str(inputs_path)])
        return BuiltCommand(
            command=tuple(cmd),
            shell_lines=(f"mkdir -p {shlex.quote(str(step_out))}", shlex.join(cmd)),
            outputs={
                "somatic_vcf": str(step_out / f"{label}.smaht_consensus.somatic.vcf.gz"),
                "vep_vcf": str(step_out / f"{label}.smaht_consensus.vep.vcf.gz"),
                "germline_vcf": str(step_out / f"{case.sample_id}_normal.germline.vcf.gz"),
                "sv_vcf": str(step_out / f"{label}.smaht_consensus.sv.vcf.gz"),
                "tumor_dna_bam": td0.bam if (td0 and td0.bam) else str(step_out / f"{label}.aligned.sorted.bam"),
            },
            generated_files={f"configs/{inputs_path.name}": json.dumps(cwl_inputs, indent=2) + "\n"},
            required_binaries=(cwl_runner,),
        )

    # --- NIH SMaHT DAC CWL RNA-seq (Sentieon STAR + RSEM for ILMN, pbmm2 + Iso-Seq + Pigeon for PacBio Kinnex) ---
    if pid == "smaht-dac-rna":
        inputs_path = cfg_dir / f"{step_id}_smaht_dac_rna_inputs.json"
        is_pb = "PacBio" in sequencing
        default_wf = "pacbio_kinnex_isoseq_pigeon.cwl" if is_pb else "sentieon_STAR_sort.cwl"
        cwl_workflow = str(extra.get("cwl_workflow") or default_wf)
        cwl_runner = str(extra.get("cwl_runner") or "cwltool")
        cwl_inputs = {
            "sample_id": label,
            "sequencing": list(sequencing),
            "reference_fasta": {"class": "File", "path": case.genome_fasta or f"{case.genome}.fa"},
            "annotation_gtf": {"class": "File", "path": case.annotation_gtf or f"{case.genome}.gtf"},
            "tumor_rna_inputs": [
                {"class": "File", "path": d.primary_path} for d in tumor_rna if d.primary_path
            ],
            "output_prefix": label,
        }
        cmd = [cwl_runner]
        if cwl_runner == "cwltool" and profile == "singularity":
            cmd.append("--singularity")
        cmd.extend(["--outdir", str(step_out), cwl_workflow, str(inputs_path)])
        return BuiltCommand(
            command=tuple(cmd),
            shell_lines=(f"mkdir -p {shlex.quote(str(step_out))}", shlex.join(cmd)),
            outputs={
                "tumor_rna_bam": str(
                    step_out / (f"{label}.pbmm2_flnc.aligned.sorted.bam" if is_pb else f"{label}.star.aligned.sorted.bam")
                ),
                "expression_tsv": str(
                    step_out / (f"{label}.pigeon_filtered.abundance.tsv" if is_pb else f"{label}.rsem.genes.results")
                ),
                "splice_tsv": str(
                    step_out / (f"{label}.pigeon_classification.txt" if is_pb else f"{label}.SJ.out.tab")
                ),
            },
            generated_files={f"configs/{inputs_path.name}": json.dumps(cwl_inputs, indent=2) + "\n"},
            required_binaries=(cwl_runner,),
        )

    # --- OpenVax front-door (Magnetar + Vaxrank/Isovar/Topiary) ---
    if pid == "openvax":
        manifest_path = cfg_dir / f"{step_id}_openvax.yaml"
        manifest_obj = {
            "patient_id": case.sample_id,
            "sample_label": label,
            "genome": case.genome,
            "tumor_dna": [d.to_dict() for d in tumor_dna],
            "normal_dna": [d.to_dict() for d in normal_dna],
            "tumor_rna": [d.to_dict() for d in tumor_rna],
        }
        cmd = [
            "openvax",
            "run",
            "--manifest",
            str(manifest_path),
            "--run-name",
            step_id,
            "-o",
            str(step_out),
        ]
        if extra.get("submit_workflow"):
            cmd.append("--submit-workflow")
        return BuiltCommand(
            command=tuple(cmd),
            outputs={
                "somatic_vcf": str(step_out / "variants" / f"{label}.somatic.vcf.gz"),
                "germline_vcf": str(step_out / "variants" / f"{label}.germline.vcf.gz"),
                "tumor_rna_bam": str(step_out / "alignments" / f"{label}.tumor.rna.bam"),
                "hla_file": str(step_out / "hla" / f"{label}.hla.txt"),
                "tsa_output": str(step_out / "vaxrank" / f"{label}_vaxrank_peptides.csv"),
            },
            generated_files={f"configs/{manifest_path.name}": yaml.safe_dump(manifest_obj, sort_keys=False)},
            required_binaries=("openvax",),
        )

    # --- LENS (via RAFT / Nextflow, default immunoNX genomics) ---
    if pid == "lens":
        manifest_path = cfg_dir / f"{step_id}_lens_manifest.tsv"
        rows = ["Patient_Name\tRun_Name\tDataset\tFile_Prefix\tSequencing_Type\tPlatform"]
        for ds in (*normal_dna, *tumor_dna, *tumor_rna):
            ds_type = "Normal" if ds.role == "normal_dna" else ("Tumor_RNA" if "rna" in ds.role else "Tumor")
            rows.append(f"{case.sample_id}\t{label}\t{ds_type}\t{ds.primary_path}\t{ds.assay}\t{ds.sequencing}")
        version = str(extra.get("version") or spec.default_version or "1.9.4")
        input_data = "bams" if (td0 and td0.is_aligned) else "fastqs"
        cmd = [
            "raft",
            "run",
            "--project-id",
            step_id,
            "--workflow",
            "lens",
            "--version",
            version,
            "--species",
            str(extra.get("species") or "human"),
            "--input-data",
            input_data,
            "--manifest",
            str(manifest_path),
        ]
        lens_report = str(step_out / "lens" / f"{label}.lens.tsv")
        return BuiltCommand(
            command=tuple(cmd),
            outputs={
                "somatic_vcf": str(step_out / "variants" / f"{label}.somatic.vcf.gz"),
                "germline_vcf": str(step_out / "variants" / f"{label}.germline.vcf.gz"),
                "tumor_rna_bam": str(step_out / "alignments" / f"{label}.rna.bam"),
                "fusions_tsv": str(step_out / "fusions" / f"{label}.fusions.tsv"),
                "hla_file": str(step_out / "hla" / f"{label}.hla.txt"),
                "lens_report": lens_report,
                "tsa_output": lens_report,
            },
            generated_files={f"configs/{manifest_path.name}": "\n".join(rows) + "\n"},
            required_binaries=("raft", "nextflow"),
        )

    # --- immunoNX (Griffith Lab WDL) ---
    if pid == "immunonx":
        inputs_path = cfg_dir / f"{step_id}_immunonx_inputs.json"
        wdl_inputs: dict[str, Any] = {
            "immuno.sample_name": label,
            "immuno.reference": case.genome_fasta or f"{case.genome}.fa",
            "immuno.tumor_dna_r1": td0.reads_1 if td0 else "",
            "immuno.tumor_dna_r2": td0.reads_2 if td0 else "",
            "immuno.normal_dna_r1": nd0.reads_1 if nd0 else "",
            "immuno.normal_dna_r2": nd0.reads_2 if nd0 else "",
            "immuno.tumor_rna_r1": tr0.reads_1 if tr0 else "",
            "immuno.tumor_rna_r2": tr0.reads_2 if tr0 else "",
        }
        runner_bin = str(extra.get("wdl_runner") or "miniwdl")
        wdl_file = str(extra.get("wdl_path") or "immuno.wdl")
        if runner_bin == "cromwell":
            cmd = ["cromwell", "run", wdl_file, "-i", str(inputs_path)]
        else:
            cmd = ["miniwdl", "run", wdl_file, "-i", str(inputs_path), "-d", str(step_out)]
        return BuiltCommand(
            command=tuple(cmd),
            outputs={
                "somatic_vcf": str(step_out / "somatic" / f"{label}.somatic.vcf.gz"),
                "vep_vcf": str(step_out / "somatic" / f"{label}.vep.vcf.gz"),
                "germline_vcf": str(step_out / "germline" / f"{label}.germline.vcf.gz"),
                "tumor_rna_bam": str(step_out / "rna" / f"{label}.tumor.rna.bam"),
                "expression_tsv": str(step_out / "rna" / f"{label}.expression.tsv"),
                "hla_file": str(step_out / "hla" / f"{label}.hla.txt"),
            },
            generated_files={f"configs/{inputs_path.name}": json.dumps(wdl_inputs, indent=2) + "\n"},
            required_binaries=(runner_bin,),
        )

    # --- PIRL Nexus (short-read & long-read Nextflow workflows) ---
    if pid in {"nexus-sr", "nexus-lr"}:
        is_lr = pid == "nexus-lr"
        wf_dna = (
            "variant_calling_long-read-dna-somatic.nf"
            if is_lr
            else "variant_calling_short-read-dna-somatic.nf"
        )
        samples_tsv = cfg_dir / f"{step_id}_nexus_samples.tsv"
        rows = ["sample_id\ttumor_bam_file\ttumor_bai_file\tnormal_bam_file\tnormal_bai_file"]
        rows.append(
            f"{label}\t{td0.primary_path if td0 else ''}\t{td0.bai if td0 else ''}\t"
            f"{nd0.primary_path if nd0 else ''}\t{nd0.bai if nd0 else ''}"
        )
        dna_cmd = [
            "nexus",
            "run",
            "--nf-workflow",
            wf_dna,
            "--samples_tsv_file",
            str(samples_tsv),
            "--output_dir",
            str(step_out / "dna"),
            "-profile",
            profile,
        ]
        shell_lines = [f"mkdir -p {shlex.quote(str(step_out))}", shlex.join(dna_cmd)]
        outputs: dict[str, str] = {
            "somatic_vcf": str(step_out / "dna" / f"{label}.somatic.vcf.gz"),
            "germline_vcf": str(step_out / "dna" / f"{label}.germline.vcf.gz"),
            "sv_vcf": str(step_out / "dna" / f"{label}.sv.vcf.gz"),
            "tumor_dna_bam": td0.bam if (td0 and td0.bam) else str(step_out / "dna" / f"{label}.tumor.bam"),
            "hla_file": str(step_out / "hla" / f"{label}.hla.txt"),
        }
        gen_files = {f"configs/{samples_tsv.name}": "\n".join(rows) + "\n"}
        if tr0 is not None:
            rna_tsv = cfg_dir / f"{step_id}_nexus_rna.tsv"
            rna_rows = ["sample_id\tbam_file\tbai_file", f"{label}\t{tr0.primary_path}\t{tr0.bai}"]
            gen_files[f"configs/{rna_tsv.name}"] = "\n".join(rna_rows) + "\n"
            wf_rna = (
                "isoform_characterization_long-read.nf"
                if is_lr
                else "isoform_characterization_short-read.nf"
            )
            rna_cmd = [
                "nexus",
                "run",
                "--nf-workflow",
                wf_rna,
                "--samples_tsv_file",
                str(rna_tsv),
                "--output_dir",
                str(step_out / "rna"),
                "-profile",
                profile,
            ]
            shell_lines.append(shlex.join(rna_cmd))
            outputs["tumor_rna_bam"] = tr0.bam or str(step_out / "rna" / f"{label}.rna.bam")
            outputs["fusions_tsv"] = str(step_out / "rna" / f"{label}.fusions.tsv")
        return BuiltCommand(
            command=tuple(dna_cmd),
            shell_lines=tuple(shell_lines),
            outputs=outputs,
            generated_files=gen_files,
            required_binaries=("nexus", "nextflow"),
        )

    # --- nextNEOpi (Nextflow, hardened 50 GB config built-in) ---
    if pid == "nextneopi":
        from .prep import NEXTNEOPI_50GB_CONFIG

        batch_csv = cfg_dir / f"{step_id}_nextneopi.csv"
        hardened_cfg = cfg_dir / f"{step_id}_nextneopi_50gb.config"
        rows = [
            "sample,DNA_N_R1,DNA_N_R2,DNA_T_R1,DNA_T_R2,RNA_T_R1,RNA_T_R2",
            ",".join(
                [
                    label,
                    nd0.reads_1 if nd0 else "",
                    nd0.reads_2 if nd0 else "",
                    td0.reads_1 if td0 else "",
                    td0.reads_2 if td0 else "",
                    tr0.reads_1 if tr0 else "",
                    tr0.reads_2 if tr0 else "",
                ]
            ),
        ]
        cmd = [
            "nextflow",
            "run",
            "icbi-lab/nextNEOpi",
            "-r",
            str(extra.get("version") or spec.default_version or "1.5.0"),
            "-profile",
            profile,
            "-c",
            str(extra.get("config") or hardened_cfg),
            "--batchFile",
            str(batch_csv),
            "--outputDir",
            str(step_out),
            "-resume",
        ]
        return BuiltCommand(
            command=tuple(cmd),
            shell_lines=(
                f"mkdir -p {shlex.quote(str(step_out))}",
                f"NXF_VER=22.10.8 {shlex.join(cmd)}",
            ),
            outputs={
                "somatic_vcf": str(step_out / "analyses" / label / "variants" / f"{label}.somatic.vcf.gz"),
                "vep_vcf": str(step_out / "analyses" / label / "variants" / f"{label}.vep.vcf.gz"),
                "tumor_rna_bam": str(step_out / "analyses" / label / "rna" / f"{label}.Aligned.sortedByCoord.out.bam"),
                "hla_file": str(step_out / "analyses" / label / "hla" / f"{label}_hla.tsv"),
                "tsa_output": str(step_out),
            },
            generated_files={
                f"configs/{batch_csv.name}": "\n".join(rows) + "\n",
                f"configs/{hardened_cfg.name}": NEXTNEOPI_50GB_CONFIG,
            },
            required_binaries=("nextflow", "singularity" if profile == "singularity" else "docker"),
        )

    # --- nf-core/oncoanalyser (Hartwig WiGiTS + NEO) ---
    if pid == "nf-core/oncoanalyser":
        sheet_csv = cfg_dir / f"{step_id}_oncoanalyser.csv"
        rows = ["group_id,subject_id,sample_id,sample_type,sequence_type,filetype,filepath"]
        for ds, stype, seqtype in (
            (nd0, "normal", "dna"),
            (td0, "tumor", "dna"),
            (tr0, "tumor", "rna"),
        ):
            if ds is None:
                continue
            if ds.bam:
                rows.append(f"{label},{case.sample_id},{label}_{stype}_{seqtype},{stype},{seqtype},bam,{ds.bam}")
            elif ds.reads_1:
                rows.append(
                    f"{label},{case.sample_id},{label}_{stype}_{seqtype},{stype},{seqtype},fastq,{ds.reads_1};{ds.reads_2}"
                )
        mode = "wgts" if tr0 is not None else "wgs"
        cmd = [
            "nextflow",
            "run",
            "nf-core/oncoanalyser",
            "-r",
            str(extra.get("version") or spec.default_version or "3.0.1"),
            "-profile",
            profile,
            "--mode",
            mode,
            "--genome",
            str(extra.get("genome") or "GRCh38_hmf"),
            "--input",
            str(sheet_csv),
            "--outdir",
            str(step_out),
            "-resume",
        ]
        group_dir = step_out / label
        return BuiltCommand(
            command=tuple(cmd),
            outputs={
                "somatic_vcf": str(group_dir / "purple" / f"{label}_tumor_dna.purple.somatic.vcf.gz"),
                "germline_vcf": str(group_dir / "purple" / f"{label}_tumor_dna.purple.germline.vcf.gz"),
                "sv_vcf": str(group_dir / "purple" / f"{label}_tumor_dna.purple.sv.vcf.gz"),
                "tumor_rna_bam": str(group_dir / "alignments" / "rna" / f"{label}_tumor_rna.bam"),
                "hla_file": str(group_dir / "lilac" / f"{label}.lilac.tsv"),
                "tsa_output": str(group_dir),
            },
            generated_files={f"configs/{sheet_csv.name}": "\n".join(rows) + "\n"},
            required_binaries=("nextflow",),
        )

    # --- nf-core/sarek ---
    if pid == "nf-core/sarek":
        sheet_csv = cfg_dir / f"{step_id}_sarek.csv"
        rows = ["patient,sex,status,sample,lane,fastq_1,fastq_2"]
        for idx, ds in enumerate(normal_dna, 1):
            rows.append(f"{case.sample_id},XX,0,{case.sample_id}_normal,L{idx},{ds.reads_1},{ds.reads_2}")
        for idx, ds in enumerate(tumor_dna, 1):
            sname = ds.sample_label or f"{label}_tumor_{idx}"
            rows.append(f"{case.sample_id},XX,1,{sname},L{idx},{ds.reads_1},{ds.reads_2}")
        tools = str(extra.get("tools") or "mutect2,strelka,manta,vep")
        cmd = [
            "nextflow",
            "run",
            "nf-core/sarek",
            "-r",
            str(extra.get("version") or spec.default_version or "3.5.0"),
            "-profile",
            profile,
            "--input",
            str(sheet_csv),
            "--genome",
            case.genome,
            "--tools",
            tools,
            "--outdir",
            str(step_out),
            "-resume",
        ]
        return BuiltCommand(
            command=tuple(cmd),
            outputs={
                "somatic_vcf": str(step_out / "variant_calling" / "mutect2" / f"{label}.mutect2.filtered.vcf.gz"),
                "vep_vcf": str(step_out / "annotation" / "mutect2" / f"{label}.mutect2.filtered_VEP.ann.vcf.gz"),
                "germline_vcf": str(step_out / "variant_calling" / "haplotypecaller" / f"{case.sample_id}_normal.vcf.gz"),
                "sv_vcf": str(step_out / "variant_calling" / "manta" / f"{label}.manta.somatic_sv.vcf.gz"),
                "tumor_dna_bam": str(step_out / "preprocessing" / "recalibrated" / f"{label}.recal.cram"),
            },
            generated_files={f"configs/{sheet_csv.name}": "\n".join(rows) + "\n"},
            required_binaries=("nextflow",),
        )

    # --- nf-core/rnaseq, rnafusion, rnasplice, rnavar, viralrecon ---
    if pid in {"nf-core/rnaseq", "nf-core/rnafusion", "nf-core/rnasplice", "nf-core/rnavar", "nf-core/viralrecon"}:
        sheet_csv = cfg_dir / f"{step_id}_{pid.split('/')[-1]}.csv"
        if pid == "nf-core/rnavar":
            rows = ["patient,sample,fastq_1,fastq_2"]
            for idx, ds in enumerate(tumor_rna, 1):
                rows.append(f"{case.sample_id},{label}_rna_{idx},{ds.reads_1},{ds.reads_2}")
        elif pid == "nf-core/viralrecon":
            rows = ["sample,fastq_1,fastq_2"]
            for idx, ds in enumerate(tumor_rna or tumor_dna, 1):
                rows.append(f"{label}_viral_{idx},{ds.reads_1},{ds.reads_2}")
        else:
            rows = ["sample,fastq_1,fastq_2,strandedness"]
            for idx, ds in enumerate(tumor_rna, 1):
                rows.append(f"{label}_rna_{idx},{ds.reads_1},{ds.reads_2},auto")
        cmd = [
            "nextflow",
            "run",
            pid,
            "-r",
            str(extra.get("version") or spec.default_version),
            "-profile",
            profile,
            "--input",
            str(sheet_csv),
            "--outdir",
            str(step_out),
            "-resume",
        ]
        if pid != "nf-core/viralrecon":
            cmd.extend(["--genome", case.genome])
        else:
            cmd.extend(["--platform", "nanopore" if "ONT" in sequencing else "illumina"])
            if extra.get("protocol"):
                cmd.extend(["--protocol", str(extra["protocol"])])
        if pid == "nf-core/rnafusion":
            cmd.extend(["--arriba", "--starfusion"])
        outputs = {"tumor_rna_bam": str(step_out / "star_salmon" / f"{label}_rna_1.markdup.sorted.bam")}
        if pid == "nf-core/rnaseq":
            outputs["expression_tsv"] = str(step_out / "star_salmon" / "salmon.merged.gene_tpm.tsv")
        elif pid == "nf-core/rnafusion":
            outputs["fusions_tsv"] = str(step_out / "fusioninspector" / f"{label}_rna_1.fusions.tsv")
        elif pid == "nf-core/rnasplice":
            outputs["splice_tsv"] = str(step_out / "rmats" / f"{label}_rna_1.rmats.tsv")
        elif pid == "nf-core/rnavar":
            outputs = {
                "somatic_vcf": str(step_out / "variant_calling" / f"{label}_rna_1.haplotypecaller.filtered.vcf.gz"),
                "tumor_rna_bam": str(step_out / "preprocessing" / f"{label}_rna_1.recal.bam"),
            }
        elif pid == "nf-core/viralrecon":
            outputs = {
                "somatic_vcf": str(step_out / "variants" / f"{label}_viral_1.vcf.gz"),
                "tumor_rna_bam": str(step_out / "variants" / "bowtie2" / f"{label}_viral_1.sorted.bam"),
                "viral_fasta": str(step_out / "consensus" / f"{label}_viral_1.consensus.fa"),
            }
        return BuiltCommand(
            command=tuple(cmd),
            outputs=outputs,
            generated_files={f"configs/{sheet_csv.name}": "\n".join(rows) + "\n"},
            required_binaries=("nextflow",),
        )

    # --- Broad Institute GATK4 Mutect2 WDL ---
    if pid == "gatk4-mutect2-wdl":
        inputs_path = cfg_dir / f"{step_id}_mutect2_inputs.json"
        wdl_inputs = {
            "Mutect2.tumor_reads": td0.primary_path if td0 else "",
            "Mutect2.tumor_reads_index": td0.bai if td0 else "",
            "Mutect2.normal_reads": nd0.primary_path if nd0 else "",
            "Mutect2.normal_reads_index": nd0.bai if nd0 else "",
            "Mutect2.ref_fasta": case.genome_fasta or f"{case.genome}.fa",
            "Mutect2.gatk_docker": spec.container_image or "broadinstitute/gatk:latest",
        }
        runner_bin = str(extra.get("wdl_runner") or "miniwdl")
        wdl_file = str(extra.get("wdl_path") or "mutect2.wdl")
        if runner_bin == "cromwell":
            cmd = ["cromwell", "run", wdl_file, "-i", str(inputs_path)]
        else:
            cmd = ["miniwdl", "run", wdl_file, "-i", str(inputs_path), "-d", str(step_out)]
        return BuiltCommand(
            command=tuple(cmd),
            outputs={"somatic_vcf": str(step_out / f"{label}.mutect2.filtered.vcf.gz")},
            generated_files={f"configs/{inputs_path.name}": json.dumps(wdl_inputs, indent=2) + "\n"},
            required_binaries=(runner_bin,),
        )

    # --- nf-core/pacsomatic ---
    if pid == "nf-core/pacsomatic":
        sheet_csv = cfg_dir / f"{step_id}_pacsomatic.csv"
        rows = ["patient,status,sample,bam"]
        if nd0:
            rows.append(f"{case.sample_id},0,{case.sample_id}_normal,{nd0.primary_path}")
        if td0:
            rows.append(f"{case.sample_id},1,{label}_tumor,{td0.primary_path}")
        cmd = [
            "nextflow",
            "run",
            "nf-core/pacsomatic",
            "-r",
            str(extra.get("version") or spec.default_version or "dev"),
            "-profile",
            profile,
            "--input",
            str(sheet_csv),
            "--outdir",
            str(step_out),
            "-resume",
        ]
        if case.genome_fasta:
            cmd.extend(["--fasta", case.genome_fasta])
        return BuiltCommand(
            command=tuple(cmd),
            outputs={
                "somatic_vcf": str(step_out / "deepsomatic" / f"{label}.somatic.vcf.gz"),
                "germline_vcf": str(step_out / "deepvariant" / f"{case.sample_id}_normal.phased.vcf.gz"),
                "sv_vcf": str(step_out / "severus" / f"{label}.severus_somatic.vcf.gz"),
                "tumor_dna_bam": str(step_out / "hiphase" / f"{label}_tumor.haplotagged.bam"),
            },
            generated_files={f"configs/{sheet_csv.name}": "\n".join(rows) + "\n"},
            required_binaries=("nextflow",),
        )

    # --- IntGenomicsLab/lrsomatic ---
    if pid == "lrsomatic":
        sheet_csv = cfg_dir / f"{step_id}_lrsomatic.csv"
        platform = "pacbio" if "PacBio" in sequencing else "ont"
        rows = ["patient,status,sample,platform,reads"]
        if nd0:
            rows.append(f"{case.sample_id},0,{case.sample_id}_normal,{platform},{nd0.primary_path}")
        if td0:
            rows.append(f"{case.sample_id},1,{label}_tumor,{platform},{td0.primary_path}")
        cmd = [
            "nextflow",
            "run",
            "IntGenomicsLab/lrsomatic",
            "-r",
            str(extra.get("version") or spec.default_version or "1.0.0"),
            "-profile",
            profile,
            "--input",
            str(sheet_csv),
            "--genome",
            case.genome,
            "--outdir",
            str(step_out),
            "-resume",
        ]
        return BuiltCommand(
            command=tuple(cmd),
            outputs={
                "somatic_vcf": str(step_out / "somatic" / f"{label}.somatic.vcf.gz"),
                "germline_vcf": str(step_out / "germline" / f"{case.sample_id}_normal.vcf.gz"),
                "sv_vcf": str(step_out / "sv" / f"{label}.somatic_sv.vcf.gz"),
                "tumor_dna_bam": str(step_out / "alignments" / f"{label}_tumor.haplotagged.bam"),
            },
            generated_files={f"configs/{sheet_csv.name}": "\n".join(rows) + "\n"},
            required_binaries=("nextflow",),
        )

    # --- EPI2ME Labs wf-somatic-variation ---
    if pid == "wf-somatic-variation":
        cmd = [
            "nextflow",
            "run",
            "epi2me-labs/wf-somatic-variation",
            "-r",
            str(extra.get("version") or spec.default_version or "v1.4.0"),
            "-profile",
            profile,
            "--bam_tumor",
            td0.primary_path if td0 else "",
            "--bam_normal",
            nd0.primary_path if nd0 else "",
            "--ref",
            case.genome_fasta or f"{case.genome}.fa",
            "--sample_name",
            label,
            "--out_dir",
            str(step_out),
            "-resume",
        ]
        return BuiltCommand(
            command=tuple(cmd),
            outputs={
                "somatic_vcf": str(step_out / f"{label}.wf-somatic-snv.vcf.gz"),
                "sv_vcf": str(step_out / f"{label}.wf-somatic-sv.vcf.gz"),
                "tumor_dna_bam": td0.bam if (td0 and td0.bam) else str(step_out / f"{label}.tumor.bam"),
            },
            required_binaries=("nextflow",),
        )

    # --- EPI2ME Labs wf-transcriptomes ---
    if pid == "wf-transcriptomes":
        cmd = [
            "nextflow",
            "run",
            "epi2me-labs/wf-transcriptomes",
            "-r",
            str(extra.get("version") or spec.default_version or "v1.6.1"),
            "-profile",
            profile,
            "--fastq",
            tr0.primary_path if tr0 else "",
            "--ref_genome",
            case.genome_fasta or f"{case.genome}.fa",
            "--ref_annotation",
            case.annotation_gtf or f"{case.genome}.gtf",
            "--out_dir",
            str(step_out),
            "-resume",
        ]
        return BuiltCommand(
            command=tuple(cmd),
            outputs={
                "tumor_rna_bam": str(step_out / f"{label}.reads_aln_sorted.bam"),
                "splice_tsv": str(step_out / f"{label}.bambu_transcripts.tsv"),
                "expression_tsv": str(step_out / f"{label}.gene_counts.tsv"),
            },
            required_binaries=("nextflow",),
        )

    # --- PacBio HiFi-somatic-WDL ---
    if pid == "hifi-somatic-wdl":
        inputs_path = cfg_dir / f"{step_id}_hifi_somatic.json"
        wdl_inputs = {
            "hifi_somatic.sample_id": label,
            "hifi_somatic.tumor_bam": td0.primary_path if td0 else "",
            "hifi_somatic.normal_bam": nd0.primary_path if nd0 else "",
            "hifi_somatic.ref_fasta": case.genome_fasta or f"{case.genome}.fa",
        }
        wdl_file = str(extra.get("wdl_path") or "hifi_somatic.wdl")
        cmd = ["miniwdl", "run", wdl_file, "-i", str(inputs_path), "-d", str(step_out)]
        return BuiltCommand(
            command=tuple(cmd),
            outputs={
                "somatic_vcf": str(step_out / f"{label}.deepsomatic.vcf.gz"),
                "germline_vcf": str(step_out / f"{case.sample_id}_normal.deepvariant.vcf.gz"),
                "sv_vcf": str(step_out / f"{label}.severus.vcf.gz"),
                "tumor_dna_bam": str(step_out / f"{label}.tumor.haplotagged.bam"),
            },
            generated_files={f"configs/{inputs_path.name}": json.dumps(wdl_inputs, indent=2) + "\n"},
            required_binaries=("miniwdl",),
        )

    # --- Snakemake genomics / end-to-end pipelines ---
    if pid in {"varlociraptor", "pacbio-variants", "dna-seq-neoantigen-prediction", "egg", "ptuneos"}:
        cfg_path = cfg_dir / f"{step_id}_{pid.replace('/', '_')}.yaml"
        cfg_obj: dict[str, Any] = {
            "sample_id": case.sample_id,
            "label": label,
            "genome": case.genome,
            "timepoints": list(timepoints),
            "sequencing": list(sequencing),
            "tumor_dna": [d.to_dict() for d in tumor_dna],
            "normal_dna": [d.to_dict() for d in normal_dna],
            "tumor_rna": [d.to_dict() for d in tumor_rna],
            "hla_alleles": list(case.hla_alleles),
            "outdir": str(step_out),
        }
        cmd = [
            "snakemake",
            "--cores",
            str(spec.resources.cpus),
            "--use-conda",
            "--use-singularity" if profile == "singularity" else "--sdm",
            *(["conda"] if profile != "singularity" else []),
            "--configfile",
            str(cfg_path),
            "--directory",
            str(step_out),
            "--rerun-incomplete",
        ]
        outputs = {"somatic_vcf": str(step_out / "results" / f"{label}.somatic.vcf.gz")}
        if spec.has_native_epitopes:
            outputs["tsa_output"] = str(step_out / "results" / f"{label}.neoantigens.fa")
        return BuiltCommand(
            command=tuple(cmd),
            outputs=outputs,
            generated_files={f"configs/{cfg_path.name}": yaml.safe_dump(cfg_obj, sort_keys=False)},
            required_binaries=("snakemake",),
        )

    # --- nf-neoant ---
    if pid == "nf-neoant":
        sheet_csv = cfg_dir / f"{step_id}_nf_neoant.csv"
        rows = [
            "sample,tumor_dna_r1,tumor_dna_r2,normal_dna_r1,normal_dna_r2,tumor_rna_r1,tumor_rna_r2",
            ",".join(
                [
                    label,
                    td0.reads_1 if td0 else "",
                    td0.reads_2 if td0 else "",
                    nd0.reads_1 if nd0 else "",
                    nd0.reads_2 if nd0 else "",
                    tr0.reads_1 if tr0 else "",
                    tr0.reads_2 if tr0 else "",
                ]
            ),
        ]
        cmd = [
            "nextflow",
            "run",
            "bioinfo-pf-curie/nf-neoant",
            "-profile",
            profile,
            "--input",
            str(sheet_csv),
            "--genome",
            case.genome,
            "--outdir",
            str(step_out),
            "-resume",
        ]
        return BuiltCommand(
            command=tuple(cmd),
            outputs={
                "somatic_vcf": str(step_out / "variants" / f"{label}.somatic.vcf.gz"),
                "tumor_rna_bam": str(step_out / "rna" / f"{label}.Aligned.sortedByCoord.out.bam"),
                "hla_file": str(step_out / "hla" / f"{label}.hla.txt"),
                "tsa_output": str(step_out / "pvactools" / f"{label}.MHC_Class_I.fa"),
                "metadata_file": str(step_out / "pvactools" / f"{label}.MHC_Class_I.all_epitopes.tsv"),
            },
            generated_files={f"configs/{sheet_csv.name}": "\n".join(rows) + "\n"},
            required_binaries=("nextflow",),
        )

    if pid in {"neodisc", "seq2neo", "progeo-neo"}:
        cfg_path = cfg_dir / f"{step_id}_{pid.replace('-', '_')}.yaml"
        cfg_obj = {
            "sample_id": label,
            "genome": case.genome,
            "tumor_dna": [d.to_dict() for d in tumor_dna],
            "normal_dna": [d.to_dict() for d in normal_dna],
            "tumor_rna": [d.to_dict() for d in tumor_rna],
            "hla_alleles": list(case.hla_alleles),
        }
        entry_bin = {"neodisc": "neodisc", "seq2neo": "seq2neo", "progeo-neo": "progeo-neo"}[pid]
        cmd = [
            "docker",
            "run",
            "--rm",
            "-v",
            f"{out_dir}:{out_dir}",
            spec.container_image or f"{entry_bin}:latest",
            entry_bin,
            "--config",
            str(cfg_path),
            "--outdir",
            str(step_out),
        ]
        return BuiltCommand(
            command=tuple(cmd),
            outputs={
                "somatic_vcf": str(step_out / f"{label}.somatic.vcf.gz"),
                "tumor_rna_bam": str(step_out / f"{label}.rna.bam"),
                "tsa_output": str(step_out / f"{label}.{entry_bin}_peptides.fa"),
            },
            generated_files={f"configs/{cfg_path.name}": yaml.safe_dump(cfg_obj, sort_keys=False)},
            required_binaries=("docker",),
        )

    cmd = [spec.engine, "run", spec.id, "--outdir", str(step_out)]
    return BuiltCommand(command=tuple(cmd), outputs={"somatic_vcf": str(step_out / f"{label}.somatic.vcf.gz")})


def build_stage2_orf_command(
    spec: PipelineSpec,
    *,
    step_id: str,
    case: PatientCase,
    timepoints: Sequence[str],
    sequencing: Sequence[str],
    artifacts: Mapping[str, str],
    out_dir: Path,
    profile: str = "singularity",
    cancer_type: str = "",
    params: Mapping[str, Any] | None = None,
) -> BuiltCommand:
    """Build Stage-2 ORF/proteoform command (``varcode``, ``varcode+oncoref``, ``isovar``, ``exacto``, ``mopepgen``, ``ipepgen``)."""
    extra = dict(params or {})
    step_out = out_dir / "runs" / step_id
    label = _step_label(case, timepoints, sequencing)
    pid = spec.id
    effective_cancer = cancer_type or case.cancer_type
    germ_vcf = artifacts.get("germline_vcf") or case.germline_vcf
    cram_ref = artifacts.get("cram_reference") or case.cram_reference

    if pid == "varcode":
        frag_tsv = str(step_out / f"{label}_varcode_fragments.tsv")
        cmd = [
            "topiary",
            "--vcf",
            artifacts.get("somatic_vcf", ""),
            "--ensembl-release",
            str(case.ensembl_release),
            "--sample-name",
            label,
            "--skip-errors",
            "--output-fragments",
            frag_tsv,
        ]
        if germ_vcf:
            cmd.extend(["--germline-vcf", germ_vcf])
        if extra.get("all_isoforms", True):
            cmd.append("--all-isoforms")
        return BuiltCommand(
            command=tuple(cmd),
            shell_lines=(f"mkdir -p {shlex.quote(str(step_out))}", shlex.join(cmd)),
            outputs={"orf_fragments": frag_tsv, "tsa_output": frag_tsv},
            required_binaries=("topiary",),
        )

    if pid == "varcode+oncoref":
        frag_tsv = str(step_out / f"{label}_varcode_oncoref_fragments.tsv")
        cmd = [
            "topiary",
            "--vcf",
            artifacts.get("somatic_vcf", ""),
            "--ensembl-release",
            str(case.ensembl_release),
            "--sample-name",
            label,
            "--skip-errors",
            "--output-fragments",
            frag_tsv,
        ]
        if effective_cancer:
            cmd.extend(["--cancer-type", effective_cancer])
        if germ_vcf:
            cmd.extend(["--germline-vcf", germ_vcf])
        return BuiltCommand(
            command=tuple(cmd),
            shell_lines=(f"mkdir -p {shlex.quote(str(step_out))}", shlex.join(cmd)),
            outputs={"orf_fragments": frag_tsv, "tsa_output": frag_tsv},
            required_binaries=("topiary",),
        )

    if pid == "isovar":
        isovar_csv = str(step_out / f"{label}_isovar.csv")
        rna_bam = artifacts.get("tumor_rna_bam", "")
        cmd = [
            "isovar",
            "protein-sequences",
            "--vcf",
            artifacts.get("somatic_vcf", ""),
            "--bam",
            rna_bam,
            "--genome",
            f"{case.genome}:{case.ensembl_release}",
            "--skip-errors",
            "--output",
            isovar_csv,
        ]
        if extra.get("include_svs"):
            for svp in _sv_vcfs_from_artifacts(artifacts):
                cmd.extend(["--vcf", svp])
            if extra.get("include_sv_exploratory_orfs"):
                cmd.append("--include-sv-exploratory-orfs")
        if rna_bam.endswith(".cram") and cram_ref:
            cmd.extend(["--cram-reference", cram_ref])
        if case.genome_fasta:
            cmd.extend(["--genome-fasta", case.genome_fasta])
        return BuiltCommand(
            command=tuple(cmd),
            shell_lines=(f"mkdir -p {shlex.quote(str(step_out))}", shlex.join(cmd)),
            outputs={"isovar_csv": isovar_csv, "tsa_output": isovar_csv},
            required_binaries=("isovar",),
        )

    if pid == "exacto":
        rna_bam = artifacts.get("tumor_rna_bam", "")
        somatic_vcf = artifacts.get("somatic_vcf", "")
        rna_vars = str(step_out / f"{label}.rna_vars.tsv")
        integrated_tsv = str(step_out / f"{label}.integrated_vars.tsv")
        proteoforms_tsv = str(step_out / f"{label}.proteoforms.tsv")
        proteoforms_fa = str(step_out / f"{label}.proteoforms.fa")
        gtf = case.annotation_gtf or f"{case.genome}.gtf"
        fasta = case.genome_fasta or f"{case.genome}.fa"
        use_docker = profile == "docker"
        prefix = (
            ["docker", "run", "--rm", "-v", f"{out_dir}:{out_dir}", spec.container_image or "ajslee/exacto:latest"]
            if use_docker
            else []
        )
        step_a = [
            *prefix,
            "exacto",
            "call-rna-transcript-vars",
            "--bam-file",
            rna_bam,
            "--reference-gene-annotation-file",
            gtf,
            "--output-tsv-file",
            rna_vars,
            "--num-threads",
            str(spec.resources.cpus),
        ]
        step_b = [
            *prefix,
            "exacto",
            "translate-transcripts",
            "--rna-vars-tsv-file",
            integrated_tsv if somatic_vcf else rna_vars,
            "--reference-genome-fasta-file",
            fasta,
            "--output-tsv-file",
            proteoforms_tsv,
            "--output-fasta-file",
            proteoforms_fa,
        ]
        lines = [f"mkdir -p {shlex.quote(str(step_out))}", shlex.join(step_a)]
        if somatic_vcf:
            step_int = [
                *prefix,
                "exacto",
                "integrate-vars",
                "--dna-vcf-file",
                somatic_vcf,
                "--rna-vars-tsv-file",
                rna_vars,
                "--output-tsv-file",
                integrated_tsv,
            ]
            lines.append(shlex.join(step_int))
        lines.append(shlex.join(step_b))
        return BuiltCommand(
            command=tuple(step_b),
            shell_lines=tuple(lines),
            outputs={
                "exacto_tsv": proteoforms_tsv,
                "exacto_fasta": proteoforms_fa,
                "orf_fragments": proteoforms_tsv,
                "tsa_output": proteoforms_tsv,
            },
            required_binaries=("docker",) if use_docker else ("exacto",),
        )

    if pid == "mopepgen":
        out_fa = str(step_out / f"{label}_mopepgen.fa")
        cmd = [
            "moPepGen",
            "callVariant",
            "-i",
            artifacts.get("somatic_vcf", ""),
            "-g",
            case.genome_fasta or f"{case.genome}.fa",
            "-a",
            case.annotation_gtf or f"{case.genome}.gtf",
            "-o",
            out_fa,
        ]
        return BuiltCommand(
            command=tuple(cmd),
            shell_lines=(f"mkdir -p {shlex.quote(str(step_out))}", shlex.join(cmd)),
            outputs={"orf_fasta": out_fa, "tsa_output": out_fa},
            required_binaries=("moPepGen",),
        )

    if pid == "ipepgen":
        out_fa = str(step_out / f"{label}_ipepgen.fa")
        cmd = [
            "docker",
            "run",
            "--rm",
            "-v",
            f"{out_dir}:{out_dir}",
            spec.container_image or "quay.io/biocontainers/customprodbj",
            "customprodbj",
            "-v",
            artifacts.get("somatic_vcf", ""),
            "-o",
            out_fa,
        ]
        return BuiltCommand(
            command=tuple(cmd),
            shell_lines=(f"mkdir -p {shlex.quote(str(step_out))}", shlex.join(cmd)),
            outputs={"tsa_output": out_fa},
            required_binaries=("docker",),
        )

    raise ValueError(f"Unsupported Stage-2 ORF pipeline {pid!r}")


def build_stage3_epitope_command(
    spec: PipelineSpec,
    *,
    step_id: str,
    case: PatientCase,
    timepoints: Sequence[str],
    sequencing: Sequence[str],
    artifacts: Mapping[str, str],
    out_dir: Path,
    orf_method: str = "",
    mhc_predictor: str = "mhcflurry",
    topiary_output_mode: str = "fragments",
    cancer_type: str = "",
    data_source: str = "",
    genomics: str = "",
    profile: str = "singularity",
    params: Mapping[str, Any] | None = None,
) -> BuiltCommand:
    """Build Stage-3 epitope selection command (``topiary``, ``vaxrank``, ``pvactools``, ``nf-core/epitopeprediction``, ``scanneo2``, ``snaf``, …)."""
    extra = dict(params or {})
    step_out = out_dir / "runs" / step_id
    cfg_dir = out_dir / "configs"
    label = _step_label(case, timepoints, sequencing)
    pid = spec.id
    effective_cancer = cancer_type or case.cancer_type
    hla_csv = _hla_csv(case, artifacts)
    hla_list = _hla_list(case)
    germ_vcf = artifacts.get("germline_vcf") or case.germline_vcf
    cram_ref = artifacts.get("cram_reference") or case.cram_reference
    orf_low = orf_method.strip().lower()

    # --- Topiary (varcode, varcode+oncoref, isovar [+SV/ncORF], OR external Exacto/LENS/pVACseq) ---
    if pid == "topiary":
        out_mode = str(extra.get("output_mode") or topiary_output_mode or "fragments").strip().lower()
        if out_mode not in {"fragments", "fragments_only", "predictions"}:
            raise ValueError(
                f"Unsupported Topiary output_mode {out_mode!r}; expected 'fragments', 'fragments_only', or 'predictions'"
            )
        frag_tsv = str(step_out / f"{label}_topiary_fragments.tsv")
        pred_ext = "csv.gz" if extra.get("compress_predictions", True) else "csv"
        pred_csv = str(step_out / f"{label}_topiary_predictions.{pred_ext}")
        external = (
            artifacts.get("sanitized_lens_report")
            or artifacts.get("exacto_tsv")
            or artifacts.get("lens_report")
            or artifacts.get("pvacseq_tsv")
            or artifacts.get("orf_fragments")
        )
        is_external = orf_low in {"exacto", "lens", "pvacseq"} and bool(external)
        external_policy = (
            "keep"
            if (is_external and out_mode == "fragments_only" and orf_low in {"lens", "pvacseq"})
            else str(extra.get("external_policy") or "rescore")
        )
        emit_predictions_csv = out_mode != "fragments_only"
        use_live_predictor = emit_predictions_csv and not (is_external and external_policy == "keep")
        eff_predictor = mhc_predictor
        if (
            use_live_predictor
            and orf_low == "lens"
            and is_external
            and external_policy == "rescore"
            and eff_predictor.strip().lower() == "mhcflurry"
            and not extra.get("allow_flank_predictor")
        ):
            # Topiary's io_lens intentionally leaves n_flank/c_flank as NA for ERV/INDEL/CTA/VIRUS rows,
            # so flank-dependent MHCflurry presentation models fail on mixed-source LENS reports; use
            # flank-independent mhcflurry-affinity for fresh MHCflurry rescoring across all classes.
            eff_predictor = "mhcflurry-affinity"

        cmd = ["topiary"]
        if use_live_predictor:
            cmd.extend(["--predictor", eff_predictor, "--mhc-alleles", *hla_list])
        elif emit_predictions_csv:
            cmd.extend(["--mhc-alleles", *hla_list])
        cmd.extend(
            [
                "--ensembl-release",
                str(case.ensembl_release),
                "--sample-name",
                label,
                "--skip-errors",
                "--skip-variant-errors",
                "--output-fragments",
                frag_tsv,
                "--include-provenance",
            ]
        )
        if emit_predictions_csv:
            cmd.extend(["--output-csv", pred_csv])
            if extra.get("mhc_peptide_lengths"):
                cmd.extend(["--mhc-peptide-lengths", str(extra["mhc_peptide_lengths"])])
            if extra.get("percentile_cutoff") is not None:
                cmd.extend(["--percentile-cutoff", str(extra["percentile_cutoff"])])
            if extra.get("only_novel_epitopes"):
                cmd.append("--only-novel-epitopes")
        if is_external and external:
            cmd.extend(
                [
                    "--external-input",
                    external,
                    "--external-policy",
                    external_policy,
                ]
            )
        elif orf_low == "mopepgen" and artifacts.get("orf_fasta"):
            cmd.extend(["--fasta", artifacts["orf_fasta"]])
        elif orf_low == "isovar":
            if artifacts.get("somatic_vcf"):
                cmd.extend(["--vcf", artifacts["somatic_vcf"]])
            if extra.get("include_svs"):
                for svp in _sv_vcfs_from_artifacts(artifacts):
                    cmd.extend(["--vcf", svp])
            rna_bam = artifacts.get("tumor_rna_bam", "")
            if rna_bam:
                cmd.extend(["--bam", rna_bam])
                if rna_bam.endswith(".cram") and cram_ref:
                    cmd.extend(["--cram-reference", cram_ref])
            if artifacts.get("normal_rna_bam"):
                cmd.extend(["--normal-bam", artifacts["normal_rna_bam"]])
            if germ_vcf and extra.get("use_germline_vcf", True):
                cmd.extend(["--germline-vcf", germ_vcf])
            if artifacts.get("fusions_tsv"):
                cmd.extend(["--fusions", artifacts["fusions_tsv"]])
            if extra.get("isovar_kinds"):
                kinds = extra["isovar_kinds"]
                if isinstance(kinds, str):
                    kinds = kinds.split(",")
                cmd.extend(["--isovar-kinds", *[str(k).strip() for k in kinds]])
            if extra.get("nc_orf_catalog"):
                cmd.extend(["--nc-orf-catalog", str(extra["nc_orf_catalog"])])
        elif orf_low in {"varcode+oncoref", "oncoref"}:
            if artifacts.get("somatic_vcf"):
                cmd.extend(["--vcf", artifacts["somatic_vcf"]])
            if effective_cancer:
                cmd.extend(["--cancer-type", effective_cancer])
            if germ_vcf and extra.get("use_germline_vcf", True):
                cmd.extend(["--germline-vcf", germ_vcf])
        else:
            if artifacts.get("somatic_vcf"):
                cmd.extend(["--vcf", artifacts["somatic_vcf"]])
            if germ_vcf and extra.get("use_germline_vcf", True):
                cmd.extend(["--germline-vcf", germ_vcf])
            if extra.get("all_isoforms", False):
                cmd.append("--all-isoforms")

        # Stamp exact installed Topiary version + structured provenance headers on emitted tables
        stamp_epi = "tsamerge" if out_mode == "fragments_only" else "Topiary"
        stamp_common: list[str] = [
            "--tool-version",
            "topiary",
            "--kv",
            f"tsarun_step_id={step_id}",
            "--kv",
            f"orf_method={orf_method or 'varcode'}",
            "--kv",
            f"epitope_method={stamp_epi}",
        ]
        if timepoints:
            stamp_common.extend(["--kv", f"timepoints={format_plus(timepoints)}"])
        if sequencing:
            stamp_common.extend(["--kv", f"sequencing={format_plus(sequencing)}"])
        if data_source:
            stamp_common.extend(["--kv", f"data_source={data_source}"])
        if genomics:
            stamp_common.extend(["--kv", f"genomics_pipeline={genomics}"])
        if orf_low in {"varcode+oncoref", "oncoref"} and effective_cancer:
            stamp_common.extend(["--kv", f"cancer_type={effective_cancer}"])

        stamp_frag_cmd = [
            sys.executable,
            "-m",
            "tsarun.prep",
            "stamp-provenance-header",
            "--file",
            frag_tsv,
            "--kv",
            "format=topiary_protein_fragment",
            *stamp_common,
        ]
        shell_lines_list: list[str] = [
            f"mkdir -p {shlex.quote(str(step_out))}",
            shlex.join(cmd),
            shlex.join(stamp_frag_cmd),
        ]
        outputs_map: dict[str, str] = {
            "topiary_fragments": frag_tsv,
            "tsa_output": pred_csv if out_mode == "predictions" else frag_tsv,
        }
        if emit_predictions_csv:
            stamp_pred_cmd = [
                sys.executable,
                "-m",
                "tsarun.prep",
                "stamp-provenance-header",
                "--file",
                pred_csv,
                "--kv",
                "format=topiary_predictions",
                *stamp_common,
            ]
            shell_lines_list.append(f"if [ -f {shlex.quote(pred_csv)} ]; then {shlex.join(stamp_pred_cmd)}; fi")
            outputs_map["topiary_predictions"] = pred_csv

        return BuiltCommand(
            command=tuple(cmd),
            shell_lines=tuple(shell_lines_list),
            outputs=outputs_map,
            required_binaries=("topiary",),
        )

    # --- Vaxrank ---
    if pid == "vaxrank":
        vax_csv = str(step_out / f"{label}_vaxrank_peptides.csv")
        iso_csv = str(step_out / f"{label}_isovar.csv")
        cmd = [
            "vaxrank",
            "--vcf",
            artifacts.get("somatic_vcf", ""),
            "--bam",
            artifacts.get("tumor_rna_bam", ""),
            "--genome",
            f"{case.genome}:{case.ensembl_release}",
            "--mhc-predictor",
            mhc_predictor,
            "--mhc-alleles",
            hla_csv,
            "--mhc-epitope-lengths",
            str(extra.get("lengths") or "8,9,10,11"),
            "--output-patient-id",
            label,
            "--output-dir",
            str(step_out),
            "--output-csv",
            vax_csv,
            "--output-isovar-csv",
            iso_csv,
            "--force-overwrite",
        ]
        return BuiltCommand(
            command=tuple(cmd),
            shell_lines=(f"mkdir -p {shlex.quote(str(step_out))}", shlex.join(cmd)),
            outputs={"tsa_output": vax_csv, "isovar_csv": iso_csv},
            required_binaries=("vaxrank",),
        )

    # --- pVACtools ---
    if pid == "pvactools":
        vcf_in = artifacts.get("vep_vcf") or artifacts.get("somatic_vcf", "")
        image = spec.container_image or "griffithlab/pvactools:5.3.0"
        inner = [
            "pvacseq",
            "run",
            vcf_in,
            label,
            hla_csv,
            str(extra.get("algorithms") or "MHCflurry"),
            str(step_out),
            "-e1",
            str(extra.get("lengths") or "8,9,10,11"),
            "-t",
            str(spec.resources.cpus),
        ]
        if profile == "singularity":
            cmd = ["singularity", "exec", f"docker://{image}", *inner]
            req_bins: tuple[str, ...] = ("singularity",)
        elif profile == "docker":
            cmd = ["docker", "run", "--rm", "-v", f"{out_dir}:{out_dir}", image, *inner]
            req_bins = ("docker",)
        else:
            cmd = inner
            req_bins = ("pvacseq",)
        pvac_fa = str(step_out / "MHC_Class_I" / f"{label}.MHC_Class_I.fa")
        pvac_tsv = str(step_out / "MHC_Class_I" / f"{label}.all_epitopes.tsv")
        return BuiltCommand(
            command=tuple(cmd),
            shell_lines=(f"mkdir -p {shlex.quote(str(step_out))}", shlex.join(cmd)),
            outputs={
                "pvacseq_fasta": pvac_fa,
                "pvacseq_tsv": pvac_tsv,
                "tsa_output": pvac_fa,
                "metadata_file": pvac_tsv,
            },
            required_binaries=req_bins,
        )

    # --- nf-core/epitopeprediction (with hardened retry config & canonical CSQ support) ---
    if pid == "nf-core/epitopeprediction":
        sheet_csv = cfg_dir / f"{step_id}_epitopeprediction.csv"
        nf_cfg = cfg_dir / f"{step_id}_nfcore_ep.config"
        vcf_in = artifacts.get("canon_vep_vcf") or artifacts.get("vep_vcf") or artifacts.get("somatic_vcf", "")
        rows = [
            "sample,alleles,mhc_class,filename",
            f"{label},{_hla_semicolon(case)},I,{vcf_in}",
        ]
        cfg_txt = (
            'process {\n'
            '  withName: ".*EPYTOPE_VARIANT_PREDICTION" {\n'
            "    maxForks = 4\n"
            '    errorStrategy = "retry"\n'
            "    maxRetries = 3\n"
            "  }\n"
            "}\n"
        )
        cmd = [
            "nextflow",
            "run",
            "nf-core/epitopeprediction",
            "-r",
            str(extra.get("version") or spec.default_version or "3.1.1"),
            "-profile",
            profile,
            "-c",
            str(nf_cfg),
            "--input",
            str(sheet_csv),
            "--outdir",
            str(step_out),
            "--genome_reference",
            case.genome.lower(),
            "--tools",
            mhc_predictor,
            "--min_peptide_length_classI",
            "8",
            "--max_peptide_length_classI",
            "15",
            "--fasta_output",
            "-resume",
        ]
        return BuiltCommand(
            command=tuple(cmd),
            outputs={
                "tsa_output": str(step_out / "predictions" / f"{label}.tsv"),
                "metadata_file": str(step_out / "epytope" / f"{label}.fasta"),
            },
            generated_files={
                f"configs/{sheet_csv.name}": "\n".join(rows) + "\n",
                f"configs/{nf_cfg.name}": cfg_txt,
            },
            required_binaries=("nextflow", "docker" if profile == "docker" else "singularity"),
        )

    # --- ScanNeo2 (Snakemake, all 5 tracks + optional custom VCF) ---
    if pid == "scanneo2":
        cfg_path = cfg_dir / f"{step_id}_scanneo2.yaml"
        sample_cfg: dict[str, Any] = {
            "bam": artifacts.get("tumor_rna_bam", ""),
            "hla": hla_csv,
        }
        tracks = ["altsplicing", "exitrons", "long_indels", "somatic_short_indels", "somatic_snvs"]
        if artifacts.get("somatic_vcf"):
            sample_cfg["vcf"] = artifacts["somatic_vcf"]
            tracks.append("custom")
        cfg_obj = {"samples": {label: sample_cfg}, "tracks": tracks}
        cmd = [
            "snakemake",
            "--cores",
            str(spec.resources.cpus),
            "--configfile",
            str(cfg_path),
            "--directory",
            str(step_out),
            "--rerun-incomplete",
        ]
        return BuiltCommand(
            command=tuple(cmd),
            outputs={"tsa_output": str(step_out / "results" / label / "prioritization" / "mhc-I_neoepitopes_all.txt")},
            generated_files={f"configs/{cfg_path.name}": yaml.safe_dump(cfg_obj, sort_keys=False)},
            required_binaries=("snakemake",),
        )

    # --- SNAF ---
    if pid == "snaf":
        cmd = [
            "python3",
            "-m",
            "snaf",
            "--bam",
            artifacts.get("tumor_rna_bam", ""),
            "--hla",
            hla_csv,
            "--outdir",
            str(step_out),
        ]
        return BuiltCommand(
            command=tuple(cmd),
            shell_lines=(f"mkdir -p {shlex.quote(str(step_out))}", shlex.join(cmd)),
            outputs={"tsa_output": str(step_out / "T_candidates.txt")},
            required_binaries=("python3",),
        )

    # --- MuPeXI / NeoPredPipe / NeoQual-nf / NeoFox ---
    if pid == "mupexi":
        cmd = [
            "docker",
            "run",
            "--rm",
            "-v",
            f"{out_dir}:{out_dir}",
            spec.container_image or "ambj/mupexi:latest",
            "MuPeXI.py",
            "-v",
            artifacts.get("somatic_vcf", ""),
            "-a",
            hla_csv,
            "-o",
            str(step_out),
            "-p",
            label,
        ]
        return BuiltCommand(
            command=tuple(cmd),
            shell_lines=(f"mkdir -p {shlex.quote(str(step_out))}", shlex.join(cmd)),
            outputs={"tsa_output": str(step_out / f"{label}.mupexi.fa")},
            required_binaries=("docker",),
        )

    if pid == "neopredpipe":
        cmd = [
            "docker",
            "run",
            "--rm",
            "-v",
            f"{out_dir}:{out_dir}",
            spec.container_image or "mathonco/neopredpipe:latest",
            "NeoPredPipe.py",
            "-I",
            str(Path(artifacts.get("somatic_vcf", ".")).parent),
            "-H",
            artifacts.get("hla_file", hla_csv),
            "-o",
            str(step_out),
            "-n",
            label,
        ]
        return BuiltCommand(
            command=tuple(cmd),
            shell_lines=(f"mkdir -p {shlex.quote(str(step_out))}", shlex.join(cmd)),
            outputs={"tsa_output": str(step_out / f"{label}.neoantigens.fa")},
            required_binaries=("docker",),
        )

    if pid == "neoqual-nf":
        cmd = [
            "nextflow",
            "run",
            "mskcc/NeoQual-nf",
            "-profile",
            profile,
            "--vcf",
            artifacts.get("somatic_vcf", ""),
            "--hla",
            hla_csv,
            "--outdir",
            str(step_out),
            "-resume",
        ]
        return BuiltCommand(
            command=tuple(cmd),
            outputs={"tsa_output": str(step_out / f"{label}.neoqual.fa")},
            required_binaries=("nextflow",),
        )

    if pid == "neofuse":
        tumor_rna_ds = case.datasets_for(timepoints, "tumor_rna", sequencing)
        tr0 = _pick_dataset(tumor_rna_ds)
        cmd = [
            "docker",
            "run",
            "--rm",
            "-v",
            f"{out_dir}:{out_dir}",
            spec.container_image or "icbi/neofuse:latest",
            "NeoFuse",
            "-1",
            tr0.reads_1 if tr0 else "",
            "-2",
            tr0.reads_2 if tr0 else "",
            "-d",
            label,
            "-o",
            str(step_out),
            "-n",
            str(spec.resources.cpus),
        ]
        return BuiltCommand(
            command=tuple(cmd),
            shell_lines=(f"mkdir -p {shlex.quote(str(step_out))}", shlex.join(cmd)),
            outputs={
                "fusions_tsv": str(step_out / label / f"{label}_fusions.tsv"),
                "tsa_output": str(step_out / label / f"{label}_filtered.tsv"),
            },
            required_binaries=("docker",),
        )

    if pid == "integrate-neo":
        cmd = [
            "docker",
            "run",
            "--rm",
            "-v",
            f"{out_dir}:{out_dir}",
            spec.container_image or "chrismaherlab/integrate-neo:latest",
            "integrate-neo",
            "--fusions",
            artifacts.get("fusions_tsv", ""),
            "--reference",
            case.genome_fasta or f"{case.genome}.fa",
            "--outdir",
            str(step_out),
        ]
        return BuiltCommand(
            command=tuple(cmd),
            shell_lines=(f"mkdir -p {shlex.quote(str(step_out))}", shlex.join(cmd)),
            outputs={"tsa_output": str(step_out / f"{label}.integrate_neo.fa")},
            required_binaries=("docker",),
        )

    if pid == "neofox":
        cmd = [
            "neofox",
            "--input-file",
            artifacts.get("tsa_output", ""),
            "--patient-id",
            label,
            "--output-folder",
            str(step_out),
        ]
        return BuiltCommand(
            command=tuple(cmd),
            shell_lines=(f"mkdir -p {shlex.quote(str(step_out))}", shlex.join(cmd)),
            outputs={"tsa_output": str(step_out / f"{label}.neofox.tsv")},
            required_binaries=("neofox",),
        )

    raise ValueError(f"Unsupported Stage-3 epitope pipeline {pid!r}")


def build_immunopeptidomics_command(
    spec: PipelineSpec,
    *,
    step_id: str,
    case: PatientCase,
    custom_fasta: str,
    ms_files: Sequence[str],
    out_dir: Path,
    profile: str = "singularity",
    params: Mapping[str, Any] | None = None,
) -> BuiltCommand:
    """Build Stage-5 immunopeptidomics MS search command (``nf-core/mhcquant`` or headless ``fragpipe``)."""
    extra = dict(params or {})
    step_out = out_dir / "runs" / step_id
    cfg_dir = out_dir / "configs"
    pid = spec.id

    if pid == "nf-core/mhcquant":
        sheet_tsv = cfg_dir / f"{step_id}_mhcquant.tsv"
        rows = ["ID\tSample\tCondition\tReplicateFileName"]
        for idx, ms_p in enumerate(ms_files, 1):
            rows.append(f"{idx}\t{case.sample_id}\t{extra.get('condition') or 'tumor'}\t{ms_p}")
        cmd = [
            "nextflow",
            "run",
            "nf-core/mhcquant",
            "-r",
            str(extra.get("version") or spec.default_version or "3.3.0"),
            "-profile",
            profile,
            "--input",
            str(sheet_tsv),
            "--fasta",
            custom_fasta,
            "--outdir",
            str(step_out),
            "-resume",
        ]
        return BuiltCommand(
            command=tuple(cmd),
            outputs={
                "ms_results": str(step_out),
                "ms_peptides_tsv": str(step_out / "peptides" / f"{case.sample_id}.tsv"),
            },
            generated_files={f"configs/{sheet_tsv.name}": "\n".join(rows) + "\n"},
            required_binaries=("nextflow",),
        )

    if pid == "fragpipe":
        manifest_tsv = cfg_dir / f"{step_id}_fragpipe_manifest.fp-manifest"
        dtype = str(extra.get("data_type") or "DIA")
        rows = [f"{ms_p}\t{case.sample_id}\t{idx}\t{dtype}" for idx, ms_p in enumerate(ms_files, 1)]
        wf_file = str(extra.get("workflow") or "nonspecific-HLA-DIA.workflow")
        inner = [
            "fragpipe",
            "--headless",
            "--workflow",
            wf_file,
            "--manifest",
            str(manifest_tsv),
            "--workdir",
            str(step_out),
            "--threads",
            str(spec.resources.cpus),
            "--ram",
            str(spec.resources.memory_gb),
        ]
        if profile == "docker":
            cmd = [
                "docker",
                "run",
                "--rm",
                "-v",
                f"{out_dir}:{out_dir}",
                spec.container_image or "nesvilab/fragpipe:local",
                *inner,
            ]
            req_bins: tuple[str, ...] = ("docker",)
        else:
            cmd = inner
            req_bins = ("fragpipe",)
        return BuiltCommand(
            command=tuple(cmd),
            shell_lines=(f"mkdir -p {shlex.quote(str(step_out))}", shlex.join(cmd)),
            outputs={
                "ms_results": str(step_out),
                "ms_peptides_tsv": str(step_out / case.sample_id / "peptide.tsv"),
                "ms_psm_tsv": str(step_out / case.sample_id / "psm.tsv"),
            },
            generated_files={f"configs/{manifest_tsv.name}": "\n".join(rows) + "\n"},
            required_binaries=req_bins,
        )

    raise ValueError(f"Unsupported immunopeptidomics pipeline {pid!r}")


def build_tsamerge_command(
    *,
    case: PatientCase,
    experiment: ExperimentSpec | None = None,
    runs_json_path: Path,
    out_dir: Path,
    preset: str = "mutant-only",
    extra_args: Sequence[str] = (),
) -> BuiltCommand:
    """Build the Stage-4 ``tsamerge merge --runs ...`` + ``compare-runs`` finalization command."""
    merge_out = out_dir / "tsamerge"
    exp = experiment or ExperimentSpec(tsamerge_preset=preset, tsamerge_extra_args=tuple(extra_args))
    eff_preset = exp.tsamerge_preset or preset
    releases = [str(r) for r in (case.ensembl_releases or (case.ensembl_release,))]

    cmd = [
        "tsamerge",
        "merge",
        "--sample-id",
        case.sample_id,
        "--runs",
        str(runs_json_path),
        "--output-dir",
        str(merge_out),
        "--preset",
        eff_preset,
        "--ensembl-release",
        *releases,
        "--wt-action",
        exp.tsamerge_wt_action,
        "--extract-peptides",
        "--min-peptide-length",
        "8",
        "--max-peptide-length",
        "15",
        "--filter-proteins-with-peptides",
    ]
    if exp.tsamerge_il_indistinguishable:
        cmd.append("--il-indistinguishable")
    if case.germline_vcf:
        cmd.extend(["--germline-vcf", case.germline_vcf, "--germline-action", exp.tsamerge_germline_action])
    if case.germline_sv_vcf:
        cmd.extend(["--germline-sv-vcf", case.germline_sv_vcf])
    if case.germline_cache_fasta:
        cmd.extend(["--germline-cache-fasta", case.germline_cache_fasta])
    if case.hla_alleles:
        cmd.extend(["--alleles", *case.hla_alleles])
        if exp.tsamerge_score_mhcflurry:
            cmd.append("--score-mhcflurry")
        if exp.tsamerge_score_netmhcpan:
            cmd.append("--score-netmhcpan")
            if case.netmhcpan_bin:
                cmd.extend(["--netmhcpan-bin", case.netmhcpan_bin])
        cmd.extend(["--selection-mode", exp.tsamerge_selection_mode])
        if exp.tsamerge_keep_all_peptides:
            cmd.append("--keep-all-peptides")
    if case.score_cache:
        cmd.extend(["--score-cache", case.score_cache])
    if exp.tsamerge_pdf_report:
        cmd.append("--pdf-report")
    if exp.tsamerge_strict_provenance:
        cmd.append("--strict-provenance")
    cmd.extend(exp.tsamerge_extra_args)
    cmd.extend(extra_args)

    compare_out = merge_out / "comparison"
    compare_cmd = [
        "tsamerge",
        "compare-runs",
        "--input",
        str(merge_out),
        "--runs",
        str(merge_out / f"{case.sample_id}_runs.tsv"),
        "--output-dir",
        str(compare_out),
    ]
    outputs = {
        "tsamerge_dir": str(merge_out),
        "clean_peptides_tsv": str(merge_out / f"{case.sample_id}_clean_peptides.tsv"),
        "clean_proteins_tsv": str(merge_out / f"{case.sample_id}_clean_proteins.tsv"),
        "clean_peptides_fasta": str(merge_out / f"{case.sample_id}_clean_peptides.fasta"),
        "clean_proteins_fasta": str(merge_out / f"{case.sample_id}_clean_nonredundant_proteins.fasta"),
        "runs_tsv": str(merge_out / f"{case.sample_id}_runs.tsv"),
        "runs_json": str(merge_out / f"{case.sample_id}_runs.json"),
        "peptide_run_links_tsv": str(merge_out / "audit" / f"{case.sample_id}_peptide_run_links.tsv"),
    }
    if exp.tsamerge_pdf_report:
        outputs["pdf_report"] = str(merge_out / f"{case.sample_id}_report.pdf")
    return BuiltCommand(
        command=tuple(cmd),
        shell_lines=(
            f"mkdir -p {shlex.quote(str(merge_out))}",
            shlex.join(cmd),
            shlex.join(compare_cmd),
        ),
        outputs=outputs,
        required_binaries=("tsamerge",),
    )


def build_verify_ms_command(
    *,
    case: PatientCase,
    tsamerge_outputs: Mapping[str, str],
    ms_results_path: str,
    out_dir: Path,
    ms_sheet: str = "",
    exact_il: bool = False,
) -> BuiltCommand:
    """Build Stage-5 ``tsamerge verify-ms`` + ``compare-runs`` post-MS mutant verification & run attribution."""
    verify_dir = out_dir / "verify_ms"
    attrib_dir = verify_dir / "run_attribution"
    releases = [str(r) for r in (case.ensembl_releases or (case.ensembl_release,))]
    candidates_tsv = tsamerge_outputs["clean_peptides_tsv"]
    runs_tsv = tsamerge_outputs["runs_tsv"]

    verify_cmd = [
        "tsamerge",
        "verify-ms",
        "--ms-results",
        ms_results_path,
        "--candidates",
        candidates_tsv,
        "--ensembl-release",
        *releases,
        "--output-dir",
        str(verify_dir),
    ]
    if ms_sheet:
        verify_cmd.extend(["--sheet", ms_sheet])
    if exact_il:
        verify_cmd.append("--exact-il")

    attrib_cmd = [
        "tsamerge",
        "compare-runs",
        "--input",
        str(verify_dir),
        "--runs",
        runs_tsv,
        "--output-dir",
        str(attrib_dir),
    ]
    return BuiltCommand(
        command=tuple(verify_cmd),
        shell_lines=(
            f"mkdir -p {shlex.quote(str(verify_dir))}",
            shlex.join(verify_cmd),
            shlex.join(attrib_cmd),
        ),
        outputs={
            "verify_ms_dir": str(verify_dir),
            "ms_verified_mutant_peptides_tsv": str(verify_dir / "ms_verified_mutant_peptides.tsv"),
            "ms_verification_all_custom_tsv": str(verify_dir / "ms_verification_all_custom.tsv"),
            "ms_excluded_artifacts_tsv": str(verify_dir / "ms_excluded_artifacts.tsv"),
            "ms_verification_summary_json": str(verify_dir / "ms_verification_summary.json"),
            "run_attribution_dir": str(attrib_dir),
            "run_attribution_summary_tsv": str(attrib_dir / "run_comparison_summary.tsv"),
        },
        required_binaries=("tsamerge",),
    )


def format_run_id(
    *,
    genomics: str,
    orf_method: str,
    epitope_method: str,
    sequencing: Sequence[str],
    timepoints: Sequence[str],
    data_source: str = "",
) -> str:
    """Build a short, readable, deterministic ``run_id`` compatible with ``tsamerge``."""
    origin = genomics or data_source
    parts = [
        origin.replace("nf-core/", "").replace("/", "_").replace("+", "_"),
        orf_method.replace("+", "_"),
        epitope_method.replace("nf-core/", "").replace("/", "_"),
        format_plus(sequencing).replace("+", "_"),
        format_plus(timepoints).replace("+", "_"),
    ]
    cleaned = [p.lower().replace("-", "_") for p in parts if p]
    return "_".join(cleaned) or "run"
