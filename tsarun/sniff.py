"""Cached-output discovery and pipeline/version sniffer for ``tsarun``.

Inspects existing directories or standalone files (Nextflow ``pipeline_info`` /
``.nextflow.log``, Snakemake ``.snakemake/log``, Vaxrank ``run_summary.txt``,
Topiary ``#`` metadata & ``predictor_version`` / ``software_version`` columns,
LENS/Exacto/pVACseq/ScanNeo2/Isovar/Hartwig-NEO schemas, VCF ``##`` caller/VEP
headers, and BAM/CRAM ``@PG`` headers) to identify:

1. Which known pipeline produced the cached output (mapped to ``tsarun.catalog``).
2. Which **version** (exact version/commit when recorded, or schema/filename range
   when only format fingerprints exist) and underlying tool versions generated it.
3. Exact provenance evidence trail (file, key, header line, or ``@PG`` record),
   never fabricating versions when none are observable.
4. Direct conversion into ``PrecomputedTSARun`` / ``PatientCase`` YAML so cached
   outputs can be reused immediately in ``tsarun`` and ``tsamerge``.
"""

from __future__ import annotations

import csv
import gzip
import json
import re
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .catalog import PIPELINE_CATALOG, get_pipeline
from .schema import (
    MaterializedArtifacts,
    PatientCase,
    PrecomputedTSARun,
    SequencingDataset,
    TimepointData,
    normalize_data_source,
    normalize_sequencing,
)

_SKIP_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        "work",
        "checkpoints",
        "node_modules",
    }
)

_FILENAME_VERSION_RE = re.compile(
    r"(?:^|[_\-.])v(\d+(?:[._]\d+){1,3}|1\d{3,4})(?:$|[_\-.])",
    re.IGNORECASE,
)


def _format_compact_isovar_version(raw_ver: str) -> str:
    """Decode compact Isovar benchmark tags like ``v1107`` -> ``1.10.7``, ``v11071`` -> ``1.10.7.1``."""
    v = raw_ver.strip().lstrip("vV")
    if "_" in v:
        return v.replace("_", ".")
    if "." in v:
        return v
    if v.isdigit() and len(v) == 4 and v.startswith("1"):
        return f"{v[0]}.{v[1:3]}.{v[3]}"
    if v.isdigit() and len(v) == 5 and v.startswith("1"):
        return f"{v[0]}.{v[1:3]}.{v[3]}.{v[4]}"
    return v


def _guess_sample_from_name(name: str) -> str:
    """Extract a probable sample prefix from a filename or directory stem."""
    stem = name
    for ext in (".gz", ".tsv", ".csv", ".txt", ".fasta", ".fa", ".vcf", ".bam", ".cram", ".json"):
        if stem.lower().endswith(ext):
            stem = stem[: -len(ext)]
    # Common suffixes to strip
    suffix_pat = (
        r"[._-](?:antigen_prediction_proteoform_list|lens\.base_report|lens|full_proteins|"
        r"MHC_I\.all_epitopes|all_epitopes|nfcore_epitopeprediction|vaxrank_peptides|"
        r"topiary_fragments|topiary_predictions|topiary_sv_and_longread_fragments|"
        r"isovar_sv_rna|isovar_longread_rna|isovar_v\d+|isovar_orfdata_ncorfs|isovar|"
        r"orfdata_ncorfs|somatic_pass\.vep|somatic|germline|full_rna|pvacfuse|"
        r"deepsomatic|mutect2?|strelka2?|severus|manta|sniffles2?|clairs|longcalld|purple|"
        r"v\d+_\d+).*$"
    )
    cleaned = re.sub(suffix_pat, "", stem, flags=re.IGNORECASE)
    if cleaned:
        stem = cleaned
    # Avoid generic non-sample names
    if stem.lower() in {
        "custom",
        "altsplicing",
        "exitrons",
        "fusions",
        "long.indels",
        "prioritization",
        "predictions",
        "epytope",
        "mhc-i_neoepitopes_all",
        "candidate_predictions",
        "run_summary",
    }:
        return ""
    return stem.strip("._-")


_ILMN_TOKEN_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:ilmn|illumina|short[_-]read|wes|srr8615617|bwa[-_]?mem2?)(?:[^a-z0-9]|$)",
    re.IGNORECASE,
)
_PACBIO_TOKEN_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:pacbio|kinnex|hifi|pbmm2|isoseq|flnc|mas[-_]?iso|skera[-_]?split)(?:[^a-z0-9]|$)",
    re.IGNORECASE,
)
_ONT_TOKEN_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:ont|nanopore|promethion|minion|drna|dorado|guppy|clairs|map[-_]ont)(?:[^a-z0-9]|$)",
    re.IGNORECASE,
)
_PACBIO_READ_ID_RE = re.compile(
    r"^m\d{4,}_[0-9]{6}_[0-9]{6}(?:_s\d+)?/\d+/(?:ccs|\d+_\d+)$",
    re.IGNORECASE,
)
_ONT_READ_ID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}(?:$|[^0-9a-f])",
    re.IGNORECASE,
)
_ILMN_READ_ID_RE = re.compile(
    r"^[A-Za-z][A-Za-z0-9_-]*:\d+:[A-Za-z0-9-]+:\d+:\d+:\d+:\d+(?:$|[/\s])"
)
_KNOWN_PACBIO_SRA_PREFIXES: frozenset[str] = frozenset({"SRR40571719", "SRR28000130"})
_CWL_PG_RE = re.compile(r"/var/lib/cwl|\bcwltool\b|\btibanna\b|\btoil-cwl-runner\b", re.IGNORECASE)
_BGZF_EOF_BLOCK = bytes.fromhex("1f8b08040000000000ff0600424302001b0003000000000000000000")


def _classify_read_id(read_id: str) -> str:
    """Classify one sequencing read ID as ``PacBio``, ``ONT``, ``ILMN``, or ``""``."""
    rid = read_id.strip()
    if not rid:
        return ""
    if _PACBIO_READ_ID_RE.match(rid) or rid.lower().endswith("/ccs"):
        return "PacBio"
    if rid.split(".", 1)[0].upper() in _KNOWN_PACBIO_SRA_PREFIXES:
        return "PacBio"
    if _ONT_READ_ID_RE.match(rid):
        return "ONT"
    if _ILMN_READ_ID_RE.match(rid):
        return "ILMN"
    return ""


def _sniff_exacto_read_ids(path: Path, max_rows: int = 50) -> tuple[tuple[str, ...], list[str]]:
    """Infer DNA/RNA sequencing platforms directly from Exacto TSV read-name columns."""
    csv.field_size_limit(min(2**31 - 1, 50_000_000))
    techs: list[str] = []
    evidence: list[str] = []
    dna_seen: dict[str, str] = {}
    rna_seen: dict[str, str] = {}
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    try:
        with opener(path, "rt", encoding="utf-8", errors="replace", newline="") as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            fields = {c.lower(): c for c in (reader.fieldnames or [])}
            dna_col = fields.get("dna_variant_read_names", "")
            rna_col = fields.get("assembled_transcript_read_names", "")
            if not dna_col and not rna_col:
                return (), []
            for idx, row in enumerate(reader):
                if idx >= max_rows:
                    break
                if dna_col and row.get(dna_col):
                    for tok in row[dna_col].split(";")[:25]:
                        t = _classify_read_id(tok)
                        if t and t not in dna_seen:
                            dna_seen[t] = tok.strip()
                if rna_col and row.get(rna_col):
                    for tok in row[rna_col].split(";")[:25]:
                        t = _classify_read_id(tok)
                        if t and t not in rna_seen:
                            rna_seen[t] = tok.strip()
    except (OSError, csv.Error):
        return (), []

    for tech, sample_id in sorted(dna_seen.items()):
        techs.append(tech)
        evidence.append(f"dna_variant_read_names -> {tech} ({sample_id[:48]})")
    for tech, sample_id in sorted(rna_seen.items()):
        techs.append(tech)
        evidence.append(f"assembled_transcript_read_names -> {tech} ({sample_id[:48]})")
    return normalize_sequencing(techs), evidence


def _infer_sequencing_from_text(text: str) -> tuple[str, ...]:
    """Infer sequencing technologies using strict token boundaries (never matching e.g. 'star' inside 'start')."""
    techs: list[str] = []
    if _ILMN_TOKEN_RE.search(text) or re.search(r"(?:^|[\t\s:/_-])STAR(?:$|[\t\s:/_.-])", text) or "-ax sr" in text.lower():
        techs.append("ILMN")
    if _PACBIO_TOKEN_RE.search(text):
        techs.append("PacBio")
    if _ONT_TOKEN_RE.search(text):
        techs.append("ONT")
    return normalize_sequencing(techs)


def _infer_data_source_from_name(name: str) -> str:
    low = name.lower()
    if "smht" in low and ("kinnex" in low or "uwsc" in low or "flnc" in low):
        return "SMaHT_UW_Kinnex"
    m_srr = re.search(r"(SRR\d{6,})", name, flags=re.IGNORECASE)
    if m_srr:
        return m_srr.group(1).upper()
    if "smaht" in low and ("truth" in low or "pass.vep" in low or "somatic_pass" in low):
        return "SMaHT_DAC_truthset"
    return ""


def _read_head_lines(path: Path, max_lines: int = 80, max_bytes: int = 65536) -> list[str]:
    """Read up to ``max_lines`` lines (capped by ``max_bytes``), supporting ``.gz`` transparently."""
    lines: list[str] = []
    try:
        if path.suffix.lower() == ".gz":
            with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
                total = 0
                for _ in range(max_lines):
                    ln = fh.readline(8192)
                    if not ln:
                        break
                    lines.append(ln.rstrip("\r\n"))
                    total += len(ln)
                    if total >= max_bytes:
                        break
        else:
            with path.open("r", encoding="utf-8", errors="replace") as fh:
                total = 0
                for _ in range(max_lines):
                    ln = fh.readline(8192)
                    if not ln:
                        break
                    lines.append(ln.rstrip("\r\n"))
                    total += len(ln)
                    if total >= max_bytes:
                        break
    except OSError:
        return []
    return lines


def _parse_nextflow_log(log_path: Path) -> dict[str, Any]:
    """Extract workflow name, Nextflow version, git revision, launch cmd, and container tags from ``.nextflow.log``."""
    info: dict[str, Any] = {"evidence": [], "tool_versions": {}}
    lines = _read_head_lines(log_path, max_lines=200, max_bytes=131072)
    for ln in lines:
        if "N E X T F L O W" in ln and "version" in ln:
            m = re.search(r"version\s+([0-9A-Za-z._-]+)", ln)
            if m:
                info["engine_version"] = f"Nextflow {m.group(1)}"
                info["evidence"].append(f"{log_path.name}: Nextflow {m.group(1)}")
        elif "Launching `" in ln:
            m = re.search(r"Launching `([^`]+)`.*?revision:\s*([0-9a-fA-F]+)", ln)
            if m:
                info["workflow_script"] = m.group(1)
                info["revision"] = m.group(2)
                info["evidence"].append(f"{log_path.name}: Launching {m.group(1)} (rev {m.group(2)})")
            else:
                m2 = re.search(r"Launching `([^`]+)`", ln)
                if m2:
                    info["workflow_script"] = m2.group(1)
                    info["evidence"].append(f"{log_path.name}: Launching {m2.group(1)}")
        elif "DEBUG nextflow.cli.Launcher - $> " in ln:
            info["launch_cmd"] = ln.split("$> ", 1)[1].strip()
    return info


def _parse_nfcore_versions_yaml(yml_path: Path) -> dict[str, Any]:
    """Parse an nf-core ``*_software_mqc_versions.yml`` or ``software_versions.yml``."""
    out: dict[str, Any] = {"workflow_name": "", "pipeline_version": "", "engine_version": "", "tool_versions": {}, "evidence": []}
    try:
        data = yaml.safe_load(yml_path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return out
    if not isinstance(data, Mapping):
        return out
    for proc_name, tools in data.items():
        if not isinstance(tools, Mapping):
            continue
        if str(proc_name).lower() == "workflow":
            for k, v in tools.items():
                ks, vs = str(k).strip(), str(v).strip()
                if ks.lower() == "nextflow":
                    out["engine_version"] = f"Nextflow {vs}"
                elif "/" in ks or ks.lower() in PIPELINE_CATALOG:
                    out["workflow_name"] = ks
                    out["pipeline_version"] = vs
                    out["evidence"].append(f"{yml_path.name}: Workflow.{ks}={vs}")
        else:
            for k, v in tools.items():
                ks, vs = str(k).strip(), str(v).strip()
                if ks and vs:
                    out["tool_versions"][ks] = vs
    if out["engine_version"]:
        out["evidence"].append(f"{yml_path.name}: {out['engine_version']}")
    return out


@dataclass(frozen=True)
class SanityWarning:
    """Explicit provenance sanity check finding raised during cached-output sniffing."""

    code: str  # MULTI_SAMPLE_MIXED, DUPLICATE_PIPELINE_OUTPUT, AMBIGUOUS_WRAPPER_PIPELINE, SEQUENCING_CONFLICT, EMPTY_OR_TRUNCATED_ARTIFACT, UNPAIRED_COMPANION_FILE, HEADER_VS_FILENAME_CONFLICT
    severity: str  # warning, error
    path: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SniffedArtifact:
    """One cached pipeline output or genomics artifact identified on disk with version provenance."""

    path: str
    pipeline_id: str  # canonical tsarun catalog ID, "tsamerge", or "unknown"
    display_name: str
    artifact_role: str  # tsa_output, somatic_vcf, vep_vcf, germline_vcf, sv_vcf, tumor_rna_bam, tumor_dna_bam, tsamerge_bundle, ms_results
    tsamerge_format: str = ""
    metadata_file: str = ""
    sample_id: str = ""
    sequencing: tuple[str, ...] = ()
    data_source: str = ""
    genomics: str = ""
    orf_method: str = ""
    epitope_method: str = ""
    pipeline_version: str = ""
    version_confidence: str = "unknown"  # exact, inferred_schema, inferred_filename, unknown
    engine_version: str = ""
    tool_versions: dict[str, str] = field(default_factory=dict)
    candidate_pipelines: tuple[str, ...] = ()
    evidence: tuple[str, ...] = ()
    confidence: str = "medium"  # high, medium, low

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_precomputed_tsa(self, *, run_id: str = "", timepoints: Sequence[str] = ("T0",)) -> PrecomputedTSARun | None:
        """Convert a sniffed TSA output into a :class:`PrecomputedTSARun` ready for ``tsarun`` & ``tsamerge``."""
        if self.artifact_role != "tsa_output" or not self.tsamerge_format:
            return None
        rid = run_id.strip()
        if not rid:
            parts = [
                self.pipeline_id.replace("nf-core/", "").replace("/", "_").replace("-", "_"),
                self.orf_method.lower().replace("+", "_").replace("-", "_") if self.orf_method else "",
                "_".join(s.lower() for s in self.sequencing),
                "_".join(t.lower() for t in timepoints),
            ]
            # Deduplicate consecutive identical tokens (e.g. lens_lens)
            dedup: list[str] = []
            for p in parts:
                if p and (not dedup or dedup[-1] != p):
                    dedup.append(p)
            rid = "_".join(dedup) or "cached_run"
        meta: dict[str, str] = {
            "sniffed_pipeline_id": self.pipeline_id,
            "version_confidence": self.version_confidence,
        }
        if self.engine_version:
            meta["engine_version"] = self.engine_version
        if self.tool_versions:
            meta["tool_versions"] = json.dumps(self.tool_versions, sort_keys=True)
        if self.evidence:
            meta["sniff_evidence"] = "; ".join(self.evidence[:4])
        return PrecomputedTSARun(
            run_id=rid,
            format=self.tsamerge_format,
            file=self.path,
            timepoints=tuple(timepoints),
            sequencing=self.sequencing,
            data_source=self.data_source,
            source_kind="pipeline_output",
            genomics=self.genomics,
            orf_method=self.orf_method,
            epitope_method=self.epitope_method,
            pipeline_version=self.pipeline_version,
            metadata_file=self.metadata_file,
            metadata=meta,
        )


@dataclass(frozen=True)
class SniffReport:
    """Aggregated result of sniffing a file or directory of cached pipeline outputs."""

    root: str
    artifacts: tuple[SniffedArtifact, ...]
    unrecognized_files: tuple[str, ...] = ()
    sanity_warnings: tuple[SanityWarning, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "tsarun.sniff_report.v1",
            "root": self.root,
            "artifact_count": len(self.artifacts),
            "sanity_warning_count": len(self.sanity_warnings),
            "artifacts": [a.to_dict() for a in self.artifacts],
            "sanity_warnings": [w.to_dict() for w in self.sanity_warnings],
            "unrecognized_files": list(self.unrecognized_files),
        }

    def to_markdown(self) -> str:
        lines = [
            f"# tsarun Cached Output Sniff Report — `{self.root}`",
            "",
            f"- **Identified Artifacts:** {len(self.artifacts)}",
            f"- **Sanity Warnings:** {len(self.sanity_warnings)}",
            f"- **Unrecognized Files:** {len(self.unrecognized_files)}",
            "",
            "| Pipeline | Version | Ver. Conf | Engine | Role / Format | Sample | Seq | Path |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for a in self.artifacts:
            role_fmt = f"{a.artifact_role} (`{a.tsamerge_format}`)" if a.tsamerge_format else a.artifact_role
            lines.append(
                f"| `{a.pipeline_id}` | {a.pipeline_version or '-'} | `{a.version_confidence}` "
                f"| {a.engine_version or '-'} | {role_fmt} | {a.sample_id or '-'} "
                f"| {'+'.join(a.sequencing) or '?'} | `{Path(a.path).name}` |"
            )
        if self.sanity_warnings:
            lines.extend(["", "## Provenance Sanity Warnings"])
            for w in self.sanity_warnings:
                lines.append(f"- **[{w.severity.upper()}] `{w.code}`** (`{Path(w.path).name}`): {w.message}")
        if self.artifacts:
            lines.extend(["", "## Forensic Evidence"])
            for a in self.artifacts:
                ev = "; ".join(a.evidence) if a.evidence else "filename/schema match"
                tools = (
                    f" | tools: {', '.join(f'{k}={v}' for k, v in sorted(a.tool_versions.items())[:6])}"
                    if a.tool_versions
                    else ""
                )
                cands = f" | candidate_pipelines: {', '.join(a.candidate_pipelines)}" if a.candidate_pipelines else ""
                lines.append(f"- **`{a.pipeline_id}`** (`{Path(a.path).name}`): {ev}{tools}{cands}")
        return "\n".join(lines) + "\n"

    def to_patient_case(
        self,
        *,
        sample_id: str = "",
        cancer_type: str = "",
        hla_alleles: Sequence[str] = (),
        timepoint: str = "T0",
        allow_mixed_samples: bool = False,
    ) -> PatientCase:
        """Build a reusable :class:`PatientCase` populated from all sniffed cached outputs."""
        if not sample_id and not allow_mixed_samples:
            # Guard against silently mixing multiple samples (e.g. COLO829 + HCC1395) into one PatientCase!
            distinct_roots = sorted(
                {
                    re.split(r"[._-]", a.sample_id)[0].upper()
                    for a in self.artifacts
                    if a.sample_id
                }
            )
            if len(distinct_roots) > 1:
                raise ValueError(
                    f"Multiple distinct samples detected under {self.root} ({', '.join(distinct_roots)}). "
                    "Pass --sample-id <SAMPLE> to avoid mixing samples into a single PatientCase."
                )
        filtered = [
            a
            for a in self.artifacts
            if not sample_id
            or not a.sample_id
            or a.sample_id.lower() == sample_id.lower()
            or a.sample_id.lower().startswith((f"{sample_id.lower()}_", f"{sample_id.lower()}-", f"{sample_id.lower()}."))
        ]
        eff_sample = sample_id or next((a.sample_id for a in filtered if a.sample_id), "") or Path(self.root).name

        pre_runs: list[PrecomputedTSARun] = []
        seen_rids: set[str] = set()
        datasets: list[SequencingDataset] = []
        normal_ds: list[SequencingDataset] = []
        somatic_vcf = ""
        vep_vcf = ""
        germline_vcf = ""
        sv_vcfs: list[str] = []
        art_data_sources: list[str] = []

        for a in filtered:
            if a.artifact_role == "tsa_output" and a.tsamerge_format:
                pre = a.to_precomputed_tsa(timepoints=(timepoint,))
                if pre is not None:
                    rid = pre.run_id
                    if rid in seen_rids:
                        idx = 2
                        while f"{rid}_{idx}" in seen_rids:
                            idx += 1
                        pre = a.to_precomputed_tsa(run_id=f"{rid}_{idx}", timepoints=(timepoint,))
                        assert pre is not None
                    seen_rids.add(pre.run_id)
                    pre_runs.append(pre)
            elif a.artifact_role in {"tumor_rna_bam", "tumor_dna_bam"}:
                role = "tumor_rna" if a.artifact_role == "tumor_rna_bam" else "tumor_dna"
                is_cram = a.path.lower().endswith(".cram")
                seq_tech = a.sequencing[0] if a.sequencing else "ILMN"
                ds = SequencingDataset(
                    sequencing=seq_tech,
                    role=role,
                    assay="Kinnex" if "kinnex" in a.path.lower() else ("RNA" if role == "tumor_rna" else "WGS"),
                    data_source=a.data_source,
                    source_kind="aligned_reads",
                    bam="" if is_cram else a.path,
                    cram=a.path if is_cram else "",
                    metadata={"pipeline_id": a.pipeline_id, "pipeline_version": a.pipeline_version}
                    if a.pipeline_version
                    else {},
                )
                datasets.append(ds)
            elif a.artifact_role == "somatic_vcf" and not somatic_vcf:
                somatic_vcf = a.path
                if a.data_source:
                    art_data_sources.append(a.data_source)
            elif a.artifact_role == "vep_vcf":
                vep_vcf = vep_vcf or a.path
                somatic_vcf = somatic_vcf or a.path
                if a.data_source:
                    art_data_sources.append(a.data_source)
            elif a.artifact_role == "germline_vcf" and not germline_vcf:
                germline_vcf = a.path
            elif a.artifact_role == "sv_vcf":
                sv_vcfs.append(a.path)

        arts: list[MaterializedArtifacts] = []
        if somatic_vcf or vep_vcf or sv_vcfs or germline_vcf:
            arts.append(
                MaterializedArtifacts(
                    genomics_pipeline="",
                    data_source=normalize_data_source("+".join(art_data_sources)),
                    source_kind="truthset" if any("truthset" in s.lower() for s in art_data_sources) else "pipeline_output",
                    somatic_vcf=somatic_vcf,
                    vep_vcf=vep_vcf,
                    germline_vcf=germline_vcf,
                    sv_vcfs=tuple(sv_vcfs),
                )
            )

        tp_map: dict[str, TimepointData] = {}
        if datasets or arts:
            tp_map[timepoint] = TimepointData(
                timepoint=timepoint,
                sample_name=eff_sample,
                datasets=tuple(datasets),
                artifacts=tuple(arts),
            )

        return PatientCase(
            sample_id=eff_sample,
            cancer_type=cancer_type,
            hla_alleles=tuple(hla_alleles),
            germline_vcf=germline_vcf,
            normal_datasets=tuple(normal_ds),
            timepoints=tp_map,
            precomputed_tsa=tuple(pre_runs),
            metadata={"discovered_from": self.root},
        )


def _sniff_bam_or_cram(path: Path) -> SniffedArtifact | None:
    """Sniff aligner, pipeline, version, and sequencing tech from BAM/CRAM ``@PG`` headers."""
    samtools = shutil.which("samtools")
    tool_versions: dict[str, str] = {}
    pg_lines: list[str] = []
    evidence: list[str] = []
    if samtools:
        try:
            proc = subprocess.run(
                [samtools, "view", "-H", str(path)],
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
            if proc.returncode == 0:
                pg_lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("@PG")]
        except (OSError, subprocess.TimeoutExpired):
            pg_lines = []

    joined_pg = "\n".join(pg_lines)
    low_pg = joined_pg.lower()
    low_name = path.name.lower()

    for ln in pg_lines:
        fields = dict(tok.split(":", 1) for tok in ln.split("\t")[1:] if ":" in tok)
        prog = fields.get("PN") or fields.get("ID") or ""
        vn = fields.get("VN") or ""
        if prog and vn and prog.lower() != "samtools":
            tool_versions[prog] = vn.split(" (")[0].strip()

    is_rna = any(
        tok in low_pg or tok in low_name
        for tok in ("isoseq", "kinnex", "flnc", "star", "rna", "splice", "skera", "refine", "cluster2", "srr8615617")
    )
    role = "tumor_rna_bam" if is_rna else "tumor_dna_bam"

    seq = _infer_sequencing_from_text(path.name + " " + joined_pg)
    if not seq:
        if "pbmm2" in low_pg or "ccs" in low_pg:
            seq = ("PacBio",)
        elif "map-ont" in low_pg or "dorado" in low_pg:
            seq = ("ONT",)
        elif "bwa" in low_pg or "star" in low_pg or "-ax sr" in low_pg:
            seq = ("ILMN",)

    is_cwl = bool(_CWL_PG_RE.search(joined_pg))
    pipeline_id = "unknown"
    display_name = "Aligned BAM/CRAM"
    pipeline_version = ""
    ver_conf = "unknown"
    engine_ver = ""
    cand_pipes: tuple[str, ...] = ()

    if is_cwl and ("pbmm2" in low_pg or "star" in low_pg):
        pipeline_id = "smaht-dac-rna" if is_rna else "smaht-dac"
        display_name = "SMaHT-DAC-RNA" if is_rna else "SMaHT-DAC"
        engine_ver = "CWL (/var/lib/cwl)"
        if "pbmm2" in tool_versions:
            pipeline_version = f"pbmm2 {tool_versions['pbmm2']}"
            ver_conf = "exact"
        elif "STAR" in tool_versions:
            pipeline_version = f"STAR {tool_versions['STAR']}"
            ver_conf = "exact"
        evidence.append("@PG CL contains CWL runtime path (SMaHT DAC CWL workflow)")
    elif "parabricks" in low_pg:
        pipeline_id = "magnetar"
        display_name = "Magnetar"
        evidence.append("@PG references NVIDIA Parabricks")
    elif "pbmm2" in tool_versions:
        # Standalone pbmm2 without CWL/nf-core logs could come from several PacBio workflows -> never guess!
        pipeline_version = f"pbmm2 {tool_versions['pbmm2']}"
        ver_conf = "exact"
        display_name = "pbmm2 alignment"
        cand_pipes = ("smaht-dac-rna", "nexus-lr") if is_rna else ("smaht-dac", "nf-core/pacsomatic", "hifi-somatic-wdl", "magnetar", "nexus-lr")
    elif "STAR" in tool_versions:
        pipeline_version = f"STAR {tool_versions['STAR']}"
        ver_conf = "exact"
        display_name = "STAR RNA alignment"
        cand_pipes = ("nf-core/rnaseq", "nf-core/rnafusion", "smaht-dac-rna", "lens", "nextneopi", "magnetar")
    elif "minimap2" in tool_versions:
        pipeline_version = f"minimap2 {tool_versions['minimap2']}"
        ver_conf = "exact"
        display_name = "minimap2 alignment"
        cand_pipes = ("wf-transcriptomes", "nexus-lr", "lrsomatic") if ("PacBio" in seq or "ONT" in seq) else ()
    elif "bwa-mem2" in tool_versions or "bwa" in tool_versions:
        k = "bwa-mem2" if "bwa-mem2" in tool_versions else "bwa"
        pipeline_version = f"{k} {tool_versions[k]}"
        ver_conf = "exact"
        display_name = f"{k} alignment"
        cand_pipes = ("nf-core/sarek", "magnetar", "immunonx", "nexus-sr", "nextneopi")

    for k, v in sorted(tool_versions.items())[:5]:
        evidence.append(f"@PG {k}={v}")
    if not evidence:
        evidence.append(f"filename={path.name}")

    return SniffedArtifact(
        path=str(path),
        pipeline_id=pipeline_id,
        display_name=display_name,
        artifact_role=role,
        sample_id=_guess_sample_from_name(path.name),
        sequencing=seq,
        data_source=_infer_data_source_from_name(path.name),
        genomics=display_name if pipeline_id in PIPELINE_CATALOG else "",
        pipeline_version=pipeline_version,
        version_confidence=ver_conf,
        engine_version=engine_ver,
        tool_versions=tool_versions,
        candidate_pipelines=cand_pipes,
        evidence=tuple(evidence),
        confidence="high" if (pipeline_id != "unknown" and tool_versions) else ("medium" if tool_versions else "low"),
    )


def _sniff_vcf(path: Path) -> SniffedArtifact:
    """Sniff variant caller, VEP annotation, and caller versions from VCF ``##`` meta headers."""
    lines = _read_head_lines(path, max_lines=250, max_bytes=131072)
    meta = [ln for ln in lines if ln.startswith("##")]
    joined = "\n".join(meta)
    low = joined.lower()
    low_name = path.name.lower()

    tool_versions: dict[str, str] = {}
    evidence: list[str] = []
    pipeline_id = "unknown"
    display_name = "VCF"
    pipeline_version = ""
    ver_conf = "unknown"
    cand_pipes_list: list[str] = []

    # Uniquely identifying wrapper callers vs shared callers (recorded in candidate_pipelines without false attribution!)
    # (pattern, tool_name, unique_pipeline_id_or_empty, candidate_pipelines)
    caller_patterns: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
        (r"##VEP=\"?([^\"\n;]+)", "vep", "", ()),
        (r"##source=PURPLE[_\s-]*v?([0-9A-Za-z._-]+)?", "purple", "nf-core/oncoanalyser", ("nf-core/oncoanalyser",)),
        (r"##source=longcallD[_\s-]*v?([0-9A-Za-z._-]+)?", "longcallD", "smaht-dac", ("smaht-dac",)),
        (r"##source=DeepSomatic[_\s-]*v?([0-9A-Za-z._-]+)?", "deepsomatic", "", ("magnetar", "nf-core/pacsomatic", "hifi-somatic-wdl", "nexus-lr")),
        (r"##source=Severus[_\s-]*v?([0-9A-Za-z._-]+)?", "severus", "", ("magnetar", "nf-core/pacsomatic", "hifi-somatic-wdl", "smaht-dac", "nexus-lr")),
        (r"##source=Sniffles[2]?[_\s-]*v?([0-9A-Za-z._-]+)?", "sniffles", "", ("smaht-dac", "lrsomatic", "nexus-lr")),
        (r"##source=Manta[_\s-]*v?([0-9A-Za-z._-]+)?", "manta", "", ("nf-core/sarek", "smaht-dac", "magnetar", "nexus-sr")),
        (r"##source=strelka[2]?[_\s-]*v?([0-9A-Za-z._-]+)?", "strelka2", "", ("nf-core/sarek", "smaht-dac", "immunonx", "nextneopi", "nexus-sr")),
        (r"##source=ClairS[_\s-]*v?([0-9A-Za-z._-]+)?", "clairs", "", ("wf-somatic-variation", "nexus-lr", "lrsomatic")),
        (r"##GATKCommandLine=<ID=Mutect2,.*?Version=\"?([0-9A-Za-z._-]+)", "mutect2", "", ("nf-core/sarek", "gatk4-mutect2-wdl", "immunonx", "nextneopi", "nexus-sr")),
        (r"##SentieonCommandLine\.[A-Za-z0-9_]+=<.*?Version=\"?([0-9A-Za-z._-]+)", "sentieon", "", ("smaht-dac",)),
        (r"##bcftools_[a-z]+Version=([0-9A-Za-z._+-]+)", "bcftools", "", ()),
    )
    for pat, tool_name, unique_pid, cands in caller_patterns:
        m = re.search(pat, joined, flags=re.IGNORECASE)
        if m:
            ver = (m.group(1) or "present").strip()
            tool_versions[tool_name] = ver
            evidence.append(f"VCF header {tool_name}={ver}")
            for c in cands:
                if c not in cand_pipes_list:
                    cand_pipes_list.append(c)
            if unique_pid and pipeline_id == "unknown":
                pipeline_id = unique_pid
                display_name = get_pipeline(unique_pid).display_name
            if ver != "present" and not pipeline_version and tool_name not in {"vep", "bcftools"}:
                pipeline_version = f"{tool_name} {ver}"
                ver_conf = "exact"

    has_csq = "id=csq," in low
    if has_csq and "vep" not in tool_versions:
        tool_versions["vep"] = "annotated (CSQ)"
        evidence.append("VCF header ##INFO=<ID=CSQ,...> (Ensembl VEP)")
    dsrc = _infer_data_source_from_name(path.name)
    if re.search(r"##FILTER=<ID=PASS,.*SMaHT.*PASS", joined, flags=re.IGNORECASE):
        dsrc = "SMaHT_DAC_truthset"
        evidence.append('VCF header ##FILTER=<ID=PASS,Description="SMaHT ... PASS"> (SMaHT_DAC_truthset)')
    elif "crosstech" in low or "crosscaller" in low or "smaht_tier" in low:
        pipeline_id = "smaht-dac"
        display_name = "SMaHT-DAC"
        evidence.append("VCF header contains SMaHT-DAC cross-tech consensus tier annotations")

    if "germline" in low_name or "deepvariant" in low or "haplotypecaller" in low:
        role = "germline_vcf"
    elif "sv" in re.split(r"[._-]", low_name) or any(k in tool_versions for k in ("severus", "manta", "sniffles")):
        role = "sv_vcf"
    elif has_csq or ".vep." in low_name:
        role = "vep_vcf"
    else:
        role = "somatic_vcf"

    return SniffedArtifact(
        path=str(path),
        pipeline_id=pipeline_id,
        display_name=display_name,
        artifact_role=role,
        sample_id=_guess_sample_from_name(path.name),
        sequencing=_infer_sequencing_from_text(path.name + " " + joined),
        data_source=dsrc,
        genomics=display_name if pipeline_id in PIPELINE_CATALOG else "",
        pipeline_version=pipeline_version,
        version_confidence=ver_conf,
        tool_versions=tool_versions,
        candidate_pipelines=tuple(cand_pipes_list) if pipeline_id == "unknown" else (),
        evidence=tuple(evidence) or (f"VCF file {path.name}",),
        confidence="high" if (pipeline_id != "unknown" or dsrc) else ("medium" if tool_versions else "low"),
    )


def _sniff_tabular_or_fasta_file(path: Path) -> SniffedArtifact | None:
    """Identify a standalone TSA tabular or FASTA file and sniff its generating pipeline & version."""
    lines = _read_head_lines(path, max_lines=30, max_bytes=65536)
    if not lines:
        return None

    comment_meta: dict[str, str] = {}
    data_lines: list[str] = []
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        if s.startswith("#"):
            body = s.lstrip("#").strip()
            if "=" in body:
                k, v = body.split("=", 1)
                comment_meta[k.strip().lower()] = v.strip()
        else:
            data_lines.append(s)

    if not data_lines:
        return None

    low_name = path.name.lower()
    sample = _guess_sample_from_name(path.name)
    seq = _infer_sequencing_from_text(path.name + " " + " ".join(comment_meta.values()))
    data_src = normalize_data_source(
        comment_meta.get("data_source") or _infer_data_source_from_name(path.name)
    )

    # --- FASTA files ---
    if data_lines[0].startswith(">"):
        hdr0 = data_lines[0][1:].strip()
        if "isovar" in low_name or "iso11" in hdr0.lower() or "isosv" in hdr0.lower():
            m_ver = _FILENAME_VERSION_RE.search(path.name)
            p_ver = _format_compact_isovar_version(m_ver.group(1)) if m_ver else ""
            ver_conf = "inferred_filename" if p_ver else "unknown"
            meta_tsv = ""
            cand_tsv = path.with_suffix(".proteins.tsv")
            if cand_tsv.is_file():
                meta_tsv = str(cand_tsv)
            ev = [f"FASTA header/name matches Isovar ({path.name})"]
            if p_ver:
                ev.append(f"filename version tag -> {p_ver}")
            return SniffedArtifact(
                path=str(path),
                pipeline_id="isovar",
                display_name="isovar",
                artifact_role="tsa_output",
                tsamerge_format="isovar_fasta",
                metadata_file=meta_tsv,
                sample_id=sample,
                sequencing=seq,
                data_source=data_src,
                orf_method="isovar",
                epitope_method="tsamerge",
                pipeline_version=p_ver,
                version_confidence=ver_conf,
                evidence=tuple(ev),
                confidence="high",
            )
        if "pvacfuse" in low_name or "pvacseq" in low_name or hdr0.startswith("MT."):
            is_fuse = "pvacfuse" in low_name
            return SniffedArtifact(
                path=str(path),
                pipeline_id="pvactools",
                display_name="pVACtools",
                artifact_role="tsa_output",
                tsamerge_format="pvacfuse" if is_fuse else "pvacseq",
                sample_id=sample,
                sequencing=seq,
                data_source=data_src,
                orf_method="pVACfuse" if is_fuse else "pVACseq",
                epitope_method="pVACtools",
                evidence=(f"FASTA matches pVACtools ({hdr0[:60]})",),
                confidence="high" if hdr0.startswith("MT.") or "pvac" in low_name else "medium",
            )
        if "exacto" in low_name or "proteoform" in hdr0.lower():
            return SniffedArtifact(
                path=str(path),
                pipeline_id="exacto",
                display_name="Exacto",
                artifact_role="tsa_output",
                tsamerge_format="exacto_fasta",
                sample_id=sample,
                sequencing=seq,
                data_source=data_src,
                orf_method="Exacto",
                epitope_method="tsamerge",
                evidence=(f"FASTA matches Exacto ({path.name})",),
                confidence="medium",
            )
        return None

    # --- Tabular CSV / TSV files ---
    hdr_line = data_lines[0]
    delim = "\t" if hdr_line.count("\t") >= hdr_line.count(",") else ","
    try:
        cols = next(csv.reader([hdr_line], delimiter=delim))
    except csv.Error:
        return None
    col_set = {c.strip() for c in cols if c.strip()}
    col_low = {c.lower() for c in col_set}
    first_row: dict[str, str] = {}
    if len(data_lines) >= 2:
        try:
            vals = next(csv.reader([data_lines[1]], delimiter=delim))
            first_row = {k.strip(): v.strip() for k, v in zip(cols, vals)}
        except csv.Error:
            first_row = {}

    # 1. Topiary predictions CSV/TSV
    if {"peptide", "allele", "percentile_rank"} <= col_low and (
        "prediction_method_name" in col_low or "fragment_id" in col_low or "predictor_version" in col_low
    ):
        tool_vers: dict[str, str] = {}
        ev: list[str] = ["Topiary predictions schema (peptide, allele, percentile_rank)"]
        pred_name = first_row.get("prediction_method_name", "")
        pred_ver = first_row.get("predictor_version", "") or first_row.get("software_version", "")
        top_ver = comment_meta.get("topiary_version") or (
            comment_meta.get("version") if "topiary" in comment_meta.get("format", "").lower() else ""
        )
        if pred_name and pred_ver:
            tool_vers[pred_name] = pred_ver
            ev.append(f"predictor_version: {pred_name}={pred_ver}")
        if first_row.get("model_name"):
            tool_vers["model"] = first_row["model_name"]
        if top_ver:
            p_ver, v_conf = top_ver, "exact"
            ev.append(f"#topiary_version={top_ver}")
        elif {"fragment_id", "measurement_context", "weights_sha256"} <= col_low:
            p_ver, v_conf = ">=6.0 (v6 prediction schema)", "inferred_schema"
            ev.append("v6 columns present: fragment_id, measurement_context, weights_sha256")
        else:
            p_ver, v_conf = "<6.0", "inferred_schema"
        return SniffedArtifact(
            path=str(path),
            pipeline_id="topiary",
            display_name="Topiary",
            artifact_role="tsa_output",
            tsamerge_format="topiary_predictions",
            sample_id=first_row.get("sample_name") or sample,
            sequencing=seq,
            data_source=data_src,
            genomics=comment_meta.get("genomics_pipeline") or comment_meta.get("genomics") or "",
            orf_method=comment_meta.get("orf_method") or "",
            epitope_method="Topiary",
            pipeline_version=p_ver,
            version_confidence=v_conf,
            tool_versions=tool_vers,
            evidence=tuple(ev),
            confidence="high",
        )

    # 2. Topiary fragments TSV
    if {"fragment_id", "source_type", "sequence"} <= col_low:
        ev = ["Topiary ProteinFragment TSV (fragment_id, source_type, sequence)"]
        sw_ver = comment_meta.get("topiary_version") or comment_meta.get("version") or ""
        if sw_ver:
            p_ver, v_conf = sw_ver, "exact"
            ev.append(f"#topiary_version={sw_ver}")
        elif "annotations" in col_low:
            p_ver, v_conf = ">=6.0 (v6 fragment annotations schema)", "inferred_schema"
            ev.append("v6 column present: annotations JSON")
        else:
            p_ver, v_conf = ">=5.0", "inferred_schema"
        orf_m = comment_meta.get("orf_method") or ""
        if not orf_m:
            st_val = (first_row.get("source_type") or "").lower()
            ann_val = (first_row.get("annotations") or "").lower()
            if "oncoref" in st_val or "oncoref" in ann_val:
                orf_m = "varcode+oncoref"
            elif "rna_assembled" in st_val or "isovar" in ann_val:
                orf_m = "isovar"
            elif "varcode" in st_val or "varcode.dna" in ann_val:
                orf_m = "varcode"
        return SniffedArtifact(
            path=str(path),
            pipeline_id="topiary",
            display_name="Topiary",
            artifact_role="tsa_output",
            tsamerge_format="topiary_fragments",
            sample_id=first_row.get("sample_name") or sample,
            sequencing=seq,
            data_source=data_src,
            genomics=comment_meta.get("genomics_pipeline") or comment_meta.get("genomics") or "",
            orf_method=orf_m,
            epitope_method="Topiary",
            pipeline_version=p_ver,
            version_confidence=v_conf,
            evidence=tuple(ev),
            confidence="high",
        )

    # 3. LENS report TSV
    if {"peptide", "pep_context", "antigen_source"} <= col_low:
        has_cid = "candidate_id" in col_low or "lens_candidate_id" in col_low
        p_ver = ">=1.9 (candidate_id schema)" if has_cid else "<1.9 (legacy report schema)"
        ev = ["LENS report columns (peptide, pep_context, antigen_source)"]
        if has_cid:
            ev.append(
                "lens_candidate_id column present (sanitized LENS >=1.9)"
                if "lens_candidate_id" in col_low
                else "candidate_id column present (LENS >=1.9 / 1.9.4-dev schema)"
            )
        return SniffedArtifact(
            path=str(path),
            pipeline_id="lens",
            display_name="LENS",
            artifact_role="tsa_output",
            tsamerge_format="lens_report",
            sample_id=sample,
            sequencing=seq,
            data_source=data_src,
            genomics="immunoNX",
            orf_method="LENS",
            epitope_method="LENS",
            pipeline_version=p_ver,
            version_confidence="inferred_schema",
            evidence=tuple(ev),
            confidence="high",
        )

    # 4. Exacto proteoform TSV
    if {"proteoform_id", "amino_acid_sequence", "is_mutant_proteoform"} <= col_low or {
        "proteoform_id",
        "mutant_amino_acid_segments",
    } <= col_low:
        has_dna_col = "has_somatic_dna_variant" in col_low
        ev = ["Exacto proteoform TSV (proteoform_id, is_mutant_proteoform, mutant_amino_acid_segments)"]
        read_seq, read_ev = _sniff_exacto_read_ids(path)
        if read_ev:
            ev.extend(read_ev)
        eff_seq = read_seq or seq
        return SniffedArtifact(
            path=str(path),
            pipeline_id="exacto",
            display_name="Exacto",
            artifact_role="tsa_output",
            tsamerge_format="exacto_tsv",
            sample_id=sample,
            sequencing=eff_seq,
            data_source=data_src,
            orf_method="Exacto",
            epitope_method="tsamerge",
            pipeline_version=">=0.2 (integrated DNA+RNA schema)" if has_dna_col else "",
            version_confidence="inferred_schema" if has_dna_col else "unknown",
            evidence=tuple(ev),
            confidence="high",
        )

    # 5. pVACseq / pVACtools epitopes TSV
    if {"chromosome", "hla allele", "mt epitope seq"} <= col_low or (
        {"chromosome", "hgvsp", "hla allele", "peptide length"} <= col_low
    ):
        has_mane = "mane select" in col_low
        has_cds_flags = "transcript cds flags" in col_low
        if has_mane and has_cds_flags:
            p_ver, v_conf = ">=4.0 (MANE Select + CDS Flags schema)", "inferred_schema"
        elif "canonical" in col_low:
            p_ver, v_conf = ">=3.0 (Canonical column schema)", "inferred_schema"
        else:
            p_ver, v_conf = "<3.0", "inferred_schema"
        # Look for paired full_proteins.fasta or MHC_Class_I.fa
        paired_fa = ""
        for cand in (
            path.parent / f"{sample}.full_proteins.fasta",
            path.parent / f"{sample}.MHC_Class_I.fa",
        ):
            if cand.is_file():
                paired_fa = str(cand)
                break
        ev = ["pVACtools epitope TSV (Chromosome, HLA Allele, HGVSp)"]
        if has_mane:
            ev.append("MANE Select & Transcript CDS Flags columns -> pVACtools >=4.0")
        return SniffedArtifact(
            path=paired_fa or str(path),
            pipeline_id="pvactools",
            display_name="pVACtools",
            artifact_role="tsa_output",
            tsamerge_format="pvacseq",
            metadata_file=str(path) if paired_fa else "",
            sample_id=sample,
            sequencing=seq,
            data_source=data_src,
            orf_method="pVACseq",
            epitope_method="pVACtools",
            pipeline_version=p_ver,
            version_confidence=v_conf,
            evidence=tuple(ev),
            confidence="high",
        )

    # 6. ScanNeo2 prioritization / variant-effects table
    if {"mt_epitope_seq", "var_type"} <= col_low or {"mt_subseq", "aa_var_start"} <= col_low:
        return SniffedArtifact(
            path=str(path),
            pipeline_id="scanneo2",
            display_name="ScanNeo2",
            artifact_role="tsa_output",
            tsamerge_format="scanneo2",
            sample_id=sample or _guess_sample_from_name(path.parent.parent.parent.name),
            sequencing=seq,
            data_source=data_src,
            orf_method="ScanNeo2",
            epitope_method="ScanNeo2",
            evidence=("ScanNeo2 columns (mt_epitope_seq / mt_subseq, var_type)",),
            confidence="high",
        )

    # 7. Isovar CSV (v2.x protein-sequences vs v1.x read-evidence schema)
    is_iso_v2 = {"variant", "amino_acids", "mutation_start_idx", "num_supporting_reads"} <= col_low
    is_iso_v1 = {"variant", "overlapping_gene_names", "num_total_reads", "num_alt_reads"} <= col_low
    if is_iso_v2 or is_iso_v1:
        m_ver = _FILENAME_VERSION_RE.search(path.name)
        if m_ver:
            p_ver = _format_compact_isovar_version(m_ver.group(1))
            v_conf = "inferred_filename"
            ev = [f"Isovar CSV ({'v2' if is_iso_v2 else 'v1'} schema)", f"filename version tag -> {p_ver}"]
        elif is_iso_v2:
            p_ver = ">=2.0 (v2 protein-sequences schema)"
            v_conf = "inferred_schema"
            ev = ["Isovar v2 protein-sequences CSV (amino_acids, mutation_start_idx, num_supporting_reads)"]
        else:
            p_ver = "1.x (v1 read-evidence CSV schema)"
            v_conf = "inferred_schema"
            ev = ["Isovar v1 CSV (overlapping_gene_names, num_total_reads, num_alt_reads)"]
        return SniffedArtifact(
            path=str(path),
            pipeline_id="isovar",
            display_name="isovar",
            artifact_role="tsa_output",
            tsamerge_format="isovar_csv",
            sample_id=sample,
            sequencing=seq,
            data_source=data_src,
            orf_method="isovar",
            epitope_method="tsamerge",
            pipeline_version=p_ver,
            version_confidence=v_conf,
            evidence=tuple(ev),
            confidence="high",
        )

    # 8. Vaxrank peptides CSV
    if (
        "vaxrank" in low_name
        and ({"mutant_protein_sequence", "vaccine_peptide"} & col_low or {"gene", "peptide"} <= col_low or "top_epitope_score" in col_low)
    ) or {"vaccine_peptide", "mutant_protein_sequence"} <= col_low:
        return SniffedArtifact(
            path=str(path),
            pipeline_id="vaxrank",
            display_name="Vaxrank",
            artifact_role="tsa_output",
            tsamerge_format="vaxrank_csv",
            sample_id=sample,
            sequencing=seq,
            data_source=data_src,
            orf_method="isovar",
            epitope_method="Vaxrank",
            evidence=(f"Vaxrank peptide CSV ({path.name})",),
            confidence="high",
        )

    # 9. Hartwig / nf-core/oncoanalyser NEO TSV
    if {"neid", "updreamaa"} & col_low or {"neid", "novelaminoacids"} <= col_low or {"neid", "novelaa"} <= col_low or {
        "neids",
        "effectivetpm",
    } <= col_low:
        return SniffedArtifact(
            path=str(path),
            pipeline_id="nf-core/oncoanalyser",
            display_name="oncoanalyser",
            artifact_role="tsa_output",
            tsamerge_format="oncoanalyser",
            sample_id=first_row.get("SampleId") or sample,
            sequencing=seq,
            data_source=data_src,
            genomics="oncoanalyser",
            orf_method="hmftools-NEO",
            epitope_method="hmftools-NEO",
            evidence=("Hartwig hmftools-NEO schema (NeId, NovelAA / EffectiveTpm)",),
            confidence="high",
        )

    # 10. SNAF T_candidates
    if path.name == "T_candidates.txt" or ({"uid", "neoantigen"} <= col_low):
        return SniffedArtifact(
            path=str(path),
            pipeline_id="snaf",
            display_name="SNAF",
            artifact_role="tsa_output",
            tsamerge_format="snaf",
            sample_id=sample,
            sequencing=seq,
            data_source=data_src,
            orf_method="SNAF",
            epitope_method="SNAF",
            evidence=(f"SNAF splicing neoantigen table ({path.name})",),
            confidence="high",
        )

    # 11. iPepGen
    if {"pepquery_confident", "blast_novel"} & col_low:
        return SniffedArtifact(
            path=str(path),
            pipeline_id="ipepgen",
            display_name="iPepGen",
            artifact_role="tsa_output",
            tsamerge_format="ipepgen",
            sample_id=sample,
            sequencing=seq,
            data_source=data_src,
            orf_method="iPepGen",
            epitope_method="iPepGen",
            evidence=("iPepGen table (pepquery_confident / blast_novel)",),
            confidence="high",
        )

    # 12. Standalone NeoFuse fusion neoantigen table
    if {"fusion", "fusion_peptide"} <= col_low or ({"gene1", "gene2", "fusion_peptide"} <= col_low):
        return SniffedArtifact(
            path=str(path),
            pipeline_id="neofuse",
            display_name="NeoFuse",
            artifact_role="tsa_output",
            tsamerge_format="nextneopi",
            sample_id=sample,
            sequencing=seq,
            data_source=data_src,
            orf_method="NeoFuse",
            epitope_method="NeoFuse",
            evidence=("NeoFuse fusion peptide TSV (Fusion, Fusion_Peptide)",),
            confidence="high",
        )

    # 13. FragPipe / MSFragger immunopeptidomics peptide.tsv / psm.tsv
    if {"peptide", "assigned modifications"} <= col_low and (
        {"hyperscore", "peptideprophet probability", "probability"} & col_low or "spectral count" in col_low
    ):
        return SniffedArtifact(
            path=str(path),
            pipeline_id="fragpipe",
            display_name="FragPipe/MSFragger",
            artifact_role="ms_results",
            sample_id=sample or path.parent.name,
            evidence=("FragPipe/MSFragger peptide/PSM table (Peptide, Assigned Modifications, Probability/Hyperscore)",),
            confidence="high",
        )

    return None


def _sniff_pipeline_directory(dirpath: Path) -> list[SniffedArtifact] | None:
    """Detect self-contained pipeline output directories before descending into internal files.

    Returns ``None`` if ``dirpath`` is not itself a recognizable pipeline run root (so the caller
    descends into its children). Returns a non-empty list of :class:`SniffedArtifact`s when claimed.
    """
    # 1. tsamerge output bundle
    runs_files = sorted(list(dirpath.glob("*_runs.json")) + list(dirpath.glob("*_runs.tsv")))
    clean_peps = sorted(dirpath.glob("*_clean_peptides.tsv"))
    if runs_files and clean_peps:
        sample = clean_peps[0].name.replace("_clean_peptides.tsv", "")
        ver = ""
        ev = [f"tsamerge bundle ({clean_peps[0].name}, {runs_files[0].name})"]
        readme = dirpath / "README.md"
        if readme.is_file():
            txt = readme.read_text(encoding="utf-8", errors="replace")[:4000]
            m = re.search(r"tsamerge\s+v?(\d+\.\d+\.\d+)", txt)
            if m:
                ver = m.group(1)
                ev.append(f"README.md: tsamerge {ver}")
        if not ver:
            for pdf in sorted(dirpath.glob("*_report.pdf")):
                try:
                    raw_pdf = pdf.read_bytes()[:8192].decode("latin-1", errors="ignore")
                    m_pdf = re.search(r"tsamerge\s+v?(\d+\.\d+\.\d+)", raw_pdf)
                    if m_pdf:
                        ver = m_pdf.group(1)
                        ev.append(f"{pdf.name}: Author tsamerge {ver}")
                        break
                except OSError:
                    pass
        return [
            SniffedArtifact(
                path=str(dirpath),
                pipeline_id="tsamerge",
                display_name="tsamerge",
                artifact_role="tsamerge_bundle",
                sample_id=sample,
                pipeline_version=ver,
                version_confidence="exact" if ver else "unknown",
                evidence=tuple(ev),
                confidence="high",
            )
        ]

    # 2. nf-core pipeline output dir (pipeline_info/*software*versions.yml)
    pinfo = dirpath / "pipeline_info"
    if pinfo.is_dir():
        ver_ymls = sorted(pinfo.glob("*versions*.yml")) + sorted(pinfo.glob("*versions*.yaml"))
        parsed_nf: dict[str, Any] = {}
        if ver_ymls:
            parsed_nf = _parse_nfcore_versions_yaml(ver_ymls[0])
        wf_name = str(parsed_nf.get("workflow_name") or "")
        if not wf_name and ver_ymls:
            stem = ver_ymls[0].name.lower()
            for cand_id in PIPELINE_CATALOG:
                if cand_id.replace("/", "_").replace("-", "_") in stem:
                    wf_name = cand_id
                    break
        if wf_name:
            pid = wf_name.lower() if wf_name.lower() in PIPELINE_CATALOG else "unknown"
            spec = PIPELINE_CATALOG.get(pid)
            p_ver = str(parsed_nf.get("pipeline_version") or "")
            eng_ver = str(parsed_nf.get("engine_version") or "")
            tools = dict(parsed_nf.get("tool_versions") or {})
            ev = list(parsed_nf.get("evidence") or [])

            if pid == "nf-core/epitopeprediction":
                results: list[SniffedArtifact] = []
                # Discover top-level or predictions/*.tsv per sample
                tsvs = sorted(
                    f
                    for f in list(dirpath.glob("*.tsv")) + list((dirpath / "predictions").glob("*.tsv") if (dirpath / "predictions").is_dir() else [])
                    if f.is_file()
                )
                for tsv in tsvs:
                    samp = _guess_sample_from_name(tsv.name)
                    fa_cand = dirpath / "epytope" / f"{samp}.fasta"
                    results.append(
                        SniffedArtifact(
                            path=str(tsv),
                            pipeline_id=pid,
                            display_name=spec.display_name if spec else wf_name,
                            artifact_role="tsa_output",
                            tsamerge_format="nfcore_epitopeprediction",
                            metadata_file=str(fa_cand) if fa_cand.is_file() else "",
                            sample_id=samp,
                            sequencing=_infer_sequencing_from_text(tsv.name),
                            orf_method="epytope",
                            epitope_method="nf-core/epitopeprediction",
                            pipeline_version=p_ver,
                            version_confidence="exact" if p_ver else "unknown",
                            engine_version=eng_ver,
                            tool_versions=tools,
                            evidence=tuple(ev),
                            confidence="high",
                        )
                    )
                if results:
                    return results

            return [
                SniffedArtifact(
                    path=str(dirpath),
                    pipeline_id=pid,
                    display_name=spec.display_name if spec else wf_name,
                    artifact_role=(
                        "ms_results"
                        if (spec and spec.category == "immunopeptidomics")
                        else ("tsa_output" if (spec and spec.has_native_epitopes) else "somatic_vcf")
                    ),
                    tsamerge_format=spec.tsamerge_format if spec else "",
                    sample_id=_guess_sample_from_name(dirpath.name),
                    sequencing=spec.supported_sequencing if (spec and len(spec.supported_sequencing) == 1) else (),
                    genomics=spec.display_name if spec else wf_name,
                    orf_method=spec.default_orf_method if spec else "",
                    epitope_method=spec.default_epitope_method if spec else "",
                    pipeline_version=p_ver,
                    version_confidence="exact" if p_ver else "unknown",
                    engine_version=eng_ver,
                    tool_versions=tools,
                    evidence=tuple(ev),
                    confidence="high",
                )
            ]

    # 3. nextNEOpi sample output directory
    doc_report = dirpath / "Documentation" / "pipeline_report.txt"
    analyses_dir = dirpath / "analyses"
    if doc_report.is_file() or (analyses_dir.is_dir() and any(analyses_dir.glob("*/12_pVACseq"))):
        ev = []
        p_ver = ""
        eng_ver = ""
        rev = ""
        tools = {}
        nnp_seq: tuple[str, ...] = ()
        if doc_report.is_file():
            txt = doc_report.read_text(encoding="utf-8", errors="replace")[:8192]
            m_ver = re.search(r"Pipeline Version:\s*([0-9A-Za-z._-]+)", txt)
            if m_ver:
                p_ver = m_ver.group(1)
                ev.append(f"Documentation/pipeline_report.txt: Pipeline Version={p_ver}")
            elif "nextNEOpi" in txt:
                m2 = re.search(r"nextNEOpi\s+v?([0-9A-Za-z._-]+)", txt)
                if m2:
                    p_ver = m2.group(1)
                    ev.append(f"Documentation/pipeline_report.txt: nextNEOpi v{p_ver}")
            m_rlen = re.search(r"Read length:\s*(\d+)", txt)
            m_kit = re.search(r"Exome capture kit:\s*([^\n]+)", txt)
            if (m_rlen and int(m_rlen.group(1)) <= 300) or m_kit:
                nnp_seq = ("ILMN",)
                if m_rlen:
                    ev.append(f"Documentation/pipeline_report.txt: Read length={m_rlen.group(1)} -> ILMN")
                if m_kit:
                    ev.append(f"Documentation/pipeline_report.txt: Exome capture kit={m_kit.group(1).strip()}")
        nf_log = dirpath / "logs" / ".nextflow.log"
        if not nf_log.is_file():
            nf_log = dirpath / ".nextflow.log"
        if nf_log.is_file():
            nf_info = _parse_nextflow_log(nf_log)
            eng_ver = str(nf_info.get("engine_version") or "")
            rev = str(nf_info.get("revision") or "")
            ev.extend(nf_info.get("evidence") or [])
        if p_ver and rev:
            p_ver = f"{p_ver} (rev {rev})"
        elif rev and not p_ver:
            p_ver = f"rev {rev}"
        sample = dirpath.name
        if analyses_dir.is_dir():
            sub_samples = [d.name for d in sorted(analyses_dir.iterdir()) if d.is_dir()]
            if len(sub_samples) == 1:
                sample = sub_samples[0]
        return [
            SniffedArtifact(
                path=str(dirpath),
                pipeline_id="nextneopi",
                display_name="nextNEOpi",
                artifact_role="tsa_output",
                tsamerge_format="nextneopi",
                sample_id=sample,
                sequencing=nnp_seq,
                genomics="nextNEOpi",
                orf_method="pVACseq",
                epitope_method="nextNEOpi",
                pipeline_version=p_ver,
                version_confidence="exact" if p_ver else "unknown",
                engine_version=eng_ver,
                tool_versions=tools,
                evidence=tuple(ev) or ("nextNEOpi directory layout (Documentation / analyses/*/12_pVACseq)",),
                confidence="high",
            )
        ]

    # 4. ScanNeo2 sample output directory
    prio_dir = dirpath / "prioritization"
    if prio_dir.is_dir():
        epi_files = sorted(prio_dir.rglob("*mhc-I_neoepitopes*.txt"))
        if epi_files:
            eng_ver = ""
            ev_base = [f"ScanNeo2 prioritization layout ({len(epi_files)} track file(s))"]
            smk_logs = sorted((dirpath / ".snakemake" / "log").glob("*.log")) if (dirpath / ".snakemake" / "log").is_dir() else []
            if smk_logs:
                for ln in _read_head_lines(smk_logs[-1], max_lines=30):
                    m_smk = re.search(r"snakemake\s+v?([0-9]+\.[0-9]+(?:\.[0-9]+)?)", ln, re.IGNORECASE)
                    if m_smk:
                        eng_ver = f"Snakemake {m_smk.group(1)}"
                        ev_base.append(f".snakemake/log: {eng_ver}")
                        break
            sample = _guess_sample_from_name(dirpath.name)
            out: list[SniffedArtifact] = []
            # Prefer individual per-track prioritization files if present, else combined
            track_files = [f for f in epi_files if f.parent != prio_dir]
            chosen = track_files or epi_files
            for ef in chosen:
                track_lbl = ef.parent.name if ef.parent != prio_dir else "all"
                out.append(
                    SniffedArtifact(
                        path=str(ef),
                        pipeline_id="scanneo2",
                        display_name="ScanNeo2",
                        artifact_role="tsa_output",
                        tsamerge_format="scanneo2",
                        sample_id=sample,
                        sequencing=_infer_sequencing_from_text(dirpath.name),
                        orf_method="ScanNeo2",
                        epitope_method="ScanNeo2",
                        engine_version=eng_ver,
                        evidence=tuple([*ev_base, f"track={track_lbl}"]),
                        confidence="high",
                    )
                )
            return out

    # 5. Vaxrank run directory (with run_summary.txt)
    run_sum = dirpath / "run_summary.txt"
    if run_sum.is_file():
        head = run_sum.read_text(encoding="utf-8", errors="replace")[:4096]
        if "vaxrank run summary" in head.lower():
            m_pat = re.search(r"patient=([A-Za-z0-9._-]+)", head)
            m_ens = re.search(r"annotation=ensembl:(\d+)", head)
            samp = m_pat.group(1) if m_pat else dirpath.name
            ev = ["run_summary.txt: Vaxrank run summary"]
            tools = {}
            if m_ens:
                tools["ensembl"] = m_ens.group(1)
                ev.append(f"annotation=ensembl:{m_ens.group(1)}")
            local_csvs = sorted(dirpath.glob("*_vaxrank_peptides.csv"))
            sibling_csv = dirpath.parent / f"{samp}_vaxrank_peptides.csv"
            cand_tsv = dirpath / "candidate_predictions.tsv"
            if local_csvs:
                target_path = local_csvs[0]
            elif sibling_csv.is_file():
                target_path = sibling_csv
            elif cand_tsv.is_file():
                target_path = cand_tsv
            else:
                target_path = dirpath
            return [
                SniffedArtifact(
                    path=str(target_path),
                    pipeline_id="vaxrank",
                    display_name="Vaxrank",
                    artifact_role="tsa_output",
                    tsamerge_format="vaxrank_csv",
                    sample_id=samp,
                    sequencing=_infer_sequencing_from_text(head),
                    orf_method="isovar",
                    epitope_method="Vaxrank",
                    pipeline_version=">=3.0 (multi-modality manifest schema)" if (dirpath / "peptide" / "manifest.json").is_file() else "",
                    version_confidence="inferred_schema" if (dirpath / "peptide" / "manifest.json").is_file() else "unknown",
                    tool_versions=tools,
                    evidence=tuple(ev),
                    confidence="high",
                )
            ]

    # 6. FragPipe / MSFragger output directory (log_*.txt + peptide.tsv / psm.tsv)
    fp_logs = sorted(dirpath.glob("log_*.txt")) + sorted(dirpath.glob("fragpipe*.log"))
    if fp_logs or ((dirpath / "peptide.tsv").is_file() and (dirpath / "fragger.params").is_file()):
        fp_ver = ""
        tools_fp: dict[str, str] = {}
        ev_fp: list[str] = []
        for lg in fp_logs[:2]:
            txt = lg.read_text(encoding="utf-8", errors="replace")[:16384]
            m_fp = re.search(r"FragPipe\s+version\s+([0-9A-Za-z._-]+)", txt, re.IGNORECASE)
            if m_fp and not fp_ver:
                fp_ver = m_fp.group(1)
                ev_fp.append(f"{lg.name}: FragPipe version {fp_ver}")
            m_msf = re.search(r"MSFragger\s+version\s+([0-9A-Za-z._-]+)", txt, re.IGNORECASE)
            if m_msf:
                tools_fp["MSFragger"] = m_msf.group(1)
                ev_fp.append(f"{lg.name}: MSFragger {m_msf.group(1)}")
            m_ion = re.search(r"IonQuant\s+version\s+([0-9A-Za-z._-]+)", txt, re.IGNORECASE)
            if m_ion:
                tools_fp["IonQuant"] = m_ion.group(1)
        if fp_ver or (dirpath / "fragger.params").is_file():
            pep_tsvs = sorted(dirpath.rglob("peptide.tsv"))
            target_p = pep_tsvs[0] if pep_tsvs else dirpath
            return [
                SniffedArtifact(
                    path=str(target_p),
                    pipeline_id="fragpipe",
                    display_name="FragPipe/MSFragger",
                    artifact_role="ms_results",
                    sample_id=_guess_sample_from_name(dirpath.name),
                    pipeline_version=fp_ver,
                    version_confidence="exact" if fp_ver else "unknown",
                    tool_versions=tools_fp,
                    evidence=tuple(ev_fp) or ("FragPipe directory (fragger.params + peptide.tsv)",),
                    confidence="high",
                )
            ]

    return None


def sniff_file(path: str | Path) -> SniffedArtifact | None:
    """Identify one cached output file and sniff its generating pipeline & version."""
    p = Path(path)
    if not p.is_file():
        return None
    low = p.name.lower()
    if low.endswith((".bai", ".crai", ".tbi", ".csi", ".idx", ".pdf", ".png", ".html", ".tar.gz", ".zip")):
        return None
    if low.endswith((".bam", ".cram")):
        return _sniff_bam_or_cram(p)
    if low.endswith(".vcf") or low.endswith(".vcf.gz"):
        return _sniff_vcf(p)
    if low.endswith((".tsv", ".csv", ".txt", ".fa", ".fasta", ".faa", ".tsv.gz", ".csv.gz")):
        return _sniff_tabular_or_fasta_file(p)
    return None


def _run_sniff_sanity_checks(
    artifacts: Sequence[SniffedArtifact],
    *,
    root: str,
    sample_id_filter: str = "",
) -> tuple[SanityWarning, ...]:
    """Run comprehensive provenance sanity checks across all sniffed cached outputs."""
    warnings: list[SanityWarning] = []

    # 1. Mixed samples check
    if not sample_id_filter:
        sample_roots = sorted(
            {re.split(r"[._-]", a.sample_id)[0].upper() for a in artifacts if a.sample_id}
        )
        if len(sample_roots) > 1:
            warnings.append(
                SanityWarning(
                    code="MULTI_SAMPLE_MIXED",
                    severity="warning",
                    path=root,
                    message=(
                        f"Multiple distinct samples detected ({', '.join(sample_roots)}); "
                        "pass --sample-id before generating a PatientCase or merging."
                    ),
                )
            )

    # 2. Duplicate pipeline/format outputs for the same sample + ORF mode + sequencing modality
    by_slot: dict[tuple[str, str, str, str, str, str], list[SniffedArtifact]] = {}
    for a in artifacts:
        if a.artifact_role == "tsa_output" and a.pipeline_id != "unknown":
            # ScanNeo2 legitimately emits up to 5 distinct track filenames (custom, altsplicing, etc.)
            track_tok = Path(a.path).name if a.pipeline_id == "scanneo2" else ""
            slot = (
                a.sample_id.lower(),
                a.pipeline_id,
                a.tsamerge_format,
                a.orf_method.lower(),
                "+".join(a.sequencing),
                track_tok,
            )
            by_slot.setdefault(slot, []).append(a)
    for (samp, pid, fmt, orf_m, seq_s, _trk), items in sorted(by_slot.items()):
        if len(items) > 1:
            vers = ", ".join(sorted({i.pipeline_version or "unknown" for i in items}))
            slot_desc = ", ".join(tok for tok in (samp or "sample", pid, fmt, orf_m, seq_s) if tok)
            warnings.append(
                SanityWarning(
                    code="DUPLICATE_PIPELINE_OUTPUT",
                    severity="warning",
                    path=items[0].path,
                    message=(
                        f"Found {len(items)} cached outputs for ({slot_desc}) "
                        f"[versions: {vers}]: {', '.join(Path(i.path).name for i in items[:4])}"
                    ),
                )
            )

    # 3. Per-artifact checks: ambiguous wrapper, sequencing vs pipeline compatibility, empty/truncated, unpaired companions
    for a in artifacts:
        p = Path(a.path)
        if a.pipeline_id == "unknown" and a.candidate_pipelines:
            warnings.append(
                SanityWarning(
                    code="AMBIGUOUS_WRAPPER_PIPELINE",
                    severity="warning",
                    path=a.path,
                    message=(
                        f"Detected tool/caller version ({a.pipeline_version or ', '.join(a.tool_versions)}) "
                        f"without workflow run logs; could originate from: {', '.join(a.candidate_pipelines)}"
                    ),
                )
            )

        # Sequencing vs pipeline catalog compatibility
        if a.pipeline_id in PIPELINE_CATALOG and a.sequencing:
            spec = PIPELINE_CATALOG[a.pipeline_id]
            ok_seq, reason = spec.supports_sequencing_set(a.sequencing)
            if not ok_seq:
                warnings.append(
                    SanityWarning(
                        code="SEQUENCING_CONFLICT",
                        severity="error",
                        path=a.path,
                        message=f"Sniffed sequencing {'+'.join(a.sequencing)} conflicts with {a.pipeline_id}: {reason}",
                    )
                )

        # Filename vs content sequencing conflict on BAMs and Exacto read-ID TSVs
        if (a.artifact_role in {"tumor_rna_bam", "tumor_dna_bam"} or a.pipeline_id == "exacto") and a.sequencing:
            name_seq = _infer_sequencing_from_text(p.name)
            if name_seq and set(name_seq) != set(a.sequencing) and not set(name_seq).issubset(set(a.sequencing)):
                src_desc = "Exacto read-ID columns" if a.pipeline_id == "exacto" else "BAM @PG header"
                warnings.append(
                    SanityWarning(
                        code="SEQUENCING_CONFLICT",
                        severity="warning",
                        path=a.path,
                        message=f"Filename implies {'+'.join(name_seq)} while {src_desc} indicate {'+'.join(a.sequencing)}",
                    )
                )

        # File integrity: 0-byte, header-only TSV/CSV, or truncated BAM missing BGZF EOF
        if p.is_file():
            sz = p.stat().st_size
            if sz == 0:
                warnings.append(
                    SanityWarning(
                        code="EMPTY_OR_TRUNCATED_ARTIFACT",
                        severity="error",
                        path=a.path,
                        message="File is 0 bytes",
                    )
                )
            elif p.suffix.lower() == ".bam" and sz >= 28:
                try:
                    with p.open("rb") as fh:
                        fh.seek(-28, 2)
                        if fh.read(28) != _BGZF_EOF_BLOCK:
                            warnings.append(
                                SanityWarning(
                                    code="EMPTY_OR_TRUNCATED_ARTIFACT",
                                    severity="error",
                                    path=a.path,
                                    message="BAM missing standard 28-byte BGZF EOF block (possibly truncated)",
                                )
                            )
                except OSError:
                    pass
            elif a.artifact_role == "tsa_output" and p.suffix.lower() in {".tsv", ".csv", ".txt", ".gz"}:
                head = [ln for ln in _read_head_lines(p, max_lines=15) if ln.strip() and not ln.strip().startswith("#")]
                if len(head) <= 1:
                    warnings.append(
                        SanityWarning(
                            code="EMPTY_OR_TRUNCATED_ARTIFACT",
                            severity="warning",
                            path=a.path,
                            message="Tabular TSA output contains header only (0 data rows)",
                        )
                    )

        # Unpaired companion check
        if a.pipeline_id == "pvactools" and a.tsamerge_format == "pvacseq" and not a.metadata_file:
            warnings.append(
                SanityWarning(
                    code="UNPAIRED_COMPANION_FILE",
                    severity="warning",
                    path=a.path,
                    message="pVACseq output has no paired .full_proteins.fasta / .all_epitopes.tsv companion",
                )
            )
        if a.pipeline_id == "nf-core/epitopeprediction" and not a.metadata_file:
            warnings.append(
                SanityWarning(
                    code="UNPAIRED_COMPANION_FILE",
                    severity="warning",
                    path=a.path,
                    message="nf-core/epitopeprediction TSV has no paired epytope/<sample>.fasta protein file",
                )
            )

    return tuple(warnings)


def sniff_cached_outputs(
    path: str | Path,
    *,
    max_depth: int = 5,
    sample_id: str = "",
) -> SniffReport:
    """Recursively discover cached pipeline outputs and sniff pipeline identities & versions.

    Parameters
    ----------
    path : str or Path
        Single file or directory tree containing cached pipeline runs / artifacts.
    max_depth : int
        Maximum recursion depth when walking directories (default: ``5``).
    sample_id : str, optional
        Optional sample filter (keeps artifacts matching ``sample_id`` or with empty ``sample_id``).
    """
    root = Path(path).resolve()
    artifacts: list[SniffedArtifact] = []
    unrecognized: list[str] = []
    claimed_paths: set[str] = set()

    if root.is_file():
        hit = sniff_file(root)
        if hit is not None:
            artifacts.append(hit)
        else:
            unrecognized.append(str(root))
        warns = _run_sniff_sanity_checks(artifacts, root=str(root), sample_id_filter=sample_id)
        return SniffReport(
            root=str(root),
            artifacts=tuple(artifacts),
            unrecognized_files=tuple(unrecognized),
            sanity_warnings=warns,
        )

    if not root.is_dir():
        raise FileNotFoundError(f"Path not found: {root}")

    def _walk(cur: Path, depth: int) -> None:
        if depth > max_depth:
            return
        dir_hits = _sniff_pipeline_directory(cur)
        if dir_hits is not None:
            for h in dir_hits:
                artifacts.append(h)
                claimed_paths.add(str(Path(h.path).resolve()))
                if h.metadata_file:
                    claimed_paths.add(str(Path(h.metadata_file).resolve()))
            return

        entries = sorted(cur.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower()))
        # Process subdirectories first so Vaxrank/ScanNeo2/nf-core dirs claim sibling summaries cleanly
        subdirs = [e for e in entries if e.is_dir() and e.name not in _SKIP_DIR_NAMES]
        files = [e for e in entries if e.is_file()]
        for sd in subdirs:
            _walk(sd, depth + 1)

        # Process TSV/CSV files before FASTAs so pVACseq TSV can pair and claim sibling .full_proteins.fasta
        files.sort(key=lambda f: (f.suffix.lower() in {".fa", ".fasta", ".faa"}, f.name.lower()))
        for f in files:
            resolved_f = str(f.resolve())
            if resolved_f in claimed_paths or str(f) in claimed_paths:
                continue
            hit = sniff_file(f)
            if hit is not None:
                artifacts.append(hit)
                claimed_paths.add(resolved_f)
                claimed_paths.add(str(Path(hit.path).resolve()))
                if hit.metadata_file:
                    claimed_paths.add(str(Path(hit.metadata_file).resolve()))
            elif f.suffix.lower() in {".tsv", ".csv", ".vcf", ".bam", ".cram", ".fa", ".fasta"}:
                unrecognized.append(str(f))

    _walk(root, 0)

    if sample_id:
        want = sample_id.strip().lower()
        artifacts = [
            a
            for a in artifacts
            if not a.sample_id
            or a.sample_id.lower() == want
            or a.sample_id.lower().startswith((f"{want}_", f"{want}-", f"{want}."))
        ]

    warns = _run_sniff_sanity_checks(artifacts, root=str(root), sample_id_filter=sample_id)
    return SniffReport(
        root=str(root),
        artifacts=tuple(artifacts),
        unrecognized_files=tuple(unrecognized),
        sanity_warnings=warns,
    )
